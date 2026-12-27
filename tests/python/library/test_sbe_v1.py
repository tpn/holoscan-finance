# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in SBE replay, shared golden frames and directory boundaries."""

from __future__ import annotations

import hashlib
import struct

import numpy as np
import pytest
from library.test_host_decoder import PORT, directory, packets
from library.test_manifest import manifest
from library.test_sbe_codec import GOLDEN, MIDNIGHT, rows

from holoscan_finance.control.directory import ReplayDirectory
from holoscan_finance.equity import mapping
from holoscan_finance.equity.host_decoder import HostSbeDecoder
from holoscan_finance.equity.manifest import SPARSE_MANIFEST_FORMAT, validate_manifest
from holoscan_finance.equity.synthetic import synthetic_capture, synthetic_tape
from holoscan_finance.equity.tape import open_tape
from holoscan_finance.marketdata import sbe_codec as sbe
from holoscan_finance.marketdata.framing import PcapFrames
from holoscan_finance.marketdata.gpu_decoder import DecodeCounts
from holoscan_finance.ref import Knob
from holoscan_finance.tools import synth

# The v0 golden quote with version 1, stride 56, null SecurityID and a high-bit key.
KEY = 0xFEDCBA9876543210
GOLDEN_V1 = bytes.fromhex(
    "0c00 0100 4648 0100 0700000000000000 00000000 3800 0100"
    "7850513527f8b418 1027000000000000 204e000000000000 0000000000000080"
    "03000000 04000000 ffffffff ffff 01 ff 1032547698badcfe"
)
# Two dual-tagged quotes. Different keys, timestamps and unknown extensions ensure
# neither reader can accidentally use its own block length for the second quote.
EXTENDED = bytes.fromhex(
    "0c00 0100 4648 0200 0700000000000000 00000000 4000 0200"
    "7850513527f8b418 1027000000000000 204e000000000000 0000000000000080"
    "03000000 04000000 ffffffff 0100 01 ff 1032547698badcfe 1111111111111111"
    "7950513527f8b418 1027000000000000 204e000000000000 0000000000000080"
    "03000000 04000000 ffffffff 0000 01 ff 0000000000000000 2222222222222222"
)


def sparse_payloads(tmp_path):
    """The same two full packets and closing marker for all four v0 consumers."""
    synth.main(
        ["--out", str(tmp_path), "--wire-version", "1", "--options-roots", "1", "--packets", "2"]
    )
    payloads = PcapFrames.read(tmp_path / "day.pcap").payloads()
    assert [len(p) for p in payloads] == [1424, 1424, 80]
    return payloads


def sparse(**changes):
    data = manifest(
        format=SPARSE_MANIFEST_FORMAT,
        wire_version=1,
        initial_keys=[KEY],
        added_keys=[0],
        reload_sequence=8,
    )
    return validate_manifest({**data, **changes})


def test_frozen_schema_and_golden_v1():
    assert sbe.SCHEMA_PATH.name == "sbe_schema.xml"
    assert hashlib.sha256(sbe.SCHEMA_PATH.read_bytes()).hexdigest() == (
        "664f9ea40e877e6673b11809b95bd6ed79340fd7af66899fd9ab942d142064e8"
    )
    assert sbe.SCHEMA_V1.byte_order == sbe.ORDER == "<"
    assert (sbe.entry_block_length(), sbe.entry_block_length(1)) == (48, 56)
    assert sbe.ENTRY_DTYPE_V1.descr[:-1] == sbe.ENTRY_DTYPE.descr
    seq, entries = sbe.parse_packet(GOLDEN_V1, wire_version=1)
    assert seq == 7 and entries["SecurityID"].tolist() == [65535]
    assert entries["InstrumentKey"].tolist() == [KEY]
    assert sbe.pack_packet(entries, seq, wire_version=1) == GOLDEN_V1
    (batch,), _ = mapping.decode_packet(GOLDEN, 0, generation=1, midnight_ns=MIDNIGHT, universe=1)
    assert mapping.pack_events(
        batch.events, seq, MIDNIGHT, instrument_keys=sparse().instrument_keys
    ) == (GOLDEN_V1, 1)


def test_dual_tags_and_reload_inside_extended_packet():
    decoder = HostSbeDecoder()
    for feed, expected in [(directory(), [1, 0]), (sparse(), [0, 1])]:
        (batch,), counts = decoder.decode(packets([EXTENDED]), feed)
        assert counts == DecodeCounts(2, 0, 0)
        assert batch.events["symbol_id"].tolist() == expected
        assert np.diff(batch.events["timestamp_ns"]).tolist() == [1]
    # Sequence 8 names an added book. Moving the boundary one entry later rejects both.
    assert decoder.decode(packets([EXTENDED]), sparse(reload_sequence=9)) == (
        [],
        DecodeCounts(0, 0, 1),
    )


def test_key_precedence_and_null_fallback():
    packet = bytearray(GOLDEN_V1)
    _, e = sbe.parse_packet(packet, wire_version=1)
    e["SecurityID"] = 1
    decoder = HostSbeDecoder()
    e["InstrumentKey"] = KEY + 1
    assert decoder.decode(packets([packet]), sparse()) == ([], DecodeCounts(0, 0, 1))
    e["InstrumentKey"] = 2**64 - 1
    assert decoder.decode(packets([packet]), sparse()) == ([], DecodeCounts(0, 0, 1))  # too early
    e["SecurityID"] = 0
    assert sbe.pack_packet(e, 7, wire_version=1) == packet
    (batch,), _ = decoder.decode(packets([packet]), sparse())
    assert batch.events["symbol_id"].tolist() == [0]
    e["SecurityID"] = 65535
    with pytest.raises(ValueError):
        sbe.pack_packet(e, 7, wire_version=1)
    with pytest.raises(ValueError):
        sbe.parse_packet(packet, wire_version=1)


def test_host_v0_rejects_entire_sparse_pcap(tmp_path):
    payloads = sparse_payloads(tmp_path)
    feed = validate_manifest(manifest(symbols=[str(i) for i in range(1000)]))
    assert HostSbeDecoder().decode(packets(payloads), feed) == ([], DecodeCounts(0, 0, 3))
    dual = [bytearray(p) for p in payloads]
    for p in dual:
        _, e = sbe.parse_packet(p)
        assert (e["SecurityID"] == 65535).all()
        e["SecurityID"] = 999
    out, counts = HostSbeDecoder().decode(packets(dual), feed)
    assert counts == DecodeCounts(51, 0, 0)
    assert all((b.events["symbol_id"] == 999).all() for b in out)


def test_v1_requires_complete_aligned_entries():
    for data in (GOLDEN_V1, EXTENDED):
        for cut in range(len(data)):
            with pytest.raises(ValueError):
                sbe.parse_packet(data[:cut], wire_version=1)
    for offset, value in [(0, 16), (6, 0), (20, 48), (20, 57)]:
        data = bytearray(GOLDEN_V1)
        struct.pack_into("<H", data, offset, value)
        if offset == 0:
            data[20:20] = bytes(4)
        if offset == 20:
            data = data[:24] + data[24:][:value].ljust(value, b"\0")
        with pytest.raises(ValueError):
            sbe.parse_packet(data, wire_version=1)
    with pytest.raises(ValueError):
        sbe.parse_packet(EXTENDED + b"x", wire_version=1)


@pytest.mark.parametrize(
    "change",
    [
        dict(initial_keys=[0]),
        dict(initial_keys=[]),
        dict(added_keys=[True]),
        dict(added_keys=[-1]),
        dict(added_keys=[2**64 - 1]),
        dict(added_keys=[1, 2]),
        dict(reload_sequence=None),
        dict(reload_sequence=1),
        dict(reload_sequence=101),
        dict(format="equity-replay-v1"),
        dict(wire_version=0),
        dict(wire_version=2),
        dict(wire_version=True),
    ],
)
def test_invalid_directories(change):
    with pytest.raises(ValueError):
        sparse(**change)


def test_entry_budgets_and_large_book_ids(tmp_path):
    assert sbe.max_entries_per_datagram(0) == 30
    assert sbe.max_entries_per_datagram(1) == 25
    assert sbe.max_entries_per_datagram(1, 2048) == 30
    source = rows([1] * 30)
    source["symbol_id"] = 65536
    keys = np.arange(65537, dtype=np.uint64)
    data, offsets, lengths, counts = mapping.pack_units(source, 1, MIDNIGHT, instrument_keys=keys)
    assert lengths.tolist() == [1424, 304] and counts.tolist() == [25, 5]
    assert offsets.tolist() == [0, 1424]
    assert (
        sbe.parse_packet(data[:1424].tobytes(), wire_version=1)[1]["InstrumentKey"].tolist()
        == [65536] * 25
    )
    with pytest.raises(ValueError, match="1..25"):
        mapping.pack_events(source, 1, MIDNIGHT, instrument_keys=keys)
    unit, n = mapping.pack_events(source, 1, MIDNIGHT, instrument_keys=keys, max_payload=2048)
    assert (len(unit), n) == (1704, 30)
    feed = sparse(
        symbols=[str(i) for i in range(len(keys))],
        initial_keys=keys.tolist(),
        added_keys=[],
        reload_sequence=None,
    )
    (batch,), _ = HostSbeDecoder().decode(packets([unit]), feed)
    assert batch.events["symbol_id"].tolist() == [65536] * n
    # Null routing tags must never alias book 65535 in a large directory.
    bad = bytearray(unit)
    struct.pack_into("<Q", bad, 24 + 48, 2**64 - 1)
    assert HostSbeDecoder().decode(packets([bad]), feed) == ([], DecodeCounts(0, 0, 1))
    synth.main(
        ["--out", str(tmp_path), "--wire-version", "1", "--packets", "1", "--max-payload", "2048"]
    )
    assert [len(p) for p in PcapFrames.read(tmp_path / "day.pcap").payloads()] == [1704, 80]


def test_options_tape_reload_and_host_round_trip(tmp_path):
    synth.main(
        [
            "--out",
            str(tmp_path),
            "--wire-version",
            "1",
            "--symbols",
            "3",
            "--options-roots",
            "1",
            "--reload-strikes",
            "20",
            "--packets",
            "100",
        ]
    )
    tape = tmp_path / "tape"
    m, events = open_tape(tape, allow_v1=True)
    d = validate_manifest(
        dict(
            m,
            sender_port=PORT,
            generation=1,
            wire_protocol=mapping.PROTOCOL,
            market_timezone=mapping.TIMEZONE,
        )
    )
    assert m["format"] == "equity-replay-v2" and m["wire_version"] == 1
    assert (d.initial_size, d.reload_sequence, d.universe) == (1003, 1251, 1023)
    assert d.symbols[0] == "AAAA" and m["initial_keys"][0] == int.from_bytes(b"AAAA    ", "little")
    assert d.symbols[3] == "AAA   270115C00050000"
    assert d.symbols[-1] == "AAA   270319P00100000"
    assert m["initial_keys"][3] == (757 << 44) | (9876 << 28) | 50000
    assert m["added_keys"][-1] == (757 << 44) | (9939 << 28) | (1 << 27) | 100000
    assert np.all(events["symbol_id"][:1250] < d.initial_size)
    assert np.unique(events["symbol_id"]).size == d.universe
    payloads = PcapFrames.read(tmp_path / "day.pcap").payloads()
    out, counts = HostSbeDecoder().decode(packets(payloads), d)
    assert counts == DecodeCounts(2501, 0, 0)
    assert [b.sequence for b in out] == list(range(1, 2502, 25))
    decoded = np.concatenate([b.events for b in out])
    for name in events.dtype.names:
        np.testing.assert_array_equal(decoded[name][:-1], events[name])
    assert decoded[-1]["timestamp_ns"] == m["end_ns"]
    with pytest.raises(ValueError, match="v0"):
        open_tape(tape)
    with pytest.raises(ValueError, match="v0"):
        ReplayDirectory(Knob()).set_manifest(dict(d.manifest))
    with pytest.raises(ValueError, match="sequence"):
        synthetic_capture(tape, tmp_path / "late.pcap", start_seq=2)


@pytest.mark.parametrize(
    "params",
    [
        dict(wire_version=0, options_roots=1),
        dict(options_roots=0),
        dict(options_roots=1501),
        dict(reload_strikes=1),
        dict(options_roots=1, reload_strikes=21),
        dict(options_roots=1, reload_strikes=1, packets=1),
        dict(max_events_per_packet=26),
    ],
)
def test_invalid_synthetic_arguments(tmp_path, params):
    with pytest.raises(ValueError):
        synthetic_tape(tmp_path, **{"wire_version": 1, **params})
