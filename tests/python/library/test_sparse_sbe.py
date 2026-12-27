# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SBE v1 wire contract, append-only replay and host oracle."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import replace

import numpy as np
import pytest
from library.test_host_decoder import PORT, directory, packets
from library.test_sbe_codec import GOLDEN, MIDNIGHT, rows

from holoscan_finance.equity import mapping
from holoscan_finance.equity.host_decoder import HostSbeDecoder
from holoscan_finance.equity.manifest import validate_manifest
from holoscan_finance.equity.synthetic import sparse_directory, synthetic_tape
from holoscan_finance.equity.tape import open_tape
from holoscan_finance.marketdata import sbe_codec as sbe
from holoscan_finance.marketdata.framing import PcapFrames
from holoscan_finance.tools import decode_bench, replay_sender, synth
from holoscan_finance.validation.compare import host_decode

# The v0 golden quote with a high-bit key, the null dense ID, version 1 and stride 56.
GOLDEN_V1 = bytes.fromhex(
    "0c00 0100 4648 0100 0700000000000000 00000000 3800 0100"
    "7850513527f8b418 1027000000000000 204e000000000000 0000000000000080"
    "03000000 04000000 ffffffff ffff 01 ff 1032547698badcfe"
)
KEY = 0xFEDCBA9876543210


def _directory(**changes):
    manifest = dict(
        directory().manifest,
        wire_version=1,
        symbols=["A", "B"],
        instrument_keys=[KEY, 0],
        initial_size=1,
        reload_sequence=8,
    )
    return validate_manifest({**manifest, **changes})


def test_default_schema_is_frozen_and_v1_extends_its_layout():
    assert sbe.SCHEMA_PATH.name == "sbe_schema.xml"
    assert hashlib.sha256(sbe.SCHEMA_PATH.read_bytes()).hexdigest() == (
        "664f9ea40e877e6673b11809b95bd6ed79340fd7af66899fd9ab942d142064e8"
    )
    assert sbe.SCHEMA_V1_PATH.name == "sbe_schema_v1.xml"
    assert sbe.SCHEMA_V1.version == 1 and sbe.SCHEMA_V1.entries.size == 56
    assert replace(sbe.SCHEMA_V1, version=0, entries=sbe.SCHEMA.entries) == sbe.SCHEMA
    assert sbe.SCHEMA_V1.entries.fields[:-1] == tuple(
        replace(field, null=65535) if field.name == "SecurityID" else field
        for field in sbe.SCHEMA.entries.fields
    )


def test_golden_sparse_packet_and_extension():
    sequence, e = sbe.parse_packet(GOLDEN_V1, wire_version=1)
    assert sequence == 7 and len(e) == 1 and e.dtype == sbe.ENTRY_DTYPE_V1
    assert e["SecurityID"][0] == 65535 and e["InstrumentKey"][0] == KEY
    assert sbe.pack_packet(e, sequence, wire_version=1) == GOLDEN_V1
    (batch,), _ = mapping.decode_packet(GOLDEN, 0, generation=1, midnight_ns=MIDNIGHT, universe=1)
    keys = np.array([KEY], np.uint64)
    assert mapping.pack_events(batch.events, 7, MIDNIGHT, instrument_keys=keys) == (GOLDEN_V1, 1)
    v2 = bytearray(GOLDEN_V1 + b"ignored!")
    struct.pack_into("<H", v2, 6, 2)
    struct.pack_into("<H", v2, 20, 64)
    out, counts = HostSbeDecoder().decode(packets([GOLDEN_V1, bytes(v2)]), _directory())
    assert counts.messages == 2 and counts.malformed == 0
    assert all(b.events.tobytes() == batch.events.tobytes() for b in out)
    assert HostSbeDecoder().decode(packets([GOLDEN_V1]), directory())[1].malformed == 1


def test_sparse_rejects_bad_profile_and_every_truncation():
    malformed = [GOLDEN, GOLDEN_V1 + b"x", *(GOLDEN_V1[:i] for i in range(len(GOLDEN_V1)))]
    for offset, fmt, value in (
        (6, "H", 0),
        (20, "H", 48),
        (20, "H", 57),
        (68, "H", 0),
        (72, "Q", 2**64 - 1),
        (72, "Q", KEY ^ (1 << 63)),
    ):
        bad = bytearray(GOLDEN_V1)
        struct.pack_into("<" + fmt, bad, offset, value)
        malformed.append(bytes(bad))
    out, counts = HostSbeDecoder().decode(packets(malformed), _directory())
    assert out == [] and counts.malformed == len(malformed)


def test_wire_sequence_selects_the_directory_even_inside_a_packet():
    d = _directory()
    source = rows()
    source["symbol_id"] = [0, 1, 0]
    valid, _ = mapping.pack_events(source, 7, MIDNIGHT, instrument_keys=d.instrument_keys)
    early, _ = mapping.pack_events(source, 6, MIDNIGHT, instrument_keys=d.instrument_keys)
    out, counts = HostSbeDecoder().decode(packets([early, valid]), d)
    assert counts.malformed == 1 and counts.messages == 3
    assert out[0].sequence == 7 and out[0].events["symbol_id"].tolist() == [0, 1, 0]


@pytest.mark.parametrize(
    "change",
    [
        {"instrument_keys": [1, 1]},
        {"instrument_keys": [True, 0]},
        {"instrument_keys": [1, 2**64 - 1]},
        {"instrument_keys": [1]},
        {"instrument_keys": [-1, 0]},
        {"wire_version": 0},
        {"wire_version": 2},
        {"initial_size": 2},
        {"initial_size": 0},
        {"reload_sequence": 1},
        {"reload_sequence": 101},
        {"reload_sequence": None},
    ],
)
def test_invalid_directories(change):
    with pytest.raises(ValueError):
        _directory(**change)


def test_size_and_book_limits():
    assert sbe.MAX_ENTRIES_V1 == 25
    source = rows([1] * 26)
    source["symbol_id"] = 65534
    assert mapping.pack_events(source, 1, MIDNIGHT)[1] == 26
    source["symbol_id"] = 65535
    with pytest.raises(ValueError, match="SecurityID"):
        mapping.pack_events(source, 1, MIDNIGHT)
    keys = np.arange(65536, dtype=np.uint64)
    with pytest.raises(ValueError, match="1..25"):
        mapping.pack_events(source, 1, MIDNIGHT, instrument_keys=keys)
    data, offsets, lengths, counts = mapping.pack_units(source, 1, MIDNIGHT, instrument_keys=keys)
    assert lengths.tolist() == [1424, 80] and counts.tolist() == [25, 1]
    assert offsets.tolist() == [0, 1424]
    assert (
        data[:1424].tobytes()
        == mapping.pack_events(source[:25], 1, MIDNIGHT, instrument_keys=keys)[0]
    )


def test_mixed_capture_appends_strikes_and_preserves_ids(tmp_path):
    assert (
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
        == 0
    )
    m, tape = open_tape(tmp_path / "tape")
    d = validate_manifest(
        dict(
            m,
            sender_port=PORT,
            generation=1,
            wire_protocol=mapping.PROTOCOL,
            market_timezone=mapping.TIMEZONE,
        )
    )
    assert (d.initial_size, d.universe, d.reload_sequence) == (1003, 1023, 1251)
    assert d.symbols[0] == "AAAA" and int(d.instrument_keys[0]).to_bytes(8, "little") == b"AAAA    "
    assert d.symbols[3] == "AAA   270115C00050000"
    assert d.symbols[-1] == "AAA   270319P00100000"
    assert int(d.instrument_keys[3]) == (757 << 44) | (9876 << 28) | 50000
    assert int(d.instrument_keys[-1]) == (757 << 44) | (9939 << 28) | (1 << 27) | 100000
    assert np.all(tape["symbol_id"][:1250] < 1003)
    assert np.unique(tape["symbol_id"]).size == d.universe
    payloads = PcapFrames.read(tmp_path / "day.pcap").payloads()
    status, counts, wire, seq, events = host_decode(
        payloads, d.midnight_ns, d.universe, workers=2, directory=d
    )
    assert not status.any() and np.array_equal(wire, counts)
    assert seq.tolist() == list(range(1, 2502, 25))
    for field in events.dtype.names:
        np.testing.assert_array_equal(events[field][:-1], tape[field])
    assert events[-1]["timestamp_ns"] == m["end_ns"]


def test_equity_signature_and_option_limits(tmp_path):
    # Word-wise signature from the independent PerfectHash ticker fixture.
    _, keys = sparse_directory(10000, 0, 0)
    signature = 0
    for key in keys:
        signature = (signature ^ key) * 1099511628211 % 2**64
    assert signature == 0x37CC49B398284A5C
    for args in (
        dict(wire_version=0, options_roots=1),
        dict(options_roots=0),
        dict(options_roots=1501),
        dict(reload_strikes=1),
        dict(max_events_per_packet=26),
    ):
        with pytest.raises(ValueError):
            synthetic_tape(tmp_path, **{"wire_version": 1, **args})


def test_sparse_tapes_cannot_fall_back_to_a_dense_codec(tmp_path):
    pcap, tape = str(tmp_path / "day.pcap"), str(tmp_path / "tape")
    synth.main(["--out", str(tmp_path), "--wire-version", "1", "--packets", "2"])
    with pytest.raises(SystemExit, match="requires the GPU router"):
        decode_bench.main(["--pcap", pcap, "--tape", tape, "--skip-gpu"])
    with pytest.raises(SystemExit, match="--ingest replay"):
        replay_sender.main(["--data", tape])
