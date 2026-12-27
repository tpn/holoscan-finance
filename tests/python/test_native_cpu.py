# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native decode, routing, packet sequence, bar boundaries and window retention."""

import struct
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from threading import Barrier

import numpy as np
import pytest

from holoscan_finance.equity.mapping import pack_events
from holoscan_finance.marketdata import sbe_codec as sbe
from holoscan_finance.marketdata.bars import QuoteBars
from holoscan_finance.marketdata.records import EVENT_DTYPE, ReplayBatch, combine_batches
from holoscan_finance.marketdata.sequence import SequenceTracker
from holoscan_finance.tools.gpu_validate import to_slots
from holoscan_finance.validation.compare import compare_decoded, host_decode

if find_spec("holoscan_finance._perfecthash_cpu") is None:
    pytest.skip("needs FINANCE_PERFECTHASH_CPU", allow_module_level=True)

from holoscan_finance.marketdata.native_cpu import NativeDecoder, NativeQuoteBars

NS = 10**9


def quotes(times, ids):
    rows = np.zeros(len(times), EVENT_DTYPE)
    rows["timestamp_ns"] = np.asarray(times, np.int64) * NS
    rows["symbol_id"], rows["kind"] = ids, 1
    rows["bid"], rows["ask"] = 99.5, 100.5  # exactly 100 bps
    rows["bid_size"], rows["ask_size"] = 1, 10
    return rows


def assert_same(ref, native):
    np.testing.assert_array_equal(native.counts(), ref.counts())
    for field in ("boundary", "first_boundary", "completed_bars", "bar_recv_ns", "last_event_ns"):
        assert getattr(native, field) == getattr(ref, field)
    for field in ("times", "marks", "mid", "quote_time", "trade", "volume", "previous"):
        a, b = np.asarray(getattr(native, field)), np.asarray(getattr(ref, field))
        np.testing.assert_array_equal(a.view("i8"), b.view("i8"))
    np.testing.assert_array_equal(np.isnan(native.rows), np.isnan(ref.rows))
    np.testing.assert_array_max_ulp(np.asarray(native.rows), np.asarray(ref.rows), maxulp=1)


@pytest.mark.parametrize("threads", [1, 4, 8])
def test_stripes_and_sequence(threads):
    ref = QuoteBars(range(5), min_bars=2)
    bars = NativeQuoteBars(range(5), min_bars=2, threads=threads)
    a = quotes([1, 2, 2, 3, 3, 4, 4, 5], [0, 0, 1, 1, 1, 2, 2, 3])
    a["ask"][1] += 0.001  # the invalid last quote overwrites the good one
    a["kind"][3:5] = 3
    a["flags"][3] = 1  # halt then resume without a fresh quote
    a["kind"][5:7] = 2
    a["price"][5:7], a["volume"][5:7] = [41, 42], [7, 2]
    b = quotes([10, 35, 40], 4)
    initial = combine_batches([ReplayBatch(a, 1, 11, 1), ReplayBatch(b, 1, 22, 9)])
    for engine in (bars, ref):
        engine.observe(initial)
    assert_same(ref, bars)
    assert bars.invalid_quotes == 1 and bars.volume[2] == 9 and bars.trade[2] == 42
    assert np.isnan(bars.mid[:3]).all()
    assert bars.marks[-2][3] == 100 and np.isnan(bars.marks[-1][3])  # exactly 30 s, then 35 s
    saved, _ = bars.window_parts()
    before = np.stack(saved)
    tracker = SequenceTracker(1, 12)
    packets = [
        ReplayBatch(quotes([39, 40, 45], [0, 9, 1]), 1, 31, 12),
        ReplayBatch(a, 2, 32, 15),
        ReplayBatch(a, 1, 33, 12),
        ReplayBatch(quotes([50], 2), 1, 34, 16, wire_count=4),
        ReplayBatch(quotes([55], 2), 1, 35, 20),
    ]
    tracker.observe(ref, packets)
    assert bars.observe_sequence(packets, 1, 12) == (21, 2, 1)
    assert_same(ref, bars)
    assert bars.late_events == 2 and bars.bar_recv_ns == 35
    assert np.isnan(bars.rows[-1]).all()
    for engine in (bars, ref):
        engine.reset_marks()
        engine.observe(ReplayBatch(quotes([500, 505], [1, 2]), 1, 36, 21))
        with pytest.raises(ValueError, match="time ordered"):
            engine.observe(ReplayBatch(quotes([520, 510], 0), 1, 37, 23))
    assert_same(ref, bars)
    np.testing.assert_array_equal(np.stack(saved), before)
    # A rejected group does not commit partial updates or late counters.
    with pytest.raises(ValueError, match="time ordered"):
        bars.observe(ReplayBatch(quotes([5, 530, 525], 0), 1, 38, 25))
    assert_same(ref, bars)


def test_precombined_gap_can_reset_marks_before_order_error():
    bars = NativeQuoteBars(["A"])
    bars.observe(ReplayBatch(quotes([1], 0), 1, 1, 1))
    assert bars.mid[0] == 100
    batch = combine_batches(
        [ReplayBatch(quotes([7], 0), 1, 2, 4), ReplayBatch(quotes([6], 0), 1, 3, 5)]
    )
    with pytest.raises(ValueError, match="time ordered"):
        bars.observe_sequence([batch], 1, 2)
    # SequenceTracker applied the gap reset externally. The unordered events
    # themselves never reached the books.
    assert np.isnan(bars.mid[0]) and bars.events == 1


def test_parallel_decode_and_bars():
    # Equal timestamps and additive trades make every call order equivalent.
    workers, repeats, books = 4, 24, 16
    rows = quotes([1] * books, np.arange(books))
    rows["kind"], rows["price"], rows["volume"] = 2, 100, np.arange(1, books + 1)
    packets = [pack_events(rows, 1 + i * books, 0)[0] for i in range(128)]
    slots, lens = to_slots(packets, cpu=True)
    recv = np.arange(len(packets), dtype=np.int64)
    oracle = host_decode(packets, 0, books, workers=1)
    decoder = NativeDecoder(books, threads=2)
    shared = NativeQuoteBars(range(books), threads=2)
    raw = NativeQuoteBars(range(books), threads=2)
    start = Barrier(workers)

    def exercise(local):
        start.wait(timeout=30)
        for _ in range(repeats):
            decoded = decoder.decode_packets(slots, lens, midnight_ns=0)
            diff = compare_decoded(oracle, decoded)
            assert not any(v for k, v in diff.items() if k.endswith("mismatch"))
            for bars in (local, shared):
                expected, stale, gaps, counts = bars.decode_observe(
                    decoder, slots, lens, midnight_ns=0, recv_ns=recv, expected=1
                )
                assert (expected, stale, gaps) == (1 + books * len(packets), 0, 0)
                assert counts["messages"] == books * len(packets)
            # Bypass the adapter's publication lock to exercise the C++ mutex.
            decoder._decoder.slots(slots, lens, 0, None, raw._bars, recv, 1)

    engines = [NativeQuoteBars(range(books), threads=2) for _ in range(workers)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(exercise, engines))
    n = repeats * len(packets)
    for engine in engines:
        assert engine.events == engine.trades == books * n
        np.testing.assert_array_equal(engine.volume, rows["volume"] * n)
    assert shared.events == shared.trades == workers * books * n
    for engine in (shared, raw):
        np.testing.assert_array_equal(engine.volume, rows["volume"] * workers * n)


def test_dense_forward_compatible_and_bounded():
    rows = quotes([1, 2, 3], [0, 1, 65535])
    packet, _ = pack_events(rows, 1, 0)
    extended = struct.pack("<HHHHQ12xHH", 20, 1, 18502, 2, 1, 56, 3)
    extended += b"".join(packet[i : i + 48] + bytes(8) for i in range(24, len(packet), 48))
    payloads = [packet, packet[:-1], packet + b"x", sbe.pack_packet(b"", 4), extended]
    slots, lens = to_slots(payloads, cpu=True)
    decoder = NativeDecoder(65536, threads=4)
    expect = host_decode(payloads, 0, 65536, workers=1)
    dec = decoder.decode_packets(slots, lens, midnight_ns=0)
    diff = compare_decoded(expect, dec)
    assert not any(v for k, v in diff.items() if k.endswith("mismatch"))
    masked = decoder.decode_packets(slots, lens, midnight_ns=0, keep=np.arange(5) > 0)
    assert masked.total_events == 3
    np.testing.assert_array_equal(masked.columns["symbol_id"], [0, 1, 65535])
    for bad in (lens[:-1], -lens, lens + 2048):
        with pytest.raises(ValueError):
            decoder.decode_packets(slots, bad, midnight_ns=0)
    with pytest.raises(ValueError):
        NativeQuoteBars(range(10)).decode_observe(
            decoder, slots, lens, midnight_ns=0, recv_ns=lens, expected=1
        )


def test_sparse_full_key_and_packet_atomicity():
    keys = np.array([3, 3 + 2**56, 0, 2**63 + 7] + list(range(8, 22)), np.uint64)
    decoder = NativeDecoder(len(keys), keys=keys, threads=4)
    assert "Prefetch8" in decoder.info
    with pytest.raises(ValueError):
        NativeDecoder(2, keys=[0, 0])
    with pytest.raises(ValueError):
        NativeDecoder(2, keys=[0, 2**64 - 1])
    ids = [1, 3, 2, 1, 4, 0, 6, 17, 0]
    rows = quotes(range(1, 10), 65535)
    entries = pack_events(rows, 1, 0)[0][24:]

    def packet(seq, last, version=1, sentinel=True):
        prefix = struct.pack("<HHHHQ4xHH", 12, 1, 18502, version, seq, 56, len(ids))
        data = bytearray(prefix)
        for j, key in enumerate([int(keys[i]) for i in ids[:-1]] + [last]):
            data += entries[48 * j : 48 * j + 48] + struct.pack("<Q", key)
        if not sentinel:
            struct.pack_into("<H", data, 24 + 44, 0)
        return bytes(data)

    data = [
        packet(1, 3 + 2**55),
        packet(10, 2**64 - 1),
        packet(19, 3, version=0),
        packet(28, 3, sentinel=False),
        packet(37, 3, version=2),
    ]
    slots, lens = to_slots(data, cpu=True)
    dec = decoder.decode_packets(slots, lens, midnight_ns=0)
    np.testing.assert_array_equal(dec.status, [2, 2, 2, 2, 0])
    np.testing.assert_array_equal(dec.columns["symbol_id"], ids)
    bars = NativeQuoteBars(range(len(keys)), threads=4)
    expected, stale, gaps, counts = bars.decode_observe(
        decoder, slots, lens, midnight_ns=0, recv_ns=np.arange(5), expected=1
    )
    assert (expected, stale, gaps, counts["rejected_packets"]) == (46, 0, 36, 4)
    assert bars.events == 9 and bars.quote_time[0] == 9 * NS


@pytest.mark.parametrize("split", [2, 3, 5])
def test_capture_reference_bucket_changes_and_long_jump(split):
    from types import SimpleNamespace

    from holoscan_finance.settings import BarSettings
    from holoscan_finance.validation.compare import HostReference

    # A new first-event bucket flushes the pending run, making the 2s
    # packet late. The long jump then closes more than a whole window.
    packets = [
        pack_events(quotes([ts], 0), i, 0)[0]
        for i, ts in enumerate([1, 7, 2, 700, 701, 702, 710], 1)
    ]
    # Put the native 4096-packet chunk boundary after each chosen valid packet.
    frames = SimpleNamespace(payloads=lambda: [b""] * (4096 - split) + packets)
    directory = SimpleNamespace(symbols=["A"], universe=1, generation=1, midnight_ns=0)
    ref = HostReference(directory, BarSettings())
    native = HostReference(directory, BarSettings(), native=True, threads=4)
    ref.feed(frames, workers=1)
    native.feed(frames)
    assert native.decode_counts() == ref.decode_counts()
    assert native.counters() == ref.counters()
    assert ref.bars.late_events == 1
    assert_same(ref.bars, native.bars)
    times, rows = ref.closed_bars()
    nt, nr = native.closed_bars()
    np.testing.assert_array_equal(nt, times)
    np.testing.assert_array_max_ulp(nr, rows, maxulp=1)
