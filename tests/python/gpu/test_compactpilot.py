# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Membership, cutover, malformed frames and exact large-directory identity."""

import os
import struct
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
from library.test_sparse_sbe import GOLDEN_V1, KEY, MIDNIGHT
from test_gpu_decode import to_slots

from holoscan_finance.equity.synthetic import sparse_directory
from holoscan_finance.marketdata import sbe_codec as sbe
from holoscan_finance.marketdata.gpu_bars import GpuQuoteBars, GpuReplayBatch, apply_sequence
from holoscan_finance.marketdata.gpu_decoder import GpuSbeDecoder
from holoscan_finance.marketdata.gpu_sbe import SLOT_BYTES, decode_packets
from holoscan_finance.marketdata.routing import (
    LAYOUTS,
    POLICIES,
    CompactPilot,
    _library,
    select_layout,
)

cp = pytest.importorskip("cupy")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not os.getenv("HF_ROUTER_LIBRARY"), reason="optional router is not built"),
]


def _packet(seq, *keys):
    row = np.frombuffer(GOLDEN_V1, sbe.ENTRY_DTYPE_V1, 1, 24)
    rows = np.repeat(row, len(keys))
    rows["InstrumentKey"] = keys
    return sbe.pack_packet(rows, seq, wire_version=1)


def _decode(router, packets, **kwargs):
    return decode_packets(
        *to_slots(packets), midnight_ns=MIDNIGHT, universe=router.capacity, router=router, **kwargs
    )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("policy", POLICIES)
def test_unknown_policy_and_sequence(layout, policy):
    # Zero is a valid key. Unknowns have identical low words to known keys.
    router = CompactPilot([KEY, 0, 99], initial_size=2, policy=policy, layout=layout)
    router.reload(3)
    packets = [_packet(1, 99, KEY, 99), _packet(4, KEY ^ (1 << 63)), _packet(5, 0, KEY)]
    out = _decode(router, packets)
    assert out.unknown == 2
    np.testing.assert_array_equal(out.wire_count, [3, 1, 2])
    np.testing.assert_array_equal(out.sequence, [1, 4, 5])
    if policy == "RejectPacket":
        assert out.additions == 0
        assert out.status.tolist() == [2, 2, 0]
        assert out.offsets.tolist() == [0, 0, 0]
        assert out.columns["symbol_id"].get().tolist() == [1, 0]
    else:
        assert out.additions == 1
        assert out.status.tolist() == [0, 0, 0]
        assert out.columns["symbol_id"].get().tolist() == [0xFFFFFFFF, 0, 2, 0xFFFFFFFF, 1, 0]
        batch = GpuReplayBatch(
            out.columns, 1, out.sequence, out.wire_count, out.offsets, np.zeros(3, np.int64), 0
        )
        for mode in ("dense", "sparse-topk"):
            bars = GpuQuoteBars(range(3), risk_mode=mode)
            assert apply_sequence(bars, batch, 1) == (7, 0, 0)
            assert bars.events == 4 and bars.late_events == 0


def test_profile_and_bounds():
    router = CompactPilot([KEY], policy="DropUnknownObservation")
    malformed = [GOLDEN_V1[:i] for i in range(len(GOLDEN_V1))]
    for off, fmt, val in ((6, "H", 0), (20, "H", 48), (68, "H", 5), (72, "Q", 2**64 - 1)):
        bad = bytearray(GOLDEN_V1)
        struct.pack_into("<" + fmt, bad, off, val)
        malformed.append(bytes(bad))
    tail = bytearray(GOLDEN_V1 + bytes(8))
    struct.pack_into("<H", tail, 6, 2)
    struct.pack_into("<H", tail, 20, 64)
    out = _decode(router, [*malformed, bytes(tail), GOLDEN_V1])
    assert out.status[:-2].all() and not out.status[-2:].any()
    assert out.total_events == 2
    assert out.columns["bid"].get().tolist() == [1.0, 1.0]
    with pytest.raises(ValueError, match="max_events"):
        _decode(router, [GOLDEN_V1, GOLDEN_V1], max_events=1)
    with pytest.raises(ValueError, match="max_events"):
        _decode(router, [GOLDEN_V1], max_events=0)
    with pytest.raises(ValueError, match="unsigned"):
        CompactPilot([1.5])
    with pytest.raises(ValueError, match="unsigned"):
        CompactPilot([True])
    with pytest.raises(ValueError, match="directory size"):
        CompactPilot([KEY], initial_size=1.0)
    with pytest.raises(ValueError, match="risk_mode"):
        GpuQuoteBars(range(3), risk_mode="unknown")
    slots, lens = to_slots([GOLDEN_V1])
    with pytest.raises(ValueError, match="buffer"):
        decode_packets(
            slots, lens.astype(cp.int64), midnight_ns=MIDNIGHT, universe=1, router=router
        )
    lens[0] = slots.shape[1] + 1
    framed = decode_packets(slots, lens, midnight_ns=MIDNIGHT, universe=1, router=router)
    assert framed.status.tolist() == [1]
    stale = _decode(router, [bytes(bad), GOLDEN_V1], keep=[False, True], max_events=2)
    assert len(stale.columns["bid"]) == stale.total_events == 1
    with pytest.raises(ValueError, match="null"):
        CompactPilot([2**64 - 1])
    broken = CompactPilot([KEY, KEY], initial_size=1)
    with pytest.raises(RuntimeError, match="construction"):
        broken.reload(10)
    assert _decode(broken, [GOLDEN_V1]).status.tolist() == [0]


def test_reserved_suffix_cannot_be_displaced_by_explicit_updates():
    router = CompactPilot([KEY, 11, 22], initial_size=2, capacity=4)
    original = router.snapshot()
    for change in (dict(add=[33]), dict(retire=[11])):
        with pytest.raises(ValueError, match="reserved suffix"):
            router.reload(10, **change)
        assert router.snapshot() is original
    assert router.reload(10).tolist() == [2]
    assert router.reload(20, retire=[11], add=[33]).tolist() == [1]
    out = _decode(router, [_packet(19, 11, 33, 22)])
    assert out.status.tolist() == [0]
    np.testing.assert_array_equal(out.columns["symbol_id"].get(), [1, 1, 2])


def test_rejected_reloads_preserve_holes_and_survivors():
    router = CompactPilot([KEY, 11, 22, 33], capacity=5)
    router.reload(10, retire=[33, 11])
    epoch = router.snapshot()
    assert epoch.after.count == 2
    for seq, retire, add in (
        (9, [], [44]),  # cutover must advance
        (10, [], [44]),
        (11, [11], []),  # already retired
        (11, [22, 22], []),
        (11, [22], [22]),
        (11, [KEY, 22], []),  # empty directory
        (11, [], [44, 55, 66, 77]),  # over capacity
    ):
        with pytest.raises(ValueError):
            router.reload(seq, retire=retire, add=add)
        assert router.snapshot() is epoch
    for add in ([22], [44, 44]):
        with pytest.raises(RuntimeError, match="construction"):
            router.reload(20, add=add)
        assert router.snapshot() is epoch
    np.testing.assert_array_equal(router.reload(20, add=[44, 55, 66]), [1, 3, 4])
    out = _decode(
        router,
        [_packet(9, KEY), _packet(10, KEY, 22), _packet(12, 11), _packet(20, 66, 22, 55, 44, KEY)],
    )
    # A surviving key in a packet older than both retained images also fails closed.
    assert out.status.tolist() == [2, 0, 2, 0]
    assert out.unknown == 1 and out.additions == 3
    np.testing.assert_array_equal(out.columns["symbol_id"].get(), [0, 2, 4, 2, 3, 1, 0])


def test_concurrent_publish_and_decode_keep_snapshots_alive(monkeypatch):
    router = CompactPilot([KEY, 11, 22])
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        assert not sys._is_gil_enabled()
    original = router.snapshot()
    pinned = SimpleNamespace(capacity=router.capacity, snapshot=lambda: original)
    device = cp.cuda.runtime.getDevice()
    ready = Barrier(4, timeout=60)
    publish = _library().publish

    def publish_together(*args):
        # Ensure both writers built from the same snapshot before either publishes.
        ready.wait()
        return publish(*args)

    def writer(key):
        with cp.cuda.Device(device), cp.cuda.Stream(non_blocking=True):
            try:
                ids = router.reload(10, retire=[11], add=[key])
            except ValueError as exc:
                assert "changed during reload" in str(exc)
                return None
            assert ids.tolist() == [1]
            return key

    def reader():
        with cp.cuda.Device(device), cp.cuda.Stream(non_blocking=True):
            ready.wait()
            for _ in range(8):
                out = _decode(router, [_packet(10, KEY, 22)])
                assert out.status.tolist() == [0]
                np.testing.assert_array_equal(out.columns["symbol_id"].get(), [0, 2])

    with monkeypatch.context() as patch:
        patch.setattr(_library(), "publish", publish_together)
        with ThreadPoolExecutor(max_workers=4) as pool:
            writers = [pool.submit(writer, key) for key in (33, 44)]
            readers = [pool.submit(reader) for _ in range(2)]
            results = [future.result() for future in writers]
            for future in readers:
                future.result()
    assert results.count(None) == 1
    winner = next(key for key in results if key is not None)
    loser = 44 if winner == 33 else 33
    assert router.snapshot().number == 1
    out = _decode(router, [_packet(10, winner), _packet(11, loser)])
    assert out.status.tolist() == [0, 2] and out.additions == 1
    router.reload(20, retire=[winner], add=[55])
    # Epoch zero has left the router. Its pinned snapshot still owns the native table.
    out = _decode(pinned, [_packet(1, 11, KEY, 22)])
    assert out.status.tolist() == [0]
    np.testing.assert_array_equal(out.columns["symbol_id"].get(), [1, 0, 2])


def test_replay_reuses_only_an_identical_mapping_and_schedule():
    decoder = GpuSbeDecoder()

    def prepare(keys, boundary):
        decoder.prepare(
            SimpleNamespace(
                wire_version=1,
                instrument_keys=np.asarray(keys, np.uint64),
                initial_size=2,
                reload_sequence=boundary,
            )
        )
        return decoder._router

    first = prepare([KEY, 1, 2], 3)
    assert prepare([KEY, 1, 2], 3) is first
    reordered = prepare([1, KEY, 2], 3)
    assert reordered is not first
    assert _decode(reordered, [_packet(1, KEY)]).columns["symbol_id"].get().tolist() == [1]
    moved = prepare([1, KEY, 2], 4)
    assert moved is not reordered
    assert _decode(moved, [_packet(3, 2), _packet(4, 2)]).status.tolist() == [2, 0]


@pytest.mark.slow
def test_all_option_book_ids_before_and_after_reload():
    initial, additions = 1_500_000, 30_000
    assert select_layout(initial, 24 << 20) == "Split12"
    assert select_layout(initial, 64 << 20) == "Packed16"
    keys = np.asarray(sparse_directory(0, 1500, additions)[1], np.uint64)
    router = CompactPilot(keys, initial_size=initial)
    assert len(keys) == initial + additions
    for epoch, size in enumerate((initial, len(keys))):
        if epoch:
            router.reload(initial + 1)
        for first in range(0, size, 100_000):
            chunk = keys[first : min(first + 100_000, size)]
            n = len(chunk) // 25
            slots = np.zeros((n, SLOT_BYTES), np.uint8)
            packet = _packet(1, *chunk[:25])
            slots[:, : len(packet)] = np.frombuffer(packet, np.uint8)
            slots[:, 8:16].view("<u8")[:, 0] = 1 + epoch * initial + first + 25 * np.arange(n)
            slots[:, 24 : len(packet)].view(sbe.ENTRY_DTYPE_V1)["InstrumentKey"] = chunk.reshape(
                n, 25
            )
            out = decode_packets(
                cp.asarray(slots),
                cp.full(n, len(packet), cp.int32),
                midnight_ns=MIDNIGHT,
                universe=len(keys),
                router=router,
            )
            assert not out.status.any() and out.unknown == 0
            np.testing.assert_array_equal(
                out.columns["symbol_id"].get(), np.arange(first, first + len(chunk))
            )
