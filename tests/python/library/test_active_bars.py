# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sparse bars gather only observed BookIds, retaining the dense estimator's history."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from library.test_bars import event

from holoscan_finance.analytics.rolling import RollingRisk
from holoscan_finance.marketdata.bar_builder import BarBuilder
from holoscan_finance.marketdata.gpu_bars import GpuReplayBatch
from holoscan_finance.marketdata.gpu_sbe import columns_from_events
from holoscan_finance.marketdata.records import CONDITION, HALTED, TRADE, ReplayBatch
from holoscan_finance.settings import BarSettings
from holoscan_finance.validation.checkers import BarsChecker

HIGH = 70_000
SETTINGS = BarSettings(window_seconds=25, stale_seconds=10, min_bars=2)


def host(a):
    return a if isinstance(a, np.ndarray) else a.get()


def packets(rows, start, backend):
    batches = [ReplayBatch(row, 1, i * 10, i) for i, row in enumerate(rows, start)]
    if backend == "cpu":
        return batches
    n = len(rows)
    seq = np.arange(start, start + n, dtype=np.uint64)
    recv = np.array([b.recv_wall_ns for b in batches])
    return [
        GpuReplayBatch(
            columns_from_events(np.concatenate(rows)),
            1,
            seq,
            np.ones(n, np.int32),
            np.arange(n),
            recv,
            int(recv[-1]),
        )
    ]


@pytest.mark.parametrize("backend", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_compact_window_follows_active_books_and_preserves_old_windows(backend):
    directory = SimpleNamespace(symbols=range(HIGH + 1), generation=1)
    dense = BarBuilder(SETTINGS, backend=backend)
    sparse = BarBuilder(SETTINGS, backend=backend, risk_mode="sparse-topk")
    for b in (dense, sparse):
        b.reset(directory)

    # Include a late event, a gap, a halt and a long jump.
    stream = [
        [event(1, symbol=HIGH), event(1, 110, symbol=HIGH), event(1, symbol=3)],
        [event(6, 115, symbol=HIGH), event(7, 48, TRADE, symbol=3)],
        [event(11, 116, symbol=HIGH), event(16, 117, symbol=HIGH)],
        [event(1), event(21, symbol=6), event(21, symbol=7)],
        [event(26, symbol=8), event(26, kind=CONDITION, flags=HALTED, symbol=3)],
        [event(31, symbol=9), event(31, symbol=HIGH)],
        [event(36, symbol=HIGH), event(41, symbol=HIGH), event(46, symbol=6)],
        [event(51, 111, symbol=HIGH)],
        [event(91, symbol=6), event(96, symbol=9)],
    ]
    start = 1
    first = None
    checker = BarsChecker()
    for j, rows in enumerate(stream):
        if j == 6:
            start += 2
        batches = packets(rows, start, backend)
        start += len(rows)
        whole = dense.observe(batches)
        compact = sparse.observe(batches)
        assert dense.expected == sparse.expected == start
        assert (whole is None) == (compact is None)
        if compact is None:
            continue
        assert compact.universe == HIGH + 1 and whole.book_ids is None
        checker.left(compact)
        checker.right(whole)
        ids = host(compact.book_ids)
        assert ids.dtype == np.uint32 and len(np.unique(ids)) == len(ids) <= 6
        np.testing.assert_array_equal(whole.times, compact.times)
        np.testing.assert_array_equal(host(whole.rows)[:, ids], host(compact.rows))
        assert whole.recv_ns == compact.recv_ns
        for a, b in zip(dense.engine.marks, sparse.engine.marks, strict=True):
            np.testing.assert_array_equal(host(a)[ids], host(b))
        if first is None:
            assert set(ids) == {HIGH, 3}
            first = compact
            original = np.stack([host(part) for part in first.parts])
            ref = SimpleNamespace(
                directory=directory, closed_bars=lambda: (whole.times, host(whole.rows))
            )
            assert checker.compare_reference(ref, [compact])["max_ulps"] == 0
            swapped = replace(compact, book_ids=ids[::-1])
            assert not checker.compare_reference(ref, [swapped])["nan_pattern_equal"]
        else:
            np.testing.assert_array_equal(host(first.book_ids), ids[:2])
            np.testing.assert_array_equal(np.stack([host(part) for part in first.parts]), original)

    assert dense.sequence_gaps == sparse.sequence_gaps == 2
    result = checker.summary()
    assert result["times_equal"] and result["nan_pattern_equal"] and result["max_ulps"] == 0
    assert sparse.engine.late_events == 1 and sparse.engine.events == sum(map(len, stream)) - 1
    np.testing.assert_array_equal(dense.engine.counts(), sparse.engine.counts())
    for a, b in zip(dense.engine.symbol_arrays(), sparse.engine.symbol_arrays(), strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(sparse.engine.active.closed) == 6
    assert sparse.engine.active.capacity == 8


@pytest.mark.gpu
def test_one_column_per_book_across_blocks_after_strike_additions():
    # 257 books spill one block. Each block contends for the same high BookIds.
    universe = 1_530_000
    sparse = BarBuilder(SETTINGS, backend="gpu", risk_mode="sparse-topk")
    sparse.reset(SimpleNamespace(symbols=("",) * universe, generation=1))
    ids = np.arange(universe - 257, universe, dtype=np.uint32)
    start = 1
    for step in range(4):
        rows = np.repeat(event(1 + step * 5), 16 * len(ids))
        rows["symbol_id"] = np.tile(ids, 16)
        mid = np.arange(len(rows)) + 100.0 + step
        rows["bid"] = rows["ask"] = mid
        batch = GpuReplayBatch(
            columns_from_events(rows),
            1,
            np.array([start]),
            np.array([len(rows)]),
            np.array([0]),
            np.array([0]),
            0,
        )
        window = sparse.observe([batch])
        start += len(rows)
    np.testing.assert_array_equal(np.sort(host(window.book_ids)), ids)
    order = np.argsort(host(window.book_ids))
    np.testing.assert_array_equal(host(sparse.engine.marks[-1])[order], mid[-len(ids) :] - 1)
    assert sparse.engine.events == len(rows) * 4
    assert window.rows.shape == (2, len(ids))


@pytest.mark.parametrize("backend", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_per_root_bars_and_risk_follow_the_current_directory(backend):
    if backend == "cpu":
        pytest.importorskip("scipy")
    bars = BarBuilder(SETTINGS, backend=backend, risk_mode="per-root-topk")
    risk = RollingRisk(
        backend=backend,
        risk_mode="per-root-topk",
        per_root_k=1,
        min_interval_ns=0,
    )
    risk.start()
    try:
        # The last contract belongs to the first root, despite the other
        # underlying in the middle. The new generation changes that mapping.
        for generation, root in enumerate(("AAA", "CCC"), start=1):
            symbols = (
                "AAA   270115C00050000",
                "BBB   270115P00060000",
                f"{root}   270115P00060000",
            )
            bars.reset(SimpleNamespace(symbols=symbols, generation=generation))
            rows = [
                event(1 + t * 5, 100 + (i + 1) * (t % 2), symbol=i)
                for t in range(5)
                for i in (1, 2, 0)
            ]
            batches = [replace(b, generation=generation) for b in packets(rows, 1, backend)]
            window = bars.observe(batches)
            bars.synchronize()
            risk.offer(window)
            result = risk.poll().result
            assert isinstance(result["annual_vol"], np.ndarray)
            assert not window.root_ids.flags.writeable
            np.testing.assert_array_equal(result["eligible_indices"], [0, 1, 2])
            np.testing.assert_array_equal(
                result["covariance_indices"], [1, 2] if generation == 1 else [0, 1, 2]
            )
    finally:
        risk.stop()
