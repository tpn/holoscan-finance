# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sparse risk on changing active columns and at the top-K boundary."""

import time

import numpy as np
import pytest

from holoscan_finance.analytics.rolling import RollingRisk
from holoscan_finance.marketdata import sparse_risk
from holoscan_finance.marketdata.covariance import CovarianceEngine
from holoscan_finance.payloads import BarWindow
from holoscan_finance.tools.risk_bench import oracle_agrees

BACKENDS = ("cpu", pytest.param("gpu", marks=pytest.mark.gpu))


def sparse(backend, k=24):
    if backend == "cpu":
        pytest.importorskip("scipy")
    return CovarianceEngine(backend, risk_mode="sparse-topk", topk_cov=k)


@pytest.mark.parametrize("backend", BACKENDS)
def test_active_growth_and_changing_selection_match_dense(backend):
    """Every active book has volatility, only K have covariance, ties follow BookId."""
    rng = np.random.default_rng(17)
    width, k = 1024, 35
    rows = rng.normal(0, 0.001, size=(130, width))
    ids = rng.permutation(width)
    # Equal scores at both selection boundaries, a flat book, halts and
    # additions. The high-volatility group later leaves the window.
    rows[:20, ids[:50]] = 10 * rows[:20, ids[0], None]
    rows[20:60, ids[:50]] = rows[20:60, ids[0], None]
    rows[:, ids[51]] = 0
    rows[15:18, ids[60:67]] = np.nan
    rows[:60, ids[500:]] = np.nan
    observed, dense = sparse(backend, k), CovarianceEngine(backend)
    xp = observed.xp
    for start, end in ((0, 20), (0, 60), (1, 61), (4, 64), (25, 85), (60, 120), (63, 123)):
        w = rows[start:end]
        times = np.arange(start, end)
        active = ids[:500] if end <= 60 else ids
        parts = tuple(xp.asarray(row[active]) for row in w)
        result = observed.update(
            None,
            times,
            parts=parts,
            book_ids=xp.asarray(active, dtype=xp.uint32),
            universe=width,
            return_matrix=True,
        )
        want = dense.update(w, times)
        assert result["method"] == want["method"]
        assert result["active"] == len(active)
        assert result["universe"] == width
        assert result["eligible"] > k
        assert result["pairs"] == k * (k - 1) // 2
        np.testing.assert_array_equal(result["eligible_indices"], want["eligible_indices"])
        np.testing.assert_array_equal(result["heatmap_indices"], want["heatmap_indices"])
        if backend == "gpu":
            for key in ("annual_vol", "heatmap"):
                assert np.asarray(result[key]).tobytes() == np.asarray(want[key]).tobytes(), key
        assert oracle_agrees(w, result, 5)
        cov = np.cov(w[:, result["covariance_indices"]], rowvar=False)
        np.testing.assert_allclose(result["matrix"], cov, rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_empty_single_and_sparse_directory(backend):
    risk = sparse(backend)
    times = np.arange(4)
    for width in (0, 1, 8):
        rows = np.zeros((4, width))
        if width:
            rows[-1, -1] = 0.01
        result = risk.update(
            rows,
            times,
            book_ids=np.arange(1_500_000 - width, 1_500_000),
            universe=1_500_000,
            force_rebuild=True,
        )
        np.testing.assert_array_equal(result["eligible_indices"], [1_499_999] if width else [])
        assert result["mean_correlation"] is None
        assert result["pairs"] == 0
        assert risk._core.state.shape == (3, width)


@pytest.mark.parametrize("backend", BACKENDS)
def test_changed_window_bad_ids_nonfinite_and_rebuild_bound(backend, monkeypatch):
    risk = sparse(backend)
    rows = np.random.default_rng(42).normal(size=(22, 64))
    times = np.arange(22)
    ids = np.arange(64)
    with pytest.raises(ValueError, match="book ids"):
        risk.update(rows[:20], times[:20], book_ids=ids // 2)
    with pytest.raises(ValueError, match="book ids"):
        risk.update(rows[:20], times[:20], book_ids=ids + 1)
    bad = rows[:20].copy()
    bad[0, 1] = np.inf
    with pytest.raises(ValueError, match="finite-or-NaN"):
        risk.update(bad, times[:20])
    risk.update(rows[:20], times[:20])
    with pytest.raises(ValueError, match="completed bars changed"):
        risk.update(rows[2:22], times[1:21])
    assert risk.update(rows[1:21], times[1:21])["method"] == "incremental"
    monkeypatch.setattr(sparse_risk, "MAX_RETIRED_BYTES", 0)
    result = risk.update(rows[2:22], times[2:22])
    assert result["method"] == "rebuild"
    assert risk._core.retired == 0


def test_topk_and_mode_are_validated():
    for k in (0, 23, 2049):
        with pytest.raises(ValueError, match="24..2048"):
            CovarianceEngine(risk_mode="sparse-topk", topk_cov=k)
    with pytest.raises(ValueError, match="risk_mode"):
        RollingRisk(risk_mode="bad")


def test_process_cpu_tunes_only_topk_and_keeps_compact_ids():
    pytest.importorskip("scipy")
    pytest.importorskip("threadpoolctl")
    rows = np.random.default_rng(13).normal(size=(21, 100))
    ids = np.arange(9000, 9100)
    risk = RollingRisk(
        backend="cpu",
        executor="process",
        risk_mode="sparse-topk",
        topk_cov=24,
        cpu_threads=1,
        min_interval_ns=0,
    )
    risk.start()
    try:
        risk.prepare(1_500_000, wait=True)
        assert risk._tuning.result["width"] == 24
        for start in range(2):
            window = BarWindow(
                tuple(rows[start : start + 20]),
                np.arange(start, start + 20),
                1,
                start + 20,
                0,
                book_ids=ids,
                universe=1_500_000,
            )
            risk.offer(window)
            deadline = time.monotonic() + 30
            while (update := risk.poll()) is None:
                assert not risk.stats.error and time.monotonic() < deadline
                time.sleep(0.002)
            np.testing.assert_array_equal(update.result["eligible_indices"], ids)
            assert len(update.result["covariance_indices"]) == 24
            assert update.result["method"] == ("incremental" if start else "rebuild")
    finally:
        risk.stop()


@pytest.mark.parametrize("backend", BACKENDS)
def test_supplied_variance_cannot_admit_missing_histories(backend):
    risk = sparse(backend)
    rows = np.random.default_rng(7).normal(size=(5, 50))
    rows[1, :3] = np.nan
    scores = risk.xp.ones(50)
    result = risk.update(rows, np.arange(5), observed_variance=scores)
    assert bool((scores == 1).all())
    np.testing.assert_array_equal(result["eligible_indices"], np.arange(3, 50))
    np.testing.assert_array_equal(result["covariance_indices"], np.arange(3, 27))


@pytest.mark.gpu
def test_host_parts_reuse_uploads_but_check_replacements(monkeypatch):
    import cupy as cp

    risk = sparse("gpu")
    rows = tuple(np.random.default_rng(0).normal(size=(8, 40)))
    times = np.arange(8)
    risk.update(None, times[:6], parts=rows[:6])
    uploads = []
    original = cp.asarray

    def record(obj, *args, **kwargs):
        if isinstance(obj, np.ndarray) and obj.shape == (40,):
            uploads.append(obj)
        return original(obj, *args, **kwargs)

    monkeypatch.setattr(cp, "asarray", record)
    result = risk.update(None, times[1:7], parts=rows[1:7])
    assert len(uploads) == 1 and uploads[0] is rows[6]
    assert oracle_agrees(np.stack(rows[1:7]), result, 5)
    changed = (rows[2] + 1, *rows[3:])
    with pytest.raises(ValueError, match="completed bars changed"):
        risk.update(None, times[2:], parts=changed)
    assert risk.update(None, times[2:], parts=rows[2:])["method"] == "incremental"
