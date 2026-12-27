# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend equivalence on shuffled active books, exact ties and ragged roots."""

import numpy as np
import pytest

from holoscan_finance.marketdata import _cccl_topk, _coop_topk
from holoscan_finance.marketdata.covariance import CovarianceEngine, symbol_roots
from holoscan_finance.tools import risk_bench

BACKENDS = [
    "numpy",
    pytest.param("cupy", marks=pytest.mark.gpu),
    pytest.param("cccl", marks=pytest.mark.gpu),
    pytest.param("coop", marks=pytest.mark.gpu),
]


def engine(backend, per_root, **kwargs):
    mode = "per-root-topk" if per_root else "sparse-topk"
    if backend == "numpy":
        pytest.importorskip("scipy")
        return CovarianceEngine("cpu", risk_mode=mode, **kwargs)
    if backend == "cccl":
        import cupy as cp

        if per_root and int(cp.cuda.Device().compute_capability) < 90:
            pytest.skip("deterministic CUB batches need SM 90 or later")
        if not _cccl_topk.compatible(cp.cuda.Device().id, per_root):
            pytest.skip("optional CUB selector unavailable")
    if backend == "coop" and not _coop_topk.available():
        pytest.skip("optional cuda.coop.cutlass not installed")
    return CovarianceEngine("gpu", risk_mode=mode, topk_backend=backend, **kwargs)


@pytest.mark.parametrize("backend", BACKENDS)
def test_boundary_ties_survive_reordering_and_slides(backend):
    # Every root has 320 identical winners. The 256th global slot and the
    # eighth slot in every root both land strictly inside a tie.
    n = 40 * 320
    ids = np.random.default_rng(0).permutation(n).astype(np.uint32)
    roots = np.arange(n) // 320
    rows = np.broadcast_to(np.array([0.5, -0.5] * 4)[:, None], (8, n)).copy()
    for stratified in [True] if backend == "coop" else [False, True]:
        risk = engine(backend, stratified, root_ids=roots)
        for start in range(3):
            if start == 2:
                ids[:] = ids[::-1]
            result = risk.update(
                rows[start : start + 6],
                np.arange(start, start + 6),
                book_ids=ids,
                return_matrix=True,
            )
            if start == 0:
                plan = risk._core.plan
            else:
                assert (risk._core.plan is plan) == (start == 1)
            assert result["topk_backend"] == backend
            assert result["method"] == ("incremental" if start == 1 else "rebuild")
            for key in ("eligible_indices", "annual_vol", "covariance_indices", "heatmap"):
                assert isinstance(result[key], np.ndarray)
            np.testing.assert_array_equal(result["eligible_indices"], np.arange(n))
            want = np.flatnonzero(np.arange(n) % 320 < 8)[:256] if stratified else np.arange(256)
            np.testing.assert_array_equal(result["covariance_indices"], want)
            np.testing.assert_array_equal(result["heatmap_indices"], want[:24])
            np.testing.assert_allclose(result["matrix"], 0.3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("limit", [1, 8, 32])
def test_stratified_cap_ragged_and_masked_roots(backend, limit):
    # Append strikes after the initial directory. Root 0 dominates the scores.
    roots = np.r_[np.repeat(np.arange(6), [1000, 510, 400, 5, 6, 1]), np.zeros(20, int)]
    n = len(roots)
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(7, n))
    rows[:, roots == 0] *= 100
    rows[0, roots == 2] = np.nan
    rows[:, 100:120] = 0
    rows[:, 1000:1400] = np.array([4, -4, 4, -4, 4, -4, 4])[:, None]
    ids = rng.permutation(n)
    risk = engine(backend, True, per_root_k=limit, root_ids=roots)
    result = risk.update(rows[:, ids], np.arange(7), book_ids=ids, return_matrix=True)
    var = np.var(rows, axis=0, ddof=1)
    eligible = np.flatnonzero(np.isfinite(var) & (var > 1e-20))
    order = eligible[np.lexsort((eligible, -var[eligible]))]
    winners = np.concatenate([order[roots[order] == i][:limit] for i in range(6)])
    ranked = winners[np.lexsort((winners, -var[winners]))]
    np.testing.assert_array_equal(result["covariance_indices"], np.sort(winners))
    np.testing.assert_array_equal(result["heatmap_indices"], ranked[:24])
    np.testing.assert_array_equal(result["eligible_indices"], eligible)
    np.testing.assert_allclose(result["matrix"], np.cov(rows[:, np.sort(winners)].T))
    assert result["topk_backend"] == backend


def test_root_options_and_oracle():
    pytest.importorskip("scipy")
    pytest.importorskip("threadpoolctl")
    np.testing.assert_array_equal(symbol_roots(["AA", "BB", "AA    270115C00050000"]), [0, 1, 0])
    for k in (0, 33, True, 8.5):
        with pytest.raises(ValueError, match="per_root_k"):
            CovarianceEngine(risk_mode="per-root-topk", per_root_k=k)
    with pytest.raises(ValueError, match="root_ids"):
        engine("numpy", True, root_ids=[1, 2]).update(np.eye(3), np.arange(3))
    with pytest.raises(ValueError, match="coop"):
        CovarianceEngine(risk_mode="sparse-topk", topk_backend="coop")
    for mode in ("sparse-topk", "per-root-topk"):
        args = ["--risk-mode", mode, "--sizes", "500", "--boundary-ties", "--check"]
        args += [
            "--backends",
            "cpu",
            "--cpu-threads",
            "1",
            "--windows",
            "2",
            "--strikes-per-root",
            "12",
        ]
        assert risk_bench.main(args) == 0


@pytest.mark.gpu
def test_auto_falls_back_for_an_incompatible_module(monkeypatch):
    import cupy as cp

    def unavailable(*args):
        raise cp.cuda.runtime.CUDARuntimeError(209)  # cudaErrorNoKernelImageForDevice

    rows = np.random.default_rng(5).normal(size=(4, 50))
    monkeypatch.setattr(_cccl_topk, "available", lambda batched: True)
    monkeypatch.setattr(_cccl_topk, "global_topk", unavailable)
    monkeypatch.setattr(_cccl_topk, "batched_topk", unavailable)
    _cccl_topk.compatible.cache_clear()
    try:
        for mode in ("sparse-topk", "per-root-topk"):
            risk = CovarianceEngine("gpu", risk_mode=mode)
            result = risk.update(rows, np.arange(4))
            assert result["topk_backend"] == "cupy"
            assert risk_bench.oracle_agrees(rows, result, 5)
            forced = CovarianceEngine("gpu", risk_mode=mode, topk_backend="cccl")
            with pytest.raises(RuntimeError, match="cccl Top-K unavailable"):
                forced.update(rows, np.arange(4))
    finally:
        _cccl_topk.compatible.cache_clear()
