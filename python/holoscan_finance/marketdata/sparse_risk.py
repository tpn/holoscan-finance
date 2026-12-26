# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Active-book moments and the covariance of the highest-variance eligible books.

The diagonal, totals and peak follow the dense engine's signed updates. Selecting
different books each window makes a sliding K x K matrix insufficient: a pair
entering the heatmap for the first time must inherit the same rounding as a pair
that never left it. Keep the immutable bars since the last rebuild and replay
their signed updates only for the selected pairs. Rebuild early when retired bars
reach the memory bound. Active columns append on first sight. A bar predating
a column has an implicit missing return for it.
"""

from __future__ import annotations

import functools
import time

import numpy as np

from ._risk_kernels import CANCEL, HEATMAP, PROBES
from .covariance import _CHANGED, _INVALID, REBUILD_EVERY, slide

MAX_RETIRED_BYTES = 512 << 20

# The update uses explicit FMA like rank_update. Everything else, in particular
# the two-pass observed variance, follows colstats (--fmad=false).
_KERNELS = r"""
struct Row {
    const double* data;
    long long width;
    __device__ double read(int j) const {
        return j < width ? data[j] : nan("");
    }
};

extern "C" __global__ void moments(const Row* rows, int n, int width,
        const Row* old, int expired, int added, int previous,
        const double* state, double* next, double* obs, int given,
        int* flags, double limit) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width) return;
    double total = j < previous ? state[j] : 0.0;
    double diag = j < previous ? state[previous+j] : 0.0;
    double peak = j < previous ? state[2*previous+j] : 0.0;
    for (int t = 0; t < expired; ++t) {
        const double x = old[t].read(j);
        if (!isnan(x)) {
            total -= x;
            diag = fma(x, -x, diag);
        }
    }
    double sum = 0.0;
    for (int t = 0; t < n; ++t) {
        const double x = rows[t].read(j);
        sum += x;
        if (t < n-added) {
            const double y = old[t+expired].read(j);
            if (!(x == y || (isnan(x) && isnan(y)))) atomicOr(flags, 1);
        } else if (!isnan(x)) {
            total += x;
            diag = fma(x, x, diag);
            peak = fmax(peak, x*x);
        }
    }
    if (!given) {
        const double mean = sum/n;
        double ss = 0.0;
        for (int t = 0; t < n; ++t) {
            const double x = rows[t].read(j) - mean;
            ss += x*x;
        }
        obs[j] = ss/(n-1);
    }
    if (!(isfinite(total) && isfinite(diag))) atomicOr(flags, 2);
    if (isfinite(obs[j]) && obs[j] > 1e-20 && peak > limit*diag) atomicOr(flags, 4);
    next[j] = total;
    next[width+j] = diag;
    next[2*width+j] = peak;
}

extern "C" __global__ void pairs(const Row* log, const int* signs, int count,
        const long long* cols, int k, double* c) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= k*k) return;
    const int i = cols[p/k], j = cols[p%k];
    double acc = 0.0;
    for (int t = 0; t < count; ++t) {
        double x = log[t].read(i), y = log[t].read(j);
        if (!isnan(x) && !isnan(y)) acc = fma(x, signs[t]*y, acc);
    }
    c[p] = acc;
}
"""


@functools.cache
def _kernels(device):
    import cupy as cp

    mod = cp.RawModule(code=_KERNELS, options=("--fmad=false",))
    return mod.get_function("moments"), mod.get_function("pairs")


def _pointers(cp, parts):
    return cp.asarray([(p.data.ptr, len(p)) for p in parts], dtype=cp.int64)


def _cpu_update(c, rows, expired):
    from scipy.linalg.blas import dgemm

    if not len(rows):
        return c
    x = np.nan_to_num(rows, nan=0.0, posinf=np.inf, neginf=-np.inf)
    y = x.copy()
    y[:expired] *= -1
    return dgemm(1.0, x.T, y, beta=1.0, c=c, overwrite_c=1)


def _cpu_moments(parts, old, expired, added, state, obs):
    """Use the dense CPU engine's BLAS update on fixed-size diagonal tiles."""
    rows = np.stack(parts)
    n, width = rows.shape
    shared = n - added
    previous = state.shape[1]
    fresh = np.zeros((3, width))
    fresh[:, :previous] = state
    delta = np.full((expired + added, width + 1), np.nan)
    for t, row in enumerate(old[:expired]):
        delta[t, : len(row)] = row
    for t, row in enumerate(old[expired:]):
        if (
            not np.array_equal(row, rows[t, : len(row)], equal_nan=True)
            or not np.isnan(rows[t, len(row) :]).all()
        ):
            raise ValueError(_CHANGED)
    delta[expired:, :width] = rows[shared:]
    delta[:, width] = 1
    for start in range(0, width, 64):
        stop = min(start + 64, width)
        size = stop - start
        c = np.zeros((size + 1, size + 1), order="F")
        np.fill_diagonal(c, fresh[1, start:stop])
        c[:size, -1] = fresh[0, start:stop]
        c = _cpu_update(c, delta[:, [*range(start, stop), width]], expired)
        fresh[0, start:stop] = c[:size, -1]
        fresh[1, start:stop] = c.diagonal()[:size]
    with np.errstate(invalid="ignore", over="ignore"):
        if added:
            peak = np.nan_to_num(rows[shared:], nan=0.0) ** 2
            np.maximum(fresh[2], peak.max(axis=0), out=fresh[2])
        if obs is None:
            obs = np.var(rows, axis=0, ddof=1)
    moving = np.isfinite(obs) & (obs > 1e-20)
    cancel = (moving & (fresh[2] > CANCEL * fresh[1])).any()
    if not np.isfinite(fresh).all():
        raise ValueError(_INVALID)
    return fresh, obs, cancel


class SparseRisk:
    """Compact column index, O(active) moments and at most K x K pairs."""

    def __init__(self, xp, annualize, topk):
        self.xp, self.annualize, self.topk = xp, annualize, topk
        self.width = None
        if xp is not np:
            self.moments, self.pairs = _kernels(xp.cuda.Device().id)
        self.reset()

    def reset(self):
        self.ids = self.times = self.state = None
        self.parts, self.log = (), []
        self.calls = self.retired = 0

    def _moments(self, parts, step, obs):
        xp = self.xp
        n, width = len(parts), len(parts[0])
        expired, added = (0, n) if step is None else step
        old = () if step is None else self.parts
        state = xp.empty((3, 0)) if step is None else self.state
        if xp is np:
            return _cpu_moments(parts, old, expired, added, state, obs)
        given = obs is not None
        if not given:
            obs = xp.empty(width)
        next_state = xp.empty((3, width))
        flags = xp.zeros(1, xp.int32)
        if width:
            self.moments(
                ((width + 255) // 256,),
                (256,),
                (
                    _pointers(xp, parts),
                    np.int32(n),
                    np.int32(width),
                    _pointers(xp, old),
                    np.int32(expired),
                    np.int32(added),
                    np.int32(state.shape[1]),
                    state,
                    next_state,
                    obs,
                    np.int32(given),
                    flags,
                    np.float64(CANCEL),
                ),
            )
        flag = int(flags.get()[0])
        if flag & 1:
            raise ValueError(_CHANGED)
        if flag & 2:
            raise ValueError(_INVALID)
        return next_state, obs, flag & 4

    def _block(self, log, selected):
        """Signed second moments for K named columns since the last rebuild."""
        xp, k = self.xp, len(selected)
        if not k:
            return xp.empty((0, 0))
        if xp is np:
            # Keep the trailing totals column of the dense BLAS operation.
            c = np.zeros((k + 1, k + 1), order="F")
            for removed, added in log:
                rows = np.zeros((len(removed) + len(added), k + 1))
                rows[:, k] = 1.0
                for t, row in enumerate(removed + added):
                    keep = selected < len(row)
                    rows[t, :k][keep] = row[selected[keep]]
                c = _cpu_update(c, rows, len(removed))
            return c[:k, :k].T
        refs, signs = [], []
        for removed, added in log:
            refs.extend(removed + added)
            signs.extend([-1] * len(removed) + [1] * len(added))
        c = xp.empty((k, k))
        self.pairs(
            ((k * k + 255) // 256,),
            (256,),
            (
                _pointers(xp, refs),
                xp.asarray(signs, dtype=xp.int32),
                np.int32(len(refs)),
                xp.ascontiguousarray(selected, dtype=xp.int64),
                np.int32(k),
                c,
            ),
        )
        return c

    def update(
        self,
        source,
        times,
        width,
        *,
        is_parts,
        book_ids,
        universe,
        force_rebuild,
        observed_variance,
        return_matrix,
    ):
        xp = self.xp
        started = time.perf_counter()
        n = len(times)
        parts = tuple(xp.ascontiguousarray(xp.asarray(p, dtype=xp.float64)) for p in source)
        universe = width if universe is None else universe
        step = None
        if not force_rebuild and self.times is not None and self.calls % REBUILD_EVERY:
            step = slide(self.times, times)
        if book_ids is None:
            if universe != width:
                raise ValueError("compact columns require book_ids")
            ids = order = xp.arange(width)
            if self.width != width or self.ids is not None:
                step = None
        else:
            ids = xp.asarray(book_ids)
            if ids.shape != (width,) or ids.dtype.kind not in "iu":
                raise ValueError("one integer book id per active column is required")
            order = xp.argsort(ids)
            ordered = ids[order]
            if width and (
                int(ordered[0]) < 0
                or int(ordered[-1]) >= universe
                or bool((ordered[1:] == ordered[:-1]).any())
            ):
                raise ValueError("book ids must be unique and inside the universe")
            if step and (self.ids is None or not xp.array_equal(ids[: self.width], self.ids)):
                step = None
        if step and self.retired + sum(p.nbytes for p in self.parts[: step[0]]) > MAX_RETIRED_BYTES:
            step = None
        obs = None
        if observed_variance is not None:
            obs = xp.ascontiguousarray(xp.asarray(observed_variance, dtype=xp.float64))
            if obs.shape != (width,):
                raise ValueError("observed_variance needs one value per active instrument")
        state, obs, cancel = self._moments(parts, step, obs)
        if step and cancel:
            step = None
            state, obs, _ = self._moments(parts, None, obs)
        expired, added = (0, n) if step is None else step
        # Copy just the new bars when mutable or views of larger buffers.
        # This keeps the replay log from pinning unrelated marks and rows.
        append = tuple(p if is_parts and p.base is None else p.copy() for p in parts[n - added :])
        if step is None:
            log, retired, current = [((), append)], 0, append
        else:
            removed = self.parts[:expired]
            log = self.log + [(removed, append)]
            retired = self.retired + sum(p.nbytes for p in removed)
            current = self.parts[expired:] + append

        totals, diagonal, _ = state
        var = xp.maximum((diagonal - totals**2 / n) / (n - 1), 0)
        eligible = xp.isfinite(obs) & (obs > 1e-20) & (var > 0)
        indices = order[eligible[order]]
        count = len(indices)
        sd = xp.sqrt(var)
        # Stable ties by BookId, independent of the order of GPU activation.
        scores = -obs[indices]
        ranks = np.argsort(scores, kind="stable") if xp is np else xp.argsort(scores)
        top = ranks[: self.topk]
        positions = xp.sort(top)
        selected = indices[positions]
        k = len(selected)
        heat = xp.searchsorted(positions, top[:HEATMAP])
        probes = xp.asarray(np.linspace(0, max(k - 1, 0), min(k, PROBES), dtype=int))
        c = self._block(log, selected)
        t = totals[selected]
        cov = (c - xp.outer(t / n, t)) / (n - 1)
        corr = cov / xp.outer(sd[selected], sd[selected])
        mean = float((corr.sum() - corr.trace()) / (k * (k - 1))) if k > 1 else None
        heatmap = xp.clip(corr[heat[:, None], heat], -1, 1)
        block = cov[probes[:, None], probes]
        host = np.asarray if xp is np else xp.asnumpy
        result = dict(
            backend="cpu" if xp is np else "gpu",
            risk_mode="sparse-topk",
            topk_cov=self.topk,
            method="rebuild" if step is None else "incremental",
            added_bars=added,
            expired_bars=expired,
            bars=n,
            universe=universe,
            active=width,
            eligible=count,
            eligible_indices=host(ids[indices]),
            annual_vol=host(sd[indices] * self.annualize),
            pairs=k * (k - 1) // 2,
            covariance_indices=host(ids[selected]),
            mean_correlation=mean,
            heatmap_indices=host(ids[selected[heat]]),
            heatmap=host(heatmap),
            covariance_probes=host(block),
        )
        id_snapshot = None if book_ids is None else ids.copy()
        # The next window may arrive on a different stream, even when all
        # result arrays were empty and no D2H transfer waited on this one.
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()
        self.width, self.ids, self.parts = width, id_snapshot, current
        self.times, self.state = times.copy(), state
        self.log, self.retired = log, retired
        self.calls += 1
        result["milliseconds"] = (time.perf_counter() - started) * 1000
        result["matrix"] = host(cov) if return_matrix else None
        for key, value in result.items():
            if isinstance(value, np.ndarray) and key != "matrix":
                result[key] = value.tolist()
        return result
