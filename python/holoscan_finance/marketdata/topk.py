# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select active columns by descending observed variance, then ascending BookId."""

from __future__ import annotations

import numpy as np


def _argsort(xp, values):
    # CuPy's argsort is stable. NumPy needs an explicit request.
    return np.argsort(values, kind="stable") if xp is np else xp.argsort(values)


def _backend(xp, requested, batched):
    if xp is np:
        return "numpy"
    if requested == "cupy":
        return "cupy"
    from . import _cccl_topk, _coop_topk

    if requested in ("auto", "cccl"):
        device = xp.cuda.Device()
        if not batched or int(device.compute_capability) >= 90:
            if _cccl_topk.compatible(device.id, batched):
                return "cccl"
    if requested == "coop" and batched and _coop_topk.available():
        return "coop"
    if requested != "auto":
        raise RuntimeError(f"{requested} Top-K unavailable for this mode or device")
    return "cupy"


def _batches(xp, roots, ids, order):
    """Cache rectangular root batches, each row in BookId order.

    Group similar lengths to bound padding by the active count, even if one root
    has 1,000 options and all the others have one. A -1 column marks padding.
    """
    host = np.asarray if xp is np else xp.asnumpy
    cols = host(order)
    books = host(ids)[cols]
    labels = books // 1020 if roots is None else roots[books]
    group = np.argsort(labels, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(labels[group]) != 0])
    sizes = np.diff(np.r_[starts, len(cols)])
    buckets = np.floor(np.log2(sizes))
    for size in np.unique(buckets):
        take = buckets == size
        lengths = sizes[take]
        offset = np.arange(lengths.max())
        valid = offset < lengths[:, None]
        positions = starts[take, None] + offset
        batch = np.full(valid.shape, -1, dtype=np.int32)
        batch[valid] = cols[group[positions[valid]]]
        yield xp.asarray(batch)


class TopK:
    """A snapshot of the active BookId mapping and its reusable selection plan."""

    def __init__(self, xp, width, book_ids, universe, backend, per_root_k, roots):
        if not isinstance(universe, (int, np.integer)) or not width <= universe <= 2**32:
            raise ValueError("universe must cover the active columns and fit uint32 book ids")
        self.xp, self.universe, self.per_root_k = xp, universe, per_root_k
        self.backend = _backend(xp, backend, per_root_k is not None)
        self.identity = book_ids is None
        if self.identity:
            if universe != width:
                raise ValueError("compact columns require book_ids")
            self.ids = self.order = xp.arange(width, dtype=xp.uint32)
        else:
            if book_ids.shape != (width,) or book_ids.dtype.kind not in "iu":
                raise ValueError("one integer book id per active column is required")
            self.order = xp.argsort(book_ids)
            ordered = book_ids[self.order]
            if width and (
                int(ordered[0]) < 0
                or int(ordered[-1]) >= universe
                or bool((ordered[1:] == ordered[:-1]).any())
            ):
                raise ValueError("book ids must be unique and inside the universe")
            self.ids = book_ids.astype(xp.uint32, copy=True)
        if per_root_k is not None and width:
            if roots is not None and (roots.shape != (universe,) or roots.dtype.kind not in "iu"):
                raise ValueError("root_ids must contain one integer per BookId")
            self.batches = tuple(_batches(xp, roots, self.ids, self.order))
            if self.backend in ("coop", "cccl") and any(b.shape[1] > 1024 for b in self.batches):
                if backend != "auto":
                    raise ValueError(
                        f"{self.backend} supports at most 1024 active contracts per root"
                    )
                self.backend = "cupy"

    def matches(self, width, book_ids, universe):
        if self.universe != universe or len(self.ids) != width:
            return False
        if self.identity or book_ids is None:
            return self.identity and book_ids is None
        # Reuse the same reduction as duplicate detection. On large directories
        # CuPy otherwise compiles a separate all() on the first slide.
        return (
            book_ids.shape == self.ids.shape
            and book_ids.dtype.kind in "iu"
            and not (book_ids != self.ids).any()
        )

    def _stratified(self, obs, eligible):
        from . import _cccl_topk, _coop_topk

        xp = self.xp
        picked = []
        for cols in self.batches:
            scores = xp.where((cols >= 0) & eligible[cols], obs[cols], -xp.inf)
            k = min(self.per_root_k, cols.shape[1])
            if self.backend == "cccl":
                local, _ = _cccl_topk.batched_topk(scores, k)
            elif self.backend == "coop":
                local = _coop_topk.batched_topk(scores, k)
            else:
                local = _argsort(xp, -scores)[:, :k]
            picked.append(xp.take_along_axis(cols, local, axis=1).ravel())
        cols = xp.concatenate(picked)
        return cols[(cols >= 0) & eligible[cols]]

    def select(self, obs, eligible, indices, k):
        """Rank a bounded candidate set after the optional per-root cap."""
        xp = self.xp
        if not len(indices):
            return indices
        if self.per_root_k is not None:
            candidates = self._stratified(obs, eligible)
        elif self.backend == "cccl":
            from . import _cccl_topk

            candidates, _ = _cccl_topk.global_topk(obs, eligible, self.ids, min(k, len(indices)))
        else:
            # Already in BookId order. Only one full-width stable sort per slide.
            return indices[_argsort(xp, -obs[indices])[:k]]

        # Native Top-K guarantees membership, but neither path guarantees the
        # order of ties. Restore BookId order before the final stable ranking.
        candidates = candidates[xp.argsort(self.ids[candidates])]
        return candidates[_argsort(xp, -obs[candidates])[:k]]
