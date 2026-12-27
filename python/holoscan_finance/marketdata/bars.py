# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Event-time quote midpoint bars; no trades mixed into the return estimator.

``QuoteBars`` is the host oracle that ``GpuQuoteBars`` matches (marks, times, trades,
volumes and counters identical; returns within 1 ULP). Methods mirroring ``GpuQuoteBars``:
``window_parts`` (the window without stacking), ``reset_marks`` (the sequence-gap mark
reset), and the host views ``counts`` and ``symbol_arrays``.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .records import CONDITION, HALTED, QUOTE, TRADE


class ActiveBooks:
    """An active BookId index for the current feed generation.

    Segment updates append each observed book once (on device in bars_scatter).
    The IDs at the last close identify the columns of every retained bar. Grow
    storage geometrically so adding a strike rarely copies a full window. The
    unused tails hold NaNs, so widening a view to include a new book preserves
    missing history and never mutates an already emitted window.
    """

    def __init__(self, xp, universe, window_bars):
        self.xp = xp
        self.ids = xp.empty(universe, xp.uint32)
        self.flags = xp.zeros(universe, xp.uint32)
        self.count = xp.zeros(1, xp.uint32)
        self.capacity = 0
        self.buffers = deque(maxlen=window_bars)
        self.closed = self.ids[:0]

    def append_host(self, books):
        ids = np.unique(books)
        new = ids[self.flags[ids] == 0]
        start = int(self.count[0])
        self.ids[start : start + len(new)] = new
        self.flags[new] = 1
        self.count[0] = start + len(new)

    def current(self):
        return self.ids[: int(self.count[0])]

    def retire(self, retired, rows, marks):
        """Drop compact columns without changing any previously emitted views."""
        xp = self.xp
        self.flags[retired] = 0
        ids = self.current()
        keep = xp.flatnonzero(self.flags[ids])
        n = len(keep)
        if n == len(ids):
            return
        self.ids = xp.empty_like(self.ids)
        self.ids[:n] = ids[keep]
        self.count[0] = n
        self.closed = self.ids[:n]
        for i, buf in enumerate(self.buffers):
            new = xp.empty_like(buf)
            new[:, :n] = buf[:, keep]
            new[:, n:] = xp.nan
            self.buffers[i] = new
            rows[i], marks[i] = new[0, :n], new[1, :n]

    def close(self, rows, marks):
        ids = self.current()
        n = len(ids)
        if not rows:  # first close or long gap
            self.buffers.clear()
        if n > self.capacity:
            self.capacity = min(len(self.ids), 1 << (n - 1).bit_length())
            for i, old in enumerate(self.buffers):
                new = self.xp.full((2, self.capacity), self.xp.nan)
                new[:, : old.shape[1]] = old
                self.buffers[i] = new
        if n != len(self.closed):
            self.closed = ids
            if self.xp is np:
                ids.flags.writeable = False
            for i, buf in enumerate(self.buffers):
                rows[i], marks[i] = buf[0, :n], buf[1, :n]
        buf = self.xp.empty((2, self.capacity), self.xp.float64)
        if n < self.capacity:
            buf[:, n:] = self.xp.nan
        self.buffers.append(buf)
        rows.append(buf[0, :n])
        marks.append(buf[1, :n])
        return self.closed


class QuoteBars:
    def __init__(
        self,
        symbols,
        *,
        bar_seconds=5,
        window_seconds=300,
        stale_seconds=30,
        max_spread_bps=100,
        min_bars=20,
        risk_mode="dense",
    ):
        if risk_mode not in ("dense", "sparse-topk"):
            raise ValueError("risk_mode must be dense or sparse-topk")
        if (
            bar_seconds < 1
            or window_seconds % bar_seconds
            or window_seconds < 2 * bar_seconds
            or stale_seconds < bar_seconds
            or not np.isfinite(max_spread_bps)
            or max_spread_bps <= 0
            or not 2 <= min_bars <= window_seconds // bar_seconds
        ):
            raise ValueError("invalid bar, window, staleness or minimum-observation settings")
        self.symbols = list(symbols)
        self.bar_ns = int(bar_seconds * 10**9)
        self.stale_ns = int(stale_seconds * 10**9)
        self.window_bars = window_seconds // bar_seconds
        self.min_bars = min_bars
        self.max_spread_bps = max_spread_bps
        n = len(symbols)
        self.active = ActiveBooks(np, n, self.window_bars) if risk_mode == "sparse-topk" else None
        self.mid = np.full(n, np.nan)
        self.quote_time = np.zeros(n, dtype=np.int64)
        self.trade = np.full(n, np.nan)
        self.volume = np.zeros(n, dtype=np.float64)
        self.previous = np.full(n, np.nan)
        self.rows = deque(maxlen=self.window_bars)
        self.marks = deque(maxlen=self.window_bars)
        self.times = deque(maxlen=self.window_bars)
        self.boundary = None
        self.first_boundary = None
        self.last_event_ns = 0
        self.events = self.quotes = self.trades = self.invalid_quotes = self.late_events = 0
        self.completed_bars = 0
        self.bar_recv_ns = 0

    def _close(self):
        ids = self.active.close(self.rows, self.marks) if self.active else slice(None)
        qt = self.quote_time[ids]
        fresh = (qt > 0) & (self.boundary - qt <= self.stale_ns)
        marks = np.where(fresh, self.mid[ids], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            returns = np.log(marks / self.previous[ids])
        if self.active:
            self.rows[-1][:], self.marks[-1][:] = returns, marks
            self.previous[ids] = marks
        else:
            self.rows.append(returns)
            self.marks.append(marks.copy())
            self.previous = marks.copy()
        self.times.append(self.boundary)
        self.completed_bars += 1

    def observe(self, batch):
        a = batch.events
        if not len(a):
            return
        # Replay is sorted. A reordered UDP packet cannot rewrite completed bars.
        good = (a["timestamp_ns"] >= self.last_event_ns) & (a["symbol_id"] < len(self.symbols))
        # UINT32_MAX consumes its position on the wire but has no bar or clock effect.
        self.late_events += int((~good & (a["symbol_id"] != 0xFFFFFFFF)).sum())
        original_indices = np.flatnonzero(good)
        a = a[good]
        if not len(a):
            return
        if np.any(np.diff(a["timestamp_ns"].astype(np.int64)) < 0):
            raise ValueError("events within a packet must be time ordered")
        if self.boundary is None:
            self.boundary = (int(a["timestamp_ns"][0]) // self.bar_ns + 1) * self.bar_ns
            self.first_boundary = self.boundary
        # Work once per bar segment; last observation per symbol wins in tape order.
        buckets = a["timestamp_ns"] // self.bar_ns
        splits = np.r_[0, np.flatnonzero(np.diff(buckets)) + 1, len(a)]
        for left, right in zip(splits[:-1], splits[1:]):
            segment = a[left:right]
            ts = int(segment["timestamp_ns"][0])
            # Long gaps yield missing bars; cap processing to the maintained horizon.
            if ts - self.boundary > (self.window_bars + 1) * self.bar_ns:
                self.rows.clear()
                self.times.clear()
                self.marks.clear()
                self.previous[self.active.current() if self.active else slice(None)] = np.nan
                self.boundary = (ts // self.bar_ns - self.window_bars) * self.bar_ns
            while ts >= self.boundary:
                self._close()
                self.bar_recv_ns = batch.recv_wall_ns
                if batch.packet_offsets is not None:
                    packet = (
                        np.searchsorted(batch.packet_offsets, original_indices[left], side="right")
                        - 1
                    )
                    self.bar_recv_ns = int(batch.packet_recv_ns[packet])
                self.boundary += self.bar_ns
            if self.active:
                self.active.append_host(segment["symbol_id"])
            is_quote = segment["kind"] == QUOTE
            is_halt = (segment["kind"] == CONDITION) & ((segment["flags"] & HALTED) != 0)
            quote = segment[is_quote | is_halt]
            if len(quote):
                ids = quote["symbol_id"].astype(np.int64)
                mid = (quote["bid"] + quote["ask"]) * 0.5
                valid = (
                    (quote["kind"] == QUOTE)
                    & np.isfinite(mid)
                    & (quote["bid"] > 0)
                    & (quote["ask"] >= quote["bid"])
                    & (quote["bid_size"] > 0)
                    & (quote["ask_size"] > 0)
                    & ((quote["ask"] - quote["bid"]) <= mid * self.max_spread_bps / 10000)
                    & ((quote["flags"] & HALTED) == 0)
                )
                self.invalid_quotes += int(((quote["kind"] == QUOTE) & ~valid).sum())
                _, reverse = np.unique(ids[::-1], return_index=True)
                last = len(ids) - 1 - reverse
                self.mid[ids[last]] = np.where(valid[last], mid[last], np.nan)
                self.quote_time[ids[last]] = quote["timestamp_ns"][last]
                self.quotes += int(is_quote.sum())
            trade = segment[segment["kind"] == TRADE]
            if len(trade):
                valid = np.isfinite(trade["price"]) & (trade["price"] > 0)
                trade = trade[valid]
                ids = trade["symbol_id"].astype(np.int64)
                _, reverse = np.unique(ids[::-1], return_index=True)
                last = len(ids) - 1 - reverse
                self.trade[ids[last]] = trade["price"][last]
                volume = np.asarray(trade["volume"], dtype=float)
                np.add.at(self.volume, ids, np.where(np.isfinite(volume) & (volume > 0), volume, 0))
                self.trades += len(trade)
            self.events += len(segment)
        self.last_event_ns = int(a["timestamp_ns"][-1])

    def window(self):
        if len(self.rows) < self.min_bars:
            return None
        # The first bar has no previous midpoint: wait until enough post-start returns.
        rows, times = np.asarray(self.rows), np.asarray(self.times, dtype=np.int64)
        if times[0] == self.first_boundary:
            rows, times = rows[1:], times[1:]
        return (rows.copy(), times.copy()) if len(rows) >= self.min_bars else None

    def window_parts(self) -> tuple[list[np.ndarray], np.ndarray] | None:
        """``window()`` without stacking: the per-bar return vectors, oldest first, which
        are never modified after their bar closes, and a host copy of the times."""
        if len(self.rows) < self.min_bars:
            return None
        rows, times = list(self.rows), np.asarray(self.times, dtype=np.int64)
        if times[0] == self.first_boundary:
            rows, times = rows[1:], times[1:]
        return (rows, times.copy()) if len(rows) >= self.min_bars else None

    def reset_marks(self) -> None:
        """Unknown missing updates (sequence gap): require refreshed marks and a new return
        endpoint."""
        ids = self.active.current() if self.active else slice(None)
        self.mid[ids] = np.nan
        self.previous[ids] = np.nan

    def counts(self) -> np.ndarray:
        """``uint64[5]``: events, quotes, trades, invalid_quotes, late_events."""
        return np.array(
            [self.events, self.quotes, self.trades, self.invalid_quotes, self.late_events],
            dtype=np.uint64,
        )

    def symbol_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Copies of (mid, trade, volume, quote_time)."""
        return self.mid.copy(), self.trade.copy(), self.volume.copy(), self.quote_time.copy()
