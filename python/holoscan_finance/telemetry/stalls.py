# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process-wide stall monitor for scheduler delays and garbage collections.

The 5 ms ticker (stall-heartbeat) measures how late it wakes and reports long delays to
ingest. GC callbacks time collections on the collecting thread. These durations include
the whole callback interval, which can exceed the time other threads were stopped.
"""

from __future__ import annotations

import gc
import sys
import sysconfig
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .stats import IngestStats


def runtime_info() -> dict:
    """The running interpreter and its current GIL state, including explicit -X gil."""
    return dict(
        python_version=sys.version.split()[0],
        abiflags=getattr(sys, "abiflags", ""),
        gil_enabled=getattr(sys, "_is_gil_enabled", lambda: True)(),
    )


# CPython issue gh-149816: mutating gc.callbacks while another thread collects can
# crash 3.14.7t and 3.15.0rc2t. Install one dispatcher at import, before starting the
# pipeline. Start/stop only replace the immutable tuple seen by the collecting thread.
_free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
_timers_lock = threading.Lock()
_timers: tuple[Callable, ...] = ()


def _dispatch(phase: str, info: dict) -> None:
    for timer in _timers:
        timer(phase, info)


if _free_threaded:
    gc.callbacks.append(_dispatch)


def _set_timer(timer: Callable, enabled: bool) -> None:
    global _timers
    if _free_threaded:
        with _timers_lock:
            _timers = (*_timers, timer) if enabled else tuple(t for t in _timers if t != timer)
    elif enabled:
        gc.callbacks.append(timer)
    else:
        gc.callbacks.remove(timer)


class StallMonitor:
    """The heartbeat ticker and GC pause timer of one process."""

    def __init__(
        self, ingest: IngestStats, *, period_s: float = 0.005, threshold_ms: float = 50.0
    ) -> None:
        self.ingest = ingest
        self.period_s, self.threshold_ms = period_s, threshold_ms
        self._lifecycle = threading.Lock()  # never held by the ticker or a GC callback
        self._lock = threading.Lock()
        self._collector = threading.local()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.reset()

    def start(self) -> None:
        """Install the GC hook and start the ticker once per run."""
        with self._lifecycle:
            if self._thread is not None:
                return
            self._stop.clear()
            thread = threading.Thread(target=self._tick, daemon=True, name="stall-heartbeat")
            thread.start()
            self._thread = thread
            _set_timer(self._gc_timer, True)

    def stop(self) -> None:
        with self._lifecycle:
            if self._thread is None:
                return
            _set_timer(self._gc_timer, False)
            self._stop.set()
            self._thread.join()
            self._thread = None
            with self._lock:
                self._collect_pauses()
                self._pending = deque()

    def reset(self) -> None:
        """Start a new measurement. A collection already in progress keeps its old queue."""
        with self._lock:
            self._pending: deque[tuple[float, int | None]] = deque()
            self._collections = 0
            self._gc_pause = dict(max_ms=0.0, generation=None)
            self.heartbeat = dict(max_ms=0.0, at_s=None)

    @property
    def gc_pause(self) -> dict:
        """Longest completed collection since reset. Published records are never mutated."""
        with self._lock:
            self._collect_pauses()
            return self._gc_pause

    def summary(self) -> dict:
        """Unrounded maxima for benchmarks and the runtime that measured them."""
        with self._lock:
            self._collect_pauses()
            return dict(
                **runtime_info(),
                heartbeat_max_ms=self.heartbeat["max_ms"],
                gc_max_ms=self._gc_pause["max_ms"],
                gc_generation=self._gc_pause["generation"],
                gc_collections=self._collections,
            )

    def stalls(self, analytics_max_ms: float) -> dict:
        """The dashboard's rounded stall record, including the slowest analytics window."""
        with self._lock:
            self._collect_pauses()
            heartbeat = dict(self.heartbeat)
            heartbeat["max_ms"] = round(heartbeat["max_ms"], 1)
            pause = self._gc_pause
        return dict(
            self.ingest.stalls_view(),
            heartbeat=heartbeat,
            gc_max_ms=round(pause["max_ms"], 1),
            gc_generation=pause["generation"],
            analytics_max_ms=round(analytics_max_ms, 1),
        )

    def _tick(self) -> None:
        period_ms = self.period_s * 1e3
        while True:
            pending = self._pending
            t = time.perf_counter_ns()
            if self._stop.wait(self.period_s):
                return
            late = (time.perf_counter_ns() - t) / 1e6 - period_ms
            with self._lock:
                self._collect_pauses()
                if pending is not self._pending:  # reset during this tick
                    continue
                if late > self.heartbeat["max_ms"]:
                    self.heartbeat = dict(max_ms=late, at_s=round(time.monotonic(), 1))
            if late > self.threshold_ms:
                self.ingest.stall_event("heartbeat", late)

    def _gc_timer(self, phase: str, info: dict) -> None:
        # Collection can interrupt a lock holder, including this monitor. Never take an
        # application lock here. deque.append is thread-safe on both CPython builds.
        now = time.perf_counter_ns()
        if phase == "start":
            self._collector.active = (self._pending, now)
        elif (active := getattr(self._collector, "active", None)) is not None:
            self._collector.active = None
            pending, started = active
            pending.append(((now - started) / 1e6, info.get("generation")))

    def _collect_pauses(self) -> None:
        """Ticker and readers drain under _lock. Callbacks only append."""
        while self._pending:
            ms, generation = self._pending.popleft()
            self._collections += 1
            if ms > self._gc_pause["max_ms"]:
                self._gc_pause = dict(max_ms=ms, generation=generation)
