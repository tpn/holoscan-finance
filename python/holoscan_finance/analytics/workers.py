# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One persistent CPU or GPU engine per worker thread or spawned process.

``cpu_window`` and ``gpu_window`` each keep one persistent incremental engine per worker,
reset on a new generation, so a worker pays the full rebuild only on a new generation. Each
keeps the window it analyzed last, so a caller may send only the new bars of a window that
slides from it (``WindowUnknown`` asks for the full window); the engine then copies in only
those bars.
The CPU worker tunes its BLAS thread count over {1, 2, 4, 8, all} once per universe width
(``tune_cpu``: a run of one-bar slides of a full window of that width, the steady workload,
timed in a second pass; the work is a rank-k update of the whole ``(N+1) x (N+1)`` matrix,
so it does not depend on the returns). It keeps the fewest threads within ``TUNE_MARGIN``
of the fastest: extra threads that do not clearly pay cost far more once the pipeline's own
threads compete for the cores. The limit stays in force in a dedicated process. In the application process
BLAS settings are global, so CPU worker calls serialize and restore the prior limits.

RiskWorker selects a thread when the GIL is off. With the GIL on, a spawned process
isolates analytics from decode stalls (30% decoder duty added 45% to the engine time).
Only the spawned initializer changes signal handlers and pins the whole process.
"""

from __future__ import annotations

import functools
import logging
import multiprocessing
import os
import signal
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import (
    BrokenExecutor,
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
)
from concurrent.futures import wait as futures_wait
from typing import Literal

import numpy as np

from ..ingest.affinity import pin_worker
from ..marketdata.covariance import CovarianceEngine, gpu_name, slide

__all__ = [
    "ARRAY_KEYS",
    "WORKER_MODES",
    "RiskWorker",
    "WorkerMode",
    "is_free_threaded_runtime",
    "resolve_worker_mode",
    "UniverseTuning",
    "WindowUnknown",
    "cpu_window",
    "gpu_window",
    "gpu_parts",
    "pin_worker",
    "ping",
    "reset",
    "start_worker_pool",
    "tune_cpu",
]

logger = logging.getLogger(__name__)

# The tuning keeps the fewest BLAS threads whose steady one-bar slide is within this fraction
# of the fastest.
TUNE_MARGIN = 0.10
TUNE_SLIDES = 8  # one-bar slides timed per thread count; the first two warm up

# Result vectors returned as NumPy arrays with ``arrays=True`` (cheaper to pickle).
ARRAY_KEYS = ("eligible_indices", "annual_vol", "heatmap_indices", "heatmap", "covariance_probes")


WorkerMode = Literal["auto", "process", "thread"]
WORKER_MODES = ("auto", "process", "thread")


def is_free_threaded_runtime() -> bool:
    """Check the running interpreter, including a free-threaded build with the GIL on."""
    return getattr(sys, "_is_gil_enabled", lambda: True)() is False


def resolve_worker_mode(mode: WorkerMode) -> Literal["process", "thread"]:
    if mode == "auto":
        return "thread" if is_free_threaded_runtime() else "process"
    if mode not in WORKER_MODES:
        raise ValueError(f"worker_mode must be one of {WORKER_MODES}")
    return mode


class WindowUnknown(LookupError):
    """Only new bars arrived, but this worker does not hold the window they extend."""


def ping() -> int:
    """The worker's pid; submitting it once starts the worker before data flows."""
    return os.getpid()


def start_worker_pool(
    worker_cpus: Sequence[int] = (), *, gpu_device: int | None = None
) -> ProcessPoolExecutor:
    """One spawned worker pinned to ``worker_cpus`` (``[]`` inherits), already running.

    Spawn, never fork: the parent runs runtime and CUDA threads. The ``ping`` round trip
    takes the interpreter start (and the re-import of an app script's top-level imports)
    out of the first window's latency. With ``gpu_device`` (a ``gpu_window`` worker) the
    worker also loads the risk kernels on that device before it reports ready.
    """
    pool = ProcessPoolExecutor(
        max_workers=1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(list(worker_cpus), gpu_device),
    )
    try:
        pool.submit(ping).result()
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    return pool


def _init_worker(cpus: Sequence[int], gpu_device: int | None = None) -> None:
    """Spawn initializer: the parent owns SIGINT and SIGTERM; then ``pin_worker``, and the
    risk kernels on ``gpu_device`` unless it is None.

    A terminal Ctrl-C (or ``timeout``) signals the whole process group. With Python's default
    handlers a busy worker failed its job with ``KeyboardInterrupt`` (a BaseException: the
    compute failed and the run ended FAILED) and an idle one died, breaking the pool. The
    parent's handler stops the run and the operators' ``stop()`` shuts the pool down. A
    worker that ignores SIGTERM must not outlive its parent, so a daemon thread exits it when
    the parent's end of the spawn pipe closes (also after a SIGKILL).
    """
    _state.spawned = True
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    pin_worker(cpus)
    parent = multiprocessing.parent_process()
    if parent is not None:  # created after pinning, so it inherits the worker's mask
        threading.Thread(
            target=_exit_with_parent, args=(parent,), name="hf-worker-parent", daemon=True
        ).start()
    if gpu_device is not None:
        from ..marketdata.warmup import warm_risk_kernels

        warm_risk_kernels(gpu_device)


def _exit_with_parent(parent: multiprocessing.process.BaseProcess) -> None:
    parent.join()  # returns once the parent died, also by SIGKILL
    os._exit(1)


def _init_thread(cpus: Sequence[int], gpu_device: int | None) -> None:
    if cpus and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)  # calling thread only
    if gpu_device is not None:
        import cupy as cp

        from ..marketdata.warmup import warm_risk_kernels

        cp.cuda.Device(gpu_device).use()
        warm_risk_kernels(gpu_device)


def snapshot(array) -> np.ndarray:
    """Borrow immutable host data, detach mutable data before asynchronous submission."""
    if isinstance(array, np.ndarray) and not array.flags.writeable:
        return array
    owned = np.array(array, copy=True)
    owned.flags.writeable = False
    return owned


class RiskWorker(Executor):
    """One prestarted executor with persistent window state.

    Submit host arrays to cpu_window/gpu_window. Read-only arrays must stay immutable,
    including their base storage. Threads share these arrays directly. Mutable arrays
    are copied here, before either a worker thread or a pickle feeder can read them.
    """

    def __init__(
        self,
        worker_cpus: Sequence[int] = (),
        *,
        gpu_device: int | None = None,
        worker_mode: WorkerMode = "auto",
    ) -> None:
        self.mode = resolve_worker_mode(worker_mode)
        if self.mode == "process":
            self._executor = start_worker_pool(worker_cpus, gpu_device=gpu_device)
        else:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="hf-risk",
                initializer=_init_thread,
                initargs=(tuple(worker_cpus), gpu_device),
            )
            try:
                self._executor.submit(ping).result()
            except BaseException:
                self._executor.shutdown(wait=False, cancel_futures=True)
                raise

    def submit(self, fn, /, *args, **kwargs) -> Future:
        if fn is cpu_window or fn is gpu_window:
            args = list(args)
            for i, name in enumerate(("rows", "times")):
                if i < len(args):
                    args[i] = snapshot(args[i])
                elif name in kwargs:
                    kwargs[name] = snapshot(kwargs[name])
        return self._executor.submit(fn, *args, **kwargs)

    def shutdown(self, wait=True, *, cancel_futures=False) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=cancel_futures)


class _State(threading.local):
    """Each single-thread executor owns its engines, tuning and incremental row cache."""

    spawned = False

    def __init__(self):
        self.clear()

    def clear(self):
        self.windows: dict[str, tuple[int, np.ndarray, tuple]] = {}
        self.cpu_engine = self.cpu_generation = self.cpu_threads = None
        self.cpu_tuned_bars = self.cpu_tunings = 0
        self.cpu_tuned_width = self.cpu_thread_trials = None
        self.cpu_blas = self.cpu_limits = self.controller = None
        self.gpu_engine = self.gpu_generation = None


_state = _State()
_blas_lock = threading.Lock()


def _scoped_blas(fn):
    """Keep process-global BLAS changes scoped to one in-process CPU job."""

    @functools.wraps(fn)
    def run(*args, **kwargs):
        if _state.spawned:
            return fn(*args, **kwargs)
        with _blas_lock:
            try:
                if _state.controller is not None:
                    _state.cpu_limits = _state.controller.limit(
                        limits=_state.cpu_threads, user_api="blas"
                    )
                return fn(*args, **kwargs)
            finally:
                if _state.cpu_limits is not None:
                    _state.cpu_limits.restore_original_limits()
                    _state.cpu_limits = None

    return run


def _window(kind: str, rows, times, generation) -> tuple:
    """The window's per-bar rows: ``rows`` itself when it has a row per time, else the new
    bars of a window sliding from the one this worker analyzed last."""
    times = np.asarray(times, dtype=np.int64)
    if len(rows) == len(times):
        parts = tuple(np.asarray(rows, dtype=np.float64))
    else:
        known = _state.windows.get(kind)
        step = slide(known[1], times) if known is not None and known[0] == generation else None
        if step is None or step[1] != len(rows):
            raise WindowUnknown(f"{kind} worker holds no window that {len(rows)} new bars extend")
        parts = known[2][step[0] :] + tuple(np.asarray(rows, dtype=np.float64))
    _state.windows[kind] = (generation, times, parts)
    return parts


def _arrays(result: dict, arrays: bool) -> dict:
    if arrays:
        for key in ARRAY_KEYS:
            result[key] = np.asarray(result[key])
    return result


@_scoped_blas
def tune_cpu(width, full_window_bars=60, bar_seconds=5, threads=0) -> dict:
    """Tune this worker's BLAS thread limit for ``width`` instruments ahead of the universe's
    first window: the median steady one-bar slide of a ``full_window_bars`` window of
    synthetic returns at each of {1, 2, 4, 8, all} threads (only ``threads`` unless 0), in
    a second pass after one that warms up, and the fewest threads within ``TUNE_MARGIN`` of
    the fastest. Returns the tuning."""
    started = time.perf_counter()
    _tune(int(width), int(full_window_bars), bar_seconds, threads)
    return dict(
        width=_state.cpu_tuned_width,
        threads=_state.cpu_threads,
        cpu_thread_trials_ms=dict(_state.cpu_thread_trials),
        cpu_tuned_bars=_state.cpu_tuned_bars,
        cpu_tunings=_state.cpu_tunings,
        seconds=time.perf_counter() - started,
    )


def _tune(width: int, bars: int, bar_seconds, threads: int) -> None:
    # Load SciPy's BLAS before threadpoolctl enumerates libraries on the first call.
    import scipy.linalg.blas  # noqa: F401
    from threadpoolctl import ThreadpoolController, threadpool_info, threadpool_limits

    available = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    )
    candidates = (
        [threads]
        if threads
        else sorted({1, min(2, available), min(4, available), min(8, available), available})
    )
    if any(x < 1 or x > available for x in candidates):
        raise ValueError(f"CPU threads must be 1..{available} (or 0 for tuning)")
    bars = max(bars, 2)
    rows = np.random.default_rng(0).normal(0.0, 1e-3, (bars + TUNE_SLIDES, width))
    times = np.arange(bars + TUNE_SLIDES, dtype=np.int64) * int(bar_seconds * 10**9)
    timings = {}
    # Two passes over the candidates, the second's times kept: a process's first engine
    # slides faster than every later one, the engine the worker keeps included, so a single
    # pass understated the first candidate (1 thread at 1,000 symbols: 0.74 against 1.19 ms
    # steady) and kept it where 4 threads were 1.8x faster. A forced count needs no pick.
    for _ in range(1 if len(candidates) == 1 else 2):
        for nt in candidates:
            with threadpool_limits(limits=nt, user_api="blas"):
                engine = CovarianceEngine(bar_seconds=bar_seconds, window_bars=bars)
                engine.update(rows[:bars], times[:bars])  # allocates the workspaces, rebuilds
                slides = [
                    engine.update(rows[k : k + bars], times[k : k + bars])["milliseconds"]
                    for k in range(1, TUNE_SLIDES + 1)
                ]
                timings[nt] = float(np.median(slides[2:]))
    fastest = min(timings.values())
    _state.cpu_threads = min(nt for nt, ms in timings.items() if ms <= (1 + TUNE_MARGIN) * fastest)
    _state.cpu_tuned_bars, _state.cpu_tuned_width, _state.cpu_thread_trials = bars, width, timings
    _state.cpu_tunings += 1
    _state.controller = ThreadpoolController()
    _state.cpu_blas = [
        {"name": p["internal_api"], "version": p["version"]}
        for p in threadpool_info()
        if p["user_api"] == "blas"
    ]
    if _state.cpu_limits is not None:
        _state.cpu_limits.restore_original_limits()
    _state.cpu_limits = threadpool_limits(limits=_state.cpu_threads, user_api="blas")


class UniverseTuning:
    """A CPU worker's ``tune_cpu``, once per universe width, for the parent that
    owns the worker (``RollingRisk``, ``CpuCrossCheck``): ``submit`` while the worker is
    idle, then ``collect`` before the next window goes out."""

    def __init__(self, name: str, full_window_bars: int, bar_seconds: int, threads: int) -> None:
        self._name, self._args = name, (full_window_bars, bar_seconds, threads)
        self.reset()

    def reset(self) -> None:
        """Forget the worker's tuning (it was shut down)."""
        self._future: Future | None = None
        self._width: int | None = None
        self.result: dict | None = None  # the latest tune_cpu result

    @property
    def pending(self) -> bool:
        """A tuning is in flight or not collected yet."""
        return self._future is not None

    def submit(self, pool: Executor, width: int) -> None:
        """Tune the (idle) worker for ``width`` instruments, unless it is tuned for that
        width already or a tuning is in flight."""
        if width == self._width or self._future is not None:
            return
        try:
            self._future = pool.submit(tune_cpu, width, *self._args)
        except BrokenExecutor:
            return  # the next window reports the broken worker
        self._width = width

    def wait(self) -> None:
        """Block until the tuning in flight, if any, finishes, and collect it."""
        if self._future is not None:
            futures_wait([self._future])
        self.collect()

    def collect(self) -> bool:
        """True when no tuning is in flight (a finished one is collected and logged)."""
        if self._future is None:
            return True
        if not self._future.done():
            return False
        future, self._future = self._future, None
        try:
            self.result = t = future.result()
        except Exception as exc:  # cpu_window tunes at the universe's first window instead
            logger.warning("%s tuning failed: %s", self._name, exc)
            return True
        logger.info(
            "%s tuned for %d instruments: %d BLAS threads (%.1f s)",
            self._name,
            t["width"],
            t["threads"],
            t["seconds"],
        )
        return True


@_scoped_blas
def cpu_window(
    rows, times, generation, bar_seconds, threads=0, full_window_bars=60, *, arrays=False
):
    """CPU worker with persistent incremental state and a tuned BLAS thread count.
    ``rows``: the window, or only its new bars (see the module docstring);
    ``full_window_bars``: the full window's length (the engine's workspaces hold it, and the
    tuning times it); ``arrays``: return the ``ARRAY_KEYS`` vectors as NumPy arrays. A width
    ``tune_cpu`` did not tune for is tuned here first (``cpu_tunings`` counts them)."""

    parts = _window("cpu", rows, times, generation)
    width = len(parts[0])
    if _state.cpu_threads is None or (not threads and _state.cpu_tuned_width != width):
        _tune(width, full_window_bars, bar_seconds, threads)
    if _state.cpu_engine is None:
        _state.cpu_engine = CovarianceEngine(bar_seconds=bar_seconds, window_bars=full_window_bars)
    if generation != _state.cpu_generation:
        if _state.cpu_engine.width != width:
            _state.cpu_engine.update(None, times, parts=parts)  # allocates the workspaces: untimed
        _state.cpu_engine.reset()
        _state.cpu_generation = generation
    result = _arrays(_state.cpu_engine.update(None, times, parts=parts), arrays)
    result["threads"] = _state.cpu_threads
    result["cpu_thread_trials_ms"] = dict(_state.cpu_thread_trials)
    result["cpu_tuned_bars"] = _state.cpu_tuned_bars
    result["cpu_tunings"] = _state.cpu_tunings
    result["cpu_affinity"] = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    )
    result["blas"] = [dict(lib) for lib in _state.cpu_blas]
    result["finished_wall_ns"] = time.time_ns()
    return result


def reset() -> None:
    """Forget this worker's engines and tuning."""
    if _state.cpu_limits is not None:
        _state.cpu_limits.restore_original_limits()
    _state.clear()


def gpu_window(rows, times, generation, bar_seconds, device=0, window_bars=None, *, arrays=False):
    """Persistent CUDA worker, with one private non-blocking stream per engine
    per worker, reset on a new generation; the first window of a universe allocates the
    workspaces (for ``window_bars``-bar windows) and the CUDA graphs, and runs once untimed.
    ``rows`` and ``arrays`` as for ``cpu_window``."""
    parts = _window("gpu", rows, times, generation)
    return gpu_parts(parts, times, generation, bar_seconds, device, window_bars, arrays=arrays)


def gpu_parts(parts, times, generation, bar_seconds, device, window_bars, *, arrays=False):
    """Run on immutable host vectors or completed device vectors on the worker's GPU.

    QuoteBarsOp synchronizes its producer stream before publishing the device window.
    Keep the parts alive through the engine's private stream synchronization.
    """
    import cupy as cp

    cp.cuda.Device(device).use()
    if not isinstance(parts[0], np.ndarray) and any(p.device.id != device for p in parts):
        raise ValueError("GPU window and worker must use the same device")
    if _state.gpu_engine is not None and _state.gpu_engine.gpu_device != device:
        raise ValueError("a GPU worker is bound to one device")
    if _state.gpu_engine is None:
        _state.gpu_engine = CovarianceEngine(
            "gpu", bar_seconds=bar_seconds, gpu_device=device, window_bars=window_bars
        )
    if generation != _state.gpu_generation:
        if _state.gpu_engine.width != len(parts[0]):
            _state.gpu_engine.update(None, times, parts=parts)
        _state.gpu_engine.reset()
        _state.gpu_generation = generation
    result = _arrays(_state.gpu_engine.update(None, times, parts=parts), arrays)
    result["gpu_name"] = gpu_name(_state.gpu_engine.xp, device)
    result["finished_wall_ns"] = time.time_ns()
    return result
