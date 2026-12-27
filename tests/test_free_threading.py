# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Background risk, concurrent producers and live telemetry across interpreter modes."""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from holoscan_finance.analytics import workers
from holoscan_finance.analytics.crosscheck import CpuCrossCheck
from holoscan_finance.analytics.rolling import RollingRisk
from holoscan_finance.app import bench, cli
from holoscan_finance.ingest.accounting import ReceiveAccounting
from holoscan_finance.marketdata.bars import QuoteBars
from holoscan_finance.marketdata.records import EVENT_DTYPE, QUOTE, ReplayBatch
from holoscan_finance.payloads import BarWindow
from holoscan_finance.telemetry.stalls import StallMonitor, runtime_info
from holoscan_finance.telemetry.stats import IngestStats
from holoscan_finance.tools import risk_bench


def test_runtime_and_cli():
    enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    if sys._xoptions.get("gil") == "0":
        assert "t" in sys.abiflags and not sys._is_gil_enabled()
    assert workers.is_free_threaded_runtime() is (not enabled)
    assert runtime_info() == dict(
        python_version=sys.version.split()[0], abiflags=sys.abiflags, gil_enabled=enabled
    )
    for parser in (cli.equity_analytics_parser(), bench.bench_parser(), risk_bench.parser()):
        assert parser.parse_args([]).worker_mode == "auto"
        for mode in workers.WORKER_MODES:
            assert parser.parse_args(["--worker-mode", mode]).worker_mode == mode
    for cls in (workers.RiskWorker, RollingRisk, CpuCrossCheck):
        with pytest.raises(ValueError, match="worker_mode"):
            cls(worker_mode="fork")


@pytest.mark.parametrize("mode", workers.WORKER_MODES)
def test_execution_context(mode):
    expected = mode
    if mode == "auto":
        expected = "thread" if workers.is_free_threaded_runtime() else "process"
    with workers.RiskWorker(worker_mode=mode) as worker:
        assert worker.mode == expected
        assert worker.submit(runtime_info).result(timeout=30) == runtime_info()
        pid = worker.submit(workers.ping).result(timeout=30)
        assert (pid == os.getpid()) == (expected == "thread")
        if expected == "thread":
            assert worker.submit(threading.get_ident).result() != threading.get_ident()
            token = threading.Lock()  # cannot be pickled
            assert worker.submit(lambda x: x, token).result() is token


def test_thread_handoff_detaches_mutable_buffers_and_borrows_snapshots(monkeypatch):
    release = threading.Event()
    rows, times = np.ones((5, 3)), np.arange(5)
    original = rows.copy(), times.copy()

    def inspect(rows, times):
        assert release.wait(10)
        return rows, times

    monkeypatch.setattr(workers, "cpu_window", inspect)
    with workers.RiskWorker(worker_mode="thread") as worker:
        job = worker.submit(workers.cpu_window, rows, times=times)
        rows.fill(7)
        times.fill(8)
        release.set()
        frozen = job.result()
        again = worker.submit(workers.cpu_window, *frozen).result()
        for actual, expected, shared in zip(frozen, original, again):
            np.testing.assert_array_equal(actual, expected)
            assert not actual.flags.writeable and actual is shared


def test_independent_threads_keep_distinct_incremental_engines_and_restore_blas():
    pytest.importorskip("scipy.linalg")
    ctl = pytest.importorskip("threadpoolctl")
    rows = np.random.default_rng(17).normal(size=(2, 13, 6))
    before = ctl.threadpool_info()
    with (
        workers.RiskWorker(worker_mode="thread") as first,
        workers.RiskWorker(worker_mode="thread") as second,
    ):
        for end in (12, 13):
            jobs = [
                pool.submit(
                    workers.cpu_window,
                    data[0 if end == 12 else 12 : end],
                    np.arange(end - 12, end),
                    1,
                    5,
                    1,
                    12,
                )
                for pool, data in zip((first, second), rows)
            ]
            for job, data in zip(jobs, rows):
                result = job.result(timeout=30)
                assert result["method"] == ("rebuild" if end == 12 else "incremental")
                np.testing.assert_allclose(
                    result["covariance_probes"], np.cov(data[end - 12 : end], rowvar=False)
                )
    assert ctl.threadpool_info() == before


def test_monitor_gc_reset_and_concurrent_accounting():
    stats = IngestStats()
    monitor = StallMonitor(stats, period_s=0.001)
    accounting = ReceiveAccounting(stats)
    ready = threading.Barrier(4)

    def collect():
        ready.wait()
        for _ in range(10):
            gc.collect(0)
            time.sleep(0)

    def publish():
        ready.wait()
        for i in range(500):
            accounting.observe_packet(("host", 1), i + 1, 1, i)
            stats.stall_event("gap", 0, messages=1)

    def read():
        ready.wait()
        for i in range(100):
            if i % 10 == 0:
                monitor.reset()
            summary = monitor.summary()
            assert summary["heartbeat_max_ms"] >= 0
            assert summary["gc_max_ms"] >= 0
            assert summary["gil_enabled"] == runtime_info()["gil_enabled"]
            assert len(monitor.stalls(0)["events"]) <= 64
            time.sleep(0)

    monitor.start()
    try:
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(fn) for fn in (collect, publish, publish, read)]
            for job in jobs:
                job.result(timeout=30)
        with monitor._lock:  # collection can interrupt a summary holding this lock
            gc.collect()
    finally:
        monitor.stop()
    summary = monitor.summary()
    assert summary["gc_max_ms"] > 0 and summary["gc_collections"] >= 1
    assert stats.packets == stats.received_messages == stats.feed_buckets()[0][1] == 1000
    assert len(stats.stalls_view()["events"]) == 64


def test_bar_snapshots_and_latest_only_risk_concurrently():
    pytest.importorskip("scipy")
    pytest.importorskip("threadpoolctl")
    bars = QuoteBars(["A", "B"], bar_seconds=1, window_seconds=12, min_bars=3)
    risk = RollingRisk(backend="cpu", worker_mode="thread", cpu_threads=1, min_interval_ns=0)
    ready, done = threading.Event(), threading.Event()

    def produce():
        for i in range(100):
            a = np.zeros(2, EVENT_DTYPE)
            a["kind"], a["timestamp_ns"], a["symbol_id"] = QUOTE, 1 + i * 10**9, [0, 1]
            a["bid_size"] = a["ask_size"] = 1
            a["bid"] = [10 + i % 3, 11 + i % 4]
            a["ask"] = a["bid"]
            bars.observe(ReplayBatch(a, 1, i, i * 2 + 1))
            if (window := bars.window_parts()) is not None:
                parts, times = window
                assert all(not p.flags.writeable for p in parts)
                risk.offer(BarWindow(tuple(parts), times, 1, i, i))
                ready.set()
                time.sleep(0)
        done.set()

    risk.start()
    assert risk.stats.worker_mode == "thread"
    try:
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(produce)
            assert ready.wait(timeout=10)
            deadline = time.monotonic() + 30
            last = 0
            while last != 99 and time.monotonic() < deadline:
                rows, times = bars.window()
                assert len(rows) == len(times) and np.all(np.diff(times) == 10**9)
                counts = bars.counts()
                assert counts[0] == counts[1]
                if (update := risk.poll()) is not None:
                    assert update.window.completed_bars > last
                    last = update.window.completed_bars
                    np.testing.assert_allclose(
                        update.result["covariance_probes"],
                        np.cov(update.window.rows, rowvar=False),
                        atol=1e-15,
                    )
                assert not risk.stats.error
                time.sleep(0.0001)
            job.result()
            assert done.is_set() and last == 99
            assert (
                risk.stats.windows_received == risk.stats.analyzed + risk.stats.windows_superseded
            )
    finally:
        risk.stop()
