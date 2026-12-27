# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Linux loopback, Python SBE, CPU risk and optional SDK benchmarks. See docs/FREE_THREADING.md."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import multiprocessing
import os
import select
import socket
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from holoscan_finance.analytics import workers
from holoscan_finance.equity.mapping import decode_packet, pack_units
from holoscan_finance.ingest.host_receivers import UdpReceiver
from holoscan_finance.marketdata import sbe_codec as sbe
from holoscan_finance.marketdata.bars import QuoteBars
from holoscan_finance.marketdata.records import EVENT_DTYPE, QUOTE, combine_batches
from holoscan_finance.telemetry.stalls import StallMonitor, runtime_info
from holoscan_finance.telemetry.stats import IngestStats

BARS = 60
ENTRIES = 30
SYMBOLS = [str(i) for i in range(8 * ENTRIES)]
PAYLOAD = 1_530_000


def quotes(n, first=0):
    rows = np.zeros(n, dtype=EVENT_DTYPE)
    i = np.arange(n)
    rows["timestamp_ns"] = 1 + i * 1_000_000
    rows["symbol_id"] = first + i % ENTRIES
    rows["kind"] = QUOTE
    rows["bid"] = 100 + (i % 71) * 0.01
    rows["ask"] = rows["bid"] + 0.02
    rows["bid_size"] = rows["ask_size"] = 100
    return rows


def send(address, rate, count):
    """Independent, paced sender. Linux UDP_SEGMENT batches 16 one-entry datagrams."""
    template = pack_units(quotes(1), 1, 0)[0]
    packets = np.tile(template, (count, 1))
    seq = sbe.HEADER.size + sbe.SCHEMA.root["SeqNum"].offset
    packets[:, seq : seq + 8].view(sbe.ORDER + "u8")[:, 0] = np.arange(1, count + 1)
    data = memoryview(packets).cast("B")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tx:
        tx.connect(address)
        tx.setsockopt(socket.IPPROTO_UDP, getattr(socket, "UDP_SEGMENT", 103), len(template))
        start = perf_counter()
        for i in range(0, count, 16):
            block = data[i * len(template) : (i + 16) * len(template)]
            while perf_counter() < start + i / rate:
                pass
            if tx.send(block) != len(block):
                raise RuntimeError("short UDP send")
        return count / (perf_counter() - start)


def telemetry(stop):
    rng = np.random.default_rng(88)
    snapshot = dict(
        annual_vol=rng.random(2886).tolist(),
        heatmap=rng.random((24, 24)).tolist(),
        bars=dict(quotes=3456789, completed_bars=120),
    )
    count = 0
    while not stop.is_set():
        json.dumps(snapshot)
        count += 1
        stop.wait(0.003)
    return count


def churn(stop):
    count = 0
    while not stop.is_set():
        for _ in range(2000):
            cycle = []
            cycle.append(cycle)
        gc.collect()
        count += 1
        stop.wait(0.025)
    return count


def udp_trial(sender, rate, seconds, loaded):
    stats = IngestStats()
    receiver = UdpReceiver(
        host="127.0.0.1",
        port=0,
        recv_buf=1 << 20,
        ring_size=65536,
        keep_alive=True,
        recv_timeout_s=1,
        stats=stats,
    )
    monitor = StallMonitor(stats)
    count = round(seconds * rate)
    arrivals = []
    stop = threading.Event()

    def consume():
        batch = receiver.poll(2048)
        if batch:
            arrivals.extend(item[1] for item in batch.items)
        return batch is not None

    receiver.start()
    try:
        sock = receiver._sock
        buffer = sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
        with ThreadPoolExecutor(2) as load:
            jobs = []
            monitor.start()
            try:
                jobs = [load.submit(fn, stop) for fn in (telemetry, churn)] if loaded else []
                sent = sender.submit(send, sock.getsockname(), rate, count)
                deadline = perf_counter() + seconds + 10
                while not sent.done() or select.select([sock], [], [], 0)[0]:
                    if perf_counter() > deadline:
                        raise TimeoutError("UDP sender or socket drain stalled")
                    if not consume():
                        time.sleep(0.0002)
                actual = sent.result()
            finally:
                stop.set()
                try:
                    exports, collections = [job.result() for job in jobs] or [0, 0]
                finally:
                    monitor.stop()
    finally:
        receiver.stop()
    while consume():
        pass
    if (
        stats.error
        or stats.malformed_packets
        or stats.out_of_order_packets
        or not receiver.eof
        or stats.packets != len(arrivals) + stats.ring_dropped
        or not 1 < stats.packets <= count
        or (loaded and not (exports and collections))
    ):
        raise RuntimeError(
            stats.error
            or f"invalid UDP trial {rate=} {loaded=} {stats.packets=} {len(arrivals)=} {stats.ring_dropped=} {stats.malformed_packets=} {stats.out_of_order_packets=} {exports=} {collections=} {receiver.eof=}"
        )
    gaps = np.diff(arrivals) / 1e6
    return dict(
        requested_pps=rate,
        actual_pps=actual,
        sent=count,
        received=stats.packets,
        delivered=len(arrivals),
        socket_loss=count - stats.packets,
        sequence_gaps=stats.dropped,
        ring_dropped=stats.ring_dropped,
        loss_pct=100 * (count - len(arrivals)) / count,
        rcvbuf=buffer,
        interarrival_p99_ms=float(np.percentile(gaps, 99)),
        interarrival_max_ms=float(max(gaps)),
        loaded=loaded,
        json_exports=exports,
        forced_collections=collections,
        **monitor.summary(),
    )


def udp(args):
    trials = []
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as sender:
        sender.submit(workers.ping).result()
        for i in range(args.repeats):
            for rate in args.pps:
                for loaded in (True, False) if i % 2 else (False, True):
                    trials.append(udp_trial(sender, rate, args.seconds, loaded))
    return trials


def shard(index, packets):
    data, offsets, lengths, _ = pack_units(quotes(packets * ENTRIES, index * ENTRIES), 1, 0)
    return [data[a : a + n].tobytes() for a, n in zip(offsets, lengths)]


def observe_groups(stream, bars):
    for a in range(0, len(stream), 32):
        batches = [
            decode_packet(p, a, generation=1, midnight_ns=0, universe=len(SYMBOLS))[0][0]
            for p in stream[a : a + 32]
        ]
        bars.observe(combine_batches(batches))
        yield


def decode(stream, barrier=None):
    bars = QuoteBars(SYMBOLS, bar_seconds=1)
    if barrier:
        barrier.wait(timeout=30)
    start = perf_counter()
    for _ in observe_groups(stream, bars):
        pass
    end = perf_counter()
    if bars.quotes != len(stream) * ENTRIES or bars.late_events or bars.invalid_quotes:
        raise RuntimeError("shard decode or bar accounting mismatch")
    return start, end, bars.quotes, bars.completed_bars


def scaling(args):
    results = []
    for n in (1, 2, 4, 8):
        streams = [shard(i, args.packets // n) for i in range(n)]
        with ThreadPoolExecutor(n) as pool:
            for _ in range(args.repeats):
                barrier = threading.Barrier(n)
                jobs = [pool.submit(decode, stream, barrier) for stream in streams]
                starts, ends, counts, bars = zip(*(job.result() for job in jobs))
                elapsed = max(ends) - min(starts)
                results.append(
                    dict(
                        threads=n,
                        events=sum(counts),
                        bars=sum(bars),
                        seconds=elapsed,
                        events_per_s=sum(counts) / elapsed,
                    )
                )
    return results


def touch(payload):
    """A small reply isolates the inbound transfer from matrix arithmetic."""
    return os.getpid(), id(payload), payload.size, float(payload[0] + payload[-1])


def handoff(worker, trials):
    payload = np.arange(PAYLOAD, dtype=np.float64)
    payload.flags.writeable = False
    times = []
    for _ in range(trials):
        start = perf_counter()
        pid, address, size, checksum = worker.submit(touch, payload).result()
        times.append((perf_counter() - start) * 1000)
        same = pid == os.getpid() and address == id(payload)
        if same != (worker.mode == "thread") or size != PAYLOAD or checksum != PAYLOAD - 1:
            raise RuntimeError("unexpected snapshot transport")
    return dict(floats=PAYLOAD, bytes=payload.nbytes, same_object=same, round_trip_ms=times)


def interference(submit, stream, repeats):
    """Time a fixed foreground stream alone and during continuous full rebuilds."""

    def measure(loaded):
        pending = submit() if loaded else None
        n = 0
        bars = QuoteBars(SYMBOLS, bar_seconds=1)
        start = perf_counter()
        for _ in observe_groups(stream, bars):
            if pending is not None and pending.done():
                check_rebuild(pending.result())
                n += 1
                pending = submit()
        elapsed = perf_counter() - start
        if pending is not None:
            check_rebuild(pending.result())
        if bars.quotes != len(stream) * ENTRIES or bars.late_events:
            raise RuntimeError("foreground decode failed")
        return bars.quotes / elapsed, n

    pairs = []
    for i in range(repeats):
        order = (False, True) if i % 2 == 0 else (True, False)
        rates = {loaded: measure(loaded) for loaded in order}
        base, (busy, n) = rates[False][0], rates[True]
        pairs.append(
            dict(
                alone_per_s=base,
                loaded_per_s=busy,
                completed_rebuilds=n,
                interference_pct=100 * (1 - busy / base),
            )
        )
    return pairs


def check_rebuild(result):
    if result["method"] != "rebuild" or result["eligible"] != result["universe"]:
        raise RuntimeError("expected a full rebuild with every symbol eligible")


def risk_trial(width, mode, args, stream):
    rows = np.random.default_rng(13).normal(0, 0.001, (BARS, width))
    times = np.arange(BARS) * 5_000_000_000
    rows.flags.writeable = times.flags.writeable = False
    generation = 0

    def submit():
        nonlocal generation
        generation += 1
        return worker.submit(workers.cpu_window, rows, times, generation, 5, 1, BARS, arrays=True)

    start = perf_counter()
    with workers.RiskWorker(worker_mode=mode) as worker:
        startup_ms = (perf_counter() - start) * 1000
        first = submit().result()
        cold_ms = (perf_counter() - start) * 1000
        check_rebuild(first)
        np.testing.assert_allclose(
            first["annual_vol"], rows.std(axis=0, ddof=1) * (252 * 6.5 * 3600 / 5) ** 0.5
        )
        runtime = worker.submit(runtime_info).result()
        if runtime != runtime_info():
            raise RuntimeError("worker runtime differs from parent")
        wall, engine = [], []
        for _ in range(args.rebuilds):
            start = perf_counter()
            result = submit().result()
            wall.append((perf_counter() - start) * 1000)
            check_rebuild(result)
            engine.append(result["milliseconds"])
        return dict(
            width=width,
            mode=worker.mode,
            runtime=runtime,
            bars=BARS,
            threads=first["threads"],
            startup_ms=startup_ms,
            cold_ms=cold_ms,
            rebuild_ms=wall,
            engine_ms=engine,
            handoff=handoff(worker, args.rebuilds),
            foreground=interference(submit, stream, args.repeats),
        )


def risk(args):
    stream = shard(0, args.packets)
    decode(stream)
    modes = ("process", "thread") if args.worker_mode is None else (args.worker_mode,)
    return [risk_trial(n, mode, args, stream) for n in args.sizes for mode in modes]


def sdk_check() -> dict:
    """Run a two-lane Holoscan 5 graph through the threaded CPU risk operator."""

    if importlib.util.find_spec("holoscan") is None:
        return {"status": "unavailable"}
    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)
    expected = gil_enabled()

    def check_gil():
        if gil_enabled() != expected:
            raise RuntimeError("Unexpected GIL state in Holoscan graph")

    check_gil()
    import holoscan as hs

    from holoscan_finance.operators import CallbackSinkOp, RollingRiskOp
    from holoscan_finance.operators.edges import LATEST, lossless
    from holoscan_finance.payloads import BarWindow
    from holoscan_finance.ref import Ref

    check_gil()
    rows = np.random.default_rng(4).normal(0, 0.001, (23, 8))
    times = np.arange(len(rows), dtype=np.int64) * 5_000_000_000
    ready = threading.Event()
    ready.set()
    done = threading.Event()
    sent, received = [], []

    class Feed(hs.Operator):
        out = hs.Output("out", hs.pyobject)

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

        def compute(self, ctx):
            check_gil()
            k = len(sent)
            if k < 4 and ready.is_set():  # one in flight on the latest-only edge
                ready.clear()
                sent.append(threading.get_native_id())
                self.out.emit(BarWindow(tuple(rows[k : k + 20]), times[k : k + 20], 1, k + 20, 0))

    def publish(update):
        check_gil()
        received.append((threading.get_native_id(), update))
        if len(received) == 4:
            done.set()
        ready.set()

    graph = hs.Graph("free_threading", default_clock=hs.RealtimeClock)
    feed = graph.op(Feed, "feed")
    risk = graph.op(
        RollingRiskOp,
        "risk",
        backend="cpu",
        executor="process",
        worker_mode="thread",
        cpu_threads=1,
        min_interval_us=1000,
    )
    sink = graph.op(CallbackSinkOp, "sink", callback=Ref(publish))
    graph.add_flow(feed.out, risk.window, **LATEST)
    graph.add_flow(risk.risk, sink.items, **lossless(8))
    graph.partition("ingest").add(feed)
    graph.partition("analytics").add(risk, sink)
    split = hs.execution.SerializationDomainSplitPolicy.ALLOW
    plan = hs.compile(graph, hs.CompileOptions(serialization_domain_splits=split))
    if not plan.ok:
        raise RuntimeError(plan.summary())
    with hs.run_async(plan) as session:
        deadline = time.monotonic() + 15
        while not done.is_set() and time.monotonic() < deadline and not session.wait(0.01):
            pass
        session.request_stop()
        session.wait(10)
    check_gil()
    if session.termination is not hs.RunTermination.STOPPED or len(received) != 4:
        raise RuntimeError(session.summary())
    for k, (tid, update) in enumerate(received):
        if tid == sent[k] or update.window.completed_bars != k + 20:
            raise RuntimeError("Expected two independent SDK lanes and ordered windows")
        vol = rows[k : k + 20].std(axis=0, ddof=1) * (252 * 6.5 * 3600 / 5) ** 0.5
        np.testing.assert_allclose(update.result["annual_vol"], vol)
    return {"status": "passed", "lanes": 2, "windows": len(received), "gil_enabled": gil_enabled()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("udp", "risk", "scaling", "sdk"))
    parser.add_argument("--worker-mode", choices=workers.WORKER_MODES, help="default compares both")
    parser.add_argument("--pps", type=int, nargs="+", default=[100000, 250000, 500000])
    parser.add_argument("--sizes", type=int, nargs="+", default=[2886, 10000])
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rebuilds", type=int, default=7)
    parser.add_argument("--packets", type=int, default=8192)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (
        min(*args.pps, *args.sizes, args.seconds, args.repeats, args.rebuilds, args.packets) <= 0
        or args.packets % 8
    ):
        parser.error("use positive parameters and a packet count divisible by 8")
    expected = sys._xoptions.get("gil")
    report = dict(
        **runtime_info(),
        numpy=np.__version__,
        cpu_count=len(os.sched_getaffinity(0)),
        options={k: v for k, v in vars(args).items() if k != "out"},
    )
    for name, run in (
        ("udp", udp),
        ("scaling", scaling),
        ("risk", risk),
        ("sdk", lambda _: sdk_check()),
    ):
        if args.only and args.only != name:
            continue
        print(
            f"Running {name} on {report['python_version']}, GIL={report['gil_enabled']}", flush=True
        )
        report[name] = run(args)
        enabled = runtime_info()["gil_enabled"]
        if (
            enabled != report["gil_enabled"]
            or expected is not None
            and enabled != (expected == "1")
        ):
            raise RuntimeError("GIL state mismatch")
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
