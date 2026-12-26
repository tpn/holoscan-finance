# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finite native SBE v1 graph with fused GPU decode, quote bars and volatility."""

from __future__ import annotations

import time

from ..ref import Ref
from ..telemetry.stats import IngestStats
from .runner import report_diagnostics


def run_graph(session, gpu_device: int, drain_core: int) -> dict:
    """Return the report consumed by the sink after the native drain has finished."""
    import holoscan as hs

    from ..operators import CallbackSinkOp, GpuSbeSourceOp
    from ..operators.edges import lossless

    stats = IngestStats()
    reports: list[dict] = []
    graph = hs.Graph("wire_ingest", default_clock=hs.RealtimeClock)
    source = graph.op(
        GpuSbeSourceOp,
        "source",
        ingest=session.ingest,
        wire_session=Ref(session),
        wire_books=[0, 2048, 1_499_999],  # hot survivor, first replacement, last survivor
        gpu_device=gpu_device,
        drain_core=drain_core,
        stats=Ref(stats),
    )
    sink = graph.op(CallbackSinkOp, "results", callback=Ref(reports.append))
    graph.add_flow(source.events, sink.items, **lossless(1))
    graph.partition("ingest").add(source, sink)
    plan = hs.compile(graph)
    if not plan.ok:
        raise RuntimeError(plan.summary())
    with hs.run_async(plan) as run:
        deadline = time.monotonic() + 10
        while not reports and time.monotonic() < deadline and not run.wait(0.01):
            pass
        run.request_stop()
        if not run.wait(2):
            raise TimeoutError("wire graph did not stop")
    errors = report_diagnostics(run)
    if errors or run.termination != hs.RunTermination.STOPPED:
        raise RuntimeError("\n".join(errors) or run.summary())
    if len(reports) != 1 or not stats.drained():
        raise RuntimeError("wire graph did not deliver one final report")
    return reports[0]
