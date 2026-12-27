# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two compiled v0 decoders must reject sparse packets before emitting any observations."""

import numpy as np
import pytest

from holoscan_finance.equity.mapping import day_start_ns
from holoscan_finance.marketdata import gpu_sbe, sbe_codec
from holoscan_finance.tools.decode_bench import host_slots
from holoscan_finance.tools.gpu_validate import to_slots
from holoscan_finance.validation.compare import to_host


def check_v0_rejects(payloads, backend, monkeypatch):
    # Change only SecurityID for the positive control. The v0 view skips the key.
    dual = [bytearray(p) for p in payloads]
    counts = []
    for packet in dual:
        _, entries = sbe_codec.parse_packet(packet)
        assert len(entries) and entries.dtype.itemsize == 56
        assert (entries["SecurityID"] == 0xFFFF).all()
        counts.append(len(entries))
        entries["SecurityID"] = 999
    assert counts and counts[0] > 1
    mixed = dual[0].copy()
    sbe_codec.parse_packet(mixed)[1]["SecurityID"][-1] = 0xFFFF

    # CUDA allocates for every framed entry, then compacts out rejected packets.
    # Check those original columns too, so compaction cannot hide a partial write.
    raw = {}
    if backend == "gpu":
        decoder, stage = gpu_sbe, to_slots
        allocate = gpu_sbe._columns

        def guarded(total):
            columns = allocate(total)
            for col in columns.values():
                col.view(np.uint8).fill(0xA5)
            raw.update(columns)
            return columns

        monkeypatch.setattr(gpu_sbe, "_columns", guarded)
    else:
        decoder = pytest.importorskip("holoscan_finance.tools.cpu_sbe")

        def stage(packets):
            return host_slots(packets, [(0, len(packets))])[0]

    def decode(packets):
        return decoder.decode_packets(
            *stage(packets), midnight_ns=day_start_ns("2026-06-01"), universe=1000
        )

    rejected = decode(payloads)
    assert rejected.status.tolist() == [2] * len(payloads)
    assert rejected.wire_count.tolist() == counts
    assert not rejected.events_per_packet.any() and rejected.total_events == 0
    assert all(col.size == 0 for col in rejected.columns.values())
    if backend == "gpu":
        assert raw and all(col.size == sum(counts) for col in raw.values())
        assert all((col.get().view(np.uint8) == 0xA5).all() for col in raw.values())

    # One bad final lane rejects even a packet with a valid prefix.
    control = decode([mixed, *dual])
    assert control.status.tolist() == [2, *([0] * len(dual))]
    assert control.events_per_packet.tolist() == [0, *counts]
    assert control.total_events == sum(counts)
    assert (to_host(control.columns["symbol_id"]) == 999).all()


@pytest.mark.parametrize("backend", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_v0_rejects_sparse_pcap(tmp_path, backend, monkeypatch):
    from library.test_sbe_v1 import sparse_payloads

    check_v0_rejects(sparse_payloads(tmp_path), backend, monkeypatch)
