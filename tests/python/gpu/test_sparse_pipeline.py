# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU v1 routing, compact bars and risk against a dense control through a strike addition."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from test_gpu_decode import MIDNIGHT, to_slots

from holoscan_finance.analytics.rolling import RollingRisk
from holoscan_finance.equity.mapping import pack_units
from holoscan_finance.equity.synthetic import sparse_directory
from holoscan_finance.marketdata.bar_builder import BarBuilder
from holoscan_finance.marketdata.gpu_bars import GpuReplayBatch
from holoscan_finance.marketdata.gpu_sbe import columns_from_events, decode_packets
from holoscan_finance.marketdata.records import EVENT_DTYPE, QUOTE
from holoscan_finance.marketdata.routing import CompactPilot
from holoscan_finance.settings import BarSettings

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not os.getenv("HF_ROUTER_LIBRARY"), reason="requires the optional v1 router")
def test_strike_reload_keeps_bars_and_risk_bit_identical():
    symbols, keys = sparse_directory(0, 1, 20)
    keys = np.asarray(keys, np.uint64)
    directory = SimpleNamespace(symbols=symbols, generation=1, wire_version=1)
    router = CompactPilot(keys, initial_size=1000)
    control, compact = [
        (
            BarBuilder(BarSettings(), risk_mode=mode),
            RollingRisk(risk_mode=mode, topk_cov=64, min_interval_ns=0),
        )
        for mode in ("dense", "sparse-topk")
    ]
    for builder, risk in (control, compact):
        builder.reset(directory)
        risk.start()

    rng = np.random.default_rng(197)
    active = rng.permutation(1000)[:245]
    sequence = 1
    start = 0
    # Add strikes midstream. Hold the pre-reload window across two slides,
    # then let all new strikes accumulate a full 60-bar history.
    for end in (22, 62, 64, 66, 127):
        if start == 62:
            router.reload(sequence)
            active = np.r_[active, np.arange(1000, 1020)]
        rows = np.zeros((end - start) * len(active), dtype=EVENT_DTYPE)
        rows["kind"] = QUOTE
        rows["timestamp_ns"] = (
            MIDNIGHT + np.repeat(np.arange(start, end) * 5 + 1, len(active)) * 10**9
        )
        rows["symbol_id"] = np.tile(active, end - start)
        rows["bid"] = rows["ask"] = rng.integers(1000, 5000, len(rows))
        rows["bid_size"] = rows["ask_size"] = 1
        data, offsets, lens, counts = pack_units(rows, sequence, MIDNIGHT, instrument_keys=keys)
        slots, lengths = to_slots([data[i : i + n].tobytes() for i, n in zip(offsets, lens)])
        dec = decode_packets(
            slots, lengths, midnight_ns=MIDNIGHT, universe=len(keys), router=router
        )
        assert not dec.status.any() and dec.unknown == 0
        np.testing.assert_array_equal(dec.columns["symbol_id"].get(), rows["symbol_id"])
        recv = np.zeros(len(counts), np.int64)
        results = []
        for (bars, risk), columns in ((control, columns_from_events(rows)), (compact, dec.columns)):
            window = bars.observe(
                [GpuReplayBatch(columns, 1, dec.sequence, dec.wire_count, dec.offsets, recv, 0)]
            )
            bars.synchronize()
            assert bars.expected == sequence + len(rows) and bars.sequence_gaps == 0
            risk.offer(window)
            results.append(risk.poll().result)
        ids = window.book_ids.get()
        np.testing.assert_array_equal(np.sort(ids), np.sort(active))
        if end == 62:
            old_ids, old_rows = ids, window.rows.get()
        if end in (64, 66):
            np.testing.assert_array_equal(ids[:245], old_ids)
            shift = end - 62
            np.testing.assert_array_equal(window.rows.get()[:-shift, :245], old_rows[shift:])
        dense, sparse = results
        assert sparse["eligible"] == (265 if end == 127 else 245)
        for field in ("eligible_indices", "heatmap_indices", "annual_vol", "heatmap"):
            assert np.asarray(dense[field]).tobytes() == np.asarray(sparse[field]).tobytes(), field
        assert sparse["pairs"] == 64 * 63 // 2
        sequence += len(rows)
        start = end
    for _, risk in (control, compact):
        risk.stop()
