# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SBE v1 directory retirement through decode, closed bars and sparse risk."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from library.test_sparse_sbe import GOLDEN_V1, MIDNIGHT

from holoscan_finance.analytics.rolling import RollingRisk
from holoscan_finance.equity.synthetic import sparse_directory
from holoscan_finance.marketdata import sbe_codec as sbe
from holoscan_finance.marketdata.bar_builder import BarBuilder
from holoscan_finance.marketdata.gpu_decoder import GpuSbeDecoder
from holoscan_finance.marketdata.gpu_sbe import SLOT_BYTES, inspect_packets
from holoscan_finance.marketdata.records import QUOTE, TRADE
from holoscan_finance.settings import BarSettings

cp = pytest.importorskip("cupy")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not os.getenv("HF_ROUTER_LIBRARY"), reason="requires the optional v1 router"
    ),
]

PERIOD = 5_000_000_000


class Feed:
    def __init__(self, keys, mode="sparse-topk"):
        self.directory = SimpleNamespace(
            instrument_keys=keys.copy(),
            initial_size=len(keys),
            universe=len(keys),
            wire_version=1,
            generation=1,
            symbols=range(len(keys)),
            reload_sequence=None,
            sender_port=5000,
            midnight_ns=MIDNIGHT,
        )
        self.decode = GpuSbeDecoder()
        self.decode.prepare(self.directory)
        self.bars = BarBuilder(BarSettings(stale_seconds=310, min_bars=2), risk_mode=mode)
        self.bars.reset(self.directory)
        self.sequence = 1

    def send(self, keys, ids, bar, kind=QUOTE):
        # Full 25-entry packets, or a single short crossing packet.
        width = min(len(ids), 25)
        n = len(ids) // width
        slots = np.zeros((n, SLOT_BYTES), np.uint8)
        length = 24 + width * 56
        slots[:, :24] = np.frombuffer(GOLDEN_V1, np.uint8, 24)
        slots[:, 8:16].view("<u8")[:, 0] = self.sequence + np.arange(n) * width
        slots[:, 22:24].view("<u2")[:, 0] = width
        entries = slots[:, 24:length].view(sbe.ENTRY_DTYPE_V1)
        entries[:] = np.frombuffer(GOLDEN_V1, sbe.ENTRY_DTYPE_V1, 1, 24)
        entries["InstrumentKey"] = keys.reshape(n, width)
        entries["TransactTime"] = MIDNIGHT + np.asarray(bar) * PERIOD + 1
        entries["EntryType"] = kind
        price = (100 + ids.reshape(n, width) % 17 + bar) * 10000
        entries["BidPx"] = entries["OfferPx"] = entries["LastPx"] = price
        entries["LastQty"] = 11
        slots = cp.asarray(slots)
        header = inspect_packets(slots, cp.full(n, length, cp.int32))
        header[:, 1] = self.directory.sender_port
        batches, counts = self.decode.decode(
            slots,
            header,
            np.full(n, self.directory.sender_port),
            np.arange(n),
            self.directory,
            max_events=len(ids),
        )
        assert counts.messages == len(ids) and not (
            counts.stale or counts.malformed or counts.unknown
        )
        np.testing.assert_array_equal(batches[0].columns["symbol_id"].get(), ids)
        window = self.bars.observe(batches)
        self.sequence += len(ids)
        assert self.bars.expected == self.sequence
        assert self.bars.stale_packets == self.bars.sequence_gaps == 0
        return window, counts.additions


@pytest.mark.parametrize("mode", ["dense", "sparse-topk"])
def test_inside_packet_cutover_and_old_window(mode):
    keys = np.arange(32, dtype=np.uint64)
    feed = Feed(keys, mode)
    for t in range(4):
        window, _ = feed.send(keys[:5], keys[:5], t)
    before = cp.stack(window.parts).get()
    for epoch in range(1, 4):
        key = 100 + epoch
        # Last quote of the old bar and two observations of the new identity.
        cut = feed.sequence + 1
        ids = feed.decode.reload(cut, retire=[int(keys[1])], add=[key])
        assert ids.tolist() == [1]
        batch = np.array([keys[1], key, key, 2], np.uint64)
        bar = np.array([epoch + 2, epoch + 3, epoch + 3, epoch + 3])
        updated, hits = feed.send(batch, np.array([1, 1, 1, 2]), bar)
        assert updated.directory_epoch == epoch and hits == 2
        assert cp.isnan(feed.bars.engine.d_previous[1])
        assert int(feed.bars.engine.d_mid[1]) == 104 + epoch
        keys[1] = key
        np.testing.assert_array_equal(cp.stack(window.parts).get(), before)
    assert feed.bars.engine.completed_bars == 6


def test_reject_reuse_in_the_same_open_bar():
    feed = Feed(np.arange(32, dtype=np.uint64))
    feed.send(np.array([7]), np.array([7]), 1)
    feed.decode.reload(2, retire=[7], add=[70])
    with pytest.raises(ValueError, match="new bar"):
        feed.send(np.array([70]), np.array([7]), 1)


def _check_history(engine, window, born, bar):
    """Check every column and all 60 rows against the known synthetic path."""
    ids = window.book_ids
    np.testing.assert_array_equal(np.sort(ids.get()), np.arange(len(born)))
    start = cp.asarray(born)[ids]
    # The 17 price paths have independent host FP64 return oracles.
    prices = np.arange(100, 117, dtype=np.float64)
    group = ids % 17
    assert len(window.parts) == 60
    assert window.times.tolist() == [MIDNIGHT + t * PERIOD for t in range(bar - 59, bar + 1)]
    for t, marks, returns in zip(range(bar - 60, bar), engine.marks, window.parts, strict=True):
        current = prices + (t if t >= 58 else 0)
        previous = prices + (t - 1 if t > 58 else 0)
        expected = cp.asarray(current)[group]
        assert bool(cp.all(cp.where(start > t, cp.isnan(marks), marks == expected)))
        reference = cp.asarray(np.log(current / previous))[group]
        # Synthetic prices are positive and nondecreasing, so adjacent
        # nonnegative doubles have adjacent signed integer representations.
        distance = cp.abs(returns.view(cp.int64) - reference.view(cp.int64))
        assert bool(cp.all(cp.where(start >= t, cp.isnan(returns), distance <= 1)))


@pytest.mark.parametrize("roots", [1, pytest.param(1500, marks=pytest.mark.slow)])
def test_three_epochs_of_bounded_recycling(roots):
    n = roots * 1000
    count = roots * 20
    options = np.asarray(sparse_directory(0, roots, count)[1], np.uint64)
    keys = options[:n].copy()
    feed = Feed(keys)
    ids = np.arange(n, dtype=np.int64)
    born = np.zeros(n, np.int32)
    engine = feed.bars.engine
    risk = RollingRisk(risk_mode="sparse-topk", topk_cov=256, min_interval_ns=0)
    risk.start()

    def sweep(t, kind=QUOTE):
        hits, latest = 0, None
        for i in range(0, n, 100_000):
            chunk = ids[i : i + 100_000]
            window, added = feed.send(keys[chunk], chunk, t, kind)
            hits += added
            if window is not None:
                latest = window
        return latest, hits

    try:
        sweep(0, TRADE)
        sweep(0)
        for bar in range(58, 62):
            window, _ = sweep(bar)
        for epoch in range(3):
            bar = 61 + epoch * 2
            if epoch:
                # Each set spans every root. The second new strike is 101.
                retired = ids[epoch - 1 :: 50]
                new = options[n:] + (epoch - 1) * 1000
                assigned = feed.decode.reload(feed.sequence, retire=keys[retired], add=new)
                np.testing.assert_array_equal(assigned, retired)
                assert len(assigned) == count and assigned.max() < 1_550_000
                keys[assigned] = new
                born[assigned] = bar - 1
                _, hits = sweep(bar - 1)
                assert hits == count
                assert bool(cp.isnan(engine.d_previous[cp.asarray(retired)]).all())
                window, hits = sweep(bar)
                assert hits == count
            feed.bars.synchronize()
            assert window.generation == 1 and window.directory_epoch == epoch
            assert feed.decode.routing()["epoch"] == epoch
            assert engine.completed_bars == bar
            assert engine.events == feed.sequence - 1 and not engine.late_events
            np.testing.assert_array_equal(engine.mid, 100 + ids % 17 + bar)
            np.testing.assert_array_equal(engine.quote_time, MIDNIGHT + bar * PERIOD + 1)
            np.testing.assert_array_equal(engine.trade, np.where(born, np.nan, 100 + ids % 17))
            np.testing.assert_array_equal(engine.volume, np.where(born, 0, 11))
            _check_history(engine, window, born, bar)
            risk.offer(window)
            result = risk.poll().result
            assert result["method"] == "rebuild"
            np.testing.assert_array_equal(result["eligible_indices"], ids[born == 0])
            assert result["eligible"] == n - epoch * count
    finally:
        risk.stop()
