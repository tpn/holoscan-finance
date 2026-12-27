# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional native replay backend. Build with FINANCE_PERFECTHASH_CPU.

Inputs must remain unchanged until the call returns. Decoders share an immutable
directory. Each bars engine belongs to one ordered stream. Calls serialize per engine.
Only adapters and closed-window publication run in Python.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import wraps
from threading import RLock

import numpy as np

from .bars import QuoteBars
from .gpu_bars import GpuReplayBatch
from .gpu_decoder import DecodeCounts
from .gpu_sbe import FIELDS, DecodedPackets
from .records import EVENT_DTYPE, ReplayBatch
from .sequence import SequenceTracker

_EMPTY = np.empty(0, np.int64)
_COUNTS = ("packets", "received_messages", "messages", "rejected_packets")


def _native():
    from .. import _perfecthash_cpu

    return _perfecthash_cpu


@dataclass
class NativeBatch:
    generation: int
    events: np.ndarray
    frames: np.ndarray
    packet_recv_ns: np.ndarray

    n_packets = property(lambda self: len(self.frames))
    sequence = property(lambda self: self.frames["sequence"])
    wire_count = property(lambda self: self.frames["wire"])
    events_per_packet = property(lambda self: self.frames["count"])

    def replay_batches(self):
        rows = np.zeros(len(self.events), EVENT_DTYPE)
        for field, _ in FIELDS:
            rows[field] = self.events[field]
        return [
            ReplayBatch(
                rows[at : at + count], self.generation, int(recv), int(seq), wire_count=int(wire)
            )
            for at, count, recv, seq, wire in zip(
                self.frames["offset"],
                self.events_per_packet,
                self.packet_recv_ns,
                self.sequence,
                self.wire_count,
                strict=True,
            )
        ]


class NativeDecoder:
    """No keys selects the dense ID profile. With keys, book IDs are directory ordinals."""

    def __init__(self, universe, *, threads=1, keys=None):
        if keys is not None:
            keys = np.require(keys, dtype=np.uint64, requirements=["C", "A"])
        self._decoder = _native().Decoder(universe, threads, keys)
        self.info = self._decoder.info

    def decode_packets(self, slots, lens, *, midnight_ns, keep=None):
        frames, events = self._decoder.slots(slots, lens, midnight_ns, keep, None, _EMPTY, 0)
        return DecodedPackets(
            frames["status"],
            frames["count"],
            frames["wire"],
            frames["sequence"],
            frames["offset"],
            {name: events[name] for name, _ in FIELDS},
        )

    def decode_group(self, batch, directory):
        items = [
            (p, r) for p, r, _, peer in batch.items if peer and peer[1] == directory.sender_port
        ]
        stale = len(batch.items) - len(items)
        if not items:
            return [], DecodeCounts(0, stale, 0)
        payloads, recv = zip(*items)
        frames, events = self._decoder.payloads(payloads, directory.midnight_ns, None, _EMPTY, 0)
        ok = frames["status"] == 0
        good = int(ok.sum())
        groups = []
        if good:
            groups.append(
                NativeBatch(
                    directory.generation, events, frames[ok], np.asarray(recv, np.int64)[ok]
                )
            )
        return groups, DecodeCounts(len(events), stale, len(items) - good)

    def decode_host(self, batch, directory):
        groups, counts = self.decode_group(batch, directory)
        return groups[0].replay_batches() if groups else [], counts


def _frames(offsets, total, sequence=0, wire=None):
    frames = np.zeros(len(offsets), _native().frame_dtype)
    frames["offset"] = offsets
    frames["count"] = np.diff(np.r_[offsets, total])
    frames["sequence"] = sequence
    frames["wire"] = frames["count"] if wire is None else wire
    return frames


def _host_events(rows):
    events = np.empty(len(rows), _native().event_dtype)
    for name, _ in FIELDS:
        events[name] = rows[name]
    return events


def _from_gpu(batch, threads):
    import cupy as cp

    # gpu_sbe._columns allocates one aligned byte buffer for the entire group.
    # Compacted and external columns need separate copies.
    cols = [batch.columns[name] for name, _ in FIELDS]
    base = cols[0].base
    if (
        isinstance(base, cp.ndarray)
        and base.dtype == cp.uint8
        and base.ndim == 1
        and base.flags.c_contiguous
        and all(c.base is base and c.flags.c_contiguous for c in cols)
    ):
        raw = cp.asnumpy(base)
        host = [np.frombuffer(raw, c.dtype, c.size, c.data.ptr - base.data.ptr) for c in cols]
    else:
        host = [cp.asnumpy(c) for c in cols]
    events = _native().from_columns(*host, threads)
    frames = _frames(batch.packet_offsets, len(events), batch.sequence, batch.wire_count)
    return NativeBatch(batch.generation, events, frames, batch.packet_recv_ns)


def _serialized(method):
    # Keep the Python window and counters in the same order as native commits.
    # SequenceTracker may call reset_marks and observe within observe_sequence.
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return call


class NativeQuoteBars:
    """Wire-order stripe updates, immutable closed rows and the QuoteBars host interface."""

    def __init__(self, symbols, *, threads=1, **settings):
        self._lock = RLock()
        config = QuoteBars([], **settings)
        self.symbols = symbols
        self.threads = threads
        self.bar_ns, self.stale_ns = config.bar_ns, config.stale_ns
        self.window_bars, self.min_bars = config.window_bars, config.min_bars
        self.max_spread_bps = config.max_spread_bps
        self.rows, self.marks, self.times = config.rows, config.marks, config.times
        self.boundary = self.first_boundary = None
        self.last_event_ns = self.completed_bars = self.bar_recv_ns = 0
        self.events = self.quotes = self.trades = self.invalid_quotes = self.late_events = 0
        self._bars = _native().Bars(
            len(symbols), threads, self.bar_ns, self.stale_ns, self.window_bars, self.max_spread_bps
        )

    counts = _serialized(QuoteBars.counts)
    window = _serialized(QuoteBars.window)
    window_parts = _serialized(QuoteBars.window_parts)
    mid = property(lambda self: self._bars.arrays()[0])
    trade = property(lambda self: self._bars.arrays()[1])
    volume = property(lambda self: self._bars.arrays()[2])
    quote_time = property(lambda self: self._bars.arrays()[3])
    previous = property(lambda self: self._bars.arrays()[4])

    @_serialized
    def symbol_arrays(self):
        return self._bars.arrays()[:4]

    @_serialized
    def reset_marks(self):
        self._bars.reset_marks()

    def _publish(self, result, history=None):
        (
            expected,
            stale,
            gaps,
            closed,
            boundary,
            first,
            self.last_event_ns,
            self.bar_recv_ns,
            self.completed_bars,
            self.events,
            self.quotes,
            self.trades,
            self.invalid_quotes,
            self.late_events,
        ) = result
        self.boundary, self.first_boundary = boundary or None, first or None
        for bar in closed:
            if bar is None:
                self.rows.clear()
                self.marks.clear()
                self.times.clear()
                continue
            time, marks, row, run = bar
            self.times.append(time)
            self.marks.append(marks)
            self.rows.append(row)
            if history is not None:
                history[run].append((time, row))
        return expected, stale, gaps

    @_serialized
    def observe(self, batch):
        """Observe an already sequenced ReplayBatch, including combined packet timestamps."""
        if not len(batch.events):
            return
        offsets, recv = batch.packet_offsets, batch.packet_recv_ns
        if offsets is None:
            offsets, recv = [0], [batch.recv_wall_ns]
        result = self._bars.observe(
            _host_events(batch.events),
            _frames(offsets, len(batch.events)),
            np.asarray(recv, np.int64),
            0,
            False,
        )
        self._publish(result)

    @_serialized
    def observe_sequence(self, batches, generation, expected):
        """SequenceTracker rules over one graph message. Stale generations never touch state."""
        if (
            len(batches) == 1
            and isinstance(batches[0], ReplayBatch)
            and batches[0].packet_offsets is not None
        ):
            # A precombined batch carries only its first sequence. Preserve the
            # individual receive stamps through the regular observe interface.
            tracker = SequenceTracker(generation, expected)
            tracker.observe(self, batches)
            return tracker.expected, tracker.stale_packets, tracker.sequence_gaps
        stale = 0
        groups = []
        for batch in batches:
            if batch.generation != generation:
                stale += getattr(batch, "n_packets", 1)
            elif isinstance(batch, ReplayBatch):
                frames = _frames([0], len(batch.events), batch.sequence, batch.sequence_count)
                groups.append(
                    NativeBatch(
                        generation,
                        _host_events(batch.events),
                        frames,
                        np.array([batch.recv_wall_ns], np.int64),
                    )
                )
            elif isinstance(batch, GpuReplayBatch):
                groups.append(_from_gpu(batch, self.threads))
            elif isinstance(batch, NativeBatch):
                groups.append(batch)
            else:
                raise TypeError(f"unsupported batch {type(batch).__name__}")
        if not groups:
            return expected, stale, 0
        if len(groups) == 1:
            group = groups[0]
            events, frames, recv = group.events, group.frames, group.packet_recv_ns
        else:
            events = np.concatenate([g.events for g in groups], dtype=_native().event_dtype)
            frames = np.concatenate([g.frames for g in groups], dtype=_native().frame_dtype)
            frames["offset"] = np.cumsum(frames["count"], dtype=np.int64) - frames["count"]
            recv = np.concatenate([g.packet_recv_ns for g in groups])
        result = self._bars.observe(events, frames, recv, expected, True)
        expected, skipped, gaps = self._publish(result)
        return expected, stale + skipped, gaps

    @_serialized
    def decode_observe(self, decoder, slots, lens, *, midnight_ns, recv_ns, expected):
        result, counts = decoder._decoder.slots(
            slots, lens, midnight_ns, None, self._bars, recv_ns, expected
        )
        return (*self._publish(result), dict(zip(_COUNTS, counts, strict=True)))

    @_serialized
    def feed_capture(self, decoder, payloads, midnight_ns, expected):
        """Mirror HostReference._observe, retaining one window per pending run."""
        counts = dict.fromkeys(_COUNTS, 0)
        history = defaultdict(lambda: deque(maxlen=self.window_bars))
        stale = gaps = 0
        chunk = 4096
        for base in range(0, len(payloads), chunk):
            part = payloads[base : base + chunk]
            recv = np.arange(base, base + len(part), dtype=np.int64)
            result, stats = decoder._decoder.payloads(part, midnight_ns, self._bars, recv, expected)
            expected, s, g = self._publish(result, history)
            stale += s
            gaps += g
            for key, count in zip(_COUNTS, stats, strict=True):
                counts[key] += count
        times, rows = [], []
        for retained in history.values():
            for stamp, row in retained:
                times.append(stamp)
                rows.append(row)
        return expected, stale, gaps, counts, times, rows
