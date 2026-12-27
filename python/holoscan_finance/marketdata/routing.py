# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded BookId directories for the optional CompactPilot SBE v1 decoder."""

from __future__ import annotations

import functools
import importlib.util
import os
import sysconfig
from dataclasses import dataclass

import numpy as np

from .sbe_codec import INSTRUMENT_KEY_NULL, MAX_SEQUENCE

LAYOUTS = ("Packed16", "Split12", "Tag16")
POLICIES = ("RejectPacket", "DropUnknownObservation")


def select_layout(count: int, l2_bytes: int) -> str:
    """Prefer a single vector load where the payload leaves headroom in L2."""
    if l2_bytes <= 32 << 20 or 16 * count > 0.75 * l2_bytes:
        return "Split12"
    return "Packed16"


@functools.cache
def _library():
    path = os.environ.get("HF_ROUTER_LIBRARY")
    if not path or not path.endswith(sysconfig.get_config_var("EXT_SUFFIX")):
        raise RuntimeError(
            "Build with -DHOLOSCAN_FINANCE_WITH_PERFECTHASH=ON and set HF_ROUTER_LIBRARY "
            "to the hf_router extension for this Python ABI"
        )
    spec = importlib.util.spec_from_file_location("hf_router", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _keys(values):
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in "iu" or (values.dtype.kind == "i" and (values < 0).any()):
            raise ValueError("InstrumentKey must be an unsigned integer")
    else:
        values = tuple(values)
        if not all(
            (type(k) is int or isinstance(k, np.integer)) and 0 <= int(k) < 2**64 for k in values
        ):
            raise ValueError("InstrumentKey must be an unsigned integer")
    keys = np.array(values, dtype=np.uint64, copy=True, order="C")
    if keys.ndim != 1:
        raise ValueError("invalid directory size")
    if np.any(keys == INSTRUMENT_KEY_NULL):
        raise ValueError("null InstrumentKey in directory")
    return keys


class _Table:
    """A complete immutable device image and its host BookId -> key mapping."""

    def __init__(self, slots, layout, start):
        import cupy as cp

        self.device = cp.cuda.runtime.getDevice()
        self.start = start
        self.slots = slots
        slots.flags.writeable = False
        ids = np.flatnonzero(slots != INSTRUMENT_KEY_NULL).astype(np.uint32)
        self.count = len(ids)
        if not self.count:
            raise ValueError("empty directory")
        index = LAYOUTS.index(layout)
        self.payload = cp.empty(self.count * (16, 12, 14)[index], cp.uint8)
        keys, books = cp.asarray(slots[ids]), cp.asarray(ids)
        self.handle, size = _library().build(
            keys.data.ptr,
            books.data.ptr,
            self.count,
            index,
            self.payload.data.ptr,
            cp.cuda.get_current_stream().ptr,
        )
        self.nbytes = self.payload.nbytes + size


@dataclass(frozen=True, eq=False)
class Recycling:
    """The small part of a snapshot needed by the ordered bars consumer."""

    number: int
    sequence: int
    retired: np.ndarray


@dataclass(frozen=True, eq=False)
class DirectoryEpoch:
    """Launch snapshot. The native handle retains just the last pair of images."""

    before: _Table
    after: _Table
    sequence: int
    policy: str
    number: int = 0
    recycling: Recycling | None = None
    added: object = None

    def launch(self, args, capacity):
        import cupy as cp

        if self.before.device != cp.cuda.runtime.getDevice():
            raise ValueError("directory belongs to another CUDA device")
        status = _library().decode(
            self.before.handle,
            self.after.handle,
            self.before.start,
            self.sequence,
            self.added.data.ptr if self.added is not None else 0,
            self.policy == "RejectPacket",
            capacity,
            cp.cuda.get_current_stream().ptr,
            *(x.data.ptr if isinstance(x, cp.ndarray) else int(x) for x in args),
        )
        if status:
            raise RuntimeError(f"CompactPilot decode launch failed ({status})")


class CompactPilot:
    """Reload by key at an increasing wire sequence, preserving surviving BookIds.

    Finish each reload before decoding its crossing batch. Drain the previous
    cutover before scheduling the next one. In-flight launches retain their own
    snapshot. The next cutover may fall inside a packet.
    """

    def __init__(
        self, keys, *, capacity=None, initial_size=None, layout="auto", policy="RejectPacket"
    ):
        import cupy as cp

        if policy not in POLICIES:
            raise ValueError("invalid unknown-key policy")
        keys = _keys(keys)
        self.capacity = len(keys) if capacity is None else capacity
        initial = len(keys) if initial_size is None else initial_size
        if (
            type(initial) is not int
            or type(self.capacity) is not int
            or not 1 <= initial <= len(keys) <= self.capacity <= 0xFFFFFFFF
        ):
            raise ValueError("invalid directory size")
        l2 = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())["l2CacheSize"]
        self.layout = select_layout(self.capacity, l2) if layout == "auto" else layout
        slots = np.full(self.capacity, INSTRUMENT_KEY_NULL, np.uint64)
        slots[:initial] = keys[:initial]
        self._suffix = keys[initial:].copy()
        first = _Table(slots, self.layout, 1)
        self._handle = _library().create(DirectoryEpoch(first, first, MAX_SEQUENCE, policy))

    def snapshot(self) -> DirectoryEpoch:
        return _library().snapshot(self._handle)

    def reload(self, sequence: int, *, retire=(), add=()) -> np.ndarray:
        """Retire keys and assign free BookIds to additions in input order.

        With no explicit changes, publish the manifest's reserved suffix.
        Duplicate keys, over-capacity updates and lost publication races leave
        the published directory unchanged.
        """
        import cupy as cp

        old = self.snapshot()
        if type(sequence) is not int or not old.after.start < sequence < MAX_SEQUENCE:
            raise ValueError("invalid cutover sequence")
        retired, added = _keys(retire), _keys(add)
        if not len(retired) and not len(added):
            if old.number or not len(self._suffix):
                raise ValueError("no pending additions")
            added = self._suffix
        elif not old.number and len(self._suffix):
            raise ValueError("publish the reserved suffix before explicit updates")
        slots = old.after.slots.copy()
        removed = np.flatnonzero(np.isin(slots, retired)).astype(np.uint32)
        if len(removed) != len(retired):
            raise ValueError("unknown or duplicate retirement")
        if np.intersect1d(retired, added).size:
            raise ValueError("a surviving key cannot be retired and added together")
        slots[removed] = INSTRUMENT_KEY_NULL
        free = np.flatnonzero(slots == INSTRUMENT_KEY_NULL)
        if len(added) > len(free):
            raise ValueError("directory capacity exceeded")
        ids = free[: len(added)].astype(np.uint32)
        slots[ids] = added
        recycling = old.recycling
        if len(removed):
            removed.flags.writeable = False
            number = recycling.number + 1 if recycling else 1
            recycling = Recycling(number, sequence, removed)
        with cp.cuda.Device(old.after.device):
            # Pack explicit ordinals even when previous retirements left holes.
            # Build synchronizes this stream before publication.
            mask = cp.zeros(self.capacity, cp.uint8)
            mask[cp.asarray(ids)] = 1
            table = _Table(slots, self.layout, sequence)
        new = DirectoryEpoch(
            old.after, table, sequence, old.policy, old.number + 1, recycling, mask
        )
        if not _library().publish(self._handle, old, new):
            raise ValueError("directory changed during reload")
        return ids

    @classmethod
    def from_directory(cls, directory, **kwargs):
        router = cls(directory.instrument_keys, initial_size=directory.initial_size, **kwargs)
        if directory.reload_sequence is not None:
            router.reload(directory.reload_sequence)
        return router
