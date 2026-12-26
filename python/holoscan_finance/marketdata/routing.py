# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Device-resident CompactPilot directories for the optional SBE v1 decoder.

The manifest reserves BookIds for all strikes. The current prefix is tradable
immediately. Publish a larger prefix before the first batch crossing its wire
sequence. No receiver generation or bar state changes at that boundary.
"""

from __future__ import annotations

import ctypes as ct
import functools
import os
import threading
import weakref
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
    try:
        lib = ct.CDLL(os.environ.get("HF_ROUTER_LIBRARY", "libhf_router.so"))
    except OSError as exc:
        raise RuntimeError("SBE v1 needs -DFINANCE_BUILD_ROUTER=ON and HF_ROUTER_LIBRARY") from exc
    ptr, u32, i32, u64, i64 = ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_uint64, ct.c_int64
    lib.BuildDirectory.argtypes = [ptr, u32, i32, ptr, ptr, ct.POINTER(ptr), ct.POINTER(u64)]
    lib.ReleaseDirectory.argtypes = [ptr]
    lib.ReleaseDirectory.restype = None
    lib.DecodeSparse.argtypes = [
        ptr,
        ptr,
        u64,
        i32,
        i64,
        ptr,  # epoch, capacity and stream
        ptr,
        i32,
        ptr,
        ptr,
        i64,
        i32,
        u64,
        u32,
        ptr,
        ptr,  # packet batch
    ] + [ptr] * 10  # observation columns in gpu_sbe.FIELDS order
    return lib


def _release(device, handle):
    with device:
        _library().ReleaseDirectory(handle)


class _Table:
    def __init__(self, keys, layout):
        import cupy as cp

        self.device = cp.cuda.Device()
        self.count = len(keys)
        self.layout = layout
        index = LAYOUTS.index(layout)
        self.payload = cp.empty(self.count * (16, 12, 14)[index], cp.uint8)
        source = cp.asarray(keys)
        self.handle = ct.c_void_p()
        size = ct.c_uint64()
        status = _library().BuildDirectory(
            source.data.ptr,
            self.count,
            index,
            self.payload.data.ptr,
            cp.cuda.get_current_stream().ptr,
            ct.byref(self.handle),
            ct.byref(size),
        )
        if status:
            raise RuntimeError(f"CompactPilot construction failed ({status:#x})")
        weakref.finalize(self, _release, self.device, self.handle)
        self.nbytes = self.payload.nbytes + size.value


@dataclass(frozen=True)
class DirectoryEpoch:
    """One immutable launch snapshot, including references to both table owners."""

    before: _Table
    after: _Table
    sequence: int
    policy: str

    def launch(self, args, capacity):
        import cupy as cp

        if self.before.device.id != cp.cuda.runtime.getDevice():
            raise ValueError("directory belongs to another CUDA device")
        status = _library().DecodeSparse(
            self.before.handle,
            self.after.handle,
            self.sequence,
            self.policy == "RejectPacket",
            capacity,
            cp.cuda.get_current_stream().ptr,
            *(x.data.ptr if isinstance(x, cp.ndarray) else int(x) for x in args),
        )
        if status:
            raise RuntimeError(f"CompactPilot decode launch failed ({status})")


class CompactPilot:
    """One append-only, two-epoch directory on the current device."""

    def __init__(self, keys, *, initial_size=None, layout="auto", policy="RejectPacket"):
        import cupy as cp

        if policy not in POLICIES:
            raise ValueError("invalid unknown-key policy")
        if isinstance(keys, np.ndarray):
            if keys.dtype.kind not in "iu" or (keys.dtype.kind == "i" and (keys < 0).any()):
                raise ValueError("InstrumentKey must be an unsigned integer")
        elif not all(
            (type(k) is int or isinstance(k, np.integer)) and 0 <= k < 2**64 for k in keys
        ):
            raise ValueError("InstrumentKey must be an unsigned integer")
        self._keys = np.array(keys, dtype=np.uint64, copy=True, order="C")
        self._keys.flags.writeable = False
        self.capacity = self._keys.size
        initial = self.capacity if initial_size is None else initial_size
        if (
            self._keys.ndim != 1
            or type(initial) is not int
            or not 1 <= initial <= self.capacity <= 0xFFFFFFFF
        ):
            raise ValueError("invalid directory size")
        if np.any(self._keys == INSTRUMENT_KEY_NULL):
            raise ValueError("null InstrumentKey in directory")
        l2 = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())["l2CacheSize"]
        self.layout = select_layout(self.capacity, l2) if layout == "auto" else layout
        first = _Table(self._keys[:initial], self.layout)
        self._epoch = DirectoryEpoch(first, first, MAX_SEQUENCE, policy)
        self._lock = threading.Lock()

    def snapshot(self) -> DirectoryEpoch:
        with self._lock:
            return self._epoch

    def reload(self, sequence: int) -> None:
        """Publish the reserved suffix. The old image remains valid for queued packets."""
        old = self.snapshot()
        if type(sequence) is not int or not 2 <= sequence < MAX_SEQUENCE:
            raise ValueError("invalid cutover sequence")
        if old.after.count == self.capacity:
            raise ValueError("no pending additions")
        with old.before.device:
            second = _Table(self._keys, self.layout)
        with self._lock:
            if self._epoch is not old:
                raise ValueError("directory already reloaded")
            self._epoch = DirectoryEpoch(old.before, second, sequence, old.policy)

    @classmethod
    def from_directory(cls, directory, **kwargs):
        router = cls(directory.instrument_keys, initial_size=directory.initial_size, **kwargs)
        if directory.reload_sequence is not None:
            router.reload(directory.reload_sequence)
        return router
