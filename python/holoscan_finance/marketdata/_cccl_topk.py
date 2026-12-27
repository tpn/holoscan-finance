# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional CUB selectors. The CMake build stages the C ABI library on PYTHONPATH."""

import ctypes as ct
from functools import cache
from importlib.util import find_spec


@cache
def _library():
    spec = find_spec("_hf_cccl_topk")
    if spec is None:
        return None
    lib = ct.CDLL(spec.origin)
    ptr, integer = ct.c_void_p, ct.c_int
    workspace = [ptr, ct.POINTER(ct.c_size_t), ptr]
    lib.GlobalTopK.argtypes = [*workspace, ptr, ptr, ptr, integer, integer, ptr, ptr]
    if hasattr(lib, "BatchedTopK"):
        lib.BatchedTopK.argtypes = [*workspace, ptr, integer, integer, integer, ptr, ptr]
    return lib


def available(batched=False):
    try:
        lib = _library()
    except OSError:
        return False
    return lib is not None and (not batched or hasattr(lib, "BatchedTopK"))


@cache
def compatible(device, batched):
    """Check the installed module has a runnable kernel image on this GPU."""
    import cupy as cp

    if not available(batched):
        return False
    scores = cp.arange(32, dtype=cp.float64)
    try:
        if batched:
            batched_topk(scores[None, :], 8)
        else:
            global_topk(scores, cp.ones(32, bool), cp.arange(32, dtype=cp.uint32), 8)
    except cp.cuda.runtime.CUDARuntimeError as error:
        # cudaErrorInvalidDeviceFunction, cudaErrorNoKernelImageForDevice,
        # cudaErrorUnsupportedPtxVersion. Do not hide execution errors.
        if error.status in (98, 209, 222):
            return False
        raise
    return True


def _check(cp, array, dtype, ndim):
    if not (
        isinstance(array, cp.ndarray)
        and array.ndim == ndim
        and array.dtype == dtype
        and array.flags.c_contiguous
        and array.device.id == cp.cuda.runtime.getDevice()
        and array.data.ptr % array.itemsize == 0
    ):
        raise ValueError(f"expected a contiguous {ndim}D {dtype} array on the current GPU")


def _select(cp, fn, shape, key_bytes, *inputs):
    """Return column positions and CUB temporary storage bytes, excluding outputs."""
    out = cp.empty(shape, dtype=cp.int32)
    keys = cp.empty(out.size * key_bytes, dtype=cp.uint8)
    size = ct.c_size_t()
    args = (ct.byref(size), cp.cuda.get_current_stream().ptr, *inputs, keys.data.ptr, out.data.ptr)
    error = fn(None, *args)
    if error:
        raise cp.cuda.runtime.CUDARuntimeError(error)
    storage = cp.empty(max(1, size.value), dtype=cp.uint8)
    error = fn(storage.data.ptr, *args)
    if error:
        raise cp.cuda.runtime.CUDARuntimeError(error)
    return out, size.value


def global_topk(obs, eligible, ids, k):
    """Select K columns by descending eligible variance, then ascending unique BookId."""
    import cupy as cp

    _check(cp, obs, cp.float64, 1)
    _check(cp, eligible, cp.bool_, 1)
    _check(cp, ids, cp.uint32, 1)
    n = obs.size
    if eligible.size != n or ids.size != n or not 1 <= k <= n <= 0x7FFFFFFF:
        raise ValueError("expected matching vectors and 1 <= k <= count <= INT_MAX")
    return _select(
        cp, _library().GlobalTopK, k, 16, obs.data.ptr, eligible.data.ptr, ids.data.ptr, n, k
    )


def batched_topk(scores, k):
    """Select local positions in each BookId-ordered row, with -inf for exclusions."""
    import cupy as cp

    _check(cp, scores, cp.float64, 2)
    roots, width = scores.shape
    if not 1 <= roots <= 0x7FFFFFFF or not 1 <= k <= min(32, width) or width > 1024:
        raise ValueError("expected nonempty rows of width <= 1024 and k in 1..min(32, width)")
    return _select(cp, _library().BatchedTopK, (roots, k), 8, scores.data.ptr, roots, width, k)
