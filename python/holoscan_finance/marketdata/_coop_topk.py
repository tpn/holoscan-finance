# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One CuTe DSL thread block per root, with deterministic boundary ties."""

from functools import cache


@cache
def available():
    try:
        import cuda.coop.cutlass as coop
        from cutlass import cute
    except (ImportError, OSError):
        return False
    return callable(getattr(cute, "compile", None)) and all(
        callable(getattr(coop, name, None))
        for name in (
            "topk_max_pairs",
            "ThreadData",
            "inclusive_scan",
            "exclusive_sum",
            "this_block",
        )
    )


def _arguments(src, dest, roots, width, k, stream):
    import cutlass
    from cuda.bindings import driver
    from cutlass.cute.runtime import make_ptr

    return (
        make_ptr(cutlass.Float64, src, cutlass.AddressSpace.gmem, assumed_align=8),
        make_ptr(cutlass.Int32, dest, cutlass.AddressSpace.gmem, assumed_align=4),
        roots,
        width,
        k,
        driver.CUstream(stream),
    )


@cache
def _launcher(device):
    """Compile once per GPU. All matrix dimensions and pointers are runtime inputs."""
    import cuda.coop.cutlass as coop
    import cutlass
    from cuda.bindings import driver
    from cutlass import cute

    @cute.kernel
    def select(scores: cute.Pointer, output: cute.Pointer, width: cutlass.Int32, k: cutlass.Int32):
        root = cute.arch.block_idx()[0]
        block = coop.this_block()
        lane = cutlass.Int32(block.rank())
        inputs = cute.make_tensor(scores, cute.make_layout((width, cute.arch.grid_dim()[0])))
        value = cutlass.Float64(0.0)
        if lane < width:
            value = inputs[lane, root]
        keys = coop.ThreadData(1)
        keys[0] = value
        positions = coop.ThreadData(1)
        positions[0] = lane
        values, indices = coop.topk_max_pairs(block, keys, positions, k=k, valid_items=width)

        # TopK can return arbitrary members of the last tie. Keep all strictly
        # better pairs, then fill the remaining slots from the original row in
        # ascending BookId order. Only the first k TopK outputs are defined.
        score = cutlass.Float64(float("inf"))
        if lane < k:
            score = values[0]
        threshold = coop.ThreadData(1)
        coop.inclusive_scan(block, score, scan_op="min", aggregate_output=threshold)
        winner = (lane < k) & (score > threshold[0])
        tied = (lane < width) & (keys[0] == threshold[0])
        count = coop.ThreadData(1)
        slot = coop.exclusive_sum(block, cutlass.Int32(winner), aggregate_output=count)
        tie_slot = count[0] + coop.exclusive_sum(block, cutlass.Int32(tied))
        result = cute.make_tensor(output, cute.make_layout((k, cute.arch.grid_dim()[0])))
        if winner:
            result[slot, root] = indices[0]
        if tied & (tie_slot < k):
            result[tie_slot, root] = lane

    @cute.jit
    def launch(
        scores: cute.Pointer,
        output: cute.Pointer,
        roots: cutlass.Int32,
        width: cutlass.Int32,
        k: cutlass.Int32,
        stream: driver.CUstream,
    ):
        select(scores, output, width, k).launch(grid=roots, block=1024, stream=stream)

    return cute.compile(launch, *_arguments(0, 0, 1, 1, 1, 0))


def batched_topk(scores, k):
    """Return local positions in each BookId-ordered, -inf-masked row."""
    import cupy as cp

    if not (
        isinstance(scores, cp.ndarray)
        and scores.ndim == 2
        and scores.dtype == cp.float64
        and scores.flags.c_contiguous
        and scores.device.id == cp.cuda.runtime.getDevice()
        and scores.data.ptr % 8 == 0
        and scores.size <= 0x7FFFFFFF
    ):
        raise ValueError("need a contiguous float64 score matrix on the current GPU")
    roots, width = scores.shape
    if not (1 <= width <= 1024 and 1 <= k <= min(width, 32)):
        raise ValueError("need 1..1024 strikes and 1..32 selections per root")
    output = cp.empty((roots, k), dtype=cp.int32)
    if roots:
        stream = cp.cuda.get_current_stream().ptr
        _launcher(scores.device.id)(
            *_arguments(scores.data.ptr, output.data.ptr, roots, width, k, stream)
        )
    return output
