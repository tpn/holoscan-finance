// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// CuPy owns all buffers and the stream. Passing null storage queries CUB's
// workspace size. Neither entry point copies data or synchronizes the stream.
#include <cub/device/device_batched_topk.cuh>
#include <cub/device/device_topk.cuh>
#include <cuda/argument>
#include <cuda/iterator>
#include <cuda/stream>
#include <cuda/version>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

struct BookKey {
    double Variance;
    uint32_t InverseId;
};
static_assert(sizeof(BookKey) == 16);

struct MakeKey {
    const double *Variance;
    const uint8_t *Eligible;
    const uint32_t *BookIds;

    __host__ __device__ BookKey operator()(int Column) const
    {
        return {Eligible[Column] ? Variance[Column] : -INFINITY, ~BookIds[Column]};
    }
};

struct Decompose {
    __host__ __device__ cuda::std::tuple<double &, uint32_t &> operator()(BookKey &Key) const
    {
        return {Key.Variance, Key.InverseId};
    }
};

} // namespace

extern "C" int GlobalTopK(void *Storage, size_t *Bytes, cudaStream_t Stream,
                           const double *Variance, const uint8_t *Eligible,
                           const uint32_t *BookIds, int Count, int K,
                           void *KeysOut, int *ColumnsOut)
{
    // Unique BookIds make the composite keys unique even at variance ties.
    // DeviceTopK can return them in any order. Only K columns need reordering.
    auto Env = cuda::std::execution::env{
        cuda::stream_ref{Stream},
        cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                 cuda::execution::tie_break::unspecified,
                                 cuda::execution::output_ordering::unsorted)};
    auto Columns = cuda::make_counting_iterator<int>(0);
    auto Keys = cuda::make_transform_iterator(Columns, MakeKey{Variance, Eligible, BookIds});
    return cub::DeviceTopK::MaxPairs(Storage, *Bytes, Keys, static_cast<BookKey *>(KeysOut),
                                     Columns, ColumnsOut, Count, K, Decompose{}, Env);
}

// CCCL 3.5 has DeviceBatchedTopK but rejects deterministic or sorted output.
// Leave this symbol absent so Python can choose an exact fallback.
#if CCCL_VERSION >= 3006000
extern "C" int BatchedTopK(void *Storage, size_t *Bytes, cudaStream_t Stream,
                            const double *Scores, int Roots, int Width, int K,
                            double *KeysOut, int *ColumnsOut)
{
    // Each row is in ascending BookId order. A smaller source index therefore
    // wins the boundary tie even if books became active in a different order.
    auto Env = cuda::std::execution::env{
        cuda::stream_ref{Stream},
        cuda::execution::require(cuda::execution::determinism::gpu_to_gpu,
                                 cuda::execution::tie_break::prefer_smaller_index,
                                 cuda::execution::output_ordering::sorted)};
    auto Keys = cuda::make_strided_iterator(cuda::make_counting_iterator(Scores), Width);
    auto Columns = cuda::make_constant_iterator(cuda::make_counting_iterator<int>(0));
    auto Selected = cuda::make_strided_iterator(cuda::make_counting_iterator(KeysOut), K);
    auto Positions = cuda::make_strided_iterator(cuda::make_counting_iterator(ColumnsOut), K);
    auto Size = cuda::args::immediate{Width, cuda::args::bounds<1, 1024>()};
    auto Limit = cuda::args::immediate{K, cuda::args::bounds<1, 32>()};
    return cub::DeviceBatchedTopK::MaxPairs(Storage, *Bytes, Keys, Selected, Columns,
                                            Positions, Size, Limit, Roots, Env);
}
#endif
