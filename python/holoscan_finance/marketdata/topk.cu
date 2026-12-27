// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cub/device/device_topk.cuh>
#include <cuda/execution>
#include <cuda/iterator>
#include <cuda/std/tuple>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

struct VarianceBook {
    double Variance;
    uint32_t InverseBookId;
};
static_assert(sizeof(VarianceBook) == 16);

struct MakeKey {
    const double *Observed;
    const uint32_t *BookIds;
    const int64_t *Eligible;

    __host__ __device__ VarianceBook operator()(int Position) const
    {
        const int64_t Column = Eligible[Position];
        return {Observed[Column], ~BookIds[Column]};
    }
};

struct Decomposer {
    __host__ __device__ cuda::std::tuple<double &, uint32_t &>
    operator()(VarianceBook &Key) const
    {
        return {Key.Variance, Key.InverseBookId};
    }
};

} // namespace

// Query with Storage == nullptr, then launch with CuPy-owned storage on
// the caller's stream. Unique compound keys make membership deterministic.
// Positions in Eligible order let the caller restore BookId order in O(K log K).
extern "C" __attribute__((visibility("default")))
int SelectTopK(void *Storage, size_t *Bytes, const double *Observed,
               const uint32_t *BookIds, const int64_t *Eligible,
               int Count, int K, void *Keys, int *Positions,
               cudaStream_t Stream)
{
    const auto Values = cuda::make_counting_iterator<int>(0);
    const auto Input = cuda::make_transform_iterator(Values, MakeKey{Observed, BookIds, Eligible});
    const auto Env = cuda::std::execution::env{
        cuda::stream_ref{Stream},
        cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                 cuda::execution::tie_break::unspecified,
                                 cuda::execution::output_ordering::unsorted)};
    return cub::DeviceTopK::MaxPairs(Storage, *Bytes, Input, static_cast<VarianceBook *>(Keys),
                                     Values, Positions, Count, K, Decomposer{}, Env);
}
