// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Optional C++20 bridge. The ordered GPU source retains both immutable
// directories through the synchronizing results copy in decode_packets.
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>

namespace finance {

enum class Layout { Packed16, Split12, Tag16 };

__host__ __device__ uint16_t Fingerprint(uint64_t Key)
{
    return uint16_t(((Key ^ (Key >> 31)) * 0xa0761d6478bd642fULL) >> 48);
}

struct DirectoryView {
    perfecthash::cuda::static_mphf_ref<uint64_t> Index{};
    Layout Format{};
    ulonglong2 *Packed{};
    uint64_t *Keys{};
    uint32_t *Books{};
    uint16_t *Tags{};

    __device__ uint32_t Find(uint64_t Key) const
    {
        const uint32_t Slot = Index.lookup(Key);
        if (Slot >= Index.Count) {
            return UINT32_MAX;
        }
        if (Format == Layout::Packed16) {
            uint64_t Stored, Payload;
            asm("ld.global.v2.u64 {%0, %1}, [%2];"
                : "=l"(Stored), "=l"(Payload) : "l"(Packed + Slot) : "memory");
            return Stored == Key ? uint32_t(Payload) : UINT32_MAX;
        }
        if (Tags && Tags[Slot] != Fingerprint(Key)) {
            return UINT32_MAX;
        }
        return Keys[Slot] == Key ? Books[Slot] : UINT32_MAX;
    }
};

struct DirectoryEpoch {
    DirectoryView Before;
    DirectoryView After;
    uint64_t Sequence;
    bool RejectUnknown;
    int64_t Capacity;
};

__global__ void PackDirectory(DirectoryView View, const uint64_t *Input)
{
    const uint32_t Book = blockIdx.x * blockDim.x + threadIdx.x;
    if (Book < View.Index.Count) {
        const uint64_t Key = Input[Book];
        const uint32_t Slot = View.Index.lookup(Key);
        if (View.Packed) {
            View.Packed[Slot] = make_ulonglong2(Key, Book);
        } else {
            View.Keys[Slot] = Key;
            View.Books[Slot] = Book;
            if (View.Tags) {
                View.Tags[Slot] = Fingerprint(Key);
            }
        }
    }
}

struct Table {
    PH_ONLINE_JIT_CUDA_TABLE *Owner{};
    DirectoryView View{};
    ~Table() { PhOnlineJitReleaseCudaTable(Owner, nullptr); }
};

} // namespace finance

using namespace finance;

// Input and the aligned payload buffer belong to CuPy. Solver scratch and
// the pilot/remap image belong to PerfectHash. Only publish a complete image.
extern "C" int BuildDirectory(const uint64_t *Input, uint32_t Count, int Format,
                              void *Payload, cudaStream_t Stream, Table **Out,
                              uint64_t *IndexBytes)
{
    std::unique_ptr<Table> Result(new (std::nothrow) Table{});
    if (!Result) {
        return cudaErrorMemoryAllocation;
    }
    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options{};
    Options.SizeOfStruct = sizeof(Options);
    Options.Stream = Stream;
    int Status = PhOnlineJitCreateTableFromDeviceKeys64Ex(Input, Count, &Options, &Result->Owner);
    if (Status) {
        return Status;
    }
    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Device{};
    Device.SizeOfStruct = sizeof(Device);
    auto &View = Result->View;
    Status = PhOnlineJitGetCudaDeviceTable(Result->Owner, &Device);
    if (Status || !decltype(View.Index)::make(View.Index, Device)) {
        return Status ? Status : cudaErrorInvalidValue;
    }
    View.Format = Layout(Format);
    if (View.Format == Layout::Packed16) {
        View.Packed = static_cast<ulonglong2 *>(Payload);
    } else {
        View.Keys = static_cast<uint64_t *>(Payload);
        View.Books = reinterpret_cast<uint32_t *>(View.Keys + Count);
        if (View.Format == Layout::Tag16) {
            View.Tags = reinterpret_cast<uint16_t *>(View.Books + Count);
        }
    }
    PackDirectory<<<1 + (Count - 1) / 256, 256, 0, Stream>>>(View, Input);
    Status = cudaGetLastError();
    if (!Status) {
        Status = cudaStreamSynchronize(Stream);
    }
    if (!Status) {
        *IndexBytes = Device.Descriptor.TableDataSizeInBytes;
        *Out = Result.release();
    }
    return Status;
}

extern "C" void ReleaseDirectory(Table *Handle)
{
    delete Handle;
}

#define HF_ROUTING 1
#include "sbe.cuh"

extern "C" int DecodeSparse(const Table *Before, const Table *After, uint64_t Sequence,
                            int RejectUnknown, int64_t Capacity, cudaStream_t Stream,
                            const u8 *Slots, int Stride, const i64 *Header, const u8 *Keep,
                            i64 Port, int Count, u64 Midnight, u32 Universe,
                            const i64 *Offsets, i64 *Results, i64 *Times, u32 *Books,
                            u8 *Kind, u8 *Flags, double *Bid, double *Ask, double *BidSize,
                            double *AskSize, double *Price, double *Volume)
{
    const DirectoryEpoch Epoch{Before->View, After->View, Sequence, bool(RejectUnknown), Capacity};
    sbe_decode<<<(Count + 3) / 4, 128, 0, Stream>>>(
        Epoch, Slots, Stride, Header, Keep, Port, Count, Midnight, Universe, Offsets,
        Results, Times, Books, Kind, Flags, Bid, Ask, BidSize, AskSize, Price, Volume);
    return cudaGetLastError();
}
