// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Optional C++20 bridge. The ordered GPU source retains both immutable
// directories through the synchronizing results copy in decode_packets.
#include <Python.h>
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <mutex>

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
    uint64_t Start;
    uint64_t Sequence;
    const uint8_t *Added;
    bool RejectUnknown;
    int64_t Capacity;
};

__global__ void PackDirectory(DirectoryView View, const uint64_t *Input,
                              const uint32_t *Ordinals)
{
    const uint32_t Row = blockIdx.x * blockDim.x + threadIdx.x;
    if (Row < View.Index.Count) {
        const uint64_t Key = Input[Row];
        const uint32_t Book = Ordinals[Row];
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
    int Device{};
    ~Table()
    {
        if (Owner) {
            int Previous;
            if (cudaGetDevice(&Previous) == cudaSuccess &&
                cudaSetDevice(Device) == cudaSuccess) {
                PhOnlineJitReleaseCudaTable(Owner, nullptr);
                cudaSetDevice(Previous);
            }
        }
    }
};

} // namespace finance

using namespace finance;

// Input and the aligned payload buffer belong to CuPy. Solver scratch and
// the pilot/remap image belong to PerfectHash. Only publish a complete image.
static int BuildDirectory(const uint64_t *Input, const uint32_t *Ordinals,
                              uint32_t Count, int Format,
                              void *Payload, cudaStream_t Stream, Table **Out,
                              uint64_t *IndexBytes)
{
    std::unique_ptr<Table> Result(new (std::nothrow) Table{});
    if (!Result) {
        return cudaErrorMemoryAllocation;
    }
    int Status = cudaGetDevice(&Result->Device);
    if (Status) {
        return Status;
    }
    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options{};
    Options.SizeOfStruct = sizeof(Options);
    Options.Stream = Stream;
    Status = PhOnlineJitCreateTableFromDeviceKeys64Ex(Input, Count, &Options, &Result->Owner);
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
    PackDirectory<<<1 + (Count - 1) / 256, 256, 0, Stream>>>(View, Input, Ordinals);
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

#define HF_ROUTING 1
#include "sbe.cuh"

// The router owns a strong reference to one immutable Python epoch (both
// native handles and their CuPy allocations). Take references under the
// same mutex as publication. Never run finalizers or CUDA work under it.
struct Router {
    std::mutex Lock;
    PyObject *Current;
    explicit Router(PyObject *Initial) : Current(Py_NewRef(Initial)) {}
    ~Router() { Py_DECREF(Current); }
};

static PyObject *Create(PyObject *, PyObject *Initial)
{
    auto *Handle = new (std::nothrow) Router(Initial);
    if (!Handle) {
        return PyErr_NoMemory();
    }
    auto *Capsule = PyCapsule_New(Handle, "hf.router", [](PyObject *Object) {
        delete static_cast<Router *>(PyCapsule_GetPointer(Object, "hf.router"));
    });
    if (!Capsule) {
        delete Handle;
    }
    return Capsule;
}

static PyObject *Snapshot(PyObject *, PyObject *Object)
{
    auto *Handle = static_cast<Router *>(PyCapsule_GetPointer(Object, "hf.router"));
    if (!Handle) {
        return nullptr;
    }
    std::lock_guard Guard(Handle->Lock);
    return Py_NewRef(Handle->Current);
}

static PyObject *Publish(PyObject *, PyObject *Args)
{
    PyObject *Object, *Old, *Next;
    if (!PyArg_ParseTuple(Args, "OOO", &Object, &Old, &Next)) {
        return nullptr;
    }
    auto *Handle = static_cast<Router *>(PyCapsule_GetPointer(Object, "hf.router"));
    if (!Handle) {
        return nullptr;
    }
    {
        std::lock_guard Guard(Handle->Lock);
        if (Handle->Current != Old) {
            Py_RETURN_FALSE;
        }
        Handle->Current = Py_NewRef(Next);
    }
    Py_DECREF(Old);
    Py_RETURN_TRUE;
}

static PyObject *Build(PyObject *, PyObject *Args)
{
    unsigned long long Keys, Ordinals, Payload, Stream;
    unsigned int Count;
    int Format;
    if (!PyArg_ParseTuple(Args, "KKIiKK", &Keys, &Ordinals, &Count, &Format,
                          &Payload, &Stream)) {
        return nullptr;
    }
    Table *Result = nullptr;
    uint64_t Bytes;
    int Status;
    Py_BEGIN_ALLOW_THREADS
    Status = BuildDirectory(reinterpret_cast<const uint64_t *>(Keys),
                            reinterpret_cast<const uint32_t *>(Ordinals), Count, Format,
                            reinterpret_cast<void *>(Payload), reinterpret_cast<cudaStream_t>(Stream),
                            &Result, &Bytes);
    Py_END_ALLOW_THREADS
    if (Status) {
        return PyErr_Format(PyExc_RuntimeError, "CompactPilot construction failed (%d)", Status);
    }
    auto *Owner = PyCapsule_New(Result, "hf.table", [](PyObject *Object) {
        delete static_cast<Table *>(PyCapsule_GetPointer(Object, "hf.table"));
    });
    if (!Owner) {
        delete Result;
        return nullptr;
    }
    return Py_BuildValue("NK", Owner, static_cast<unsigned long long>(Bytes));
}

static PyObject *Decode(PyObject *, PyObject *Args)
{
    PyObject *First, *Second;
    u64 Start, Sequence, Added, Stream, Slots, Header, Keep, Midnight, Offsets, Results;
    u64 Times, Books, Kind, Flags, Bid, Ask, BidSize, AskSize, Price, Volume;
    i64 Capacity, Port;
    int Reject, Stride, Count;
    u32 Universe;
    if (!PyArg_ParseTuple(Args, "OOKKKpLK" "KiKKLiKIKK" "KKKKKKKKKK",
                          &First, &Second, &Start, &Sequence, &Added, &Reject, &Capacity,
                          &Stream, &Slots, &Stride, &Header, &Keep, &Port, &Count, &Midnight,
                          &Universe, &Offsets, &Results, &Times, &Books, &Kind, &Flags,
                          &Bid, &Ask, &BidSize, &AskSize, &Price, &Volume)) {
        return nullptr;
    }
    auto *Before = static_cast<Table *>(PyCapsule_GetPointer(First, "hf.table"));
    auto *After = static_cast<Table *>(PyCapsule_GetPointer(Second, "hf.table"));
    if (!Before || !After) {
        return nullptr;
    }
    const DirectoryEpoch Epoch{Before->View, After->View, Start, Sequence,
                               reinterpret_cast<const uint8_t *>(Added), bool(Reject), Capacity};
    sbe_decode<<<(Count + 3) / 4, 128, 0, reinterpret_cast<cudaStream_t>(Stream)>>>(
        Epoch, reinterpret_cast<const u8 *>(Slots), Stride, reinterpret_cast<const i64 *>(Header),
        reinterpret_cast<const u8 *>(Keep), Port, Count, Midnight, Universe,
        reinterpret_cast<const i64 *>(Offsets), reinterpret_cast<i64 *>(Results),
        reinterpret_cast<i64 *>(Times), reinterpret_cast<u32 *>(Books),
        reinterpret_cast<u8 *>(Kind), reinterpret_cast<u8 *>(Flags),
        reinterpret_cast<double *>(Bid), reinterpret_cast<double *>(Ask),
        reinterpret_cast<double *>(BidSize), reinterpret_cast<double *>(AskSize),
        reinterpret_cast<double *>(Price), reinterpret_cast<double *>(Volume));
    return PyLong_FromLong(cudaGetLastError());
}

static PyMethodDef Methods[] = {
    {"create", Create, METH_O, nullptr},
    {"snapshot", Snapshot, METH_O, nullptr},
    {"publish", Publish, METH_VARARGS, nullptr},
    {"build", Build, METH_VARARGS, nullptr},
    {"decode", Decode, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

static PyModuleDef_Slot Slots[] = {
#ifdef Py_GIL_DISABLED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, nullptr}
};

PyMODINIT_FUNC PyInit_hf_router()
{
    static PyModuleDef Module = {
        PyModuleDef_HEAD_INIT, "hf_router", nullptr, 0, Methods, Slots
    };
    return PyModuleDef_Init(&Module);
}
