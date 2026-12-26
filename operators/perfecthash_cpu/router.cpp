// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "router.hpp"

#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <PerfectHash/PerfectHashErrors.h>
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <sys/mman.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace hf {
namespace {

#if defined(__aarch64__)
constexpr auto kIsa = PhOnlineJitMaxIsaNeon;
constexpr auto kDense = "RawDog Chm01 NEON x8";
#else
constexpr auto kIsa = PhOnlineJitMaxIsaAvx2;
constexpr auto kDense = "RawDog Chm01 AVX2 x8";
#endif

void check(int32_t status, const char* operation) {
  if (status < 0) {
    throw std::runtime_error(std::string("PerfectHash ") + operation + " failed " +
                             std::to_string(status));
  }
}

struct alignas(16) Entry {
  uint64_t key;
  uint32_t book = UINT32_MAX;
};
static_assert(sizeof(Entry) == 16 && std::is_trivially_destructible_v<Entry>);

struct Probe {
  uint64_t hash;
  size_t bucket;
  uint32_t part;
};

uint32_t scale(uint32_t x, uint32_t n) { return (uint64_t{x} * n) >> 32; }

}  // namespace

struct Router::State {
  using View = perfecthash::cuda::static_mphf_ref<uint64_t>;
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)> context{nullptr,
                                                                              PhOnlineJitClose};
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)> table{
      nullptr, PhOnlineJitReleaseTable};
  std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)> image{
      nullptr, PhOnlineJitFreeCudaTableData};
  std::unique_ptr<Entry[], decltype(&std::free)> entries{nullptr, std::free};
  View view{};
  uint32_t count;
  const char* advice = "small";

  void build_dense() {
    // Sorted dense keys make each member's solved index its original book ID.
    // Bipartite CHM permits key zero. Require a vector binding and verify the
    // entire directory through the same variable-length batch used at runtime.
    std::vector<uint32_t> ids(count), slots(count);
    std::iota(ids.begin(), ids.end(), 0u);
    PH_ONLINE_JIT_TABLE* t = nullptr;
    constexpr auto flags =
        PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE | PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED;
    check(PhOnlineJitCreateTable32Ex(context.get(), PhOnlineJitHashMultiplyShiftR, ids.data(),
                                     count, flags, &t),
          "Chm01 solve");
    table.reset(t);
    check(
        PhOnlineJitCompileTableEx(context.get(), t, PhOnlineJitBackendRawDogJit, 8, kIsa,
                                  PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH, nullptr, nullptr),
        "RawDog compile");
    check(PhOnlineJitIndex32Batch(t, ids.data(), count, slots.data()), "RawDog index");
    if (slots != ids) throw std::runtime_error("unexpected Chm01 book order");
  }

  // Host version of the CompactPilot view from PerfectHash's
  // examples/hft-ticker-routing/pilot.hpp. The exported image is plain bytes.
  // Split address generation to overlap pilot reads and full-key comparisons.
  Probe locate(uint64_t key) const {
    uint64_t x = key ^ view.Seed;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    const uint64_t product = (x >> 32) * view.NumParts;
    const uint32_t part = product >> 32;
    const uint32_t r = uint32_t(product);
    const uint32_t square = scale(r, r);
    const uint32_t skew = square - (square >> 2) + (r >> 2);
    return {x, size_t(part) * view.BucketsPerPart + scale(skew, view.BucketsPerPart), part};
  }

  uint32_t remap(size_t i) const {
    uint32_t result;
    std::memcpy(&result, static_cast<const uint8_t*>(image.get()) + 4 * i, sizeof(result));
    return result;
  }

  uint32_t resolve(Probe p) const {
    uint64_t c = (uint64_t(view.Pilots[p.bucket]) + 1) * 0x9e3779b97f4a7c15ULL;
    c = ((c ^ (c >> 30)) * 0xbf58476d1ce4e5b9ULL) | 1;
    const auto product = static_cast<unsigned __int128>(p.hash ^ c) * c;
    const uint64_t fold = uint64_t(product) ^ uint64_t(product >> 64);
    const uint32_t mix = uint32_t(fold) ^ uint32_t(fold >> 32);
    const uint64_t slot = uint64_t(p.part) * view.SlotsPerPart + scale(mix, view.SlotsPerPart);
    return slot < count ? uint32_t(slot) : remap(slot - count);
  }

  void build_sparse(const uint64_t* keys) {
    if (std::find(keys, keys + count, UINT64_MAX) != keys + count) {
      throw std::invalid_argument("null InstrumentKey in directory");
    }
    PH_ONLINE_JIT_TABLE* t = nullptr;
    const auto status =
        PhOnlineJitCreateTable64Ex(context.get(), PhOnlineJitHashMultiplyShiftR, keys, count,
                                   PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT, &t);
    using HRESULT = int32_t;  // PerfectHashErrors.h uses the Windows status type.
    if (status == PH_E_DUPLICATE_KEYS_DETECTED) {
      throw std::invalid_argument("duplicate InstrumentKey");
    }
    check(status, "CompactPilot solve");
    table.reset(t);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d{};
    d.SizeOfStruct = sizeof(d);
    check(PhOnlineJitGetCudaTableDescriptor(t, &d), "descriptor");
    void* data = nullptr;
    size_t bytes, elements;
    uint32_t width;
    check(PhOnlineJitGetCudaTableData(t, &data, &bytes, &width, &elements), "snapshot");
    image.reset(data);
    if (width != 1 || elements != bytes || d.TableDataSizeInBytes != bytes ||
        !View::make(view, d, data) || view.Count != count) {
      throw std::runtime_error("invalid CompactPilot snapshot");
    }
    for (uint32_t i = 0; i < d.RemapCount; ++i) {
      if (remap(i) >= count) throw std::runtime_error("invalid CompactPilot remap");
    }

    // Give the packed payload its own aligned range and advise *before* first touch.
    constexpr size_t huge = 2u << 20;
    const size_t size = count * sizeof(Entry);
    const size_t alignment = size >= huge ? huge : alignof(Entry);
    const size_t rounded = (size + alignment - 1) & ~(alignment - 1);
    entries.reset(static_cast<Entry*>(std::aligned_alloc(alignment, rounded)));
    if (!entries) throw std::bad_alloc();
    if (size >= huge) {
      advice = madvise(entries.get(), rounded, MADV_HUGEPAGE) == 0 ? "accepted" : "unavailable";
    }
    std::uninitialized_value_construct_n(entries.get(), count);

    // Check the inline implementation against the SDK and store original ordinals.
    std::vector<uint32_t> slots(count);
    check(PhOnlineJitIndex64Batch(t, keys, count, slots.data()), "CompactPilot index");
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t slot = resolve(locate(keys[i]));
      if (slot != slots[i] || entries[slot].book != UINT32_MAX) {
        throw std::runtime_error("inconsistent CompactPilot mapping");
      }
      entries[slot] = {keys[i], i};
    }
    table.reset();
    context.reset();
  }
};

Router::Router(uint32_t universe, const uint64_t* keys) : state_(std::make_unique<State>()) {
  if (!universe || (!keys && universe > 65536)) throw std::invalid_argument("invalid universe");
  state_->count = universe;
  PH_ONLINE_JIT_CONTEXT* ctx = nullptr;
  check(PhOnlineJitOpen(&ctx), "open");
  state_->context.reset(ctx);
  check(PhOnlineJitSetMaxConcurrency(ctx, 1), "concurrency");
  check(PhOnlineJitSetDeterministicRngSeed(ctx, 123, 1), "seed");
  if (keys) {
    state_->build_sparse(keys);
  } else {
    state_->build_dense();
  }
}

Router::~Router() = default;

void Router::dense(const uint32_t* ids, uint32_t* books, uint32_t count) const noexcept {
  if (PhOnlineJitIndex32Batch(state_->table.get(), ids, count, books) < 0) {
    std::fill_n(books, count, UINT32_MAX);
    return;
  }
  for (uint32_t i = 0; i < count; ++i) {
    if (books[i] != ids[i] || books[i] >= state_->count) books[i] = UINT32_MAX;
  }
}

void Router::sparse(const uint64_t* keys, uint32_t* books, uint32_t count) const noexcept {
  const auto& s = *state_;
  if (!s.entries) {
    std::fill_n(books, count, UINT32_MAX);
    return;
  }
  while (count) {
    constexpr uint32_t width = 8;
    Probe probes[width];
    uint32_t slots[width];
    const auto n = std::min(count, width);
    for (uint32_t i = 0; i < n; ++i) {
      probes[i] = s.locate(keys[i]);
      __builtin_prefetch(s.view.Pilots + probes[i].bucket);
    }
    for (uint32_t i = 0; i < n; ++i) {
      slots[i] = s.resolve(probes[i]);
      __builtin_prefetch(&s.entries[slots[i]]);
    }
    for (uint32_t i = 0; i < n; ++i) {
      const Entry& e = s.entries[slots[i]];
      books[i] = e.key == keys[i] ? e.book : UINT32_MAX;
    }
    keys += n;
    books += n;
    count -= n;
  }
}

std::string Router::info() const {
  if (state_->table) return kDense;
  return std::string("CompactPilot InlinePacked Prefetch8 MADV_HUGEPAGE=") + state_->advice;
}

}  // namespace hf
