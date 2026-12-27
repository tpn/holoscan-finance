// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
//
// Live variant of PerfectHash's sbe_router_pipeline.cu. Reuse the fused
// decoder, CompactPilot and bar kernels. Both epochs are immutable and
// resident before RX. The wire sequence, never arrival count, selects one.
#include "pipeline.hpp"
#include "tape.hpp"

#include "bars.cuh"
#include "replay.hpp"
#include "router.cuh"

#include <atomic>
#include <chrono>
#include <fstream>
#include <type_traits>

namespace wire {
namespace {

using sbe::check;
using sbe::DeviceBuffer;
using sbe::State;
using sbe::THREADS;
using Clock = std::chrono::steady_clock;

unsigned blocks(unsigned n) { return (n + THREADS - 1) / THREADS; }

struct Stream {
  cudaStream_t value{};
  Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(value); }
  operator cudaStream_t() const { return value; }
};

struct DirectoryEpoch {
  unsigned first;
  sbe::Router router;
};

// This feed negotiates one exact v1 layout. Reject other schemas (including
// dense v0) before they could bypass sparse routing. Keep payloads on device.
__global__ void inspect(const uint8_t* slots, const uint32_t* lengths, unsigned n,
                        Config c, unsigned* indices) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto* p = slots + size_t(i) * sbe::SLOT_BYTES;
  unsigned index = UINT32_MAX;
  if (lengths[i] == 24 + 56 * c.entries && sbe::read<uint16_t>(p + 6) == 1 &&
      sbe::read<uint16_t>(p + 20) == 56 && sbe::read<uint16_t>(p + 22) == c.entries) {
    const uint64_t offset = sbe::read<uint64_t>(p + 8) - 1;
    if (offset < uint64_t(c.packets) * c.entries && offset % c.entries == 0)
      index = unsigned(offset / c.entries);
  }
  indices[i] = index;
}

__global__ void clear_books(State* states, unsigned n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) states[i] = State{};
}

__global__ void record_close(const State* states, unsigned n, unsigned k, Close* trace) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const auto& s = states[i];
    trace[i] = {s.quote_time, s.previous, s.returns[k % sbe::WINDOW], s.volatility};
  }
}
// Preserve every routed BookId in wire order, including quotes overwritten
// later in the same bar. Only the offline check reads this array back.
__global__ void record_routes(const sbe::Packet* packets, sbe::Columns cols,
                              unsigned n, uint32_t* out) {
  const auto i = blockIdx.x * sbe::WARPS + threadIdx.x / 32;
  const auto lane = threadIdx.x % 32;
  if (i < n && lane < packets[i].kept) {
    const auto& p = packets[i];
    out[p.seq - 1 + lane] = cols.book[p.offset + lane];
  }
}

}  // namespace

struct Pipeline::Impl {
  Config config;
  Stream stream;
  DirectoryEpoch initial{0, sbe::Router(directory(false), stream)};
  std::unique_ptr<DirectoryEpoch> next;
  std::atomic<DirectoryEpoch*> current{&initial};

  DeviceBuffer<State> states{books};
  DeviceBuffer<sbe::Pending> pending{books};
  DeviceBuffer<unsigned> active{books}, count{1}, touched{burst * sbe::MAX_ENTRIES}, used{1};
  sbe::Books book{states.get(), pending.get(), active.get(), count.get(), touched.get(), used.get()};
  DeviceBuffer<Close> trace{history};
  DeviceBuffer<uint32_t> routes{size_t(config.packets) * config.entries};
  DeviceBuffer<uint32_t> lengths{burst}, indices{burst};
  DeviceBuffer<sbe::Packet> meta{burst};
  DeviceBuffer<sbe::Totals> totals{1};
  sbe::Storage rows{burst * sbe::MAX_ENTRIES};
  std::vector<unsigned> index = std::vector<unsigned>(burst);
  std::vector<sbe::Packet> packets = std::vector<sbe::Packet>(burst);
  unsigned cursor = 0, recorded = 0, bound = 0;
  uint64_t last = sbe::DAY;

  explicit Impl(Config c) : config(c) {
    if (c.switch_packet)
      next.reset(new DirectoryEpoch{c.switch_packet, sbe::Router(directory(true), stream)});
    check(cudaMemsetAsync(pending.get(), 0, books * sizeof(sbe::Pending), stream));
    check(cudaMemsetAsync(count.get(), 0, sizeof(unsigned), stream));
    clear_books<<<blocks(books), THREADS, 0, stream>>>(states.get(), books);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));
  }

  template<typename T>
  void download(T* host, const T* dev, size_t size) {
    check(cudaMemcpyAsync(host, dev, size * sizeof(T), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
  }

  void flush(unsigned begin, unsigned end) {
    if (begin == end) return;
    const auto n = (end - begin) * sbe::MAX_ENTRIES;
    bound = std::min(books, bound + n);
    check(cudaMemsetAsync(used.get(), 0, sizeof(unsigned), stream));
    sbe::scatter<<<blocks(n), THREADS, 0, stream>>>(
        book, meta.get(), rows.columns, begin * sbe::MAX_ENTRIES, end * sbe::MAX_ENTRIES);
    check(cudaGetLastError());
    sbe::apply<<<blocks(n), THREADS, 0, stream>>>(book, meta.get(), rows.columns);
    check(cudaGetLastError());
  }

  // The synthetic session has twenty hot closes, one including expiring
  // strikes, then two full closes. Save every active endpoint on device.
  void advance(unsigned target, Pipeline& report) {
    if (target > 23 || target < report.bars) throw std::runtime_error("unexpected event bar");
    while (report.bars < target) {
      const auto k = report.bars++;
      if (bound) {
        sbe::advance<<<blocks(bound), THREADS, 0, stream>>>(
            book, false, sbe::DAY + (k + 1) * sbe::BAR_NS, k, 1);
        check(cudaGetLastError());
      }
      const auto n = close_count(k);
      record_close<<<blocks(n), THREADS, 0, stream>>>(states.get(), n, k, trace.get() + recorded);
      check(cudaGetLastError());
      recorded += n;
    }
  }

  void publish(Pipeline& report, unsigned first) {
    const auto start = Clock::now();
    // Close outstanding marks *before* retiring strikes. The ACTIVE list
    // tracks occupied ordinals and survives. No segment is pending here.
    advance(22, report);
    clear_books<<<blocks(changed), THREADS, 0, stream>>>(states.get() + hot, changed);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));
    current.store(next.get(), std::memory_order_release);
    report.switched_at = first;
    report.switch_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - start).count();
  }

  void route(const uint8_t* slots, unsigned offset, unsigned n, Pipeline& report) {
    auto* epoch = current.load(std::memory_order_acquire);
    check(cudaMemsetAsync(totals.get(), 0, sizeof(sbe::Totals), stream));
    sbe::decode<false><<<(n + sbe::WARPS - 1) / sbe::WARPS, THREADS, 0, stream>>>(
        slots + size_t(offset) * sbe::SLOT_BYTES, lengths.get() + offset, n, sbe::DAY,
        books, sbe::Unknown::RejectPacket, epoch->router.pilot(), nullptr, meta.get(),
        rows.columns, totals.get());
    check(cudaGetLastError());
    download(packets.data(), meta.get(), n);
    unsigned begin = 0;
    for (unsigned i = 0; i < n; ++i) {
      const auto& p = packets[i];
      if (p.rejected || p.kept != config.entries || p.first < last ||
          p.seq != uint64_t(index[offset+i]) * config.entries + 1 ||
          p.first / sbe::BAR_NS != p.last / sbe::BAR_NS)
        throw std::runtime_error("invalid SBE content, epoch key or event time");
      const unsigned bar = (p.first - sbe::DAY) / sbe::BAR_NS;
      if (next && ((epoch == next.get()) != (bar >= 22)))
        throw std::runtime_error("event outside directory epoch");
      if (bar != report.bars) {
        flush(begin, i);
        advance(bar, report);
        begin = i;
      }
      last = p.last;
      report.observations += p.kept;
    }
    record_routes<<<(n + sbe::WARPS - 1) / sbe::WARPS, THREADS, 0, stream>>>(
        meta.get(), rows.columns, n, routes.get());
    check(cudaGetLastError());
    flush(begin, n);
    check(cudaStreamSynchronize(stream));
  }
};

Pipeline::Pipeline(Config config) : impl(std::make_unique<Impl>(config)) {}
Pipeline::~Pipeline() = default;

void Pipeline::consume(const uint8_t* slots, const uint32_t* lengths, unsigned n) {
  auto& x = *impl;
  check(cudaMemcpyAsync(x.lengths.get(), lengths, n * sizeof(*lengths),
                        cudaMemcpyHostToDevice, x.stream));
  inspect<<<blocks(n), THREADS, 0, x.stream>>>(slots, x.lengths.get(), n, x.config, x.indices.get());
  check(cudaGetLastError());
  x.download(x.index.data(), x.indices.get(), n);
  unsigned split = n;
  for (unsigned i = 0; i < n; ++i) {
    auto j = x.index[i];
    if (j >= x.config.packets || j < x.cursor)
      throw std::runtime_error("invalid v1 header, duplicate or out-of-order packet");
    x.cursor = j + 1;
    if (x.next && !switched_at && j >= x.next->first && split == n) split = i;
  }
  if (split) x.route(slots, 0, split, *this);
  if (split < n) {
    x.publish(*this, x.index[split]);
    x.route(slots, split, n - split, *this);
  }
}

std::vector<State> Pipeline::snapshot(const std::vector<unsigned>& ids) {
  std::vector<State> out(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] >= books) throw std::out_of_range("invalid book");
    impl->download(&out[i], impl->states.get() + ids[i], 1);
  }
  return out;
}

void Pipeline::save(const std::string& path, Clock::time_point deadline) {
  if (impl->recorded != history) throw std::runtime_error("incomplete bar trace");
  std::ofstream file;
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.open(path, std::ios::binary);
  auto write = [&](auto* src, size_t count) {
    using T = std::remove_pointer_t<decltype(src)>;
    std::vector<T> buf(16384);
    for (size_t i = 0; i < count; i += buf.size()) {
      if (Clock::now() >= deadline) throw std::runtime_error("trace export timeout");
      auto n = std::min(count - i, buf.size());
      impl->download(buf.data(), src + i, n);
      file.write(reinterpret_cast<const char*>(buf.data()), n * sizeof(T));
    }
  };
  write(impl->states.get(), books);
  write(impl->trace.get(), history);
  write(impl->routes.get(), observations);
  file.close();
  if (Clock::now() >= deadline) throw std::runtime_error("trace export timeout");
}

}  // namespace wire
