// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bars.hpp"
#include "udp.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace hf {
namespace py = pybind11;

template <class T>
using Array = py::array_t<T, py::array::c_style>;

template <class T>
const T* data(const Array<T>& a, size_t size) {
  if (a.ndim() != 1 || size_t(a.size()) != size ||
      reinterpret_cast<uintptr_t>(a.data()) % alignof(T))
    throw std::invalid_argument("expected an aligned vector of matching length");
  return a.data();
}

std::unique_lock<std::mutex> acquire(Bars& b) {
  std::unique_lock<std::mutex> lock(b.mutex, std::try_to_lock);
  if (!lock) throw std::runtime_error("overlapping calls on one bars engine");
  return lock;
}

py::tuple publish(const Bars& bars, Plan& plan) {
  py::list closed;
  auto n = bars.size();
  for (auto& a : plan.actions) {
    if (a.kind == Action::jump) closed.append(py::none());
    if (!a.row) continue;
    py::capsule owner(a.row.get(), [](void* p) { delete[] static_cast<double*>(p); });
    auto* p = a.row.release();
    closed.append(
        py::make_tuple(a.time, Array<double>(n, p, owner), Array<double>(n, p + n, owner), a.run));
  }
  auto& c = bars.counts;
  auto& t = plan.clock;
  return py::make_tuple(plan.expected, plan.stale, plan.gaps, closed, t.boundary, t.first, t.last,
                        t.recv, bars.completed, c.events, c.quotes, c.trades, c.invalid, bars.late);
}

// Pin all input owners before dropping the GIL. A fused call stays outside
// Python from framing through sequence handling and the last stripe update.
py::tuple run(const Decoder& decoder, const std::vector<Packet>& packets, int64_t midnight,
              const std::optional<Array<bool>>& keep, Bars* bars, const Array<int64_t>& recv,
              uint64_t expected, bool record) {
  const auto* mask = keep ? data(*keep, packets.size()) : nullptr;
  const auto* times = bars ? data(recv, packets.size()) : nullptr;
  if (bars && (bars->size() != decoder.universe || mask))
    throw std::invalid_argument("fused decode requires a matching directory and no mask");
  auto lock = bars ? acquire(*bars) : std::unique_lock<std::mutex>();
  auto group = std::make_unique<Group>();
  Plan plan{};
  uint64_t framed = 0, received = 0, rejected = 0;
  {
    py::gil_scoped_release release;
    *group = decoder.run(packets, midnight, mask);
    if (bars) {
      for (auto& f : group->frames) {
        if (f.status != 1) {
          ++framed;
          received += f.wire;
        }
        rejected += f.status != 0;
      }
      plan = bars->observe(group->events.get(), group->size, group->frames.data(), packets.size(),
                           times, expected, true, true, record);
    }
  }
  if (bars)
    return py::make_tuple(publish(*bars, plan),
                          py::make_tuple(framed, received, group->size, rejected));
  py::capsule owner(group.get(), [](void* p) { delete static_cast<Group*>(p); });
  auto* g = group.release();
  return py::make_tuple(Array<Frame>(g->frames.size(), g->frames.data(), owner),
                        Array<Event>(g->size, g->events.get(), owner));
}

PYBIND11_MODULE(_perfecthash_cpu, m) {
  PYBIND11_NUMPY_DTYPE(Event, timestamp_ns, symbol_id, kind, flags, bid, ask, bid_size, ask_size,
                       price, volume);
  PYBIND11_NUMPY_DTYPE(Frame, sequence, offset, wire, count, status);
  m.attr("event_dtype") = py::dtype::of<Event>();
  m.attr("frame_dtype") = py::dtype::of<Frame>();

  // Transpose once in native code, without ten strided passes over a group.
  m.def("from_columns",
        [](Array<int64_t> ts, Array<uint32_t> ids, Array<uint8_t> kind, Array<uint8_t> flags,
           Array<double> bid, Array<double> ask, Array<double> bs, Array<double> as,
           Array<double> price, Array<double> volume, int threads) {
          checked_threads(threads);
          const size_t n = ts.size();
          const auto* time = data(ts, n);
          const auto* book = data(ids, n);
          const auto* k = data(kind, n);
          const auto* f = data(flags, n);
          const auto* b = data(bid, n);
          const auto* a = data(ask, n);
          const auto* bsz = data(bs, n);
          const auto* asz = data(as, n);
          const auto* px = data(price, n);
          const auto* vol = data(volume, n);
          Array<Event> result(n);
          auto* out = result.mutable_data();
          {
            py::gil_scoped_release release;
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
            for (size_t i = 0; i < n; ++i)
              out[i] = {time[i], book[i], k[i], f[i], 0, b[i], a[i], bsz[i], asz[i], px[i], vol[i]};
          }
          return result;
        });

  py::class_<Bars>(m, "Bars")
      .def(py::init<uint32_t, int, int64_t, int64_t, int64_t, double>())
      .def("observe",
           [](Bars& b, Array<Event> events, Array<Frame> frames, Array<int64_t> recv,
              uint64_t expected, bool sequenced) {
             auto lock = acquire(b);
             size_t n = events.size(), packets = frames.size();
             auto e = data(events, n);
             auto f = data(frames, packets);
             auto r = data(recv, packets);
             Plan plan{};
             {
               py::gil_scoped_release release;
               plan = b.observe(e, n, f, packets, r, expected, sequenced, false, false);
             }
             return publish(b, plan);
           })
      .def("reset_marks",
           [](Bars& b) {
             auto lock = acquire(b);
             py::gil_scoped_release release;
             std::fill(b.mid.begin(), b.mid.end(), missing);
             std::fill(b.previous.begin(), b.previous.end(), missing);
           })
      .def("arrays", [](Bars& b) {
        auto lock = acquire(b);
        return py::make_tuple(
            Array<double>(b.size(), b.mid.data()), Array<double>(b.size(), b.trade.data()),
            Array<double>(b.size(), b.volume.data()), Array<int64_t>(b.size(), b.quote_time.data()),
            Array<double>(b.size(), b.previous.data()));
      });

  py::class_<Decoder>(m, "Decoder")
      .def(py::init([](uint32_t n, int threads, std::optional<Array<uint64_t>> keys) {
        auto* p = keys ? data(*keys, n) : nullptr;
        py::gil_scoped_release release;
        return std::make_unique<Decoder>(n, threads, p);
      }))
      .def_property_readonly("info", [](const Decoder& d) { return d.router.info(); })
      .def("slots",
           [](const Decoder& d, Array<uint8_t> slots, Array<int64_t> lengths, int64_t midnight,
              std::optional<Array<bool>> keep, Bars* b, Array<int64_t> recv, uint64_t expected) {
             if (slots.ndim() != 2) throw std::invalid_argument("expected a slot matrix");
             const auto* lens = data(lengths, slots.shape(0));
             std::vector<Packet> packets(slots.shape(0));
             for (size_t i = 0; i < packets.size(); ++i) {
               if (lens[i] < 0 || lens[i] > slots.shape(1))
                 throw std::invalid_argument("invalid slot length");
               packets[i] = {slots.data(i), size_t(lens[i])};
             }
             return run(d, packets, midnight, keep, b, recv, expected, false);
           })
      .def("payloads", [](const Decoder& d, const std::vector<py::bytes>& items, int64_t midnight,
                          Bars* b, Array<int64_t> recv, uint64_t expected) {
        std::vector<Packet> packets;
        packets.reserve(items.size());
        for (auto& item : items) {
          packets.push_back({reinterpret_cast<const uint8_t*>(PyBytes_AS_STRING(item.ptr())),
                             size_t(PyBytes_GET_SIZE(item.ptr()))});
        }
        return run(d, packets, midnight, std::nullopt, b, recv, expected, true);
      });
  bind_udp(m);
}
}  // namespace hf
