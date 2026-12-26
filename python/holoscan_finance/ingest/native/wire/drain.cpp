// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
//
// Finite, single-peer SBE v1 receiver. Only control operations use Python.
// A single native owner polls, routes, closes bars and then reposts slots.
#include "pipeline.hpp"
#include "tape.hpp"
#include "transport.hpp"

#include <cuda_runtime_api.h>
#include <pthread.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <atomic>
#include <chrono>
#include <exception>
#include <fstream>
#include <thread>

namespace py = pybind11;
using namespace std::chrono_literals;

namespace wire {
namespace {

using Clock = std::chrono::steady_clock;
uint64_t ns(Clock::duration d) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
}

void select_device(int id) {
  auto rc = cudaSetDevice(id);
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

std::unique_ptr<Transport> open(const std::string& kind, const std::string& local,
                                const std::string& peer, bool rx, Config c) {
  if (!c.entries || c.entries > 25 || c.packets < 46 || c.packets > 2000000 ||
      (c.switch_packet && (c.switch_packet < 22 || c.switch_packet >= c.packets - 1))) {
    throw std::invalid_argument("invalid SBE v1 session limits");
  }
  if (kind == "udp-native") return udp(local, 0, peer, rx);
#ifdef WIRE_VERBS
  if (kind == "verbs-ud" && c.entries <= 16) return verbs(local, rx);
#endif
  throw std::invalid_argument("unsupported transport or too many entries");
}

struct Sender {
  std::unique_ptr<Transport> link;
  std::vector<uint8_t> slots;
  unsigned size, packets;

  Sender(const std::string& kind, const std::string& local, const std::string& peer, Config c,
         const std::string& path)
      : link(open(kind, local, peer, false, c)), slots(size_t(c.packets) * sbe::SLOT_BYTES),
        size(24 + 56 * c.entries), packets(c.packets) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() != std::streamoff(size_t(size) * packets))
      throw std::runtime_error("capture length mismatch");
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.seekg(0);
    for (unsigned i = 0; i < packets; ++i)
      f.read(reinterpret_cast<char*>(slots.data() + size_t(i) * sbe::SLOT_BYTES), size);
  }

  uint64_t run(const Address& remote, uint64_t rate) {
    link->connect(remote);
    const auto start = Clock::now();
    for (unsigned i = 0; i < packets; i += 64) {
      const auto due = rate ? 1000000000ull * i / rate : 0;
      for (;;) {
        const auto elapsed = Clock::now() - start;
        if (elapsed >= 6s) throw std::runtime_error("send timeout");
        if (ns(elapsed) >= due) break;
      }
      link->send(slots.data() + size_t(i) * sbe::SLOT_BYTES, std::min(64u, packets - i), size);
    }
    const auto actual = ns(Clock::now() - start);
    // Include the final pacing interval, and any submission overshoot.
    return rate ? std::max<uint64_t>(actual, 1000000000ull * packets / rate) : actual;
  }
};

class Receiver {
  Config config;
  int device;
  std::unique_ptr<Transport> link;
  std::unique_ptr<Pipeline> pipeline;
  std::thread worker;
  std::exception_ptr error;
  std::atomic<bool> cancel{false}, done{false};
  std::atomic<unsigned> processed{0};
  uint64_t window = 0, max_batch = 0, activation = 0;
  unsigned batches = 0;

  void loop(int cpu) {
    pthread_setname_np(pthread_self(), "hf-wire");
    if (cpu != -1) {
      if (cpu < 0 || cpu >= CPU_SETSIZE) throw std::invalid_argument("invalid drain core");
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cpu, &set);
      if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set))
        throw std::runtime_error("drain affinity failed");
    }
    select_device(device);
    uint32_t lengths[burst];
    const auto deadline = Clock::now() + 7s;
    Clock::time_point first{}, last{}, begin{};
    unsigned total = 0, n = 0;
    while (!cancel.load() && total < config.packets) {
      const auto now = Clock::now();
      if (now >= deadline) throw std::runtime_error("receive timeout");
      const auto head = total % ring_size;
      const auto capacity = std::min({burst, ring_size - head, config.packets - total});
      const auto count = link->poll(lengths + n, capacity - n);
      if (count && !n) {
        begin = now;
        if (!total) first = now;
      }
      n += count;
      if (!n) {
        if (total && now - last > 250ms) break;
        continue;
      }
      if (n < capacity && now - begin < 1500us) continue;

      pipeline->consume(link->device + size_t(head) * sbe::SLOT_BYTES, lengths, n);
      link->release(n);
      last = Clock::now();
      if (pipeline->switched_at && !activation) activation = ns(last - first);
      max_batch = std::max(max_batch, ns(last - begin));
      ++batches;
      total += n;
      processed.store(total);
      n = 0;
    }
    window = ns(last - first);
  }

  void complete() {
    if (!done.load() || cancel.load()) throw std::logic_error("no completed receive session");
    if (error) std::rethrow_exception(error);
    select_device(device);
  }

 public:
  Receiver(const std::string& kind, const std::string& local, const std::string& peer,
           Config c, int gpu) : config(c), device(gpu) {
    select_device(gpu);
    link = open(kind, local, peer, true, c);
    pipeline = std::make_unique<Pipeline>(c);
  }

  ~Receiver() { stop(); }
  Address address() const { return link->address(); }

  void start(const Address& remote, int cpu) {
    if (worker.joinable() || cancel.load()) throw std::logic_error("receiver already used");
    link->connect(remote);
    worker = std::thread([this, cpu] {
      try {
        loop(cpu);
      } catch (...) {
        error = std::current_exception();
      }
      done.store(true);
    });
  }

  void stop() {
    cancel.store(true);
    if (worker.joinable()) worker.join();  // worker never calls Python
  }

  // Deliberately retain the GIL throughout the fault. Count packets whose
  // GPU processing completed while the interpreter was unavailable.
  py::tuple hold_gil(unsigned us) const {
    if (!us || us > 20000) throw std::invalid_argument("invalid GIL hold");
    const auto start = Clock::now();
    const auto before = processed.load();
    std::this_thread::sleep_for(std::chrono::microseconds(us));
    return py::make_tuple(before, processed.load(), ns(Clock::now() - start));
  }

  py::object poll() {
    if (!done.load()) return py::none();
    complete();
    const auto n = processed.load();
    if (n == config.packets) valid();
    py::dict d;
    d["mode"] = link->mode;
    d["detail"] = link->detail;
    d["mtu"] = link->mtu;
    d["packets"] = n;
    d["entries"] = config.entries;
    d["gaps"] = config.packets - n;  // strict ordering, duplicates are fatal
    d["observations"] = pipeline->observations;
    d["bars"] = pipeline->bars;
    d["rejected"] = 0;  // malformed packets terminate the session
    d["analytics_valid"] = n == config.packets;
    d["batches"] = batches;
    d["receive_ns"] = window;
    d["max_batch_ns"] = max_batch;
    d["switched_at"] = pipeline->switched_at;
    d["switch_ns"] = pipeline->switch_ns;
    d["switch_batch_end_ns"] = activation;
    return d;
  }

  void valid() {
    complete();
    if (processed.load() != config.packets || pipeline->switched_at != config.switch_packet ||
        pipeline->bars != 23)
      throw std::runtime_error("incomplete session, analytics invalid");
  }

  py::bytes snapshot(const std::vector<unsigned>& ids) {
    valid();
    auto states = pipeline->snapshot(ids);
    return py::bytes(reinterpret_cast<const char*>(states.data()), states.size() * sizeof(sbe::State));
  }

  void save(const std::string& path) {
    valid();
    pipeline->save(path);
  }
};

}  // namespace
}  // namespace wire

PYBIND11_MODULE(_hf_wire, m) {
  using namespace wire;
  py::class_<Config>(m, "Config").def(py::init<unsigned, unsigned, unsigned>());
  m.def("generate", &generate);
  py::class_<Sender>(m, "Sender")
      .def(py::init<std::string, std::string, std::string, Config, std::string>())
      .def("address", [](const Sender& s) { return s.link->address(); })
      .def("run", &Sender::run);
  py::class_<Receiver>(m, "Receiver")
      .def(py::init<std::string, std::string, std::string, Config, int>())
      .def("address", &Receiver::address)
      .def("start", &Receiver::start)
      .def("hold_gil", &Receiver::hold_gil)
      .def("poll", &Receiver::poll)
      .def("snapshot", &Receiver::snapshot)
      .def("save", &Receiver::save)
      .def("stop", &Receiver::stop);
}
