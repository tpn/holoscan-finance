// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from PerfectHash's cuda-market-data-ingest example.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace wire {

using Address = std::array<uint8_t, 32>;
constexpr unsigned ring_size = 16384;

// One owner. Poll claims contiguous slots, stopping at the ring end.
// Release in FIFO order only after CUDA has finished reading those slots.
// Device points to the first payload, including any GRH adjustment.
struct Transport {
  const uint8_t* device = nullptr;
  const char* mode = "host";
  std::string detail;
  unsigned mtu = 0;

  Transport() = default;
  Transport(const Transport&) = delete;
  Transport& operator=(const Transport&) = delete;
  virtual ~Transport();
  virtual Address address() const = 0;
  virtual void connect(const Address& peer) = 0;
  virtual unsigned poll(uint32_t* lengths, unsigned limit) = 0;
  virtual void release(unsigned count) {
    if (count > held) throw std::logic_error("over-released receive ring");
    held -= count;
  }
  // Up to 64 contiguous payloads, each exactly bytes long.
  virtual void send(const uint8_t* payloads, unsigned count, unsigned bytes) = 0;

 protected:
  static constexpr unsigned slot_bytes = 2048;
  static constexpr unsigned batch_size = 64;
  static constexpr unsigned ring_bytes = ring_size * slot_bytes;

  uint8_t* mapped = nullptr;
  unsigned head = 0;
  unsigned held = 0;

  void map_host();
  unsigned available(unsigned limit) const {
    if (!device) throw std::logic_error("poll on sender");
    return std::min({limit, batch_size, ring_size - held, ring_size - head});
  }
  unsigned claim(unsigned count) {
    held += count;
    head = (head + count) % ring_size;
    return count;
  }
};

std::unique_ptr<Transport> udp(const std::string& local, uint16_t port,
                               const std::string& peer_ip, bool gpu_rx);
std::unique_ptr<Transport> verbs(const std::string& local, bool gpu_rx);

}  // namespace wire
