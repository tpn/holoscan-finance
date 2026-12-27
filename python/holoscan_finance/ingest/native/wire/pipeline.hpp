// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "sbe_router_pipeline.hpp"

#include <chrono>
#include <string>

namespace wire {

constexpr unsigned burst = 4096;
struct Config {
  unsigned packets, entries, switch_packet;
};

class Pipeline {
  struct Impl;
  std::unique_ptr<Impl> impl;

 public:
  explicit Pipeline(Config config);
  ~Pipeline();
  // Device slots are leased until consume returns. Lengths are host metadata.
  void consume(const uint8_t* slots, const uint32_t* lengths, unsigned n);
  unsigned observations = 0, bars = 0, switched_at = 0;
  uint64_t switch_ns = 0;
  std::vector<sbe::State> snapshot(const std::vector<unsigned>& ids);
  void save(const std::string& path, std::chrono::steady_clock::time_point deadline);
};

}  // namespace wire
