// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace wire {

inline constexpr unsigned hot = 2048, changed = 30000, books = 1500000;
inline constexpr unsigned history = 20 * hot + (hot + changed) + 2 * books;
inline constexpr unsigned close_count(unsigned bar) {
  return bar < 20 ? hot : bar == 20 ? hot + changed : books;
}

// Binary validation trace follows the final array of sbe::State. Each record
// is the last timestamp, closed mark, log return and annualized volatility.
struct Close {
  uint64_t quote_time;
  double mark, value, volatility;
};
static_assert(sizeof(Close) == 32);

std::vector<uint64_t> directory(bool second);

// The zero-based switch packet carries the first new strikes. Zero disables
// replacement while retaining the same two sweeps for a control run.
void generate(const std::string& path, unsigned packets, unsigned entries,
              unsigned switch_packet);

}  // namespace wire
