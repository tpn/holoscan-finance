// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "tape.hpp"
#include "reference.hpp"
#include "replay.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>

namespace wire {
namespace {

unsigned number(const char* text) {
  unsigned n = 0;
  const auto end = text + std::strlen(text);
  const auto result = std::from_chars(text, end, n);
  if (result.ec != std::errc{} || result.ptr != end) {
    throw std::invalid_argument("expected unsigned integer");
  }
  return n;
}

int verify(const char* capture, const char* trace, unsigned entries, unsigned cut) {
  static_assert(sizeof(sbe::State) == 528);
  std::ifstream tape(capture, std::ios::binary | std::ios::ate);
  std::ifstream actual(trace, std::ios::binary | std::ios::ate);
  tape.exceptions(std::ios::badbit | std::ios::failbit);
  actual.exceptions(std::ios::badbit | std::ios::failbit);
  if (!entries || entries > 25) {
    throw std::invalid_argument("expected 1..25 entries per packet");
  }
  const uint32_t length = 24 + 56 * entries;
  const uint64_t bytes = tape.tellg();
  const auto packets = bytes / length;
  constexpr size_t states = books * sizeof(sbe::State);
  if (bytes % length || packets < 46 || packets > 2000000 || cut >= packets ||
      actual.tellg() != std::streamoff(states + history * sizeof(Close) +
                                         packets * entries * sizeof(uint32_t))) {
    throw std::invalid_argument("invalid tape, trace size or cut");
  }
  tape.seekg(0);
  std::vector<uint32_t> routes(packets * entries);
  actual.seekg(states + history * sizeof(Close));
  actual.read(reinterpret_cast<char*>(routes.data()), routes.size() * sizeof(uint32_t));
  actual.seekg(states);

  // A union dictionary gives every replacement a fresh identity. No
  // CompactPilot lookup, ordinal reuse or GPU reset logic in the oracle.
  auto keys = directory(false);
  if (cut) {
    const auto next = directory(true);
    keys.insert(keys.end(), next.begin() + hot, next.begin() + hot + changed);
  }
  sbe::Reference reference(keys, sbe::DAY);
  std::vector<uint32_t> ids(books);
  std::iota(ids.begin(), ids.end(), 0u);
  std::vector<uint64_t> stamps(keys.size());
  std::vector<bool> seen_before(books), seen_after(books);
  size_t route_errors = 0, bar_errors = 0, state_errors = 0, finite = 0;
  auto compare_close = [&](unsigned bar) {
    const unsigned n = close_count(bar);
    const auto expected = reference.snapshot({ids.begin(), ids.begin() + n});
    std::vector<Close> live(n);
    actual.read(reinterpret_cast<char*>(live.data()), n * sizeof(Close));
    for (unsigned i = 0; i < n; ++i) {
      const auto& s = expected[i];
      const Close record{stamps[ids[i]], s.previous, s.returns[bar], s.volatility};
      bar_errors += std::memcmp(&record, &live[i], sizeof(Close)) != 0;
    }
  };

  uint8_t slot[sbe::SLOT_BYTES];
  unsigned bars = 0;
  uint64_t seq = 1;
  for (uint64_t i = 0; i < packets; ++i) {
    tape.read(reinterpret_cast<char*>(slot), length);
    const auto report = reference.run(slot, &length, 1);
    if (slot[6] != 1 || slot[7] || report.rejected_packets || report.gaps ||
        report.observations != entries || report.bars > 1 || bars + report.bars > 23) {
      throw std::runtime_error("invalid v1 capture or missing packets");
    }
    // Reference closes before observing the boundary quote. Closed
    // values remain available, but its current quote timestamp may
    // already have advanced, so use the last timestamp on the tape.
    if (report.bars) {
      compare_close(bars++);
    }
    const bool after = cut && i >= cut;
    if (cut && i == cut) {
      if (bars != 22 || !report.bars) {
        throw std::runtime_error("wrong epoch boundary");
      }
      std::iota(ids.begin() + hot, ids.begin() + hot + changed, books);
    }
    for (const auto& row : reference.decoded()) {
      const auto id = row.book >= books ? hot + row.book - books : row.book;
      if (ids[id] != row.book || row.wire_seq != seq || !row.valid_quote ||
          row.time != sbe::DAY + bars * sbe::BAR_NS + seq - 1) {
        throw std::runtime_error("invalid quote, epoch, sequence or time");
      }
      route_errors += routes[seq-1] != id;
      stamps[row.book] = row.time;
      (after ? seen_after : seen_before)[id] = true;
      ++seq;
    }
  }
  if (bars != 23) {
    throw std::runtime_error("incomplete bar trace");
  }

  actual.seekg(0);
  constexpr unsigned chunk = 4096;
  std::vector<sbe::State> live(chunk);
  for (unsigned i = 0; i < books; i += chunk) {
    const auto n = std::min(chunk, books - i);
    const auto expected = reference.snapshot({ids.begin() + i, ids.begin() + i + n});
    actual.read(reinterpret_cast<char*>(live.data()), n * sizeof(sbe::State));
    for (unsigned j = 0; j < n; ++j) {
      state_errors += std::memcmp(&live[j], &expected[j], sizeof(sbe::State)) != 0;
      finite += std::isfinite(expected[j].volatility);
    }
  }
  std::cout << "{\"observations\":" << seq - 1 << ",\"bars\":" << bars
            << ",\"books\":" << books << ",\"closes\":" << history
            << ",\"before\":" << std::count(seen_before.begin(), seen_before.end(), true)
            << ",\"after\":" << std::count(seen_after.begin(), seen_after.end(), true)
            << ",\"replacements\":" << std::count(seen_after.begin() + hot,
                                                     seen_after.begin() + hot + changed, true)
            << ",\"finite_vol\":" << finite << ",\"bar_errors\":" << bar_errors
            << ",\"route_errors\":" << route_errors
            << ",\"state_errors\":" << state_errors << "}\n";
  return !finite || route_errors || bar_errors || state_errors ? 1 : 0;
}

}  // namespace
}  // namespace wire

int main(int argc, char** argv) try {
  if (argc != 5) {
    throw std::invalid_argument("usage: wire_verify CAPTURE STATE ENTRIES SWITCH_PACKET");
  }
  return wire::verify(argv[1], argv[2], wire::number(argv[3]), wire::number(argv[4]));
} catch (const std::exception& error) {
  std::cerr << "wire_verify: " << error.what() << '\n';
  return 1;
}
