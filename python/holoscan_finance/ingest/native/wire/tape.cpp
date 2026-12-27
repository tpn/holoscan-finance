// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "tape.hpp"
#include "replay.hpp"
#include <algorithm>
#include <fstream>

namespace wire {

std::vector<uint64_t> directory(bool second) {
  auto keys = sbe::directory(books / 1000);
  if (second) {
    // Replace strikes 50..99 with 100..149 in the same OSI series.
    for (unsigned i = hot; i < hot + changed; ++i) {
      keys[i] += 50000;
    }
  }
  return keys;
}

void generate(const std::string& path, unsigned packets, unsigned entries,
              unsigned switch_packet) {
  const unsigned cut = switch_packet ? switch_packet : packets / 2;
  if (entries == 0 || entries > 25 || packets < 24 || cut < 22 || cut >= packets - 1 ||
      uint64_t(packets) * entries >= sbe::BAR_NS) {
    throw std::invalid_argument("invalid wire capture limits");
  }
  auto keys = directory(false);
  std::ofstream file;
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.open(path, std::ios::binary);
  sbe::Batch batch(1);
  uint64_t seq = 1;
  auto sweep = [&](unsigned bar, unsigned count, unsigned limit) {
    unsigned book = limit == hot ? 0 : hot;
    for (unsigned i = 0; i < count; ++i) {
      auto* entry = batch.packet(0, seq, entries);
      for (unsigned j = 0; j < entries; ++j, ++seq) {
        const int64_t bid = 1000000 + book + (seq * 137 % 997);
        const auto stamp = sbe::DAY + bar * sbe::BAR_NS + seq - 1;
        sbe::entry(entry + j * 56, keys[book], stamp, bid, bid + 10);
        book = (book + 1) % limit;
      }
      file.write(reinterpret_cast<char*>(batch.slots.data()), batch.lengths[0]);
    }
  };

  // Seed volatility on a small active set, then close the retiring quotes
  // before and after the first directory-wide sweep. Every cut is between
  // packets. Very short smoke runs cover only part of each prefix.
  const unsigned warm = std::min((hot + entries - 1) / entries, (cut - 2) / 20);
  for (unsigned bar = 0; bar < 20; ++bar) {
    sweep(bar, warm, hot);
  }
  const unsigned retire = std::min((hot + changed + entries - 1) / entries,
                                   cut - 20 * warm - 1);
  sweep(20, retire, hot + changed);
  sweep(21, cut - 20 * warm - retire, books);
  if (switch_packet) {
    keys = directory(true);
  }
  sweep(22, packets - cut - 1, books);
  sweep(23, 1, hot);
  file.close();
}

}  // namespace wire
