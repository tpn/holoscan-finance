// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "router.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace hf {

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "The native replay decoder requires a little-endian host"
#endif

constexpr double missing = std::numeric_limits<double>::quiet_NaN();
constexpr int64_t day_ns = 86400000000000LL;

struct Packet {
  const uint8_t* data;
  size_t size;
};

// Native-endian staging only. The public ReplayBatch layout stays unchanged.
struct Event {
  int64_t timestamp_ns;
  uint32_t symbol_id;
  uint8_t kind, flags;
  uint16_t reserved;
  double bid, ask, bid_size, ask_size, price, volume;
};

struct Frame {
  uint64_t sequence = 0;
  int64_t offset = 0;
  int32_t wire = 0, count = 0, status = 1;
  uint32_t start = 0, stride = 0;
};

template <typename T>
inline T load(const uint8_t* p) {
  T value;
  std::memcpy(&value, p, sizeof(value));
  return value;
}

// sbe_codec._frame, including forward-compatible lengths, raw heartbeat
// sequences and the distinction between framing and trailing-byte failures.
inline Frame inspect(const uint8_t* p, size_t length) {
  Frame f;
  if (length < 8 || load<uint16_t>(p + 2) != 1 || load<uint16_t>(p + 4) != 18502) return f;
  const auto root = load<uint16_t>(p);
  if (root < 12 || root % 8 != 4 || length < size_t(root) + 12) return f;
  f.start = root + 12;
  f.stride = load<uint16_t>(p + f.start - 4);
  if (f.stride < 48 || f.stride % 8) return f;
  f.wire = load<uint16_t>(p + f.start - 2);
  f.sequence = load<uint64_t>(p + 8);
  if (!f.wire ? length != f.start
              : (length < f.start + size_t(f.wire) * f.stride || !f.sequence ||
                 f.sequence > uint64_t(INT64_MAX - f.wire)))
    return f;
  f.status = 0;
  return f;
}

struct Group {
  std::vector<Frame> frames;
  std::unique_ptr<Event[]> events;
  size_t size = 0;
};

inline int checked_threads(int n) {
  if (n < 1 || n > 256) throw std::invalid_argument("threads must be in 1..256");
  return n;
}

class Decoder {
  static double price(const uint8_t* p) {
    auto v = load<int64_t>(p);
    return v == INT64_MIN ? missing : double(v) / 10000.0;
  }

  static double quantity(const uint8_t* p) {
    auto v = load<uint32_t>(p);
    return v == UINT32_MAX ? missing : double(v);
  }

  // The sparse profile requires a null dense ID and the appended key.
  // A bad lane, including a key miss, rejects the entire packet.
  bool decode(Packet packet, const Frame& f, Event* out, uint64_t midnight) const {
    if (packet.size != f.start + size_t(f.wire) * f.stride ||
        (sparse_ && (!load<uint16_t>(packet.data + 6) || f.stride < 56)))
      return false;
    const auto* entry = packet.data + f.start;
    uint64_t previous = midnight;
    constexpr int chunk = 64;
    uint64_t keys[chunk];
    uint32_t ids[chunk], books[chunk];
    for (int base = 0; base < f.wire; base += chunk) {
      int n = std::min(chunk, f.wire - base);
      for (int j = 0; j < n; ++j) {
        const auto* p = entry + size_t(j) * f.stride;
        ids[j] = load<uint16_t>(p + 44);
        if (sparse_) {
          if (ids[j] != UINT16_MAX) return false;
          keys[j] = load<uint64_t>(p + 48);
        }
      }
      if (sparse_)
        router.sparse(keys, books, n);
      else
        router.dense(ids, books, n);
      for (int j = 0; j < n; ++j, entry += f.stride) {
        const auto ts = load<uint64_t>(entry);
        uint8_t k = entry[46], status = entry[47];
        if (ts < previous || ts >= midnight + day_ns || books[j] >= universe || k < 1 || k > 3 ||
            (status != 2 && status != 17 && (status != 255 || k == 3)))
          return false;
        previous = ts;
        Event& e = out[base + j];
        e = {int64_t(ts), books[j], k,      uint8_t(status == 2), 0, missing, missing, missing,
             missing,     missing,  missing};
        if (k == 1) {
          e.bid = price(entry + 8);
          e.ask = price(entry + 16);
          e.bid_size = quantity(entry + 32);
          e.ask_size = quantity(entry + 36);
        } else if (k == 2) {
          e.price = price(entry + 24);
          e.volume = quantity(entry + 40);
        }
      }
    }
    return true;
  }

  const bool sparse_;

 public:
  const uint32_t universe;
  const int threads;
  const Router router;

  Decoder(uint32_t n, int t, const uint64_t* keys)
      : sparse_(keys != nullptr), universe(n), threads(checked_threads(t)), router(n, keys) {}

  Group run(const std::vector<Packet>& packets, int64_t midnight, const bool* keep) const {
    if (midnight < 0 || midnight > INT64_MAX - day_ns) throw std::invalid_argument("invalid day");
    Group g;
    g.frames.resize(packets.size());
    size_t total = 0;
    for (size_t i = 0; i < packets.size(); ++i) {
      Frame& f = g.frames[i];
      f = inspect(packets[i].data, packets[i].size);
      f.offset = total;
      if (!f.status) total += f.wire;
    }
    if (total > UINT32_MAX) throw std::length_error("too many events per group");
    g.events.reset(new Event[total]);
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (size_t i = 0; i < packets.size(); ++i) {
      Frame& f = g.frames[i];
      if (f.status) continue;
      if (!decode(packets[i], f, g.events.get() + f.offset, midnight))
        f.status = 2;
      else if (!keep || keep[i])
        f.count = f.wire;
    }
    // Only malformed or excluded packets leave holes.
    for (Frame& f : g.frames) {
      if (f.count && size_t(f.offset) != g.size)
        std::memmove(g.events.get() + g.size, g.events.get() + f.offset, f.count * sizeof(Event));
      f.offset = g.size;
      g.size += f.count;
    }
    return g;
  }
};

}  // namespace hf
