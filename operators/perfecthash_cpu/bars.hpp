// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "decode.hpp"
#include <cmath>
#include <mutex>

namespace hf {

// A group has a single timeline. Each worker replays the same resets and
// closes, interleaving only its own books' updates in original wire order.
struct Action {
  enum Kind { close, gap, jump };
  Kind kind;
  size_t at;
  int64_t time;
  std::unique_ptr<double[]> row;
  uint64_t run = 0;
};

struct Span {
  size_t begin, end;
};

struct Timeline {
  int64_t boundary = 0, first = 0, last = 0, recv = 0;
  // HostReference flushes pending packets when their first-event bucket
  // changes, independently of where the capture was split for decoding.
  int64_t bucket = -1, floor = 0;
  uint64_t run = 0;
};

struct Plan {
  Timeline clock;
  uint64_t expected, stale = 0, gaps = 0, late = 0, closed = 0;
  std::vector<Span> spans;
  std::vector<Action> actions;

  void append(size_t lo, size_t hi) {
    if (!spans.empty() && spans.back().end == lo)
      spans.back().end = hi;
    else
      spans.push_back({lo, hi});
  }
};

struct alignas(64) Counts {
  uint64_t events = 0, quotes = 0, trades = 0, invalid = 0;
};

// Copy the committed totals with the rows. Publishing them to Python must
// neither hold the engine mutex nor race the next call on this instance.
struct Result {
  Plan plan;
  Counts counts;
  uint64_t completed, late;
};

class Bars {
  const uint32_t n_;
  const int threads_;
  const int64_t step_, stale_, window_;
  const double spread_;
  Timeline clock_;

  void advance(Plan& plan, size_t at, int64_t ts, int64_t recv) const {
    auto& t = plan.clock;
    if (ts < t.last) throw std::invalid_argument("events within a packet must be time ordered");
    if (ts > INT64_MAX - step_) throw std::invalid_argument("bar timestamp overflow");
    if (!t.boundary) t.first = t.boundary = (ts / step_ + 1) * step_;
    if (ts - t.boundary > (window_ + 1) * step_) {
      plan.actions.push_back({Action::jump, at, 0, nullptr});
      t.boundary = (ts / step_ - window_) * step_;
    }
    while (ts >= t.boundary) {
      plan.actions.push_back({Action::close, at, t.boundary, nullptr, t.run});
      ++plan.closed;
      t.recv = recv;
      t.boundary += step_;
    }
    t.last = ts;
  }

  // Late filtering in QuoteBars is relative to the previous observe, hence
  // the floor moves only on a gap within the pending sequence run.
  Plan prepare(const Event* events, size_t size, const Frame* frames, size_t packets,
               const int64_t* recv, uint64_t expected, bool sequenced, bool decoded,
               bool record) const {
    Plan plan{};
    plan.clock = clock_;
    plan.expected = expected;
    auto& floor = plan.clock.floor;
    // In HostReference the receive stamps are zero-based capture indices.
    if (!record || (packets && recv[0] == 0)) {
      floor = clock_.last;
      plan.clock.bucket = -1;
    }
    size_t offset = 0;
    for (size_t i = 0; i < packets; ++i) {
      const auto& f = frames[i];
      size_t lo = offset;
      if (f.offset != int64_t(lo) || f.count < 0 || size_t(f.count) > size - lo || f.wire < 0)
        throw std::invalid_argument("invalid packet offsets or counts");
      offset += f.count;
      if (f.status) continue;
      if (record && f.count) {
        const auto bucket = events[lo].timestamp_ns / step_;
        if (bucket != plan.clock.bucket) {
          plan.clock.bucket = bucket;
          ++plan.clock.run;
          floor = plan.clock.last;
        }
      }
      if (sequenced) {
        if (f.sequence < plan.expected) {
          ++plan.stale;
          continue;
        }
        if (plan.expected && f.sequence > plan.expected) {
          plan.actions.push_back({Action::gap, lo, 0, nullptr});
          plan.gaps += f.sequence - plan.expected;
          floor = plan.clock.last;
        }
        if (f.sequence > UINT64_MAX - f.wire) throw std::invalid_argument("sequence overflow");
        plan.expected = f.sequence + f.wire;
      }
      if (lo == offset) continue;
      // The decoder already checked all book IDs and intra-packet order.
      // On a normal packet inspect just the endpoints to schedule closes.
      if (decoded && events[lo].timestamp_ns >= floor) {
        advance(plan, lo, events[lo].timestamp_ns, recv[i]);
        const auto end = events[offset - 1].timestamp_ns;
        if (end < plan.clock.boundary) {
          plan.clock.last = end;
          plan.append(lo, offset);
          continue;
        }
      }
      for (size_t j = lo; j < offset; ++j) {
        const Event& e = events[j];
        if (e.timestamp_ns < floor || e.symbol_id >= n_) {
          ++plan.late;
          continue;
        }
        advance(plan, j, e.timestamp_ns, recv[i]);
        plan.append(j, j + 1);
      }
    }
    if (offset != size) throw std::invalid_argument("unclaimed events");
    return plan;
  }

  void update(const Event& e, Counts& c) {
    auto s = e.symbol_id;
    ++c.events;
    if (e.kind == 1 || (e.kind == 3 && (e.flags & 1))) {
      const double m = (e.bid + e.ask) * 0.5;
      bool valid = e.kind == 1 && std::isfinite(m) && e.bid > 0 && e.ask >= e.bid &&
                   e.bid_size > 0 && e.ask_size > 0 && e.ask - e.bid <= m * spread_ / 10000.0 &&
                   !(e.flags & 1);
      mid[s] = valid ? m : missing;
      quote_time[s] = e.timestamp_ns;
      if (e.kind == 1) {
        ++c.quotes;
        c.invalid += !valid;
      }
    } else if (e.kind == 2 && std::isfinite(e.price) && e.price > 0) {
      ++c.trades;
      trade[s] = e.price;
      if (std::isfinite(e.volume) && e.volume > 0) volume[s] += e.volume;
    }
  }

  void apply(const Action& a, size_t lo, size_t hi) {
    if (a.kind != Action::close) {
      if (a.kind == Action::gap) std::fill(mid.begin() + lo, mid.begin() + hi, missing);
      std::fill(previous.begin() + lo, previous.begin() + hi, missing);
      return;
    }
    for (size_t s = lo; s < hi; ++s) {
      auto qt = quote_time[s];
      auto mark = qt > 0 && a.time - qt <= stale_ ? mid[s] : missing;
      if (a.row) {
        a.row[s] = mark;
        a.row[n_ + s] =
            std::isnan(mark) || std::isnan(previous[s]) ? missing : std::log(mark / previous[s]);
      }
      previous[s] = mark;
    }
  }

 public:
  std::mutex mutex;
  std::vector<double> mid, trade, volume, previous;
  std::vector<int64_t> quote_time;
  Counts counts;
  uint64_t late = 0, completed = 0;

  Bars(uint32_t n, int threads, int64_t step, int64_t stale, int64_t window, double spread)
      : n_(n),
        threads_(checked_threads(threads)),
        step_(step),
        stale_(stale),
        window_(window),
        spread_(spread),
        mid(n, missing),
        trade(n, missing),
        volume(n),
        previous(n, missing),
        quote_time(n) {
    if (!n || step <= 0 || stale < step || window < 2 || window >= INT64_MAX / step ||
        !std::isfinite(spread) || spread <= 0)
      throw std::invalid_argument("invalid bar settings");
  }

  uint32_t size() const { return n_; }

  Result observe(const Event* events, size_t size, const Frame* frames, size_t packets,
                 const int64_t* recv, uint64_t expected, bool sequenced, bool decoded, bool record) {
    std::lock_guard<std::mutex> lock(mutex);
    if (size > UINT32_MAX) throw std::length_error("too many events per group");
    auto plan = prepare(events, size, frames, packets, recv, expected, sequenced, decoded, record);
    // Allocate outside the parallel region. Uninitialized output pages are
    // first touched by the workers. Retained rows never alias mutable state.
    size_t remaining = record ? plan.closed : size_t(window_);
    for (auto a = plan.actions.rbegin(); a != plan.actions.rend() && remaining; ++a) {
      if (!record && a->kind == Action::jump) break;
      if (a->kind == Action::close) {
        a->row.reset(new double[2 * size_t(n_)]);
        --remaining;
      }
    }

    // Each contiguous input chunk builds its own stable counting sort.
    // Reading the chunks in order needs neither atomics nor a global merge.
    const int t = threads_;
    const size_t pitch = t + 16;
    std::vector<size_t> starts(t * pitch), cursors(t * pitch);
    std::unique_ptr<uint32_t[]> order(t > 1 ? new uint32_t[size] : nullptr);
    std::vector<Counts> local(t);
    auto stripe = [&](size_t i) { return (uint64_t(events[i].symbol_id) * t) / n_; };
    if (t > 1) {
#pragma omp parallel for num_threads(t) schedule(static)
      for (int chunk = 0; chunk < t; ++chunk) {
        const size_t begin = size * chunk / t, end = size * (chunk + 1) / t;
        auto* start = starts.data() + chunk * pitch;
        auto* cursor = cursors.data() + chunk * pitch;
        for (const auto& span : plan.spans) {
          for (size_t i = std::max(begin, span.begin); i < std::min(end, span.end); ++i)
            ++start[stripe(i) + 1];
        }
        start[0] = begin;
        for (int k = 0; k < t; ++k) {
          cursor[k] = start[k];
          start[k + 1] += start[k];
        }
        for (const auto& span : plan.spans) {
          for (size_t i = std::max(begin, span.begin); i < std::min(end, span.end); ++i)
            order[cursor[stripe(i)]++] = uint32_t(i);
        }
      }
    }
#pragma omp parallel for num_threads(t) schedule(static) if (t > 1)
    for (int worker = 0; worker < t; ++worker) {
      const size_t lo = (size_t(n_) * worker + t - 1) / t,
                   hi = (size_t(n_) * (worker + 1) + t - 1) / t;
      auto next = plan.actions.begin();
      auto visit = [&](size_t i) {
        while (next != plan.actions.end() && next->at <= i) apply(*next++, lo, hi);
        update(events[i], local[worker]);
      };
      if (t == 1) {
        for (const auto& span : plan.spans)
          for (size_t i = span.begin; i < span.end; ++i) visit(i);
      } else {
        for (int chunk = 0; chunk < t; ++chunk) {
          const auto* start = starts.data() + chunk * pitch;
          for (size_t k = start[worker]; k < start[worker + 1]; ++k) visit(order[k]);
        }
      }
      while (next != plan.actions.end()) apply(*next++, lo, hi);
    }
    for (const auto& c : local) {
      counts.events += c.events;
      counts.quotes += c.quotes;
      counts.trades += c.trades;
      counts.invalid += c.invalid;
    }
    clock_ = plan.clock;
    late += plan.late;
    completed += plan.closed;
    return {std::move(plan), counts, completed, late};
  }
};

}  // namespace hf
