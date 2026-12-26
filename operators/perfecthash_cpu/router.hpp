// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace hf {

// One immutable directory per feed. A null key array selects dense v0.
// Concurrent readers supply disjoint input/output buffers. UINT32_MAX means miss.
class Router {
 public:
  Router(uint32_t universe, const uint64_t* keys);
  ~Router();

  void dense(const uint32_t* ids, uint32_t* books, uint32_t count) const noexcept;
  void sparse(const uint64_t* keys, uint32_t* books, uint32_t count) const noexcept;
  std::string info() const;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace hf
