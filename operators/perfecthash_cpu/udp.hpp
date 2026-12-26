// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "decode.hpp"
#include <pybind11/pybind11.h>
#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <cerrno>
#include <chrono>
#include <memory>

namespace hf {

// UdpReceiver owns the socket and joins its drain before closing it. Receive
// whatever is queued, without waiting for a full burst. Keep the entire IPv4
// payload so even a long datagram is subject to the exact-length check.
inline void bind_udp(pybind11::module_& m) {
  namespace py = pybind11;
  m.def("receive_udp", [](int fd, int timeout_ms) {
    constexpr size_t burst = 64, capacity = 65535;
    thread_local auto storage = std::make_unique<uint8_t[]>(burst * capacity);
    sockaddr_in peers[burst]{};
    iovec iov[burst];
    mmsghdr messages[burst]{};
    Frame frames[burst];
    int count = 0, error = 0;
    int64_t recv_ns;
    {
      py::gil_scoped_release release;
      pollfd socket{fd, POLLIN, 0};
      int ready = poll(&socket, 1, timeout_ms);
      if (ready < 0 && errno != EINTR) error = errno;
      if (ready > 0) {
        for (size_t i = 0; i < burst; ++i) {
          iov[i] = {storage.get() + i * capacity, capacity};
          auto& header = messages[i].msg_hdr;
          header.msg_iov = &iov[i];
          header.msg_iovlen = 1;
          header.msg_name = &peers[i];
          header.msg_namelen = sizeof(peers[i]);
        }
        count = recvmmsg(fd, messages, burst, MSG_DONTWAIT, nullptr);
        if (count < 0 && errno != EINTR && errno != EAGAIN) error = errno;
      }
      using namespace std::chrono;
      recv_ns = duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
      for (int i = 0; i < count; ++i) {
        frames[i] = inspect(storage.get() + i * capacity, messages[i].msg_len);
      }
    }
    if (error) {
      errno = error;
      PyErr_SetFromErrno(PyExc_OSError);
      throw py::error_already_set();
    }
    py::list packets;
    int malformed = 0;
    for (int i = 0; i < count; ++i) {
      const auto& frame = frames[i];
      if (frame.status) {
        ++malformed;
        continue;
      }
      char ip[INET_ADDRSTRLEN];
      inet_ntop(AF_INET, &peers[i].sin_addr, ip, sizeof(ip));
      packets.append(
          py::make_tuple(py::bytes(static_cast<const char*>(iov[i].iov_base), messages[i].msg_len),
                         py::make_tuple(ip, ntohs(peers[i].sin_port)), frame.sequence, frame.wire));
    }
    return py::make_tuple(recv_ns, malformed, packets);
  });
}

}  // namespace hf
