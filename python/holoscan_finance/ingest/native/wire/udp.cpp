// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
//
// Linux UDP transport adapted from PerfectHash's cuda-market-data-ingest.
#include "transport.hpp"

#include <arpa/inet.h>
#include <cuda_runtime_api.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <system_error>

namespace wire {
namespace {

constexpr unsigned max_payload = 24 + 25 * 56;

[[noreturn]] void fail(const char* op) {
  throw std::system_error(errno, std::generic_category(), op);
}

sockaddr_in ipv4(const std::string& text, uint16_t port) {
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (inet_pton(AF_INET, text.c_str(), &addr.sin_addr) != 1 ||
      addr.sin_addr.s_addr == INADDR_ANY) {
    throw std::invalid_argument("expected a specific IPv4 address");
  }
  return addr;
}

struct Socket {
  int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC | SOCK_NONBLOCK, IPPROTO_UDP);
  ~Socket() { if (fd >= 0) close(fd); }
};

class Udp final : public Transport {
  Socket sock;
  sockaddr_in peer;
  Address bound{};
  mmsghdr messages[batch_size]{};
  iovec vectors[batch_size];
  sockaddr_in sources[batch_size]{};

 public:
  Udp(const std::string& local, uint16_t port, const std::string& remote, bool gpu_rx)
      : peer(ipv4(remote, 0)) {
    if (sock.fd < 0) fail("socket");
    auto addr = ipv4(local, port);
    auto* sa = reinterpret_cast<sockaddr*>(&addr);
    socklen_t size = sizeof(addr);
    if (bind(sock.fd, sa, size) != 0) fail("bind");
    if (getsockname(sock.fd, sa, &size) != 0) fail("getsockname");
    std::memcpy(bound.data(), &addr.sin_port, 2);
    for (unsigned i = 0; i < batch_size; ++i) {
      messages[i].msg_hdr.msg_iov = &vectors[i];
      messages[i].msg_hdr.msg_iovlen = 1;
    }
    int buf = 0;
    size = sizeof(buf);
    int opt = gpu_rx ? SO_RCVBUF : SO_SNDBUF;
    if (getsockopt(sock.fd, SOL_SOCKET, opt, &buf, &size)) fail("socket buffer size");
    // Ask for a larger receive queue only on small defaults. The kernel caps
    // the request and accounts for overhead, so report the actual value.
    constexpr int request = 4 << 20;
    if (gpu_rx && buf < request) {
      if (setsockopt(sock.fd, SOL_SOCKET, SO_RCVBUF, &request, sizeof(request))) fail("SO_RCVBUF");
      if (getsockopt(sock.fd, SOL_SOCKET, opt, &buf, &size)) fail("socket buffer size");
    }
    detail = (gpu_rx ? "SO_RCVBUF=" : "SO_SNDBUF=") + std::to_string(buf);
    if (gpu_rx) map_host();
  }

  Address address() const override { return bound; }

  void connect(const Address& addr) override {
    std::memcpy(&peer.sin_port, addr.data(), 2);
    if (!peer.sin_port) throw std::invalid_argument("missing UDP peer port");
    if (::connect(sock.fd, reinterpret_cast<sockaddr*>(&peer), sizeof(peer))) fail("connect");
    socklen_t size = sizeof(mtu);
    if (getsockopt(sock.fd, IPPROTO_IP, IP_MTU, &mtu, &size)) fail("IP_MTU");
  }

  unsigned poll(uint32_t* lengths, unsigned limit) override {
    const unsigned count = available(limit);
    if (!count) return 0;
    for (unsigned i = 0; i < count; ++i) {
      vectors[i] = {mapped + (head + i) * slot_bytes, slot_bytes};
      messages[i].msg_hdr.msg_name = &sources[i];
      messages[i].msg_hdr.msg_namelen = sizeof(sources[i]);
    }
    const int n = recvmmsg(sock.fd, messages, count, MSG_DONTWAIT, nullptr);
    if (n < 0) {
      if (errno == EAGAIN || errno == EINTR) return 0;
      fail("recvmmsg");
    }
    for (int i = 0; i < n; ++i) {
      // A datagram could already have been queued before connect().
      if (sources[i].sin_addr.s_addr != peer.sin_addr.s_addr || sources[i].sin_port != peer.sin_port) {
        throw std::runtime_error("unexpected UDP peer");
      }
      const auto len = messages[i].msg_len;
      if ((messages[i].msg_hdr.msg_flags & MSG_TRUNC) || len > max_payload || len + 28 > mtu) {
        throw std::runtime_error("oversized UDP datagram");
      }
      lengths[i] = len;
    }
    return claim(n);
  }

  void send(const uint8_t* payloads, unsigned count, unsigned bytes) override {
    if (device || count > batch_size || bytes > max_payload || bytes + 28 > mtu) {
      throw std::invalid_argument("invalid UDP send or datagram exceeds MTU");
    }
    for (unsigned i = 0; i < count; ++i) {
      vectors[i] = {const_cast<uint8_t*>(payloads + i * bytes), bytes};
    }
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(100);
    for (unsigned sent = 0; sent < count;) {
      if (Clock::now() >= deadline) throw std::runtime_error("UDP send timeout");
      const int n = sendmmsg(sock.fd, messages + sent, count - sent, MSG_DONTWAIT);
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == ENOBUFS) continue;
        fail("sendmmsg");
      }
      sent += n;
    }
  }
};

}  // namespace

Transport::~Transport() {
  if (mapped) cudaFreeHost(mapped);
}

void Transport::map_host() {
  void* ptr = nullptr;
  auto status = cudaHostAlloc(&ptr, ring_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  mapped = static_cast<uint8_t*>(ptr);
  status = cudaHostGetDevicePointer(&ptr, mapped, 0);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  device = static_cast<uint8_t*>(ptr);
  mode = "pinned-mapped";
}

std::unique_ptr<Transport> udp(const std::string& local, uint16_t port,
                               const std::string& peer_ip, bool gpu_rx) {
  return std::make_unique<Udp>(local, port, peer_ip, gpu_rx);
}

}  // namespace wire
