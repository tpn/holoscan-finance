// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
//
// RoCEv2 UD transport adapted from PerfectHash's cuda-market-data-ingest.
#include "transport.hpp"

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <unistd.h>

#include <cerrno>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <type_traits>

namespace wire {
namespace {

constexpr unsigned grh = sizeof(ibv_grh);
static_assert(grh == 40);
constexpr unsigned max_payload = 960;
constexpr uint32_t qkey = 0x50485544;

template<class T, auto Destroy>
using Handle = std::unique_ptr<T, std::integral_constant<decltype(Destroy), Destroy>>;

void check(int error, const char* op) {
  if (error) throw std::system_error(error, std::generic_category(), op);
}

void check_cuda(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

int completions(ibv_cq* queue, unsigned limit, ibv_wc* wc) {
  const int n = ibv_poll_cq(queue, int(limit), wc);
  if (n < 0) throw std::runtime_error("ibv_poll_cq failed");
  for (int i = 0; i < n; ++i) {
    if (wc[i].status != IBV_WC_SUCCESS) {
      throw std::runtime_error(ibv_wc_status_str(wc[i].status));
    }
  }
  return n;
}

// Conservative topology check. Registration still has to succeed and the
// platform has to support peer traffic between the two PCI functions.
std::filesystem::path pci_root(const std::filesystem::path& device) {
  std::error_code ec;
  auto path = std::filesystem::canonical(device, ec);
  while (!path.empty() && path.has_relative_path()) {
    if (path.filename().string().rfind("pci", 0) == 0) return path;
    path = path.parent_path();
  }
  return {};
}

class Ud final : public Transport {
  // Stop the QP before deregistration. Retire each MR before its allocation.
  Handle<ibv_context, ibv_close_device> ctx;
  Handle<ibv_pd, ibv_dealloc_pd> pd;
  Handle<ibv_cq, ibv_destroy_cq> rx, tx;
  Handle<uint8_t, cudaFree> direct;
  uint8_t staging[batch_size * slot_bytes];
  Handle<ibv_mr, ibv_dereg_mr> mr;
  Handle<ibv_ah, ibv_destroy_ah> ah;
  Handle<ibv_qp, ibv_destroy_qp> qp;
  ibv_gid_entry gid{};
  uintptr_t base = 0;
  uint32_t peer_qp = 0;
  bool flush = false;

  void open(const std::string& local) {
    in_addr ip{};
    if (inet_pton(AF_INET, local.c_str(), &ip) != 1 || ip.s_addr == INADDR_ANY) {
      throw std::invalid_argument("expected a specific local IPv4 address");
    }
    int count = 0;
    Handle<ibv_device*, ibv_free_device_list> list(ibv_get_device_list(&count));
    if (!list) check(errno ? errno : EIO, "ibv_get_device_list");
    int error = 0;
    for (int i = 0; i < count; ++i) {
      auto* nic = list.get()[i];
      if (!mlx5dv_is_supported(nic)) continue;
      ctx.reset(ibv_open_device(nic));
      if (!ctx) {
        error = errno ? errno : EIO;
        continue;
      }
      ibv_device_attr attr{};
      int rc = ibv_query_device(ctx.get(), &attr);
      if (rc) {
        error = rc;
        continue;
      }
      for (unsigned p = 1; p <= attr.phys_port_cnt; ++p) {
        ibv_port_attr port{};
        rc = ibv_query_port(ctx.get(), p, &port);
        if (rc) {
          error = rc;
          continue;
        }
        if (port.state != IBV_PORT_ACTIVE || port.link_layer != IBV_LINK_LAYER_ETHERNET) continue;
        for (int g = 0; g < port.gid_tbl_len && g <= UINT8_MAX; ++g) {
          rc = ibv_query_gid_ex(ctx.get(), p, g, &gid, 0);
          if (rc) {
            if (rc != ENODATA) error = rc;
            continue;
          }
          in6_addr addr{};
          std::memcpy(&addr, gid.gid.raw, sizeof(addr));
          if (gid.gid_type == IBV_GID_TYPE_ROCE_V2 && IN6_IS_ADDR_V4MAPPED(&addr) &&
              !std::memcmp(gid.gid.raw + 12, &ip, 4)) {
            mtu = 128u << port.active_mtu;
            return;
          }
        }
      }
    }
    check(error, "opening or querying mlx5 device");
    throw std::runtime_error("no matching active mlx5 RoCEv2 IPv4 GID");
  }

  bool try_device() {
    int id;
    check_cuda(cudaGetDevice(&id));
    auto attr = [id](cudaDeviceAttr name) {
      int value;
      check_cuda(cudaDeviceGetAttribute(&value, name, id));
      return value;
    };
    if (attr(cudaDevAttrIntegrated) || !attr(cudaDevAttrGPUDirectRDMASupported)) {
      detail = "integrated GPU or no CUDA RDMA support";
      return false;
    }
    const auto order = attr(cudaDevAttrGPUDirectRDMAWritesOrdering);
    if (order < cudaGPUDirectRDMAWritesOrderingOwner &&
        !(attr(cudaDevAttrGPUDirectRDMAFlushWritesOptions) & cudaFlushGPUDirectRDMAWritesOptionHost)) {
      detail = "no RDMA ordering or host flush";
      return false;
    }
    char bus[32]{};
    check_cuda(cudaDeviceGetPCIBusId(bus, sizeof(bus), id));
    for (char& c : bus) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const auto gpu = pci_root(std::filesystem::path("/sys/bus/pci/devices") / bus);
    const auto nic = std::filesystem::path("/sys/class/infiniband") /
                     ibv_get_device_name(ctx->device) / "device";
    if (gpu.empty() || pci_root(nic) != gpu) {
      detail = "no verified common PCI root";
      return false;
    }

    void* ptr = nullptr;
    auto status = cudaMalloc(&ptr, ring_bytes);
    if (status == cudaErrorMemoryAllocation) {
      cudaGetLastError();
      detail = "device allocation unavailable";
      return false;
    }
    check_cuda(status);
    direct.reset(static_cast<uint8_t*>(ptr));
    base = reinterpret_cast<uintptr_t>(ptr);
    unsigned enabled = 1;
    if (cuPointerSetAttribute(&enabled, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, base) != CUDA_SUCCESS) {
      detail = "no synchronous CUDA memory operations";
      return false;
    }
    mr.reset(ibv_reg_mr(pd.get(), ptr, ring_bytes, IBV_ACCESS_LOCAL_WRITE));
    if (mr) {
      detail = "ibv_reg_mr";
    } else {
      // Use a single mapping for the entire ring, with its VA as IOVA.
      const int reg_error = errno;
      const auto page = sysconf(_SC_PAGESIZE);
      int fd = -1;
      if (page > 0 && !(base % page) && !(ring_bytes % page) &&
          cuMemGetHandleForAddressRange(&fd, base, ring_bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                        0) == CUDA_SUCCESS) {
        mr.reset(ibv_reg_dmabuf_mr(pd.get(), 0, ring_bytes, base, fd, IBV_ACCESS_LOCAL_WRITE));
        close(fd);
      }
      if (!mr) {
        detail = "ibv_reg_mr errno=" + std::to_string(reg_error) + ", DMA-BUF unavailable";
        return false;
      }
      detail = "ibv_reg_dmabuf_mr";
    }
    device = direct.get();
    mode = "gpudirect-device";
    flush = order < cudaGPUDirectRDMAWritesOrderingOwner;
    detail += flush ? ", host flush" : ", native ordering";
    return true;
  }

  void post(unsigned first, unsigned count) {
    ibv_sge sge[batch_size];
    ibv_recv_wr wr[batch_size], *bad = nullptr;
    for (unsigned i = 0; i < count; ++i) {
      const unsigned at = (first + i) % ring_size;
      sge[i] = {base + at * slot_bytes, slot_bytes, mr->lkey};
      wr[i] = {at, i + 1 < count ? &wr[i + 1] : nullptr, &sge[i], 1};
    }
    check(ibv_post_recv(qp.get(), wr, &bad), "ibv_post_recv");
  }

 public:
  Ud(const std::string& local, bool gpu_rx) {
    open(local);
    pd.reset(ibv_alloc_pd(ctx.get()));
    if (!pd) check(errno ? errno : EIO, "ibv_alloc_pd");
    if (gpu_rx) {
      if (!try_device()) {
        direct.reset();
        map_host();
        base = reinterpret_cast<uintptr_t>(mapped);
        mr.reset(ibv_reg_mr(pd.get(), mapped, ring_bytes, IBV_ACCESS_LOCAL_WRITE));
        if (!mr) check(errno ? errno : EIO, "ibv_reg_mr RX");
      }
      device += grh;
    } else {
      mr.reset(ibv_reg_mr(pd.get(), staging, sizeof(staging), 0));
      if (!mr) check(errno ? errno : EIO, "ibv_reg_mr TX");
    }
    const unsigned depth = gpu_rx ? ring_size : 1;
    rx.reset(ibv_create_cq(ctx.get(), depth, nullptr, nullptr, 0));
    tx.reset(ibv_create_cq(ctx.get(), batch_size, nullptr, nullptr, 0));
    if (!rx || !tx) throw std::runtime_error("ibv_create_cq failed");

    // Never let the provider copy inline CQE data via the CPU to a device pointer.
    ibv_qp_init_attr_ex init{};
    init.send_cq = tx.get();
    init.recv_cq = rx.get();
    init.qp_type = IBV_QPT_UD;
    init.cap = {batch_size, depth, 1, 1, 0};
    init.comp_mask = IBV_QP_INIT_ATTR_PD;
    init.pd = pd.get();
    mlx5dv_qp_init_attr mlx{};
    mlx.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_QP_CREATE_FLAGS;
    mlx.create_flags = MLX5DV_QP_CREATE_DISABLE_SCATTER_TO_CQE;
    qp.reset(mlx5dv_create_qp(ctx.get(), &init, &mlx));
    if (!qp) check(errno ? errno : EIO, "mlx5dv_create_qp");

    ibv_qp_attr attr{};
    attr.port_num = gid.port_num;
    attr.qkey = qkey;
    attr.qp_state = IBV_QPS_INIT;
    check(ibv_modify_qp(qp.get(), &attr, IBV_QP_STATE | IBV_QP_PORT |
          IBV_QP_PKEY_INDEX | IBV_QP_QKEY), "UD INIT");
    attr.qp_state = IBV_QPS_RTR;
    check(ibv_modify_qp(qp.get(), &attr, IBV_QP_STATE), "UD RTR");
    attr.qp_state = IBV_QPS_RTS;
    check(ibv_modify_qp(qp.get(), &attr, IBV_QP_STATE | IBV_QP_SQ_PSN), "UD RTS");
    if (gpu_rx) {
      static_assert(ring_size % batch_size == 0);
      for (unsigned i = 0; i < ring_size; i += batch_size) post(i, batch_size);
    }
  }

  Address address() const override {
    Address out{};
    const uint32_t fields[] = {htonl(qp->qp_num), htonl(mtu)};
    std::memcpy(out.data(), gid.gid.raw, 16);
    std::memcpy(out.data() + 16, fields, sizeof(fields));
    return out;
  }

  void connect(const Address& peer) override {
    uint32_t fields[2];
    std::memcpy(fields, peer.data() + 16, sizeof(fields));
    peer_qp = ntohl(fields[0]);
    mtu = std::min(mtu, ntohl(fields[1]));
    if (!peer_qp || peer_qp > 0xffffff || !mtu) throw std::invalid_argument("invalid UD peer");
    if (device) return;

    ibv_ah_attr addr{};
    addr.is_global = 1;
    addr.port_num = gid.port_num;
    addr.grh.sgid_index = gid.gid_index;
    addr.grh.hop_limit = 1;
    std::memcpy(addr.grh.dgid.raw, peer.data(), 16);
    ah.reset(ibv_create_ah(pd.get(), &addr));
    if (!ah) check(errno ? errno : EIO, "ibv_create_ah");
  }

  unsigned poll(uint32_t* lengths, unsigned limit) override {
    const auto count = available(limit);
    if (!count) return 0;
    ibv_wc wc[batch_size];
    const int n = completions(rx.get(), count, wc);
    for (int i = 0; i < n; ++i) {
      if (wc[i].wr_id != head + i || wc[i].src_qp != peer_qp ||
          wc[i].byte_len < grh || wc[i].byte_len > grh + max_payload || wc[i].byte_len > mtu) {
        throw std::runtime_error("unexpected UD receive completion");
      }
      lengths[i] = wc[i].byte_len - grh;
    }
    if (n && flush) {
      check_cuda(cudaDeviceFlushGPUDirectRDMAWrites(cudaFlushGPUDirectRDMAWritesTargetCurrentDevice,
                                                   cudaFlushGPUDirectRDMAWritesToOwner));
    }
    return claim(n);
  }

  void release(unsigned count) override {
    unsigned first = (head + ring_size - held) % ring_size;
    Transport::release(count);
    while (count) {
      const auto n = std::min(count, batch_size);
      post(first, n);
      first += n;
      count -= n;
    }
  }

  void send(const uint8_t* payloads, unsigned count, unsigned bytes) override {
    if (!count) return;
    if (!ah || count > batch_size || bytes > max_payload || bytes + grh > mtu) {
      throw std::invalid_argument("invalid UD send or datagram exceeds MTU");
    }
    ibv_sge sge[batch_size];
    ibv_send_wr wr[batch_size], *bad = nullptr;
    for (unsigned i = 0; i < count; ++i) {
      const auto offset = i * slot_bytes;
      std::memcpy(staging + offset, payloads + i * bytes, bytes);
      sge[i] = {reinterpret_cast<uintptr_t>(staging + offset), bytes, mr->lkey};
      wr[i] = {};
      wr[i].sg_list = &sge[i];
      wr[i].num_sge = 1;
      wr[i].opcode = IBV_WR_SEND;
      wr[i].wr.ud = {ah.get(), peer_qp, qkey};
      wr[i].next = i + 1 < count ? &wr[i + 1] : nullptr;
    }
    // The final completion retires the entire ordered send batch.
    wr[count - 1].send_flags = IBV_SEND_SIGNALED;
    check(ibv_post_send(qp.get(), wr, &bad), "ibv_post_send");
    ibv_wc wc;
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(500);
    while (!completions(tx.get(), 1, &wc)) {
      if (Clock::now() >= deadline) throw std::runtime_error("UD TX timeout");
    }
  }
};

}  // namespace

std::unique_ptr<Transport> verbs(const std::string& local, bool gpu_rx) {
  return std::make_unique<Ud>(local, gpu_rx);
}

}  // namespace wire
