// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Direct Gaudi 2 Scale-Up RoCEv2 NIC & Collective Transport.
//
// Apache-2.0 C++20 runtime wrapper supporting:
//   1. Direct userspace Gaudi 2 internal scale-up RoCEv2 RDMA via Intel's BSD/MIT
//      `libhbl.so.1` + `libibverbshl.so.1` (`hbldv_*` / `hlibv_*`) dynamically loaded
//      through `dlopen`/`dlsym` (zero compile-time coupling to closed headers, zero
//      PyTorch, zero Synapse runtime, zero MR/DMABUF registration because `hbldv_open_device`
//      shares the compute `core_fd` PMMU address space directly).
//   2. Direct-SCAL `network_edma_0` (`network_garbage_collector_and_reduction`) linear HBM
//      copy and in-flight BF16 reduction packet builder & runner (`libscal.so`).
//   3. Optional `libhcl.so` HCCL C ABI availability probing.
//   4. Automatic fail-closed fallback to NUMA-pinned `FastArShmArena` (with optional
//      `MADV_HUGEPAGE` THP backing) for BF16 AllReduce and variable-size All-to-All.
//
// Safety invariant:
//   Enforces `ge::DirectScalCard::is_module_allowed(module_id)` (Node A `4,5,6,7` by default)
//   and strictly masks out any HLS-2 scale-up NIC wired to a disallowed module so live Node B
//   (`0,1,2,3`) can never be touched or sent frames.

#pragma once

#include "banz/contracts.hpp"
#include "banz/device_plumbing.hpp"
#include "banz/fast_ar_shm.hpp"
#include "banz/hw_direct_scal.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace banz {

// ============================================================================
// Constants & Enums
// ============================================================================

inline constexpr uint32_t kG2MaxNics            = 24u;
inline constexpr uint32_t kG2ScaleUpNicsCount   = 21u;
inline constexpr uint32_t kG2LinksPerPeer       = 3u;
inline constexpr uint32_t kG2ScaleUpLinkGbps    = 100u;
inline constexpr uint64_t kG2DefaultScaleUpMask = 0x3FFEFFULL; // bits 0..7, 9..21 (21 active)
inline constexpr uint32_t kG2InvalidNic         = 0xFFu;
inline constexpr uint32_t kG2DefaultWqDepth     = 256u;
inline constexpr uint32_t kG2DefaultCqDepth     = 256u;
inline constexpr uint32_t kG2IbMtu4096          = 5u; // IBV_MTU_4096
inline constexpr uint32_t kG2IbMtu8192          = 6u; // HBL_IB_MTU_8192
inline constexpr uint32_t kG2DbFifoExtraGuard   = 1u; // Gaudi 2 HW CI lag by 1 entry
inline constexpr uint32_t kG2RdmaStripeAlignBytes = 128u; // HBM2E/NIC multi-link stripe alignment
inline constexpr size_t   kG2DetShardAlignElems   = 128u; // 128 BF16 = 256B TPC vector line
inline constexpr size_t   kG2DefaultScatterGatherMinBytes = 512u * 1024u; // RS+AG prefill threshold
inline constexpr size_t   kG2MinScatterGatherBytes = 16u * 1024u; // Reject unsafe tiny overrides
inline constexpr uint32_t kG2InvalidDetSlot       = 0xFFu;
inline constexpr uint32_t kG2DefaultTpcCores      = 24u;  // Gaudi 2 active TPC count
// Recommended post-validation `roce_min_bytes` thresholds (vs legacy 524288 B unordered HW-ADD gate):
//   - TP2: 4 KiB (2-rank addition is symmetric; 7.35 us vs 17.11 us FastArShm)
//   - TP4 w/ zero-self-copy `banz_roce_reduce_bf16.o`: 8 KiB (10.98 us wire + ~4 us TPC vs 29.3 us GLM B=1 SHM)
//   - TP4 w/ contiguous-slot self-copy (`mhc_collapse_bf16.o` / `qwen4_hc_ops_bf16.o` mode 6): 16 KiB
inline constexpr uint32_t kG2RecommendedDetRoceMinBytesTp2         = 4096u;
inline constexpr uint32_t kG2RecommendedDetRoceMinBytesTp4         = 8192u;
inline constexpr uint32_t kG2RecommendedDetRoceMinBytesSelfCopyTp4 = 16384u;

// Deterministic RDMA responder CQE phase-byte codes (`(tag >> 8) & 0xFF`).
// Per Intel MIT `hl-thunk-open/tests/gaudi2/hlthunk_tests_gaudi2.c:2098-2104` and `nic_v1_1.h`,
// Gaudi 2 `nic_cqe_raw` delivers `data[1] = wqe_index` on requester CQEs (`is_req == 1`) and
// `data[2] = tag` (copied from sender `sq_wqe.tag`) on responder CQEs (`is_req == 0`).
// `nic_cqe_raw` carries no inline per-CQE error status bit (transport errors arrive via kernel EQ).
inline constexpr uint8_t kG2DetPhaseDirectMesh    = 0x10u;
inline constexpr uint8_t kG2DetPhaseScatter       = 0x20u;
inline constexpr uint8_t kG2DetPhaseAllGather     = 0x21u;
inline constexpr uint8_t kG2DetPhaseRecDoubleBase = 0x30u; // 0x30 + step (step in 0..2)
inline constexpr uint8_t kG2DetPhaseRingBase      = 0x40u; // 0x40 + s    (s in 0..6)
inline constexpr uint8_t kG2DetPhaseEpAllToAll    = 0x50u; // EP2/EP4/EP8 variable-size RoCE All-to-All

constexpr uint32_t g2_encode_det_cqe_tag(uint8_t seq7,
                                         uint8_t src_rank,
                                         uint8_t phase_byte,
                                         uint8_t link_idx) noexcept {
    return (static_cast<uint32_t>(seq7 & 0x7Fu) << 24)
         | (static_cast<uint32_t>(src_rank) << 16)
         | (static_cast<uint32_t>(phase_byte) << 8)
         | static_cast<uint32_t>(link_idx);
}

// Validation spec for `DirectRoceCard::poll_cq_spin_checked`.
struct G2NicCqeCheckSpec {
    uint32_t expected_req_cqes = 0u;
    uint32_t expected_res_cqes = 0u;
    bool     check_qpn         = false;
    uint32_t expected_qpn      = 0u;
    bool     check_res_tag     = false; // Validated strictly on responder CQEs (`!is_req()`)
    uint32_t expected_res_tag  = 0u;
    uint32_t res_tag_mask      = 0x7FFFFFFFu;
};

// Deterministic fixed-order RDMA staging algorithm for bit-exact multi-rank BF16 AllReduce.
// Every algorithm delivers unmodified peer BF16 payloads into dedicated per-sender staging
// slots `rx_slot[src_rank]` using plain RDMA WRITE (`reduction_cfg == 0`, zero unordered
// in-flight HW BF16 ADD collisions), then reduces in canonical rank order
// `(((slot[0] + slot[1]) + ...) + slot[W-1])` in FP32 RNE -> BF16.
enum class DeterministicArAlgorithm : uint8_t {
    Auto                    = 0u, // W<=2: DirectFullMesh; W>=3: DirectFullMesh < thresh, FullMeshScatterGather >= thresh
    DirectFullMesh          = 1u, // 1-hop all-to-all plain RDMA WRITE -> full-tensor canonical reduce (lowest decode latency)
    FullMeshScatterGather   = 2u, // 1-hop RS staging -> own-shard canonical reduce -> 1-hop AG WRITE (2x BW TP4, 4x BW TP8)
    RecursiveDoublingStaged = 3u, // log2(W)-hop power-of-2 staged butterfly allgather -> canonical reduce (ablation)
    RingStagedAllGather     = 4u, // (W-1)-hop staged ring allgather -> canonical reduce (partial-mesh/ring ablation)
};

const char* deterministic_ar_algo_name(DeterministicArAlgorithm algo) noexcept;

// On-card Gaudi 2 TPC kernel ABI selector for deterministic fixed-order FP32 RNE reduction.
// Hard exclusions: never dispatches `network_edma_0` (`dynamic_edma_wd_ctxt`) or Compute QMAN
// `MSG_LONG` -> NIC doorbell (`kQmanDoorbellSiliconValidated=false`).
enum class RoceReduceKernelKind : uint8_t {
    BanzRoceReduceBf16 = 0u, // Optimal zero-self-copy W-input canonical FP32 RNE kernel (spec for KERN lane)
    MhcCollapseBf16    = 1u, // Existing kernels/src/mhc_collapse_bf16.c (W==4, numel%128==0, 1.0f pre_t, self-copy)
    Qwen4HcOpsMode6    = 2u, // Existing kernels/src/qwen4_hc_ops_bf16.c mode 6 (W=2..8, odd numel ok, 1.0f w, self-copy)
    NativeRankSum4     = 3u, // native_tpc::compile_rank_sum, four inputs then output
    NativeRankSum8     = 4u, // eight inputs then output
    NativeRankSum4Residual = 5u, // four inputs, residual, output
    NativeRankSum8Residual = 6u, // eight inputs, residual, output
};

const char* roce_reduce_kernel_name(RoceReduceKernelKind kind) noexcept;

enum class RoceBackendKind : uint8_t {
    BypassSingleRank  = 0u,
    DirectHblRoce     = 1u,
    HclLibrary        = 2u,
    FastArShmFallback = 3u,
};

const char* roce_backend_name(RoceBackendKind kind) noexcept;

// Gaudi 2 NIC in-flight HBM write reduction data types (MIT gaudi2_nic.h).
enum class G2NicReductionDt : uint8_t {
    kInt8         = 0x0u,
    kInt16        = 0x1u,
    kInt32        = 0x2u,
    kUint8        = 0x3u,
    kUint16       = 0x4u,
    kUint32       = 0x5u,
    kBf16         = 0x6u,
    kFp32         = 0x7u,
    kFp16         = 0x8u,
    kUpscaleFp16  = 0xCu,
    kUpscaleBf16  = 0xDu,
};

enum class G2NicReductionOp : uint8_t {
    kAdd = 0x0u,
    kSub = 0x1u,
    kMin = 0x2u,
    kMax = 0x3u,
};

enum class G2NicCmplMode : uint8_t {
    kNone  = 0u,
    kSob   = 1u,
    kCqUsr = 2u,
};

enum class G2NicWqeOpcode : uint8_t {
    kNop         = 0u,
    kSend        = 1u,
    kLinear      = 2u,
    kStride      = 3u,
    kMultiStride = 4u,
    kWrRdv       = 5u,
    kRdRdv       = 6u,
    kQosUpdate   = 7u,
};

// Encode 13-bit `G2NicSqWqe::reduction_opcode` field (`bit 0` = enable).
constexpr uint16_t g2_encode_nic_reduction(G2NicReductionDt dt,
                                           G2NicReductionOp op,
                                           uint8_t rounding = 0u) noexcept {
    return static_cast<uint16_t>(
        1u |
        ((static_cast<uint32_t>(dt) & 0xFu) << 1) |
        ((static_cast<uint32_t>(op) & 0x3u) << 5) |
        ((static_cast<uint32_t>(rounding) & 0x3u) << 7));
}

// ============================================================================
// HLS-2 8-Card Full-Mesh Scale-Up Topology (3 x 100 Gbps per peer)
// ============================================================================

struct Hls2NicLink {
    uint8_t local_module  = 0xFFu;
    uint8_t local_nic     = 0xFFu;
    uint8_t remote_module = 0xFFu;
    uint8_t remote_nic    = 0xFFu;
    uint8_t sub_nic_idx   = 0xFFu;

    bool valid() const noexcept {
        return local_module < 8u && remote_module < 8u &&
               local_nic < kG2MaxNics && remote_nic < kG2MaxNics;
    }
};

// Returns the remote module_id wired to `(local_module, local_nic)`, or 0xFF if
// scale-out (NICs 8, 22, 23) or invalid input.
uint8_t hls2_peer_module_for_nic(uint32_t local_module, uint32_t local_nic) noexcept;

// Returns the 3 direct scale-up links between `local_module` and `remote_module`.
std::array<Hls2NicLink, kG2LinksPerPeer> hls2_scaleup_links(
    uint32_t local_module,
    uint32_t remote_module) noexcept;

// Returns the bitmask of 0-based hardware NICs on `local_module` connected ONLY to
// modules present in `peer_modules` (and passing `is_module_allowed`).
uint64_t hls2_safe_nic_mask_for_peers(uint32_t local_module,
                                      const std::vector<uint32_t>& peer_modules,
                                      const char* allowlist_override = nullptr) noexcept;

// ============================================================================
// Packed Gaudi 2 NIC WQE, Doorbell, CQE & Network-EDMA Descriptors
// ============================================================================

#pragma pack(push, 1)

// 32-byte Gaudi 2 NIC Send Work Queue Element (`sq_wqe`, MIT gaudi2_nic.h).
struct G2NicSqWqe {
    uint64_t opcode                 : 5;
    uint64_t trace_event_data       : 1;
    uint64_t trace_event            : 1;
    uint64_t reserved7              : 1;
    uint64_t wqe_index              : 8;
    uint64_t reduction_opcode       : 13;
    uint64_t se                     : 1;
    uint64_t in_line                : 1;
    uint64_t ackreq                 : 1;
    uint64_t size                   : 32;
    uint32_t local_address_lo;
    uint32_t local_address_hi;
    uint32_t remote_address_lo;
    uint32_t remote_address_hi;
    uint32_t tag;
    uint32_t remote_sync_object     : 27;
    uint32_t remote_sync_object_val : 2;
    uint32_t sob_command            : 1;
    uint32_t completion_type        : 2;

    void fill_linear_write(uint32_t wqe_idx,
                           uint64_t local_va,
                           uint64_t remote_va,
                           uint32_t bytes,
                           uint16_t reduction_cfg,
                           G2NicCmplMode cmpl,
                           uint32_t remote_sob_lbw,
                           uint32_t cqe_tag,
                           bool ack_req = true) noexcept;
};
static_assert(sizeof(G2NicSqWqe) == 32, "G2NicSqWqe must be 32 bytes");
static_assert(std::is_standard_layout_v<G2NicSqWqe>, "G2NicSqWqe must be standard-layout");

// 16-byte Gaudi 2 NIC Receive / Requester-Completion WQE (`rq_wqe`, MIT gaudi2_nic.h).
struct G2NicRqWqe {
    uint32_t opcode                : 5;
    uint32_t reserved_5_7          : 3;
    uint32_t wqe_index             : 8;
    uint32_t reserved_16_30        : 15;
    uint32_t sob_command           : 1;
    uint32_t local_sync_object     : 27;
    uint32_t local_sync_object_val : 3;
    uint32_t completion_type       : 2;
    uint32_t size;
    uint32_t tag;

    void fill_linear_cmpl(uint32_t wqe_idx,
                          uint32_t bytes,
                          G2NicCmplMode cmpl,
                          uint32_t local_sob_lbw,
                          uint32_t cqe_tag = 0u) noexcept;
};
static_assert(sizeof(G2NicRqWqe) == 16, "G2NicRqWqe must be 16 bytes");
static_assert(std::is_standard_layout_v<G2NicRqWqe>, "G2NicRqWqe must be standard-layout");

// 8-byte Gaudi 2 User DB FIFO doorbell entry (`hltests_nic_user_db`, MIT hlthunk_nic_tests.h).
struct G2NicUserDb {
    uint32_t wqe_pi   : 22;
    uint32_t reserved : 10;
    uint32_t qpn      : 24;
    uint32_t port     : 8;
};
static_assert(sizeof(G2NicUserDb) == 8, "G2NicUserDb must be 8 bytes");
static_assert(std::is_standard_layout_v<G2NicUserDb>, "G2NicUserDb must be standard-layout");

// 16-byte Gaudi 2 User CQ entry (`nic_cqe_raw`, MIT nic_v1_1.h).
struct G2NicCqeRaw {
    uint32_t data[4];

    bool     is_valid() const noexcept { return ((data[0] >> 31) & 1u) != 0u; }
    bool     is_req()   const noexcept { return ((data[0] >> 24) & 1u) != 0u; }
    uint32_t qpn()      const noexcept { return data[0] & 0x00FFFFFFu; }
    uint32_t wqe_idx()  const noexcept { return data[1]; }
    uint32_t tag()      const noexcept { return data[2]; }
    uint32_t pkt_size() const noexcept { return data[3]; }
    void     clear_valid() noexcept    { data[0] &= ~(1u << 31); }
};
static_assert(sizeof(G2NicCqeRaw) == 16, "G2NicCqeRaw must be 16 bytes");

#pragma pack(pop)

#pragma pack(push, 4)

// Gaudi 2 `network_garbage_collector_and_reduction` ARC scheduler commands
// (Apache-2.0 HCL / MIT `gaudi2_arc_{sched,eng}_packets.h`).
inline constexpr uint32_t kG2GcRedOpNop             = 4u;
inline constexpr uint32_t kG2GcRedOpAllocNicBarrier = 5u;
inline constexpr uint32_t kG2GcRedOpNicEdmaOps      = 6u;
inline constexpr uint32_t kG2ScalEdmaNetGcGroup0    = 2u;
inline constexpr uint32_t kG2NicEdmaCmdLinOpsV3     = 1u;

struct G2SchedCmdAllocNicBarrier {
    uint32_t opcode           : 5; // kG2GcRedOpAllocNicBarrier (5)
    uint32_t comp_group_index : 4;
    uint32_t fence_count      : 4;
    uint32_t required_sobs    : 7;
    uint32_t cmd_size_dwords  : 6;
    uint32_t num_lbw_write    : 5;
    uint32_t reserved         : 1;
};
static_assert(sizeof(G2SchedCmdAllocNicBarrier) == 4, "AllocNicBarrier must be 4 bytes");

struct G2SchedCmdNicEdmaOpsHdr {
    uint32_t opcode            : 5; // kG2GcRedOpNicEdmaOps (6)
    uint32_t engine_group_type : 4; // kG2ScalEdmaNetGcGroup0 (2)
    uint32_t reserved          : 7;
    uint32_t cmd_size          : 16; // bytes incl. this 4B header
};
static_assert(sizeof(G2SchedCmdNicEdmaOpsHdr) == 4, "NicEdmaOpsHdr must be 4 bytes");

struct G2ArcCmdNicEdmaLinOpsV3 {
    uint32_t opcode             : 4;  // kG2NicEdmaCmdLinOpsV3 (1)
    uint32_t sob_address        : 27; // lower 27 bits of 0xF8000000 | sob_address
    uint32_t rsvd0              : 1;

    uint32_t input_datasize     : 2;  // 0=8b, 1=16b, 2=32b
    uint32_t output_datasize    : 2;  // 0=8b, 1=16b, 2=32b
    uint32_t dtype              : 2;  // 0=unsigned, 1=signed, 2=FP16, 3=BF16
    uint32_t context_id         : 7;
    uint32_t rsvd1              : 19;

    uint32_t transfer_size;
    uint32_t dst_addr_lo;
    uint32_t dst_addr_hi;
    uint32_t src_addr_lo;

    uint32_t src_addr_hi        : 24;
    uint32_t reduction_ind      : 1;
    uint32_t reduction_in_place : 1;
    uint32_t reduction_op       : 2;  // 0=ADD, 1=SUB, 2=MIN, 3=MAX
    uint32_t rsvd2              : 4;
};
static_assert(sizeof(G2ArcCmdNicEdmaLinOpsV3) == 28, "ArcCmdNicEdmaLinOpsV3 must be 28 bytes");

#pragma pack(pop)

// ============================================================================
// Read-Only Sysfs & Library Probes
// ============================================================================

struct SysfsIbPortInfo {
    uint32_t    ib_port = 0u; // 1-based IB port number
    std::string state;
    std::string phys_state;
    std::string rate;
    std::string link_layer;
    std::string gid0;
    std::string gid0_type;
    bool        is_active = false;
};

struct SysfsIbDeviceInfo {
    bool        found = false;
    uint32_t    module_id = 0u;
    uint32_t    accel_index = 0u;
    int32_t     numa_node = -1;
    std::string pci_bdf;
    std::string ib_dev_name;    // e.g. hbl_3
    std::string uverbs_dev;     // e.g. /dev/infiniband/uverbs3
    std::string fw_ver;
    uint64_t    ports_mask = 0ULL;
    uint64_t    ext_ports_mask = 0ULL;
    uint32_t    active_port_count = 0u;
    std::vector<SysfsIbPortInfo> ports;
};

SysfsIbDeviceInfo probe_sysfs_ib_device(uint32_t module_id,
                                        const std::string& sysfs_root = "/sys");

struct HblVerbsApiTable {
    void*       handle = nullptr;
    std::string loaded_path;

    // hbldv_* direct provider verbs (libhbl.so.1)
    void* hbldv_is_supported     = nullptr;
    void* hbldv_open_device      = nullptr;
    void* hbldv_query_device     = nullptr;
    void* hbldv_set_port_ex      = nullptr;
    void* hbldv_query_port       = nullptr;
    void* hbldv_create_cq        = nullptr;
    void* hbldv_query_cq         = nullptr;
    void* hbldv_create_usr_fifo  = nullptr;
    void* hbldv_destroy_usr_fifo = nullptr;
    void* hbldv_modify_qp        = nullptr;
    void* hbldv_query_qp         = nullptr;
    void* hbldv_reserve_coll_qps = nullptr;

    // hlibv_* rdma-core verbs (libibverbshl.so.1 pulled via libhbl.so.1)
    void* hlibv_get_device_list  = nullptr;
    void* hlibv_free_device_list = nullptr;
    void* hlibv_get_device_name  = nullptr;
    void* hlibv_close_device     = nullptr;
    void* hlibv_alloc_pd         = nullptr;
    void* hlibv_dealloc_pd       = nullptr;
    void* hlibv_destroy_cq       = nullptr;
    void* hlibv_create_qp        = nullptr;
    void* hlibv_query_qp         = nullptr;
    void* hlibv_destroy_qp       = nullptr;
    void* hlibv_query_port       = nullptr;
    void* hlibv_query_gid        = nullptr;

    // Optional probes (expected -EOPNOTSUPP on hbl because core_fd shares PMMU)
    void* hlibv_reg_mr           = nullptr;
    void* hlibv_reg_dmabuf_mr    = nullptr;

    uint32_t resolved_count = 0u;
    static constexpr uint32_t kRequiredSymbols = 24u;
    bool all_resolved() const noexcept { return resolved_count == kRequiredSymbols; }
};

bool load_hbl_verbs_api(HblVerbsApiTable& out, std::string* err_msg = nullptr);
void unload_hbl_verbs_api(HblVerbsApiTable& tbl) noexcept;

struct ScalNicApiTable {
    void* handle = nullptr;
    void* scal_nics_db_fifos_init_and_allocV2 = nullptr;
    void* scal_get_nics_db_fifos_params       = nullptr;
    void* scal_get_so_monitor_handle_by_name  = nullptr;
    void* scal_monitor_pool_get_info          = nullptr;
    void* scal_get_cluster_handle_by_name     = nullptr;
    void* scal_cluster_get_info               = nullptr;
    void* scal_get_stream_handle_by_name      = nullptr;
    void* scal_stream_set_commands_buffer     = nullptr;
    void* scal_stream_get_info                = nullptr;
    void* scal_stream_submit                  = nullptr;
    void* scal_get_completion_group_handle_by_name = nullptr;
    void* scal_completion_group_get_infoV3    = nullptr;
    void* scal_completion_group_wait          = nullptr;
    void* scal_get_pool_handle_by_name        = nullptr;
    void* scal_allocate_buffer                = nullptr;
    void* scal_free_buffer                    = nullptr;
    void* scal_buffer_get_info                = nullptr;
    void* scal_get_so_pool_handle_by_name     = nullptr;
    void* scal_so_pool_get_info               = nullptr;
};

bool load_scal_nic_api(ScalNicApiTable& out, std::string* err_msg = nullptr);
void unload_scal_nic_api(ScalNicApiTable& tbl) noexcept;

struct HclLibProbeResult {
    bool        libhcl_loaded = false;
    std::string libhcl_path;
    bool        has_c_hccl_exports = false;      // unmangled hcclAllReduce in libhcl.so
    bool        has_cpp_impl_exports = false;    // _Z18hcclAllReduce_impl... in libhcl.so
    bool        libsynapse_hccl_resolved = false;
    std::string detail;
};

HclLibProbeResult probe_hcl_library();

struct DmabufExportProbeResult {
    bool        symbol_present = false;
    bool        export_succeeded = false;
    int         export_rc = 0;
    int         export_errno = 0;
    bool        ibv_reg_dmabuf_attempted = false;
    int         ibv_reg_dmabuf_errno = 0; // Expected EOPNOTSUPP on hbl
    std::string detail;
};

DmabufExportProbeResult probe_hbm_dmabuf_export(ge::DirectScalCard& card,
                                                void* ibv_pd_opt = nullptr,
                                                const HblVerbsApiTable* api_opt = nullptr,
                                                uint64_t bytes = 65536ULL);

// ============================================================================
// Direct `libhbl.so.1` Userspace RoCEv2 Card & QP Handle
// ============================================================================

struct DirectRoceQpInfo {
    uint32_t module_id = 0u;
    uint32_t hw_nic    = 0u;
    uint32_t ib_port   = 0u;
    uint32_t qp_num    = 0u;
    uint32_t wq_depth  = 0u;
    uint8_t  gid0[16]  = {};
    uint64_t hbm_va    = 0ULL;
    uint32_t sob_lbw   = 0u;
};

struct DirectRocePortState {
    bool     ready = false;
    uint32_t hw_nic = 0u;
    uint32_t ib_port = 0u;
    uint32_t max_qps = 0u;
    uint32_t wq_depth = 0u;

    void*    cq_handle = nullptr;
    void*    cq_mem_cpu = nullptr;
    void*    cq_pi_cpu = nullptr;
    void*    cq_regs_cpu = nullptr;
    uint32_t cq_regs_offset = 0u;
    uint32_t cq_size = 0u;
    uint32_t cq_num = 0u;
    uint32_t cq_ci = 0u;

    void*    usr_fifo_handle = nullptr;
    void*    fifo_ci_cpu = nullptr;
    void*    fifo_regs_cpu = nullptr;
    uint32_t fifo_regs_offset = 0u;
    uint32_t fifo_num = 0u;
    uint32_t fifo_size = 0u;
    uint32_t fifo_bp_thresh = 0u;
    uint32_t fifo_pi = 0u;
};

struct DirectRoceQpState {
    void*    ibqp = nullptr;
    void*    swq_cpu = nullptr;
    void*    rwq_cpu = nullptr;
    uint32_t hw_nic = 0u;
    uint32_t ib_port = 0u;
    uint32_t qp_num = 0u;
    uint32_t remote_qpn = 0u;
    uint32_t wq_depth = 0u;
    uint32_t pi = 0u;
    bool     connected = false;
    bool     loopback_enabled = false;
    uint8_t  local_gid0[16] = {};
};

struct DirectRoceDeviceCaps {
    uint64_t caps = 0ULL;
    uint8_t  num_ports = 0u;
    uint64_t ext_ports_mask = 0ULL;
    uint64_t hw_ports_mask = 0ULL;
};

class DirectRoceCard {
public:
    DirectRoceCard();
    ~DirectRoceCard();

    DirectRoceCard(const DirectRoceCard&) = delete;
    DirectRoceCard& operator=(const DirectRoceCard&) = delete;

    // Opens `hbl_<accel_idx>` bound to `card.fd()` via `hbldv_open_device`.
    // `allowed_hw_nic_mask`: bitmask of 0-based hardware NICs permitted to be configured
    // (0 means all discovered internal scale-up ports that connect to allowed modules only).
    bool open(ge::DirectScalCard& card,
              uint64_t allowed_hw_nic_mask = 0ULL,
              std::string* err_msg = nullptr);

    // MUST be called before `DirectScalCard::close()`.
    void close() noexcept;

    bool is_open() const noexcept { return (ibctx_ != nullptr && ibpd_ != nullptr) || synthetic_open_; }
    uint32_t module_id() const noexcept { return module_id_; }
    uint32_t accel_index() const noexcept { return accel_index_; }
    const std::string& ib_dev_name() const noexcept { return ib_dev_name_; }
    const DirectRoceDeviceCaps& device_caps() const noexcept { return dev_caps_; }
    uint64_t allowed_hw_nic_mask() const noexcept { return allowed_hw_nic_mask_; }
    void* ib_context() const noexcept { return ibctx_; }
    void* ib_pd() const noexcept { return ibpd_; }
    const HblVerbsApiTable& verbs_api() const noexcept { return api_; }

    int32_t hw_nic_to_ib_port(uint32_t hw_nic) const noexcept;
    int32_t ib_port_to_hw_nic(uint32_t ib_port) const noexcept;
    bool    is_port_active(uint32_t hw_nic, uint32_t* out_active_mtu = nullptr) const noexcept;
    bool    query_port_caps(uint32_t hw_nic,
                            uint32_t* out_max_qps,
                            uint32_t* out_max_cqs,
                            uint32_t* out_max_usr_fifos,
                            uint8_t* out_advanced = nullptr) const noexcept;

    // Configures one hardware scale-up port (HBLDV_MEM_HOST 32B SWQE + CQ + USER_FIFO).
    bool setup_port(uint32_t hw_nic,
                    uint32_t max_qps = 8u,
                    uint32_t wq_depth = kG2DefaultWqDepth,
                    uint32_t num_cqes = kG2DefaultCqDepth,
                    std::string* err_msg = nullptr);

    // Creates an RC WRITE QP on a configured port and transitions RESET -> INIT.
    // Returns QP index in internal table, or -1 on error.
    int create_write_qp(uint32_t hw_nic,
                        DirectRoceQpInfo* out_info = nullptr,
                        bool enable_loopback_cap = false,
                        std::string* err_msg = nullptr);

    // Transitions QP INIT -> RTR -> RTS.
    bool connect_qp(int qp_idx,
                    uint32_t remote_qpn,
                    const uint8_t remote_gid[16],
                    uint32_t path_mtu = kG2IbMtu4096,
                    bool enable_loopback_cap = false,
                    int* out_errno = nullptr,
                    std::string* err_msg = nullptr);

    // Writes 32B linear RDMA WRITE `sq_wqe` + 16B `rq_wqe` into host-mapped WQ ring.
    // Does not ring the MMIO doorbell until `ring_doorbell(qp_idx)` (allowing batching).
    bool post_rdma_write(int qp_idx,
                         uint64_t local_hbm_va,
                         uint64_t remote_hbm_va,
                         uint32_t bytes,
                         uint16_t reduction_cfg = 0u,
                         G2NicCmplMode cmpl = G2NicCmplMode::kCqUsr,
                         uint32_t local_sob_lbw = 0u,
                         uint32_t remote_sob_lbw = 0u,
                         uint32_t cqe_tag = 0u,
                         bool ack_req = true,
                         std::string* err_msg = nullptr);

    // Flushes memory barrier and pushes 8B `G2NicUserDb` entry into port's UMR FIFO.
    bool ring_doorbell(int qp_idx,
                       double timeout_ms = 2000.0,
                       std::string* err_msg = nullptr);

    // Issues ONE release fence + `_mm_sfence()` covering all prior `post_rdma_write()` calls,
    // then bursts 8B `G2NicUserDb` writes across `count` QPs with per-port FIFO credit checks
    // and lazy clock sampling. Preserves strict `dw0` then `dw1` ordering on every port.
    bool ring_doorbell_batch(const int* qp_indices,
                             size_t count,
                             double timeout_ms = 2000.0,
                             std::string* err_msg = nullptr);

    // Spins on port's user CQ until `expected_cqes` are harvested or `timeout_ms` expires.
    bool poll_cq_spin(uint32_t hw_nic,
                      uint32_t expected_cqes,
                      double timeout_ms,
                      uint32_t* out_req_cqes = nullptr,
                      uint32_t* out_res_cqes = nullptr,
                      std::string* err_msg = nullptr);

    // Round-robin non-head-of-line-blocking spin across `count` distinct `hw_nics`.
    // Batches `*ci_reg` BAR MMIO flushes per port (with release fence) and flushes all
    // dirty ports on every exit path (success or timeout/error).
    bool poll_cq_batch_spin(const uint32_t* hw_nics,
                            const uint32_t* expected_cqes,
                            size_t count,
                            double timeout_ms,
                            std::string* err_msg = nullptr);

    // Checked CQ poll enforcing exact `expected_req_cqes` / `expected_res_cqes` split,
    // optional `qpn` check on both req/res CQEs, and optional `tag` (incl. phase byte
    // `(tag >> 8) & 0xFF`) check strictly on responder CQEs (`!is_req()`).
    // Always clears valid bit, advances `cq_ci`, and flushes `*ci_reg` before returning.
    bool poll_cq_spin_checked(uint32_t hw_nic,
                              const G2NicCqeCheckSpec& spec,
                              double timeout_ms,
                              uint32_t* out_req_cqes = nullptr,
                              uint32_t* out_res_cqes = nullptr,
                              std::string* err_msg = nullptr);

    // Round-robin non-head-of-line-blocking checked CQ poll across `count` distinct ports.
    bool poll_cq_batch_spin_checked(const uint32_t* hw_nics,
                                    const G2NicCqeCheckSpec* specs,
                                    size_t count,
                                    double timeout_ms,
                                    std::string* err_msg = nullptr);

    // Non-blocking drain of all currently valid CQEs on `hw_nic` (returns count drained).
    uint32_t drain_cq_nonblocking(uint32_t hw_nic) noexcept;

    // CPU-only unit-test synthetic port/QP ring support (NEVER used on live silicon!).
    using SyntheticDoorbellFn = std::function<void(uint32_t module_id,
                                                   uint32_t hw_nic,
                                                   const DirectRoceQpState& qp,
                                                   const G2NicSqWqe& wqe)>;
    bool init_synthetic_port_qp_for_test(uint32_t module_id,
                                         uint32_t hw_nic,
                                         uint32_t wq_depth,
                                         uint32_t cq_entries,
                                         uint32_t qp_num,
                                         uint32_t remote_qpn,
                                         SyntheticDoorbellFn on_db,
                                         int* out_qp_idx,
                                         std::string* err_msg = nullptr);
    bool push_synthetic_cqe_for_test(uint32_t hw_nic, const G2NicCqeRaw& cqe) noexcept;

    const DirectRocePortState* port_state(uint32_t hw_nic) const noexcept;
    const DirectRoceQpState*   qp_state(int qp_idx) const noexcept;

    // Query `scal_nics_db_fifos_init_and_allocV2(scal, nullptr, nullptr, &count)` read-only.
    static bool query_scal_db_fifo_count(ge::DirectScalCard& card,
                                         uint32_t& out_count,
                                         std::string* err_msg = nullptr);

private:
    struct SyntheticPortStorage;
    HblVerbsApiTable     api_{};
    uint32_t             module_id_ = 0u;
    uint32_t             accel_index_ = 0u;
    std::string          ib_dev_name_;
    uint64_t             allowed_hw_nic_mask_ = 0ULL;
    DirectRoceDeviceCaps dev_caps_{};
    void*                ibctx_ = nullptr;
    void*                ibpd_ = nullptr;
    bool                 synthetic_open_ = false;
    SyntheticDoorbellFn  on_synthetic_db_{};
    std::array<std::unique_ptr<SyntheticPortStorage>, kG2MaxNics> synth_ports_{};

    std::array<int32_t, kG2MaxNics>      nic2port_{};
    std::array<int32_t, kG2MaxNics + 1u> port2nic_{};
    std::array<DirectRocePortState, kG2MaxNics> ports_{};
    std::vector<DirectRoceQpState>       qps_;
};

// ============================================================================
// Direct-SCAL `network_edma_0` Single-Card Runner (HBM Copy + BF16 Reduction)
// ============================================================================

struct NetworkEdmaProbeResult {
    bool        cluster_edma0_found = false;
    uint32_t    cluster_edma0_engines = 0u;
    uint32_t    cluster_edma0_completions = 0u;
    bool        cluster_edma1_found = false;
    uint32_t    cluster_edma1_engines = 0u;
    bool        cluster_scaleup_send_found = false;
    uint32_t    cluster_scaleup_send_engines = 0u;
    bool        cluster_scaleup_recv_found = false;
    uint32_t    cluster_scaleup_recv_engines = 0u;
    bool        stream_opened = false;
    std::string opened_stream_name;
    std::string opened_cg_name;
    bool        monitor_pool_found = false;
    uint32_t    monitor_pool_base = 0u;
    uint32_t    monitor_pool_size = 0u;
    uint32_t    scal_db_fifo_count = 0u;
    std::string detail;
};

class NetworkEdmaRunner {
public:
    NetworkEdmaRunner() = default;
    ~NetworkEdmaRunner();

    NetworkEdmaRunner(const NetworkEdmaRunner&) = delete;
    NetworkEdmaRunner& operator=(const NetworkEdmaRunner&) = delete;

    bool init(ge::DirectScalCard& card,
              NetworkEdmaProbeResult* out_probe = nullptr,
              std::string* err_msg = nullptr);
    void close() noexcept;
    bool ready() const noexcept { return stream_ != nullptr && cg_ != nullptr; }

    // Synchronous linear HBM -> HBM copy (or in-flight BF16 ADD when `bf16_add == true`).
    bool copy_or_add_sync(uint64_t dst_hbm_va,
                          uint64_t src_hbm_va,
                          uint32_t bytes,
                          bool bf16_add,
                          double* out_elapsed_us = nullptr,
                          double timeout_ms = 2000.0,
                          std::string* err_msg = nullptr);

private:
    ScalNicApiTable api_{};
    void*           scal_ = nullptr;
    void*           host_pool_ = nullptr;
    void*           stream_ = nullptr;
    void*           cg_ = nullptr;
    void*           ccb_buf_ = nullptr;
    uint8_t*        ccb_host_ = nullptr;
    uint32_t        ccb_size_ = 65536u;
    uint32_t        ccb_pi_ = 0u;
    uint32_t        sub_align_ = 256u;
    uint32_t        cmd_align_ = 256u;
    uint32_t        cg_index_ = 0u;
    uint32_t        cg_sos_base_ = 0u;
    uint32_t        cg_sos_num_ = 0u;
    uint64_t        cg_sm_base_ = 0ULL;
    uint64_t        cg_target_ = 0ULL;
    uint32_t        edma_completions_ = 1u;
};

// ============================================================================
// NUMA + MADV_HUGEPAGE (THP) Host Buffer & FastArShm Fallback Arena
// ============================================================================

struct ThpHostBuffer {
    void*  ptr = nullptr;
    size_t requested_bytes = 0u;
    size_t mapped_bytes = 0u;
    int    numa_node = -1;
    bool   madv_hugepage_requested = false;
    bool   madv_hugepage_ok = false;
    bool   mlock_ok = false;
    size_t smaps_anon_huge_kb = 0u; // Read back from /proc/self/smaps when available
};

bool alloc_thp_host_buffer(size_t bytes,
                           int numa_node,
                           bool enable_madv_hugepage,
                           ThpHostBuffer& out,
                           std::string* err_msg = nullptr);
void free_thp_host_buffer(ThpHostBuffer& buf) noexcept;

// Queries `/proc/self/smaps` for `AnonHugePages` backing `[addr, addr + len)`.
size_t query_smaps_anon_huge_kb(const void* addr, size_t len) noexcept;

// Cache-line isolated atomic spin barrier for in-process multi-rank collectives.
// Packs `(generation32 << 32) | (aborted_bit << 31) | arrived31` into a single 64-bit
// atomic word (`state_`) so completion (gen+1, arrived=0) and timeout abort (aborted=1,
// rollback arrived) are strictly linearizable (verified):
//   - Either the last rank wins completion CAS -> ALL participants unanimously return true,
//   - Or a timed-out waiter wins abort CAS     -> ALL participants unanimously return false
//     (including a late last rank) until `reset()` is called while threads are quiesced.
class alignas(64) AtomicSpinBarrier {
public:
    explicit AtomicSpinBarrier(uint32_t participants = 1u) noexcept { reset(participants); }

    void reset(uint32_t participants) noexcept {
        constexpr uint32_t kMaxParties = static_cast<uint32_t>(kArrivedMask);
        if (participants == 0u) total_ = 1u;
        else if (participants > kMaxParties) total_ = kMaxParties;
        else total_ = participants;
        state_.store(0ULL, std::memory_order_release);
    }

    void arrive_and_wait() noexcept;
    // Bounded-timeout spin wait; strictly unanimous across all participants in a generation.
    // After a false return, `aborted()` remains true until `reset()` is called once quiesced.
    bool arrive_and_wait_for(double timeout_ms) noexcept;
    // Atomically latches `kAbortedBit` to wake any peer currently waiting in this generation
    // so early failure on one rank never leaves sibling ranks spinning forever.
    void abort() noexcept { state_.fetch_or(kAbortedBit, std::memory_order_acq_rel); }
    uint64_t generation() const noexcept { return state_.load(std::memory_order_acquire) >> kGenShift; }
    bool aborted() const noexcept { return (state_.load(std::memory_order_acquire) & kAbortedBit) != 0ULL; }
    uint32_t arrived_count() const noexcept { return static_cast<uint32_t>(state_.load(std::memory_order_acquire) & kArrivedMask); }

private:
    static constexpr uint32_t kGenShift    = 32u;
    static constexpr uint64_t kAbortedBit  = 1ULL << 31;
    static constexpr uint64_t kArrivedMask = (1ULL << 31) - 1ULL;

    uint32_t                          total_ = 1u;
    alignas(64) std::atomic<uint64_t> state_{0ULL};
};

// Unified NUMA-1 pinned FastArShm arena supporting both BF16 AllReduce and
// variable-size multi-rank All-to-All byte exchange (for EP2/EP4/EP8).
class FastArShmArena {
public:
    FastArShmArena() = default;
    ~FastArShmArena();

    FastArShmArena(const FastArShmArena&) = delete;
    FastArShmArena& operator=(const FastArShmArena&) = delete;

    bool init(uint32_t world_size,
              size_t slot_bytes_per_rank,
              int numa_node = 1,
              bool enable_madv_hugepage = true,
              std::string* err_msg = nullptr);
    void destroy() noexcept;

    bool map_card(uint32_t rank, ge::DirectScalCard& card, std::string* err_msg = nullptr);
    void unmap_card(uint32_t rank, ge::DirectScalCard& card) noexcept;

    bool     ready() const noexcept { return buf_.ptr != nullptr && world_size_ >= 1u; }
    uint32_t world_size() const noexcept { return world_size_; }
    size_t   slot_bytes() const noexcept { return slot_bytes_; }
    const ThpHostBuffer& host_buffer() const noexcept { return buf_; }

    uint8_t*  rank_in_ptr(uint32_t rank) noexcept;
    const uint8_t* rank_in_ptr(uint32_t rank) const noexcept;
    uint8_t*  out_ptr() noexcept;
    const uint8_t* out_ptr() const noexcept;
    uint64_t  rank_in_dev_va(uint32_t mapped_rank, uint32_t slot_rank) const noexcept;
    uint64_t  out_dev_va(uint32_t mapped_rank) const noexcept;

    AtomicSpinBarrier& barrier() noexcept { return barrier_; }

    // Canonical bit-exact BF16 AllReduce across `world_size_` in-memory slots (host slice).
    bool allreduce_host_bf16_rank(uint32_t rank, size_t numel) noexcept;

    // Live device PDMA D2H -> barrier -> parallel AVX-512 slice reduce -> barrier -> PDMA H2D.
    bool allreduce_device_bf16_rank(uint32_t rank,
                                    ge::DirectScalCard& card,
                                    uint64_t dev_act_va,
                                    size_t numel,
                                    std::string* err_msg = nullptr);

    // Variable-size host All-to-All byte exchange via per-(src, dst) mailboxes.
    // `send_ptrs[dst]` sends `send_bytes[dst]` bytes from `rank` to `dst`.
    // Outputs received byte counts into `recv_bytes[src]` and copies payloads into
    // `recv_ptrs[src]` (must hold at least `recv_cap[src]` bytes).
    bool alltoall_host_rank(uint32_t rank,
                            const uint8_t* const* send_ptrs,
                            const size_t* send_bytes,
                            uint8_t* const* recv_ptrs,
                            const size_t* recv_cap,
                            size_t* recv_bytes_out,
                            std::string* err_msg = nullptr);

private:
    uint32_t          world_size_ = 0u;
    size_t            slot_bytes_ = 0u;
    size_t            stride_bytes_ = 0u;
    ThpHostBuffer     buf_{};
    uint64_t          base_dev_va_[ge::kMaxWorldSize]{};
    AtomicSpinBarrier barrier_{};
    // Mailbox header for variable-size All-to-All: `a2a_len_[src][dst]`.
    std::atomic<size_t> a2a_len_[ge::kMaxWorldSize][ge::kMaxWorldSize]{};
};

// ============================================================================
// P6-17 Deterministic Fixed-Order Direct RoCEv2 Staging & Reduction Descriptors
// ============================================================================

struct RdmaLinkStripe {
    uint32_t offset_bytes = 0u;
    uint32_t length_bytes = 0u;
};

struct RdmaStripedPlan {
    uint32_t used_links = 0u;
    std::array<RdmaLinkStripe, kG2LinksPerPeer> stripes{};
};

struct DeterministicElemSpan {
    uint64_t byte_offset = 0ULL;
    uint32_t byte_count  = 0u;
};

// Checked element-to-byte conversion shared by BF16 and FP32 deterministic staging.
// `byte_count` is uint32_t because one RDMA WRITE WQE cannot encode a larger transfer.
inline bool checked_deterministic_elem_span(size_t elem_offset,
                                            size_t elem_count,
                                            size_t elem_bytes,
                                            DeterministicElemSpan* out) noexcept {
    if (!out || elem_bytes == 0u ||
        elem_offset > (std::numeric_limits<uint64_t>::max() / elem_bytes) ||
        elem_count > (std::numeric_limits<uint32_t>::max() / elem_bytes)) {
        return false;
    }
    out->byte_offset = static_cast<uint64_t>(elem_offset) * elem_bytes;
    out->byte_count = static_cast<uint32_t>(elem_count * elem_bytes);
    return true;
}

inline size_t deterministic_chunk_capacity(size_t slot_bytes, size_t elem_bytes) noexcept {
    return (elem_bytes == 0u) ? 0u : (slot_bytes / elem_bytes);
}

// Splits `bytes` across `1..min(max_links, kG2LinksPerPeer)` links on 128-byte boundaries.
RdmaStripedPlan compute_rdma_striped_plan(uint32_t bytes, uint32_t max_links) noexcept;

// Disjoint contiguous element slice owned by `owner_rank` in scatter-reduce + allgather.
struct DeterministicArShard {
    uint32_t owner_rank  = 0u;
    size_t   elem_offset = 0u;
    size_t   elem_count  = 0u;

    uint64_t byte_offset(size_t elem_bytes = sizeof(uint16_t)) const noexcept {
        return static_cast<uint64_t>(elem_offset) * elem_bytes;
    }
    uint64_t byte_count(size_t elem_bytes = sizeof(uint16_t)) const noexcept {
        return static_cast<uint64_t>(elem_count) * elem_bytes;
    }
};

// Partitions `[0, numel)` into `world_size` disjoint contiguous shards aligned on `align_elems`
// boundaries whenever `numel >= world_size * align_elems` (balances remainder cleanly for odd
// or tiny element counts). Returns the maximum `elem_count` across all `world_size` shards.
size_t compute_deterministic_ar_shards(
    uint32_t world_size,
    size_t numel,
    std::array<DeterministicArShard, ge::kMaxWorldSize>& out_shards,
    size_t align_elems = kG2DetShardAlignElems) noexcept;

// Pure auto-selection predicate. An override of zero uses the legacy 512 KiB default.
// Invalid, sub-16 KiB, or non-BF16-shard-aligned inputs fail closed to direct full mesh.
bool select_auto_allreduce_rs_ag(
    size_t payload_bytes,
    uint32_t world_size,
    size_t rs_ag_min_bytes_override = 0u) noexcept;

// Resolves `Auto` into a concrete algorithm based on topology, message size, and slot cap.
DeterministicArAlgorithm resolve_deterministic_ar_algo(
    DeterministicArAlgorithm requested,
    uint32_t world_size,
    size_t bytes,
    size_t scatter_gather_min_bytes = kG2DefaultScatterGatherMinBytes,
    size_t rx_slot_bytes_cap = 0u) noexcept;

// Canonical fixed-order FP32 RNE -> BF16 reduction descriptor passed to a local on-card TPC
// reduction hook after all peer plain RDMA WRITEs for the current phase have landed in HBM.
// Invariant: `slot_hbm_vas[r]` ALWAYS points to rank `r`'s unmodified BF16 partial in strict
// canonical rank order `0 <= r < world_size`, independent of wire arrival order.
struct DeterministicReduceDesc {
    uint32_t                 world_size           = 0u; // 2..8
    uint32_t                 local_rank           = 0u; // 0..world_size-1
    size_t                   numel                = 0u; // BF16 elements in this reduction slice
    size_t                   global_elem_offset   = 0u; // Offset within full AllReduce tensor
    uint64_t                 slot_hbm_vas[ge::kMaxWorldSize]{}; // Per-sender VAs indexed by rank [0..W-1]
    uint64_t                 dst_hbm_va           = 0ULL; // Output BF16 VA (may alias slot_hbm_vas[local_rank])
    uint64_t                 rx_scratch_base_va   = 0ULL; // Base HBM VA of contiguous rx_scratch_[local_rank]
    size_t                   rx_slot_stride_bytes = 0u;   // Stride in bytes between consecutive rx_scratch slots
    bool                     self_copied_to_slot  = false; // True if local partial was copied into rx_slot[local_rank]
    bool                     fuse_residual_add    = false; // True if residual_hbm_va should be added in FP32 before RNE
    uint64_t                 residual_hbm_va      = 0ULL;  // Optional BF16 residual VA (same `numel`)
    DeterministicArAlgorithm algorithm            = DeterministicArAlgorithm::DirectFullMesh;
    size_t                   elem_bytes           = sizeof(uint16_t); // 2 for BF16, 4 for FP32
};

// Caller-supplied device reduction callback executed on `desc.local_rank` after all incoming
// RDMA WRITEs complete (zero host PCIe bounce when wired to a Gaudi 2 TPC kernel!).
// COMPLETION CONTRACT (verified):
//   - Either this callback MUST block until device HBM visibility is confirmed (SOB/CG/fence
//     wait) before returning `true` (paired with `hooks_are_synchronous = true`),
//   - OR the caller MUST register a non-null `DeterministicDeviceWaitFn`, which the collective
//     invokes immediately after this callback returns and BEFORE Phase 3 AllGather and BEFORE
//     the exit barrier protecting `rx_scratch_`.
//   - Exceptions thrown by any hook are caught and converted to a fail-closed cross-rank abort
//     (latching `det_poisoned_`) without skipping barriers.
// Must compute for every `i in [0, desc.numel)`:
//   float acc = bf16_to_f32(slot[0][i]);
//   for (uint32_t r = 1; r < desc.world_size; ++r) acc += bf16_to_f32(slot[r][i]);
//   if (desc.fuse_residual_add) acc += bf16_to_f32(residual[i]);
//   dst[i] = f32_to_bf16_rne(acc);
using DeterministicDeviceReduceFn = std::function<bool(const DeterministicReduceDesc& desc,
                                                       std::string* err_msg)>;

// Optional device HBM->HBM copy callback used ONLY when `stage_local_self_slot == true`
// (for existing contiguous-slot kernels such as `mhc_collapse_bf16.o` or `qwen4_hc_ops_bf16.o`
// mode 6). Not needed for zero-self-copy `banz_roce_reduce_bf16.o`.
// Same completion contract as `DeterministicDeviceReduceFn`: MUST observe device completion
// before returning (`hooks_are_synchronous = true`) OR be paired with `DeterministicDeviceWaitFn`
// (invoked before any RDMA relay or local reduce reads `rx_slot[local_rank]`).
using DeterministicDeviceCopyFn = std::function<bool(uint32_t rank,
                                                     uint64_t dst_hbm_va,
                                                     uint64_t src_hbm_va,
                                                     uint32_t bytes,
                                                     std::string* err_msg)>;

// Explicit device-completion wait callback invoked on `rank` after every async
// `DeterministicDeviceCopyFn` and `DeterministicDeviceReduceFn` before subsequent RDMA reads
// or cross-rank barriers. Must wait (up to `timeout_ms`) until device writes are globally
// visible in HBM (e.g., SCAL SOB / completion group wait).
using DeterministicDeviceWaitFn = std::function<bool(uint32_t rank,
                                                     double timeout_ms,
                                                     std::string* err_msg)>;

// Canonical host reference reducer: sums `slot_ptrs[0..world_size-1]` strictly left-to-right
// in FP32 with IEEE round-to-nearest-even back to BF16 (+ optional BF16 residual in FP32).
// Bit-identical to `ge::FastArShmReducer::sum_bf16_n` when `residual_opt == nullptr`, including
// denormals, negative zero (`-0.0 + -0.0 = -0.0`), cancellation pairs, +/-inf, and NaN payloads.
// Safe when `out` exactly aliases one of `slot_ptrs[r]` or `residual_opt`.
void deterministic_reduce_bf16_canonical(const uint16_t* const* slot_ptrs,
                                         uint32_t world_size,
                                         size_t numel,
                                         uint16_t* out,
                                         const uint16_t* residual_opt = nullptr) noexcept;

// Builds ready-to-launch Gaudi 2 `ge::TpcLaunchParams` for `desc` targeting `kernel_kind`.
// All coordinate bounds (`numel`, `slot_stride_elems`, `ceil(numel/128) * 128`) are strictly
// clamped to `<= INT32_MAX` to prevent signed `int5` TPC coordinate overflow (verified).
// Parity contract note (verified):
//   - `BanzRoceReduceBf16`: 10 tensors (`t0..t7` independent BF16 1D slot VAs, `t8=out`,
//     `t9=residual`), 3 SRFs (`world_size`, `numel`, `flags` bit0=fuse_residual), `small_vlm=false`,
//     24-TPC tiling (`box_size[0] = ceil(ceil(numel/128) / num_tpcs)`). Zero self-copy.
//     Matches `FastArShmReducer::sum_bf16_n` bit-for-bit across all ranks (modulo IEEE dual-NaN payload).
//   - `MhcCollapseBf16`: existing `mhc_collapse_bf16.o` (requires `W==4`, `numel%128==0`,
//     `self_copied_to_slot==true`, `!fuse_residual_add`, `ones_fp32_hbm_va != 0` holding 4x `1.0f`).
//     Gate on cross-rank equality across all 4 ranks (may differ from CPU FastArShm on dual-NaN
//     payloads or TPC subnormal handling).
//   - `Qwen4HcOpsMode6`: existing `qwen4_hc_ops_bf16.o` mode 6 (requires `self_copied_to_slot==true`,
//     `!fuse_residual_add`, `ones_fp32_hbm_va != 0` holding `W`x `1.0f`). Mode 6 initializes
//     `acc = +0.0f` so all-`-0.0f` lanes output `+0.0f`; gate on cross-rank bit-exact equality.
bool build_roce_reduce_tpc_params(RoceReduceKernelKind kernel_kind,
                                  uint64_t kernel_text_hbm_va,
                                  uint64_t kernel_code_hash,
                                  const DeterministicReduceDesc& desc,
                                  ge::TpcLaunchParams& out_params,
                                  uint64_t ones_fp32_hbm_va = 0ULL,
                                  uint32_t num_tpcs = kG2DefaultTpcCores,
                                  std::string* err_msg = nullptr);

// Single plain (`reduction_cfg == 0`) RDMA WRITE operation in a deterministic staging schedule.
struct DeterministicRdmaWriteOp {
    uint32_t phase           = 0u;
    uint32_t src_rank        = 0u;
    uint32_t dst_rank        = 0u;
    uint32_t link_idx        = 0u;
    uint32_t src_slot_idx    = kG2InvalidDetSlot; // kG2InvalidDetSlot => read from src_buf
    bool     src_from_dst    = false;             // true => read from reduced dst_buf (AG phase)
    uint64_t src_byte_offset = 0ULL;
    uint32_t dst_slot_idx    = kG2InvalidDetSlot; // target rx_slot[dst_slot_idx] when !dst_to_dst
    bool     dst_to_dst      = false;             // true => write directly to disjoint dst_buf shard
    uint64_t dst_byte_offset = 0ULL;
    uint32_t bytes           = 0u;
    uint16_t reduction_cfg   = 0u;                // Strictly 0 (no unordered HW atomic ADD)
};

// Full unchunked deterministic RDMA schedule emitted for verification and tracing.
struct DeterministicArSchedule {
    DeterministicArAlgorithm algo                   = DeterministicArAlgorithm::DirectFullMesh;
    uint32_t                 world_size             = 0u;
    uint32_t                 links_per_peer         = 0u;
    size_t                   numel                  = 0u;
    uint32_t                 num_pre_reduce_phases  = 0u;
    uint32_t                 num_post_reduce_phases = 0u;
    size_t                   required_rx_slot_bytes = 0u;
    std::array<DeterministicArShard, ge::kMaxWorldSize> shards{};
    std::vector<DeterministicRdmaWriteOp> pre_reduce_ops;
    std::vector<DeterministicRdmaWriteOp> post_reduce_ops;
};

bool build_deterministic_ar_schedule(
    DeterministicArAlgorithm algo,
    uint32_t world_size,
    uint32_t links_per_peer,
    size_t numel,
    DeterministicArSchedule& out,
    size_t scatter_gather_min_bytes = kG2DefaultScatterGatherMinBytes,
    bool stage_local_self_slot = false,
    std::string* err_msg = nullptr);

// Pure CPU in-memory simulator executing the exact deterministic RDMA staging schedule
// (`pre_reduce_ops` -> canonical `[0..W-1]` FP32 RNE reduce -> `post_reduce_ops`) under
// arbitrary peer arrival permutations and link reorderings, with optional byte-level
// write-write collision checking and chunked staging cap simulation.
// `arrival_order_opt`:
//   - nullptr / `arrival_order_len == 0`: default rank order `[0..W-1]`.
//   - `arrival_order_len == world_size`: global sender arrival priority permutation of `[0..W-1]`.
//   - `arrival_order_len == world_size * world_size`: per-destination row `dst * W + k` holds
//     destination rank `dst`'s independent arrival permutation of `[0..W-1]`.
bool simulate_deterministic_ar_host_bf16(
    DeterministicArAlgorithm algo,
    uint32_t world_size,
    uint32_t links_per_peer,
    const uint16_t* const* rank_inputs,
    uint16_t* const* rank_outputs,
    size_t numel,
    const uint32_t* arrival_order_opt = nullptr,
    size_t arrival_order_len = 0u,
    bool reverse_link_arrival = false,
    bool verify_no_write_collisions = true,
    size_t scatter_gather_min_bytes = kG2DefaultScatterGatherMinBytes,
    size_t rx_slot_bytes_cap = 0u,
    const uint16_t* const* residual_opt = nullptr,
    std::string* err_msg = nullptr,
    bool stage_local_self_slot = false);

// ============================================================================
// Unified Fail-Closed Collective Wrapper (Direct RoCEv2 + FastArShm Fallback)
// ============================================================================
// Source-compatibility / rebuild note (verified):
//   New Pass-6 P6-17 fields are appended to `RoceCollectiveConfig` and `RoceOrShmCollective`
//   with safe defaults, preserving source compatibility for all callers. Because `sizeof(...)`
//   and member layouts changed, all translation units including this header MUST be rebuilt
//   together (never relink stale pre-Pass-6 `.o` files against the new `libbanz_f1.so`).

struct RoceCollectiveConfig {
    std::vector<uint32_t> module_ids;           // e.g. {7} or {6,7} or {4,5,6,7}
    size_t   shm_slot_bytes       = 2u * 1024u * 1024u;
    size_t   roce_scratch_bytes   = 4u * 1024u * 1024u;
    uint32_t links_per_peer       = kG2LinksPerPeer; // 1..3 (3 = 300 Gbps/peer)
    uint32_t path_mtu             = kG2IbMtu4096;
    int      numa_node            = 1;
    bool     prefer_direct_roce   = true;
    bool     enable_madv_hugepage = true;
    bool     use_hw_bf16_add      = false; // True = in-flight G2 NIC BF16 ADD on receiver HBM
    // Pass-6 P6-17 opt-in deterministic fixed-order staging + canonical FP32 RNE reduction.
    // Appended at end with safe defaults to preserve backwards compatibility with existing callers.
    bool                     deterministic_fixed_order = false;
    DeterministicArAlgorithm deterministic_algo        = DeterministicArAlgorithm::Auto;
    size_t                   scatter_gather_min_bytes  = kG2DefaultScatterGatherMinBytes;
    bool                     stage_local_self_slot     = false; // True only for contiguous-slot kernels
    bool                     provision_ksob_qps        = false; // Dedicated 2nd QP pair exclusively for kSob in-chain doorbells
};

// State handle for overlapped FP32 deterministic Direct-RoCE AllReduce:
// `kick_allreduce_device_fp32_deterministic_rank()` posts chunk-0 plain RDMA WRITEs and
// rings NIC doorbells so transfers run concurrently with independent compute on `compute0`;
// `finish_allreduce_device_fp32_deterministic_rank()` polls CQEs, runs the ordered FP32
// reduction (+ AllGather for FullMeshScatterGather), and drains any remaining chunks.
struct AsyncFp32ArHandle {
    bool                                                active = false;
    bool                                                is_bf16 = false;
    bool                                                world_single = false;
    bool                                                use_rs_ag = false;
    bool                                                kick_ok = true;
    uint32_t                                            rank = 0u;
    uint8_t                                             seq7 = 0u;
    uint64_t                                            src_va = 0ULL;
    uint64_t                                            dst_va = 0ULL;
    size_t                                              count = 0u;
    size_t                                              max_chunk = 0u;
    size_t                                              chunk0 = 0u;
    double                                              timeout_ms = 2000.0;
    uint64_t                                            pub_dsts[ge::kMaxWorldSize]{};
    std::array<DeterministicArShard, ge::kMaxWorldSize> shards{};
    RdmaStripedPlan                                     my_shard_plan{};
    uint32_t                                            poll_nics[kG2MaxNics]{};
    G2NicCqeCheckSpec                                   poll_specs[kG2MaxNics]{};
    size_t                                              n_poll = 0u;
    std::chrono::steady_clock::time_point               xfer_deadline{};
    std::string                                         kick_err;
};

class RoceOrShmCollective {
public:
    RoceOrShmCollective() = default;
    ~RoceOrShmCollective();

    RoceOrShmCollective(const RoceOrShmCollective&) = delete;
    RoceOrShmCollective& operator=(const RoceOrShmCollective&) = delete;

    // Initializes a multi-card (or single-card) collective handle over already-opened cards.
    // Attempts direct `libhbl.so.1` full-mesh QP bring-up when `prefer_direct_roce == true`
    // and `cards.size() >= 2`. On any verbs/QP/link failure, cleanly tears down partial NIC
    // handles and fails closed to `FastArShmFallback` (recording exact `fallback_reason`).
    bool init(const RoceCollectiveConfig& cfg,
              const std::vector<ge::DirectScalCard*>& cards,
              std::string* err_msg = nullptr);

    void shutdown() noexcept;

    RoceBackendKind    active_backend() const noexcept { return backend_; }
    const std::string& fallback_reason() const noexcept { return fallback_reason_; }
    uint32_t           world_size() const noexcept { return world_size_; }
    uint32_t           active_links_per_peer() const noexcept { return active_links_per_peer_; }
    FastArShmArena&    shm_arena() noexcept { return shm_; }
    DirectRoceCard*    roce_card(uint32_t rank) noexcept;
    uint64_t           roce_peer_rx_va(uint32_t dst_rank, uint32_t src_rank) const noexcept;
    size_t             rx_slot_bytes() const noexcept { return rx_slot_bytes_; }

    // Pass-6 P6-17 deterministic fixed-order mode controls & on-card TPC reduce hook registration.
    bool                     deterministic_fixed_order_enabled() const noexcept { return deterministic_fixed_order_; }
    DeterministicArAlgorithm deterministic_algo() const noexcept { return deterministic_algo_; }
    size_t                   scatter_gather_min_bytes() const noexcept { return scatter_gather_min_bytes_; }
    bool                     stage_local_self_slot() const noexcept { return stage_local_self_slot_; }
    bool                     has_deterministic_reduce_hook() const noexcept { return static_cast<bool>(det_reduce_fn_); }
    bool                     has_deterministic_reduce_fp32_hook() const noexcept { return static_cast<bool>(det_reduce_fp32_fn_); }
    bool                     has_deterministic_wait_hook() const noexcept { return static_cast<bool>(det_wait_fn_); }
    bool                     deterministic_hooks_synchronous() const noexcept { return det_hooks_synchronous_; }
    bool                     is_deterministic_poisoned() const noexcept { return det_poisoned_.load(std::memory_order_acquire); }

    void set_deterministic_fixed_order(
        bool enabled,
        DeterministicArAlgorithm algo = DeterministicArAlgorithm::Auto,
        size_t scatter_gather_min_bytes = kG2DefaultScatterGatherMinBytes,
        bool stage_local_self_slot = false) noexcept;

    // IMPORTANT (verified): `init()` invokes `shutdown()`, which clears all previously
    // registered hooks. Callers MUST invoke `set_deterministic_reduce_hook(...)` AFTER `init()`.
    // COMPLETION SAFETY (verified): Callers MUST either supply a non-null `wait_fn` OR
    // explicitly pass `hooks_are_synchronous = true` affirming that both `reduce_fn` and
    // `self_copy_fn` wait for device HBM visibility (SOB/fence) before returning. With default
    // `hooks_are_synchronous = false` and empty `wait_fn`, deterministic AllReduce fails closed!
    void set_deterministic_reduce_hook(DeterministicDeviceReduceFn reduce_fn,
                                       DeterministicDeviceCopyFn self_copy_fn = {},
                                       DeterministicDeviceWaitFn wait_fn = {},
                                       bool hooks_are_synchronous = false);

    // Registers the strict rank-order FP32 TPC reducer independently of the BF16 hook.
    void set_deterministic_reduce_fp32_hook(DeterministicDeviceReduceFn reduce_fn,
                                            DeterministicDeviceWaitFn wait_fn = {},
                                            bool hooks_are_synchronous = false);

    // Thread-safe per-rank non-blocking CQ drain across ONLY `rank`'s active peer NICs
    // (single-owner thread per card). Leaves `det_poisoned_` and `roce_bar_` untouched.
    // Invoked internally on engine RDMA transport failures and available for runner failure
    // handlers (e.g. `record_roce_failure`, not yet wired in `banz_glm53_runner.cpp`; review P2-8).
    uint32_t drain_rank_cqs_nonblocking(uint32_t rank) noexcept;

    // Explicitly drains all valid pending CQEs across active peer NICs (optionally spinning for
    // `quiet_ms` to absorb late completions), resets `roce_bar_`, and clears `det_poisoned_`.
    // PRECONDITION (verified): ALL rank threads AND all device TPC/DMA queues that
    // submitted deterministic reduce or self-copy work MUST be completely idle/quiesced before
    // calling this function. This drains NIC CQEs only and does NOT cancel in-flight device work.
    uint32_t drain_cqs_and_reset_poison(double quiet_ms = 0.0) noexcept;

    // CPU-only unit-test synthetic full-mesh bring-up driving real `det_chunk_*`, consensus
    // barriers, `G2NicSqWqe`/`G2NicCqeRaw` rings, and `det_poisoned_` latch with zero `/dev/accel*`.
    using SyntheticWireDispatchFn = std::function<void(uint32_t src_rank,
                                                       uint32_t dst_rank,
                                                       uint32_t link_idx,
                                                       uint32_t src_hw_nic,
                                                       uint32_t dst_hw_nic,
                                                       uint32_t src_qpn,
                                                       uint32_t dst_qpn,
                                                       const G2NicSqWqe& wqe)>;
    bool init_synthetic_mesh_for_cpu_test(const RoceCollectiveConfig& cfg,
                                          uint32_t world_size,
                                          SyntheticWireDispatchFn wire_fn,
                                          const uint64_t* synth_sram_lo_opt = nullptr,
                                          const uint64_t* synth_sram_sz_opt = nullptr,
                                          std::string* err_msg = nullptr);
    uint32_t peer_hw_nic(uint32_t src_rank, uint32_t dst_rank, uint32_t link_idx) const noexcept;
    uint32_t peer_local_qpn(uint32_t src_rank, uint32_t dst_rank, uint32_t link_idx) const noexcept;
    // Dedicated second QP pair exclusively owned by zero-host kSob in-chain doorbells (never collides with kCqUsr QPs).
    bool                     has_dedicated_ksob_qps() const noexcept { return ksob_qps_ready_; }
    int                      peer_ksob_qp_idx(uint32_t src_rank, uint32_t dst_rank, uint32_t link_idx) const noexcept;
    uint32_t                 peer_ksob_local_qpn(uint32_t src_rank, uint32_t dst_rank, uint32_t link_idx) const noexcept;
    const DirectRoceQpState* peer_ksob_qp_state(uint32_t src_rank, uint32_t dst_rank, uint32_t link_idx) const noexcept;

    DeterministicArAlgorithm select_deterministic_algo(size_t bytes) const noexcept;

    // Direct 1-way RDMA WRITE from `src_rank` HBM to `dst_rank` HBM striped across
    // `active_links_per_peer_` (1..3 x 100 Gbps links). Fails closed if backend != DirectHblRoce.
    bool rdma_write_striped(uint32_t src_rank,
                            uint32_t dst_rank,
                            uint64_t src_hbm_va,
                            uint64_t dst_hbm_va,
                            uint32_t bytes,
                            uint16_t reduction_cfg = 0u,
                            double timeout_ms = 2000.0,
                            std::string* err_msg = nullptr);

    // Per-rank BF16 AllReduce across `world_size` cards.
    //   - `all_dst_hbm_vas_opt`: optional array `[world_size]` of distinct output HBM VAs
    //     (already initialized with each rank's own partial, `dst != src`). When non-null
    //     and `use_hw_bf16_add == true`, every peer RDMA-WRITEs directly into peer `dst`
    //     with hardware in-flight `GAUDI2_NIC_REDUCTION_BF16 | ADD` (zero host bounce,
    //     zero extra copy!).
    //   - When `deterministic_fixed_order` is enabled in config (or via
    //     `set_deterministic_fixed_order(true)`): dispatches to
    //     `allreduce_device_bf16_deterministic_rank` using plain RDMA WRITE (`reduction_cfg == 0`)
    //     into per-sender `rx_slot[src_rank]` + canonical FP32 RNE reduction hook (zero unordered
    //     HW BF16 ADD!). Never silently degrades to unordered HW-ADD; requires finite
    //     `timeout_ms > 0`. If no reduce hook is registered, fails closed cleanly (`false` when
    //     `all_dst_hbm_vas_opt != nullptr` so callers run their own FastArShm fallback, or
    //     in-place `shm_` when null).
    //     FAILURE / FALLBACK WARNING (verified): If an active deterministic call
    //     runs in-place (`all_dst_hbm_vas_opt == nullptr` or `dst == dev_act_va`) and returns
    //     `false`, `dev_act_va` buffer contents are UNDEFINED (may already be partially reduced
    //     or overwritten) and MUST NOT be re-reduced via FastArShm fallback! Callers needing
    //     safe fallback on error MUST supply distinct out-of-place `all_dst_hbm_vas_opt` (`dst != src`).
    //   - When `deterministic_fixed_order == false` (legacy default): preserves existing
    //     behavior (`use_hw_bf16_add && all_dst_hbm_vas_opt != nullptr` runs unordered HW-ADD
    //     for ablations; otherwise fails closed to `FastArShm`).
    //   - In FastArShmFallback mode: runs `shm_.allreduce_device_bf16_rank`.
    //   - `caller_ok`: participates in unanimous cross-rank entry consensus on the deterministic
    //     path (`entry_ok = local_valid && caller_ok`) so callers can fold a pre-AR local check
    //     into `roce_bar_` without poisoning `det_poisoned_` (W9-08). Ignored on unordered HW-ADD
    //     and `FastArShmFallback` paths for `world_size_ > 1` (callers must gate via their own vote).
    bool allreduce_device_bf16_rank(uint32_t rank,
                                    uint64_t dev_act_va,
                                    size_t numel,
                                    bool use_hw_bf16_add,
                                    double timeout_ms = 2000.0,
                                    std::string* err_msg = nullptr,
                                    const uint64_t* all_dst_hbm_vas_opt = nullptr,
                                    bool caller_ok = true);

    // Explicit Pass-6 P6-17 deterministic fixed-order RDMA BF16 AllReduce (TP2..TP8 ready).
    // Transparently chunks payloads larger than `rx_scratch_` capacity (up to `W * rx_slot_bytes_`
    // per chunk for `FullMeshScatterGather`, or `rx_slot_bytes_` per chunk for allgather modes).
    // Uses ONLY plain RDMA WRITE (`reduction_cfg == 0`) via host BAR MMIO `USER_FIFO` doorbell;
    // strictly excludes `network_edma_0` and Compute QMAN `MSG_LONG` doorbells.
    // Requires finite `timeout_ms > 0.0` (returns `false` on `<= 0`, NaN, or +/-inf).
    // Supports optional fused FP32 residual add (`residual_hbm_va != 0`) and direct-to-SRAM
    // `dst_hbm_va` for non-AllGather modes (`Auto` unanimously downgrades to `DirectFullMesh`
    // if any rank targets SRAM).
    // In-place `dst_hbm_va == src_hbm_va` is race-free on `true` return; HOWEVER (verified), because local reduce (and `FullMeshScatterGather` Phase 3 peer writes) overwrite
    // `src_hbm_va` before the final exit barrier, after a `false` return from an in-place call
    // the buffer contents are UNDEFINED and MUST NOT be re-reduced via fallback! Callers that
    // fall back to `FastArShm` on `false` MUST pass out-of-place `dst_hbm_va != src_hbm_va`
    // (and ensure any timed-out async TPC kernel is idle before reusing `dst_hbm_va`).
    //   - `caller_ok`: folded into unanimous entry consensus (`local_valid && caller_ok`, W9-08);
    //     if any rank passes `false`, all ranks return `false` cleanly without poisoning.
    bool allreduce_device_bf16_deterministic_rank(
        uint32_t rank,
        uint64_t src_hbm_va,
        uint64_t dst_hbm_va,
        size_t numel,
        double timeout_ms = 2000.0,
        std::string* err_msg = nullptr,
        const DeterministicDeviceReduceFn* reduce_fn_override = nullptr,
        const uint64_t* all_dst_hbm_vas_opt = nullptr,
        uint64_t residual_hbm_va = 0ULL,
        DeterministicArAlgorithm algo_override = DeterministicArAlgorithm::Auto,
        const DeterministicDeviceWaitFn* wait_fn_override = nullptr,
        bool caller_ok = true);

    // Strict rank-order FP32 AllReduce using rank-indexed receive slots and plain RDMA WRITE.
    // DirectFullMesh or FullMeshScatterGather; the registered hook must consume
    // slot_hbm_vas[0..world_size-1] left-to-right and write FP32 output to dst_hbm_va.
    bool allreduce_device_fp32_deterministic_rank(
        uint32_t rank,
        uint64_t src_hbm_va,
        uint64_t dst_hbm_va,
        size_t count,
        double timeout_ms = 2000.0,
        std::string* err_msg = nullptr,
        bool caller_ok = true);

    bool kick_allreduce_device_fp32_deterministic_rank(
        uint32_t rank,
        uint64_t src_hbm_va,
        uint64_t dst_hbm_va,
        size_t count,
        double timeout_ms,
        AsyncFp32ArHandle* out_handle,
        std::string* err_msg = nullptr,
        bool caller_ok = true);

    bool finish_allreduce_device_fp32_deterministic_rank(
        AsyncFp32ArHandle& handle,
        std::string* err_msg = nullptr);

    void abort_inflight_fp32_deterministic_rank(AsyncFp32ArHandle& handle) noexcept;

    bool kick_allreduce_device_bf16_deterministic_rank(
        uint32_t rank,
        uint64_t src_hbm_va,
        uint64_t dst_hbm_va,
        size_t count,
        double timeout_ms,
        AsyncFp32ArHandle* out_handle,
        std::string* err_msg = nullptr,
        bool caller_ok = true);

    bool finish_allreduce_device_bf16_deterministic_rank(
        AsyncFp32ArHandle& handle,
        std::string* err_msg = nullptr);

    void abort_inflight_bf16_deterministic_rank(AsyncFp32ArHandle& handle) noexcept;

    // Direct device-to-device variable-size RoCEv2 All-to-All for EP2/EP4/EP8 (zero host payload bounce!).
    // Sends `send_bytes[dst]` directly from local HBM `send_hbm_vas[dst]` to remote peer HBM
    // (`peer_dst_vas_opt ? peer_dst_vas_opt[dst] : roce_peer_rx_va(dst, rank)`), striping across up to
    // 3x 100 GbE links per peer and handling skewed/zero-byte peers cleanly without deadlock.
    // Supports BOTH live `DirectHblRoce` hardware AND `SyntheticRoceMesh` (W=2, 4, 8).
    bool alltoall_roce_rank(uint32_t rank,
                            const uint64_t* send_hbm_vas,
                            const uint32_t* send_bytes,
                            const uint64_t* peer_dst_vas_opt,
                            uint32_t*       recv_bytes_out,
                            uint64_t*       recv_hbm_vas_out,
                            double          timeout_ms = 5000.0,
                            std::string*    err_msg = nullptr);

private:
    using SteadyTimePoint = std::chrono::steady_clock::time_point;

    // Cache-line isolated per-(parity, rank) consensus & barrier slot (verified).
    struct alignas(64) DetRankSlot {
        std::atomic<uint64_t> numel{0ULL};
        std::atomic<uint64_t> dst_va{0ULL};
        std::atomic<uint64_t> flags_word{0ULL};
        std::atomic<uint64_t> sg_thresh{0ULL};
        std::atomic<uint64_t> dst_table_hash{0ULL};
        std::atomic<uint8_t>  ok{1u};
    };
    static_assert(sizeof(DetRankSlot) == 64u, "DetRankSlot must fit in one 64-byte cache line");

    bool try_init_direct_roce(const RoceCollectiveConfig& cfg,
                              const std::vector<ge::DirectScalCard*>& cards,
                              std::string* reason);
    bool is_va_in_card_sram(uint32_t rank, uint64_t va, size_t bytes) const noexcept;
    bool post_and_ring_striped(uint32_t src_rank,
                               uint32_t dst_rank,
                               uint64_t src_hbm_va,
                               uint64_t dst_hbm_va,
                               const RdmaStripedPlan& plan,
                               uint8_t seq7,
                               uint8_t phase_byte,
                               SteadyTimePoint phase_deadline,
                               std::string* err_msg);
    bool poll_link_checked(uint32_t rank,
                           uint32_t peer,
                           uint32_t link_idx,
                           uint32_t expected_req,
                           uint32_t expected_res,
                           uint8_t seq7,
                           uint8_t phase_byte,
                           SteadyTimePoint phase_deadline,
                           std::string* err_msg);
    bool invoke_copy_safe(uint32_t rank,
                          uint64_t dst_va,
                          uint64_t src_va,
                          uint32_t bytes,
                          std::string* err_msg) noexcept;
    bool invoke_reduce_safe(const DeterministicDeviceReduceFn& fn,
                            const DeterministicReduceDesc& desc,
                            std::string* err_msg) noexcept;
    bool invoke_wait_safe(const DeterministicDeviceWaitFn* wait_fn,
                          uint32_t rank,
                          SteadyTimePoint phase_deadline,
                          std::string* err_msg) noexcept;
    bool invoke_wait_safe_with_contract(const DeterministicDeviceWaitFn* wait_fn,
                                        uint32_t rank,
                                        SteadyTimePoint phase_deadline,
                                        bool hooks_synchronous,
                                        std::string* err_msg) noexcept;
    bool det_barrier_all_ok(uint32_t rank,
                            bool local_ok,
                            uint64_t phase_fingerprint,
                            SteadyTimePoint deadline,
                            bool latch_poison_on_fail,
                            std::string* err_msg) noexcept;
    bool det_chunk_direct_mesh(uint32_t rank,
                               uint64_t src_va,
                               uint64_t dst_va,
                               uint64_t residual_va,
                               size_t global_elem_off,
                               size_t chunk_elems,
                               const DeterministicDeviceReduceFn& reduce_fn,
                               const DeterministicDeviceWaitFn* wait_fn,
                               double timeout_ms,
                               std::string* err_msg);
    bool det_chunk_direct_mesh_elems(uint32_t rank,
                                     uint64_t src_va,
                                     uint64_t dst_va,
                                     uint64_t residual_va,
                                     size_t global_elem_off,
                                     size_t chunk_elems,
                                     size_t elem_bytes,
                                     bool stage_self_slot,
                                     bool hooks_synchronous,
                                     const DeterministicDeviceReduceFn& reduce_fn,
                                     const DeterministicDeviceWaitFn* wait_fn,
                                     double timeout_ms,
                                     std::string* err_msg);
    bool kick_allreduce_device_det_rank_impl(
        uint32_t rank,
        uint64_t src_hbm_va,
        uint64_t dst_hbm_va,
        size_t count,
        double timeout_ms,
        bool is_bf16,
        AsyncFp32ArHandle* out_handle,
        std::string* err_msg,
        bool caller_ok);
    bool finish_allreduce_device_det_rank_impl(
        AsyncFp32ArHandle& handle,
        std::string* err_msg);

    bool det_chunk_scatter_gather_elems(uint32_t rank,
                                        uint64_t src_va,
                                        uint64_t dst_va,
                                        uint64_t residual_va,
                                        const uint64_t* all_dst_vas_opt,
                                        size_t global_elem_off,
                                        size_t chunk_elems,
                                        size_t elem_bytes,
                                        bool stage_self_slot,
                                        bool hooks_synchronous,
                                        const DeterministicDeviceReduceFn& reduce_fn,
                                        const DeterministicDeviceWaitFn* wait_fn,
                                        double timeout_ms,
                                        std::string* err_msg);
    bool det_chunk_scatter_gather(uint32_t rank,
                                  uint64_t src_va,
                                  uint64_t dst_va,
                                  uint64_t residual_va,
                                  const uint64_t* all_dst_vas_opt,
                                  size_t global_elem_off,
                                  size_t chunk_elems,
                                  const DeterministicDeviceReduceFn& reduce_fn,
                                  const DeterministicDeviceWaitFn* wait_fn,
                                  double timeout_ms,
                                  std::string* err_msg);
    bool det_chunk_recursive_doubling(uint32_t rank,
                                      uint64_t src_va,
                                      uint64_t dst_va,
                                      uint64_t residual_va,
                                      size_t global_elem_off,
                                      size_t chunk_elems,
                                      const DeterministicDeviceReduceFn& reduce_fn,
                                      const DeterministicDeviceWaitFn* wait_fn,
                                      double timeout_ms,
                                      std::string* err_msg);
    bool det_chunk_ring_allgather(uint32_t rank,
                                  uint64_t src_va,
                                  uint64_t dst_va,
                                  uint64_t residual_va,
                                  size_t global_elem_off,
                                  size_t chunk_elems,
                                  const DeterministicDeviceReduceFn& reduce_fn,
                                  const DeterministicDeviceWaitFn* wait_fn,
                                  double timeout_ms,
                                  std::string* err_msg);

    RoceBackendKind                  backend_ = RoceBackendKind::BypassSingleRank;
    std::string                      fallback_reason_;
    uint32_t                         world_size_ = 0u;
    uint32_t                         active_links_per_peer_ = 0u;
    std::vector<uint32_t>            module_ids_;
    std::vector<ge::DirectScalCard*> cards_;
    std::vector<DirectRoceCard*>     roce_cards_;
    std::vector<NetworkEdmaRunner*>  edma_runners_; // Permanently empty (network_edma_0 hard-excluded)
    std::vector<ge::HbmAlloc>        rx_scratch_;
    size_t                           rx_slot_bytes_ = 0u;
    // `peer_qps_[src][dst][link]` = qp_idx inside `roce_cards_[src]` (-1 if unused).
    int                              peer_qps_[ge::kMaxWorldSize][ge::kMaxWorldSize][kG2LinksPerPeer]{};
    // Dedicated second QP pair exclusively for in-chain kSob doorbells (-1 if not provisioned).
    int                              ksob_peer_qps_[ge::kMaxWorldSize][ge::kMaxWorldSize][kG2LinksPerPeer]{};
    bool                             ksob_qps_ready_ = false;
    uint32_t                         peer_nics_[ge::kMaxWorldSize][ge::kMaxWorldSize][kG2LinksPerPeer]{};
    FastArShmArena                   shm_{};
    AtomicSpinBarrier                roce_bar_{};
    // Pass-6 P6-17 deterministic fixed-order state.
    bool                             deterministic_fixed_order_ = false;
    DeterministicArAlgorithm         deterministic_algo_ = DeterministicArAlgorithm::Auto;
    size_t                           scatter_gather_min_bytes_ = kG2DefaultScatterGatherMinBytes;
    bool                             stage_local_self_slot_ = false;
    bool                             det_hooks_synchronous_ = false;
    DeterministicDeviceReduceFn      det_reduce_fn_{};
    DeterministicDeviceReduceFn      det_reduce_fp32_fn_{};
    DeterministicDeviceCopyFn        det_self_copy_fn_{};
    DeterministicDeviceWaitFn        det_wait_fn_{};
    DeterministicDeviceWaitFn        det_fp32_wait_fn_{};
    bool                             det_fp32_hooks_synchronous_ = false;
    alignas(64) std::atomic<bool>    det_poisoned_{false};
    DetRankSlot                      det_slots_[2][ge::kMaxWorldSize]{};
    // Lock-free per-(src, dst) byte-count handshake for variable-size EP2/EP4/EP8 RoCE All-to-All.
    std::atomic<uint32_t>            ep_a2a_len_[ge::kMaxWorldSize][ge::kMaxWorldSize]{};
    std::atomic<uint8_t>             ep_a2a_ok_[ge::kMaxWorldSize]{};
    // Synthetic CPU-only test mesh backing (never active on live devices).
    bool                             synthetic_mode_ = false;
    std::vector<std::vector<uint8_t>> synth_rx_mem_;
    uint64_t                         synth_sram_lo_[ge::kMaxWorldSize]{};
    uint64_t                         synth_sram_sz_[ge::kMaxWorldSize]{};
};

} // namespace banz
