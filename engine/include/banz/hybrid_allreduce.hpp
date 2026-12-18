// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Hybrid AllReduce Policy & Parallel-Slice Execution Wrapper.
//
// Clean-room Apache-2.0 C++20 implementation (`namespace banz`) unifying Gaudi 2's
// two collective paths plus zero-overhead TP1 bypass:
//   - TP == 1:                  Zero-overhead bypass (0 us no-op; Qwen4 TP1 / DP replicas)
//   - <= 512 KiB/rank (decode): Split-Half FastArShm with parallel per-rank AVX-512 slicing
//                               + optional PDMA_TX H2D BF16 ADD residual fusion metadata (Win #13)
//   - >  512 KiB/rank (prefill): 2.1 Tbps Scale-Up RoCEv2 NIC via libhcl.so (HcclApi) /
//                                network_edma_0 wide_accumulation=1 metadata (Win #10)

#pragma once

#include "banz/contracts.hpp"
#include "banz/device_plumbing.hpp"
#include "banz/fast_ar_shm.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"
#include "banz/silicon_turbo.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace banz {

// Alias matching Intel HCCL C ABI binding table in `device_plumbing.hpp`.
using HcclApi = ::ge::HcclApiTable;

// ============================================================================
// Gaudi 2 Collective Hardware Constants
// ============================================================================

inline constexpr uint64_t kDefaultShmMaxBytesPerRank = ::ge::kFastArMaxBytesPerRank; // 512 KiB/rank
inline constexpr uint32_t kGaudi2ScaleUpNicLinks     = 21u;                          // 21 x 100 Gbps RoCEv2
inline constexpr double   kGaudi2ScaleUpNicTbps      = 2.1;                          // 2.1 Tbps aggregate
inline constexpr uint32_t kGaudi2NetworkEdmaEngines  = 3u;                           // network_edma_0..2
inline constexpr uint8_t  kPdmaReductionOpAdd        = 0u;                           // Silicon Win #13: ADD
inline constexpr uint8_t  kPdmaReductionDtypeBf16    = 0x6u;                         // Silicon Win #13: BF16
inline constexpr size_t   kAvx512Bf16SliceAlignElems = 16u;                          // 16 BF16 = 1 ZMM FP32
inline constexpr size_t   kCacheLineBf16AlignElems   = 32u;                          // 32 BF16 = 64B cache line
inline constexpr int      kHcclDtypeFloat32          = 7;                            // HCCL hcclFloat32

// ============================================================================
// Route Selection & Hardware Descriptor Metadata
// ============================================================================

enum class AllReduceRoute : uint8_t {
    BypassTp1          = 0u, // Zero-overhead instant no-op (world_size == 1 or 0 bytes)
    FastArShmSplitHalf = 1u, // Split-Half MME + parallel-slice AVX-512 FastArShm
    FastArShmSerial    = 2u, // Serial parallel-slice AVX-512 FastArShm (<= threshold)
    ScaleUpNicHccl     = 3u, // 2.1 Tbps RoCEv2 NIC via libhcl.so / network_edma_0 (> threshold)
};

const char* allreduce_route_name(AllReduceRoute route) noexcept;

// Silicon Win #13: PDMA_TX hardware in-flight H2D reduction (`residual += FastArShm_out`).
// Strictly H2D only — D2H reduction is unsupported by the host memory controller.
struct PdmaH2dReductionMeta {
    bool    enabled           = false;
    uint8_t reduction_ind     = 0u;    // 1 when active
    uint8_t reduction_op      = 0u;    // kPdmaReductionOpAdd (0)
    uint8_t reduction_dtype   = 0u;    // kPdmaReductionDtypeBf16 (0x6)
    bool    h2d_only_verified = true;  // Invariant guard against accidental D2H use

    // Patches the reduction bitfields onto a Gaudi 2 PDMA batch transfer command header.
    // Returns false and leaves `hdr` untouched if `dir != kPdmaHost2Dev` when enabled.
    bool apply_to_pdma_hdr(::ge::SchedCmdPdmaBatchTransferHdr& hdr,
                           ::ge::SchedPdmaDir dir) const noexcept;
};

// Silicon Win #10: Direct Scale-Up RoCEv2 NIC + `network_edma_0` hardware reduction metadata.
struct NetworkEdmaNicMeta {
    bool        enabled              = false;
    bool        wide_accumulation    = false; // BF16 -> FP32 -> BF16 in-flight reduction
    uint32_t    nic_links            = kGaudi2ScaleUpNicLinks;
    double      aggregate_tbps       = kGaudi2ScaleUpNicTbps;
    uint32_t    network_edma_engines = kGaudi2NetworkEdmaEngines;
    const char* edma_engine_name     = "network_edma_0";
    const char* transport_library    = "libhcl.so";
    bool        zero_host_sfg_chain  = true;  // ECB_CMD_SFG / WAIT_FOR_EXT_SIGNAL
};

// Disjoint element slice `[begin_elem, end_elem)` owned by `rank` during parallel reduction.
struct RankSliceRange {
    uint32_t rank       = 0u;
    size_t   begin_elem = 0u;
    size_t   end_elem   = 0u;

    size_t count() const noexcept {
        return (end_elem > begin_elem) ? (end_elem - begin_elem) : 0u;
    }

    uint64_t byte_offset(uint32_t elem_bytes = sizeof(uint16_t)) const noexcept {
        return static_cast<uint64_t>(begin_elem) * static_cast<uint64_t>(elem_bytes);
    }

    uint64_t byte_count(uint32_t elem_bytes = sizeof(uint16_t)) const noexcept {
        return static_cast<uint64_t>(count()) * static_cast<uint64_t>(elem_bytes);
    }
};

struct HybridAllReducePolicy {
    uint64_t                     shm_max_bytes_per_rank        = kDefaultShmMaxBytesPerRank;
    uint32_t                     elem_bytes                    = sizeof(uint16_t);
    bool                         enable_split_half             = true;
    bool                         enable_pdma_h2d_residual_fusion = true;
    bool                         enable_parallel_rank_slicing  = true;
    bool                         enable_nic_wide_accumulation  = true;
    double                       nic_base_latency_us           = 28.0;
    double                       nic_effective_gbps            = 210.0; // Effective from 2.1 Tbps raw
    ::ge::SplitHalfHardwareModel hw_model{};
};

struct AllReduceDecision {
    bool                 valid                       = false;
    AllReduceRoute       route                       = AllReduceRoute::BypassTp1;
    uint32_t             world_size                  = 1u;
    uint32_t             rows                        = 0u;
    uint32_t             hidden_dim                  = 0u;
    uint32_t             elem_bytes                  = sizeof(uint16_t);
    uint64_t             numel                       = 0ull;
    uint64_t             bytes_per_rank              = 0ull;
    uint64_t             shm_threshold_bytes         = kDefaultShmMaxBytesPerRank;
    bool                 is_bypass                   = false;
    bool                 uses_shm                    = false;
    bool                 uses_nic                    = false;
    bool                 split_half_overlap          = false;
    bool                 parallel_rank_sliced        = false;
    double               split_half_overlap_fraction = 0.0;
    double               estimated_serial_us         = 0.0;
    double               estimated_hidden_us         = 0.0;
    double               estimated_effective_us      = 0.0; // Strictly 0.0 for TP1 bypass
    PdmaH2dReductionMeta pdma_h2d_residual{};
    NetworkEdmaNicMeta   nic_edma{};
};

// Optional cross-rank barrier hook invoked during live per-rank SHM AllReduce.
using RankBarrierFn = std::function<bool(std::string* err_msg)>;

// ============================================================================
// HybridAllReduce Policy & Execution Engine
// ============================================================================

class HybridAllReduce {
public:
    explicit HybridAllReduce(const HybridAllReducePolicy& policy = {}) noexcept;

    const HybridAllReducePolicy& policy() const noexcept { return policy_; }
    void set_policy(const HybridAllReducePolicy& policy) noexcept { policy_ = policy; }

    // Attach optional non-owning HCCL C ABI binding + communicator for > threshold NIC routing.
    void attach_hccl_api(const HcclApi* hccl_api, void* hccl_comm = nullptr) noexcept {
        hccl_api_  = hccl_api;
        hccl_comm_ = hccl_comm;
    }

    bool has_live_hccl() const noexcept {
        return hccl_api_ != nullptr && hccl_api_->all_resolved() && hccl_comm_ != nullptr;
    }

    // Exact overflow-checked per-rank payload byte calculator.
    static bool checked_bytes_per_rank(uint32_t rows,
                                       uint32_t hidden_dim,
                                       uint32_t elem_bytes,
                                       uint64_t& out_bytes) noexcept;

    // Exact per-rank payload bytes (`rows * hidden_dim * elem_bytes`, 0 on overflow).
    static uint64_t compute_bytes_per_rank(uint32_t rows,
                                           uint32_t hidden_dim,
                                           uint32_t elem_bytes = sizeof(uint16_t)) noexcept;

    // Computes the disjoint element slice `[begin_elem, end_elem)` owned by `rank`.
    // Internal split boundaries are aligned to 64B cache lines (32 BF16 elems) or
    // 16-wide AVX-512 vectors when `total_numel` permits, eliminating false sharing.
    static RankSliceRange compute_rank_slice(uint32_t rank,
                                             uint32_t world_size,
                                             size_t total_numel) noexcept;

    // Estimates the fraction of serial FastArShm latency hidden by Split-Half MME overlap
    // in `[0.0, 1.0)`. Returns 0.0 for TP1, invalid shapes, or payloads exceeding threshold.
    double estimate_split_half_overlap_fraction(uint32_t world_size,
                                                uint32_t rows,
                                                uint32_t hidden_dim,
                                                uint32_t gemm_k = 0u,
                                                double mme_override_us = 0.0) const noexcept;

    // Selects collective route and emits exact hardware metadata for `[rows, hidden_dim]`.
    AllReduceDecision plan(uint32_t world_size,
                           uint32_t rows,
                           uint32_t hidden_dim,
                           uint32_t gemm_k = 0u,
                           bool fuse_residual_on_h2d = false,
                           double mme_override_us = 0.0) const noexcept;

    // Selects collective route directly from an exact per-rank byte count (e.g. 512 KiB vs 513 KiB).
    AllReduceDecision plan_for_bytes(uint32_t world_size,
                                     uint64_t bytes_per_rank,
                                     bool fuse_residual_on_h2d = false) const noexcept;

    // Single-rank slice reducer: reduces ONLY `[slice.begin_elem, slice.end_elem)` across
    // `rank_ptrs[0..world_size-1]` in canonical rank order via AVX-512 `FastArShmReducer`.
    // Bit-exact with full single-thread `FastArShmReducer::sum_bf16_n`.
    static bool reduce_bf16_rank_slice(const uint16_t* const* rank_ptrs,
                                       uint32_t world_size,
                                       uint32_t rank,
                                       size_t total_numel,
                                       uint16_t* out) noexcept;

    // Multi-rank parallel slice reducer: partitions `total_numel` across `world_size`
    // disjoint rank slices and reduces each slice concurrently (when `spawn_threads == true`
    // and `world_size >= 2`). Bit-exact vs single-thread `FastArShmReducer::sum_bf16_n`
    // across W={2,4,8}, R={1,8,16,32,64}, including ties-to-even, +/-inf, and NaN payloads.
    static bool reduce_bf16_slice_parallel(const uint16_t* const* rank_ptrs,
                                           uint32_t world_size,
                                           size_t total_numel,
                                           uint16_t* out,
                                           bool spawn_threads = true);

    // Executes a host-memory BF16 AllReduce following `policy_`:
    //   - BypassTp1: copies `rank_ptrs[0] -> out` if aliased differently (0 us no-op if in-place)
    //   - FastArShm*: executes parallel-slice or full AVX-512 reduction
    //   - ScaleUpNicHccl: fails closed with clear message directing caller to NIC transport
    bool execute_host_bf16(const uint16_t* const* rank_ptrs,
                           uint32_t world_size,
                           uint32_t rows,
                           uint32_t hidden_dim,
                           uint16_t* out,
                           AllReduceDecision* out_decision = nullptr,
                           bool spawn_threads = true,
                           std::string* err_msg = nullptr) const;

    // Fail-closed wrapper for live per-rank Direct-SCAL PDMA + SHM parallel-slice AllReduce.
    // Performs D2H -> `post_d2h_barrier` -> `reduce_bf16_rank_slice` -> `post_reduce_barrier` -> H2D.
    bool execute_live_shm_rank_bf16(::ge::DirectScalCard* card,
                                    uint32_t world_size,
                                    uint32_t rank,
                                    uint32_t rows,
                                    uint32_t hidden_dim,
                                    uint64_t dev_act_va,
                                    uint64_t local_shm_in_dev_va,
                                    uint64_t shared_shm_out_dev_va,
                                    const uint16_t* const* shm_rank_ptrs,
                                    uint16_t* shm_out_ptr,
                                    const RankBarrierFn& post_d2h_barrier,
                                    const RankBarrierFn& post_reduce_barrier,
                                    bool fuse_residual_on_h2d = false,
                                    double* out_elapsed_us = nullptr,
                                    std::string* err_msg = nullptr) const;

    // Fail-closed wrapper for live Scale-Up RoCEv2 NIC BF16 AllReduce via `HcclApi`.
    bool execute_live_nic_bf16(uint64_t send_dev_va,
                               uint64_t recv_dev_va,
                               size_t numel,
                               void* stream_handle,
                               std::string* err_msg = nullptr) const;

    // Fail-closed wrapper for live Scale-Up RoCEv2 NIC FP32 AllReduce via HcclApi.
    bool execute_live_nic_fp32(uint64_t send_dev_va,
                               uint64_t recv_dev_va,
                               size_t numel,
                               void* stream_handle,
                               std::string* err_msg = nullptr) const;

private:
    HybridAllReducePolicy policy_{};
    const HcclApi*        hccl_api_  = nullptr;
    void*                 hccl_comm_ = nullptr;
};

} // namespace banz
