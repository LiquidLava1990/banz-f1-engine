// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Hybrid AllReduce Policy & Parallel-Slice Execution Wrapper.

#include "banz/hybrid_allreduce.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace banz {

namespace {

inline void set_err(std::string* err_msg, const std::string& msg) {
    if (err_msg != nullptr) {
        *err_msg = msg;
    }
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (a == 0ull) ? v : ((v + a - 1ull) / a) * a;
}

// Clean-room C ABI signature matching Intel HCCL `hcclAllReduce`.
//   hcclResult_t hcclAllReduce(const void* sendbuff, void* recvbuff, size_t count,
//                              int datatype, int reduceOp, void* comm, void* stream);
// Existing BF16 binding value and reduction operation remain unchanged.
using FnHcclAllReduce = int (*)(const void*, void*, size_t, int, int, void*, void*);
inline constexpr int kHcclDtypeBfloat16 = 8;
inline constexpr int kHcclReduceSum     = 0;

bool execute_hccl_allreduce(const HcclApi* api,
                            void* comm,
                            uint64_t send_dev_va,
                            uint64_t recv_dev_va,
                            size_t numel,
                            int dtype,
                            void* stream_handle,
                            const char* operation,
                            std::string* err_msg) {
    if (numel == 0u) return true;
    if (api == nullptr || !api->all_resolved() || comm == nullptr) {
        set_err(err_msg, std::string(operation) + ": HcclApi or communicator not attached");
        return false;
    }
    if (send_dev_va == 0ull || recv_dev_va == 0ull) {
        set_err(err_msg, std::string(operation) + ": invalid send/recv device VA");
        return false;
    }
    static_assert(sizeof(FnHcclAllReduce) == sizeof(void*),
                  "POSIX LP64 function pointer size must match void* for dlsym binding");
    FnHcclAllReduce fn = nullptr;
    std::memcpy(&fn, &api->hcclAllReduce, sizeof(fn));
    if (fn == nullptr) {
        set_err(err_msg, std::string(operation) + ": hcclAllReduce symbol missing");
        return false;
    }
    const int rc = fn(reinterpret_cast<const void*>(static_cast<uintptr_t>(send_dev_va)),
                      reinterpret_cast<void*>(static_cast<uintptr_t>(recv_dev_va)),
                      numel, dtype, kHcclReduceSum, comm, stream_handle);
    if (rc != 0) {
        set_err(err_msg, std::string(operation) + ": hcclAllReduce failed rc=" + std::to_string(rc));
        return false;
    }
    return true;
}

double estimate_serial_shm_us(uint32_t world_size,
                              uint64_t bytes_per_rank,
                              bool parallel_rank_sliced,
                              const ::ge::SplitHalfHardwareModel& hw) noexcept {
    if (world_size <= 1u || bytes_per_rank == 0ull) {
        return 0.0;
    }
    const double b = static_cast<double>(bytes_per_rank);
    const double d2h_us = hw.pdma_launch_us + (b / (hw.pcie_d2h_gbps * 1e9)) * 1e6;
    const double h2d_us = hw.pdma_launch_us + (b / (hw.pcie_h2d_gbps * 1e9)) * 1e6;
    // When parallel rank slicing is enabled, each rank reduces only 1/world_size of the buffer.
    const double slice_factor = parallel_rank_sliced ? (1.0 / static_cast<double>(world_size)) : 1.0;
    const double reduce_bytes = b * static_cast<double>(world_size + 1u) * slice_factor;
    const double reduce_us    = (reduce_bytes / (hw.cpu_reduce_gbps * 1e9)) * 1e6;
    const double barrier_us   =
        2.0 * (hw.shm_barrier_base_us + hw.shm_barrier_per_rank_us * static_cast<double>(world_size));
    return d2h_us + reduce_us + barrier_us + h2d_us;
}

double estimate_nic_allreduce_us(uint32_t world_size,
                                 uint64_t bytes_per_rank,
                                 double base_us,
                                 double eff_gbps) noexcept {
    if (world_size <= 1u || bytes_per_rank == 0ull) {
        return 0.0;
    }
    const double ring_factor =
        2.0 * static_cast<double>(world_size - 1u) / static_cast<double>(world_size);
    const double bw_gbps = std::max(1.0, eff_gbps);
    const double xfer_us = (ring_factor * static_cast<double>(bytes_per_rank) / (bw_gbps * 1e9)) * 1e6;
    return base_us + xfer_us;
}

} // namespace

const char* allreduce_route_name(AllReduceRoute route) noexcept {
    switch (route) {
        case AllReduceRoute::BypassTp1:          return "BypassTp1";
        case AllReduceRoute::FastArShmSplitHalf: return "FastArShmSplitHalf";
        case AllReduceRoute::FastArShmSerial:    return "FastArShmSerial";
        case AllReduceRoute::ScaleUpNicHccl:     return "ScaleUpNicHccl";
    }
    return "UnknownAllReduceRoute";
}

bool PdmaH2dReductionMeta::apply_to_pdma_hdr(::ge::SchedCmdPdmaBatchTransferHdr& hdr,
                                             ::ge::SchedPdmaDir dir) const noexcept {
    if (!enabled) {
        hdr.reduction_ind   = 0u;
        hdr.reduction_op    = 0u;
        hdr.reduction_dtype = 0u;
        return true;
    }
    // Gaudi 2 Silicon Win #13 hardware invariant: PDMA inline reduction is H2D-only.
    if (dir != ::ge::kPdmaHost2Dev || !h2d_only_verified) {
        return false;
    }
    hdr.reduction_ind   = reduction_ind & 0x1u;
    hdr.reduction_op    = reduction_op & 0x3u;
    hdr.reduction_dtype = reduction_dtype & 0xFu;
    return true;
}

HybridAllReduce::HybridAllReduce(const HybridAllReducePolicy& policy) noexcept
    : policy_(policy) {}

bool HybridAllReduce::checked_bytes_per_rank(uint32_t rows,
                                             uint32_t hidden_dim,
                                             uint32_t elem_bytes,
                                             uint64_t& out_bytes) noexcept {
    out_bytes = 0ull;
    if (rows == 0u || hidden_dim == 0u || elem_bytes == 0u) {
        return true;
    }
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t h = static_cast<uint64_t>(hidden_dim);
    const uint64_t e = static_cast<uint64_t>(elem_bytes);
    if (r > std::numeric_limits<uint64_t>::max() / h) {
        return false;
    }
    const uint64_t numel = r * h;
    if (numel > std::numeric_limits<uint64_t>::max() / e) {
        return false;
    }
    out_bytes = numel * e;
    return true;
}

uint64_t HybridAllReduce::compute_bytes_per_rank(uint32_t rows,
                                                 uint32_t hidden_dim,
                                                 uint32_t elem_bytes) noexcept {
    uint64_t bytes = 0ull;
    return checked_bytes_per_rank(rows, hidden_dim, elem_bytes, bytes) ? bytes : 0ull;
}

RankSliceRange HybridAllReduce::compute_rank_slice(uint32_t rank,
                                                   uint32_t world_size,
                                                   size_t total_numel) noexcept {
    RankSliceRange range{};
    range.rank = rank;
    if (world_size == 0u || rank >= world_size || total_numel == 0u) {
        return range;
    }
    if (world_size == 1u) {
        range.begin_elem = 0u;
        range.end_elem   = total_numel;
        return range;
    }

    const size_t w = static_cast<size_t>(world_size);
    const size_t r = static_cast<size_t>(rank);

    // Choose the largest clean alignment that keeps every rank non-empty when possible:
    //   1) 64B cache line (32 BF16) to avoid inter-core false sharing
    //   2) 16-wide AVX-512 FP32 vector (16 BF16) for full ZMM throughput
    //   3) Exact element grain for tiny tensors
    size_t align = 1u;
    if (total_numel >= w * kCacheLineBf16AlignElems) {
        align = kCacheLineBf16AlignElems;
    } else if (total_numel >= w * kAvx512Bf16SliceAlignElems) {
        align = kAvx512Bf16SliceAlignElems;
    }

    if (align > 1u) {
        const size_t total_units = total_numel / align;
        const size_t base_units  = total_units / w;
        const size_t rem_units   = total_units % w;
        const size_t start_units = r * base_units + std::min(r, rem_units);
        const size_t end_units   = (r + 1u) * base_units + std::min(r + 1u, rem_units);
        range.begin_elem = start_units * align;
        range.end_elem   = (r + 1u == w) ? total_numel : (end_units * align);
        return range;
    }

    const size_t base = total_numel / w;
    const size_t rem  = total_numel % w;
    range.begin_elem  = r * base + std::min(r, rem);
    range.end_elem    = (r + 1u) * base + std::min(r + 1u, rem);
    return range;
}

double HybridAllReduce::estimate_split_half_overlap_fraction(uint32_t world_size,
                                                             uint32_t rows,
                                                             uint32_t hidden_dim,
                                                             uint32_t gemm_k,
                                                             double mme_override_us) const noexcept {
    if (!policy_.enable_split_half || !::ge::is_valid_world_size(world_size) || world_size < 2u) {
        return 0.0;
    }
    if (rows == 0u || hidden_dim == 0u || policy_.elem_bytes == 0u) {
        return 0.0;
    }
    uint64_t bytes_per_rank = 0ull;
    if (!checked_bytes_per_rank(rows, hidden_dim, policy_.elem_bytes, bytes_per_rank) ||
        bytes_per_rank == 0ull || bytes_per_rank > policy_.shm_max_bytes_per_rank) {
        return 0.0;
    }

    // Prefer exact Gaudi 2 SplitHalfAllReducePlan micro-pipeline model when within its bounds.
    ::ge::SplitHalfConfig sh_cfg{};
    sh_cfg.world_size      = world_size;
    sh_cfg.rows            = rows;
    sh_cfg.hidden_dim      = hidden_dim;
    sh_cfg.gemm_k          = (gemm_k > 0u) ? gemm_k : hidden_dim;
    sh_cfg.elem_bytes      = policy_.elem_bytes;
    sh_cfg.dev_base_addr   = 0x0000001000010000ULL; // 128B-aligned reference SRAM VA
    sh_cfg.host_shm_base   = 0x0000004000000000ULL; // 128B-aligned reference SHM VA
    sh_cfg.mme_override_us = mme_override_us;

    ::ge::SplitHalfAllReducePlan sh_plan;
    if (::ge::SplitHalfAllReducePlan::build(sh_cfg, sh_plan, policy_.hw_model)) {
        return std::clamp(sh_plan.estimate().ar_hidden_fraction, 0.0, 0.99);
    }

    // Fallback estimator when custom `shm_max_bytes_per_rank` or `rows > kFastArMaxRows`
    // is configured, provided the output can be split cleanly into two 128B-aligned halves.
    const uint32_t align_elems =
        static_cast<uint32_t>(std::max<uint64_t>(1ull, ::ge::kSramAlignBytes / policy_.elem_bytes));
    if (hidden_dim < 2u * align_elems) {
        return 0.0;
    }
    const uint64_t half_bytes = bytes_per_rank / 2ull;
    const double serial_ar_us =
        estimate_serial_shm_us(world_size, bytes_per_rank, policy_.enable_parallel_rank_slicing, policy_.hw_model);
    if (serial_ar_us <= 0.0) {
        return 0.0;
    }
    const double k_dim  = static_cast<double>((gemm_k > 0u) ? gemm_k : hidden_dim);
    const double h_half = static_cast<double>(hidden_dim) * 0.5;
    const double half_w_bytes = k_dim * h_half * static_cast<double>(policy_.elem_bytes);
    const double half_flops   = 2.0 * static_cast<double>(rows) * k_dim * h_half;
    const double half_mme_us  = (mme_override_us > 0.0)
                                    ? (0.5 * mme_override_us)
                                    : std::max((half_flops / (policy_.hw_model.mme_effective_tflops * 1e12)) * 1e6,
                                               (half_w_bytes / (policy_.hw_model.hbm_effective_gbps * 1e9)) * 1e6);
    const double half_d2h_red_us =
        policy_.hw_model.pdma_launch_us +
        (static_cast<double>(half_bytes) / (policy_.hw_model.pcie_d2h_gbps * 1e9)) * 1e6;
    const double hidden_us = std::min(half_mme_us, half_d2h_red_us);
    return std::clamp(hidden_us / serial_ar_us, 0.0, 0.5);
}

AllReduceDecision HybridAllReduce::plan(uint32_t world_size,
                                        uint32_t rows,
                                        uint32_t hidden_dim,
                                        uint32_t gemm_k,
                                        bool fuse_residual_on_h2d,
                                        double mme_override_us) const noexcept {
    AllReduceDecision d{};
    d.world_size          = world_size;
    d.rows                = rows;
    d.hidden_dim          = hidden_dim;
    d.elem_bytes          = policy_.elem_bytes;
    d.shm_threshold_bytes = policy_.shm_max_bytes_per_rank;

    if (!::ge::is_valid_world_size(world_size) || policy_.elem_bytes == 0u) {
        d.valid = false;
        return d;
    }

    uint64_t bytes = 0ull;
    if (!checked_bytes_per_rank(rows, hidden_dim, policy_.elem_bytes, bytes)) {
        d.valid = false;
        return d;
    }

    d.valid          = true;
    d.numel          = static_cast<uint64_t>(rows) * static_cast<uint64_t>(hidden_dim);
    d.bytes_per_rank = bytes;

    // TP == 1 (or zero payload): instant zero-overhead bypass (0 us).
    if (world_size == 1u || bytes == 0ull) {
        d.route                  = AllReduceRoute::BypassTp1;
        d.is_bypass              = true;
        d.estimated_serial_us    = 0.0;
        d.estimated_hidden_us    = 0.0;
        d.estimated_effective_us = 0.0;
        return d;
    }

    // Decode / small-batch path: <= shm_max_bytes_per_rank (default 512 KiB/rank).
    if (bytes <= policy_.shm_max_bytes_per_rank) {
        d.uses_shm             = true;
        d.parallel_rank_sliced = policy_.enable_parallel_rank_slicing;

        const bool want_pdma_fuse =
            fuse_residual_on_h2d && policy_.enable_pdma_h2d_residual_fusion &&
            (policy_.elem_bytes == sizeof(uint16_t));
        if (want_pdma_fuse) {
            d.pdma_h2d_residual.enabled           = true;
            d.pdma_h2d_residual.reduction_ind     = 1u;
            d.pdma_h2d_residual.reduction_op      = kPdmaReductionOpAdd;
            d.pdma_h2d_residual.reduction_dtype   = kPdmaReductionDtypeBf16;
            d.pdma_h2d_residual.h2d_only_verified = true;
        }

        const double serial_us =
            estimate_serial_shm_us(world_size, bytes, d.parallel_rank_sliced, policy_.hw_model);
        const double overlap_frac =
            estimate_split_half_overlap_fraction(world_size, rows, hidden_dim, gemm_k, mme_override_us);

        d.estimated_serial_us = serial_us;
        if (policy_.enable_split_half && overlap_frac > 0.0) {
            d.route                       = AllReduceRoute::FastArShmSplitHalf;
            d.split_half_overlap          = true;
            d.split_half_overlap_fraction = overlap_frac;
            d.estimated_hidden_us         = serial_us * overlap_frac;
            d.estimated_effective_us      = std::max(0.5, serial_us - d.estimated_hidden_us);
        } else {
            d.route                       = AllReduceRoute::FastArShmSerial;
            d.split_half_overlap          = false;
            d.split_half_overlap_fraction = 0.0;
            d.estimated_hidden_us         = 0.0;
            d.estimated_effective_us      = serial_us;
        }
        return d;
    }

    // Prefill / large-batch path: > shm_max_bytes_per_rank -> 2.1 Tbps Scale-Up RoCEv2 NIC.
    d.route                       = AllReduceRoute::ScaleUpNicHccl;
    d.uses_nic                    = true;
    d.split_half_overlap          = false;
    d.parallel_rank_sliced        = false;
    d.split_half_overlap_fraction = 0.0;
    d.estimated_serial_us =
        estimate_nic_allreduce_us(world_size, bytes, policy_.nic_base_latency_us, policy_.nic_effective_gbps);
    d.estimated_hidden_us    = 0.0;
    d.estimated_effective_us = d.estimated_serial_us;

    d.nic_edma.enabled              = true;
    d.nic_edma.wide_accumulation    = policy_.enable_nic_wide_accumulation;
    d.nic_edma.nic_links            = kGaudi2ScaleUpNicLinks;
    d.nic_edma.aggregate_tbps       = kGaudi2ScaleUpNicTbps;
    d.nic_edma.network_edma_engines = kGaudi2NetworkEdmaEngines;
    d.nic_edma.edma_engine_name     = "network_edma_0";
    d.nic_edma.transport_library    = "libhcl.so";
    d.nic_edma.zero_host_sfg_chain  = true;
    return d;
}

AllReduceDecision HybridAllReduce::plan_for_bytes(uint32_t world_size,
                                                  uint64_t bytes_per_rank,
                                                  bool fuse_residual_on_h2d) const noexcept {
    const uint32_t eb = (policy_.elem_bytes > 0u) ? policy_.elem_bytes : static_cast<uint32_t>(sizeof(uint16_t));
    if (bytes_per_rank == 0ull) {
        return plan(world_size, 0u, 0u, 0u, fuse_residual_on_h2d, 0.0);
    }

    // Factor `bytes_per_rank` directly without losing odd byte boundaries (e.g., 512 KiB vs 513 KiB).
    AllReduceDecision d{};
    d.world_size          = world_size;
    d.elem_bytes          = eb;
    d.numel               = bytes_per_rank / eb;
    d.bytes_per_rank      = bytes_per_rank;
    d.shm_threshold_bytes = policy_.shm_max_bytes_per_rank;

    if (!::ge::is_valid_world_size(world_size) || policy_.elem_bytes == 0u) {
        d.valid = false;
        return d;
    }
    d.valid = true;

    if (world_size == 1u) {
        d.route     = AllReduceRoute::BypassTp1;
        d.is_bypass = true;
        return d;
    }

    // Derive representative [rows, hidden_dim] when exact multiple of 256B so split-half model engages.
    if (bytes_per_rank <= policy_.shm_max_bytes_per_rank) {
        const uint32_t ref_hidden = 4096u;
        const uint64_t row_bytes  = static_cast<uint64_t>(ref_hidden) * eb;
        if ((bytes_per_rank % row_bytes) == 0ull && (bytes_per_rank / row_bytes) <= ::ge::kFastArMaxRows) {
            return plan(world_size,
                        static_cast<uint32_t>(bytes_per_rank / row_bytes),
                        ref_hidden,
                        ref_hidden,
                        fuse_residual_on_h2d,
                        0.0);
        }
        d.rows                 = 1u;
        d.hidden_dim           = static_cast<uint32_t>(std::min<uint64_t>(d.numel, 0xFFFFFFFFull));
        d.uses_shm             = true;
        d.parallel_rank_sliced = policy_.enable_parallel_rank_slicing;
        if (fuse_residual_on_h2d && policy_.enable_pdma_h2d_residual_fusion && eb == sizeof(uint16_t)) {
            d.pdma_h2d_residual.enabled           = true;
            d.pdma_h2d_residual.reduction_ind     = 1u;
            d.pdma_h2d_residual.reduction_op      = kPdmaReductionOpAdd;
            d.pdma_h2d_residual.reduction_dtype   = kPdmaReductionDtypeBf16;
            d.pdma_h2d_residual.h2d_only_verified = true;
        }
        const double serial_us =
            estimate_serial_shm_us(world_size, bytes_per_rank, d.parallel_rank_sliced, policy_.hw_model);
        d.estimated_serial_us = serial_us;
        const bool can_split =
            policy_.enable_split_half &&
            (bytes_per_rank >= 2ull * ::ge::kSramAlignBytes) &&
            ((bytes_per_rank % (2ull * ::ge::kSramAlignBytes)) == 0ull);
        if (can_split) {
            const uint32_t h_fit = static_cast<uint32_t>(align_up_u64(d.hidden_dim, 128u));
            const double frac =
                estimate_split_half_overlap_fraction(world_size, 1u, std::min(d.hidden_dim, h_fit), 0u, 0.0);
            d.route                       = (frac > 0.0) ? AllReduceRoute::FastArShmSplitHalf
                                                         : AllReduceRoute::FastArShmSerial;
            d.split_half_overlap          = (frac > 0.0);
            d.split_half_overlap_fraction = frac;
            d.estimated_hidden_us         = serial_us * frac;
            d.estimated_effective_us      = std::max(0.5, serial_us - d.estimated_hidden_us);
        } else {
            d.route                  = AllReduceRoute::FastArShmSerial;
            d.estimated_effective_us = serial_us;
        }
        return d;
    }

    d.route                       = AllReduceRoute::ScaleUpNicHccl;
    d.uses_nic                    = true;
    d.estimated_serial_us =
        estimate_nic_allreduce_us(world_size, bytes_per_rank, policy_.nic_base_latency_us, policy_.nic_effective_gbps);
    d.estimated_effective_us        = d.estimated_serial_us;
    d.nic_edma.enabled              = true;
    d.nic_edma.wide_accumulation    = policy_.enable_nic_wide_accumulation;
    d.nic_edma.nic_links            = kGaudi2ScaleUpNicLinks;
    d.nic_edma.aggregate_tbps       = kGaudi2ScaleUpNicTbps;
    d.nic_edma.network_edma_engines = kGaudi2NetworkEdmaEngines;
    d.nic_edma.edma_engine_name     = "network_edma_0";
    d.nic_edma.transport_library    = "libhcl.so";
    d.nic_edma.zero_host_sfg_chain  = true;
    return d;
}

bool HybridAllReduce::reduce_bf16_rank_slice(const uint16_t* const* rank_ptrs,
                                             uint32_t world_size,
                                             uint32_t rank,
                                             size_t total_numel,
                                             uint16_t* out) noexcept {
    if (rank_ptrs == nullptr || out == nullptr) {
        return false;
    }
    if (world_size == 0u || world_size > ::ge::kMaxWorldSize || rank >= world_size) {
        return false;
    }
    for (uint32_t r = 0u; r < world_size; ++r) {
        if (rank_ptrs[r] == nullptr) {
            return false;
        }
    }
    if (total_numel == 0u) {
        return true;
    }

    const RankSliceRange slice = compute_rank_slice(rank, world_size, total_numel);
    const size_t count = slice.count();
    if (count == 0u) {
        return true;
    }

    if (world_size == 1u) {
        if (out + slice.begin_elem != rank_ptrs[0] + slice.begin_elem) {
            std::memcpy(out + slice.begin_elem,
                        rank_ptrs[0] + slice.begin_elem,
                        count * sizeof(uint16_t));
        }
        return true;
    }

    std::array<const uint16_t*, ::ge::kMaxWorldSize> shifted{};
    for (uint32_t r = 0u; r < world_size; ++r) {
        shifted[r] = rank_ptrs[r] + slice.begin_elem;
    }
    ::ge::FastArShmReducer::sum_bf16_n(shifted.data(), world_size, count, out + slice.begin_elem);
    return true;
}

bool HybridAllReduce::reduce_bf16_slice_parallel(const uint16_t* const* rank_ptrs,
                                                 uint32_t world_size,
                                                 size_t total_numel,
                                                 uint16_t* out,
                                                 bool spawn_threads) {
    if (rank_ptrs == nullptr || out == nullptr) {
        return false;
    }
    if (world_size == 0u || world_size > ::ge::kMaxWorldSize) {
        return false;
    }
    for (uint32_t r = 0u; r < world_size; ++r) {
        if (rank_ptrs[r] == nullptr) {
            return false;
        }
    }
    if (total_numel == 0u) {
        return true;
    }
    if (world_size == 1u) {
        if (out != rank_ptrs[0]) {
            std::memcpy(out, rank_ptrs[0], total_numel * sizeof(uint16_t));
        }
        return true;
    }

    if (!spawn_threads) {
        for (uint32_t r = 0u; r < world_size; ++r) {
            if (!reduce_bf16_rank_slice(rank_ptrs, world_size, r, total_numel, out)) {
                return false;
            }
        }
        return true;
    }

    std::vector<std::thread> workers;
    workers.reserve(world_size - 1u);
    std::array<uint8_t, ::ge::kMaxWorldSize> ok_flags{};

    for (uint32_t r = 1u; r < world_size; ++r) {
        workers.emplace_back([rank_ptrs, world_size, r, total_numel, out, &ok_flags]() {
            ok_flags[r] = reduce_bf16_rank_slice(rank_ptrs, world_size, r, total_numel, out) ? 1u : 0u;
        });
    }
    ok_flags[0] = reduce_bf16_rank_slice(rank_ptrs, world_size, 0u, total_numel, out) ? 1u : 0u;

    for (std::thread& t : workers) {
        t.join();
    }

    for (uint32_t r = 0u; r < world_size; ++r) {
        if (ok_flags[r] == 0u) {
            return false;
        }
    }
    return true;
}

bool HybridAllReduce::execute_host_bf16(const uint16_t* const* rank_ptrs,
                                        uint32_t world_size,
                                        uint32_t rows,
                                        uint32_t hidden_dim,
                                        uint16_t* out,
                                        AllReduceDecision* out_decision,
                                        bool spawn_threads,
                                        std::string* err_msg) const {
    const AllReduceDecision dec = plan(world_size, rows, hidden_dim, 0u, false, 0.0);
    if (out_decision != nullptr) {
        *out_decision = dec;
    }
    if (!dec.valid) {
        set_err(err_msg, "HybridAllReduce: invalid world_size or payload overflow");
        return false;
    }
    if (dec.bytes_per_rank == 0ull) {
        return true;
    }
    if (rank_ptrs == nullptr || out == nullptr) {
        set_err(err_msg, "HybridAllReduce: null input or output pointer");
        return false;
    }

    if (dec.route == AllReduceRoute::BypassTp1) {
        if (rank_ptrs[0] == nullptr) {
            set_err(err_msg, "HybridAllReduce: null rank_ptrs[0] on TP1 bypass");
            return false;
        }
        if (out != rank_ptrs[0]) {
            std::memcpy(out, rank_ptrs[0], static_cast<size_t>(dec.numel) * sizeof(uint16_t));
        }
        return true;
    }

    if (dec.route == AllReduceRoute::ScaleUpNicHccl) {
        set_err(err_msg,
                "HybridAllReduce: payload (" + std::to_string(dec.bytes_per_rank) +
                    " B/rank) exceeds shm_max_bytes_per_rank (" +
                    std::to_string(dec.shm_threshold_bytes) +
                    " B/rank); route to ScaleUpNicHccl");
        return false;
    }

    if (dec.parallel_rank_sliced) {
        if (!reduce_bf16_slice_parallel(
                rank_ptrs, world_size, static_cast<size_t>(dec.numel), out, spawn_threads)) {
            set_err(err_msg, "HybridAllReduce: parallel slice BF16 reduction failed");
            return false;
        }
        return true;
    }

    for (uint32_t r = 0u; r < world_size; ++r) {
        if (rank_ptrs[r] == nullptr) {
            set_err(err_msg, "HybridAllReduce: null rank partial pointer at rank " + std::to_string(r));
            return false;
        }
    }
    ::ge::FastArShmReducer::sum_bf16_n(rank_ptrs, world_size, static_cast<size_t>(dec.numel), out);
    return true;
}

bool HybridAllReduce::execute_live_shm_rank_bf16(::ge::DirectScalCard* card,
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
                                                 bool fuse_residual_on_h2d,
                                                 double* out_elapsed_us,
                                                 std::string* err_msg) const {
    const AllReduceDecision dec = plan(world_size, rows, hidden_dim, 0u, fuse_residual_on_h2d, 0.0);
    if (!dec.valid) {
        set_err(err_msg, "HybridAllReduce::execute_live_shm_rank_bf16: invalid decision");
        return false;
    }
    if (dec.is_bypass) {
        if (out_elapsed_us != nullptr) {
            *out_elapsed_us = 0.0;
        }
        return true;
    }
    if (!dec.uses_shm) {
        set_err(err_msg, "HybridAllReduce::execute_live_shm_rank_bf16: payload requires ScaleUpNicHccl");
        return false;
    }
    if (card == nullptr || !card->is_open()) {
        set_err(err_msg, "HybridAllReduce::execute_live_shm_rank_bf16: DirectScalCard is null or closed");
        return false;
    }
    if (rank >= world_size || dev_act_va == 0ull || local_shm_in_dev_va == 0ull ||
        shared_shm_out_dev_va == 0ull || shm_rank_ptrs == nullptr || shm_out_ptr == nullptr) {
        set_err(err_msg, "HybridAllReduce::execute_live_shm_rank_bf16: invalid VA, rank, or SHM pointers");
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();

    if (!card->memcpy_d2h(local_shm_in_dev_va, dev_act_va, dec.bytes_per_rank, nullptr, err_msg)) {
        return false;
    }
    if (post_d2h_barrier && !post_d2h_barrier(err_msg)) {
        return false;
    }
    if (dec.parallel_rank_sliced) {
        if (!reduce_bf16_rank_slice(
                shm_rank_ptrs, world_size, rank, static_cast<size_t>(dec.numel), shm_out_ptr)) {
            set_err(err_msg, "HybridAllReduce::execute_live_shm_rank_bf16: rank slice reduction failed");
            return false;
        }
    } else if (rank == 0u) {
        ::ge::FastArShmReducer::sum_bf16_n(
            shm_rank_ptrs, world_size, static_cast<size_t>(dec.numel), shm_out_ptr);
    }
    if (post_reduce_barrier && !post_reduce_barrier(err_msg)) {
        return false;
    }
    if (!card->memcpy_h2d(dev_act_va, shared_shm_out_dev_va, dec.bytes_per_rank, nullptr, err_msg)) {
        return false;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (out_elapsed_us != nullptr) {
        *out_elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return true;
}

bool HybridAllReduce::execute_live_nic_bf16(uint64_t send_dev_va,
                                            uint64_t recv_dev_va,
                                            size_t numel,
                                            void* stream_handle,
                                            std::string* err_msg) const {
    return execute_hccl_allreduce(hccl_api_, hccl_comm_, send_dev_va, recv_dev_va, numel,
                                  kHcclDtypeBfloat16, stream_handle,
                                  "HybridAllReduce::execute_live_nic_bf16", err_msg);
}

bool HybridAllReduce::execute_live_nic_fp32(uint64_t send_dev_va,
                                            uint64_t recv_dev_va,
                                            size_t numel,
                                            void* stream_handle,
                                            std::string* err_msg) const {
    return execute_hccl_allreduce(hccl_api_, hccl_comm_, send_dev_va, recv_dev_va, numel,
                                  kHcclDtypeFloat32, stream_handle,
                                  "HybridAllReduce::execute_live_nic_fp32", err_msg);
}

} // namespace banz
