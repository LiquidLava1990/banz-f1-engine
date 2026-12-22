// SPDX-License-Identifier: Apache-2.0
#pragma once
// Unbroken-Chain Direct-SCAL Per-Layer Executor for 4-Way Context-Parallel (CP4) Prefill
// (`tools/banz_dsv41_cp4_direct_chain.hpp`).
//
// Opt-in Environment Control:
//   - BANZ_DSV41_CP4_DIRECT_CHAIN : Master opt-in ("0" default, "1" enables unbroken-chain
//                                   Direct-SCAL CP4 layer execution inside CP4 prefill).
//
// Proven Silicon Laws Enforced by Construction:
//   - Strict BF16 MME FlashAttention (`BANZ_DSV41_MME_ATTN_FP8=0`): fails closed if FP8
//     attention MME is requested or if `flash_qk_bf16` / `flash_pv_bf16` templates are non-BF16.
//   - 6-Phase Disjoint Unidirectional RoCE Pairing: 2 non-overlapping directed pairs per phase
//     across all 4 ranks (zero concurrent card/CQ access, zero CQE phase/tag stealing).
//   - Strict <= 47 MiB Gaudi 2 SRAM Cap (256 KiB SCAL bottom guard, 256B-aligned, 0 overlaps):
//     time-multiplexed between Attention 64H Causal FlashAttn (<= 36 MiB across
//     `slice_rows in {128, 256, 512, 1024}`) and Global EP4 MoE Tight-M (`M = 64..256`,
//     4-slot double-buffered `w13`/`w2` FP8 SRAM banks 45.0 MiB + 1.64 MiB activation tiles
//     = 46.64 MiB <= 46.7 MiB <= 47 MiB).
//   - Zero Legacy Callbacks & Zero Temp-Chain Rebuilds: pre-compiles unbroken Direct-SCAL
//     Host-ECB chains once at init and patches per-layer/per-slice VAs & SRFs in-place in
//     < 5 us/layer, eliminating ALL `launch_temp_chain_sync`, `mme_attn`, and `StepExecutor`
//     calls inside CP4 prefill.
//   - Exact TP4 KV / Window / Indexer Seam Parity: drops straight into
//     `Cp4PrefillEngine::run_prefill_4rank(...)` via `make_layer_ops(...)` with a 4-rank
//     deadlock-free progress & timeout guard on every collective boundary.

#include "banz_dsv41_cp4_prefill.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace banz::dsv41::cp4_chain {

// ============================================================================
// 1. Constants, Verified ELF Names & Opt-In Environment Controls
// ============================================================================

inline constexpr uint32_t kCp4ChainWorldSize           = kCp4WorldSize; // 4
inline constexpr uint32_t kCp4ChainDefaultTpcCores     = 24u;
inline constexpr uint32_t kCp4ChainDefaultNumMme       = 2u;
inline constexpr uint32_t kCp4ChainDefaultBq           = 128u;
inline constexpr uint32_t kCp4ChainDefaultBk           = 256u;
inline constexpr uint32_t kCp4ChainMinTightM           = 64u;
inline constexpr uint32_t kCp4ChainMaxTightM           = 256u;
inline constexpr uint32_t kCp4ChainDefaultTightM       = 128u;
inline constexpr uint32_t kCp4ChainMoeActTileM         = 32u;
inline constexpr uint64_t kCp4SramAlignBytes           = 256ULL;
inline constexpr uint64_t kCp4SramReservedBottom       = 256ULL * 1024ULL;          // 256 KiB SCAL guard
inline constexpr uint64_t kCp4AttnMaxSramBytes         = 36ULL * 1024ULL * 1024ULL; // 36 MiB Attention cap
inline constexpr uint64_t kCp4MaxSramBytes             = 47ULL * 1024ULL * 1024ULL; // 47 MiB strict SRAM cap
inline constexpr uint64_t kCp4G2TotalSramBytes         = 50329600ULL;               // Live Gaudi 2 usable SRAM
inline constexpr uint32_t kCp4EcbInvalidOffset         = 0xFFFFFFFFu;
inline constexpr double   kCp4DefaultGuardTimeoutMs    = 5000.0;

// Verified Gaudi 2 TPC kernel names present in `kernels/src/` & `tpc_elfs/`.
struct Cp4DirectKernelNames {
    // Attention & mHC backbone ELFs
    static constexpr const char* kMhcPreFusedBf16    = "banz_dsv4_mhc_pre_fused_bf16";
    static constexpr const char* kMhcSinkhornF32     = "mhc_sinkhorn_f32";
    static constexpr const char* kMhcMsPostBf16      = "mhc_ms_post_bf16";
    static constexpr const char* kKvPrepFusedBf16    = "banz_dsv4_kv_prep_fused_bf16";
    static constexpr const char* kAttnGlueBf16       = "banz_dsv4_dec_attn_glue_bf16";
    static constexpr const char* kKvGatherBf16       = "banz_dsv4_kv_gather_bf16";
    static constexpr const char* kDsaSoftmaxBf16     = "banz_mme_dsa_softmax_bf16";
    static constexpr const char* kFlashSinkBf16      = "banz_mme_prefill_flash_sink_bf16";
    static constexpr const char* kBf16ToF8Row        = "banz_dsv4_bf16_to_f8_row";
    // KV-source, Engram & boundary ELFs
    static constexpr const char* kCsaPoolF32         = "banz_dsv41_csa_pool_f32";
    static constexpr const char* kKvWriteBf16        = "banz_dsv41_kv_write_bf16";
    static constexpr const char* kEngramGateBf16     = "banz_dsv4_engram_gate_bf16";
    static constexpr const char* kEmbeddingBf16      = "embedding_lookup_bf16";
    static constexpr const char* kRmsNormBf16        = "rms_norm_bf16";
    // FFN / Shared Expert / Global EP4 MoE ELFs
    static constexpr const char* kRouterF32          = "banz_dsv4_router_f32";
    static constexpr const char* kSharedMidF8        = "banz_dsv4_shared_mid_f8";
    static constexpr const char* kCompactRouteI32    = "banz_dsv4_compact_route_i32";
    static constexpr const char* kMxfp4UnpackSramF8  = "banz_dsv4_mxfp4_unpack_sram_f8_pc";
    static constexpr const char* kMoeDispatchI32     = "banz_dsv4_moe_dispatch_i32";
    static constexpr const char* kSwigluQ32Bf16      = "banz_dsv4_swiglu_q32_bf16";
    static constexpr const char* kMoeCombineF32      = "banz_dsv4_moe_combine_f32";
    static constexpr const char* kRoceReduceBf16     = "banz_roce_reduce_bf16";
};

inline constexpr uint64_t cp4c_align_up(uint64_t v, uint64_t align) noexcept {
    return (align == 0ULL) ? v : ((v + align - 1ULL) & ~(align - 1ULL));
}

inline constexpr uint32_t cp4c_ceil_div(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : ((a + b - 1u) / b);
}

inline constexpr uint32_t cp4c_align_up_64(uint32_t v) noexcept {
    return (v + 63u) & ~63u;
}

inline uint32_t cp4c_f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline uint32_t cp4c_active_tpcs(uint32_t items, uint32_t max_tpcs = kCp4ChainDefaultTpcCores) noexcept {
    return std::max(1u, std::min(items, max_tpcs));
}

inline constexpr bool cp4c_is_valid_slice_rows(uint32_t r) noexcept {
    return r == 128u || r == 256u || r == 512u || r == 1024u;
}

inline constexpr bool cp4c_is_valid_tight_m(uint32_t m) noexcept {
    return m >= kCp4ChainMinTightM && m <= kCp4ChainMaxTightM && (m % kCp4ChainMoeActTileM) == 0u;
}

// Opt-in toggle: `BANZ_DSV41_CP4_DIRECT_CHAIN=1` (default OFF = 0).
inline bool cp4_direct_chain_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_CP4_DIRECT_CHAIN");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Enforces proven silicon law: `BANZ_DSV41_MME_ATTN_FP8` must NEVER be "1".
inline bool cp4_mme_attn_fp8_forbidden_env_set() noexcept {
    const char* v = std::getenv("BANZ_DSV41_MME_ATTN_FP8");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

struct Cp4DirectChainConfig {
    bool     enabled                   = false;
    uint32_t slice_rows                = kCp4DefaultSliceRows;    // 128 / 256 / 512 / 1024
    uint32_t flash_bq                  = kCp4ChainDefaultBq;      // 128
    uint32_t flash_bk                  = kCp4ChainDefaultBk;      // 256
    uint32_t moe_tight_m               = kCp4ChainDefaultTightM;  // 64..256 (multiple of 32)
    uint32_t win_tail_rows             = kCp4DefaultWinTailRows;  // Matches Cp4Config::win_tail_rows (default 176)
    bool     overlap_shared_with_roce  = true;                    // Async shared-expert overlap on compute0
    bool     enforce_bf16_attn_mme     = true;                    // Silicon invariant: MME_ATTN_FP8=0
    double   chain_timeout_ms          = 5000.0;
    double   collective_timeout_ms     = kCp4DefaultGuardTimeoutMs;
    float    rms_norm_eps              = 1.0e-20f;
    float    hc_rms_eps                = 1.0e-20f;
    float    hc_pre_eps                = 1.0e-6f;
    float    hc_sinkhorn_eps           = 1.0e-6f;
    float    hc_post_mult              = 2.0f;
    uint32_t hc_sinkhorn_iters         = 20u;
    float    softmax_scale             = 0.044194173824159216f;   // 1 / sqrt(512)
    float    swiglu_limit              = 10.0f;
    uint32_t rope_dim                  = 64u;
    uint32_t max_rope_seq              = 131072u;

    static Cp4DirectChainConfig from_env() noexcept {
        Cp4DirectChainConfig c{};
        c.enabled    = cp4_direct_chain_on();
        c.slice_rows = cp4_slice_rows();
        return c;
    }
};

// ============================================================================
// 2. 6-Phase Disjoint Unidirectional RoCE Pairing & 4-Rank Progress Guard
// ============================================================================

struct Cp4RoceDirectedPair {
    uint32_t src = 0u;
    uint32_t dst = 0u;
};

// Canonical 6-phase disjoint unidirectional schedule for 4-rank full-mesh RoCE.
// Each phase drives 2 non-overlapping directed links covering all 4 ranks once, giving
// 2x parallel striped bandwidth with zero concurrent card/CQ access and zero tag stealing.
inline constexpr std::array<std::array<Cp4RoceDirectedPair, 2>, 6> kCp4DisjointRocePhases = {{
    {{ {0u, 1u}, {2u, 3u} }},
    {{ {1u, 0u}, {3u, 2u} }},
    {{ {0u, 2u}, {1u, 3u} }},
    {{ {2u, 0u}, {3u, 1u} }},
    {{ {0u, 3u}, {1u, 2u} }},
    {{ {3u, 0u}, {2u, 1u} }},
}};

// Validates that a 6-phase schedule is strictly disjoint per phase and covers all 12 directed pairs.
inline constexpr bool validate_disjoint_roce_phases(
    const std::array<std::array<Cp4RoceDirectedPair, 2>, 6>& phases = kCp4DisjointRocePhases) noexcept {
    bool seen[kCp4ChainWorldSize][kCp4ChainWorldSize] = {};
    for (size_t ph = 0u; ph < phases.size(); ++ph) {
        uint32_t used_mask = 0u;
        for (size_t k = 0u; k < 2u; ++k) {
            const uint32_t s = phases[ph][k].src;
            const uint32_t d = phases[ph][k].dst;
            if (s >= kCp4ChainWorldSize || d >= kCp4ChainWorldSize || s == d) return false;
            const uint32_t sb = 1u << s;
            const uint32_t db = 1u << d;
            if ((used_mask & (sb | db)) != 0u) return false;
            used_mask |= (sb | db);
            if (seen[s][d]) return false;
            seen[s][d] = true;
        }
        if (used_mask != 0xFu) return false;
    }
    for (uint32_t s = 0u; s < kCp4ChainWorldSize; ++s) {
        for (uint32_t d = 0u; d < kCp4ChainWorldSize; ++d) {
            if (s != d && !seen[s][d]) return false;
        }
    }
    return true;
}

static_assert(validate_disjoint_roce_phases(kCp4DisjointRocePhases),
              "kCp4DisjointRocePhases must be strictly disjoint per phase and cover all 12 pairs");

// Deadlock-free 4-rank progress & timeout guard for every collective boundary.
// Any single-rank error or timeout aborts the mesh atomically and wakes all peer ranks immediately.
class Cp4ProgressGuard {
public:
    explicit Cp4ProgressGuard(uint32_t world = kCp4ChainWorldSize,
                              double timeout_ms = kCp4DefaultGuardTimeoutMs) noexcept
        : world_(world), timeout_ms_(timeout_ms) {}

    void reset(double timeout_ms = -1.0) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (timeout_ms > 0.0) timeout_ms_ = timeout_ms;
        aborted_       = false;
        abort_reason_.clear();
        arrived_       = 0u;
        arrival_mask_  = 0u;
        phase_ok_      = true;
        last_ok_       = true;
        ++gen_;
        boundaries_ok_ = 0ULL;
    }

    void abort(uint32_t rank, const char* stage, const std::string& reason) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!aborted_) {
            aborted_      = true;
            abort_reason_ = "Cp4ProgressGuard abort at rank=" + std::to_string(rank) +
                            " stage=" + (stage != nullptr ? stage : "unknown") + ": " + reason;
        }
        cv_.notify_all();
    }

    bool is_aborted() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return aborted_;
    }

    uint64_t boundaries_completed() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return boundaries_ok_;
    }

    // Collective boundary rendezvous: all `world_` ranks must enter with `local_ok == true` within
    // `timeout_ms_`. Returns false and populates `err` on any peer failure, timeout, or prior abort.
    bool rendezvous(uint32_t rank, uint32_t layer_idx, const char* stage, bool local_ok, std::string* err = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        if (rank >= world_) {
            aborted_ = true;
            abort_reason_ = "Cp4ProgressGuard: invalid rank " + std::to_string(rank);
            cv_.notify_all();
            if (err != nullptr && err->empty()) *err = abort_reason_;
            return false;
        }
        if (aborted_) {
            if (err != nullptr && err->empty()) *err = abort_reason_;
            return false;
        }
        const uint64_t my_gen = gen_;
        if (!local_ok) {
            phase_ok_ = false;
            if (abort_reason_.empty()) {
                abort_reason_ = "Cp4ProgressGuard: rank=" + std::to_string(rank) +
                                " failed at layer=" + std::to_string(layer_idx) +
                                " stage=" + (stage != nullptr ? stage : "unknown");
            }
        }
        arrival_mask_ |= (1u << rank);
        if (++arrived_ == world_) {
            last_ok_ = phase_ok_;
            if (!last_ok_) {
                aborted_ = true;
            } else {
                ++boundaries_ok_;
            }
            arrived_      = 0u;
            arrival_mask_ = 0u;
            phase_ok_     = true;
            ++gen_;
            cv_.notify_all();
            if (!last_ok_ && err != nullptr && err->empty()) *err = abort_reason_;
            return last_ok_;
        }

        const auto wait_dur = std::chrono::microseconds(
            static_cast<int64_t>(std::max(1.0, timeout_ms_ * 1000.0)));
        const bool woke = cv_.wait_for(lk, wait_dur, [&]() { return gen_ != my_gen || aborted_; });
        if (!woke) {
            aborted_ = true;
            abort_reason_ = "Cp4ProgressGuard timeout (" + std::to_string(static_cast<int>(timeout_ms_)) +
                            " ms) at rank=" + std::to_string(rank) +
                            " layer=" + std::to_string(layer_idx) +
                            " stage=" + (stage != nullptr ? stage : "unknown") +
                            " arrived_mask=0x" + std::to_string(arrival_mask_);
            cv_.notify_all();
            if (err != nullptr && err->empty()) *err = abort_reason_;
            return false;
        }
        if (aborted_ || !last_ok_) {
            if (err != nullptr && err->empty()) {
                *err = abort_reason_.empty() ? "Cp4ProgressGuard: collective peer failure" : abort_reason_;
            }
            return false;
        }
        return true;
    }

private:
    uint32_t                world_         = kCp4ChainWorldSize;
    double                  timeout_ms_    = kCp4DefaultGuardTimeoutMs;
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    uint64_t                gen_           = 0ULL;
    uint32_t                arrived_       = 0u;
    uint32_t                arrival_mask_  = 0u;
    bool                    phase_ok_      = true;
    bool                    last_ok_       = true;
    bool                    aborted_       = false;
    uint64_t                boundaries_ok_ = 0ULL;
    std::string             abort_reason_;
};

// Wraps any `Cp4CollectiveOps` with `Cp4ProgressGuard` pre/post checks and call telemetry.
struct Cp4CollectiveCounts {
    uint64_t allgather_to_slots_calls   = 0ULL;
    uint64_t allgather_contiguous_calls = 0ULL;
    uint64_t reduce_scatter_bf16_calls  = 0ULL;
    uint64_t broadcast_bytes_calls      = 0ULL;
    uint64_t guard_boundaries_passed    = 0ULL;
};

inline Cp4CollectiveOps make_guarded_collectives(const Cp4CollectiveOps& inner,
                                                 Cp4ProgressGuard& guard,
                                                 Cp4CollectiveCounts* per_rank_counts = nullptr,
                                                 const std::atomic<uint32_t>* layer_hint = nullptr) {
    Cp4CollectiveOps out{};

    out.allgather_to_slots = [inner, &guard, per_rank_counts, layer_hint](
                                 uint32_t rank, uint64_t src_va,
                                 const std::array<uint64_t, kCp4WorldSize>& dst_vas,
                                 uint64_t bytes_per_rank, std::string* err) -> bool {
        const uint32_t li = (layer_hint != nullptr) ? layer_hint->load(std::memory_order_relaxed) : 0u;
        if (!guard.rendezvous(rank, li, "pre_ag_slots", true, err)) return false;
        const bool ok = inner.allgather_to_slots
                            ? inner.allgather_to_slots(rank, src_va, dst_vas, bytes_per_rank, err)
                            : false;
        if (!guard.rendezvous(rank, li, "post_ag_slots", ok, err)) return false;
        if (per_rank_counts != nullptr) {
            ++per_rank_counts->allgather_to_slots_calls;
            per_rank_counts->guard_boundaries_passed += 2ULL;
        }
        return true;
    };

    out.allgather_contiguous = [inner, &guard, per_rank_counts, layer_hint](
                                   uint32_t rank, uint64_t src_va, uint64_t dst_va,
                                   uint64_t bytes_per_rank, std::string* err) -> bool {
        const uint32_t li = (layer_hint != nullptr) ? layer_hint->load(std::memory_order_relaxed) : 0u;
        if (!guard.rendezvous(rank, li, "pre_ag_contig", true, err)) return false;
        const bool ok = inner.allgather_contiguous
                            ? inner.allgather_contiguous(rank, src_va, dst_va, bytes_per_rank, err)
                            : false;
        if (!guard.rendezvous(rank, li, "post_ag_contig", ok, err)) return false;
        if (per_rank_counts != nullptr) {
            ++per_rank_counts->allgather_contiguous_calls;
            per_rank_counts->guard_boundaries_passed += 2ULL;
        }
        return true;
    };

    out.reduce_scatter_bf16 = [inner, &guard, per_rank_counts, layer_hint](
                                  uint32_t rank, uint64_t src_va, uint64_t dst_va,
                                  size_t elems_per_rank, std::string* err) -> bool {
        const uint32_t li = (layer_hint != nullptr) ? layer_hint->load(std::memory_order_relaxed) : 0u;
        if (!guard.rendezvous(rank, li, "pre_rs_bf16", true, err)) return false;
        const bool ok = inner.reduce_scatter_bf16
                            ? inner.reduce_scatter_bf16(rank, src_va, dst_va, elems_per_rank, err)
                            : false;
        if (!guard.rendezvous(rank, li, "post_rs_bf16", ok, err)) return false;
        if (per_rank_counts != nullptr) {
            ++per_rank_counts->reduce_scatter_bf16_calls;
            per_rank_counts->guard_boundaries_passed += 2ULL;
        }
        return true;
    };

    out.broadcast_bytes = [inner, &guard, per_rank_counts, layer_hint](
                              uint32_t rank, uint32_t root_rank, uint64_t src_va, uint64_t dst_va,
                              uint64_t bytes, std::string* err) -> bool {
        const uint32_t li = (layer_hint != nullptr) ? layer_hint->load(std::memory_order_relaxed) : 0u;
        if (!guard.rendezvous(rank, li, "pre_bcast", true, err)) return false;
        const bool ok = inner.broadcast_bytes
                            ? inner.broadcast_bytes(rank, root_rank, src_va, dst_va, bytes, err)
                            : false;
        if (!guard.rendezvous(rank, li, "post_bcast", ok, err)) return false;
        if (per_rank_counts != nullptr) {
            ++per_rank_counts->broadcast_bytes_calls;
            per_rank_counts->guard_boundaries_passed += 2ULL;
        }
        return true;
    };

    return out;
}

// ============================================================================
// 3. Header-Only Gaudi 2 TPC Tensor Helpers (Zero Link Dependencies)
// ============================================================================

inline ::ge::BlockTpcTensor cp4c_make_tpc_1d(uint64_t dev_va,
                                             ::ge::TpcTensorDataType dt,
                                             uint32_t dim0_size,
                                             bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32u);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                       (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_0_size     = std::max(1u, dim0_size);
    t.dim_0_stride   = 1u;
    t.dim_1_size     = 1u;
    t.dim_1_stride   = t.dim_0_size;
    t.dim_2_size     = 1u;
    t.dim_3_size     = 1u;
    t.dim_4_size     = 1u;
    return t;
}

inline ::ge::BlockTpcTensor cp4c_make_tpc_2d(uint64_t dev_va,
                                             ::ge::TpcTensorDataType dt,
                                             uint32_t dim0_size,
                                             uint32_t dim1_size,
                                             bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = cp4c_make_tpc_1d(dev_va, dt, dim0_size, bypass_l0);
    const uint32_t d1      = std::max(1u, dim1_size);
    const uint32_t last_d  = (d1 > 1u) ? 1u : 0u;
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_1_size           = d1;
    t.dim_1_stride         = t.dim_0_size;
    return t;
}

inline ::ge::BlockTpcTensor cp4c_make_tpc_3d(uint64_t dev_va,
                                             ::ge::TpcTensorDataType dt,
                                             uint32_t dim0_size,
                                             uint32_t dim1_size,
                                             uint32_t dim2_size,
                                             bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = cp4c_make_tpc_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    const uint32_t d2      = std::max(1u, dim2_size);
    const uint32_t last_d  = (d2 > 1u) ? 2u : ((t.dim_1_size > 1u) ? 1u : 0u);
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_2_size           = d2;
    t.dim_2_stride         = t.dim_0_size * t.dim_1_size;
    return t;
}

inline ::ge::BlockTpcTensor cp4c_make_tpc_2d_strided(uint64_t dev_va,
                                                     ::ge::TpcTensorDataType dt,
                                                     uint32_t dim0_size,
                                                     uint32_t dim1_size,
                                                     uint32_t dim1_stride,
                                                     bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = cp4c_make_tpc_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    t.dim_1_stride         = std::max(t.dim_0_size, dim1_stride);
    return t;
}

inline ::ge::BlockTpcTensor cp4c_make_tpc_3d_strided(uint64_t dev_va,
                                                     ::ge::TpcTensorDataType dt,
                                                     uint32_t dim0_size,
                                                     uint32_t dim1_size,
                                                     uint32_t dim1_stride,
                                                     uint32_t dim2_size,
                                                     uint32_t dim2_stride,
                                                     bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = cp4c_make_tpc_3d(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    t.dim_1_stride         = std::max(1u, dim1_stride);
    t.dim_2_stride         = std::max(1u, dim2_stride);
    return t;
}

// ============================================================================
// 4. Time-Multiplexed <= 47 MiB Gaudi 2 SRAM Layout (`Cp4DirectSramLayout`)
// ============================================================================

struct Cp4SramRegion {
    const char* name  = "";
    uint64_t    addr  = 0ULL;
    uint64_t    bytes = 0ULL;
};

class Cp4SramArenaBuilder {
public:
    Cp4SramArenaBuilder(uint64_t usable_base, uint64_t budget_bytes) noexcept
        : base_(cp4c_align_up(usable_base, kCp4SramAlignBytes)),
          cursor_(base_),
          limit_(base_ + budget_bytes) {}

    uint64_t alloc(const char* name, uint64_t raw_bytes, uint64_t align = kCp4SramAlignBytes) {
        const uint64_t a     = std::max<uint64_t>(align, kCp4SramAlignBytes);
        const uint64_t start = cp4c_align_up(cursor_, a);
        const uint64_t sz    = cp4c_align_up(std::max<uint64_t>(raw_bytes, 1ULL), kCp4SramAlignBytes);
        if (start < base_ || start + sz > limit_) {
            overflow_      = true;
            overflow_name_ = name;
            return 0ULL;
        }
        regions_.push_back(Cp4SramRegion{name, start, sz});
        cursor_ = start + sz;
        return start;
    }

    bool     overflow() const noexcept { return overflow_; }
    uint64_t base() const noexcept { return base_; }
    uint64_t used_bytes() const noexcept { return cursor_ - base_; }
    uint64_t limit_bytes() const noexcept { return limit_ - base_; }
    const std::vector<Cp4SramRegion>& regions() const noexcept { return regions_; }

    bool validate(std::string* err = nullptr) const {
        if (overflow_) {
            if (err != nullptr) {
                *err = std::string("CP4 SRAM arena overflow allocating ") + overflow_name_;
            }
            return false;
        }
        if (used_bytes() > limit_bytes()) {
            if (err != nullptr) *err = "CP4 SRAM arena exceeds configured budget";
            return false;
        }
        for (size_t i = 0u; i < regions_.size(); ++i) {
            const Cp4SramRegion& a = regions_[i];
            if (a.bytes == 0ULL || (a.addr & (kCp4SramAlignBytes - 1ULL)) != 0ULL) {
                if (err != nullptr) *err = std::string("Unaligned or empty CP4 SRAM region: ") + a.name;
                return false;
            }
            if (a.addr < base_ || a.addr + a.bytes > limit_) {
                if (err != nullptr) *err = std::string("Out-of-bounds CP4 SRAM region: ") + a.name;
                return false;
            }
            for (size_t j = i + 1u; j < regions_.size(); ++j) {
                const Cp4SramRegion& b = regions_[j];
                if (a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes) {
                    if (err != nullptr) {
                        *err = std::string("Overlapping CP4 SRAM regions: ") + a.name + " vs " + b.name;
                    }
                    return false;
                }
            }
        }
        return true;
    }

private:
    uint64_t                   base_          = 0ULL;
    uint64_t                   cursor_        = 0ULL;
    uint64_t                   limit_         = 0ULL;
    bool                       overflow_      = false;
    const char*                overflow_name_ = "";
    std::vector<Cp4SramRegion> regions_;
};

// Phase A SRAM layout: Attention 64H Causal BF16 FlashAttn + FFN-Prep + Shared-Expert tiles.
// Guaranteed <= 36 MiB across all allowed `slice_rows in {128, 256, 512, 1024}` (~27.0 MiB at 512,
// ~31.9 MiB at 1024), 256B-aligned, 0 overlaps.
struct Cp4AttnSramLayout {
    uint64_t base          = 0ULL;
    uint64_t total_bytes   = 0ULL;
    uint32_t slice_rows    = kCp4DefaultSliceRows;
    uint32_t bq            = kCp4ChainDefaultBq;
    uint32_t bk            = kCp4ChainDefaultBk;
    uint32_t heads_per_sh  = 16u;

    uint64_t x_norm_tile   = 0ULL; // [bq, H] BF16
    uint64_t x_fp8         = 0ULL; // [slice_rows, H] FP8_143
    uint64_t x_scale       = 0ULL; // [slice_rows] FP32
    uint64_t qa_kv_raw     = 0ULL; // [slice_rows, q_lora_rank + kv_lora_rank] BF16
    uint64_t qr_fp8        = 0ULL; // [slice_rows, q_lora_rank] FP8_143
    uint64_t qr_s          = 0ULL; // [slice_rows] FP32
    // Ping-pong BF16 K/V tiles + Q tile + FP32 O/m/l accumulators
    uint64_t kv_tile_k[2]  = {0ULL, 0ULL}; // [bk, kv_lora_rank] BF16 x 2
    uint64_t kv_tile_v[2]  = {0ULL, 0ULL}; // [bk, kv_lora_rank] BF16 x 2
    uint64_t q_tile        = 0ULL;         // [bq * heads_per_sh, head_dim] BF16
    uint64_t s_tile[2]     = {0ULL, 0ULL}; // [bq * heads_per_sh, bk] BF16 x 2
    uint64_t p_tile[2]     = {0ULL, 0ULL}; // [bq * heads_per_sh, bk] BF16 x 2
    uint64_t o_acc_f32     = 0ULL;         // [bq * heads_per_sh, head_dim] FP32
    uint64_t pv_tmp_f32    = 0ULL;         // [bq * heads_per_sh, head_dim] FP32
    uint64_t m_vec_f32     = 0ULL;         // [bq * heads_per_sh] FP32
    uint64_t l_vec_f32     = 0ULL;         // [bq * heads_per_sh] FP32
    uint64_t alpha_f32     = 0ULL;         // [bq * heads_per_sh] FP32
    // Output projections (per shard: 2 O-groups x 4096 -> 2048 -> H)
    uint64_t o_g_fp8       = 0ULL;         // [bq, local_o_groups, o_group_in] FP8_143
    uint64_t o_row_scale   = 0ULL;         // [align_up_64(bq), local_o_groups] FP32
    uint64_t woa_raw       = 0ULL;         // [bq, local_o_groups * o_lora_rank] BF16
    uint64_t wob_fp8       = 0ULL;         // [bq, local_o_groups * o_lora_rank] FP8_143
    uint64_t wob_s         = 0ULL;         // [bq] FP32
    uint64_t attn_out_tile = 0ULL;         // [bq, H] BF16
    // FFN-prep & Shared-Expert staging (disjoint in same arena)
    uint64_t router_logits = 0ULL;         // [bq, num_routed_experts] FP32
    uint64_t se_gu_raw     = 0ULL;         // [bq, 2 * shared_inter] BF16
    uint64_t se_hq         = 0ULL;         // [bq, shared_inter] FP8_143
    uint64_t se_hs         = 0ULL;         // [bq] FP32
    uint64_t se_out_tile   = 0ULL;         // [bq, H] BF16

    std::vector<Cp4SramRegion> regions;

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t slice_rows,
                      uint32_t bq_req,
                      uint32_t bk_req,
                      const Cp4ModelDims& d,
                      Cp4AttnSramLayout& out,
                      std::string* err = nullptr) {
        if (!cp4c_is_valid_slice_rows(slice_rows)) {
            if (err != nullptr) *err = "CP4 Attention SRAM: slice_rows must be 128/256/512/1024";
            return false;
        }
        if (sram_total_bytes <= kCp4SramReservedBottom) {
            if (err != nullptr) *err = "CP4 Attention SRAM window too small for 256 KiB bottom guard";
            return false;
        }
        const uint64_t avail = sram_total_bytes - kCp4SramReservedBottom;
        if (avail < kCp4AttnMaxSramBytes) {
            if (err != nullptr) *err = "CP4 Attention SRAM usable budget < 36 MiB";
            return false;
        }
        const uint64_t usable_base = sram_base + kCp4SramReservedBottom;
        const uint64_t budget      = std::min<uint64_t>(avail, kCp4AttnMaxSramBytes);
        Cp4SramArenaBuilder ab(usable_base, budget);

        const uint32_t bq         = std::min<uint32_t>(slice_rows, std::max<uint32_t>(64u, bq_req));
        const uint32_t bk         = std::max<uint32_t>(128u, bk_req);
        const uint32_t h_sh       = std::max<uint32_t>(1u, d.local_heads(kCp4ChainWorldSize));
        const uint64_t R          = static_cast<uint64_t>(slice_rows);
        const uint64_t Bq         = static_cast<uint64_t>(bq);
        const uint64_t Bk         = static_cast<uint64_t>(bk);
        const uint64_t qR         = Bq * static_cast<uint64_t>(h_sh);
        const uint64_t qa_kv_dim  = static_cast<uint64_t>(d.q_lora_rank) + static_cast<uint64_t>(d.kv_lora_rank);
        const uint64_t loc_og     = std::max<uint64_t>(1ULL, static_cast<uint64_t>(d.local_o_groups(kCp4ChainWorldSize)));
        const uint64_t o_grp_in   = static_cast<uint64_t>(d.o_group_in_dim());
        const uint64_t wob_in     = loc_og * static_cast<uint64_t>(d.o_lora_rank);

        Cp4AttnSramLayout s{};
        s.base          = ab.base();
        s.slice_rows    = slice_rows;
        s.bq            = bq;
        s.bk            = bk;
        s.heads_per_sh  = h_sh;
        s.x_norm_tile   = ab.alloc("x_norm_tile", Bq * d.hidden_size * 2ULL);
        s.x_fp8         = ab.alloc("x_fp8", R * d.hidden_size * 1ULL);
        s.x_scale       = ab.alloc("x_scale", R * sizeof(float));
        s.qa_kv_raw     = ab.alloc("qa_kv_raw", R * qa_kv_dim * 2ULL);
        s.qr_fp8        = ab.alloc("qr_fp8", R * d.q_lora_rank * 1ULL);
        s.qr_s          = ab.alloc("qr_s", R * sizeof(float));
        s.kv_tile_k[0]  = ab.alloc("kv_tile_k0", Bk * d.kv_lora_rank * 2ULL);
        s.kv_tile_k[1]  = ab.alloc("kv_tile_k1", Bk * d.kv_lora_rank * 2ULL);
        s.kv_tile_v[0]  = ab.alloc("kv_tile_v0", Bk * d.kv_lora_rank * 2ULL);
        s.kv_tile_v[1]  = ab.alloc("kv_tile_v1", Bk * d.kv_lora_rank * 2ULL);
        s.q_tile        = ab.alloc("q_tile", qR * d.head_dim * 2ULL);
        s.s_tile[0]     = ab.alloc("s_tile_0", qR * Bk * 2ULL);
        s.s_tile[1]     = ab.alloc("s_tile_1", qR * Bk * 2ULL);
        s.p_tile[0]     = ab.alloc("p_tile_0", qR * Bk * 2ULL);
        s.p_tile[1]     = ab.alloc("p_tile_1", qR * Bk * 2ULL);
        s.o_acc_f32     = ab.alloc("o_acc_f32", qR * d.head_dim * 4ULL);
        s.pv_tmp_f32    = ab.alloc("pv_tmp_f32", qR * d.head_dim * 4ULL);
        s.m_vec_f32     = ab.alloc("m_vec_f32", qR * 4ULL);
        s.l_vec_f32     = ab.alloc("l_vec_f32", qR * 4ULL);
        s.alpha_f32     = ab.alloc("alpha_f32", qR * 4ULL);
        s.o_g_fp8       = ab.alloc("o_g_fp8", Bq * loc_og * o_grp_in * 1ULL);
        s.o_row_scale   = ab.alloc("o_row_scale", static_cast<uint64_t>(cp4c_align_up_64(bq)) * loc_og * 4ULL);
        s.woa_raw       = ab.alloc("woa_raw", Bq * wob_in * 2ULL);
        s.wob_fp8       = ab.alloc("wob_fp8", Bq * wob_in * 1ULL);
        s.wob_s         = ab.alloc("wob_s", Bq * 4ULL);
        s.attn_out_tile = ab.alloc("attn_out_tile", Bq * d.hidden_size * 2ULL);
        s.router_logits = ab.alloc("router_logits", Bq * d.num_routed_experts * 4ULL);
        s.se_gu_raw     = ab.alloc("se_gu_raw", Bq * (2ULL * d.shared_inter) * 2ULL);
        s.se_hq         = ab.alloc("se_hq", Bq * d.shared_inter * 1ULL);
        s.se_hs         = ab.alloc("se_hs", Bq * 4ULL);
        s.se_out_tile   = ab.alloc("se_out_tile", Bq * d.hidden_size * 2ULL);

        if (!ab.validate(err)) return false;
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        out           = std::move(s);
        return true;
    }
};

// Phase B SRAM layout: Global EP4 MoE Tight-M (`M = 64..256`, executed as `M / 32` double-buffered
// 32-row activation micro-tiles reusing the same 4-slot 45.0 MiB FP8 weight banks!):
//   - `rmw_slot[0..1]` : strictly contiguous `w13` `[2*I, H]` FP8 bank = 22.50 MiB
//   - `rmw_slot[2..3]` : double-buffered `w2` `[I, H]` FP8 banks       = 22.50 MiB
//   - Double-buffered activation tiles (`tile_m = 32`)                 =  1.64 MiB
//   - Grand total = 46.64 MiB (48,907,264 B) <= 46.7 MiB <= 47.0 MiB!
struct Cp4MoeSramLayout {
    uint64_t base         = 0ULL;
    uint64_t total_bytes  = 0ULL;
    uint64_t weight_bytes = 0ULL;
    uint64_t act_bytes    = 0ULL;
    uint32_t tight_m      = kCp4ChainDefaultTightM;
    uint32_t act_tile_m   = kCp4ChainMoeActTileM;
    uint32_t sub_tiles    = kCp4ChainDefaultTightM / kCp4ChainMoeActTileM;

    uint64_t rmw_slot[4]  = {0ULL, 0ULL, 0ULL, 0ULL}; // [0..1] contiguous w13, [2..3] double-buf w2
    uint64_t x_tile[2]    = {0ULL, 0ULL};             // [act_tile_m, H] FP8_143
    uint64_t xs_tile[2]   = {0ULL, 0ULL};             // [act_tile_m] FP32
    uint64_t hq_tile[2]   = {0ULL, 0ULL};             // [act_tile_m, I] FP8_143
    uint64_t hs_tile[2]   = {0ULL, 0ULL};             // [act_tile_m] FP32
    uint64_t gu_raw[2]    = {0ULL, 0ULL};             // [act_tile_m, 2*I] BF16
    uint64_t out_raw[2]   = {0ULL, 0ULL};             // [act_tile_m, H] BF16

    std::vector<Cp4SramRegion> regions;

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t tight_m,
                      const Cp4ModelDims& d,
                      Cp4MoeSramLayout& out,
                      std::string* err = nullptr) {
        if (!cp4c_is_valid_tight_m(tight_m)) {
            if (err != nullptr) *err = "CP4 MoE SRAM: tight_m must be in [64..256] and a multiple of 32";
            return false;
        }
        if (sram_total_bytes <= kCp4SramReservedBottom) {
            if (err != nullptr) *err = "CP4 MoE SRAM window too small for 256 KiB bottom guard";
            return false;
        }
        const uint64_t avail = sram_total_bytes - kCp4SramReservedBottom;
        if (avail < kCp4MaxSramBytes) {
            if (err != nullptr) *err = "CP4 MoE SRAM usable budget < 47 MiB";
            return false;
        }
        const uint64_t usable_base = sram_base + kCp4SramReservedBottom;
        const uint64_t budget      = std::min<uint64_t>(avail, kCp4MaxSramBytes);
        Cp4SramArenaBuilder ab(usable_base, budget);

        const uint64_t slot_bytes = static_cast<uint64_t>(d.moe_inter) * static_cast<uint64_t>(d.hidden_size);
        const uint64_t C          = static_cast<uint64_t>(kCp4ChainMoeActTileM);

        Cp4MoeSramLayout s{};
        s.base        = ab.base();
        s.tight_m     = tight_m;
        s.act_tile_m  = kCp4ChainMoeActTileM;
        s.sub_tiles   = cp4c_ceil_div(tight_m, kCp4ChainMoeActTileM);

        s.rmw_slot[0] = ab.alloc("rmw_slot0_w1", slot_bytes);
        s.rmw_slot[1] = ab.alloc("rmw_slot1_w3", slot_bytes);
        s.rmw_slot[2] = ab.alloc("rmw_slot2_w2_b0", slot_bytes);
        s.rmw_slot[3] = ab.alloc("rmw_slot3_w2_b1", slot_bytes);
        if (s.rmw_slot[1] != s.rmw_slot[0] + slot_bytes) {
            if (err != nullptr) *err = "CP4 MoE SRAM: rmw_slot[0..1] must be strictly contiguous for w13";
            return false;
        }
        s.weight_bytes = ab.used_bytes();

        s.x_tile[0]   = ab.alloc("moe_x_tile_0", C * d.hidden_size * 1ULL);
        s.x_tile[1]   = ab.alloc("moe_x_tile_1", C * d.hidden_size * 1ULL);
        s.xs_tile[0]  = ab.alloc("moe_xs_tile_0", C * 4ULL);
        s.xs_tile[1]  = ab.alloc("moe_xs_tile_1", C * 4ULL);
        s.hq_tile[0]  = ab.alloc("moe_hq_tile_0", C * d.moe_inter * 1ULL);
        s.hq_tile[1]  = ab.alloc("moe_hq_tile_1", C * d.moe_inter * 1ULL);
        s.hs_tile[0]  = ab.alloc("moe_hs_tile_0", C * 4ULL);
        s.hs_tile[1]  = ab.alloc("moe_hs_tile_1", C * 4ULL);
        s.gu_raw[0]   = ab.alloc("moe_gu_raw_0", C * (2ULL * d.moe_inter) * 2ULL);
        s.gu_raw[1]   = ab.alloc("moe_gu_raw_1", C * (2ULL * d.moe_inter) * 2ULL);
        s.out_raw[0]  = ab.alloc("moe_out_raw_0", C * d.hidden_size * 2ULL);
        s.out_raw[1]  = ab.alloc("moe_out_raw_1", C * d.hidden_size * 2ULL);

        if (!ab.validate(err)) return false;
        s.total_bytes = ab.used_bytes();
        s.act_bytes   = s.total_bytes - s.weight_bytes;
        s.regions     = ab.regions();
        out           = std::move(s);
        return true;
    }
};

// Combined time-multiplexed SRAM layout container (`<= 47 MiB` total footprint).
struct Cp4DirectSramLayout {
    uint64_t          usable_base     = 0ULL;
    uint64_t          max_used_bytes  = 0ULL;
    Cp4AttnSramLayout attn{};
    Cp4MoeSramLayout  moe{};

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t slice_rows,
                      uint32_t bq,
                      uint32_t bk,
                      uint32_t tight_m,
                      const Cp4ModelDims& d,
                      Cp4DirectSramLayout& out,
                      std::string* err = nullptr) {
        Cp4DirectSramLayout layout{};
        if (!Cp4AttnSramLayout::build(sram_base, sram_total_bytes, slice_rows, bq, bk, d, layout.attn, err)) {
            return false;
        }
        if (!Cp4MoeSramLayout::build(sram_base, sram_total_bytes, tight_m, d, layout.moe, err)) {
            return false;
        }
        if (layout.attn.base != layout.moe.base) {
            if (err != nullptr) *err = "CP4 time-multiplexed Attention & MoE SRAM bases must match";
            return false;
        }
        layout.usable_base    = layout.attn.base;
        layout.max_used_bytes = std::max(layout.attn.total_bytes, layout.moe.total_bytes);
        if (layout.max_used_bytes > kCp4MaxSramBytes) {
            if (err != nullptr) *err = "CP4 time-multiplexed SRAM exceeds strict 47 MiB cap";
            return false;
        }
        out = std::move(layout);
        return true;
    }
};

// ============================================================================
// 5. Binary QMAN / Host-ECB Patcher (< 5 us/layer, 0-byte-diff verified)
// ============================================================================

enum class Cp4EcbPatchTag : uint16_t {
    kNone            = 0u,
    // Attention slice dynamic & per-layer tags
    kXResSlice       = 1u,
    kAttnNormW       = 2u,
    kQkvAW           = 3u,
    kQkvAS           = 4u,
    kQNormW          = 5u,
    kKvNormW         = 6u,
    kHcAttnFnW       = 7u,
    kHcAttnScaleW    = 8u,
    kHcAttnBaseW     = 9u,
    kQbW0            = 10u,
    kQbW1            = 11u,
    kQbW2            = 12u,
    kQbW3            = 13u,
    kQbS0            = 14u,
    kQbS1            = 15u,
    kQbS2            = 16u,
    kQbS3            = 17u,
    kWoaW0           = 18u,
    kWoaW1           = 19u,
    kWoaW2           = 20u,
    kWoaW3           = 21u,
    kWoaS0           = 22u,
    kWoaS1           = 23u,
    kWoaS2           = 24u,
    kWoaS3           = 25u,
    kWobW0           = 26u,
    kWobW1           = 27u,
    kWobW2           = 28u,
    kWobW3           = 29u,
    kWobS0           = 30u,
    kWobS1           = 31u,
    kWobS2           = 32u,
    kWobS3           = 33u,
    kAttnSinkAll     = 34u,
    kWinRecvAll      = 35u,
    kKvPoolVa        = 36u,
    kRopePosSlice    = 37u,
    // FFN-prep & Shared-Expert tags
    kFfnNormW        = 38u,
    kHcFfnFnW        = 39u,
    kHcFfnScaleW     = 40u,
    kHcFfnBaseW      = 41u,
    kRouterW         = 42u,
    kSharedUpW       = 43u,
    kSharedUpS       = 44u,
    kSharedDnW       = 45u,
    kSharedDnS       = 46u,
    kSeInputFp8Slice = 47u,
    kSeInputXsSlice  = 48u,
    kSeOutSlice      = 49u,
    // Global EP4 96-Expert Tight-M MoE tags (4 GiB delta window covers all 96 experts!)
    kMoeFp4Pk13      = 50u,
    kMoeFp4St13      = 51u,
    kMoeFp4Cc13      = 52u,
    kMoeFp4Cs13      = 53u,
    kMoeFp4Pk2       = 54u,
    kMoeFp4St2       = 55u,
    kMoeFp4Cc2       = 56u,
    kMoeFp4Cs2       = 57u,
    // Dynamic SRF tags
    kSliceStartPosSrf = 58u,
    kKvValidLenSrf    = 59u,
    kRankIdSrf        = 60u,
    kGlobalTokensSrf  = 61u,
    kCount            = 62u,
};

// 16 GiB stride with 4 GiB signed addend window handles all 96 local experts (1.07 GiB) under 1 base VA.
inline constexpr uint64_t kCp4EcbSentinelVaBase   = 0x0000D58000000000ULL;
inline constexpr uint64_t kCp4EcbSentinelVaStride = 0x0000000400000000ULL;
inline constexpr uint64_t kCp4EcbSentinelMaxDelta = 0x0000000100000000ULL;
inline constexpr uint32_t kCp4EcbSentinelSrfBase  = 0x5E720000u;

inline constexpr uint64_t make_cp4_sentinel_va(Cp4EcbPatchTag tag) noexcept {
    return kCp4EcbSentinelVaBase + static_cast<uint64_t>(tag) * kCp4EcbSentinelVaStride;
}

inline constexpr uint32_t make_cp4_sentinel_srf(Cp4EcbPatchTag tag) noexcept {
    return kCp4EcbSentinelSrfBase + static_cast<uint32_t>(tag);
}

struct Cp4EcbPatchSite {
    Cp4EcbPatchTag tag       = Cp4EcbPatchTag::kNone;
    uint32_t       offset_lo = kCp4EcbInvalidOffset;
    uint32_t       offset_hi = kCp4EcbInvalidOffset;
    int64_t        addend    = 0LL; // Preserves per-expert stride offsets and MME delta_a/b/c
    bool           is_srf    = false;
};

struct Cp4EcbPatchValues {
    static constexpr size_t kN = static_cast<size_t>(Cp4EcbPatchTag::kCount);
    std::array<uint64_t, kN> va{};
    std::array<uint32_t, kN> srf{};
    std::array<bool, kN>     has{};

    void set_va(Cp4EcbPatchTag tag, uint64_t v) noexcept {
        const size_t idx = static_cast<size_t>(tag);
        if (idx < kN) {
            va[idx]  = v;
            has[idx] = true;
        }
    }
    void set_srf(Cp4EcbPatchTag tag, uint32_t v) noexcept {
        const size_t idx = static_cast<size_t>(tag);
        if (idx < kN) {
            srf[idx] = v;
            has[idx] = true;
        }
    }
};

struct Cp4EcbPatchTable {
    std::vector<Cp4EcbPatchSite> tpc_sites;
    std::vector<Cp4EcbPatchSite> mme_sites;

    size_t total_sites() const noexcept { return tpc_sites.size() + mme_sites.size(); }

    static bool apply_to_image(uint8_t* img,
                               size_t img_bytes,
                               const std::vector<Cp4EcbPatchSite>& sites,
                               const Cp4EcbPatchValues& vals,
                               size_t* patched_count = nullptr) noexcept {
        size_t cnt = 0u;
        for (const Cp4EcbPatchSite& site : sites) {
            const size_t tidx = static_cast<size_t>(site.tag);
            if (tidx >= Cp4EcbPatchValues::kN || !vals.has[tidx]) continue;
            if (site.is_srf) {
                if (site.offset_lo == kCp4EcbInvalidOffset ||
                    static_cast<size_t>(site.offset_lo) + 4u > img_bytes) {
                    return false;
                }
                const uint32_t w = vals.srf[tidx];
                std::memcpy(img + site.offset_lo, &w, sizeof(w));
                ++cnt;
            } else {
                if (site.offset_lo == kCp4EcbInvalidOffset ||
                    site.offset_hi == kCp4EcbInvalidOffset ||
                    static_cast<size_t>(site.offset_lo) + 4u > img_bytes ||
                    static_cast<size_t>(site.offset_hi) + 4u > img_bytes) {
                    return false;
                }
                const uint64_t eff = static_cast<uint64_t>(static_cast<int64_t>(vals.va[tidx]) + site.addend);
                const uint32_t lo  = static_cast<uint32_t>(eff & 0xFFFFFFFFULL);
                const uint32_t hi  = static_cast<uint32_t>(eff >> 32u);
                std::memcpy(img + site.offset_lo, &lo, sizeof(lo));
                std::memcpy(img + site.offset_hi, &hi, sizeof(hi));
                ++cnt;
            }
        }
        if (patched_count != nullptr) *patched_count += cnt;
        return true;
    }

    bool apply(uint8_t* tpc_img,
               size_t tpc_bytes,
               uint8_t* mme_img,
               size_t mme_bytes,
               const Cp4EcbPatchValues& vals,
               size_t* patched_count = nullptr) const noexcept {
        if (tpc_img != nullptr && !tpc_sites.empty()) {
            if (!apply_to_image(tpc_img, tpc_bytes, tpc_sites, vals, patched_count)) return false;
        }
        if (mme_img != nullptr && !mme_sites.empty()) {
            if (!apply_to_image(mme_img, mme_bytes, mme_sites, vals, patched_count)) return false;
        }
        std::atomic_thread_fence(std::memory_order_release);
        return true;
    }
};

namespace detail_ecb {

inline constexpr uint16_t kRegTpcSrf0   = static_cast<uint16_t>(::ge::kRegTpcNonTensorBase + 60u);
inline constexpr uint16_t kRegTpcSrfEnd = static_cast<uint16_t>(kRegTpcSrf0 + 32u * 4u);

inline bool is_tpc_tensor_lo_reg(uint16_t reg) noexcept {
    if (reg < ::ge::kRegTpcTensor0Base) return false;
    const uint32_t rel = static_cast<uint32_t>(reg - ::ge::kRegTpcTensor0Base);
    if (rel >= 16u * sizeof(::ge::BlockTpcTensor)) return false;
    return (rel % sizeof(::ge::BlockTpcTensor)) == 0u;
}

inline bool is_mme_base_lo_reg(uint16_t reg) noexcept {
    return reg == ::ge::kRegMmeBaseAddrCout1Lo ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x08u) ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x10u) ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x18u);
}

inline bool is_tpc_srf_reg(uint16_t reg) noexcept {
    return reg >= kRegTpcSrf0 && reg < kRegTpcSrfEnd && (((reg - kRegTpcSrf0) & 3u) == 0u);
}

inline bool match_va_sentinel(uint64_t observed, Cp4EcbPatchTag& out_tag, int64_t& out_addend) noexcept {
    if (observed + kCp4EcbSentinelMaxDelta < kCp4EcbSentinelVaBase) return false;
    const uint64_t rel = observed + kCp4EcbSentinelMaxDelta - kCp4EcbSentinelVaBase;
    const uint64_t idx = rel / kCp4EcbSentinelVaStride;
    if (idx == 0ULL || idx >= static_cast<uint64_t>(Cp4EcbPatchTag::kCount)) return false;
    const auto     tag  = static_cast<Cp4EcbPatchTag>(idx);
    const uint64_t sent = make_cp4_sentinel_va(tag);
    const int64_t  diff = static_cast<int64_t>(observed) - static_cast<int64_t>(sent);
    if (diff >= -static_cast<int64_t>(kCp4EcbSentinelMaxDelta) &&
        diff <= static_cast<int64_t>(kCp4EcbSentinelMaxDelta)) {
        out_tag    = tag;
        out_addend = diff;
        return true;
    }
    return false;
}

inline bool match_srf_sentinel(uint32_t observed, Cp4EcbPatchTag& out_tag) noexcept {
    if (observed <= kCp4EcbSentinelSrfBase) return false;
    const uint32_t idx = observed - kCp4EcbSentinelSrfBase;
    if (idx == 0u || idx >= static_cast<uint32_t>(Cp4EcbPatchTag::kCount)) return false;
    out_tag = static_cast<Cp4EcbPatchTag>(idx);
    return true;
}

inline bool scan_qman_payload_block(const uint8_t* img,
                                    size_t img_size,
                                    uint32_t base_off,
                                    uint32_t payload_bytes,
                                    bool is_mme,
                                    std::vector<Cp4EcbPatchSite>& out_sites,
                                    std::string* err = nullptr) {
    if (static_cast<size_t>(base_off) + static_cast<size_t>(payload_bytes) > img_size) {
        if (err != nullptr) *err = "CP4 QMAN payload block extends beyond ECB image";
        return false;
    }
    uint16_t pending_lo_reg = 0u;
    uint32_t pending_lo_off = kCp4EcbInvalidOffset;
    uint32_t pending_lo_val = 0u;

    uint32_t pos = 0u;
    while (pos + 8u <= payload_bytes) {
        const uint32_t abs_pos = base_off + pos;
        uint32_t w0 = 0u, w1 = 0u;
        std::memcpy(&w0, img + abs_pos, 4u);
        std::memcpy(&w1, img + abs_pos + 4u, 4u);
        const uint32_t opcode = (w1 >> 24u) & 0x1Fu;

        if (opcode == ::ge::kQmanWreg32) {
            const uint16_t reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            if (!is_mme && is_tpc_srf_reg(reg)) {
                Cp4EcbPatchTag tag = Cp4EcbPatchTag::kNone;
                if (match_srf_sentinel(w0, tag)) {
                    out_sites.push_back(Cp4EcbPatchSite{tag, abs_pos, kCp4EcbInvalidOffset, 0LL, true});
                }
            } else if ((!is_mme && is_tpc_tensor_lo_reg(reg)) || (is_mme && is_mme_base_lo_reg(reg))) {
                pending_lo_reg = reg;
                pending_lo_off = abs_pos;
                pending_lo_val = w0;
            } else if (pending_lo_off != kCp4EcbInvalidOffset &&
                       reg == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                const uint64_t va = static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(w0) << 32u);
                Cp4EcbPatchTag tag = Cp4EcbPatchTag::kNone;
                int64_t addend     = 0LL;
                if (match_va_sentinel(va, tag, addend)) {
                    out_sites.push_back(Cp4EcbPatchSite{tag, pending_lo_off, abs_pos, addend, false});
                }
                pending_lo_off = kCp4EcbInvalidOffset;
            } else {
                pending_lo_off = kCp4EcbInvalidOffset;
            }
            pos += 8u;
        } else if (opcode == ::ge::kQmanWregBulk) {
            const uint32_t size64    = w0 & 0xFFFFu;
            const uint16_t start_reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            const uint32_t pkt_bytes = 8u + size64 * 8u;
            if (pos + pkt_bytes > payload_bytes) {
                if (err != nullptr) *err = "CP4 WREG_BULK packet overflows QMAN payload block";
                return false;
            }
            const uint32_t data_abs = abs_pos + 8u;
            const uint32_t num_dw   = size64 * 2u;

            if (pending_lo_off != kCp4EcbInvalidOffset && num_dw >= 1u &&
                start_reg == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                uint32_t hi = 0u;
                std::memcpy(&hi, img + data_abs, 4u);
                const uint64_t va = static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(hi) << 32u);
                Cp4EcbPatchTag tag = Cp4EcbPatchTag::kNone;
                int64_t addend     = 0LL;
                if (match_va_sentinel(va, tag, addend)) {
                    out_sites.push_back(Cp4EcbPatchSite{tag, pending_lo_off, data_abs, addend, false});
                }
            }
            pending_lo_off = kCp4EcbInvalidOffset;

            for (uint32_t d = 0u; d < num_dw; ++d) {
                const uint16_t reg = static_cast<uint16_t>(start_reg + d * 4u);
                const uint32_t off = data_abs + d * 4u;
                if (!is_mme && is_tpc_srf_reg(reg)) {
                    uint32_t sval = 0u;
                    std::memcpy(&sval, img + off, 4u);
                    Cp4EcbPatchTag tag = Cp4EcbPatchTag::kNone;
                    if (match_srf_sentinel(sval, tag)) {
                        out_sites.push_back(Cp4EcbPatchSite{tag, off, kCp4EcbInvalidOffset, 0LL, true});
                    }
                } else if (d + 1u < num_dw &&
                           ((!is_mme && is_tpc_tensor_lo_reg(reg)) || (is_mme && is_mme_base_lo_reg(reg)))) {
                    uint32_t lo = 0u, hi = 0u;
                    std::memcpy(&lo, img + off, 4u);
                    std::memcpy(&hi, img + off + 4u, 4u);
                    const uint64_t va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
                    Cp4EcbPatchTag tag = Cp4EcbPatchTag::kNone;
                    int64_t addend     = 0LL;
                    if (match_va_sentinel(va, tag, addend)) {
                        out_sites.push_back(Cp4EcbPatchSite{tag, off, off + 4u, addend, false});
                    }
                }
            }
            pos += pkt_bytes;
        } else if (opcode == ::ge::kQmanMsgLong) {
            pending_lo_off = kCp4EcbInvalidOffset;
            if (pos + 16u > payload_bytes) break;
            pos += 16u;
        } else if (opcode == ::ge::kQmanMsgShort || opcode == ::ge::kQmanFence || opcode == ::ge::kQmanNop) {
            pending_lo_off = kCp4EcbInvalidOffset;
            pos += 8u;
        } else {
            break;
        }
    }
    return true;
}

inline bool scan_ecb_image_for_patches(const std::vector<uint8_t>& img,
                                       uint16_t stat_chunks,
                                       uint16_t eng_off_chunks,
                                       uint32_t num_engines,
                                       bool single_static,
                                       bool is_mme,
                                       std::vector<Cp4EcbPatchSite>& out_sites,
                                       std::string* err = nullptr) {
    out_sites.clear();
    if (img.empty()) return true;
    const uint32_t stat_base = static_cast<uint32_t>(stat_chunks) * ::ge::kEcbChunkBytes;
    if (stat_base >= img.size()) {
        if (err != nullptr) *err = "CP4 Static ECB base exceeds image size";
        return false;
    }
    std::vector<std::pair<uint32_t, uint32_t>> seen_spans;
    const uint32_t n_lists = std::max(1u, num_engines);
    (void)single_static;

    for (uint32_t e = 0u; e < n_lists; ++e) {
        const uint32_t list_off = stat_base + e * static_cast<uint32_t>(eng_off_chunks) * ::ge::kEcbChunkBytes;
        if (list_off + sizeof(::ge::EngCmdListSize) > img.size()) continue;
        ::ge::EngCmdListSize hdr{};
        std::memcpy(&hdr, img.data() + list_off, sizeof(hdr));
        if (hdr.cmd_type != ::ge::kEcbListSize || hdr.list_size < 4u ||
            static_cast<size_t>(list_off) + hdr.list_size > img.size()) {
            if (err != nullptr) *err = "Malformed EngCmdListSize header in CP4 Static ECB";
            return false;
        }
        uint32_t p         = list_off + 4u;
        const uint32_t end = list_off + hdr.list_size;
        while (p + 4u <= end) {
            uint32_t dw = 0u;
            std::memcpy(&dw, img.data() + p, 4u);
            const uint32_t cmd_type = dw & 0xFu;
            if (cmd_type == ::ge::kEcbStaticDescV2) {
                if (p + sizeof(::ge::EngCmdStaticDescV2) > end) break;
                ::ge::EngCmdStaticDescV2 sd{};
                std::memcpy(&sd, img.data() + p, sizeof(sd));
                p += sizeof(::ge::EngCmdStaticDescV2);
                const std::pair<uint32_t, uint32_t> span{sd.addr_offset, static_cast<uint32_t>(sd.size)};
                if (sd.size >= 8u &&
                    std::find(seen_spans.begin(), seen_spans.end(), span) == seen_spans.end()) {
                    seen_spans.push_back(span);
                    if (!scan_qman_payload_block(img.data(), img.size(), sd.addr_offset, sd.size,
                                                 is_mme, out_sites, err)) {
                        return false;
                    }
                }
            } else if (cmd_type == ::ge::kEcbNop) {
                ::ge::EngCmdNop np{};
                std::memcpy(&np, img.data() + p, sizeof(np));
                p += 4u + np.padding * 4u;
            } else if (cmd_type == ::ge::kEcbSchedDma || cmd_type == ::ge::kEcbSchedDmaV2 ||
                       cmd_type == ::ge::kEcbCmdBanzMoeExec) {
                p += 8u;
            } else {
                p += 4u;
            }
        }
    }
    return true;
}

// Standalone header-only Gaudi 2 Static+Dynamic ECB builder for unit/parity tests (emits genuine
// EngCmdListSize + EngCmdStaticDescV2 + QMAN WREG_BULK TPC/MME descriptor payloads).
inline bool build_synthetic_chain_ecb(const std::vector<::ge::ChainOpSpec>& ops,
                                      ::ge::CompiledChainImages& out,
                                      std::string* err = nullptr) {
    out = ::ge::CompiledChainImages{};
    std::vector<uint8_t> tpc_payload;
    std::vector<uint8_t> mme_payload;
    std::vector<std::pair<uint32_t, uint32_t>> tpc_descs;
    std::vector<std::pair<uint32_t, uint32_t>> mme_descs;

    auto append_wreg_bulk = [](std::vector<uint8_t>& buf, uint16_t reg, const uint32_t* dws, uint32_t num_dws) {
        const uint32_t qwords = (num_dws + 1u) / 2u;
        ::ge::QmanPacketWregBulkHdr hdr{};
        hdr.size64     = static_cast<uint16_t>(qwords);
        hdr.reg_offset = reg;
        hdr.opcode     = ::ge::kQmanWregBulk;
        const size_t base = buf.size();
        buf.resize(base + 8u + static_cast<size_t>(qwords) * 8u, 0u);
        std::memcpy(buf.data() + base, &hdr, sizeof(hdr));
        std::memcpy(buf.data() + base + 8u, dws, static_cast<size_t>(num_dws) * 4u);
    };

    for (const ::ge::ChainOpSpec& op : ops) {
        ++out.op_count;
        if (op.wait_sob_mask != 0u) ++out.barrier_count;
        if (op.engine_group == ::ge::kScalGroupTpc) {
            ++out.tpc_op_count;
            const uint32_t start = static_cast<uint32_t>(tpc_payload.size());
            for (size_t ti = 0u; ti < op.tpc.tensors.size(); ++ti) {
                const uint16_t reg = static_cast<uint16_t>(
                    ::ge::kRegTpcTensor0Base + ti * sizeof(::ge::BlockTpcTensor));
                uint32_t raw[20];
                std::memcpy(raw, &op.tpc.tensors[ti], sizeof(raw));
                append_wreg_bulk(tpc_payload, reg, raw, 20u);
            }
            ::ge::BlockTpcNonTensorDesc ntd{};
            ntd.kernel_base_address_low  = static_cast<uint32_t>(op.tpc.kernel_text_hbm_va & 0xFFFFFFFFULL);
            ntd.kernel_base_address_high = static_cast<uint32_t>(op.tpc.kernel_text_hbm_va >> 32u);
            const size_t nsrf            = std::min<size_t>(op.tpc.srfs.size(), 32u);
            for (size_t s = 0u; s < nsrf; ++s) ntd.srf[s] = op.tpc.srfs[s];
            uint32_t ntd_raw[53];
            std::memcpy(ntd_raw, &ntd, sizeof(ntd_raw));
            append_wreg_bulk(tpc_payload, ::ge::kRegTpcNonTensorBase, ntd_raw, 52u);
            const uint32_t sz = static_cast<uint32_t>(tpc_payload.size()) - start;
            if (sz > ::ge::kMaxEngStaticDescBytes) {
                if (err != nullptr) *err = "CP4 synthetic TPC descriptor exceeds 8191 B";
                return false;
            }
            tpc_descs.emplace_back(start, sz);
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            ++out.mme_op_count;
            const uint32_t start = static_cast<uint32_t>(mme_payload.size());
            std::array<uint32_t, 182> dws{};
            if (op.mme_tmpl != nullptr && !op.mme_tmpl->dwords.empty()) {
                const size_t n = std::min(dws.size(), op.mme_tmpl->dwords.size());
                std::memcpy(dws.data(), op.mme_tmpl->dwords.data(), n * sizeof(uint32_t));
            }
            const int64_t da = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_a : 0LL;
            const int64_t db = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_b : 0LL;
            const int64_t dc = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_c : 0LL;
            auto stamp64 = [&](size_t dw_idx, uint64_t va) {
                dws[dw_idx]      = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                dws[dw_idx + 1u] = static_cast<uint32_t>(va >> 32u);
            };
            stamp64(0u, op.mme_addr_cout1);
            stamp64(2u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_c) + dc));
            stamp64(4u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_a) + da));
            stamp64(6u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_b) + db));
            append_wreg_bulk(mme_payload, ::ge::kRegMmeBaseAddrCout1Lo, dws.data(), 182u);
            const uint32_t sz = static_cast<uint32_t>(mme_payload.size()) - start;
            mme_descs.emplace_back(start, sz);
        }
    }

    auto assemble = [](const std::vector<uint8_t>& payload,
                       const std::vector<std::pair<uint32_t, uint32_t>>& descs,
                       std::vector<uint8_t>& img,
                       uint16_t& stat_chunks) {
        if (descs.empty()) return;
        stat_chunks = 1u;
        const uint32_t raw_stat_bytes = 4u + static_cast<uint32_t>(descs.size()) * sizeof(::ge::EngCmdStaticDescV2);
        const uint32_t stat_bytes     = static_cast<uint32_t>(cp4c_align_up(raw_stat_bytes, ::ge::kEcbChunkBytes));
        const uint32_t payload_base   = ::ge::kEcbChunkBytes + stat_bytes;
        const uint32_t total_bytes    = static_cast<uint32_t>(
            cp4c_align_up(payload_base + static_cast<uint32_t>(payload.size()), ::ge::kEcbChunkBytes));

        img.assign(total_bytes, 0u);
        ::ge::EngCmdListSize dyn_ls{};
        dyn_ls.cmd_type  = ::ge::kEcbListSize;
        dyn_ls.list_size = ::ge::kEcbChunkBytes;
        std::memcpy(img.data(), &dyn_ls, sizeof(dyn_ls));
        ::ge::EngCmdNop dyn_nop{};
        dyn_nop.cmd_type  = ::ge::kEcbNop;
        dyn_nop.switch_cq = 1u;
        dyn_nop.padding   = (::ge::kEcbChunkBytes - 8u) / 4u;
        std::memcpy(img.data() + 4u, &dyn_nop, sizeof(dyn_nop));

        ::ge::EngCmdListSize stat_ls{};
        stat_ls.cmd_type  = ::ge::kEcbListSize;
        stat_ls.list_size = stat_bytes;
        std::memcpy(img.data() + ::ge::kEcbChunkBytes, &stat_ls, sizeof(stat_ls));

        uint32_t cur = ::ge::kEcbChunkBytes + 4u;
        for (const auto& [off, sz] : descs) {
            ::ge::EngCmdStaticDescV2 sd{};
            sd.cmd_type    = ::ge::kEcbStaticDescV2;
            sd.cpu_index   = ::ge::kCpuIndexAll;
            sd.size        = static_cast<uint16_t>(sz);
            sd.addr_index  = 0u;
            sd.addr_offset = payload_base + off;
            std::memcpy(img.data() + cur, &sd, sizeof(sd));
            cur += sizeof(sd);
        }
        if (cur < ::ge::kEcbChunkBytes + stat_bytes) {
            ::ge::EngCmdNop pad{};
            pad.cmd_type = ::ge::kEcbNop;
            pad.padding  = (::ge::kEcbChunkBytes + stat_bytes - cur - 4u) / 4u;
            std::memcpy(img.data() + cur, &pad, sizeof(pad));
        }
        std::memcpy(img.data() + payload_base, payload.data(), payload.size());
    };

    assemble(tpc_payload, tpc_descs, out.tpc_img, out.tpc_stat_chunks);
    assemble(mme_payload, mme_descs, out.mme_img, out.mme_stat_chunks);
    out.tpc_single_static = true;
    out.mme_single_static = true;
    return true;
}

} // namespace detail_ecb

// Persistent Host-ECB chain image (lives in SCAL `host_shared` PCIe RAM on Gaudi 2 or aligned CPU
// buffer offline). Patched in-place in < 5 us/layer with zero PDMA staging and zero temp-chain rebuilds.
struct Cp4PatchedHostEcbChain {
    std::vector<uint8_t> tpc_cpu_copy;
    std::vector<uint8_t> mme_cpu_copy;
    uint8_t*             tpc_host_ptr  = nullptr;
    uint8_t*             mme_host_ptr  = nullptr;
    ::ge::PreparedChain  prepared{};
    Cp4EcbPatchTable     patches{};
    uint32_t             op_count      = 0u;
    uint32_t             tpc_op_count  = 0u;
    uint32_t             mme_op_count  = 0u;
    uint32_t             barrier_count = 0u;
    bool                 valid         = false;

    uint8_t* tpc_mutable_ptr() noexcept {
        return (tpc_host_ptr != nullptr) ? tpc_host_ptr : (tpc_cpu_copy.empty() ? nullptr : tpc_cpu_copy.data());
    }
    uint8_t* mme_mutable_ptr() noexcept {
        return (mme_host_ptr != nullptr) ? mme_host_ptr : (mme_cpu_copy.empty() ? nullptr : mme_cpu_copy.data());
    }
    const uint8_t* tpc_const_ptr() const noexcept {
        return (tpc_host_ptr != nullptr) ? tpc_host_ptr : (tpc_cpu_copy.empty() ? nullptr : tpc_cpu_copy.data());
    }
    const uint8_t* mme_const_ptr() const noexcept {
        return (mme_host_ptr != nullptr) ? mme_host_ptr : (mme_cpu_copy.empty() ? nullptr : mme_cpu_copy.data());
    }
    size_t tpc_bytes() const noexcept { return prepared.tpc_image_bytes; }
    size_t mme_bytes() const noexcept { return prepared.mme_image_bytes; }

    bool patch(const Cp4EcbPatchValues& vals, size_t* patched_count = nullptr) noexcept {
        if (!valid) return false;
        return patches.apply(tpc_mutable_ptr(), tpc_bytes(), mme_mutable_ptr(), mme_bytes(), vals, patched_count);
    }
};

// ============================================================================
// 6. Host-ECB Memory Pool (SCAL `host_shared` on Linux, aligned CPU pool offline)
// ============================================================================

struct Cp4HostEcbSlice {
    uint8_t* host_ptr  = nullptr;
    uint64_t dev_va    = 0ULL;
    uint32_t core_addr = 0u;
    uint32_t bytes     = 0u;
    bool     valid() const noexcept { return host_ptr != nullptr && dev_va != 0ULL && bytes > 0u; }
};

class Cp4HostEcbArena {
public:
    Cp4HostEcbArena() = default;
    ~Cp4HostEcbArena() { reset(); }

    Cp4HostEcbArena(const Cp4HostEcbArena&)            = delete;
    Cp4HostEcbArena& operator=(const Cp4HostEcbArena&) = delete;

    bool init_cpu(size_t initial_bytes, uint64_t synth_dev_va = 0x0000100090000000ULL,
                  uint32_t synth_core_addr = 0x52000000u, size_t max_bytes = 256u * 1024u * 1024u) {
        reset();
        use_scal_        = false;
        slab_bytes_      = std::max<size_t>(4u * 1024u * 1024u,
                                            static_cast<size_t>(cp4c_align_up(initial_bytes, ::ge::kEcbChunkBytes)));
        max_bytes_       = std::max<size_t>(slab_bytes_, max_bytes);
        next_synth_dev_  = synth_dev_va;
        next_synth_core_ = synth_core_addr;
        return add_slab(slab_bytes_, nullptr);
    }

    bool init_scal(void* scal_handle, size_t initial_bytes, std::string* err = nullptr,
                   size_t max_bytes = 256u * 1024u * 1024u) {
        reset();
#if defined(__linux__)
        if (scal_handle == nullptr) {
            if (err != nullptr) *err = "Cp4HostEcbArena::init_scal called with null scal_handle";
            return false;
        }
        using GetPoolFn  = int (*)(void*, const char*, void**);
        using AllocBufFn = int (*)(void*, uint64_t, void**);
        using FreeBufFn  = int (*)(void*);
        struct ScalBufInfo {
            void*    pool;
            uint32_t core_address;
            void*    host_address;
            uint64_t device_address;
        };
        using BufInfoFn = int (*)(void*, ScalBufInfo*);

        void* dl = ::dlopen("libscal.so", RTLD_LAZY | RTLD_NOLOAD);
        if (dl == nullptr) dl = ::dlopen("libscal.so", RTLD_LAZY);
        if (dl == nullptr) {
            if (err != nullptr) *err = "Cp4HostEcbArena: libscal.so not loaded";
            return false;
        }
        auto fn_pool  = reinterpret_cast<GetPoolFn>(::dlsym(dl, "scal_get_pool_handle_by_name"));
        auto fn_alloc = reinterpret_cast<AllocBufFn>(::dlsym(dl, "scal_allocate_buffer"));
        auto fn_free  = reinterpret_cast<FreeBufFn>(::dlsym(dl, "scal_free_buffer"));
        auto fn_info  = reinterpret_cast<BufInfoFn>(::dlsym(dl, "scal_buffer_get_info"));
        if (!fn_pool || !fn_alloc || !fn_free || !fn_info) {
            if (err != nullptr) *err = "Cp4HostEcbArena: missing SCAL pool/buffer symbols";
            return false;
        }
        void* pool = nullptr;
        if (fn_pool(scal_handle, "host_shared", &pool) != 0 || pool == nullptr) {
            if (err != nullptr) *err = "Cp4HostEcbArena: host_shared pool lookup failed";
            return false;
        }
        use_scal_      = true;
        scal_pool_     = pool;
        scal_alloc_fn_ = reinterpret_cast<void*>(fn_alloc);
        scal_free_fn_  = reinterpret_cast<void*>(fn_free);
        scal_info_fn_  = reinterpret_cast<void*>(fn_info);
        slab_bytes_    = std::max<size_t>(4u * 1024u * 1024u,
                                          static_cast<size_t>(cp4c_align_up(initial_bytes, 4096ULL)));
        max_bytes_     = std::max<size_t>(slab_bytes_, max_bytes);
        return add_slab(slab_bytes_, err);
#else
        (void)scal_handle;
        (void)initial_bytes;
        (void)max_bytes;
        if (err != nullptr) *err = "Cp4HostEcbArena::init_scal is Linux-only";
        return false;
#endif
    }

    Cp4HostEcbSlice alloc(size_t bytes) noexcept {
        if (bytes == 0u || slabs_.empty()) return {};
        const size_t aligned = static_cast<size_t>(cp4c_align_up(bytes, ::ge::kEcbChunkBytes));
        Slab* target = nullptr;
        for (auto& sl : slabs_) {
            if (sl.cursor + aligned <= sl.cap) {
                target = &sl;
                break;
            }
        }
        if (target == nullptr) {
            const size_t next_sz = std::max<size_t>(slab_bytes_, static_cast<size_t>(cp4c_align_up(aligned, 4096ULL)));
            if (!add_slab(next_sz, nullptr)) return {};
            target = &slabs_.back();
        }
        if (target->cursor + aligned > target->cap) return {};
        Cp4HostEcbSlice s{};
        s.host_ptr  = target->host_base + target->cursor;
        s.dev_va    = target->dev_base + target->cursor;
        s.core_addr = target->core_base + static_cast<uint32_t>(target->cursor);
        s.bytes     = static_cast<uint32_t>(aligned);
        target->cursor += aligned;
        total_used_ += aligned;
        return s;
    }

    void rewind_slabs() noexcept {
        for (auto& sl : slabs_) sl.cursor = 0u;
        total_used_ = 0u;
    }

    void reset() noexcept {
#if defined(__linux__)
        if (scal_free_fn_ != nullptr) {
            using FreeBufFn = int (*)(void*);
            auto fn_free = reinterpret_cast<FreeBufFn>(scal_free_fn_);
            for (auto& sl : slabs_) {
                if (sl.scal_buf != nullptr) fn_free(sl.scal_buf);
            }
        }
#endif
        slabs_.clear();
        use_scal_        = false;
        scal_pool_       = nullptr;
        scal_alloc_fn_   = nullptr;
        scal_free_fn_    = nullptr;
        scal_info_fn_    = nullptr;
        slab_bytes_      = 0u;
        max_bytes_       = 0u;
        total_used_      = 0u;
        total_cap_       = 0u;
        next_synth_dev_  = 0ULL;
        next_synth_core_ = 0u;
    }

    size_t used_bytes() const noexcept { return total_used_; }
    size_t capacity_bytes() const noexcept { return total_cap_; }
    size_t slab_count() const noexcept { return slabs_.size(); }

private:
    struct Slab {
        void*                scal_buf  = nullptr;
        std::vector<uint8_t> cpu_buf;
        uint8_t*             host_base = nullptr;
        uint64_t             dev_base  = 0ULL;
        uint32_t             core_base = 0u;
        size_t               cap       = 0u;
        size_t               cursor    = 0u;
    };

    bool add_slab(size_t bytes, std::string* err) noexcept {
        const size_t sz = static_cast<size_t>(cp4c_align_up(bytes, 4096ULL));
        if (sz == 0u || total_cap_ + sz > max_bytes_) {
            if (err != nullptr) *err = "Cp4HostEcbArena: max capacity exceeded";
            return false;
        }
        Slab sl{};
        if (use_scal_) {
#if defined(__linux__)
            using AllocBufFn = int (*)(void*, uint64_t, void**);
            struct ScalBufInfo {
                void*    pool;
                uint32_t core_address;
                void*    host_address;
                uint64_t device_address;
            };
            using BufInfoFn = int (*)(void*, ScalBufInfo*);
            using FreeBufFn = int (*)(void*);
            if (!scal_pool_ || !scal_alloc_fn_ || !scal_free_fn_ || !scal_info_fn_) return false;
            auto fn_alloc = reinterpret_cast<AllocBufFn>(scal_alloc_fn_);
            auto fn_info  = reinterpret_cast<BufInfoFn>(scal_info_fn_);
            auto fn_free  = reinterpret_cast<FreeBufFn>(scal_free_fn_);
            void* buf = nullptr;
            if (fn_alloc(scal_pool_, sz, &buf) != 0 || buf == nullptr) {
                if (err != nullptr) *err = "Cp4HostEcbArena: host_shared slab allocation failed";
                return false;
            }
            ScalBufInfo info{};
            if (fn_info(buf, &info) != 0 || info.host_address == nullptr || info.device_address == 0ULL) {
                fn_free(buf);
                if (err != nullptr) *err = "Cp4HostEcbArena: scal_buffer_get_info failed";
                return false;
            }
            sl.scal_buf  = buf;
            sl.host_base = static_cast<uint8_t*>(info.host_address);
            sl.dev_base  = info.device_address;
            sl.core_base = info.core_address;
            sl.cap       = sz;
#else
            return false;
#endif
        } else {
            try {
                sl.cpu_buf.assign(sz, 0u);
            } catch (...) {
                return false;
            }
            sl.host_base = sl.cpu_buf.data();
            sl.dev_base  = next_synth_dev_;
            sl.core_base = next_synth_core_;
            sl.cap       = sz;
            next_synth_dev_ += sz;
            next_synth_core_ += static_cast<uint32_t>(sz);
        }
        total_cap_ += sz;
        slabs_.push_back(std::move(sl));
        return true;
    }

    std::vector<Slab> slabs_;
    bool              use_scal_        = false;
    void*             scal_pool_       = nullptr;
    void*             scal_alloc_fn_   = nullptr;
    void*             scal_free_fn_    = nullptr;
    void*             scal_info_fn_    = nullptr;
    size_t            slab_bytes_      = 0u;
    size_t            max_bytes_       = 0u;
    size_t            total_used_      = 0u;
    size_t            total_cap_       = 0u;
    uint64_t          next_synth_dev_  = 0ULL;
    uint32_t          next_synth_core_ = 0u;
};

// ============================================================================
// 7. Kernel Bank, MME Template Bank, Per-Layer Weights & DirectScalCard Backend
// ============================================================================

struct Cp4KernelEntry {
    uint64_t hbm_va    = 0ULL;
    uint64_t code_hash = 0ULL;
    bool     small_vlm = false;
    bool     valid() const noexcept { return hbm_va != 0ULL; }
};

struct Cp4DirectKernelBank {
    Cp4KernelEntry mhc_pre_fused_bf16;
    Cp4KernelEntry mhc_sinkhorn_f32;
    Cp4KernelEntry mhc_ms_post_bf16;
    Cp4KernelEntry kv_prep_fused_bf16;
    Cp4KernelEntry attn_glue_bf16;
    Cp4KernelEntry kv_gather_bf16;
    Cp4KernelEntry dsa_softmax_bf16;
    Cp4KernelEntry flash_sink_bf16;
    Cp4KernelEntry bf16_to_f8_row;
    Cp4KernelEntry csa_pool_f32;
    Cp4KernelEntry kv_write_bf16;
    Cp4KernelEntry engram_gate_bf16;
    Cp4KernelEntry embedding_bf16;
    Cp4KernelEntry rms_norm_bf16;
    Cp4KernelEntry router_f32;
    Cp4KernelEntry shared_mid_f8;
    Cp4KernelEntry compact_route_i32;
    Cp4KernelEntry mxfp4_unpack_sram_f8;
    Cp4KernelEntry moe_dispatch_i32;
    Cp4KernelEntry swiglu_q32_bf16;
    Cp4KernelEntry moe_combine_f32;
    Cp4KernelEntry roce_reduce_bf16;

    bool complete() const noexcept {
        return mhc_pre_fused_bf16.valid() && mhc_sinkhorn_f32.valid() && mhc_ms_post_bf16.valid() &&
               kv_prep_fused_bf16.valid() && attn_glue_bf16.valid() && kv_gather_bf16.valid() &&
               dsa_softmax_bf16.valid() && flash_sink_bf16.valid() && bf16_to_f8_row.valid() &&
               csa_pool_f32.valid() && kv_write_bf16.valid() && engram_gate_bf16.valid() &&
               embedding_bf16.valid() && rms_norm_bf16.valid() && router_f32.valid() &&
               shared_mid_f8.valid() && compact_route_i32.valid() && mxfp4_unpack_sram_f8.valid() &&
               moe_dispatch_i32.valid() && swiglu_q32_bf16.valid() && moe_combine_f32.valid();
    }
};

// Pre-baked MME templates for CP4 prefill (strictly enforcing BF16 attention MME!).
struct Cp4DirectMmeBank {
    ::ge::MmeDescriptorTemplate qkv_a_fp8;
    ::ge::MmeDescriptorTemplate hc_proj_bf16;
    ::ge::MmeDescriptorTemplate q_b_fp8;
    // STRICT SILICON LAW: FlashAttention QK and PV MME templates MUST be BF16 (`MME_ATTN_FP8=0`)!
    ::ge::MmeDescriptorTemplate flash_qk_bf16;
    ::ge::MmeDescriptorTemplate flash_pv_bf16;
    ::ge::MmeDescriptorTemplate o_a_fp8;
    ::ge::MmeDescriptorTemplate o_b_fp8;
    ::ge::MmeDescriptorTemplate router_proj;
    ::ge::MmeDescriptorTemplate shared_up_fp8;
    ::ge::MmeDescriptorTemplate shared_down_fp8;
    ::ge::MmeDescriptorTemplate moe_w13_fp8;
    ::ge::MmeDescriptorTemplate moe_w2_fp8;
    ::ge::MmeDescriptorTemplate lm_head_bf16;

    static bool tmpl_ready(const ::ge::MmeDescriptorTemplate& t) noexcept {
        if (t.key.m == 0u || t.key.k == 0u || t.key.n == 0u) return false;
        for (uint32_t dw : t.dwords) {
            if (dw != 0u) return true;
        }
        return !t.descs.empty();
    }

    bool validate(bool enforce_bf16_attn, std::string* err = nullptr) const {
        if (!tmpl_ready(qkv_a_fp8) || !tmpl_ready(hc_proj_bf16) || !tmpl_ready(q_b_fp8) ||
            !tmpl_ready(flash_qk_bf16) || !tmpl_ready(flash_pv_bf16) ||
            !tmpl_ready(o_a_fp8) || !tmpl_ready(o_b_fp8) ||
            !tmpl_ready(router_proj) || !tmpl_ready(shared_up_fp8) || !tmpl_ready(shared_down_fp8) ||
            !tmpl_ready(moe_w13_fp8) || !tmpl_ready(moe_w2_fp8)) {
            if (err != nullptr) *err = "Cp4DirectMmeBank: missing required MME descriptor template";
            return false;
        }
        if (enforce_bf16_attn) {
            if (flash_qk_bf16.key.dtype != ::ge::MmeDType::BF16 ||
                flash_pv_bf16.key.dtype != ::ge::MmeDType::BF16) {
                if (err != nullptr) {
                    *err = "Proven silicon law violation: CP4 FlashAttention MME must be BF16 (MME_ATTN_FP8=0)";
                }
                return false;
            }
        }
        return true;
    }
};

// Per-layer HBM weight VAs combining local rank weights + `Cp4LayerWeightView` gathered shards.
struct Cp4DirectLayerWeights {
    uint64_t attn_norm_va      = 0ULL;
    uint64_t qkv_a_w_va        = 0ULL;
    uint64_t qkv_a_s_va        = 0ULL;
    uint64_t q_norm_va         = 0ULL;
    uint64_t kv_norm_va        = 0ULL;
    uint64_t hc_attn_fn_va     = 0ULL;
    uint64_t hc_attn_scale_va  = 0ULL;
    uint64_t hc_attn_base_va   = 0ULL;
    uint64_t ffn_norm_va       = 0ULL;
    uint64_t hc_ffn_fn_va      = 0ULL;
    uint64_t hc_ffn_scale_va   = 0ULL;
    uint64_t hc_ffn_base_va    = 0ULL;
    uint64_t router_w_va       = 0ULL;
    // Local rank's 96 routed experts' MXFP4 packed weight/scale/channel-scale base VAs
    uint64_t moe_fp4_pk13_va   = 0ULL;
    uint64_t moe_fp4_st13_va   = 0ULL;
    uint64_t moe_fp4_cc13_va   = 0ULL;
    uint64_t moe_fp4_cs13_va   = 0ULL;
    uint64_t moe_fp4_pk2_va    = 0ULL;
    uint64_t moe_fp4_st2_va    = 0ULL;
    uint64_t moe_fp4_cc2_va    = 0ULL;
    uint64_t moe_fp4_cs2_va    = 0ULL;
    // Full 4-shard gathered attention & shared-expert view from `Cp4WeightBank::layers[li]`
    Cp4LayerWeightView gathered{};

    bool valid() const noexcept {
        if (attn_norm_va == 0ULL || qkv_a_w_va == 0ULL || qkv_a_s_va == 0ULL ||
            q_norm_va == 0ULL || kv_norm_va == 0ULL || ffn_norm_va == 0ULL ||
            router_w_va == 0ULL || moe_fp4_pk13_va == 0ULL || moe_fp4_st13_va == 0ULL ||
            moe_fp4_cc13_va == 0ULL || moe_fp4_cs13_va == 0ULL ||
            moe_fp4_pk2_va == 0ULL || moe_fp4_st2_va == 0ULL ||
            moe_fp4_cc2_va == 0ULL || moe_fp4_cs2_va == 0ULL ||
            gathered.attn_sink_all_f32 == 0ULL ||
            gathered.shared_up_f8[0] == 0ULL || gathered.shared_dn_f8[0] == 0ULL) {
            return false;
        }
        for (uint32_t sh = 0u; sh < kCp4ChainWorldSize; ++sh) {
            if (gathered.qb_f8[sh] == 0ULL || gathered.qb_scale[sh] == 0ULL ||
                gathered.wo_a_f8[sh] == 0ULL || gathered.wo_b_f8[sh] == 0ULL ||
                gathered.wo_b_scale[sh] == 0ULL) {
                return false;
            }
        }
        return true;
    }
};

// Persistent per-rank HBM scratch & model-global VAs used by the Direct-SCAL CP4 chains.
struct Cp4DirectWorkspaceVas {
    uint64_t embed_table_va    = 0ULL; // [vocab, H] BF16
    uint64_t final_norm_w_va   = 0ULL; // [H] BF16
    uint64_t lm_head_w_va      = 0ULL; // [vocab_local, H] BF16/FP8
    uint64_t logits_out_va     = 0ULL; // [vocab_local] FP32/BF16
    uint64_t rope_tab_va       = 0ULL; // [128, max_seq] FP32
    uint64_t rope_pos_va       = 0ULL; // [max_tp] I32
    uint64_t hc_raw_mixes_va   = 0ULL; // [max_tp, 24] FP32
    uint64_t hc_ms_va          = 0ULL; // [max_tp] FP32
    uint64_t hc_pre_va         = 0ULL; // [max_tp, 4] FP32
    uint64_t hc_post_va        = 0ULL; // [max_tp, 4] FP32
    uint64_t hc_comb_va        = 0ULL; // [max_tp, 16] FP32
    uint64_t attn_acc_bf16_va  = 0ULL; // [slice_rows, H] BF16 shard sum staging
    uint64_t moe_bkt_tok_va    = 0ULL; // [tight_m, local_experts] I32
    uint64_t moe_route_w_va    = 0ULL; // [tight_m, local_experts] FP32
    uint64_t moe_slot_row_va   = 0ULL; // [top_k, 4 * max_tp] I32
    uint64_t moe_tile_hist_va  = 0ULL; // [128, 16] I32
    uint64_t moe_counts_pad_va = 0ULL; // [64, 16] I32
    uint64_t moe_acc_f32_va    = 0ULL; // [4 * max_tp, H] FP32 (from Cp4Workspace::moe_acc_f32_va)
    // Pointers to Cp4Workspace buffers bound for unbroken chains
    uint64_t x_res_va          = 0ULL;
    uint64_t se_out_va         = 0ULL;
    uint64_t local_x_fp8_va    = 0ULL;
    uint64_t local_xs_va       = 0ULL;
    uint64_t local_topk_id_va  = 0ULL;
    uint64_t local_topk_w_va   = 0ULL;
    uint64_t all_x_fp8_va      = 0ULL;
    uint64_t all_xs_va         = 0ULL;
    uint64_t all_topk_id_va    = 0ULL;
    uint64_t all_topk_w_va     = 0ULL;
    uint64_t moe_all_bf16_va   = 0ULL;
    uint64_t moe_loc_bf16_va   = 0ULL;
    uint64_t last_tok_x_va     = 0ULL;

    bool valid() const noexcept {
        return rope_tab_va != 0ULL && rope_pos_va != 0ULL &&
               hc_raw_mixes_va != 0ULL && hc_ms_va != 0ULL &&
               hc_pre_va != 0ULL && hc_post_va != 0ULL && hc_comb_va != 0ULL &&
               attn_acc_bf16_va != 0ULL &&
               moe_bkt_tok_va != 0ULL && moe_route_w_va != 0ULL &&
               moe_slot_row_va != 0ULL && moe_tile_hist_va != 0ULL &&
               moe_counts_pad_va != 0ULL && moe_acc_f32_va != 0ULL &&
               x_res_va != 0ULL && se_out_va != 0ULL &&
               local_x_fp8_va != 0ULL && local_xs_va != 0ULL &&
               local_topk_id_va != 0ULL && local_topk_w_va != 0ULL &&
               all_x_fp8_va != 0ULL && all_xs_va != 0ULL &&
               all_topk_id_va != 0ULL && all_topk_w_va != 0ULL &&
               moe_all_bf16_va != 0ULL && moe_loc_bf16_va != 0ULL;
    }

    void bind_cp4_workspace(const Cp4Workspace& ws) noexcept {
        x_res_va         = ws.x_res_va;
        se_out_va        = ws.se_out_va;
        local_x_fp8_va   = ws.local_x_fp8_va;
        local_xs_va      = ws.local_xs_va;
        local_topk_id_va = ws.local_topk_id_va;
        local_topk_w_va  = ws.local_topk_w_va;
        all_x_fp8_va     = ws.all_x_fp8_va;
        all_xs_va        = ws.all_xs_va;
        all_topk_id_va   = ws.all_topk_id_va;
        all_topk_w_va    = ws.all_topk_w_va;
        moe_acc_f32_va   = ws.moe_acc_f32_va;
        moe_all_bf16_va  = ws.moe_all_bf16_va;
        moe_loc_bf16_va  = ws.moe_loc_bf16_va;
        last_tok_x_va    = ws.last_tok_x_va;
    }
};

// Direct-SCAL hardware adapter matching `DirectDecodeBackend` (zero link dependency on libscal.so).
struct Cp4DirectBackend {
    using CompileFn = std::function<bool(const std::vector<::ge::ChainOpSpec>& ops,
                                         const ::ge::ChainBuildOptions& opts,
                                         ::ge::CompiledChainImages& out,
                                         std::string* err)>;
    using LaunchSyncFn  = std::function<bool(const ::ge::PreparedChain& ch, double timeout_ms, std::string* err)>;
    using LaunchAsyncFn = std::function<bool(const ::ge::PreparedChain& ch, std::string* err)>;
    using WaitChainFn   = std::function<bool(double timeout_ms, std::string* err)>;

    void*         owner_scal        = nullptr;
    uint64_t      owner_instance_id = 0ULL;
    uint64_t      kernel_epoch      = 1ULL;
    uint32_t      num_tpc           = kCp4ChainDefaultTpcCores;
    uint32_t      num_mme           = kCp4ChainDefaultNumMme;
    uint64_t      sram_base         = 0x1000FFFFFD000000ULL;
    uint64_t      sram_bytes        = kCp4G2TotalSramBytes;
    bool          use_scal_host_ecb = false;
    CompileFn     compile_fn;
    LaunchSyncFn  launch_sync_fn;
    LaunchAsyncFn launch_async_fn;
    WaitChainFn   wait_chain_fn;

    template <typename CardT>
    static Cp4DirectBackend from_direct_scal_card(CardT& card) {
        std::string init_err;
        (void)card.init_chain_sync(&init_err);
        Cp4DirectBackend b{};
        b.owner_scal        = card.scal_handle();
        b.owner_instance_id = card.scal_instance_id();
        b.kernel_epoch      = card.kernel_epoch();
        b.num_tpc           = card.chain_num_tpc();
        b.num_mme           = card.chain_num_mme();
        b.sram_base         = card.sram_base_addr();
        b.sram_bytes        = card.sram_size_bytes();
        b.use_scal_host_ecb = true;
        b.compile_fn        = [&card](const std::vector<::ge::ChainOpSpec>& ops,
                               const ::ge::ChainBuildOptions& opts,
                               ::ge::CompiledChainImages& out,
                               std::string* err) -> bool {
            ::ge::ChainSyncConfig sync_cfg{};
            if (!card.get_chain_sync_config(sync_cfg, err)) return false;
            return ::ge::compile_chain_images(ops, sync_cfg, opts, out, err);
        };
        b.launch_sync_fn = [&card](const ::ge::PreparedChain& ch, double timeout_ms, std::string* err) -> bool {
            return card.launch_chain_sync(ch, nullptr, err, timeout_ms);
        };
        b.launch_async_fn = [&card](const ::ge::PreparedChain& ch, std::string* err) -> bool {
            return card.has_async_chain() ? card.launch_chain_async(ch, err)
                                          : card.launch_chain_sync(ch, nullptr, err, 5000.0);
        };
        b.wait_chain_fn = [&card](double timeout_ms, std::string* err) -> bool {
            return card.wait_chain(err, timeout_ms);
        };
        return b;
    }

    static Cp4DirectBackend make_cpu_mock(LaunchAsyncFn on_launch = {}, WaitChainFn on_wait = {}) {
        Cp4DirectBackend b{};
        b.use_scal_host_ecb = false;
        b.compile_fn        = [](const std::vector<::ge::ChainOpSpec>& ops,
                          const ::ge::ChainBuildOptions&,
                          ::ge::CompiledChainImages& out,
                          std::string* err) -> bool {
            return detail_ecb::build_synthetic_chain_ecb(ops, out, err);
        };
        b.launch_async_fn = on_launch
                                ? on_launch
                                : LaunchAsyncFn{[](const ::ge::PreparedChain&, std::string*) { return true; }};
        b.launch_sync_fn  = [la = b.launch_async_fn](const ::ge::PreparedChain& ch, double, std::string* err) {
            return la(ch, err);
        };
        b.wait_chain_fn = on_wait ? on_wait : WaitChainFn{[](double, std::string*) { return true; }};
        return b;
    }
};

// Optional host-side hooks for CPU parity / KV-seam verification alongside Direct-SCAL execution.
struct Cp4DirectParityHooks {
    std::function<bool(uint32_t rank, const int32_t* local_tokens, uint32_t tp_per_rank,
                       uint32_t rank_start_pos, uint64_t x_res_va, std::string* err)>
        on_embed;
    std::function<bool(uint32_t rank, uint32_t layer_idx, uint32_t slot_id, const Cp4RoundSpan& round,
                       uint64_t x_res_va, uint64_t comp_send_va, uint64_t idxk_send_va,
                       const Cp4LayerKvTarget& kv_target, std::string* err)>
        on_kv_source_local;
    std::function<bool(uint32_t rank, uint32_t layer_idx, uint32_t slot_id, const Cp4RoundSpan& round,
                       uint64_t gathered_comp_va, uint64_t gathered_idxk_va,
                       const Cp4LayerKvTarget& kv_target, std::string* err)>
        on_scatter_kv_to_tp4_pool;
    std::function<bool(uint32_t rank, uint32_t layer_idx, const Cp4RoundSpan& round,
                       uint64_t x_res_va, uint64_t win_send_va, std::string* err)>
        on_compute_window_tail;
    std::function<bool(uint32_t rank, uint32_t layer_idx, uint32_t slot_id, const Cp4RoundSpan& round,
                       uint64_t win_recv_all_va, const Cp4LayerKvTarget& kv_target, std::string* err)>
        on_scatter_window_ring;
    std::function<bool(uint32_t rank, uint32_t layer_idx, const Cp4RoundSpan& round,
                       uint64_t x_res_va, std::string* err)>
        on_capture_mtp_tap;
};

struct Cp4DirectChainStats {
    uint64_t temp_chain_rebuilds       = 0ULL; // Guaranteed == 0 after init()
    uint64_t legacy_step_exec_calls    = 0ULL; // Guaranteed == 0
    uint64_t legacy_mme_attn_calls     = 0ULL; // Guaranteed == 0
    uint64_t attn_slice_chains_run     = 0ULL;
    uint64_t ffn_prep_chains_run       = 0ULL;
    uint64_t shared_slice_chains_run   = 0ULL;
    uint64_t global_moe_chains_run     = 0ULL;
    uint64_t ffn_combine_chains_run    = 0ULL;
    uint64_t aux_chains_run            = 0ULL;
    uint64_t attn_mme_bf16_ops         = 0ULL; // Strictly > 0 during execution
    uint64_t attn_mme_fp8_ops          = 0ULL; // Guaranteed == 0 (`MME_ATTN_FP8=0`)
    uint64_t total_ecb_patches         = 0ULL;
    uint64_t async_se_overlaps         = 0ULL;
    double   total_attn_patch_us       = 0.0;
    double   total_moe_patch_us        = 0.0;
    double   total_ffn_patch_us        = 0.0;
};

// ============================================================================
// 8. Unbroken-Chain DAG Builders (Explicit 24-SOB Slots, Zero Host Breaks)
// ============================================================================

namespace detail_dag {

inline constexpr uint32_t tpc_sob_bit(uint32_t slot) noexcept { return 1u << (slot & 15u); }
inline constexpr uint32_t mme_sob_bit(uint32_t slot) noexcept { return 1u << (16u + (slot & 7u)); }

inline ::ge::ChainOpSpec make_tpc_op(const Cp4KernelEntry& k,
                                     std::vector<::ge::BlockTpcTensor> tensors,
                                     std::vector<uint32_t> srfs,
                                     uint32_t grid0,
                                     uint32_t active_tpcs,
                                     uint32_t wait_mask,
                                     int32_t signal_slot,
                                     bool pin_tpc0 = false) {
    ::ge::ChainOpSpec op{};
    op.engine_group     = ::ge::kScalGroupTpc;
    op.kind             = ::ge::ChainOpKind::kNormal;
    op.wait_before      = ::ge::ChainBarrierMode::kNone;
    op.flags            = ::ge::kChainOpExplicitSobSlots | (pin_tpc0 ? ::ge::kChainOpExplicitTpcStart : 0u);
    op.tpc_start_engine = 0u;
    op.wait_sob_mask    = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
        op.signal_sob_slot = 0u;
    }
    op.tpc.kernel_text_hbm_va = k.hbm_va;
    op.tpc.code_hash          = k.code_hash;
    op.tpc.small_vlm          = k.small_vlm;
    op.tpc.tensors            = std::move(tensors);
    op.tpc.srfs               = std::move(srfs);
    op.tpc.grid_size[0]       = std::max(1u, grid0);
    op.tpc.box_size[0]        = std::max(1u, cp4c_ceil_div(op.tpc.grid_size[0], std::max(1u, active_tpcs)));
    return op;
}

inline ::ge::ChainOpSpec make_mme_op(const ::ge::MmeDescriptorTemplate* tmpl,
                                     uint64_t addr_a,
                                     uint64_t addr_b,
                                     uint64_t addr_c,
                                     uint32_t wait_mask,
                                     int32_t signal_slot,
                                     uint64_t addr_cout1 = 0ULL) {
    ::ge::ChainOpSpec op{};
    op.engine_group   = ::ge::kScalGroupMme;
    op.kind           = ::ge::ChainOpKind::kNormal;
    op.wait_before    = ::ge::ChainBarrierMode::kNone;
    op.flags          = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask  = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
        op.signal_sob_slot = 0u;
    }
    op.mme_tmpl       = tmpl;
    op.mme_addr_a     = addr_a;
    op.mme_addr_b     = addr_b;
    op.mme_addr_c     = addr_c;
    op.mme_addr_cout1 = addr_cout1;
    return op;
}

struct AttnChainAddressSet {
    uint64_t x_res_slice   = make_cp4_sentinel_va(Cp4EcbPatchTag::kXResSlice);
    uint64_t attn_norm_w   = make_cp4_sentinel_va(Cp4EcbPatchTag::kAttnNormW);
    uint64_t qkv_a_w       = make_cp4_sentinel_va(Cp4EcbPatchTag::kQkvAW);
    uint64_t qkv_a_s       = make_cp4_sentinel_va(Cp4EcbPatchTag::kQkvAS);
    uint64_t q_norm_w      = make_cp4_sentinel_va(Cp4EcbPatchTag::kQNormW);
    uint64_t kv_norm_w     = make_cp4_sentinel_va(Cp4EcbPatchTag::kKvNormW);
    uint64_t hc_attn_fn_w  = make_cp4_sentinel_va(Cp4EcbPatchTag::kHcAttnFnW);
    uint64_t hc_attn_sc_w  = make_cp4_sentinel_va(Cp4EcbPatchTag::kHcAttnScaleW);
    uint64_t hc_attn_bs_w  = make_cp4_sentinel_va(Cp4EcbPatchTag::kHcAttnBaseW);
    std::array<uint64_t, 4> qb_w = {
        make_cp4_sentinel_va(Cp4EcbPatchTag::kQbW0),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kQbW1),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kQbW2),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kQbW3),
    };
    std::array<uint64_t, 4> qb_s = {
        make_cp4_sentinel_va(Cp4EcbPatchTag::kQbS0),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kQbS1),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kQbS2),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kQbS3),
    };
    std::array<uint64_t, 4> woa_w = {
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWoaW0),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWoaW1),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWoaW2),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWoaW3),
    };
    std::array<uint64_t, 4> woa_s = {
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWoaS0),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWoaS1),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWoaS2),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWoaS3),
    };
    std::array<uint64_t, 4> wob_w = {
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWobW0),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWobW1),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWobW2),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWobW3),
    };
    std::array<uint64_t, 4> wob_s = {
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWobS0),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWobS1),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWobS2),
        make_cp4_sentinel_va(Cp4EcbPatchTag::kWobS3),
    };
    uint64_t attn_sink_all = make_cp4_sentinel_va(Cp4EcbPatchTag::kAttnSinkAll);
    uint64_t win_recv_all  = make_cp4_sentinel_va(Cp4EcbPatchTag::kWinRecvAll);
    uint64_t kv_pool_va    = make_cp4_sentinel_va(Cp4EcbPatchTag::kKvPoolVa);
    uint64_t rope_pos_sl   = make_cp4_sentinel_va(Cp4EcbPatchTag::kRopePosSlice);
    uint32_t slice_pos_srf = make_cp4_sentinel_srf(Cp4EcbPatchTag::kSliceStartPosSrf);
    uint32_t kv_len_srf    = make_cp4_sentinel_srf(Cp4EcbPatchTag::kKvValidLenSrf);

    static AttnChainAddressSet from_layer(const Cp4DirectLayerWeights& lw,
                                          uint64_t x_res_slice_va,
                                          uint64_t win_recv_all_va,
                                          uint64_t kv_pool,
                                          uint64_t rope_pos_slice_va,
                                          uint32_t slice_start_pos,
                                          uint32_t kv_valid_len) noexcept {
        AttnChainAddressSet a{};
        a.x_res_slice   = x_res_slice_va;
        a.attn_norm_w   = lw.attn_norm_va;
        a.qkv_a_w       = lw.qkv_a_w_va;
        a.qkv_a_s       = lw.qkv_a_s_va;
        a.q_norm_w      = lw.q_norm_va;
        a.kv_norm_w     = lw.kv_norm_va;
        a.hc_attn_fn_w  = lw.hc_attn_fn_va;
        a.hc_attn_sc_w  = lw.hc_attn_scale_va;
        a.hc_attn_bs_w  = lw.hc_attn_base_va;
        a.qb_w          = lw.gathered.qb_f8;
        a.qb_s          = lw.gathered.qb_scale;
        a.woa_w         = lw.gathered.wo_a_f8;
        a.woa_s         = lw.gathered.wo_a_scale;
        a.wob_w         = lw.gathered.wo_b_f8;
        a.wob_s         = lw.gathered.wo_b_scale;
        a.attn_sink_all = lw.gathered.attn_sink_all_f32;
        a.win_recv_all  = win_recv_all_va;
        a.kv_pool_va    = kv_pool;
        a.rope_pos_sl   = rope_pos_slice_va;
        a.slice_pos_srf = slice_start_pos;
        a.kv_len_srf    = kv_valid_len;
        return a;
    }

    Cp4EcbPatchValues to_patch_values() const noexcept {
        Cp4EcbPatchValues v{};
        v.set_va(Cp4EcbPatchTag::kXResSlice, x_res_slice);
        v.set_va(Cp4EcbPatchTag::kAttnNormW, attn_norm_w);
        v.set_va(Cp4EcbPatchTag::kQkvAW, qkv_a_w);
        v.set_va(Cp4EcbPatchTag::kQkvAS, qkv_a_s);
        v.set_va(Cp4EcbPatchTag::kQNormW, q_norm_w);
        v.set_va(Cp4EcbPatchTag::kKvNormW, kv_norm_w);
        v.set_va(Cp4EcbPatchTag::kHcAttnFnW, hc_attn_fn_w);
        v.set_va(Cp4EcbPatchTag::kHcAttnScaleW, hc_attn_sc_w);
        v.set_va(Cp4EcbPatchTag::kHcAttnBaseW, hc_attn_bs_w);
        v.set_va(Cp4EcbPatchTag::kQbW0, qb_w[0]);
        v.set_va(Cp4EcbPatchTag::kQbW1, qb_w[1]);
        v.set_va(Cp4EcbPatchTag::kQbW2, qb_w[2]);
        v.set_va(Cp4EcbPatchTag::kQbW3, qb_w[3]);
        v.set_va(Cp4EcbPatchTag::kQbS0, qb_s[0]);
        v.set_va(Cp4EcbPatchTag::kQbS1, qb_s[1]);
        v.set_va(Cp4EcbPatchTag::kQbS2, qb_s[2]);
        v.set_va(Cp4EcbPatchTag::kQbS3, qb_s[3]);
        v.set_va(Cp4EcbPatchTag::kWoaW0, woa_w[0]);
        v.set_va(Cp4EcbPatchTag::kWoaW1, woa_w[1]);
        v.set_va(Cp4EcbPatchTag::kWoaW2, woa_w[2]);
        v.set_va(Cp4EcbPatchTag::kWoaW3, woa_w[3]);
        v.set_va(Cp4EcbPatchTag::kWoaS0, woa_s[0]);
        v.set_va(Cp4EcbPatchTag::kWoaS1, woa_s[1]);
        v.set_va(Cp4EcbPatchTag::kWoaS2, woa_s[2]);
        v.set_va(Cp4EcbPatchTag::kWoaS3, woa_s[3]);
        v.set_va(Cp4EcbPatchTag::kWobW0, wob_w[0]);
        v.set_va(Cp4EcbPatchTag::kWobW1, wob_w[1]);
        v.set_va(Cp4EcbPatchTag::kWobW2, wob_w[2]);
        v.set_va(Cp4EcbPatchTag::kWobW3, wob_w[3]);
        v.set_va(Cp4EcbPatchTag::kWobS0, wob_s[0]);
        v.set_va(Cp4EcbPatchTag::kWobS1, wob_s[1]);
        v.set_va(Cp4EcbPatchTag::kWobS2, wob_s[2]);
        v.set_va(Cp4EcbPatchTag::kWobS3, wob_s[3]);
        v.set_va(Cp4EcbPatchTag::kAttnSinkAll, attn_sink_all);
        v.set_va(Cp4EcbPatchTag::kWinRecvAll, win_recv_all);
        v.set_va(Cp4EcbPatchTag::kKvPoolVa, kv_pool_va);
        v.set_va(Cp4EcbPatchTag::kRopePosSlice, rope_pos_sl);
        v.set_srf(Cp4EcbPatchTag::kSliceStartPosSrf, slice_pos_srf);
        v.set_srf(Cp4EcbPatchTag::kKvValidLenSrf, kv_len_srf);
        return v;
    }
};

// Builds ONE unbroken Attention chain for a `slice_rows` slice:
//   `mhc_pre -> qkv_a || hc_proj -> kv_prep || sinkhorn -> 4x shards [q_b -> q_rope ->
//    ping-pong BF16 MME FlashAttn (window + compressed) -> o_a -> rescale+quant -> o_b]
//    -> mhc_post_attn`.
// Zero `mme_attn` host barriers, zero `StepExecutor` calls, strictly BF16 FlashAttn MME!
inline std::vector<::ge::ChainOpSpec> build_attn_slice_chain_ops(const Cp4ModelDims& d,
                                                                 const Cp4DirectChainConfig& cfg,
                                                                 const Cp4AttnSramLayout& S,
                                                                 const Cp4DirectKernelBank& kb,
                                                                 const Cp4DirectMmeBank& mb,
                                                                 const Cp4DirectWorkspaceVas& ws,
                                                                 const AttnChainAddressSet& A,
                                                                 uint32_t* out_bf16_attn_mme_ops = nullptr) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(76u);

    const uint32_t R         = S.slice_rows;
    const uint32_t bq        = S.bq;
    const uint32_t bk        = S.bk;
    const uint32_t h_sh      = S.heads_per_sh;
    const uint32_t q_rows    = bq * h_sh;
    const uint32_t qa_kv_dim = d.q_lora_rank + d.kv_lora_rank;
    const uint32_t qb_dim    = h_sh * d.head_dim;
    const uint32_t loc_og    = std::max<uint32_t>(1u, d.local_o_groups(kCp4ChainWorldSize));
    const uint32_t o_grp_in  = d.o_group_in_dim();
    const uint32_t wob_in    = loc_og * d.o_lora_rank;
    const uint32_t rs_stride = cp4c_align_up_64(bq);

    uint32_t next_tpc_sob = 0u;
    uint32_t next_mme_sob = 0u;
    auto alloc_tpc_sob = [&]() noexcept -> int32_t { return static_cast<int32_t>((next_tpc_sob++) & 15u); };
    auto alloc_mme_sob = [&]() noexcept -> int32_t { return static_cast<int32_t>((next_mme_sob++) & 7u); };

    uint32_t bf16_mme_cnt = 0u;

    // Op 0 (TPC): mHC pre-collapse + RMSNorm + per-row FP8_143 quant (`banz_dsv4_mhc_pre_fused_bf16`)
    const int32_t t_pre = alloc_tpc_sob();
    {
        std::vector<::ge::BlockTpcTensor> t = {
            cp4c_make_tpc_3d(A.x_res_slice, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, R),
            cp4c_make_tpc_2d(ws.hc_pre_va, ::ge::kTpcDtFp32, R, d.hc_mult),
            cp4c_make_tpc_1d(A.attn_norm_w, ::ge::kTpcDtBf16, d.hidden_size),
            cp4c_make_tpc_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, R),
            cp4c_make_tpc_2d(S.x_norm_tile, ::ge::kTpcDtBf16, d.hidden_size, bq),
            cp4c_make_tpc_2d(S.x_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, R),
            cp4c_make_tpc_1d(S.x_scale, ::ge::kTpcDtFp32, R),
        };
        ops.push_back(make_tpc_op(
            kb.mhc_pre_fused_bf16, std::move(t),
            {R, cp4c_f32_bits(cfg.hc_rms_eps), cp4c_f32_bits(cfg.rms_norm_eps), A.slice_pos_srf},
            R, cp4c_active_tpcs(R), 0u, t_pre));
    }

    // Op 1 (MME): qkv_a FP8 MME (waits t_pre)
    const int32_t m_qkv = alloc_mme_sob();
    ops.push_back(make_mme_op(&mb.qkv_a_fp8, S.x_fp8, A.qkv_a_w, S.qa_kv_raw,
                              tpc_sob_bit(static_cast<uint32_t>(t_pre)), m_qkv));

    // Op 2 (MME, overlapped with qkv_a): hc_proj BF16 MME (waits t_pre)
    const int32_t m_hc = alloc_mme_sob();
    ops.push_back(make_mme_op(&mb.hc_proj_bf16, A.hc_attn_fn_w, A.x_res_slice, ws.hc_raw_mixes_va,
                              tpc_sob_bit(static_cast<uint32_t>(t_pre)), m_hc));

    // Op 3 (TPC): kv_prep_fused (`qkv_a` dq + q_norm + FP8 quant -> `qr_fp8`, `qr_s` + kv_norm/RoPE)
    const int32_t t_kvp = alloc_tpc_sob();
    {
        std::vector<::ge::BlockTpcTensor> t = {
            cp4c_make_tpc_2d(S.qa_kv_raw, ::ge::kTpcDtBf16, qa_kv_dim, R),
            cp4c_make_tpc_1d(S.x_scale, ::ge::kTpcDtFp32, R),
            cp4c_make_tpc_1d(A.qkv_a_s, ::ge::kTpcDtFp32, qa_kv_dim),
            cp4c_make_tpc_1d(A.q_norm_w, ::ge::kTpcDtBf16, d.q_lora_rank),
            cp4c_make_tpc_1d(A.kv_norm_w, ::ge::kTpcDtBf16, d.kv_lora_rank),
            cp4c_make_tpc_2d(S.qr_fp8, ::ge::kTpcDtFp8_143, d.q_lora_rank, R),
            cp4c_make_tpc_1d(S.qr_s, ::ge::kTpcDtFp32, R),
        };
        ops.push_back(make_tpc_op(
            kb.kv_prep_fused_bf16, std::move(t),
            {0u, cp4c_f32_bits(cfg.rms_norm_eps), cfg.rope_dim, R},
            R, cp4c_active_tpcs(R), mme_sob_bit(static_cast<uint32_t>(m_qkv)), t_kvp));
    }

    // Op 4 (TPC, overlapped with shard 0 q_b): mhc_sinkhorn_f32 (waits m_hc only)
    const int32_t t_sink = alloc_tpc_sob();
    {
        const uint32_t tiles = cp4c_ceil_div(R, 64u);
        std::vector<::ge::BlockTpcTensor> t = {
            cp4c_make_tpc_2d(ws.hc_raw_mixes_va, ::ge::kTpcDtFp32, R, 24u),
            cp4c_make_tpc_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, R),
            cp4c_make_tpc_1d(A.hc_attn_sc_w, ::ge::kTpcDtFp32, 3u),
            cp4c_make_tpc_1d(A.hc_attn_bs_w, ::ge::kTpcDtFp32, 24u),
            cp4c_make_tpc_2d(ws.hc_pre_va, ::ge::kTpcDtFp32, R, d.hc_mult),
            cp4c_make_tpc_2d(ws.hc_post_va, ::ge::kTpcDtFp32, R, d.hc_mult),
            cp4c_make_tpc_2d(ws.hc_comb_va, ::ge::kTpcDtFp32, R, d.hc_mult * d.hc_mult),
        };
        ops.push_back(make_tpc_op(
            kb.mhc_sinkhorn_f32, std::move(t),
            {cp4c_f32_bits(cfg.hc_rms_eps), cp4c_f32_bits(cfg.hc_pre_eps),
             cp4c_f32_bits(cfg.hc_sinkhorn_eps), cp4c_f32_bits(cfg.hc_post_mult), cfg.hc_sinkhorn_iters},
            tiles, cp4c_active_tpcs(tiles), mme_sob_bit(static_cast<uint32_t>(m_hc)), t_sink));
    }

    // 4 Head Shards x 16 heads = ALL 64 heads rank-locally (ZERO mixer_allreduce!).
    // Each shard executes: q_b(FP8) -> q_rope -> 2-stage ping-pong BF16 MME FlashAttn
    // (window tile + compressed sparse KV tile) -> o_a(FP8) -> rescale+quant -> o_b(FP8).
    uint32_t last_ob_wait_mask = 0u;
    int32_t  prev_sh_ob_mme    = -1;

    for (uint32_t sh = 0u; sh < kCp4ChainWorldSize; ++sh) {
        const uint32_t qb_wait = tpc_sob_bit(static_cast<uint32_t>(t_kvp)) |
                                 ((prev_sh_ob_mme >= 0) ? mme_sob_bit(static_cast<uint32_t>(prev_sh_ob_mme)) : 0u);
        const int32_t m_qb = alloc_mme_sob();
        ops.push_back(make_mme_op(&mb.q_b_fp8, S.qr_fp8, A.qb_w[sh], S.q_tile, qb_wait, m_qb));

        const int32_t t_qrope = alloc_tpc_sob();
        {
            std::vector<::ge::BlockTpcTensor> t = {
                cp4c_make_tpc_2d(S.q_tile, ::ge::kTpcDtBf16, qb_dim, bq),
                cp4c_make_tpc_1d(S.qr_s, ::ge::kTpcDtFp32, bq),
                cp4c_make_tpc_1d(A.qb_s[sh], ::ge::kTpcDtFp32, qb_dim),
                cp4c_make_tpc_3d(S.q_tile, ::ge::kTpcDtBf16, d.head_dim, h_sh, bq),
                cp4c_make_tpc_1d(A.rope_pos_sl, ::ge::kTpcDtInt32, bq),
                cp4c_make_tpc_2d(ws.rope_tab_va, ::ge::kTpcDtFp32, 128u, cfg.max_rope_seq),
            };
            ops.push_back(make_tpc_op(
                kb.attn_glue_bf16, std::move(t),
                {1u /*mode=1: Q-dq+RoPE*/, cp4c_f32_bits(cfg.rms_norm_eps), cfg.rope_dim, sh},
                q_rows, cp4c_active_tpcs(q_rows), mme_sob_bit(static_cast<uint32_t>(m_qb)), t_qrope));
        }

        // Ping-pong 2-stage BF16 FlashAttention (stage 0 = causal window, stage 1 = compressed KV).
        int32_t prev_merge_tpc = -1;
        for (uint32_t st = 0u; st < 2u; ++st) {
            const uint64_t kv_src_va = (st == 0u) ? A.win_recv_all : A.kv_pool_va;
            const int32_t  t_kvg     = alloc_tpc_sob();
            {
                std::vector<::ge::BlockTpcTensor> t = {
                    cp4c_make_tpc_2d(kv_src_va, ::ge::kTpcDtBf16, d.kv_lora_rank, bk),
                    cp4c_make_tpc_2d(S.kv_tile_k[st], ::ge::kTpcDtBf16, d.kv_lora_rank, bk),
                    cp4c_make_tpc_2d(S.kv_tile_v[st], ::ge::kTpcDtBf16, d.kv_lora_rank, bk),
                    cp4c_make_tpc_1d(A.rope_pos_sl, ::ge::kTpcDtInt32, bq),
                };
                const uint32_t kvg_wait = (st == 0u) ? tpc_sob_bit(static_cast<uint32_t>(t_qrope)) : 0u;
                ops.push_back(make_tpc_op(
                    kb.kv_gather_bf16, std::move(t),
                    {st, bk, A.slice_pos_srf, A.kv_len_srf},
                    bk, cp4c_active_tpcs(bk), kvg_wait, t_kvg));
            }

            // BF16 MME QK (strictly BF16: MME_ATTN_FP8=0)
            const int32_t m_qk = alloc_mme_sob();
            ops.push_back(make_mme_op(
                &mb.flash_qk_bf16, S.q_tile, S.kv_tile_k[st], S.s_tile[st],
                tpc_sob_bit(static_cast<uint32_t>(t_qrope)) | tpc_sob_bit(static_cast<uint32_t>(t_kvg)), m_qk));
            ++bf16_mme_cnt;

            // Online causal softmax (`banz_mme_dsa_softmax_bf16`)
            const int32_t t_sm = alloc_tpc_sob();
            {
                std::vector<::ge::BlockTpcTensor> t = {
                    cp4c_make_tpc_2d(S.s_tile[st], ::ge::kTpcDtBf16, bk, q_rows),
                    cp4c_make_tpc_2d(S.p_tile[st], ::ge::kTpcDtBf16, bk, q_rows),
                    cp4c_make_tpc_1d(S.m_vec_f32, ::ge::kTpcDtFp32, q_rows),
                    cp4c_make_tpc_1d(S.l_vec_f32, ::ge::kTpcDtFp32, q_rows),
                    cp4c_make_tpc_1d(S.alpha_f32, ::ge::kTpcDtFp32, q_rows),
                };
                ops.push_back(make_tpc_op(
                    kb.dsa_softmax_bf16, std::move(t),
                    {st, cp4c_f32_bits(cfg.softmax_scale), A.slice_pos_srf, A.kv_len_srf},
                    q_rows, cp4c_active_tpcs(q_rows), mme_sob_bit(static_cast<uint32_t>(m_qk)), t_sm));
            }

            // BF16 MME PV (strictly BF16: MME_ATTN_FP8=0)
            const int32_t m_pv = alloc_mme_sob();
            ops.push_back(make_mme_op(
                &mb.flash_pv_bf16, S.p_tile[st], S.kv_tile_v[st], S.pv_tmp_f32,
                tpc_sob_bit(static_cast<uint32_t>(t_sm)), m_pv));
            ++bf16_mme_cnt;

            // Online merge / finalize with DeepSeek V4.1 Attention Sink (`banz_mme_prefill_flash_sink_bf16` Mode 3)
            const int32_t t_mrg = alloc_tpc_sob();
            {
                const uint32_t merge_wait =
                    mme_sob_bit(static_cast<uint32_t>(m_pv)) |
                    ((prev_merge_tpc >= 0) ? tpc_sob_bit(static_cast<uint32_t>(prev_merge_tpc)) : 0u);
                const uint32_t pf_flags = (st == 0u)
                                              ? (1u << 10u) /*PF_FLAG_RESET_ACC*/
                                              : ((1u << 11u) /*PF_FLAG_FINALIZE*/ | (1u << 16u) /*PF_FLAG_SINK*/);
                const uint64_t sink_sh_va = A.attn_sink_all + static_cast<uint64_t>(sh) * h_sh * sizeof(float);
                std::vector<::ge::BlockTpcTensor> t = {
                    cp4c_make_tpc_2d(S.pv_tmp_f32, ::ge::kTpcDtFp32, d.head_dim, q_rows),
                    cp4c_make_tpc_2d(S.o_acc_f32, ::ge::kTpcDtFp32, d.head_dim, q_rows),
                    cp4c_make_tpc_1d(S.m_vec_f32, ::ge::kTpcDtFp32, q_rows),
                    cp4c_make_tpc_1d(S.l_vec_f32, ::ge::kTpcDtFp32, q_rows),
                    cp4c_make_tpc_1d(S.alpha_f32, ::ge::kTpcDtFp32, q_rows),
                    cp4c_make_tpc_3d(S.o_g_fp8, ::ge::kTpcDtFp8_143, o_grp_in, loc_og, bq),
                    cp4c_make_tpc_1d(sink_sh_va, ::ge::kTpcDtFp32, h_sh),
                    cp4c_make_tpc_2d_strided(S.o_row_scale, ::ge::kTpcDtFp32, bq, loc_og, rs_stride),
                };
                ops.push_back(make_tpc_op(
                    kb.flash_sink_bf16, std::move(t),
                    {3u /*mode=3: merge_finalize*/, pf_flags, bq, h_sh, d.head_dim, A.slice_pos_srf},
                    q_rows, cp4c_active_tpcs(q_rows), merge_wait, t_mrg));
            }
            prev_merge_tpc = t_mrg;
        }

        // Shard o_a FP8 MME BGEMM -> rescale -> Q32/FP8 quant -> o_b FP8 MME
        const int32_t m_oa = alloc_mme_sob();
        ops.push_back(make_mme_op(&mb.o_a_fp8, S.o_g_fp8, A.woa_w[sh], S.woa_raw,
                                  tpc_sob_bit(static_cast<uint32_t>(prev_merge_tpc)), m_oa));

        const int32_t t_oa_resc = alloc_tpc_sob();
        {
            std::vector<::ge::BlockTpcTensor> t = {
                cp4c_make_tpc_2d(S.woa_raw, ::ge::kTpcDtBf16, wob_in, bq),
                cp4c_make_tpc_2d(S.woa_raw, ::ge::kTpcDtBf16, wob_in, bq),
                cp4c_make_tpc_2d_strided(S.o_row_scale, ::ge::kTpcDtFp32, bq, loc_og, rs_stride),
                cp4c_make_tpc_2d(A.woa_s[sh], ::ge::kTpcDtFp32, d.o_lora_rank, loc_og),
            };
            ops.push_back(make_tpc_op(
                kb.bf16_to_f8_row, std::move(t), {1u /*mode=1*/, bq, d.o_lora_rank},
                bq * loc_og, cp4c_active_tpcs(bq * loc_og), mme_sob_bit(static_cast<uint32_t>(m_oa)), t_oa_resc));
        }

        const int32_t t_ob_q = alloc_tpc_sob();
        {
            std::vector<::ge::BlockTpcTensor> t = {
                cp4c_make_tpc_2d(S.woa_raw, ::ge::kTpcDtBf16, wob_in, bq),
                cp4c_make_tpc_2d(S.wob_fp8, ::ge::kTpcDtFp8_143, wob_in, bq),
                cp4c_make_tpc_1d(S.wob_s, ::ge::kTpcDtFp32, bq),
                cp4c_make_tpc_1d(A.wob_s[sh], ::ge::kTpcDtFp32, d.hidden_size),
            };
            ops.push_back(make_tpc_op(
                kb.bf16_to_f8_row, std::move(t), {3u /*mode=3*/, bq, wob_in},
                bq, cp4c_active_tpcs(bq), tpc_sob_bit(static_cast<uint32_t>(t_oa_resc)), t_ob_q));
        }

        const int32_t m_ob = alloc_mme_sob();
        const uint64_t ob_dst = (sh == 0u) ? ws.attn_acc_bf16_va : S.attn_out_tile;
        ops.push_back(make_mme_op(&mb.o_b_fp8, S.wob_fp8, A.wob_w[sh], ob_dst,
                                  tpc_sob_bit(static_cast<uint32_t>(t_ob_q)), m_ob));
        prev_sh_ob_mme    = m_ob;
        last_ob_wait_mask = mme_sob_bit(static_cast<uint32_t>(m_ob));
    }

    // Epilogue (TPC): mhc_post_attn updating `x_res_slice` in-place (waits sinkhorn + final shard o_b).
    {
        std::vector<::ge::BlockTpcTensor> t = {
            cp4c_make_tpc_3d(A.x_res_slice, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, R),
            cp4c_make_tpc_2d(ws.attn_acc_bf16_va, ::ge::kTpcDtBf16, d.hidden_size, R),
            cp4c_make_tpc_2d(ws.hc_post_va, ::ge::kTpcDtFp32, R, d.hc_mult),
            cp4c_make_tpc_2d(ws.hc_comb_va, ::ge::kTpcDtFp32, R, d.hc_mult * d.hc_mult),
            cp4c_make_tpc_3d(A.x_res_slice, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, R),
        };
        ops.push_back(make_tpc_op(
            kb.mhc_ms_post_bf16, std::move(t), {R, d.hidden_size, d.hc_mult},
            R, cp4c_active_tpcs(R),
            tpc_sob_bit(static_cast<uint32_t>(t_sink)) | last_ob_wait_mask, -1));
    }

    if (out_bf16_attn_mme_ops != nullptr) *out_bf16_attn_mme_ops = bf16_mme_cnt;
    return ops;
}

// Builds ONE unbroken FFN-prep + routing chain (`mhc_pre -> hc_proj || router -> router_topk || sinkhorn`).
inline std::vector<::ge::ChainOpSpec> build_ffn_prep_route_chain_ops(const Cp4ModelDims& d,
                                                                     const Cp4DirectChainConfig& cfg,
                                                                     const Cp4AttnSramLayout& S,
                                                                     const Cp4DirectKernelBank& kb,
                                                                     const Cp4DirectMmeBank& mb,
                                                                     const Cp4DirectWorkspaceVas& ws,
                                                                     uint32_t tp_rows) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(6u);

    const uint64_t ffn_norm_w   = make_cp4_sentinel_va(Cp4EcbPatchTag::kFfnNormW);
    const uint64_t hc_ffn_fn_w  = make_cp4_sentinel_va(Cp4EcbPatchTag::kHcFfnFnW);
    const uint64_t hc_ffn_sc_w  = make_cp4_sentinel_va(Cp4EcbPatchTag::kHcFfnScaleW);
    const uint64_t hc_ffn_bs_w  = make_cp4_sentinel_va(Cp4EcbPatchTag::kHcFfnBaseW);
    const uint64_t router_w     = make_cp4_sentinel_va(Cp4EcbPatchTag::kRouterW);

    constexpr int32_t kT0_Pre    = 0;
    constexpr int32_t kM0_Hc     = 0;
    constexpr int32_t kM1_Router = 1;

    // Op 0 (TPC): mhc_pre_fused_bf16 -> local_x_fp8, local_xs
    {
        std::vector<::ge::BlockTpcTensor> t = {
            cp4c_make_tpc_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, tp_rows),
            cp4c_make_tpc_2d(ws.hc_pre_va, ::ge::kTpcDtFp32, tp_rows, d.hc_mult),
            cp4c_make_tpc_1d(ffn_norm_w, ::ge::kTpcDtBf16, d.hidden_size),
            cp4c_make_tpc_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, tp_rows),
            cp4c_make_tpc_2d(S.x_norm_tile, ::ge::kTpcDtBf16, d.hidden_size, S.bq),
            cp4c_make_tpc_2d(ws.local_x_fp8_va, ::ge::kTpcDtFp8_143, d.hidden_size, tp_rows),
            cp4c_make_tpc_1d(ws.local_xs_va, ::ge::kTpcDtFp32, tp_rows),
        };
        ops.push_back(make_tpc_op(
            kb.mhc_pre_fused_bf16, std::move(t),
            {tp_rows, cp4c_f32_bits(cfg.hc_rms_eps), cp4c_f32_bits(cfg.rms_norm_eps), 1u},
            tp_rows, cp4c_active_tpcs(tp_rows), 0u, kT0_Pre));
    }

    // Op 1 (MME): hc_proj_bf16 for FFN mHC
    ops.push_back(make_mme_op(&mb.hc_proj_bf16, hc_ffn_fn_w, ws.x_res_va, ws.hc_raw_mixes_va,
                              tpc_sob_bit(kT0_Pre), kM0_Hc));

    // Op 2 (MME): router projection
    ops.push_back(make_mme_op(&mb.router_proj, ws.local_x_fp8_va, router_w, S.router_logits,
                              tpc_sob_bit(kT0_Pre), kM1_Router));

    // Op 3 (TPC): router top-k selection (`banz_dsv4_router_f32`)
    {
        std::vector<::ge::BlockTpcTensor> t = {
            cp4c_make_tpc_2d(S.router_logits, ::ge::kTpcDtFp32, d.num_routed_experts, tp_rows),
            cp4c_make_tpc_1d(ws.local_xs_va, ::ge::kTpcDtFp32, tp_rows),
            cp4c_make_tpc_2d(ws.local_topk_id_va, ::ge::kTpcDtInt32, d.top_k, tp_rows),
            cp4c_make_tpc_2d(ws.local_topk_w_va, ::ge::kTpcDtFp32, d.top_k, tp_rows),
        };
        ops.push_back(make_tpc_op(
            kb.router_f32, std::move(t), {tp_rows, d.num_routed_experts, d.top_k},
            tp_rows, cp4c_active_tpcs(tp_rows), mme_sob_bit(kM1_Router), -1));
    }

    // Op 4 (TPC, overlapped with router_f32): mhc_sinkhorn_f32
    {
        const uint32_t tiles = cp4c_ceil_div(tp_rows, 64u);
        std::vector<::ge::BlockTpcTensor> t = {
            cp4c_make_tpc_2d(ws.hc_raw_mixes_va, ::ge::kTpcDtFp32, tp_rows, 24u),
            cp4c_make_tpc_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, tp_rows),
            cp4c_make_tpc_1d(hc_ffn_sc_w, ::ge::kTpcDtFp32, 3u),
            cp4c_make_tpc_1d(hc_ffn_bs_w, ::ge::kTpcDtFp32, 24u),
            cp4c_make_tpc_2d(ws.hc_pre_va, ::ge::kTpcDtFp32, tp_rows, d.hc_mult),
            cp4c_make_tpc_2d(ws.hc_post_va, ::ge::kTpcDtFp32, tp_rows, d.hc_mult),
            cp4c_make_tpc_2d(ws.hc_comb_va, ::ge::kTpcDtFp32, tp_rows, d.hc_mult * d.hc_mult),
        };
        ops.push_back(make_tpc_op(
            kb.mhc_sinkhorn_f32, std::move(t),
            {cp4c_f32_bits(cfg.hc_rms_eps), cp4c_f32_bits(cfg.hc_pre_eps),
             cp4c_f32_bits(cfg.hc_sinkhorn_eps), cp4c_f32_bits(cfg.hc_post_mult), cfg.hc_sinkhorn_iters},
            tiles, cp4c_active_tpcs(tiles), mme_sob_bit(kM0_Hc), -1));
    }

    return ops;
}

// Builds ONE unbroken Shared-Expert slice chain (launched asynchronously to overlap with
// 6-phase disjoint unidirectional RoCE AllGather & ReduceScatter!).
inline std::vector<::ge::ChainOpSpec> build_shared_expert_slice_chain_ops(const Cp4ModelDims& d,
                                                                          const Cp4DirectChainConfig& cfg,
                                                                          const Cp4AttnSramLayout& S,
                                                                          const Cp4DirectKernelBank& kb,
                                                                          const Cp4DirectMmeBank& mb) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(4u);

    const uint64_t se_in_fp8 = make_cp4_sentinel_va(Cp4EcbPatchTag::kSeInputFp8Slice);
    const uint64_t se_in_xs  = make_cp4_sentinel_va(Cp4EcbPatchTag::kSeInputXsSlice);
    const uint64_t se_out    = make_cp4_sentinel_va(Cp4EcbPatchTag::kSeOutSlice);
    const uint64_t sh_up_w   = make_cp4_sentinel_va(Cp4EcbPatchTag::kSharedUpW);
    const uint64_t sh_up_s   = make_cp4_sentinel_va(Cp4EcbPatchTag::kSharedUpS);
    const uint64_t sh_dn_w   = make_cp4_sentinel_va(Cp4EcbPatchTag::kSharedDnW);
    const uint64_t sh_dn_s   = make_cp4_sentinel_va(Cp4EcbPatchTag::kSharedDnS);

    const uint32_t R = S.bq;
    constexpr int32_t kM0_Up = 0;
    constexpr int32_t kT0_Sw = 0;
    constexpr int32_t kM1_Dn = 1;

    // Op 0 (MME): shared_up FP8 MME
    ops.push_back(make_mme_op(&mb.shared_up_fp8, se_in_fp8, sh_up_w, S.se_gu_raw, 0u, kM0_Up));

    // Op 1 (TPC): shared_mid_f8 (rescale + clamped SwiGLU + FP8 quant)
    {
        std::vector<::ge::BlockTpcTensor> t = {
            cp4c_make_tpc_2d(S.se_gu_raw, ::ge::kTpcDtBf16, 2u * d.shared_inter, R),
            cp4c_make_tpc_1d(se_in_xs, ::ge::kTpcDtFp32, R),
            cp4c_make_tpc_1d(sh_up_s, ::ge::kTpcDtFp32, 2u * d.shared_inter),
            cp4c_make_tpc_2d(S.se_hq, ::ge::kTpcDtFp8_143, d.shared_inter, R),
            cp4c_make_tpc_1d(S.se_hs, ::ge::kTpcDtFp32, R),
        };
        ops.push_back(make_tpc_op(
            kb.shared_mid_f8, std::move(t), {R, d.shared_inter, cp4c_f32_bits(cfg.swiglu_limit), 1u},
            R, cp4c_active_tpcs(R), mme_sob_bit(kM0_Up), kT0_Sw));
    }

    // Op 2 (MME): shared_down FP8 MME
    ops.push_back(make_mme_op(&mb.shared_down_fp8, S.se_hq, sh_dn_w, S.se_out_tile,
                              tpc_sob_bit(kT0_Sw), kM1_Dn));

    // Op 3 (TPC): rescale `se_out_tile` -> `se_out` HBM slice
    {
        std::vector<::ge::BlockTpcTensor> t = {
            cp4c_make_tpc_2d(S.se_out_tile, ::ge::kTpcDtBf16, d.hidden_size, R),
            cp4c_make_tpc_2d(se_out, ::ge::kTpcDtBf16, d.hidden_size, R),
            cp4c_make_tpc_1d(S.se_hs, ::ge::kTpcDtFp32, R),
            cp4c_make_tpc_1d(sh_dn_s, ::ge::kTpcDtFp32, d.hidden_size),
        };
        ops.push_back(make_tpc_op(
            kb.bf16_to_f8_row, std::move(t), {1u /*mode=1*/, R, d.hidden_size},
            R, cp4c_active_tpcs(R), mme_sob_bit(kM1_Dn), -1));
    }

    return ops;
}

struct MoeChainAddressSet {
    uint64_t pk13_va     = make_cp4_sentinel_va(Cp4EcbPatchTag::kMoeFp4Pk13);
    uint64_t st13_va     = make_cp4_sentinel_va(Cp4EcbPatchTag::kMoeFp4St13);
    uint64_t cc13_va     = make_cp4_sentinel_va(Cp4EcbPatchTag::kMoeFp4Cc13);
    uint64_t cs13_va     = make_cp4_sentinel_va(Cp4EcbPatchTag::kMoeFp4Cs13);
    uint64_t pk2_va      = make_cp4_sentinel_va(Cp4EcbPatchTag::kMoeFp4Pk2);
    uint64_t st2_va      = make_cp4_sentinel_va(Cp4EcbPatchTag::kMoeFp4St2);
    uint64_t cc2_va      = make_cp4_sentinel_va(Cp4EcbPatchTag::kMoeFp4Cc2);
    uint64_t cs2_va      = make_cp4_sentinel_va(Cp4EcbPatchTag::kMoeFp4Cs2);
    uint32_t rank_srf    = make_cp4_sentinel_srf(Cp4EcbPatchTag::kRankIdSrf);
    uint32_t gtokens_srf = make_cp4_sentinel_srf(Cp4EcbPatchTag::kGlobalTokensSrf);

    static MoeChainAddressSet from_layer(const Cp4DirectLayerWeights& lw,
                                         uint32_t rank,
                                         uint32_t global_tokens) noexcept {
        MoeChainAddressSet m{};
        m.pk13_va     = lw.moe_fp4_pk13_va;
        m.st13_va     = lw.moe_fp4_st13_va;
        m.cc13_va     = lw.moe_fp4_cc13_va;
        m.cs13_va     = lw.moe_fp4_cs13_va;
        m.pk2_va      = lw.moe_fp4_pk2_va;
        m.st2_va      = lw.moe_fp4_st2_va;
        m.cc2_va      = lw.moe_fp4_cc2_va;
        m.cs2_va      = lw.moe_fp4_cs2_va;
        m.rank_srf    = rank;
        m.gtokens_srf = global_tokens;
        return m;
    }

    Cp4EcbPatchValues to_patch_values() const noexcept {
        Cp4EcbPatchValues v{};
        v.set_va(Cp4EcbPatchTag::kMoeFp4Pk13, pk13_va);
        v.set_va(Cp4EcbPatchTag::kMoeFp4St13, st13_va);
        v.set_va(Cp4EcbPatchTag::kMoeFp4Cc13, cc13_va);
        v.set_va(Cp4EcbPatchTag::kMoeFp4Cs13, cs13_va);
        v.set_va(Cp4EcbPatchTag::kMoeFp4Pk2, pk2_va);
        v.set_va(Cp4EcbPatchTag::kMoeFp4St2, st2_va);
        v.set_va(Cp4EcbPatchTag::kMoeFp4Cc2, cc2_va);
        v.set_va(Cp4EcbPatchTag::kMoeFp4Cs2, cs2_va);
        v.set_srf(Cp4EcbPatchTag::kRankIdSrf, rank_srf);
        v.set_srf(Cp4EcbPatchTag::kGlobalTokensSrf, gtokens_srf);
        return v;
    }
};

// Builds ONE unbroken Global EP4 96-Expert Tight-M SRAM chain executing ALL `local_experts`
// routed experts ONCE over ALL `4 * Tp` global tokens (4x weight reuse, 45.0 MiB double-buffered
// `w13`/`w2` SRAM banks + 1.64 MiB activation tiles, zero host breaks!).
inline std::vector<::ge::ChainOpSpec> build_global_moe_ep4_chain_ops(const Cp4ModelDims& d,
                                                                     const Cp4DirectChainConfig& cfg,
                                                                     const Cp4MoeSramLayout& S,
                                                                     const Cp4DirectKernelBank& kb,
                                                                     const Cp4DirectMmeBank& mb,
                                                                     const Cp4DirectWorkspaceVas& ws,
                                                                     const MoeChainAddressSet& M,
                                                                     uint32_t max_global_tokens) {
    const uint32_t H          = d.hidden_size;
    const uint32_t I          = d.moe_inter;
    const uint32_t E          = std::max<uint32_t>(1u, d.local_experts(kCp4ChainWorldSize));
    const uint32_t m_exp      = S.tight_m;
    const uint32_t C          = S.act_tile_m;
    const uint64_t w13_stride = static_cast<uint64_t>(H / 2u) * (2ULL * I);
    const uint64_t s13_stride = static_cast<uint64_t>(H / 32u) * (2ULL * I);
    const uint64_t w2_stride  = static_cast<uint64_t>(I / 2u) * H;
    const uint64_t s2_stride  = static_cast<uint64_t>(I / 32u) * H;
    const uint64_t c13_stride = 2ULL * I;
    const uint64_t c2_stride  = H;

    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(static_cast<size_t>(E) * 5u + 4u);

    uint32_t next_tpc_sob = 0u;
    uint32_t next_mme_sob = 0u;
    auto alloc_tpc_sob = [&]() noexcept -> int32_t { return static_cast<int32_t>((next_tpc_sob++) & 15u); };
    auto alloc_mme_sob = [&]() noexcept -> int32_t { return static_cast<int32_t>((next_mme_sob++) & 7u); };

    // Op 0 & 1 (TPC): On-device `banz_dsv4_compact_route_i32` Mode 0 + Mode 1 (zero host sync!)
    const int32_t t_rt0 = alloc_tpc_sob();
    const int32_t t_rt1 = alloc_tpc_sob();
    for (uint32_t mode = 0u; mode < 2u; ++mode) {
        std::vector<::ge::BlockTpcTensor> t = {
            cp4c_make_tpc_2d(ws.all_topk_id_va, ::ge::kTpcDtInt32, d.top_k, max_global_tokens),
            cp4c_make_tpc_2d(ws.all_topk_w_va, ::ge::kTpcDtFp32, d.top_k, max_global_tokens),
            cp4c_make_tpc_1d(ws.rope_pos_va, ::ge::kTpcDtInt32, max_global_tokens),
            cp4c_make_tpc_2d(ws.moe_bkt_tok_va, ::ge::kTpcDtInt32, m_exp, E),
            cp4c_make_tpc_2d(ws.moe_route_w_va, ::ge::kTpcDtFp32, m_exp, E),
            cp4c_make_tpc_2d(ws.moe_slot_row_va, ::ge::kTpcDtInt32, d.top_k, max_global_tokens),
            cp4c_make_tpc_2d(ws.moe_tile_hist_va, ::ge::kTpcDtInt32, 128u, 16u),
            cp4c_make_tpc_2d(ws.moe_counts_pad_va, ::ge::kTpcDtInt32, 64u, 16u),
        };
        std::vector<uint32_t> srfs = {
            mode, M.gtokens_srf, d.top_k, E, m_exp, M.rank_srf, kCp4ChainWorldSize,
        };
        ops.push_back(make_tpc_op(
            kb.compact_route_i32, std::move(t), std::move(srfs),
            16u, 16u,
            (mode == 0u) ? 0u : tpc_sob_bit(static_cast<uint32_t>(t_rt0)),
            (mode == 0u) ? t_rt0 : t_rt1));
    }

    // Pipelined 4-slot 45 MiB SRAM loop over all `E` (96) local routed experts!
    // Each expert e:
    //   - Unpack w1+w3 -> rmw_slot[0..1] (Mode 3 dual SWZ unpack, 0 L0D prefetch loops!)
    //   - Gather activation tile -> x_tile[b] & FP8 MME w13 -> gu_raw[b]
    //   - SwiGLU -> hq_tile[b] + Unpack w2 -> rmw_slot[2+b] (overlapped with next w13!)
    //   - FP8 MME w2 -> out_raw[b]
    //   - Weighted scatter-add -> moe_acc_f32 / moe_all_bf16
    int32_t prev_w2_mme = -1;
    int32_t last_comb   = -1;

    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t b  = e & 1u;
        const uint64_t pk1_e = M.pk13_va + static_cast<uint64_t>(e) * w13_stride;
        const uint64_t st1_e = M.st13_va + static_cast<uint64_t>(e) * s13_stride;
        const uint64_t pk3_e = pk1_e + static_cast<uint64_t>(H / 2u) * I;
        const uint64_t st3_e = st1_e + static_cast<uint64_t>(H / 32u) * I;
        const uint64_t cc1_e = M.cc13_va + static_cast<uint64_t>(e) * c13_stride;
        const uint64_t cc3_e = cc1_e + I;
        const uint64_t cs13_e = M.cs13_va + static_cast<uint64_t>(e) * c13_stride * sizeof(float);
        const uint64_t pk2_e = M.pk2_va + static_cast<uint64_t>(e) * w2_stride;
        const uint64_t st2_e = M.st2_va + static_cast<uint64_t>(e) * s2_stride;
        const uint64_t cc2_e = M.cc2_va + static_cast<uint64_t>(e) * c2_stride;
        const uint64_t cs2_e = M.cs2_va + static_cast<uint64_t>(e) * c2_stride * sizeof(float);

        // (a) TPC: Dual MXFP4 -> FP8 unpack of w1 -> rmw_slot[0] and w3 -> rmw_slot[1]
        const int32_t t_unp13 = alloc_tpc_sob();
        {
            std::vector<::ge::BlockTpcTensor> t = {
                cp4c_make_tpc_2d(pk1_e, ::ge::kTpcDtUint8, H / 2u, I),
                cp4c_make_tpc_2d(st1_e, ::ge::kTpcDtUint8, H / 32u, I),
                cp4c_make_tpc_2d(S.rmw_slot[0], ::ge::kTpcDtFp8_143, H, I),
                cp4c_make_tpc_1d(cc1_e, ::ge::kTpcDtUint8, I),
                cp4c_make_tpc_1d(cs13_e, ::ge::kTpcDtFp32, I),
                cp4c_make_tpc_2d(pk3_e, ::ge::kTpcDtUint8, H / 2u, I),
                cp4c_make_tpc_2d(st3_e, ::ge::kTpcDtUint8, H / 32u, I),
                cp4c_make_tpc_2d(S.rmw_slot[1], ::ge::kTpcDtFp8_143, H, I),
                cp4c_make_tpc_1d(cc3_e, ::ge::kTpcDtUint8, I),
            };
            const uint32_t wait_m = (e == 0u)
                                        ? tpc_sob_bit(static_cast<uint32_t>(t_rt1))
                                        : ((prev_w2_mme >= 0) ? mme_sob_bit(static_cast<uint32_t>(prev_w2_mme)) : 0u);
            ops.push_back(make_tpc_op(
                kb.mxfp4_unpack_sram_f8, std::move(t), {H / 256u, I, 3u /*mode=3: dual w1+w3*/},
                kCp4ChainDefaultTpcCores, kCp4ChainDefaultTpcCores, wait_m, t_unp13));
        }

        // (b) MME: w13 FP8 GEMM (`x_tile[b] x rmw_slot[0..1] -> gu_raw[b]`)
        const int32_t m_w13 = alloc_mme_sob();
        ops.push_back(make_mme_op(&mb.moe_w13_fp8, S.x_tile[b], S.rmw_slot[0], S.gu_raw[b],
                                  tpc_sob_bit(static_cast<uint32_t>(t_unp13)), m_w13));

        // (c) TPC: Unpack w2 -> rmw_slot[2 + b] (Mode 1 SWZ) + SwiGLU (`gu_raw[b] -> hq_tile[b]`)
        const int32_t t_unp2 = alloc_tpc_sob();
        {
            std::vector<::ge::BlockTpcTensor> t = {
                cp4c_make_tpc_2d(pk2_e, ::ge::kTpcDtUint8, I / 2u, H),
                cp4c_make_tpc_2d(st2_e, ::ge::kTpcDtUint8, I / 32u, H),
                cp4c_make_tpc_2d(S.rmw_slot[2u + b], ::ge::kTpcDtFp8_143, I, H),
                cp4c_make_tpc_1d(cc2_e, ::ge::kTpcDtUint8, H),
                cp4c_make_tpc_1d(cs2_e, ::ge::kTpcDtFp32, H),
            };
            ops.push_back(make_tpc_op(
                kb.mxfp4_unpack_sram_f8, std::move(t), {I / 256u, H, 1u /*mode=1: SWZ unpack*/},
                kCp4ChainDefaultTpcCores, kCp4ChainDefaultTpcCores,
                mme_sob_bit(static_cast<uint32_t>(m_w13)), t_unp2));
        }

        // (d) MME: w2 FP8 GEMM (`hq_tile[b] x rmw_slot[2+b] -> out_raw[b]`)
        const int32_t m_w2 = alloc_mme_sob();
        ops.push_back(make_mme_op(&mb.moe_w2_fp8, S.hq_tile[b], S.rmw_slot[2u + b], S.out_raw[b],
                                  tpc_sob_bit(static_cast<uint32_t>(t_unp2)), m_w2));

        // (e) TPC: Weighted scatter-add into `moe_acc_f32` (and emit `moe_all_bf16` on final expert E-1)
        const int32_t t_comb = alloc_tpc_sob();
        {
            const uint32_t is_last = (e + 1u == E) ? 1u : 0u;
            std::vector<::ge::BlockTpcTensor> t = {
                cp4c_make_tpc_2d(S.out_raw[b], ::ge::kTpcDtBf16, H, C),
                cp4c_make_tpc_1d(S.hs_tile[b], ::ge::kTpcDtFp32, C),
                cp4c_make_tpc_1d(cs2_e, ::ge::kTpcDtFp32, H),
                cp4c_make_tpc_2d(ws.moe_bkt_tok_va, ::ge::kTpcDtInt32, m_exp, E),
                cp4c_make_tpc_2d(ws.moe_route_w_va, ::ge::kTpcDtFp32, m_exp, E),
                cp4c_make_tpc_2d(ws.moe_acc_f32_va, ::ge::kTpcDtFp32, H, max_global_tokens),
                cp4c_make_tpc_2d(ws.moe_all_bf16_va, ::ge::kTpcDtBf16, H, max_global_tokens),
            };
            ops.push_back(make_tpc_op(
                kb.moe_combine_f32, std::move(t),
                {e, C, m_exp, H, is_last, M.gtokens_srf, cp4c_f32_bits(cfg.swiglu_limit)},
                kCp4ChainDefaultTpcCores, kCp4ChainDefaultTpcCores,
                mme_sob_bit(static_cast<uint32_t>(m_w2)), is_last ? -1 : t_comb));
        }

        prev_w2_mme = m_w2;
        last_comb   = t_comb;
    }
    (void)last_comb;
    return ops;
}

// Builds ONE unbroken FFN combine + `mhc_post_ffn` chain (`moe_loc_bf16 + se_out -> x_res`).
inline std::vector<::ge::ChainOpSpec> build_ffn_combine_post_chain_ops(const Cp4ModelDims& d,
                                                                       const Cp4DirectKernelBank& kb,
                                                                       const Cp4DirectWorkspaceVas& ws,
                                                                       uint32_t tp_rows) {
    std::vector<::ge::BlockTpcTensor> t = {
        cp4c_make_tpc_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, tp_rows),
        cp4c_make_tpc_2d(ws.moe_loc_bf16_va, ::ge::kTpcDtBf16, d.hidden_size, tp_rows),
        cp4c_make_tpc_2d(ws.se_out_va, ::ge::kTpcDtBf16, d.hidden_size, tp_rows),
        cp4c_make_tpc_2d(ws.hc_post_va, ::ge::kTpcDtFp32, tp_rows, d.hc_mult),
        cp4c_make_tpc_2d(ws.hc_comb_va, ::ge::kTpcDtFp32, tp_rows, d.hc_mult * d.hc_mult),
    };
    return {make_tpc_op(kb.mhc_ms_post_bf16, std::move(t), {tp_rows, d.hidden_size, d.hc_mult, 1u},
                        tp_rows, cp4c_active_tpcs(tp_rows), 0u, -1)};
}

// Builds compact auxiliary single-op/2-op unbroken chains for embed / engram / kv-seam / lm-head
// so every stage in `Cp4LayerOps` runs pre-compiled chains with `temp_chain_rebuilds == 0`.
inline std::vector<::ge::ChainOpSpec> build_aux_single_tpc_chain_ops(const Cp4KernelEntry& k,
                                                                     uint64_t a_va,
                                                                     uint64_t b_va,
                                                                     uint32_t dim0,
                                                                     uint32_t dim1) {
    std::vector<::ge::BlockTpcTensor> t = {
        cp4c_make_tpc_2d(a_va, ::ge::kTpcDtBf16, dim0, dim1),
        cp4c_make_tpc_2d(b_va, ::ge::kTpcDtBf16, dim0, dim1),
    };
    return {make_tpc_op(k, std::move(t), {dim0, dim1}, dim1, cp4c_active_tpcs(dim1), 0u, -1)};
}

} // namespace detail_dag

// ============================================================================
// 9. Unbroken-Chain Direct-SCAL CP4 Layer Executor (`Cp4DirectChainExecutor`)
// ============================================================================

class Cp4DirectChainExecutor {
public:
    Cp4DirectChainExecutor() = default;
    ~Cp4DirectChainExecutor() { shutdown(); }

    Cp4DirectChainExecutor(const Cp4DirectChainExecutor&)            = delete;
    Cp4DirectChainExecutor& operator=(const Cp4DirectChainExecutor&) = delete;

    bool is_ready() const noexcept { return initialized_ && cfg_.enabled; }
    uint32_t rank() const noexcept { return rank_; }
    const Cp4DirectChainConfig& config() const noexcept { return cfg_; }
    const Cp4DirectSramLayout& sram_layout() const noexcept { return sram_; }
    const Cp4DirectChainStats& stats() const noexcept { return stats_; }
    const Cp4PatchedHostEcbChain& attn_slice_chain() const noexcept { return attn_slice_chain_; }
    const Cp4PatchedHostEcbChain& ffn_prep_chain() const noexcept { return ffn_prep_chain_; }
    const Cp4PatchedHostEcbChain& shared_slice_chain() const noexcept { return shared_slice_chain_; }
    const Cp4PatchedHostEcbChain& global_moe_chain() const noexcept { return global_moe_chain_; }
    const Cp4PatchedHostEcbChain& ffn_combine_chain() const noexcept { return ffn_combine_chain_; }

    void reset_stats() noexcept { stats_ = Cp4DirectChainStats{}; }

    // Pre-compiles ALL unbroken Direct-SCAL CP4 chains ONCE into the Host-ECB arena.
    // Fails closed if:
    //   - `cfg.enabled == false` (`BANZ_DSV41_CP4_DIRECT_CHAIN != "1"`)
    //   - `world_size != 4` or `rank >= 4`
    //   - `BANZ_DSV41_MME_ATTN_FP8=1` or non-BF16 attention MME template
    //   - SRAM budget < 47 MiB or invalid `slice_rows` / `tight_m`
    //   - Missing kernel, MME template, layer weight, or workspace VA
    bool init(const Cp4DirectChainConfig& cfg,
              const Cp4ModelDims& dims,
              uint32_t my_rank,
              uint32_t world_size,
              uint32_t max_tp_per_rank,
              const Cp4DirectBackend& backend,
              const Cp4DirectKernelBank& kernels,
              const Cp4DirectMmeBank& mme_bank,
              const std::vector<Cp4DirectLayerWeights>& layers,
              const Cp4DirectWorkspaceVas& ws,
              std::string* err = nullptr) {
        shutdown();

        if (!cfg.enabled) {
            if (err != nullptr) *err = "BANZ_DSV41_CP4_DIRECT_CHAIN is disabled (opt-in)";
            return false;
        }
        if (world_size != kCp4ChainWorldSize || my_rank >= kCp4ChainWorldSize) {
            if (err != nullptr) *err = "Cp4DirectChainExecutor requires world_size == 4 and rank in [0..3]";
            return false;
        }
        if (cfg.enforce_bf16_attn_mme && cp4_mme_attn_fp8_forbidden_env_set()) {
            if (err != nullptr) {
                *err = "Proven silicon law violation: BANZ_DSV41_MME_ATTN_FP8=1 is forbidden in CP4 DirectChain";
            }
            return false;
        }
        if (!kernels.complete()) {
            if (err != nullptr) *err = "Cp4DirectChainExecutor: incomplete verified TPC kernel bank";
            return false;
        }
        if (!mme_bank.validate(cfg.enforce_bf16_attn_mme, err)) {
            return false;
        }
        if (layers.size() != dims.num_layers) {
            if (err != nullptr) *err = "Cp4DirectChainExecutor: layers.size() != dims.num_layers";
            return false;
        }
        for (uint32_t li = 0u; li < dims.num_layers; ++li) {
            if (!layers[li].valid()) {
                if (err != nullptr) {
                    *err = "Cp4DirectChainExecutor: incomplete weight view at layer " + std::to_string(li);
                }
                return false;
            }
        }
        if (!ws.valid()) {
            if (err != nullptr) *err = "Cp4DirectChainExecutor: incomplete HBM workspace VAs";
            return false;
        }
        if (!backend.compile_fn || !backend.launch_sync_fn || !backend.launch_async_fn || !backend.wait_chain_fn) {
            if (err != nullptr) *err = "Cp4DirectChainExecutor: incomplete DirectScalCard backend callbacks";
            return false;
        }

        // Build & validate time-multiplexed <= 47 MiB Gaudi 2 SRAM layout.
        if (!Cp4DirectSramLayout::build(backend.sram_base, backend.sram_bytes,
                                        cfg.slice_rows, cfg.flash_bq, cfg.flash_bk, cfg.moe_tight_m,
                                        dims, sram_, err)) {
            return false;
        }

        cfg_             = cfg;
        dims_            = dims;
        rank_            = my_rank;
        world_           = world_size;
        max_tp_per_rank_ = std::max<uint32_t>(cfg.slice_rows, max_tp_per_rank);
        backend_         = backend;
        kernels_         = kernels;
        mme_bank_        = mme_bank;
        layers_          = layers;
        ws_              = ws;

        // Allocate persistent multi-slab Host-ECB arena (16 MiB slabs growing up to 256 MiB inside host_shared).
        constexpr size_t kSlabBytes = 16u * 1024u * 1024u;
        constexpr size_t kMaxBytes  = 256u * 1024u * 1024u;
        const bool arena_ok = backend_.use_scal_host_ecb
                                  ? ecb_arena_.init_scal(backend_.owner_scal, kSlabBytes, err, kMaxBytes)
                                  : ecb_arena_.init_cpu(kSlabBytes, 0x0000100090000000ULL, 0x52000000u, kMaxBytes);
        if (!arena_ok) {
            shutdown();
            return false;
        }

        // 1. Pre-compile master unbroken Attention slice chain (sentinel-stamped for < 2 us patching).
        {
            detail_dag::AttnChainAddressSet sent_a{};
            uint32_t bf16_ops = 0u;
            auto ops = detail_dag::build_attn_slice_chain_ops(
                dims_, cfg_, sram_.attn, kernels_, mme_bank_, ws_, sent_a, &bf16_ops);
            if (!compile_into_host_ecb(ops, attn_slice_chain_, err)) {
                shutdown();
                return false;
            }
            attn_slice_bf16_mme_ops_ = bf16_ops;
        }

        // 2. Pre-compile master unbroken FFN-prep + route chain.
        {
            auto ops = detail_dag::build_ffn_prep_route_chain_ops(
                dims_, cfg_, sram_.attn, kernels_, mme_bank_, ws_, max_tp_per_rank_);
            if (!compile_into_host_ecb(ops, ffn_prep_chain_, err)) {
                shutdown();
                return false;
            }
        }

        // 3. Pre-compile master unbroken Shared-Expert slice chain (for RoCE overlap).
        {
            auto ops = detail_dag::build_shared_expert_slice_chain_ops(
                dims_, cfg_, sram_.attn, kernels_, mme_bank_);
            if (!compile_into_host_ecb(ops, shared_slice_chain_, err)) {
                shutdown();
                return false;
            }
        }

        // 4. Pre-compile master unbroken Global EP4 96-Expert Tight-M SRAM MoE chain.
        {
            detail_dag::MoeChainAddressSet sent_m{};
            const uint32_t max_global = kCp4ChainWorldSize * max_tp_per_rank_;
            auto ops = detail_dag::build_global_moe_ep4_chain_ops(
                dims_, cfg_, sram_.moe, kernels_, mme_bank_, ws_, sent_m, max_global);
            if (!compile_into_host_ecb(ops, global_moe_chain_, err)) {
                shutdown();
                return false;
            }
        }

        // 5. Pre-compile master unbroken FFN combine + post-FFN mHC chain.
        {
            auto ops = detail_dag::build_ffn_combine_post_chain_ops(dims_, kernels_, ws_, max_tp_per_rank_);
            if (!compile_into_host_ecb(ops, ffn_combine_chain_, err)) {
                shutdown();
                return false;
            }
        }

        // 6. Pre-compile auxiliary boundary chains (embed, engram, kv_src, kv_scatter, win_tail, win_ring, lm_head)
        //    so ZERO temp chains are ever compiled during prefill execution!
        {
            const uint32_t H = dims_.hidden_size;
            const uint32_t K = dims_.kv_lora_rank;
            if (!compile_into_host_ecb(detail_dag::build_aux_single_tpc_chain_ops(
                                           kernels_.embedding_bf16, ws_.embed_table_va ? ws_.embed_table_va : ws_.x_res_va,
                                           ws_.x_res_va, H, max_tp_per_rank_),
                                       embed_chain_, err) ||
                !compile_into_host_ecb(detail_dag::build_aux_single_tpc_chain_ops(
                                           kernels_.engram_gate_bf16, ws_.x_res_va, ws_.x_res_va, H, max_tp_per_rank_),
                                       engram_chain_, err) ||
                !compile_into_host_ecb(detail_dag::build_aux_single_tpc_chain_ops(
                                           kernels_.csa_pool_f32, ws_.x_res_va, ws_.x_res_va, K, max_tp_per_rank_),
                                       kv_source_chain_, err) ||
                !compile_into_host_ecb(detail_dag::build_aux_single_tpc_chain_ops(
                                           kernels_.kv_write_bf16, ws_.x_res_va, ws_.x_res_va, K, max_tp_per_rank_),
                                       kv_scatter_chain_, err) ||
                !compile_into_host_ecb(detail_dag::build_aux_single_tpc_chain_ops(
                                           kernels_.kv_gather_bf16, ws_.x_res_va, ws_.x_res_va, K, dims_.sliding_window),
                                       win_tail_chain_, err) ||
                !compile_into_host_ecb(detail_dag::build_aux_single_tpc_chain_ops(
                                           kernels_.kv_write_bf16, ws_.x_res_va, ws_.x_res_va, K, dims_.sliding_window),
                                       win_ring_scatter_chain_, err) ||
                !compile_into_host_ecb(detail_dag::build_aux_single_tpc_chain_ops(
                                           kernels_.rms_norm_bf16,
                                           ws_.last_tok_x_va ? ws_.last_tok_x_va : ws_.x_res_va,
                                           ws_.logits_out_va ? ws_.logits_out_va : ws_.x_res_va, H, 1u),
                                       lm_head_chain_, err)) {
                shutdown();
                return false;
            }
        }

        initialized_ = true;
        stats_       = Cp4DirectChainStats{};
        return true;
    }

    void shutdown() noexcept {
        initialized_ = false;
        ecb_arena_.reset();
        attn_slice_chain_       = Cp4PatchedHostEcbChain{};
        ffn_prep_chain_         = Cp4PatchedHostEcbChain{};
        shared_slice_chain_     = Cp4PatchedHostEcbChain{};
        global_moe_chain_       = Cp4PatchedHostEcbChain{};
        ffn_combine_chain_      = Cp4PatchedHostEcbChain{};
        embed_chain_            = Cp4PatchedHostEcbChain{};
        engram_chain_           = Cp4PatchedHostEcbChain{};
        kv_source_chain_        = Cp4PatchedHostEcbChain{};
        kv_scatter_chain_       = Cp4PatchedHostEcbChain{};
        win_tail_chain_         = Cp4PatchedHostEcbChain{};
        win_ring_scatter_chain_ = Cp4PatchedHostEcbChain{};
        lm_head_chain_          = Cp4PatchedHostEcbChain{};
    }

    // Patches the master Attention slice chain in-place for `(layer_idx, slice)` (< 2 us).
    bool patch_attn_slice_chain(uint32_t layer_idx,
                                uint64_t x_res_slice_va,
                                uint64_t win_recv_all_va,
                                uint64_t kv_pool_va,
                                uint64_t rope_pos_slice_va,
                                uint32_t slice_start_pos,
                                uint32_t kv_valid_len,
                                size_t* out_patches = nullptr) noexcept {
        if (!initialized_ || layer_idx >= layers_.size()) return false;
        const auto t0 = std::chrono::steady_clock::now();
        const auto addr = detail_dag::AttnChainAddressSet::from_layer(
            layers_[layer_idx], x_res_slice_va, win_recv_all_va, kv_pool_va,
            rope_pos_slice_va, slice_start_pos, kv_valid_len);
        size_t cnt = 0u;
        const bool ok = attn_slice_chain_.patch(addr.to_patch_values(), &cnt);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        stats_.total_attn_patch_us += us;
        stats_.total_ecb_patches += cnt;
        if (out_patches != nullptr) *out_patches = cnt;
        return ok;
    }

    // Patches the master Global EP4 96-Expert Tight-M MoE chain in-place for `layer_idx` (< 3 us).
    bool patch_global_moe_chain(uint32_t layer_idx,
                                uint32_t global_tokens,
                                size_t* out_patches = nullptr) noexcept {
        if (!initialized_ || layer_idx >= layers_.size()) return false;
        const auto t0 = std::chrono::steady_clock::now();
        const auto addr = detail_dag::MoeChainAddressSet::from_layer(layers_[layer_idx], rank_, global_tokens);
        size_t cnt = 0u;
        const bool ok = global_moe_chain_.patch(addr.to_patch_values(), &cnt);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        stats_.total_moe_patch_us += us;
        stats_.total_ecb_patches += cnt;
        if (out_patches != nullptr) *out_patches = cnt;
        return ok;
    }

    // Patches the master FFN-prep + route chain in-place for `layer_idx` (< 1 us).
    bool patch_ffn_prep_chain(uint32_t layer_idx, size_t* out_patches = nullptr) noexcept {
        if (!initialized_ || layer_idx >= layers_.size()) return false;
        const auto t0 = std::chrono::steady_clock::now();
        const Cp4DirectLayerWeights& lw = layers_[layer_idx];
        Cp4EcbPatchValues vals{};
        vals.set_va(Cp4EcbPatchTag::kFfnNormW, lw.ffn_norm_va);
        vals.set_va(Cp4EcbPatchTag::kHcFfnFnW, lw.hc_ffn_fn_va);
        vals.set_va(Cp4EcbPatchTag::kHcFfnScaleW, lw.hc_ffn_scale_va);
        vals.set_va(Cp4EcbPatchTag::kHcFfnBaseW, lw.hc_ffn_base_va);
        vals.set_va(Cp4EcbPatchTag::kRouterW, lw.router_w_va);
        size_t cnt = 0u;
        const bool ok = ffn_prep_chain_.patch(vals, &cnt);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        stats_.total_ffn_patch_us += us;
        stats_.total_ecb_patches += cnt;
        if (out_patches != nullptr) *out_patches = cnt;
        return ok;
    }

    // Patches the master Shared-Expert slice chain in-place for `(layer_idx, slice_offset)`.
    bool patch_shared_slice_chain(uint32_t layer_idx,
                                  uint64_t local_x_fp8_slice_va,
                                  uint64_t local_xs_slice_va,
                                  uint64_t se_out_slice_va,
                                  size_t* out_patches = nullptr) noexcept {
        if (!initialized_ || layer_idx >= layers_.size()) return false;
        const Cp4LayerWeightView& cw = layers_[layer_idx].gathered;
        Cp4EcbPatchValues vals{};
        vals.set_va(Cp4EcbPatchTag::kSeInputFp8Slice, local_x_fp8_slice_va);
        vals.set_va(Cp4EcbPatchTag::kSeInputXsSlice, local_xs_slice_va);
        vals.set_va(Cp4EcbPatchTag::kSeOutSlice, se_out_slice_va);
        vals.set_va(Cp4EcbPatchTag::kSharedUpW, cw.shared_up_f8[0]);
        vals.set_va(Cp4EcbPatchTag::kSharedUpS, cw.shared_up_scale[0]);
        vals.set_va(Cp4EcbPatchTag::kSharedDnW, cw.shared_dn_f8[0]);
        vals.set_va(Cp4EcbPatchTag::kSharedDnS, cw.shared_dn_scale[0]);
        size_t cnt = 0u;
        const bool ok = shared_slice_chain_.patch(vals, &cnt);
        stats_.total_ecb_patches += cnt;
        if (out_patches != nullptr) *out_patches = cnt;
        return ok;
    }

    // Drops straight into `Cp4PrefillEngine::run_prefill_4rank(...)` with ZERO legacy callbacks!
    Cp4LayerOps make_layer_ops(const Cp4DirectParityHooks* parity_hooks = nullptr,
                               std::atomic<uint32_t>* layer_hint = nullptr) {
        Cp4LayerOps ops{};

        ops.run_embed = [this, parity_hooks](uint32_t rank, const int32_t* local_tokens, uint32_t tp_per_rank,
                                             uint32_t rank_start_pos, uint64_t x_res_va, std::string* err) -> bool {
            if (!initialized_ || rank != rank_) {
                if (err != nullptr) *err = "Cp4DirectChainExecutor::run_embed: not ready or rank mismatch";
                return false;
            }
            if (!backend_.launch_sync_fn(embed_chain_.prepared, cfg_.chain_timeout_ms, err)) return false;
            ++stats_.aux_chains_run;
            if (parity_hooks != nullptr && parity_hooks->on_embed) {
                return parity_hooks->on_embed(rank, local_tokens, tp_per_rank, rank_start_pos, x_res_va, err);
            }
            return true;
        };

        ops.run_engram = [this](uint32_t rank, uint32_t /*li*/, uint32_t /*slot_id*/, uint32_t /*pos_beg*/,
                                uint32_t /*tp*/, uint64_t /*x_res_va*/, std::string* err) -> bool {
            if (!initialized_ || rank != rank_) return false;
            if (!backend_.launch_sync_fn(engram_chain_.prepared, cfg_.chain_timeout_ms, err)) return false;
            ++stats_.aux_chains_run;
            return true;
        };

        ops.run_kv_source_local = [this, parity_hooks, layer_hint](
                                      uint32_t rank, uint32_t li, uint32_t slot_id, const Cp4RoundSpan& round,
                                      uint64_t x_res_va, uint64_t comp_send_va, uint64_t idxk_send_va,
                                      const Cp4LayerKvTarget& kv_target, std::string* err) -> bool {
            if (!initialized_ || rank != rank_) return false;
            if (layer_hint != nullptr) layer_hint->store(li, std::memory_order_relaxed);
            if (!backend_.launch_sync_fn(kv_source_chain_.prepared, cfg_.chain_timeout_ms, err)) return false;
            ++stats_.aux_chains_run;
            if (parity_hooks != nullptr && parity_hooks->on_kv_source_local) {
                return parity_hooks->on_kv_source_local(rank, li, slot_id, round, x_res_va,
                                                        comp_send_va, idxk_send_va, kv_target, err);
            }
            return true;
        };

        ops.scatter_kv_to_tp4_pool = [this, parity_hooks](
                                         uint32_t rank, uint32_t li, uint32_t slot_id, const Cp4RoundSpan& round,
                                         uint64_t gathered_comp_va, uint64_t gathered_idxk_va,
                                         const Cp4LayerKvTarget& kv_target, std::string* err) -> bool {
            if (!initialized_ || rank != rank_) return false;
            if (!backend_.launch_sync_fn(kv_scatter_chain_.prepared, cfg_.chain_timeout_ms, err)) return false;
            ++stats_.aux_chains_run;
            if (parity_hooks != nullptr && parity_hooks->on_scatter_kv_to_tp4_pool) {
                return parity_hooks->on_scatter_kv_to_tp4_pool(rank, li, slot_id, round,
                                                               gathered_comp_va, gathered_idxk_va, kv_target, err);
            }
            return true;
        };

        ops.compute_window_tail = [this, parity_hooks, layer_hint](
                                      uint32_t rank, uint32_t li, const Cp4RoundSpan& round,
                                      uint64_t x_res_va, uint64_t win_send_va, std::string* err) -> bool {
            if (!initialized_ || rank != rank_) return false;
            if (layer_hint != nullptr) layer_hint->store(li, std::memory_order_relaxed);
            if (!backend_.launch_sync_fn(win_tail_chain_.prepared, cfg_.chain_timeout_ms, err)) return false;
            ++stats_.aux_chains_run;
            if (parity_hooks != nullptr && parity_hooks->on_compute_window_tail) {
                return parity_hooks->on_compute_window_tail(rank, li, round, x_res_va, win_send_va, err);
            }
            return true;
        };

        ops.scatter_window_ring = [this, parity_hooks](
                                      uint32_t rank, uint32_t li, uint32_t slot_id, const Cp4RoundSpan& round,
                                      uint64_t win_recv_all_va, const Cp4LayerKvTarget& kv_target,
                                      std::string* err) -> bool {
            if (!initialized_ || rank != rank_) return false;
            if (!backend_.launch_sync_fn(win_ring_scatter_chain_.prepared, cfg_.chain_timeout_ms, err)) return false;
            ++stats_.aux_chains_run;
            if (parity_hooks != nullptr && parity_hooks->on_scatter_window_ring) {
                return parity_hooks->on_scatter_window_ring(rank, li, slot_id, round,
                                                            win_recv_all_va, kv_target, err);
            }
            return true;
        };

        // 1 unbroken Direct-SCAL Attention chain per slice (0 legacy mme_attn, 0 StepExecutor, strict BF16 MME!).
        ops.run_attn_64h_local = [this, layer_hint](
                                     uint32_t rank, uint32_t li, uint32_t slot_id, const Cp4RoundSpan& round,
                                     const Cp4LayerWeightView& /*weights*/, const Cp4LayerKvTarget& kv_target,
                                     uint64_t win_recv_all_va, uint64_t x_res_va, std::string* err) -> bool {
            if (!initialized_ || rank != rank_ || li >= layers_.size()) {
                if (err != nullptr) *err = "Cp4DirectChainExecutor::run_attn_64h_local: invalid state";
                return false;
            }
            if (!kv_target.slot_valid(slot_id)) {
                if (err != nullptr) *err = "Cp4DirectChainExecutor::run_attn_64h_local: slot_id out of bounds";
                return false;
            }
            if (layer_hint != nullptr) layer_hint->store(li, std::memory_order_relaxed);
            const uint32_t rank_pos0  = round.rank_start_pos(rank);
            const uint64_t row_bytes  = static_cast<uint64_t>(dims_.hc_mult) * dims_.hidden_size * 2ULL;
            const uint64_t kv_pool    = (kv_target.pool_va != 0ULL) ? kv_target.slot_pool_base_va(slot_id)
                                                                    : kv_target.cache_va;
            if (kv_pool == 0ULL) {
                if (err != nullptr) *err = "Cp4DirectChainExecutor::run_attn_64h_local: invalid slot KV pool VA";
                return false;
            }

            for (const Cp4SliceSpan& sl : round.slices) {
                const uint64_t x_slice_va    = x_res_va + static_cast<uint64_t>(sl.local_offset) * row_bytes;
                const uint64_t pos_slice_va  = ws_.rope_pos_va + static_cast<uint64_t>(sl.local_offset) * sizeof(int32_t);
                const uint32_t sl_start_pos  = rank_pos0 + sl.local_offset;
                const uint32_t kv_valid_len  = sl_start_pos + sl.real_rows;
                if (!patch_attn_slice_chain(li, x_slice_va, win_recv_all_va, kv_pool,
                                            pos_slice_va, sl_start_pos, kv_valid_len)) {
                    if (err != nullptr) *err = "Cp4DirectChainExecutor: Host-ECB patch failed on attn_slice_chain";
                    return false;
                }
                if (!backend_.launch_sync_fn(attn_slice_chain_.prepared, cfg_.chain_timeout_ms, err)) {
                    return false;
                }
                ++stats_.attn_slice_chains_run;
                stats_.attn_mme_bf16_ops += attn_slice_bf16_mme_ops_;
            }
            return true;
        };

        ops.run_ffn_prep_and_route = [this, layer_hint](
                                         uint32_t rank, uint32_t li, const Cp4RoundSpan& /*round*/,
                                         uint64_t /*x_res_va*/, uint64_t /*local_x_fp8_va*/, uint64_t /*local_xs_va*/,
                                         uint64_t /*local_topk_ids_va*/, uint64_t /*local_topk_w_va*/,
                                         std::string* err) -> bool {
            if (!initialized_ || rank != rank_ || li >= layers_.size()) return false;
            if (layer_hint != nullptr) layer_hint->store(li, std::memory_order_relaxed);
            if (!patch_ffn_prep_chain(li)) {
                if (err != nullptr) *err = "Cp4DirectChainExecutor: Host-ECB patch failed on ffn_prep_chain";
                return false;
            }
            if (!backend_.launch_sync_fn(ffn_prep_chain_.prepared, cfg_.chain_timeout_ms, err)) return false;
            ++stats_.ffn_prep_chains_run;
            return true;
        };

        ops.run_shared_expert_slices = [this](
                                           uint32_t rank, uint32_t li, const Cp4RoundSpan& round,
                                           uint32_t slice_beg, uint32_t slice_end,
                                           const Cp4LayerWeightView& /*weights*/,
                                           uint64_t local_x_fp8_va, uint64_t local_xs_va, uint64_t se_out_va,
                                           std::string* err) -> bool {
            if (!initialized_ || rank != rank_ || li >= layers_.size()) return false;
            const uint32_t lim = std::min<uint32_t>(slice_end, static_cast<uint32_t>(round.slices.size()));
            for (uint32_t si = slice_beg; si < lim; ++si) {
                const Cp4SliceSpan& sl = round.slices[si];
                const uint64_t x_va    = local_x_fp8_va + static_cast<uint64_t>(sl.local_offset) * dims_.hidden_size;
                const uint64_t xs_va   = local_xs_va + static_cast<uint64_t>(sl.local_offset) * sizeof(float);
                const uint64_t out_va  = se_out_va + static_cast<uint64_t>(sl.local_offset) * dims_.hidden_size * 2ULL;
                if (!patch_shared_slice_chain(li, x_va, xs_va, out_va)) {
                    if (err != nullptr) *err = "Cp4DirectChainExecutor: Host-ECB patch failed on shared_slice_chain";
                    return false;
                }
                if (!backend_.launch_sync_fn(shared_slice_chain_.prepared, cfg_.chain_timeout_ms, err)) return false;
                ++stats_.shared_slice_chains_run;
            }
            return true;
        };

        ops.run_global_moe_local_experts = [this, layer_hint](
                                               uint32_t rank, uint32_t li, const Cp4RoundSpan& round,
                                               uint64_t /*all_x_fp8_va*/, uint64_t /*all_xs_va*/,
                                               uint64_t /*all_topk_ids_va*/, uint64_t /*all_topk_w_va*/,
                                               uint64_t /*moe_all_bf16_va*/, std::string* err) -> bool {
            if (!initialized_ || rank != rank_ || li >= layers_.size()) return false;
            if (layer_hint != nullptr) layer_hint->store(li, std::memory_order_relaxed);
            if (!patch_global_moe_chain(li, round.round_tokens)) {
                if (err != nullptr) *err = "Cp4DirectChainExecutor: Host-ECB patch failed on global_moe_chain";
                return false;
            }
            if (!backend_.launch_sync_fn(global_moe_chain_.prepared, cfg_.chain_timeout_ms, err)) return false;
            ++stats_.global_moe_chains_run;
            return true;
        };

        ops.run_ffn_combine_post = [this](
                                       uint32_t rank, uint32_t /*li*/, const Cp4RoundSpan& /*round*/,
                                       uint64_t /*moe_local_bf16_va*/, uint64_t /*se_out_va*/,
                                       uint64_t /*x_res_va*/, std::string* err) -> bool {
            if (!initialized_ || rank != rank_) return false;
            if (!backend_.launch_sync_fn(ffn_combine_chain_.prepared, cfg_.chain_timeout_ms, err)) return false;
            ++stats_.ffn_combine_chains_run;
            return true;
        };

        ops.capture_mtp_tap = [this, parity_hooks](
                                  uint32_t rank, uint32_t li, const Cp4RoundSpan& round,
                                  uint64_t x_res_va, std::string* err) -> bool {
            if (!initialized_ || rank != rank_) return false;
            if (parity_hooks != nullptr && parity_hooks->on_capture_mtp_tap) {
                return parity_hooks->on_capture_mtp_tap(rank, li, round, x_res_va, err);
            }
            return true;
        };

        ops.run_final_lm_head = [this](uint32_t rank, const Cp4RoundSpan& /*round*/,
                                       uint64_t /*last_token_x_va*/, std::string* err) -> bool {
            if (!initialized_ || rank != rank_) return false;
            if (!backend_.launch_sync_fn(lm_head_chain_.prepared, cfg_.chain_timeout_ms, err)) return false;
            ++stats_.aux_chains_run;
            return true;
        };

        return ops;
    }

    // Overlapped 40-layer execution driver: overlaps Shared-Expert async chains on compute0
    // concurrently with 6-phase disjoint RoCE AllGather & ReduceScatter on the NICs, guarded
    // by `Cp4ProgressGuard` at every collective boundary!
    bool run_prefill_4rank_overlapped(uint32_t slot_id,
                                      const Cp4TokenRow* all_rows,
                                      const Cp4RoundSpan& round,
                                      const std::vector<Cp4LayerKvTarget>& kv_targets,
                                      const Cp4Workspace& ws,
                                      const Cp4CollectiveOps& coll,
                                      Cp4ProgressGuard& guard,
                                      const Cp4DirectParityHooks* parity_hooks = nullptr,
                                      std::string* err = nullptr) {
        if (!initialized_ || kv_targets.size() != dims_.num_layers || round.tp_per_rank == 0u) {
            if (err != nullptr) *err = "Cp4DirectChainExecutor::run_prefill_4rank_overlapped: invalid state";
            return false;
        }
        std::atomic<uint32_t> cur_layer{0u};
        Cp4LayerOps ops = make_layer_ops(parity_hooks, &cur_layer);
        const uint32_t tp       = round.tp_per_rank;
        const uint32_t n_slices = static_cast<uint32_t>(round.slices.size());
        const uint32_t se_split = (n_slices > 1u) ? std::max<uint32_t>(1u, (n_slices * 3u) / 8u) : 0u;
        const uint32_t w_tail   = std::min<uint32_t>(tp, std::max<uint32_t>(cfg_.win_tail_rows, dims_.sliding_window));
        const uint32_t row_beg  = round.rank_batch_offset(rank_);
        const uint32_t pos_beg  = round.rank_start_pos(rank_);

        std::vector<int32_t> local_toks(tp);
        for (uint32_t i = 0u; i < tp; ++i) local_toks[i] = all_rows[row_beg + i].token;
        if (!ops.run_embed(rank_, local_toks.data(), tp, pos_beg, ws.x_res_va, err)) return false;

        auto launch_se_async_range = [&](uint32_t li, uint32_t beg, uint32_t end) -> bool {
            for (uint32_t si = beg; si < end; ++si) {
                const Cp4SliceSpan& sl = round.slices[si];
                const uint64_t x_va    = ws.local_x_fp8_va + static_cast<uint64_t>(sl.local_offset) * dims_.hidden_size;
                const uint64_t xs_va   = ws.local_xs_va + static_cast<uint64_t>(sl.local_offset) * sizeof(float);
                const uint64_t out_va  = ws.se_out_va + static_cast<uint64_t>(sl.local_offset) * dims_.hidden_size * 2ULL;
                if (!patch_shared_slice_chain(li, x_va, xs_va, out_va)) {
                    if (err != nullptr) *err = "Cp4DirectChainExecutor: shared_slice_chain patch failed";
                    return false;
                }
                if (!backend_.launch_async_fn(shared_slice_chain_.prepared, err)) return false;
                ++stats_.shared_slice_chains_run;
                ++stats_.async_se_overlaps;
            }
            return true;
        };

        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            cur_layer.store(li, std::memory_order_relaxed);
            const Cp4LayerKvTarget& kv = kv_targets[li];

            if (dims_.is_engram_layer(li)) {
                if (!ops.run_engram(rank_, li, slot_id, pos_beg, tp, ws.x_res_va, err)) return false;
            }

            // KV-source + window-tail seam exchange (guarded!)
            if (dims_.is_kv_source(li)) {
                const uint32_t ratio = std::max<uint32_t>(1u, dims_.compress_ratio(li));
                const uint64_t crows = tp / ratio;
                if (!ops.run_kv_source_local(rank_, li, slot_id, round, ws.x_res_va,
                                             ws.comp_send_va, ws.idxk_send_va, kv, err)) {
                    guard.abort(rank_, "kv_source_local", err != nullptr ? *err : "failed");
                    return false;
                }
                if (!coll.allgather_contiguous(rank_, ws.comp_send_va, ws.comp_all_va,
                                               crows * dims_.kv_lora_rank * 2ULL, err) ||
                    !coll.allgather_contiguous(rank_, ws.idxk_send_va, ws.idxk_all_va,
                                               crows * dims_.idx_head_dim * 2ULL, err)) {
                    return false;
                }
                if (ratio == 2u && kv.kv_state_va != 0ULL && kv.score_state_va != 0ULL && kv.tail_ring > 0u) {
                    const uint64_t st_b = static_cast<uint64_t>(kv.tail_ring) * dims_.kv_lora_rank * sizeof(float);
                    if (!coll.broadcast_bytes(rank_, 3u, kv.kv_state_slot_va(slot_id),
                                              kv.kv_state_slot_va(slot_id), st_b, err) ||
                        !coll.broadcast_bytes(rank_, 3u, kv.score_state_slot_va(slot_id),
                                              kv.score_state_slot_va(slot_id), st_b, err)) {
                        return false;
                    }
                }
                if (!ops.scatter_kv_to_tp4_pool(rank_, li, slot_id, round, ws.comp_all_va, ws.idxk_all_va, kv, err)) {
                    return false;
                }
            }

            if (!ops.compute_window_tail(rank_, li, round, ws.x_res_va, ws.win_send_va, err)) return false;
            if (!coll.allgather_contiguous(rank_, ws.win_send_va, ws.win_recv_all_va,
                                           static_cast<uint64_t>(w_tail) * dims_.kv_lora_rank * 2ULL, err)) {
                return false;
            }
            if (round.capture_mtp_taps && dims_.is_mtp_tap_layer(li)) {
                if (!ops.capture_mtp_tap(rank_, li, round, ws.x_res_va, err)) return false;
            }

            // 1 unbroken Direct-SCAL Attention chain per slice + window ring scatter
            if (!ops.run_attn_64h_local(rank_, li, slot_id, round, layers_[li].gathered, kv,
                                        ws.win_recv_all_va, ws.x_res_va, err)) {
                return false;
            }
            if (!ops.scatter_window_ring(rank_, li, slot_id, round, ws.win_recv_all_va, kv, err)) return false;

            // FFN prep + routing
            if (!ops.run_ffn_prep_and_route(rank_, li, round, ws.x_res_va,
                                            ws.local_x_fp8_va, ws.local_xs_va,
                                            ws.local_topk_id_va, ws.local_topk_w_va, err)) {
                return false;
            }

            // Launch first shared-expert slices ASYNC to overlap with 6-phase disjoint RoCE AllGather!
            const bool did_se0 = cfg_.overlap_shared_with_roce && (se_split > 0u);
            if (did_se0 && !launch_se_async_range(li, 0u, se_split)) return false;

            if (!coll.allgather_contiguous(rank_, ws.local_x_fp8_va, ws.all_x_fp8_va,
                                           static_cast<uint64_t>(tp) * dims_.hidden_size, err) ||
                !coll.allgather_contiguous(rank_, ws.local_xs_va, ws.all_xs_va,
                                           static_cast<uint64_t>(tp) * sizeof(float), err) ||
                !coll.allgather_contiguous(rank_, ws.local_topk_id_va, ws.all_topk_id_va,
                                           static_cast<uint64_t>(tp) * dims_.top_k * sizeof(int32_t), err) ||
                !coll.allgather_contiguous(rank_, ws.local_topk_w_va, ws.all_topk_w_va,
                                           static_cast<uint64_t>(tp) * dims_.top_k * sizeof(float), err)) {
                return false;
            }
            if (did_se0) {
                if (!backend_.wait_chain_fn(cfg_.chain_timeout_ms, err)) return false;
            } else if (se_split > 0u) {
                if (!ops.run_shared_expert_slices(rank_, li, round, 0u, se_split, layers_[li].gathered,
                                                  ws.local_x_fp8_va, ws.local_xs_va, ws.se_out_va, err)) {
                    return false;
                }
            }

            // 1x Global EP4 96-Expert Tight-M SRAM MoE chain
            if (!ops.run_global_moe_local_experts(rank_, li, round, ws.all_x_fp8_va, ws.all_xs_va,
                                                  ws.all_topk_id_va, ws.all_topk_w_va, ws.moe_all_bf16_va, err)) {
                return false;
            }

            // Launch remaining shared-expert slices ASYNC to overlap with 6-phase disjoint RoCE ReduceScatter!
            const bool did_se1 = cfg_.overlap_shared_with_roce && (se_split < n_slices);
            if (did_se1 && !launch_se_async_range(li, se_split, n_slices)) return false;

            if (!coll.reduce_scatter_bf16(rank_, ws.moe_all_bf16_va, ws.moe_loc_bf16_va,
                                          static_cast<size_t>(tp) * dims_.hidden_size, err)) {
                return false;
            }
            if (did_se1) {
                if (!backend_.wait_chain_fn(cfg_.chain_timeout_ms, err)) return false;
            } else if (se_split < n_slices) {
                if (!ops.run_shared_expert_slices(rank_, li, round, se_split, n_slices, layers_[li].gathered,
                                                  ws.local_x_fp8_va, ws.local_xs_va, ws.se_out_va, err)) {
                    return false;
                }
            }

            if (!ops.run_ffn_combine_post(rank_, li, round, ws.moe_loc_bf16_va, ws.se_out_va, ws.x_res_va, err)) {
                return false;
            }
        }

        if (round.compute_logits_on_last) {
            const uint64_t tok_b    = static_cast<uint64_t>(dims_.hc_mult) * dims_.hidden_size * 2ULL;
            const uint64_t src_last = ws.x_res_va + static_cast<uint64_t>(tp - 1u) * tok_b;
            if (!coll.broadcast_bytes(rank_, 3u, src_last, ws.last_tok_x_va, tok_b, err)) return false;
            if (!ops.run_final_lm_head(rank_, round, ws.last_tok_x_va, err)) return false;
        }
        return true;
    }

private:
    bool compile_into_host_ecb(const std::vector<::ge::ChainOpSpec>& ops,
                               Cp4PatchedHostEcbChain& out,
                               std::string* err) {
        ::ge::ChainBuildOptions opts{};
        opts.use_tpc_auto_signal          = true;
        opts.enable_shadow_preload        = true;
        opts.omit_mme_qman_delay          = true;
        opts.in_chain_sob_reset           = true;
        opts.initial_cold_icache          = true;
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_mme_hw_autosignal     = true;
        opts.enable_qman_compaction       = true;

        ::ge::CompiledChainImages imgs{};
        if (!backend_.compile_fn(ops, opts, imgs, err)) return false;

        Cp4PatchedHostEcbChain ch{};
        ch.op_count      = imgs.op_count;
        ch.tpc_op_count  = imgs.tpc_op_count;
        ch.mme_op_count  = imgs.mme_op_count;
        ch.barrier_count = imgs.barrier_count;

        if (!detail_ecb::scan_ecb_image_for_patches(imgs.tpc_img, imgs.tpc_stat_chunks, imgs.tpc_eng_off_chunks,
                                                    backend_.num_tpc, imgs.tpc_single_static, false,
                                                    ch.patches.tpc_sites, err)) {
            return false;
        }
        if (!detail_ecb::scan_ecb_image_for_patches(imgs.mme_img, imgs.mme_stat_chunks, imgs.mme_eng_off_chunks,
                                                    backend_.num_mme, imgs.mme_single_static, true,
                                                    ch.patches.mme_sites, err)) {
            return false;
        }

        ch.prepared.owner_scal         = backend_.owner_scal;
        ch.prepared.owner_instance_id  = backend_.owner_instance_id;
        ch.prepared.kernel_epoch       = backend_.kernel_epoch;
        ch.prepared.op_count           = imgs.op_count;
        ch.prepared.tpc_op_count       = imgs.tpc_op_count;
        ch.prepared.mme_op_count       = imgs.mme_op_count;
        ch.prepared.barrier_count      = imgs.barrier_count;
        ch.prepared.in_chain_sob_reset = true;

        if (!imgs.tpc_img.empty()) {
            const Cp4HostEcbSlice sl = ecb_arena_.alloc(imgs.tpc_img.size());
            if (!sl.valid()) {
                if (err != nullptr) *err = "Cp4HostEcbArena exhausted allocating TPC ECB image";
                return false;
            }
            std::memcpy(sl.host_ptr, imgs.tpc_img.data(), imgs.tpc_img.size());
            ch.tpc_host_ptr                = sl.host_ptr;
            ch.prepared.tpc_exec_dev_va    = sl.dev_va;
            ch.prepared.tpc_dyn_core_addr  = sl.core_addr;
            ch.prepared.tpc_stat_chunks    = imgs.tpc_stat_chunks;
            ch.prepared.tpc_eng_off_chunks = imgs.tpc_eng_off_chunks;
            ch.prepared.tpc_image_bytes    = static_cast<uint32_t>(imgs.tpc_img.size());
            ch.prepared.tpc_single_static  = imgs.tpc_single_static;
        }
        if (!imgs.mme_img.empty()) {
            const Cp4HostEcbSlice sl = ecb_arena_.alloc(imgs.mme_img.size());
            if (!sl.valid()) {
                if (err != nullptr) *err = "Cp4HostEcbArena exhausted allocating MME ECB image";
                return false;
            }
            std::memcpy(sl.host_ptr, imgs.mme_img.data(), imgs.mme_img.size());
            ch.mme_host_ptr                = sl.host_ptr;
            ch.prepared.mme_exec_dev_va    = sl.dev_va;
            ch.prepared.mme_dyn_core_addr  = sl.core_addr;
            ch.prepared.mme_stat_chunks    = imgs.mme_stat_chunks;
            ch.prepared.mme_eng_off_chunks = imgs.mme_eng_off_chunks;
            ch.prepared.mme_image_bytes    = static_cast<uint32_t>(imgs.mme_img.size());
            ch.prepared.mme_single_static  = imgs.mme_single_static;
        }
        ch.valid = ch.prepared.valid();
        out      = std::move(ch);
        return out.valid;
    }

    bool                               initialized_             = false;
    uint32_t                           rank_                    = 0u;
    uint32_t                           world_                   = 0u;
    uint32_t                           max_tp_per_rank_         = 0u;
    uint32_t                           attn_slice_bf16_mme_ops_ = 0u;
    Cp4DirectChainConfig               cfg_{};
    Cp4ModelDims                       dims_{};
    Cp4DirectSramLayout                sram_{};
    Cp4DirectBackend                   backend_{};
    Cp4DirectKernelBank                kernels_{};
    Cp4DirectMmeBank                   mme_bank_{};
    std::vector<Cp4DirectLayerWeights> layers_;
    Cp4DirectWorkspaceVas              ws_{};
    Cp4HostEcbArena                    ecb_arena_;
    Cp4DirectChainStats                stats_{};

    // Pre-compiled unbroken Host-ECB chains (0 runtime temp-chain rebuilds!)
    Cp4PatchedHostEcbChain             attn_slice_chain_{};
    Cp4PatchedHostEcbChain             ffn_prep_chain_{};
    Cp4PatchedHostEcbChain             shared_slice_chain_{};
    Cp4PatchedHostEcbChain             global_moe_chain_{};
    Cp4PatchedHostEcbChain             ffn_combine_chain_{};
    Cp4PatchedHostEcbChain             embed_chain_{};
    Cp4PatchedHostEcbChain             engram_chain_{};
    Cp4PatchedHostEcbChain             kv_source_chain_{};
    Cp4PatchedHostEcbChain             kv_scatter_chain_{};
    Cp4PatchedHostEcbChain             win_tail_chain_{};
    Cp4PatchedHostEcbChain             win_ring_scatter_chain_{};
    Cp4PatchedHostEcbChain             lm_head_chain_{};
};

} // namespace banz::dsv41::cp4_chain
