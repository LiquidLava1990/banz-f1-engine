// Copyright 2026 Banz F1 Engine Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Reusable adapter fusing contiguous static PreparedLaunch barriers into
// DirectScalCard::PreparedChain segments (Gaudi 2 sm=1 private QMAN SOB
// auto-signal + shadow-preload + re-entrant tail SOB reset).
// Dynamic/patchable barriers (e.g. kv_int4_quant) and EDMA stay as boundaries.
//
// Fable Wave 2 #12 (`rotate_single_box_tpc`, default true):
//   Rotates the start TPC engine across independent single-box ops inside the
//   same staged barrier using `ge::assign_chain_tpc_engines` (wrapping modulo
//   the card's active TPC count, e.g. 23 on binned cards / 24 on full cards).
//   Every rotated sibling records its exact shifted `engine_mask`, pins
//   `kChainOpExplicitTpcStart`, and sets `kChainOpSameGroupAsPrev` so rotated
//   engines wait on the pre-barrier `group_entry_sob` snapshot (neither skipping
//   the prior barrier wait nor serializing behind same-group siblings).
//
// Fable Wave 2 #11 (`enable_dependency_waits`, opt-in default false):
//   Replaces blanket `prev_mask` waits with conservative exact VA-range hazard
//   waits (RAW/WAR/WAW; MME operand directions and dense hardware descriptor bounds
//   `validElements/loopStride/roiSize/spatialStrides/startOffset/aguIn/aguOut` are
//   verified directly from each Gaudi 2 descriptor's 182 dwords; TPC tensors default
//   to conservative RW unless an explicit `write_tensor_mask` is registered; and any
//   strided/padded/unpopulated/zero/overflow/high-stride/opaque descriptor falls back
//   fail-closed to `unknown=true` full barrier). Precondition: distinct device VAs
//   within a single PreparedChain segment must not alias the same physical HBM/SRAM
//   pages (dual-mapped PMMU aliases cannot be detected from virtual addresses alone).
//   Every candidate schedule is verified at compile time by an exact 26-engine
//   vector-clock happens-before + Gaudi 2 shared-SOB non-spoofing + internal S5 P1-1
//   tail-reset verifier; any unverified schedule fails closed to the baseline schedule.
//
// Opt-in `enable_epoch_snapshot` (default false -> 100% backward compatible):
//   1. Fixes dual-engine `mask=3 -> 3` false serialization via structural `MON_ARM`
//      patching inside `ch.mme_exec_dev_va` (skipped when `enable_dependency_waits`
//      is active because `kChainOpSameGroupAsPrev` handles barrier-entry epochs natively).
//   2. Elides redundant same-single-engine `MON_ARM + FENCE3` self-waits when both
//      adjacent barriers occupy the exact same single TPC or single MME engine
//      (already ordered in-stream by QMAN `NOP EB=1`).

#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"
#include "banz_prepared_trace.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <deque>
#include <vector>

namespace banz_pchain {

// Leave 4,767 headroom below Gaudi 2's 15-bit SOB counter cap (32,767).
inline constexpr uint32_t kSafeMaxSobSignalsPerSeg = 28000u;
inline constexpr uint16_t kHwMaxSobCount           = 32700u;
inline constexpr uint32_t kMaxVerifyTpc            = 24u;
inline constexpr uint32_t kMaxVerifyMme            = 2u;
inline constexpr uint32_t kMaxVerifyEngines        = kMaxVerifyTpc + kMaxVerifyMme; // 26

// Wave 23 PreparedChain v2 24-SOB pool constants (16 TPC + 8 MME, single msb_sid group).
inline constexpr uint32_t kNumTpcSobSlots          = ge::ChainSyncConfig::kNumTpcSobs; // 16
inline constexpr uint32_t kNumMmeSobSlots          = ge::ChainSyncConfig::kNumMmeSobs; // 8
inline constexpr uint32_t kTotalSobSlots           = ge::ChainSyncConfig::kTotalSobs;  // 24
inline constexpr uint32_t kAllTpcSobMask           = (1u << kNumTpcSobSlots) - 1u;
inline constexpr uint32_t kAllMmeSobMask           = ((1u << kNumMmeSobSlots) - 1u) << kNumTpcSobSlots;
inline constexpr uint32_t kAllSobMask              = kAllTpcSobMask | kAllMmeSobMask;

// Exact TPC write-tensor mask constants & helpers (Wave 23: eliminates 0xFFFFFFFFu false write aliasing).
// - `kTpcUnspecifiedWriteMask` (0u): falls back conservatively to 0xFFFFFFFFu (all tensors RW).
// - `kTpcReadOnlyTensorMask` (bit 31): explicit read-only kernel sentinel (writes 0 tensors).
// - Any non-zero mask with bits in [0..15] specifies the exact set of written tensor indices.
inline constexpr uint32_t kTpcUnspecifiedWriteMask = 0u;
inline constexpr uint32_t kTpcAllWriteMask         = 0xFFFFFFFFu;
inline constexpr uint32_t kTpcReadOnlyTensorMask   = (1u << 31);

inline constexpr uint32_t tpc_write_mask_from_outputs(std::initializer_list<uint32_t> output_indices) noexcept {
    uint32_t mask = 0u;
    for (uint32_t idx : output_indices) {
        if (idx < 16u) mask |= (1u << idx);
    }
    return mask;
}

template <typename... Indices,
          std::enable_if_t<(sizeof...(Indices) > 0u) && (std::is_integral_v<Indices> && ...), int> = 0>
inline constexpr uint32_t tpc_write_mask_from_outputs(Indices... idx) noexcept {
    uint32_t mask = 0u;
    ((static_cast<uint32_t>(idx) < 16u ? (mask |= (1u << static_cast<uint32_t>(idx))) : 0u), ...);
    return mask;
}

inline constexpr uint32_t resolve_effective_tpc_write_mask(uint32_t write_tensor_mask) noexcept {
    if (write_tensor_mask == kTpcUnspecifiedWriteMask) return kTpcAllWriteMask;
    if (write_tensor_mask == kTpcReadOnlyTensorMask)   return 0u;
    return write_tensor_mask & 0xFFFFu;
}

struct VaRange {
    uint64_t lo = 0ULL; // inclusive byte VA
    uint64_t hi = 0ULL; // exclusive byte VA (hi > lo when valid)
};

struct OpMemFootprint {
    std::vector<VaRange> reads;
    std::vector<VaRange> writes;
    bool                 unknown = false; // Conservative fallback: conflicts with every op
};

enum class VerifyFailKind : uint8_t {
    kOk = 0u,
    kInvalidConfig,
    kSobOverflow,
    kSobSpoof,
    kDataHazard,
    kTailResetRace,
};

struct VerifyResult {
    bool           ok                 = false;
    VerifyFailKind kind               = VerifyFailKind::kOk;
    size_t         op_a               = 0u; // producer (hazard) or waiter (spoof) or waiting op (tail)
    size_t         op_b               = 0u; // consumer (hazard) or spoofing op (spoof)
    uint32_t       slot               = 0u; // SOB slot index (0..23) for spoof/overflow
    uint32_t       op_waits           = 0u; // ops with >= 1 emitted MON_ARM+FENCE3
    uint32_t       mon_arm_slots      = 0u; // per-op distinct SOB-slot waits
    uint32_t       eng_mon_arms       = 0u; // total per-engine MON_ARM+FENCE3 emissions
    uint32_t       signal_ops         = 0u; // ops that actually emit SOB +1 signals
    std::array<uint16_t, kTotalSobSlots> final_sob{};
    uint32_t       concurrent_mme_tpc_pairs = 0u; // Verified concurrent MME||TPC pairs (neither happens-before the other)
    uint32_t       new_overlap_ops          = 0u; // Ops participating in cross-barrier MME||TPC or spatial-TPC concurrency
    std::string    reason;
};

// Wave 24 T1-03: Adaptive Small-Chain VA-DAG Cost-Model Guard (zero-hardcoding protection for small/serial chains).
enum class DagGuardFallbackReason : uint8_t {
    kNone = 0u,
    kTooFewOps,           // N < min_dag_ops (e.g. 5L df2_draft_stk ~75 ops < 128)
    kInsufficientOverlap, // new_overlap_ops < max(min_overlap_pairs, floor(N * min_overlap_ratio))
    kMonArmBlowup,        // dag.emitted_mon_arms > floor(base.baseline_mon_arms * max_mon_arm_ratio)
    kMedChainSobOverhead, // N < 256 && dag_sobs_used > max_sobs_for_med_chain && overlap_pct < 12.5%
};

struct DagCostGuardConfig {
    bool     enable_adaptive_guard  = true;  // Default ON whenever enable_dag_overlap=true
    uint32_t min_dag_ops            = 128u;  // Chains <128 ops (e.g. df2_draft_stk ~75 ops) stay linear
    uint32_t min_overlap_pairs      = 8u;    // Minimum true concurrent overlap ops required
    float    min_overlap_ratio      = 0.04f; // At least 4% of ops must achieve true new overlap beyond baseline
    float    max_mon_arm_ratio      = 1.15f; // Reject DAG if emitted_mon_arms > 1.15x baseline_mon_arms
    uint32_t max_sobs_for_med_chain = 12u;   // For 128 <= N < 256, reject if >12 SOBs active without >=12.5% overlap
};

// Wave 24 T1-01: Compiler-Level Interval-Graph Auto-SRAM Activation Residency Pool (PreparedChain Pass 1.5).
struct SramActivationPool {
    uint64_t sram_base_va            = 0ULL;          // Free SRAM window base (>= sram_base + 64 KiB, 256B aligned)
    uint64_t sram_bytes              = 0ULL;          // Available SRAM bytes for this chain (e.g. 24-48 MiB)
    uint64_t alignment               = 256ULL;        // Power-of-2 allocation alignment (>= 256 B)
    uint64_t max_single_tensor_bytes = (16ULL << 20); // Cap per-tensor promotion (default 16 MiB)
    // HBM VA ranges [lo, hi) that MUST stay in HBM (pinned weights, persistent KV/GDN/KDA/Conv1D states,
    // RoCEv2 RDMA buffers, host D2H/H2D PDMA slabs, cross-chain live-in/live-out tensors, op9 ARC metadata).
    std::vector<VaRange> pinned_hbm_ranges;
};
using SramAutoAllocConfig = SramActivationPool;

struct SramPromotionEntry {
    uint64_t hbm_lo      = 0ULL;
    uint64_t hbm_hi      = 0ULL;
    uint64_t sram_lo     = 0ULL;
    uint64_t sram_hi     = 0ULL;
    size_t   def_op      = 0u;
    size_t   last_use_op = 0u;
    uint64_t rw_bytes    = 0ULL;
};

struct SramPromotionResult {
    bool     applied           = false;
    uint32_t promoted_groups   = 0u;
    uint32_t skipped_groups    = 0u;
    uint64_t peak_bytes_used   = 0ULL;
    uint64_t hbm_traffic_saved = 0ULL;
    std::vector<SramPromotionEntry> promotions;
};

// Wave 24 T1-02: Model-Agnostic Horizontal GEMM Auto-Fusion Table & Detection Result (Pass 0.5).
struct HorizontalFusionEntry {
    std::vector<uint64_t> src_weight_vas; // Ordered sibling weight VAs (e.g. {q, k, v})
    uint64_t              fused_weight_va = 0ULL;
    uint64_t              fused_scale_va  = 0ULL; // 0 for BF16, concatenated N-blk-128 scales for FP8
    uint32_t              fused_N         = 0u;
    std::vector<uint32_t> col_offsets;    // Output column offset per sibling (in elements)
    ge::MmeDType          in_dtype        = ge::MmeDType::BF16;
    ge::MmeDType          out_dtype       = ge::MmeDType::BF16;
    const ge::MmeDescriptorTemplate* fused_tmpl = nullptr; // Optional pre-compiled fused MME descriptor
};

enum class HorizontalFusionKind : uint8_t {
    kFusedNConcat   = 0u, // Same (A, M, K, in_dtype, out_dtype, trans_a, trans_b, batch): N-concat into 1 MME
    kCoScheduleHint = 1u, // Same (A, M, K) but mixed dtype (e.g. router BF16 + sh_gate_up FP8): keep adjacent
};

struct HorizontalMmeFusionGroup {
    HorizontalFusionKind  kind                      = HorizontalFusionKind::kFusedNConcat;
    std::vector<size_t>   op_indices;               // Ordered indices into input ops vector
    uint64_t              shared_addr_a             = 0ULL;
    uint32_t              m                         = 0u;
    uint32_t              k                         = 0u;
    uint32_t              fused_n                   = 0u;
    ge::MmeDType          in_dtype                  = ge::MmeDType::BF16;
    ge::MmeDType          out_dtype                 = ge::MmeDType::BF16;
    std::vector<uint64_t> src_weight_vas;
    std::vector<uint64_t> src_output_vas;
    std::vector<uint32_t> col_offsets;              // Output column offset per sibling (in elements)
    bool                  weights_contiguous_in_hbm = false;
    bool                  matched_table_entry       = false;
    size_t                table_entry_idx           = 0u;
    bool                  consumers_2d_stride_safe  = true;
    bool                  eligible_for_fusion       = false;
};

enum class SimPolicy : uint8_t {
    kRandom = 0u,
    kMme0FastMme1Slow,
    kMme1FastMme0Slow,
    kHighTpcFastLowTpcSlow,
    kLowTpcFastHighTpcSlow,
};

struct SimResult {
    bool        ok          = false;
    bool        deadlocked  = false;
    bool        data_race   = false;
    bool        tail_race   = false;
    size_t      steps       = 0u;
    size_t      race_op_a   = 0u;
    size_t      race_op_b   = 0u;
    std::string reason;
};

struct AdapterStats {
    uint32_t outer_barriers = 0u, chain_segments = 0u, fallback_barriers = 0u;
    uint32_t chained_ops = 0u, chained_tpc_ops = 0u, chained_mme_ops = 0u;
    uint32_t inner_barriers = 0u, max_seg_tpc_sigs = 0u, max_seg_mme_sigs = 0u;
    uint32_t epoch_patched_waits = 0u, elided_self_waits = 0u;
    uint64_t chain_hbm_bytes = 0ULL;
    double   build_ms = 0.0;
    // Fable Wave 2 #11 / #12 / E3 stats (appended with 0 defaults for source compatibility).
    uint32_t rotated_single_box_ops = 0u;
    uint32_t baseline_op_waits      = 0u;
    uint32_t emitted_op_waits       = 0u;
    uint32_t baseline_mon_arms      = 0u;
    uint32_t emitted_mon_arms       = 0u;
    uint32_t dep_elided_op_waits    = 0u;
    uint32_t dep_elided_mon_arms    = 0u;
    uint32_t dep_elided_signals     = 0u;
    uint32_t dep_verifier_fallbacks = 0u;
    uint32_t unregistered_raw_ops   = 0u;
    // Wave 23 PreparedChain v2 VA-DAG + 24-SOB overlap stats:
    uint32_t dag_reordered_ops      = 0u;
    uint32_t dag_sobs_used          = 0u;
    uint32_t dag_concurrent_pairs   = 0u;
    // Wave 24 T1-03 adaptive guard & T1-01 Auto-SRAM residency stats:
    uint32_t               dag_new_overlap_ops       = 0u;
    uint32_t               dag_guard_fallbacks       = 0u;
    DagGuardFallbackReason dag_guard_fallback_reason = DagGuardFallbackReason::kNone;
    uint32_t               sram_promoted_groups      = 0u;
    uint32_t               sram_skipped_groups       = 0u;
    uint64_t               sram_peak_bytes_used      = 0ULL;
    uint64_t               sram_hbm_traffic_saved    = 0ULL;
    // MME engine-barrier accounting (summed over chain segments).
    uint32_t               mme_eb_emitted            = 0u;
    uint32_t               mme_eb_elided             = 0u;
    uint32_t               mme_eb_deferred           = 0u;
};

struct OwnedChainBundle {
    std::vector<ge::PreparedChain> chains;
    AdapterStats stats{};
    uint64_t total_bytes() const noexcept { return stats.chain_hbm_bytes; }
};

struct CompileConfig {
    uint32_t cg_index = 0u, cmd_align = 256u;
    uint16_t all_target = 36u, two_target = 29u;
    bool     use_two_grp = true, always_warm_icache = true;
    bool     enable_epoch_snapshot = false; // Opt-in: true barrier-epoch snapshot for mask=3->3 + single-eng self-wait elision
    uint32_t max_tpc_sigs_per_seg = kSafeMaxSobSignalsPerSeg;
    uint32_t max_mme_sigs_per_seg = kSafeMaxSobSignalsPerSeg;
    uint32_t min_barriers_to_chain = 2u, max_chained_barriers = 0u; // 0 = full step
    ge::ChainBuildOptions chain_opts{};
    // Fable Wave 2 #12 (default true): rotate single-box TPC ops across idle engines inside a barrier.
    bool     rotate_single_box_tpc   = true;
    // Fable Wave 2 #11 (opt-in default false): dependency-based waits verified by HB+spoof checker.
    bool     enable_dependency_waits = false;
    // Optional dummy scratch VA ignored during VA-range hazard extraction (e.g. runner `s_dummy` in unused slots).
    uint64_t ignore_dummy_va         = 0ULL;
    // Wave 23 PreparedChain v2 (opt-in default false): model-agnostic VA-DAG list scheduler with
    // transitive reduction + 24-SOB pool coloring for automatic `MME || TPC` overlap!
    bool     enable_dag_overlap      = false;
    // Wave 24 T1-03: Adaptive Small-Chain VA-DAG Cost-Model Guard (default ON when enable_dag_overlap=true).
    DagCostGuardConfig dag_guard{};
    bool               force_dag_overlap = false; // Opt-in override for small synthetic unit tests
    // Keep the original order but try verified per-operation waits when the
    // cost guard rejects reordering. Verifier failures still use the baseline.
    bool               try_dependency_fallback = false;
    // Wave 24 T1-01: Opt-in Interval-Graph Auto-SRAM Activation Residency Pass (Pass 1.5, default false).
    bool               enable_auto_sram_activations = false;
    SramActivationPool sram_activation_pool{};
    // Wave 24 T1-02: Opt-in Pass 0.5 Horizontal MME Auto-Fusion (default false).
    bool                               enable_horiz_mme_fusion = false;
    const ge::MmeDescriptorCache*      horiz_mme_cache         = nullptr;
    std::vector<HorizontalFusionEntry> horiz_fusion_table{};
    // Gaudi 2 eFuse TPC binning hint (`-1` on clean dies = legacy placement; `6..23` when
    // primary TPC `b` is fused off and spare `TPC24` on `DCORE0_TPC6` is substituted).
    int8_t                             binned_primary_tpc      = -1;
};

namespace detail {

struct ExpectedMonArm {
    uint32_t slot;
    uint16_t old_sod;
    uint16_t new_sod;
};

inline constexpr bool is_single_bit(uint32_t m) noexcept {
    return m != 0u && (m & (m - 1u)) == 0u;
}

inline constexpr uint32_t first_set_bit(uint32_t m) noexcept {
    uint32_t idx = 0u;
    while (idx < 32u && ((m & (1u << idx)) == 0u)) ++idx;
    return idx;
}

inline uint32_t choose_binning_aware_tpc_start(uint32_t eff_n_tpc,
                                               uint32_t active,
                                               uint32_t busy_mask,
                                               uint32_t rot_cur,
                                               int8_t binned_primary_tpc) noexcept {
    if (eff_n_tpc != 24u || active == 0u || active >= 24u ||
        binned_primary_tpc < 0 || binned_primary_tpc >= 24) {
        return 0u;
    }
    const uint32_t b           = static_cast<uint32_t>(binned_primary_tpc);
    const uint32_t b_bit       = (1u << b);
    const uint32_t dcore0_mask = (b >= 6u) ? (0x3Fu | b_bit) : 0x3Fu;
    // Keep low/local TPC 0..active-1 when it does not hit the slow remapped spare `b`
    // (avoids cross-die mesh latency on B=1 small ops), and shift past `b` whenever
    // the default span would touch `b` (e.g. active=22 on Mod 3 -> 22; active=7..23 on Mod 6 -> 7).
    const uint32_t start_hint  = (busy_mask == 0u) ? 0u : (rot_cur % 24u);

    auto span_mask = [](uint32_t s, uint32_t act) noexcept -> uint32_t {
        uint32_t m = 0u;
        for (uint32_t j = 0u; j < act; ++j) m |= (1u << ((s + j) % 24u));
        return m;
    };

    auto popcnt = [](uint32_t v) noexcept -> uint32_t {
        uint32_t n = 0u;
        while (v != 0u) { v &= (v - 1u); ++n; }
        return n;
    };

    uint32_t best_s     = start_hint;
    uint32_t best_ov    = 25u;
    uint32_t best_hit_b = 2u;
    uint32_t best_hit7  = 2u;
    for (uint32_t off = 0u; off < 24u; ++off) {
        const uint32_t s     = (start_hint + off) % 24u;
        const uint32_t m     = span_mask(s, active);
        const uint32_t ov    = popcnt(m & busy_mask);
        const uint32_t hit_b = ((m & b_bit) != 0u) ? 1u : 0u;
        const uint32_t d0    = popcnt(m & dcore0_mask);
        const uint32_t hit7  = (d0 >= 7u) ? 1u : 0u;
        const bool better =
            (ov < best_ov) ||
            (ov == best_ov && hit_b < best_hit_b) ||
            (ov == best_ov && hit_b == best_hit_b && hit7 < best_hit7);
        if (better) {
            best_s     = s;
            best_ov    = ov;
            best_hit_b = hit_b;
            best_hit7  = hit7;
            if (ov == 0u && hit_b == 0u && hit7 == 0u) break;
        }
    }
    return best_s;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0ULL || b == 0ULL) { out = 0ULL; return true; }
    if (a > (std::numeric_limits<uint64_t>::max() / b)) return false;
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > (std::numeric_limits<uint64_t>::max() - b)) return false;
    out = a + b;
    return true;
}

inline bool checked_apply_delta_u64(uint64_t base, int64_t delta, uint64_t& out) noexcept {
    if (delta >= 0) {
        return checked_add_u64(base, static_cast<uint64_t>(delta), out);
    }
    const uint64_t mag = static_cast<uint64_t>(-(delta + 1)) + 1ULL;
    if (base < mag) return false;
    out = base - mag;
    return true;
}

inline constexpr uint64_t tpc_dtype_bytes(uint32_t dt) noexcept {
    switch (dt) {
        case ge::kTpcDtInt8:
        case ge::kTpcDtUint8:
        case ge::kTpcDtFp8_152:
        case ge::kTpcDtFp8_143: return 1ULL;
        case ge::kTpcDtInt16:
        case ge::kTpcDtUint16:
        case ge::kTpcDtBf16:
        case ge::kTpcDtFp16:    return 2ULL;
        case ge::kTpcDtInt32:
        case ge::kTpcDtUint32:
        case ge::kTpcDtFp32:    return 4ULL;
        default:                return 0ULL;
    }
}

inline constexpr uint64_t mme_dtype_bytes(ge::MmeDType dt) noexcept {
    switch (dt) {
        case ge::MmeDType::FP8_143:
        case ge::MmeDType::FP8_152: return 1ULL;
        case ge::MmeDType::BF16:
        case ge::MmeDType::FP16:    return 2ULL;
        case ge::MmeDType::FP32:    return 4ULL;
        default:                    return 0ULL;
    }
}

inline void append_range_dedup(std::vector<VaRange>& vec, VaRange r) {
    if (r.hi <= r.lo) return;
    for (auto& ex : vec) {
        if (ex.lo == r.lo && ex.hi == r.hi) return;
    }
    vec.push_back(r);
}

inline bool ranges_overlap(const std::vector<VaRange>& a, const std::vector<VaRange>& b) noexcept {
    for (const auto& x : a) {
        for (const auto& y : b) {
            if (x.lo < y.hi && y.lo < x.hi) return true;
        }
    }
    return false;
}

inline bool footprints_conflict(const OpMemFootprint& a, const OpMemFootprint& b) noexcept {
    if (a.unknown || b.unknown) return true;
    return ranges_overlap(a.writes, b.reads) ||
           ranges_overlap(a.reads, b.writes) ||
           ranges_overlap(a.writes, b.writes);
}

inline OpMemFootprint extract_tpc_footprint(const ge::TpcLaunchParams& p,
                                            uint32_t write_tensor_mask = kTpcUnspecifiedWriteMask,
                                            bool opaque_memory = false,
                                            uint64_t ignore_dummy_va = 0ULL) {
    OpMemFootprint fp{};
    if (opaque_memory || p.tensors.empty() || p.tensors.size() > 16u) {
        fp.unknown = true;
        return fp;
    }
    const uint32_t eff_write_mask = resolve_effective_tpc_write_mask(write_tensor_mask);
    fp.reads.reserve(p.tensors.size());
    fp.writes.reserve(p.tensors.size());
    for (size_t ti = 0u; ti < p.tensors.size(); ++ti) {
        const ge::BlockTpcTensor& t = p.tensors[ti];
        const uint64_t base = static_cast<uint64_t>(t.base_addr_low) |
                              (static_cast<uint64_t>(t.base_addr_high) << 32);
        if (base == 0ULL) {
            fp.unknown = true;
            return fp;
        }
        if (ignore_dummy_va != 0ULL && base == ignore_dummy_va) {
            continue;
        }
        if (t.dim_0_size_stride_high != 0u || t.dim_1_size_stride_high != 0u ||
            t.dim_2_size_stride_high != 0u || t.dim_3_size_stride_high != 0u ||
            t.dim_4_size_stride_high != 0u) {
            fp.unknown = true;
            return fp;
        }
        const uint32_t last_dim = (t.tensor_config >> 16) & 0x7u;
        if (last_dim > 4u) {
            fp.unknown = true;
            return fp;
        }
        const uint64_t eb = tpc_dtype_bytes(t.tensor_config & 0xFu);
        if (eb == 0ULL) {
            fp.unknown = true;
            return fp;
        }
        const uint32_t sizes[5]   = {t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, t.dim_4_size};
        const uint32_t strides[5] = {t.dim_0_stride, t.dim_1_stride, t.dim_2_stride, t.dim_3_stride, t.dim_4_stride};
        uint64_t max_elem_off = 0ULL;
        for (uint32_t d = 0u; d < 5u; ++d) {
            if (sizes[d] == 0u) {
                fp.unknown = true;
                return fp;
            }
            if (sizes[d] > 1u) {
                uint64_t span = 0ULL;
                if (!checked_mul_u64(static_cast<uint64_t>(sizes[d] - 1u),
                                     static_cast<uint64_t>(strides[d]), span) ||
                    !checked_add_u64(max_elem_off, span, max_elem_off)) {
                    fp.unknown = true;
                    return fp;
                }
            }
        }
        uint64_t total_elems = 0ULL, total_bytes = 0ULL, hi = 0ULL;
        if (!checked_add_u64(max_elem_off, 1ULL, total_elems) ||
            !checked_mul_u64(total_elems, eb, total_bytes) ||
            !checked_add_u64(base, total_bytes, hi) || hi <= base) {
            fp.unknown = true;
            return fp;
        }
        const VaRange r{base, hi};
        append_range_dedup(fp.reads, r);
        if ((eff_write_mask & (1u << ti)) != 0u) {
            append_range_dedup(fp.writes, r);
        }
    }
    return fp;
}

// Gaudi 2 MME hardware descriptor section dword offsets: (reg_offset - 0x08) / 4,
// matching `engine/src/mme_cache.cpp` (`parse_mme_desc_text`).
inline constexpr uint32_t kMmeTensorADwordIdx    = (0x40u  - 0x08u) / 4u; // 14 (22 dwords)
inline constexpr uint32_t kMmeTensorBDwordIdx    = (0x98u  - 0x08u) / 4u; // 36 (22 dwords)
inline constexpr uint32_t kMmeTensorCoutDwordIdx = (0xF0u  - 0x08u) / 4u; // 58 (22 dwords)
inline constexpr uint32_t kMmeAguInDwordIdx      = (0x15Cu - 0x08u) / 4u; // 85 (5*2*5=50 dwords)
inline constexpr uint32_t kMmeAguOutDwordIdx     = (0x22Cu - 0x08u) / 4u; // 137 (2*2*5=20 dwords)

inline uint32_t mme_hdr_dtype_nibble(ge::MmeDType dt) noexcept {
    // Verified against all 89,734 Synapse 1.24.2 Gaudi 2 descriptors across Qwen4 & GLM-5.3 caches.
    // Unobserved dtypes return 0xFFFFFFFFu so `extract_mme_footprint` fails closed (`unknown=true`).
    switch (dt) {
        case ge::MmeDType::BF16:    return 9u;
        case ge::MmeDType::FP32:    return 10u;
        case ge::MmeDType::FP8_143: return 12u;
        default:                    return 0xFFFFFFFFu;
    }
}

// Verifies one 22-dword Gaudi 2 `MmeTensorDesc` (`validElements[5]`, `loopStride[5]`,
// `roiSize[4]`, `spatialStrides[4]`, `startOffset[4]`) is strictly dense for `(d0, d1, batch)`.
// Any strided row pitch, padded slice, negative/unaligned offset, unaligned stride, zero
// `roiSize`, or unpopulated all-zero descriptor returns false (fail-closed `unknown=true`).
inline bool mme_tensor_desc_is_verified_dense(
    const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& dw,
    uint32_t base_idx,
    uint32_t d0,
    uint32_t d1,
    uint32_t batch,
    uint64_t& out_elems) noexcept {
    if (base_idx + 22u > ge::kGaudi2MmeDescDwords || d0 == 0u || d1 == 0u || batch == 0u) {
        return false;
    }
    uint64_t e1 = 0ULL, e2 = 0ULL;
    const uint64_t e0 = static_cast<uint64_t>(d0);
    if (!checked_mul_u64(e0, static_cast<uint64_t>(d1), e1) ||
        !checked_mul_u64(e1, static_cast<uint64_t>(batch), e2) ||
        e2 == 0ULL || e2 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    const uint32_t ve[5] = {
        dw[base_idx + 0u], dw[base_idx + 1u], dw[base_idx + 2u],
        dw[base_idx + 3u], dw[base_idx + 4u],
    };
    if (ve[0] != static_cast<uint32_t>(e0) ||
        ve[1] != static_cast<uint32_t>(e1) ||
        ve[2] != static_cast<uint32_t>(e2) ||
        ve[3] != static_cast<uint32_t>(e2) ||
        ve[4] != static_cast<uint32_t>(e2)) {
        return false;
    }
    // roiSize[0..3] must be strictly positive.
    for (uint32_t d = 0u; d < 4u; ++d) {
        if (dw[base_idx + 10u + d] == 0u) return false;
    }
    // loopStride[0..4] (signed int32): non-negative, and for d>=1 aligned to ve[d-1].
    for (uint32_t d = 0u; d < 5u; ++d) {
        const int32_t ls = static_cast<int32_t>(dw[base_idx + 5u + d]);
        if (ls < 0) return false;
        if (d >= 1u && (static_cast<uint32_t>(ls) % ve[d - 1u]) != 0u) return false;
    }
    // spatialStrides[0..3] (signed int32): strictly positive multiples of ve[d].
    for (uint32_t d = 0u; d < 4u; ++d) {
        const int32_t ss = static_cast<int32_t>(dw[base_idx + 14u + d]);
        if (ss <= 0) return false;
        if ((static_cast<uint32_t>(ss) % ve[d]) != 0u) return false;
    }
    // startOffset[0..3] (signed int32): in [0, ve[d+1]) and aligned to ve[d].
    for (uint32_t d = 0u; d < 4u; ++d) {
        const int32_t so = static_cast<int32_t>(dw[base_idx + 18u + d]);
        if (so < 0) return false;
        const uint32_t sou = static_cast<uint32_t>(so);
        if (sou >= ve[d + 1u] || (sou % ve[d]) != 0u) return false;
    }
    out_elems = e2;
    return true;
}

inline bool mme_agu_dims_aligned(
    const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& dw,
    uint32_t agu_off,
    uint32_t tensor_base_idx) noexcept {
    for (uint32_t d = 1u; d < 5u; ++d) {
        const uint32_t denom = dw[tensor_base_idx + d - 1u];
        if (denom == 0u) return false;
        const int64_t coord = static_cast<int64_t>(static_cast<int32_t>(dw[agu_off + d]));
        if ((coord % static_cast<int64_t>(denom)) != 0) return false;
    }
    return true;
}

inline bool mme_desc_is_verified_dense(
    const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& dw,
    const ge::MmeShapeKey& k,
    uint64_t in_eb,
    uint64_t out_eb,
    uint64_t& bytes_a,
    uint64_t& bytes_b,
    uint64_t& bytes_c) noexcept {
    const uint32_t exp_in  = mme_hdr_dtype_nibble(k.dtype);
    const uint32_t exp_out = mme_hdr_dtype_nibble(k.out_dtype);
    if (exp_in == 0xFFFFFFFFu || exp_out == 0xFFFFFFFFu) return false;
    const uint32_t hdr0 = dw[ge::kGaudi2MmeHeaderLowDwordIdx];
    if (((hdr0 >> 24) & 0xFu) != exp_in || ((hdr0 >> 28) & 0xFu) != exp_out) {
        return false;
    }
    const uint32_t a_d0 = k.trans_a ? k.m : k.k;
    const uint32_t a_d1 = k.trans_a ? k.k : k.m;
    const uint32_t b_d0 = k.trans_b ? k.k : k.n;
    const uint32_t b_d1 = k.trans_b ? k.n : k.k;
    uint64_t ea = 0ULL, eb = 0ULL, ec = 0ULL;
    if (!mme_tensor_desc_is_verified_dense(dw, kMmeTensorADwordIdx,    a_d0, a_d1, k.batch, ea) ||
        !mme_tensor_desc_is_verified_dense(dw, kMmeTensorBDwordIdx,    b_d0, b_d1, k.batch, eb) ||
        !mme_tensor_desc_is_verified_dense(dw, kMmeTensorCoutDwordIdx, k.n,  k.m,  k.batch, ec)) {
        return false;
    }
    // Verify AGU master/slave roiBaseOffset[1..4] alignment so coordinates stay within validElements[4].
    for (uint32_t ai = 0u; ai < 2u; ++ai) {
        for (uint32_t sl = 0u; sl < 2u; ++sl) {
            if (!mme_agu_dims_aligned(dw, kMmeAguOutDwordIdx + ai * 10u + sl * 5u, kMmeTensorCoutDwordIdx)) {
                return false;
            }
        }
    }
    for (uint32_t ai = 0u; ai < 5u; ++ai) {
        for (uint32_t sl = 0u; sl < 2u; ++sl) {
            const uint32_t off = kMmeAguInDwordIdx + ai * 10u + sl * 5u;
            if (!mme_agu_dims_aligned(dw, off, kMmeTensorADwordIdx) &&
                !mme_agu_dims_aligned(dw, off, kMmeTensorBDwordIdx)) {
                return false;
            }
        }
    }
    return checked_mul_u64(ea, in_eb, bytes_a) && bytes_a > 0ULL &&
           checked_mul_u64(eb, in_eb, bytes_b) && bytes_b > 0ULL &&
           checked_mul_u64(ec, out_eb, bytes_c) && bytes_c > 0ULL;
}

inline bool mme_desc_is_rmw(const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& dw) noexcept {
    const uint32_t ud = dw[ge::kGaudi2MmeUserDataDwordIdx];
    return ((ud & 0x3Fu) == 0x0Du) || (((ud >> 10) & 0x3Fu) == 0x0Du);
}

inline OpMemFootprint extract_mme_footprint(const ge::MmeDescriptorTemplate& tmpl,
                                            uint64_t a, uint64_t b, uint64_t c,
                                            uint64_t cout1 = 0ULL) {
    OpMemFootprint fp{};
    const auto& k = tmpl.key;
    if (k.m == 0u || k.k == 0u || k.n == 0u || k.batch == 0u ||
        a == 0ULL || b == 0ULL || c == 0ULL) {
        fp.unknown = true;
        return fp;
    }
    // Reject non-standard swapped base-address patch indices (standard Gaudi 2: cout1=0, c=2, a=4, b=6).
    const bool std_idx = (tmpl.a_addr_lo_idx == 4u && tmpl.b_addr_lo_idx == 6u &&
                          tmpl.c_addr_lo_idx == 2u && tmpl.cout1_addr_lo_idx == 0u);
    const bool zero_idx = (tmpl.a_addr_lo_idx == 0u && tmpl.b_addr_lo_idx == 0u &&
                           tmpl.c_addr_lo_idx == 0u && tmpl.cout1_addr_lo_idx == 0u);
    if (!std_idx && !zero_idx) {
        fp.unknown = true;
        return fp;
    }
    const uint64_t in_eb  = mme_dtype_bytes(k.dtype);
    const uint64_t out_eb = mme_dtype_bytes(k.out_dtype);
    if (in_eb == 0ULL || out_eb == 0ULL) {
        fp.unknown = true;
        return fp;
    }

    auto union_span = [](bool& has, VaRange& dst, uint64_t base,
                         int64_t tmpl_delta, int64_t act_delta, uint64_t len) noexcept -> bool {
        uint64_t b1 = 0ULL, lo = 0ULL, hi = 0ULL;
        if (!checked_apply_delta_u64(base, tmpl_delta, b1) ||
            !checked_apply_delta_u64(b1, act_delta, lo) ||
            !checked_add_u64(lo, len, hi) || hi <= lo) {
            return false;
        }
        if (!has) {
            dst = VaRange{lo, hi};
            has = true;
        } else {
            if (lo < dst.lo) dst.lo = lo;
            if (hi > dst.hi) dst.hi = hi;
        }
        return true;
    };

    bool has_a = false, has_b = false, has_c = false, has_c1 = false;
    VaRange ra{}, rb{}, rc{}, rc1{};
    bool need_cout1 = (cout1 != 0ULL);
    bool is_rmw = false;

    auto visit_desc = [&](const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& dw,
                          int64_t da, int64_t db, int64_t dc, int64_t dc1) noexcept -> bool {
        uint64_t bytes_a = 0ULL, bytes_b = 0ULL, bytes_c = 0ULL;
        if (!mme_desc_is_verified_dense(dw, k, in_eb, out_eb, bytes_a, bytes_b, bytes_c)) {
            return false;
        }
        if ((dw[ge::kGaudi2MmeHeaderLowDwordIdx] & ge::kGaudi2MmeHeaderStoreEn1Mask) != 0u) {
            need_cout1 = true;
        }
        if (mme_desc_is_rmw(dw)) {
            is_rmw = true;
        }
        if (!union_span(has_a, ra, a, tmpl.delta_a, da, bytes_a) ||
            !union_span(has_b, rb, b, tmpl.delta_b, db, bytes_b) ||
            !union_span(has_c, rc, c, tmpl.delta_c, dc, bytes_c)) {
            return false;
        }
        if (cout1 != 0ULL) {
            if (!union_span(has_c1, rc1, cout1, tmpl.delta_cout1, dc1, bytes_c)) {
                return false;
            }
        }
        return true;
    };

    if (!tmpl.descs.empty()) {
        for (const auto& ed : tmpl.descs) {
            if (!visit_desc(ed.dwords, ed.delta_a, ed.delta_b, ed.delta_c, ed.delta_cout1)) {
                fp.unknown = true;
                return fp;
            }
        }
    } else {
        if (!visit_desc(tmpl.dwords, 0, 0, 0, 0)) {
            fp.unknown = true;
            return fp;
        }
    }
    if (!has_a || !has_b || !has_c || (need_cout1 && cout1 == 0ULL)) {
        fp.unknown = true;
        return fp;
    }

    append_range_dedup(fp.reads, ra);
    append_range_dedup(fp.reads, rb);
    append_range_dedup(fp.writes, rc);
    if (is_rmw) append_range_dedup(fp.reads, rc);
    if (cout1 != 0ULL) {
        append_range_dedup(fp.writes, rc1);
        if (is_rmw) append_range_dedup(fp.reads, rc1);
    }
    return fp;
}

inline void stamp_mme_b2b_footprint(ge::ChainOpSpec& op, const OpMemFootprint& fp) noexcept {
    op.mme_b2b_read_count = 0u;
    op.mme_b2b_write_count = 0u;
    op.mme_b2b_footprint_valid = false;
    if (op.engine_group != ge::kScalGroupMme || op.kind != ge::ChainOpKind::kNormal || fp.unknown ||
        fp.reads.empty() || fp.writes.empty() ||
        fp.reads.size() > op.mme_b2b_reads.size() || fp.writes.size() > op.mme_b2b_writes.size()) {
        return;
    }
    for (const auto& r : fp.reads) {
        if (r.lo == 0ULL || r.hi <= r.lo) return;
        op.mme_b2b_reads[op.mme_b2b_read_count++] = {r.lo, r.hi};
    }
    for (const auto& r : fp.writes) {
        if (r.lo == 0ULL || r.hi <= r.lo) return;
        op.mme_b2b_writes[op.mme_b2b_write_count++] = {r.lo, r.hi};
    }
    op.mme_b2b_footprint_valid = true;
}

inline ge::ChainBarrierMode combine_wait(ge::ChainBarrierMode cur, bool add_tpc, bool add_mme) noexcept {
    bool wt = (cur == ge::ChainBarrierMode::kWaitTpc || cur == ge::ChainBarrierMode::kWaitAll) || add_tpc;
    bool wm = (cur == ge::ChainBarrierMode::kWaitMme || cur == ge::ChainBarrierMode::kWaitAll) || add_mme;
    if (wt && wm) return ge::ChainBarrierMode::kWaitAll;
    if (wt) return ge::ChainBarrierMode::kWaitTpc;
    if (wm) return ge::ChainBarrierMode::kWaitMme;
    return ge::ChainBarrierMode::kNone;
}

inline uint32_t mme_engine_mask_of(const ge::ChainOpSpec& op, uint32_t n_mme) noexcept {
    if (!op.mme_tmpl || n_mme == 0u) return 0u;
    uint32_t mask = 0u;
    if (!op.mme_tmpl->descs.empty()) {
        for (const auto& ed : op.mme_tmpl->descs) {
            if (ed.engine_id < n_mme) mask |= (1u << ed.engine_id);
        }
    } else {
        mask = (1u << n_mme) - 1u;
    }
    return mask;
}

inline uint32_t popcount_u32(uint32_t x) noexcept {
    uint32_t c = 0u;
    while (x != 0u) { x &= (x - 1u); ++c; }
    return c;
}

struct CompiledOpTrace {
    bool     is_mme        = false;
    uint32_t eng_mask      = 0u; // local engine bits: [0..n_tpc-1] or [0..n_mme-1]
    uint32_t active_engs   = 0u;
    bool     do_signal     = false;
    uint32_t sig_slot      = 0u;
    uint16_t sig_begin     = 0u;
    uint16_t sig_end       = 0u;
    uint32_t wait_slot_mask = 0u; // bit sl set if any engine emitted MON_ARM on slot sl
    struct MonWait {
        uint32_t slot       = 0u;
        uint16_t target_sod = 0u;
        uint32_t global_eng = 0u;
        size_t   op_idx     = 0u;
    };
    std::vector<MonWait> waits;
};

// Mirrors `DirectScalCard::prepare_chain` SOB/engine assignment verbatim (legacy + Wave 23 24-SOB explicit mode).
inline bool trace_prepare_chain_semantics(const std::vector<ge::ChainOpSpec>& ops,
                                          uint32_t n_tpc,
                                          uint32_t n_mme,
                                          bool rotate_single_box_tpc,
                                          bool in_chain_sob_reset,
                                          std::vector<CompiledOpTrace>& out_trace,
                                          std::array<uint16_t, kTotalSobSlots>& out_final_sob,
                                          uint32_t& out_tpc_cnt,
                                          uint32_t& out_mme_cnt,
                                          VerifyResult* err_out = nullptr) {
    out_trace.clear();
    out_trace.resize(ops.size());
    out_final_sob.fill(0u);
    out_tpc_cnt = 0u;
    out_mme_cnt = 0u;
    if (n_tpc == 0u || n_tpc > kMaxVerifyTpc || n_mme == 0u || n_mme > kMaxVerifyMme) {
        if (err_out) {
            err_out->ok = false;
            err_out->kind = VerifyFailKind::kInvalidConfig;
            err_out->reason = "Invalid n_tpc/n_mme for verifier";
        }
        return false;
    }

    size_t last_tpc_idx = ops.size();
    size_t last_mme_idx = ops.size();
    for (size_t oi = 0u; oi < ops.size(); ++oi) {
        if (ops[oi].engine_group == ge::kScalGroupTpc) {
            last_tpc_idx = oi;
            ++out_tpc_cnt;
        } else if (ops[oi].engine_group == ge::kScalGroupMme) {
            last_mme_idx = oi;
            ++out_mme_cnt;
        } else {
            if (err_out) {
                err_out->ok = false;
                err_out->kind = VerifyFailKind::kInvalidConfig;
                err_out->op_a = oi;
                err_out->reason = "Unsupported engine_group";
            }
            return false;
        }
    }

    std::array<std::array<uint16_t, kTotalSobSlots>, kMaxVerifyEngines> waited{};
    for (auto& a : waited) a.fill(0u);
    std::array<uint16_t, kTotalSobSlots> sob_counts{};
    std::array<uint16_t, kTotalSobSlots> group_entry_sob{};
    uint32_t cur_tpc_slot = 0u;
    uint32_t cur_mme_slot = kNumTpcSobSlots;
    uint32_t tpc_group_cursor = 0u;

    for (size_t oi = 0u; oi < ops.size(); ++oi) {
        const auto& op = ops[oi];
        auto& tr = out_trace[oi];
        const bool explicit_same_grp = (op.flags & ge::kChainOpSameGroupAsPrev) != 0u;
        const bool explicit_sobs     = (op.flags & ge::kChainOpExplicitSobSlots) != 0u;
        if (explicit_sobs && ((op.wait_sob_mask & ~kAllSobMask) != 0u)) {
            if (err_out) {
                err_out->ok = false;
                err_out->kind = VerifyFailKind::kInvalidConfig;
                err_out->op_a = oi;
                err_out->reason = "Invalid wait_sob_mask (bits >= 24 set)";
            }
            return false;
        }
        if (!explicit_same_grp) {
            group_entry_sob = sob_counts;
        }
        const bool any_prior_sob =
            std::any_of(sob_counts.begin(), sob_counts.end(), [](uint16_t v) { return v > 0u; });

        if (op.engine_group == ge::kScalGroupTpc) {
            tr.is_mme = false;
            if (explicit_sobs && static_cast<uint32_t>(op.signal_sob_slot) >= kNumTpcSobSlots) {
                if (err_out) {
                    err_out->ok = false;
                    err_out->kind = VerifyFailKind::kInvalidConfig;
                    err_out->op_a = oi;
                    err_out->reason = "Explicit TPC signal_sob_slot out of range";
                }
                return false;
            }
            const auto assign = ge::assign_chain_tpc_engines(
                op, n_tpc, rotate_single_box_tpc, tpc_group_cursor);
            if (assign.out_of_range) {
                if (err_out) {
                    err_out->ok = false;
                    err_out->kind = VerifyFailKind::kInvalidConfig;
                    err_out->op_a = oi;
                    err_out->reason = "Explicit tpc_start_engine out of range for n_tpc";
                }
                return false;
            }
            tr.eng_mask    = assign.engine_mask;
            tr.active_engs = assign.active_engines;

            const std::array<uint16_t, kTotalSobSlots>& target = explicit_same_grp ? group_entry_sob : sob_counts;
            const bool wt = (op.wait_before == ge::ChainBarrierMode::kWaitTpc ||
                             op.wait_before == ge::ChainBarrierMode::kWaitAll);
            const bool wm = (op.wait_before == ge::ChainBarrierMode::kWaitMme ||
                             op.wait_before == ge::ChainBarrierMode::kWaitAll);
            const uint32_t wait_mask = explicit_sobs
                                           ? op.wait_sob_mask
                                           : ((wt ? kAllTpcSobMask : 0u) | (wm ? kAllMmeSobMask : 0u));

            bool any_will_wait = false;
            for (uint32_t t = 0u; t < n_tpc; ++t) {
                if ((tr.eng_mask & (1u << t)) == 0u) continue;
                for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
                    if (((wait_mask & (1u << sl)) != 0u) && target[sl] > waited[t][sl]) {
                        any_will_wait = true;
                        tr.waits.push_back(CompiledOpTrace::MonWait{sl, target[sl], t, oi});
                        tr.wait_slot_mask |= (1u << sl);
                        waited[t][sl] = target[sl];
                    }
                }
            }
            tr.do_signal = (op.signal_after ||
                            (in_chain_sob_reset && any_will_wait) ||
                            (in_chain_sob_reset && oi == last_tpc_idx && any_prior_sob)) &&
                           (tr.active_engs > 0u);
            if (tr.do_signal) {
                uint32_t sig_slot = cur_tpc_slot;
                if (explicit_sobs) {
                    sig_slot = static_cast<uint32_t>(op.signal_sob_slot);
                    if (static_cast<uint32_t>(sob_counts[sig_slot]) + tr.active_engs > kHwMaxSobCount) {
                        if (err_out) {
                            err_out->ok = false;
                            err_out->kind = VerifyFailKind::kSobOverflow;
                            err_out->op_a = oi;
                            err_out->slot = sig_slot;
                            err_out->reason = "Explicit TPC SOB slot capacity exceeded";
                        }
                        return false;
                    }
                } else if (static_cast<uint32_t>(sob_counts[cur_tpc_slot]) + tr.active_engs > kHwMaxSobCount) {
                    if (cur_tpc_slot + 1u >= kNumTpcSobSlots) {
                        if (err_out) {
                            err_out->ok = false;
                            err_out->kind = VerifyFailKind::kSobOverflow;
                            err_out->op_a = oi;
                            err_out->slot = cur_tpc_slot;
                            err_out->reason = "TPC 16-SOB capacity exceeded";
                        }
                        return false;
                    }
                    ++cur_tpc_slot;
                    sig_slot = cur_tpc_slot;
                }
                tr.sig_slot  = sig_slot;
                tr.sig_begin = sob_counts[sig_slot];
                sob_counts[sig_slot] = static_cast<uint16_t>(sob_counts[sig_slot] + tr.active_engs);
                tr.sig_end   = sob_counts[sig_slot];
            }
        } else {
            tr.is_mme = true;
            if (explicit_sobs && static_cast<uint32_t>(op.signal_sob_slot) >= kNumMmeSobSlots) {
                if (err_out) {
                    err_out->ok = false;
                    err_out->kind = VerifyFailKind::kInvalidConfig;
                    err_out->op_a = oi;
                    err_out->reason = "Explicit MME signal_sob_slot out of range";
                }
                return false;
            }
            if (!explicit_same_grp) {
                tpc_group_cursor = 0u;
            }
            tr.eng_mask    = mme_engine_mask_of(op, n_mme);
            tr.active_engs = popcount_u32(tr.eng_mask);
            const std::array<uint16_t, kTotalSobSlots>& target = explicit_same_grp ? group_entry_sob : sob_counts;
            const bool wt = (op.wait_before == ge::ChainBarrierMode::kWaitTpc ||
                             op.wait_before == ge::ChainBarrierMode::kWaitAll);
            const bool wm = (op.wait_before == ge::ChainBarrierMode::kWaitMme ||
                             op.wait_before == ge::ChainBarrierMode::kWaitAll);
            const uint32_t wait_mask = explicit_sobs
                                           ? op.wait_sob_mask
                                           : ((wt ? kAllTpcSobMask : 0u) | (wm ? kAllMmeSobMask : 0u));
            bool any_will_wait = false;
            for (uint32_t e = 0u; e < n_mme; ++e) {
                if ((tr.eng_mask & (1u << e)) == 0u) continue;
                const uint32_t ge_id = kMaxVerifyTpc + e;
                for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
                    if (((wait_mask & (1u << sl)) != 0u) && target[sl] > waited[ge_id][sl]) {
                        any_will_wait = true;
                        tr.waits.push_back(CompiledOpTrace::MonWait{sl, target[sl], ge_id, oi});
                        tr.wait_slot_mask |= (1u << sl);
                        waited[ge_id][sl] = target[sl];
                    }
                }
            }
            tr.do_signal = (op.signal_after ||
                            (in_chain_sob_reset && any_will_wait) ||
                            (in_chain_sob_reset && oi == last_mme_idx && any_prior_sob)) &&
                           (tr.active_engs > 0u);
            if (tr.do_signal) {
                uint32_t sig_slot = cur_mme_slot;
                if (explicit_sobs) {
                    sig_slot = kNumTpcSobSlots + static_cast<uint32_t>(op.signal_sob_slot);
                    if (static_cast<uint32_t>(sob_counts[sig_slot]) + tr.active_engs > kHwMaxSobCount) {
                        if (err_out) {
                            err_out->ok = false;
                            err_out->kind = VerifyFailKind::kSobOverflow;
                            err_out->op_a = oi;
                            err_out->slot = sig_slot;
                            err_out->reason = "Explicit MME SOB slot capacity exceeded";
                        }
                        return false;
                    }
                } else if (static_cast<uint32_t>(sob_counts[cur_mme_slot]) + tr.active_engs > kHwMaxSobCount) {
                    if (cur_mme_slot + 1u >= kTotalSobSlots) {
                        if (err_out) {
                            err_out->ok = false;
                            err_out->kind = VerifyFailKind::kSobOverflow;
                            err_out->op_a = oi;
                            err_out->slot = cur_mme_slot;
                            err_out->reason = "MME 8-SOB capacity exceeded";
                        }
                        return false;
                    }
                    ++cur_mme_slot;
                    sig_slot = cur_mme_slot;
                }
                tr.sig_slot  = sig_slot;
                tr.sig_begin = sob_counts[sig_slot];
                sob_counts[sig_slot] = static_cast<uint16_t>(sob_counts[sig_slot] + tr.active_engs);
                tr.sig_end   = sob_counts[sig_slot];
            }
        }
    }
    out_final_sob = sob_counts;
    return true;
}

// Structural walk of engine `eng_id`'s Static ECB list and QMAN packet payload inside `img`,
// collecting byte offsets of every `QmanPacketMsgLong` targeting a Gaudi 2 SM `MON_ARM`
// register (`offset in [0x0E000, 0x10000)`) immediately followed by `CP_FENCE3(id=3,1,1)`.
inline bool collect_mme_mon_arm_offsets(const std::vector<uint8_t>& img,
                                        uint32_t eng_id,
                                        uint16_t stat_chunks,
                                        uint16_t eng_off_chunks,
                                        std::vector<size_t>& out_offsets) {
    out_offsets.clear();
    const size_t ecb_base =
        (static_cast<size_t>(stat_chunks) + static_cast<size_t>(eng_id) * eng_off_chunks) *
        ge::kEcbChunkBytes;
    const size_t ecb_span = static_cast<size_t>(eng_off_chunks) * ge::kEcbChunkBytes;
    if (eng_off_chunks == 0u || ecb_base + ecb_span > img.size()) return false;

    uint32_t hdr_dw = 0u;
    std::memcpy(&hdr_dw, img.data() + ecb_base, sizeof(hdr_dw));
    ge::EngCmdListSize lsz{};
    std::memcpy(&lsz, &hdr_dw, sizeof(lsz));
    if (lsz.cmd_type != ge::kEcbListSize || lsz.list_size < 4u || lsz.list_size > ecb_span) {
        return false;
    }

    std::vector<std::pair<size_t, size_t>> slices;
    size_t pos = 4u;
    while (pos < lsz.list_size) {
        uint32_t w = 0u;
        std::memcpy(&w, img.data() + ecb_base + pos, sizeof(w));
        const uint32_t ctype = w & 0xFu;
        if (ctype == ge::kEcbStaticDescV2) {
            if (pos + sizeof(ge::EngCmdStaticDescV2) > lsz.list_size) return false;
            ge::EngCmdStaticDescV2 sd{};
            std::memcpy(&sd, img.data() + ecb_base + pos, sizeof(sd));
            if (static_cast<size_t>(sd.addr_offset) + sd.size > img.size()) return false;
            slices.emplace_back(static_cast<size_t>(sd.addr_offset), static_cast<size_t>(sd.size));
            pos += sizeof(ge::EngCmdStaticDescV2);
        } else if (ctype == ge::kEcbNop) {
            ge::EngCmdNop np{};
            std::memcpy(&np, &w, sizeof(np));
            const size_t step = 4u + static_cast<size_t>(np.padding) * 4u;
            if (pos + step > lsz.list_size) return false;
            pos += step;
        } else {
            return false;
        }
    }

    for (const auto& sl : slices) {
        size_t p = sl.first;
        const size_t end = sl.first + sl.second;
        while (p < end) {
            if (p + 8u > end) return false;
            uint32_t ctl = 0u;
            std::memcpy(&ctl, img.data() + p + 4u, sizeof(ctl));
            const uint32_t op = (ctl >> 24) & 0x1Fu;
            if (op == ge::kQmanWreg32 || op == ge::kQmanNop || op == ge::kQmanFence) {
                p += 8u;
            } else if (op == ge::kQmanWregBulk) {
                uint32_t lo = 0u;
                std::memcpy(&lo, img.data() + p, sizeof(lo));
                const size_t nqw = lo & 0xFFFFu;
                const size_t sz = 8u + nqw * 8u;
                if (p + sz > end) return false;
                p += sz;
            } else if (op == ge::kQmanMsgLong) {
                if (p + sizeof(ge::QmanPacketMsgLong) > end) return false;
                ge::QmanPacketMsgLong ml{};
                std::memcpy(&ml, img.data() + p, sizeof(ml));
                const uint64_t sm_off = ml.addr & 0x1FFFFULL;
                const bool is_mon_arm = (sm_off >= 0x0E000ULL && sm_off < 0x10000ULL);
                if (is_mon_arm && p + 24u <= end) {
                    ge::QmanPacketFence fn{};
                    std::memcpy(&fn, img.data() + p + 16u, sizeof(fn));
                    if (fn.opcode == ge::kQmanFence && fn.id == 3u &&
                        fn.target_val == 1u && fn.dec_val == 1u) {
                        out_offsets.push_back(p);
                    }
                }
                p += sizeof(ge::QmanPacketMsgLong);
            } else {
                return false;
            }
        }
    }
    return true;
}

// Fail-closed in-place patch of verified `MON_ARM` targets inside `ch.mme_exec_dev_va`.
// Returns number of modified waits (0 if verification fails or nothing needed patching).
inline uint32_t apply_mme_epoch_patches(ge::DirectScalCard& card,
                                        const ge::PreparedChain& ch,
                                        const std::array<std::vector<ExpectedMonArm>, 2>& exp,
                                        const std::array<uint16_t, kTotalSobSlots>& slot_counts) {
    if (!ch.has_mme() || ch.mme_image_bytes == 0u) return 0u;
    uint32_t want_patch = 0u;
    for (uint32_t e = 0u; e < 2u; ++e) {
        for (const auto& em : exp[e]) {
            if (em.new_sod < em.old_sod) ++want_patch;
        }
    }
    if (want_patch == 0u) return 0u;

    std::array<uint16_t, kTotalSobSlots> slot_sob{};
    std::array<bool, kTotalSobSlots> slot_valid{};
    size_t ui = 0u;
    for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
        if (slot_counts[sl] > 0u) {
            if (ui >= ch.used_sobs.size()) return 0u;
            slot_sob[sl] = ch.used_sobs[ui++];
            slot_valid[sl] = true;
        }
    }
    if (ui != ch.used_sobs.size()) return 0u;

    std::vector<uint8_t> img(ch.mme_image_bytes, 0u);
    const bool use_scratch = (card.scratch_host_ptr() != nullptr &&
                              card.scratch_dev_va() != 0ULL &&
                              ch.mme_image_bytes <= card.scratch_bytes());
    uint64_t host_va = 0ULL;
    if (use_scratch) {
        host_va = card.scratch_dev_va();
    } else {
        host_va = card.map_host(img.data(), img.size(), nullptr);
        if (host_va == 0ULL) return 0u;
    }
    auto cleanup_map = [&]() {
        if (!use_scratch && host_va != 0ULL) {
            card.unmap_host(host_va);
            host_va = 0ULL;
        }
    };

    if (!card.memcpy_d2h(host_va, ch.mme_exec_dev_va, img.size(), nullptr, nullptr)) {
        cleanup_map();
        return 0u;
    }
    if (use_scratch) {
        std::memcpy(img.data(), card.scratch_host_ptr(), img.size());
    }

    std::array<std::vector<size_t>, 2> offs;
    for (uint32_t e = 0u; e < 2u; ++e) {
        if (!collect_mme_mon_arm_offsets(img, e, ch.mme_stat_chunks, ch.mme_eng_off_chunks, offs[e])) {
            cleanup_map();
            return 0u;
        }
        if (offs[e].size() != exp[e].size()) {
            cleanup_map();
            return 0u;
        }
        for (size_t i = 0u; i < exp[e].size(); ++i) {
            const auto& em = exp[e][i];
            if (em.slot >= kTotalSobSlots || !slot_valid[em.slot]) {
                cleanup_map();
                return 0u;
            }
            uint32_t cur_val = 0u;
            std::memcpy(&cur_val, img.data() + offs[e][i], sizeof(cur_val));
            const uint32_t exp_val = ge::make_g2_mon_arm(slot_sob[em.slot], em.old_sod, false);
            if (cur_val != exp_val) {
                cleanup_map();
                return 0u;
            }
        }
    }

    uint32_t patched = 0u;
    for (uint32_t e = 0u; e < 2u; ++e) {
        for (size_t i = 0u; i < exp[e].size(); ++i) {
            const auto& em = exp[e][i];
            if (em.new_sod < em.old_sod) {
                const uint32_t new_val = ge::make_g2_mon_arm(slot_sob[em.slot], em.new_sod, false);
                std::memcpy(img.data() + offs[e][i], &new_val, sizeof(new_val));
                ++patched;
            }
        }
    }
    if (use_scratch) {
        std::memcpy(card.scratch_host_ptr(), img.data(), img.size());
    }
    if (!card.memcpy_h2d(ch.mme_exec_dev_va, host_va, img.size(), nullptr, nullptr)) {
        cleanup_map();
        return 0u;
    }
    cleanup_map();
    return patched;
}

} // namespace detail

// Exact 26-engine vector-clock happens-before + Gaudi 2 shared-SOB non-spoofing +
// internal S5 P1-1 tail-reset verifier.
// Soundness theorem: because every `MON_ARM(slot, S)` targets `Before(slot, S)` consisting
// strictly of ops with index < waiter, program order is a strict topological order (deadlock-free).
// By strong induction on the chronologically earliest premature `MON_ARM` firing in any
// out-of-order execution, the greatest fixed point where every trusted `MON_ARM(slot, S)` has
// all first signaling events on every engine in `After(slot, S)` dominated by `Before(slot, S)`
// is strictly sound: no trusted `MON_ARM` can ever be spoofed by early `+1` SOB increments!
inline VerifyResult verify_chain_schedule(const std::vector<ge::ChainOpSpec>& ops,
                                          const std::vector<OpMemFootprint>& footprints,
                                          const std::vector<uint32_t>& bar_of_op,
                                          uint32_t n_tpc = 24u,
                                          uint32_t n_mme = 2u,
                                          bool rotate_single_box_tpc = true,
                                          bool in_chain_sob_reset = true,
                                          bool reject_any_spoofable_mon = true) {
    VerifyResult res{};
    if (ops.size() != footprints.size() || ops.size() != bar_of_op.size()) {
        res.ok = false;
        res.kind = VerifyFailKind::kInvalidConfig;
        res.reason = "ops/footprints/bar_of_op length mismatch";
        return res;
    }

    std::vector<detail::CompiledOpTrace> tr;
    uint32_t tpc_cnt = 0u, mme_cnt = 0u;
    if (!detail::trace_prepare_chain_semantics(
            ops, n_tpc, n_mme, rotate_single_box_tpc, in_chain_sob_reset,
            tr, res.final_sob, tpc_cnt, mme_cnt, &res)) {
        return res;
    }

    const size_t N = ops.size();
    using VecClk = std::array<int32_t, kMaxVerifyEngines>;
    VecClk neg1{};
    neg1.fill(-1);

    // Collect signaling ops per SOB slot sorted by `sig_end`.
    std::array<std::vector<size_t>, kTotalSobSlots> slot_sig_ops;
    for (size_t oi = 0u; oi < N; ++oi) {
        if (tr[oi].wait_slot_mask != 0u) {
            ++res.op_waits;
            res.mon_arm_slots += detail::popcount_u32(tr[oi].wait_slot_mask);
        }
        res.eng_mon_arms += static_cast<uint32_t>(tr[oi].waits.size());
        if (tr[oi].do_signal) {
            ++res.signal_ops;
            slot_sig_ops[tr[oi].sig_slot].push_back(oi);
        }
    }

    // Deduplicate distinct `(slot, target_sod)` barrier targets for fast O(unique_targets) checking.
    struct TargetInfo {
        uint32_t slot       = 0u;
        uint16_t target_sod = 0u;
        size_t   first_waiter = 0u;
        size_t   before_count = 0u; // prefix length inside `slot_sig_ops[slot]` with `sig_end <= target_sod`
        VecClk   max_before{};      // max op index per engine inside `Before`
        // First signaling op in `After` on each engine (`-1` if none on that engine).
        std::array<int32_t, kMaxVerifyEngines> first_after{};
        bool     trusted    = true;
        size_t   spoof_op   = 0u;
    };
    std::vector<TargetInfo> targets;
    std::unordered_map<uint32_t, size_t> target_map;
    std::vector<std::vector<std::pair<uint32_t, size_t>>> op_eng_targets(N); // (global_eng, target_idx)

    for (size_t oi = 0u; oi < N; ++oi) {
        for (const auto& mw : tr[oi].waits) {
            const uint32_t key = (mw.slot << 16) | static_cast<uint32_t>(mw.target_sod);
            auto it = target_map.find(key);
            size_t tidx = 0u;
            if (it == target_map.end()) {
                tidx = targets.size();
                target_map.emplace(key, tidx);
                TargetInfo ti{};
                ti.slot = mw.slot;
                ti.target_sod = mw.target_sod;
                ti.first_waiter = oi;
                ti.max_before = neg1;
                ti.first_after.fill(-1);
                const auto& sops = slot_sig_ops[mw.slot];
                size_t k = 0u;
                while (k < sops.size() && tr[sops[k]].sig_end <= mw.target_sod) {
                    const size_t p = sops[k];
                    const uint32_t base_e = tr[p].is_mme ? kMaxVerifyTpc : 0u;
                    const uint32_t lim_e  = tr[p].is_mme ? n_mme : n_tpc;
                    for (uint32_t le = 0u; le < lim_e; ++le) {
                        if ((tr[p].eng_mask & (1u << le)) != 0u) {
                            ti.max_before[base_e + le] = static_cast<int32_t>(p);
                        }
                    }
                    ++k;
                }
                ti.before_count = k;
                // Record exact first signaling op in `After` for every hardware engine.
                for (size_t j = k; j < sops.size(); ++j) {
                    const size_t q = sops[j];
                    const uint32_t base_e = tr[q].is_mme ? kMaxVerifyTpc : 0u;
                    const uint32_t lim_e  = tr[q].is_mme ? n_mme : n_tpc;
                    for (uint32_t le = 0u; le < lim_e; ++le) {
                        if ((tr[q].eng_mask & (1u << le)) != 0u) {
                            if (ti.first_after[base_e + le] < 0) {
                                ti.first_after[base_e + le] = static_cast<int32_t>(q);
                            }
                        }
                    }
                }
                targets.push_back(ti);
            } else {
                tidx = it->second;
            }
            op_eng_targets[oi].emplace_back(mw.global_eng, tidx);
        }
    }

    auto vc_merge = [](VecClk& dst, const VecClk& src) noexcept {
        for (uint32_t e = 0u; e < kMaxVerifyEngines; ++e) {
            if (src[e] > dst[e]) dst[e] = src[e];
        }
    };
    auto vc_dominates = [](const VecClk& a, const VecClk& b) noexcept -> bool {
        for (uint32_t e = 0u; e < kMaxVerifyEngines; ++e) {
            if (a[e] < b[e]) return false;
        }
        return true;
    };

    // Compact per-(op, active_eng) vector clocks.
    std::vector<std::array<int32_t, kMaxVerifyEngines>> op_vc_slot(N);
    size_t total_events = 0u;
    for (size_t oi = 0u; oi < N; ++oi) {
        op_vc_slot[oi].fill(-1);
        const uint32_t base_e = tr[oi].is_mme ? kMaxVerifyTpc : 0u;
        const uint32_t lim_e  = tr[oi].is_mme ? n_mme : n_tpc;
        for (uint32_t le = 0u; le < lim_e; ++le) {
            if ((tr[oi].eng_mask & (1u << le)) != 0u) {
                op_vc_slot[oi][base_e + le] = static_cast<int32_t>(total_events++);
            }
        }
    }
    std::vector<VecClk> vc_start(total_events, neg1);
    std::vector<VecClk> vc_end(total_events, neg1);
    std::array<VecClk, kMaxVerifyEngines> eng_fifo;

    // Greatest-fixed-point non-spoofing propagation (terminates in <= targets.size() + 1 rounds).
    std::array<std::vector<VecClk>, kTotalSobSlots> slot_prefix_vc;
    for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
        slot_prefix_vc[sl].resize(slot_sig_ops[sl].size() + 1u, neg1);
    }

    for (;;) {
        for (auto& c : eng_fifo) c = neg1;
        for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) slot_prefix_vc[sl][0] = neg1;
        std::array<size_t, kTotalSobSlots> slot_pos{};

        for (size_t oi = 0u; oi < N; ++oi) {
            const uint32_t base_e = tr[oi].is_mme ? kMaxVerifyTpc : 0u;
            const uint32_t lim_e  = tr[oi].is_mme ? n_mme : n_tpc;
            for (uint32_t le = 0u; le < lim_e; ++le) {
                if ((tr[oi].eng_mask & (1u << le)) == 0u) continue;
                const uint32_t ge_id = base_e + le;
                const size_t ev = static_cast<size_t>(op_vc_slot[oi][ge_id]);
                VecClk cur = eng_fifo[ge_id];
                for (const auto& wt : op_eng_targets[oi]) {
                    if (wt.first != ge_id) continue;
                    const auto& ti = targets[wt.second];
                    if (ti.trusted) {
                        // All ops in `Before(slot, target_sod)` have index < oi, so `slot_prefix_vc`
                        // up to `ti.before_count` is already populated on this single forward sweep!
                        vc_merge(cur, slot_prefix_vc[ti.slot][ti.before_count]);
                    }
                }
                vc_start[ev] = cur;
                cur[ge_id] = static_cast<int32_t>(oi);
                vc_end[ev] = cur;
                eng_fifo[ge_id] = cur;
            }
            if (tr[oi].do_signal) {
                const uint32_t sl = tr[oi].sig_slot;
                const size_t idx = slot_pos[sl];
                VecClk acc = slot_prefix_vc[sl][idx];
                for (uint32_t le = 0u; le < lim_e; ++le) {
                    if ((tr[oi].eng_mask & (1u << le)) == 0u) continue;
                    const size_t ev = static_cast<size_t>(op_vc_slot[oi][base_e + le]);
                    vc_merge(acc, vc_end[ev]);
                }
                slot_prefix_vc[sl][idx + 1u] = acc;
                slot_pos[sl] = idx + 1u;
            }
        }

        bool dropped_any = false;
        for (auto& ti : targets) {
            if (!ti.trusted) continue;
            // Verify target_sod hits an exact prefix sum (`sig_end == target_sod`).
            if (ti.before_count == 0u ||
                tr[slot_sig_ops[ti.slot][ti.before_count - 1u]].sig_end != ti.target_sod) {
                ti.trusted = false;
                ti.spoof_op = ti.first_waiter;
                dropped_any = true;
                continue;
            }
            for (uint32_t e = 0u; e < kMaxVerifyEngines; ++e) {
                const int32_t q = ti.first_after[e];
                if (q < 0) continue;
                const size_t qev = static_cast<size_t>(op_vc_slot[static_cast<size_t>(q)][e]);
                if (!vc_dominates(vc_start[qev], ti.max_before)) {
                    ti.trusted = false;
                    ti.spoof_op = static_cast<size_t>(q);
                    dropped_any = true;
                    break;
                }
            }
        }
        if (!dropped_any) break;
    }

    if (reject_any_spoofable_mon) {
        for (const auto& ti : targets) {
            if (!ti.trusted) {
                res.ok = false;
                res.kind = VerifyFailKind::kSobSpoof;
                res.op_a = ti.first_waiter;
                res.op_b = ti.spoof_op;
                res.slot = ti.slot;
                res.reason = "MON_ARM(slot=" + std::to_string(ti.slot) +
                             ", sod=" + std::to_string(ti.target_sod) +
                             ") on op " + std::to_string(ti.first_waiter) +
                             " spoofable by op " + std::to_string(ti.spoof_op);
                return res;
            }
        }
    }

    // Check every cross-barrier RAW/WAR/WAW hazard (same-barrier pairs are concurrent by caller contract).
    for (size_t c = 0u; c < N; ++c) {
        const uint32_t c_base = tr[c].is_mme ? kMaxVerifyTpc : 0u;
        const uint32_t c_lim  = tr[c].is_mme ? n_mme : n_tpc;
        for (size_t p = 0u; p < c; ++p) {
            if (bar_of_op[p] == bar_of_op[c]) continue;
            if (!detail::footprints_conflict(footprints[p], footprints[c])) continue;
            const uint32_t p_base = tr[p].is_mme ? kMaxVerifyTpc : 0u;
            const uint32_t p_lim  = tr[p].is_mme ? n_mme : n_tpc;
            const bool same_tpc_part =
                !tr[p].is_mme && !tr[c].is_mme &&
                (tr[c].eng_mask == tr[p].eng_mask) &&
                ((ops[c].flags & ge::kChainOpSameTpcPartition) != 0u);
            for (uint32_t lc = 0u; lc < c_lim; ++lc) {
                if ((tr[c].eng_mask & (1u << lc)) == 0u) continue;
                const size_t cev = static_cast<size_t>(op_vc_slot[c][c_base + lc]);
                const VecClk& cv = vc_start[cev];
                for (uint32_t lp = 0u; lp < p_lim; ++lp) {
                    if ((tr[p].eng_mask & (1u << lp)) == 0u) continue;
                    if (same_tpc_part && lp != lc) continue;
                    if (cv[p_base + lp] < static_cast<int32_t>(p)) {
                        res.ok = false;
                        res.kind = VerifyFailKind::kDataHazard;
                        res.op_a = p;
                        res.op_b = c;
                        res.reason = "Unordered hazard op " + std::to_string(p) +
                                     " (bar " + std::to_string(bar_of_op[p]) + ") -> op " +
                                     std::to_string(c) + " (bar " + std::to_string(bar_of_op[c]) + ")";
                        return res;
                    }
                }
            }
        }
    }

    // internal S5 P1-1 tail SOB reset safety: every engine executing ANY MON_ARM must happen-before reset.
    const bool any_sob_used =
        std::any_of(res.final_sob.begin(), res.final_sob.end(), [](uint16_t v) { return v > 0u; });
    if (in_chain_sob_reset && any_sob_used) {
        const uint32_t reset_eng = (mme_cnt > 0u) ? kMaxVerifyTpc : 0u;
        VecClk tail_vc = eng_fifo[reset_eng];
        for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
            if (res.final_sob[sl] > 0u) {
                vc_merge(tail_vc, slot_prefix_vc[sl][slot_sig_ops[sl].size()]);
            }
        }
        for (size_t oi = 0u; oi < N; ++oi) {
            for (const auto& mw : tr[oi].waits) {
                if (tail_vc[mw.global_eng] < static_cast<int32_t>(oi)) {
                    res.ok = false;
                    res.kind = VerifyFailKind::kTailResetRace;
                    res.op_a = oi;
                    res.slot = mw.slot;
                    res.reason = "Tail SOB reset can race MON_ARM of op " + std::to_string(oi);
                    return res;
                }
            }
        }
    }

    // Count verified concurrent MME||TPC pairs (neither op's engines happen-before the other).
    auto op_hb = [&](size_t a, size_t b) noexcept -> bool {
        const uint32_t a_base = tr[a].is_mme ? kMaxVerifyTpc : 0u;
        const uint32_t a_lim  = tr[a].is_mme ? n_mme : n_tpc;
        const uint32_t b_base = tr[b].is_mme ? kMaxVerifyTpc : 0u;
        const uint32_t b_lim  = tr[b].is_mme ? n_mme : n_tpc;
        for (uint32_t lb = 0u; lb < b_lim; ++lb) {
            if ((tr[b].eng_mask & (1u << lb)) == 0u) continue;
            const VecClk& bv = vc_start[static_cast<size_t>(op_vc_slot[b][b_base + lb])];
            for (uint32_t la = 0u; la < a_lim; ++la) {
                if ((tr[a].eng_mask & (1u << la)) == 0u) continue;
                if (bv[a_base + la] >= static_cast<int32_t>(a)) return true;
            }
        }
        return false;
    };
    uint32_t conc_pairs = 0u;
    std::vector<uint8_t> has_new_overlap(N, 0u);
    for (size_t a = 0u; a < N; ++a) {
        for (size_t b = a + 1u; b < N; ++b) {
            const bool cross_eng = (tr[a].is_mme != tr[b].is_mme);
            const bool spatial_tpc = (!tr[a].is_mme && !tr[b].is_mme &&
                                      tr[a].eng_mask != 0u && tr[b].eng_mask != 0u &&
                                      (tr[a].eng_mask & tr[b].eng_mask) == 0u);
            if (!cross_eng && !spatial_tpc) continue;
            if (!cross_eng && (bar_of_op[a] == bar_of_op[b] || (has_new_overlap[a] && has_new_overlap[b]))) {
                continue;
            }
            if (!op_hb(a, b) && !op_hb(b, a)) {
                if (cross_eng) ++conc_pairs;
                if (bar_of_op[a] != bar_of_op[b]) {
                    has_new_overlap[a] = 1u;
                    has_new_overlap[b] = 1u;
                }
            }
        }
    }
    res.concurrent_mme_tpc_pairs = conc_pairs;
    uint32_t new_ov_ops = 0u;
    for (uint8_t f : has_new_overlap) new_ov_ops += static_cast<uint32_t>(f);
    res.new_overlap_ops = new_ov_ops;

    res.ok = true;
    res.kind = VerifyFailKind::kOk;
    return res;
}

// Adversarial out-of-order multi-engine Gaudi 2 QMAN/SOB hardware execution simulator.
// Splits every (op, engine) into WAIT_MON -> START_EXEC -> FINISH_AND_SIGNAL phases so
// engines interleave arbitrarily with real atomic SOB counters and real tail SOB zeroing.
inline SimResult simulate_chain_out_of_order(const std::vector<ge::ChainOpSpec>& ops,
                                             const std::vector<OpMemFootprint>& footprints,
                                             const std::vector<uint32_t>& bar_of_op,
                                             uint32_t n_tpc = 24u,
                                             uint32_t n_mme = 2u,
                                             bool rotate_single_box_tpc = true,
                                             bool in_chain_sob_reset = true,
                                             SimPolicy policy = SimPolicy::kRandom,
                                             uint64_t seed = 0x123456789ABCDEFULL) {
    SimResult sr{};
    std::vector<detail::CompiledOpTrace> tr;
    std::array<uint16_t, kTotalSobSlots> final_sob{};
    uint32_t tpc_cnt = 0u, mme_cnt = 0u;
    VerifyResult vr{};
    if (!detail::trace_prepare_chain_semantics(
            ops, n_tpc, n_mme, rotate_single_box_tpc, in_chain_sob_reset,
            tr, final_sob, tpc_cnt, mme_cnt, &vr)) {
        sr.reason = vr.reason;
        return sr;
    }

    const size_t N = ops.size();
    struct EngTask {
        size_t op_idx = 0u;
        bool   is_tail_reset = false;
        std::vector<std::pair<uint32_t, uint16_t>> waits; // (slot, sod)
    };
    std::array<std::vector<EngTask>, kMaxVerifyEngines> queues;
    for (size_t oi = 0u; oi < N; ++oi) {
        const uint32_t base_e = tr[oi].is_mme ? kMaxVerifyTpc : 0u;
        const uint32_t lim_e  = tr[oi].is_mme ? n_mme : n_tpc;
        for (uint32_t le = 0u; le < lim_e; ++le) {
            if ((tr[oi].eng_mask & (1u << le)) == 0u) continue;
            const uint32_t ge_id = base_e + le;
            EngTask tk{};
            tk.op_idx = oi;
            for (const auto& mw : tr[oi].waits) {
                if (mw.global_eng == ge_id) tk.waits.emplace_back(mw.slot, mw.target_sod);
            }
            queues[ge_id].push_back(std::move(tk));
        }
    }
    const bool any_sob_used =
        std::any_of(final_sob.begin(), final_sob.end(), [](uint16_t v) { return v > 0u; });
    if (in_chain_sob_reset && any_sob_used) {
        const uint32_t reset_eng = (mme_cnt > 0u) ? kMaxVerifyTpc : 0u;
        EngTask tk{};
        tk.is_tail_reset = true;
        for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
            if (final_sob[sl] > 0u) tk.waits.emplace_back(sl, final_sob[sl]);
        }
        queues[reset_eng].push_back(std::move(tk));
    }

    // Per-engine state: (task cursor, wait sub-index, running_exec flag).
    std::array<size_t, kMaxVerifyEngines> qpos{};
    std::array<size_t, kMaxVerifyEngines> wpos{};
    std::array<bool, kMaxVerifyEngines>   running{};
    std::array<uint16_t, kTotalSobSlots>  hw_sob{};
    std::vector<uint32_t>                 op_done_engs(N, 0u);

    // Precompute cross-barrier conflict adjacency for fast O(deg) race checks.
    std::vector<std::vector<size_t>> must_precede(N);
    for (size_t c = 0u; c < N; ++c) {
        for (size_t p = 0u; p < c; ++p) {
            if (bar_of_op[p] != bar_of_op[c] && detail::footprints_conflict(footprints[p], footprints[c])) {
                must_precede[c].push_back(p);
            }
        }
    }

    uint64_t rng = (seed == 0ULL) ? 0x9E3779B97F4A7C15ULL : seed;
    auto next_rng = [&]() noexcept -> uint64_t {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };

    auto eng_priority = [&](uint32_t e) noexcept -> int {
        switch (policy) {
            case SimPolicy::kMme0FastMme1Slow:
                if (e == kMaxVerifyTpc) return 1000;
                if (e == kMaxVerifyTpc + 1u) return -1000;
                return 0;
            case SimPolicy::kMme1FastMme0Slow:
                if (e == kMaxVerifyTpc + 1u) return 1000;
                if (e == kMaxVerifyTpc) return -1000;
                return 0;
            case SimPolicy::kHighTpcFastLowTpcSlow:
                return (e < kMaxVerifyTpc) ? static_cast<int>(e) : 12;
            case SimPolicy::kLowTpcFastHighTpcSlow:
                return (e < kMaxVerifyTpc) ? static_cast<int>(kMaxVerifyTpc - e) : 12;
            case SimPolicy::kRandom:
            default:
                return 0;
        }
    };

    std::vector<uint32_t> ready;
    ready.reserve(kMaxVerifyEngines);
    for (;;) {
        ready.clear();
        bool any_left = false;
        for (uint32_t e = 0u; e < kMaxVerifyEngines; ++e) {
            if (qpos[e] >= queues[e].size()) continue;
            any_left = true;
            if (running[e]) {
                ready.push_back(e);
                continue;
            }
            const auto& tk = queues[e][qpos[e]];
            if (wpos[e] < tk.waits.size()) {
                const auto [sl, sod] = tk.waits[wpos[e]];
                if (hw_sob[sl] >= sod) ready.push_back(e);
            } else {
                ready.push_back(e);
            }
        }
        if (!any_left) {
            sr.ok = true;
            return sr;
        }
        if (ready.empty()) {
            sr.ok = false;
            sr.deadlocked = true;
            sr.reason = "Simulated hardware deadlock (SOB/FENCE3 wait never satisfied)";
            return sr;
        }

        uint32_t pick = ready[0];
        if (policy == SimPolicy::kRandom) {
            pick = ready[next_rng() % ready.size()];
        } else {
            int best_p = eng_priority(ready[0]);
            std::vector<uint32_t> best_list;
            for (uint32_t e : ready) {
                const int p = eng_priority(e);
                if (p > best_p) { best_p = p; best_list.clear(); best_list.push_back(e); }
                else if (p == best_p) { best_list.push_back(e); }
            }
            pick = best_list[next_rng() % best_list.size()];
        }
        ++sr.steps;

        const auto& tk = queues[pick][qpos[pick]];
        if (!running[pick]) {
            if (wpos[pick] < tk.waits.size()) {
                ++wpos[pick];
                continue;
            }
            if (tk.is_tail_reset) {
                // Verify NO other engine still has an un-fired MON_ARM!
                for (uint32_t oe = 0u; oe < kMaxVerifyEngines; ++oe) {
                    if (oe == pick) continue;
                    for (size_t qi = qpos[oe]; qi < queues[oe].size(); ++qi) {
                        const size_t start_w = (qi == qpos[oe]) ? wpos[oe] : 0u;
                        if (start_w < queues[oe][qi].waits.size()) {
                            sr.ok = false;
                            sr.tail_race = true;
                            sr.race_op_a = queues[oe][qi].op_idx;
                            sr.reason = "Tail SOB reset raced pending MON_ARM of op " +
                                        std::to_string(queues[oe][qi].op_idx);
                            return sr;
                        }
                    }
                }
                hw_sob.fill(0u);
                ++qpos[pick];
                wpos[pick] = 0u;
                continue;
            }
            // START_EXEC of (tk.op_idx, pick): assert ALL conflicting earlier-barrier ops finished!
            const size_t oi = tk.op_idx;
            for (size_t p : must_precede[oi]) {
                if (op_done_engs[p] < tr[p].active_engs) {
                    sr.ok = false;
                    sr.data_race = true;
                    sr.race_op_a = p;
                    sr.race_op_b = oi;
                    sr.reason = "Simulated data race: op " + std::to_string(oi) +
                                " started on eng " + std::to_string(pick) +
                                " while conflicting op " + std::to_string(p) +
                                " only completed " + std::to_string(op_done_engs[p]) +
                                "/" + std::to_string(tr[p].active_engs) + " engines";
                    return sr;
                }
            }
            running[pick] = true;
        } else {
            // FINISH_AND_SIGNAL of (tk.op_idx, pick)
            const size_t oi = tk.op_idx;
            if (tr[oi].do_signal) {
                hw_sob[tr[oi].sig_slot] = static_cast<uint16_t>(hw_sob[tr[oi].sig_slot] + 1u);
            }
            ++op_done_engs[oi];
            running[pick] = false;
            ++qpos[pick];
            wpos[pick] = 0u;
        }
    }
}

// Wave 24 T1-03: Pure O(1) adaptive cost-model guard deciding whether a VA-DAG schedule
// beats the linear baseline (no hardcoded chain-name string exemptions).
inline DagGuardFallbackReason evaluate_dag_cost_guard(size_t n_ops,
                                                      uint32_t new_overlap_ops,
                                                      uint32_t dag_emitted_mon_arms,
                                                      uint32_t base_baseline_mon_arms,
                                                      uint32_t dag_sobs_used,
                                                      const DagCostGuardConfig& guard) noexcept {
    if (!guard.enable_adaptive_guard) return DagGuardFallbackReason::kNone;
    if (n_ops < guard.min_dag_ops) return DagGuardFallbackReason::kTooFewOps;
    const double min_ov_ratio = static_cast<double>(n_ops) * static_cast<double>(guard.min_overlap_ratio);
    if (new_overlap_ops < guard.min_overlap_pairs ||
        static_cast<double>(new_overlap_ops) + 1e-4 < min_ov_ratio) {
        return DagGuardFallbackReason::kInsufficientOverlap;
    }
    const double max_mon =
        static_cast<double>(base_baseline_mon_arms) * static_cast<double>(guard.max_mon_arm_ratio);
    if (static_cast<double>(dag_emitted_mon_arms) > max_mon + 1e-4) {
        return DagGuardFallbackReason::kMonArmBlowup;
    }
    if (n_ops < 256u &&
        dag_sobs_used > guard.max_sobs_for_med_chain &&
        static_cast<uint64_t>(new_overlap_ops) * 8ULL < static_cast<uint64_t>(n_ops)) {
        return DagGuardFallbackReason::kMedChainSobOverhead;
    }
    return DagGuardFallbackReason::kNone;
}

// Wave 24 T1-01 (Pass 1.5): Compiler-Level Interval-Graph Auto-SRAM Activation Residency Pass.
// Packs short-lived intermediate activation tensors into [pool.sram_base_va, pool.sram_base_va + pool.sram_bytes)
// using exact DAG reachability `reach[u][v]` (guaranteeing concurrently executing MME || TPC ops NEVER alias
// the same SRAM bytes!) and SSA live-web splitting at full pure-write redefinitions.
// Strictly fail-closed: any tensor touching pinned HBM ranges (RoCE RDMA, host PDMA, persistent KV/SSM states,
// weights, op9 ARC metadata, opaque/unknown ops) or exceeding SRAM capacity stays on its original HBM VA untouched,
// and the rewritten schedule is verified end-to-end by `verify_chain_schedule` before commit!
inline SramPromotionResult promote_transient_activations_to_sram(
    std::vector<ge::ChainOpSpec>& ops,
    std::vector<OpMemFootprint>& footprints,
    const std::vector<uint32_t>& bar_of_op,
    const std::vector<uint32_t>& tpc_write_masks,
    const std::vector<bool>& op_opaque_flags,
    const SramActivationPool& pool,
    uint64_t ignore_dummy_va = 0ULL,
    uint32_t n_tpc = 24u,
    uint32_t n_mme = 2u,
    bool use_linear_barrier_reach = false) {
    SramPromotionResult res{};
    const size_t N = ops.size();
    if (N == 0u || footprints.size() != N || bar_of_op.size() != N ||
        pool.sram_base_va == 0ULL || pool.sram_bytes == 0ULL) {
        return res;
    }
    const uint64_t align = std::max<uint64_t>(256ULL, pool.alignment);
    if ((align & (align - 1ULL)) != 0ULL) return res;
    uint64_t sram_hi = 0ULL;
    if (!detail::checked_add_u64(pool.sram_base_va, pool.sram_bytes, sram_hi) || sram_hi <= pool.sram_base_va) {
        return res;
    }
    const VaRange sram_window{pool.sram_base_va, sram_hi};
    auto align_up_val = [&](uint64_t v) noexcept -> uint64_t {
        const uint64_t mask = align - 1ULL;
        if (v > (std::numeric_limits<uint64_t>::max() - mask)) return 0ULL;
        return (v + mask) & ~mask;
    };
    auto range_overlaps = [](VaRange a, VaRange b) noexcept -> bool {
        return a.lo < b.hi && b.lo < a.hi;
    };

    // 1. Build exact causal reachability bitset `reach[u][v]` (u < v).
    const size_t W = (N + 63u) / 64u;
    std::vector<std::vector<uint64_t>> reach(N, std::vector<uint64_t>(W, 0ULL));
    if (use_linear_barrier_reach) {
        for (size_t u = 0u; u < N; ++u) {
            for (size_t v = u + 1u; v < N; ++v) {
                if (bar_of_op[u] < bar_of_op[v]) {
                    reach[u][v >> 6] |= (1ULL << (v & 63u));
                }
            }
        }
    } else {
        std::vector<std::vector<uint64_t>> adj(N, std::vector<uint64_t>(W, 0ULL));
        for (size_t u = 0u; u < N; ++u) {
            for (size_t v = u + 1u; v < N; ++v) {
                if (bar_of_op[u] < bar_of_op[v] && detail::footprints_conflict(footprints[u], footprints[v])) {
                    adj[u][v >> 6] |= (1ULL << (v & 63u));
                }
            }
        }
        for (size_t u = N; u-- > 0u; ) {
            reach[u] = adj[u];
            for (size_t wi = (u >> 6); wi < W; ++wi) {
                uint64_t word = adj[u][wi];
                while (word != 0ULL) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(word));
                    const size_t v = (wi << 6) + bit;
                    word &= (word - 1ULL);
                    for (size_t k = (v >> 6); k < W; ++k) {
                        reach[u][k] |= reach[v][k];
                    }
                }
            }
        }
    }
    auto has_reach = [&](size_t u, size_t v) noexcept -> bool {
        return u < v && ((reach[u][v >> 6] & (1ULL << (v & 63u))) != 0ULL);
    };

    // 2. Collect every operand VA access across all ops and extra fail-closed pinned exclusions.
    struct AccessRef {
        size_t   op_idx       = 0u;
        bool     is_mme       = false;
        uint8_t  slot         = 0u; // TPC tensor idx [0..15] or MME (0=A, 1=B, 2=C, 3=Cout1)
        VaRange  range{};
        uint64_t orig_base    = 0ULL;
        bool     is_read      = false;
        bool     is_write     = false;
        bool     unpromotable = false;
    };
    std::vector<AccessRef> refs;
    refs.reserve(N * 4u);
    std::vector<VaRange> extra_pinned;
    auto pin_va_point = [&](uint64_t va) {
        if (va == 0ULL || va == ignore_dummy_va) return;
        uint64_t hi = 0ULL;
        if (detail::checked_add_u64(va, 1ULL, hi)) extra_pinned.push_back(VaRange{va, hi});
    };

    for (size_t u = 0u; u < N; ++u) {
        const auto& op = ops[u];
        if (op.kind == ge::ChainOpKind::kWaveMmeOp9) {
            if (op.wave_op9) {
                pin_va_point(op.wave_op9->fallback_b_va);
                pin_va_point(op.wave_op9->active_slots_hbm_va);
                pin_va_point(op.wave_op9->tier_tmpl_table_va);
                for (const auto& sb : op.wave_op9->slot_bufs) {
                    pin_va_point(sb.addr_a);
                    pin_va_point(sb.addr_c);
                    pin_va_point(sb.addr_cout1);
                }
            }
            continue;
        }
        if (op.engine_group == ge::kScalGroupTpc) {
            const bool is_opaque = (u < op_opaque_flags.size() && op_opaque_flags[u]) || footprints[u].unknown;
            const uint32_t raw_wm = (u < tpc_write_masks.size()) ? tpc_write_masks[u] : kTpcUnspecifiedWriteMask;
            const uint32_t eff_wm = resolve_effective_tpc_write_mask(raw_wm);
            const auto& tp = op.tpc;
            for (size_t ti = 0u; ti < tp.tensors.size() && ti < 16u; ++ti) {
                const auto& t = tp.tensors[ti];
                const uint64_t base = static_cast<uint64_t>(t.base_addr_low) |
                                      (static_cast<uint64_t>(t.base_addr_high) << 32);
                if (base == 0ULL || (ignore_dummy_va != 0ULL && base == ignore_dummy_va)) continue;
                if (is_opaque) {
                    pin_va_point(base);
                    continue;
                }
                const uint64_t eb = detail::tpc_dtype_bytes(t.tensor_config & 0xFu);
                if (eb == 0ULL) { pin_va_point(base); continue; }
                const uint32_t sizes[5]   = {t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, t.dim_4_size};
                const uint32_t strides[5] = {t.dim_0_stride, t.dim_1_stride, t.dim_2_stride, t.dim_3_stride, t.dim_4_stride};
                uint64_t max_off = 0ULL;
                bool ok = true;
                for (uint32_t d = 0u; d < 5u && ok; ++d) {
                    if (sizes[d] == 0u) { ok = false; break; }
                    if (sizes[d] > 1u) {
                        uint64_t sp = 0ULL;
                        if (!detail::checked_mul_u64(static_cast<uint64_t>(sizes[d] - 1u),
                                                     static_cast<uint64_t>(strides[d]), sp) ||
                            !detail::checked_add_u64(max_off, sp, max_off)) {
                            ok = false;
                        }
                    }
                }
                uint64_t tot_el = 0ULL, tot_b = 0ULL, hi = 0ULL;
                if (!ok || !detail::checked_add_u64(max_off, 1ULL, tot_el) ||
                    !detail::checked_mul_u64(tot_el, eb, tot_b) ||
                    !detail::checked_add_u64(base, tot_b, hi) || hi <= base) {
                    pin_va_point(base);
                    continue;
                }
                const bool is_w = (eff_wm & (1u << ti)) != 0u;
                const bool unspec = (raw_wm == kTpcUnspecifiedWriteMask);
                const bool is_r = unspec ? true : !is_w;
                refs.push_back(AccessRef{u, false, static_cast<uint8_t>(ti), VaRange{base, hi},
                                         base, is_r, is_w, unspec});
            }
        } else if (op.engine_group == ge::kScalGroupMme) {
            if (footprints[u].unknown || !op.mme_tmpl) {
                pin_va_point(op.mme_addr_a);
                pin_va_point(op.mme_addr_b);
                pin_va_point(op.mme_addr_c);
                pin_va_point(op.mme_addr_cout1);
                continue;
            }
            const auto& tmpl = *op.mme_tmpl;
            const auto& k = tmpl.key;
            const uint64_t in_eb  = detail::mme_dtype_bytes(k.dtype);
            const uint64_t out_eb = detail::mme_dtype_bytes(k.out_dtype);
            auto union_span = [](bool& has, VaRange& dst, uint64_t base,
                                 int64_t td, int64_t ad, uint64_t len) noexcept -> bool {
                uint64_t b1 = 0ULL, lo = 0ULL, hi = 0ULL;
                if (!detail::checked_apply_delta_u64(base, td, b1) ||
                    !detail::checked_apply_delta_u64(b1, ad, lo) ||
                    !detail::checked_add_u64(lo, len, hi) || hi <= lo) {
                    return false;
                }
                if (!has) { dst = VaRange{lo, hi}; has = true; }
                else { if (lo < dst.lo) dst.lo = lo; if (hi > dst.hi) dst.hi = hi; }
                return true;
            };
            bool has_a = false, has_b = false, has_c = false, has_c1 = false, is_rmw = false, ok = true;
            VaRange ra{}, rb{}, rc{}, rc1{};
            auto visit = [&](const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& dw,
                             int64_t da, int64_t db, int64_t dc, int64_t dc1) -> bool {
                uint64_t ba = 0ULL, bb = 0ULL, bc = 0ULL;
                if (!detail::mme_desc_is_verified_dense(dw, k, in_eb, out_eb, ba, bb, bc)) return false;
                if (detail::mme_desc_is_rmw(dw)) is_rmw = true;
                if (!union_span(has_a, ra, op.mme_addr_a, tmpl.delta_a, da, ba) ||
                    !union_span(has_b, rb, op.mme_addr_b, tmpl.delta_b, db, bb) ||
                    !union_span(has_c, rc, op.mme_addr_c, tmpl.delta_c, dc, bc)) {
                    return false;
                }
                if (op.mme_addr_cout1 != 0ULL &&
                    !union_span(has_c1, rc1, op.mme_addr_cout1, tmpl.delta_cout1, dc1, bc)) {
                    return false;
                }
                return true;
            };
            if (!tmpl.descs.empty()) {
                for (const auto& ed : tmpl.descs) {
                    if (!visit(ed.dwords, ed.delta_a, ed.delta_b, ed.delta_c, ed.delta_cout1)) { ok = false; break; }
                }
            } else {
                ok = visit(tmpl.dwords, 0, 0, 0, 0);
            }
            if (!ok || !has_a || !has_b || !has_c) {
                pin_va_point(op.mme_addr_a);
                pin_va_point(op.mme_addr_b);
                pin_va_point(op.mme_addr_c);
                pin_va_point(op.mme_addr_cout1);
                continue;
            }
            refs.push_back(AccessRef{u, true, 0u, ra, op.mme_addr_a, true, false, op.mme_addr_a < ra.lo});
            refs.push_back(AccessRef{u, true, 1u, rb, op.mme_addr_b, true, false, op.mme_addr_b < rb.lo});
            refs.push_back(AccessRef{u, true, 2u, rc, op.mme_addr_c, is_rmw, true, op.mme_addr_c < rc.lo});
            if (op.mme_addr_cout1 != 0ULL && has_c1) {
                refs.push_back(AccessRef{u, true, 3u, rc1, op.mme_addr_cout1, is_rmw, true, op.mme_addr_cout1 < rc1.lo});
            }
        }
    }
    if (refs.empty()) return res;

    // 3. Coalesce overlapping VA intervals into canonical disjoint BufferGroups.
    std::vector<VaRange> all_ranges;
    all_ranges.reserve(refs.size());
    for (const auto& rf : refs) all_ranges.push_back(rf.range);
    std::sort(all_ranges.begin(), all_ranges.end(), [](const VaRange& a, const VaRange& b) {
        return (a.lo != b.lo) ? (a.lo < b.lo) : (a.hi < b.hi);
    });
    struct BufferGroup {
        uint64_t hbm_lo       = 0ULL;
        uint64_t hbm_hi       = 0ULL;
        bool     unpromotable = false;
        std::vector<size_t> ref_indices;
    };
    std::vector<BufferGroup> groups;
    for (const auto& r : all_ranges) {
        if (groups.empty() || r.lo >= groups.back().hbm_hi) {
            groups.push_back(BufferGroup{r.lo, r.hi, false, {}});
        } else if (r.hi > groups.back().hbm_hi) {
            groups.back().hbm_hi = r.hi;
        }
    }
    for (size_t ri = 0u; ri < refs.size(); ++ri) {
        const uint64_t lo = refs[ri].range.lo;
        auto it = std::upper_bound(groups.begin(), groups.end(), lo,
                                   [](uint64_t v, const BufferGroup& g) { return v < g.hbm_lo; });
        if (it == groups.begin()) continue;
        --it;
        it->ref_indices.push_back(ri);
        if (refs[ri].unpromotable) it->unpromotable = true;
    }
    for (auto& g : groups) {
        const VaRange gr{g.hbm_lo, g.hbm_hi};
        if (range_overlaps(gr, sram_window)) {
            g.unpromotable = true;
            continue;
        }
        for (const auto& pr : pool.pinned_hbm_ranges) {
            if (pr.hi > pr.lo && range_overlaps(gr, pr)) { g.unpromotable = true; break; }
        }
        if (g.unpromotable) continue;
        for (const auto& ep : extra_pinned) {
            if (range_overlaps(gr, ep)) { g.unpromotable = true; break; }
        }
    }

    // 4. Split each promotable BufferGroup into SSA Live Webs at full pure-write redefinitions.
    struct LiveWeb {
        uint64_t hbm_lo       = 0ULL;
        uint64_t hbm_hi       = 0ULL;
        uint64_t size_bytes   = 0ULL;
        uint64_t aligned_size = 0ULL;
        size_t   def_op       = 0u;
        size_t   last_use_op  = 0u;
        uint64_t rw_bytes     = 0ULL;
        double   density      = 0.0;
        std::vector<size_t> ops_touching; // strictly ascending op indices
        std::vector<size_t> ref_indices;
        bool     promoted     = false;
        uint64_t sram_off     = 0ULL;
        uint64_t sram_va      = 0ULL;
    };
    std::vector<LiveWeb> webs;

    for (const auto& g : groups) {
        if (g.ref_indices.empty()) continue;
        const uint64_t g_size = g.hbm_hi - g.hbm_lo;
        const uint64_t g_aligned = align_up_val(g_size);
        bool any_write = false;
        for (size_t ri : g.ref_indices) {
            if (refs[ri].is_write) { any_write = true; break; }
        }
        if (g.unpromotable) {
            if (any_write && !range_overlaps(VaRange{g.hbm_lo, g.hbm_hi}, sram_window)) {
                ++res.skipped_groups;
            }
            continue;
        }
        if (!any_write) continue; // Read-only (e.g. weights) stays in HBM

        struct OpEvent {
            size_t op_idx       = 0u;
            bool   reads        = false;
            bool   writes       = false;
            bool   full_write   = false;
            std::vector<size_t> ridxs;
        };
        std::vector<OpEvent> events;
        for (size_t ri : g.ref_indices) {
            const auto& rf = refs[ri];
            if (events.empty() || events.back().op_idx != rf.op_idx) {
                events.push_back(OpEvent{rf.op_idx, false, false, false, {}});
            }
            auto& ev = events.back();
            ev.ridxs.push_back(ri);
            if (rf.is_read)  ev.reads  = true;
            if (rf.is_write) ev.writes = true;
            if (rf.is_write && !rf.is_read && rf.range.lo == g.hbm_lo && rf.range.hi == g.hbm_hi) {
                ev.full_write = true;
            }
        }
        for (auto& ev : events) {
            if (ev.reads) ev.full_write = false; // In-place RMW cannot split a web
        }

        // Partition `events` into independent SSA live webs at causally separated full pure writes.
        size_t start_ei = 0u;
        while (start_ei < events.size()) {
            size_t end_ei = start_ei + 1u;
            while (end_ei < events.size()) {
                if (events[end_ei].full_write) {
                    bool all_prev_before = true;
                    for (size_t pi = start_ei; pi < end_ei; ++pi) {
                        if (!has_reach(events[pi].op_idx, events[end_ei].op_idx)) {
                            all_prev_before = false;
                            break;
                        }
                    }
                    bool all_later_after = true;
                    for (size_t ni = end_ei + 1u; ni < events.size() && all_prev_before; ++ni) {
                        if (!has_reach(events[end_ei].op_idx, events[ni].op_idx)) {
                            all_later_after = false;
                            break;
                        }
                    }
                    if (all_prev_before && all_later_after) break;
                }
                ++end_ei;
            }

            // Validate closed-chain birth & dominance for web [start_ei, end_ei).
            const auto& birth = events[start_ei];
            bool web_ok = birth.writes && !birth.reads &&
                          g_size > 0ULL && g_size <= pool.max_single_tensor_bytes &&
                          g_aligned > 0ULL && g_aligned <= pool.sram_bytes;
            uint32_t n_reads = 0u;
            uint64_t rw_b = 0ULL;
            for (size_t ei = start_ei; ei < end_ei && web_ok; ++ei) {
                if (ei > start_ei && !has_reach(birth.op_idx, events[ei].op_idx)) {
                    web_ok = false;
                    break;
                }
                for (size_t ri : events[ei].ridxs) {
                    const uint64_t len = refs[ri].range.hi - refs[ri].range.lo;
                    if (refs[ri].is_read)  { ++n_reads; rw_b += len; }
                    if (refs[ri].is_write) { rw_b += len; }
                }
            }
            if (!web_ok || n_reads == 0u) {
                ++res.skipped_groups;
            } else {
                LiveWeb w{};
                w.hbm_lo       = g.hbm_lo;
                w.hbm_hi       = g.hbm_hi;
                w.size_bytes   = g_size;
                w.aligned_size = g_aligned;
                w.def_op       = birth.op_idx;
                w.last_use_op  = events[end_ei - 1u].op_idx;
                w.rw_bytes     = rw_b;
                w.density      = static_cast<double>(rw_b) / static_cast<double>(g_size);
                w.ops_touching.reserve(end_ei - start_ei);
                for (size_t ei = start_ei; ei < end_ei; ++ei) {
                    w.ops_touching.push_back(events[ei].op_idx);
                    for (size_t ri : events[ei].ridxs) w.ref_indices.push_back(ri);
                }
                webs.push_back(std::move(w));
            }
            start_ei = end_ei;
        }
    }
    if (webs.empty()) return res;

    // 5. Priority Best-Fit Interval-Graph Coloring over [0, pool.sram_bytes) using exact `reach[u][v]`.
    std::vector<size_t> order(webs.size());
    for (size_t i = 0u; i < webs.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (webs[a].density != webs[b].density) return webs[a].density > webs[b].density;
        if (webs[a].aligned_size != webs[b].aligned_size) return webs[a].aligned_size > webs[b].aligned_size;
        return webs[a].def_op < webs[b].def_op;
    });

    auto web_strictly_precedes = [&](const LiveWeb& a, const LiveWeb& b) noexcept -> bool {
        for (size_t u : a.ops_touching) {
            if (!has_reach(u, b.def_op)) return false;
        }
        return true;
    };

    std::vector<size_t> placed;
    placed.reserve(webs.size());
    std::vector<std::pair<uint64_t, uint64_t>> occupied;
    uint64_t peak_used = 0ULL;

    for (size_t wi : order) {
        auto& w = webs[wi];
        occupied.clear();
        for (size_t pi : placed) {
            const auto& p = webs[pi];
            if (!web_strictly_precedes(p, w) && !web_strictly_precedes(w, p)) {
                occupied.emplace_back(p.sram_off, p.sram_off + p.aligned_size);
            }
        }
        std::sort(occupied.begin(), occupied.end());
        uint64_t best_off = std::numeric_limits<uint64_t>::max();
        uint64_t best_gap = std::numeric_limits<uint64_t>::max();
        uint64_t cursor = 0ULL;
        for (const auto& occ : occupied) {
            if (occ.first > cursor) {
                const uint64_t gap = occ.first - cursor;
                if (gap >= w.aligned_size && gap < best_gap) {
                    best_gap = gap;
                    best_off = cursor;
                }
            }
            if (occ.second > cursor) cursor = occ.second;
        }
        if (pool.sram_bytes > cursor) {
            const uint64_t tail_gap = pool.sram_bytes - cursor;
            if (tail_gap >= w.aligned_size && tail_gap < best_gap) {
                best_gap = tail_gap;
                best_off = cursor;
            }
        }
        if (best_off != std::numeric_limits<uint64_t>::max() && best_off + w.aligned_size <= pool.sram_bytes) {
            w.promoted = true;
            w.sram_off = best_off;
            w.sram_va  = pool.sram_base_va + best_off;
            placed.push_back(wi);
            if (best_off + w.aligned_size > peak_used) peak_used = best_off + w.aligned_size;
        } else {
            ++res.skipped_groups;
        }
    }
    if (placed.empty()) return res;

    // 6. Rewrite tensor VAs on a scratch copy, check strict SRAM window bounds, and self-verify via `verify_chain_schedule`.
    std::vector<ge::ChainOpSpec> cand_ops = ops;
    for (size_t wi : placed) {
        const auto& w = webs[wi];
        for (size_t ri : w.ref_indices) {
            const auto& rf = refs[ri];
            if (rf.orig_base < w.hbm_lo) return res; // Fail-closed
            const uint64_t rel = rf.orig_base - w.hbm_lo;
            const uint64_t new_base = w.sram_va + rel;
            const uint64_t acc_len  = rf.range.hi - rf.range.lo;
            if (new_base < pool.sram_base_va || new_base + acc_len > sram_hi) {
                return res; // Fail-closed bounds violation
            }
            auto& op = cand_ops[rf.op_idx];
            if (!rf.is_mme) {
                auto& t = op.tpc.tensors[rf.slot];
                t.base_addr_low  = static_cast<uint32_t>(new_base & 0xFFFFFFFFULL);
                t.base_addr_high = static_cast<uint32_t>(new_base >> 32);
            } else {
                if (rf.slot == 0u)      op.mme_addr_a     = new_base;
                else if (rf.slot == 1u) op.mme_addr_b     = new_base;
                else if (rf.slot == 2u) op.mme_addr_c     = new_base;
                else if (rf.slot == 3u) op.mme_addr_cout1 = new_base;
            }
        }
    }

    // Recompute exact footprints on rewritten ops and run full 26-engine happens-before + non-spoofing verifier!
    std::vector<OpMemFootprint> cand_fps(N);
    for (size_t u = 0u; u < N; ++u) {
        const auto& op = cand_ops[u];
        if (op.kind == ge::ChainOpKind::kWaveMmeOp9) {
            cand_fps[u].unknown = true;
        } else if (op.engine_group == ge::kScalGroupTpc) {
            const uint32_t wm = (u < tpc_write_masks.size()) ? tpc_write_masks[u] : kTpcUnspecifiedWriteMask;
            const bool opaque = (u < op_opaque_flags.size()) ? op_opaque_flags[u] : false;
            cand_fps[u] = detail::extract_tpc_footprint(op.tpc, wm, opaque, ignore_dummy_va);
        } else if (op.mme_tmpl) {
            cand_fps[u] = detail::extract_mme_footprint(
                *op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c, op.mme_addr_cout1);
        } else {
            cand_fps[u].unknown = true;
        }
    }

    const VerifyResult vr = verify_chain_schedule(
        cand_ops, cand_fps, bar_of_op, n_tpc, n_mme,
        /*rotate_single_box_tpc=*/false, /*in_chain_sob_reset=*/true, /*reject_any_spoofable_mon=*/true);
    if (!vr.ok) {
        return res; // Fail-closed: leave original HBM ops & footprints untouched!
    }

    // Restamp every MME b2b footprint from its post-promotion SRAM footprint so direct callers
    // (outside `maybe_apply_auto_sram`) never retain stale pre-promotion HBM ranges.
    for (size_t u = 0u; u < N; ++u) {
        auto& cop = cand_ops[u];
        if (cop.engine_group == ge::kScalGroupMme && cop.kind == ge::ChainOpKind::kNormal &&
            cop.mme_b2b_footprint_valid) {
            detail::stamp_mme_b2b_footprint(cop, cand_fps[u]);
        }
    }

    ops        = std::move(cand_ops);
    footprints = std::move(cand_fps);
    res.applied          = true;
    res.promoted_groups  = static_cast<uint32_t>(placed.size());
    res.peak_bytes_used  = peak_used;
    res.promotions.reserve(placed.size());
    for (size_t wi : placed) {
        const auto& w = webs[wi];
        res.hbm_traffic_saved += w.rw_bytes;
        res.promotions.push_back(SramPromotionEntry{
            w.hbm_lo, w.hbm_hi, w.sram_va, w.sram_va + w.size_bytes,
            w.def_op, w.last_use_op, w.rw_bytes});
    }
    return res;
}

// Wave 24 T1-02 (Pass 0.5): Model-Agnostic Horizontal GEMM Auto-Fusion Detection & Rewrite Helpers.
// Identifies adjacent same-input `MME(x, W_i)` sibling groups with zero intervening write to `x`,
// contiguous `[N, K]` or fusion-table-matched weights, and strict `M > 1` 2D-strided consumer safety.
inline std::vector<HorizontalMmeFusionGroup> detect_horizontal_mme_fusion_groups(
    const std::vector<ge::ChainOpSpec>& ops,
    const std::vector<OpMemFootprint>& footprints = {},
    const std::vector<HorizontalFusionEntry>& fusion_table = {},
    const std::vector<uint32_t>& tpc_supports_2d_strided_in_mask = {},
    bool allow_co_schedule_mixed_dtype = true) {
    std::vector<HorizontalMmeFusionGroup> out;
    const size_t N = ops.size();
    if (N < 2u) return out;

    // Compute footprints on the fly if caller omitted them.
    std::vector<OpMemFootprint> local_fps;
    const std::vector<OpMemFootprint>* fps_ptr = &footprints;
    if (footprints.size() != N) {
        local_fps.resize(N);
        for (size_t i = 0u; i < N; ++i) {
            const auto& op = ops[i];
            if (op.kind == ge::ChainOpKind::kWaveMmeOp9) {
                local_fps[i].unknown = true;
            } else if (op.engine_group == ge::kScalGroupTpc) {
                local_fps[i] = detail::extract_tpc_footprint(op.tpc, kTpcUnspecifiedWriteMask, false, 0ULL);
            } else if (op.mme_tmpl) {
                local_fps[i] = detail::extract_mme_footprint(
                    *op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c, op.mme_addr_cout1);
            } else {
                local_fps[i].unknown = true;
            }
        }
        fps_ptr = &local_fps;
    }
    const auto& fps = *fps_ptr;

    auto is_fusable_mme = [&](size_t idx) noexcept -> bool {
        const auto& op = ops[idx];
        if (op.kind != ge::ChainOpKind::kNormal || op.engine_group != ge::kScalGroupMme ||
            !op.mme_tmpl || op.mme_addr_a == 0ULL || op.mme_addr_b == 0ULL ||
            op.mme_addr_c == 0ULL || op.mme_addr_cout1 != 0ULL) {
            return false;
        }
        const auto& k = op.mme_tmpl->key;
        if (k.m == 0u || k.k == 0u || k.n == 0u || k.batch == 0u) return false;
        if (detail::mme_dtype_bytes(k.dtype) == 0ULL || detail::mme_dtype_bytes(k.out_dtype) == 0ULL) {
            return false;
        }
        if (!op.mme_tmpl->descs.empty()) {
            for (const auto& ed : op.mme_tmpl->descs) {
                if (detail::mme_desc_is_rmw(ed.dwords)) return false;
            }
        } else if (detail::mme_desc_is_rmw(op.mme_tmpl->dwords)) {
            return false;
        }
        return true;
    };
    auto mme_input_a_range = [&](size_t idx) noexcept -> VaRange {
        const auto& op = ops[idx];
        const auto& k = op.mme_tmpl->key;
        const uint64_t bytes = static_cast<uint64_t>(k.m) * k.k * k.batch * detail::mme_dtype_bytes(k.dtype);
        return VaRange{op.mme_addr_a, op.mme_addr_a + bytes};
    };
    auto mme_output_c_range = [&](size_t idx) noexcept -> VaRange {
        const auto& op = ops[idx];
        const auto& k = op.mme_tmpl->key;
        const uint64_t bytes = static_cast<uint64_t>(k.m) * k.n * k.batch * detail::mme_dtype_bytes(k.out_dtype);
        return VaRange{op.mme_addr_c, op.mme_addr_c + bytes};
    };

    std::vector<bool> consumed(N, false);
    for (size_t i = 0u; i < N; ++i) {
        if (consumed[i] || !is_fusable_mme(i)) continue;
        const auto& op0 = ops[i];
        const auto& k0  = op0.mme_tmpl->key;
        const VaRange ra0 = mme_input_a_range(i);

        std::vector<size_t> same_dt_ops = {i};
        std::vector<size_t> mixed_dt_ops = {i};
        std::vector<VaRange> grp_outputs = {mme_output_c_range(i)};

        for (size_t j = i + 1u; j < N; ++j) {
            if (consumed[j]) continue;
            // Stop immediately if any intervening op is unknown or writes to shared input A!
            if (fps[j].unknown || detail::ranges_overlap(fps[j].writes, {ra0})) {
                break;
            }
            if (is_fusable_mme(j)) {
                const auto& opj = ops[j];
                const auto& kj  = opj.mme_tmpl->key;
                const bool same_input_shape =
                    (opj.mme_addr_a == op0.mme_addr_a) &&
                    (kj.m == k0.m && kj.k == k0.k && kj.batch == k0.batch &&
                     kj.trans_a == k0.trans_a && kj.trans_b == k0.trans_b);
                if (same_input_shape) {
                    // Ensure fusing j into i's position cannot create a DAG cycle with intervening ops.
                    bool cycle_risk = false;
                    const VaRange rcj = mme_output_c_range(j);
                    if (detail::ranges_overlap(grp_outputs, {rcj})) cycle_risk = true;
                    // Moving j to i also crosses independent producers of j's weights.
                    // Those producers need not depend on any prior projection.
                    for (size_t dep_k = i; dep_k < j; ++dep_k) {
                        if (detail::footprints_conflict(fps[dep_k], fps[j])) {
                            cycle_risk = true;
                            break;
                        }
                    }
                    if (!cycle_risk) {
                        if (kj.dtype == k0.dtype && kj.out_dtype == k0.out_dtype) {
                            same_dt_ops.push_back(j);
                            grp_outputs.push_back(rcj);
                        } else if (allow_co_schedule_mixed_dtype) {
                            mixed_dt_ops.push_back(j);
                        }
                        continue;
                    }
                }
            }
        }

        if (same_dt_ops.size() >= 2u) {
            HorizontalMmeFusionGroup grp{};
            grp.kind          = HorizontalFusionKind::kFusedNConcat;
            grp.op_indices    = same_dt_ops;
            grp.shared_addr_a = op0.mme_addr_a;
            grp.m             = k0.m;
            grp.k             = k0.k;
            grp.in_dtype      = k0.dtype;
            grp.out_dtype     = k0.out_dtype;

            uint32_t col_off = 0u;
            bool contiguous_w = (k0.trans_b != 0u); // Row-major [N, K] (trans_b=1) is contiguous along N
            const uint64_t in_eb = detail::mme_dtype_bytes(k0.dtype);
            for (size_t idx = 0u; idx < same_dt_ops.size(); ++idx) {
                const auto& sop = ops[same_dt_ops[idx]];
                const auto& sk  = sop.mme_tmpl->key;
                grp.src_weight_vas.push_back(sop.mme_addr_b);
                grp.src_output_vas.push_back(sop.mme_addr_c);
                grp.col_offsets.push_back(col_off);
                col_off += sk.n;
                if (idx > 0u && contiguous_w) {
                    const auto& prev_op = ops[same_dt_ops[idx - 1u]];
                    const uint64_t prev_w_bytes =
                        static_cast<uint64_t>(prev_op.mme_tmpl->key.n) * k0.k * k0.batch * in_eb;
                    if (sop.mme_addr_b != prev_op.mme_addr_b + prev_w_bytes) {
                        contiguous_w = false;
                    }
                }
                consumed[same_dt_ops[idx]] = true;
            }
            grp.fused_n = col_off;
            grp.weights_contiguous_in_hbm = contiguous_w;

            // Match against optional offline `.bnzw` HorizontalFusionTable.
            for (size_t ti = 0u; ti < fusion_table.size(); ++ti) {
                const auto& e = fusion_table[ti];
                if (e.in_dtype == grp.in_dtype && e.out_dtype == grp.out_dtype &&
                    e.fused_N == grp.fused_n && e.src_weight_vas == grp.src_weight_vas &&
                    e.col_offsets == grp.col_offsets &&
                    e.fused_weight_va != 0ULL) {
                    grp.matched_table_entry = true;
                    grp.table_entry_idx     = ti;
                    break;
                }
            }

            // 2D-strided consumer safety check: M == 1 needs zero stride change;
            // M > 1 requires every downstream consumer of any sibling output to be a TPC op
            // with the corresponding input tensor bit set in `tpc_supports_2d_strided_in_mask`.
            bool stride_safe = true;
            if (grp.m > 1u) {
                std::vector<bool> in_grp(N, false);
                for (size_t idx : same_dt_ops) in_grp[idx] = true;
                std::vector<VaRange> sib_outs;
                sib_outs.reserve(same_dt_ops.size());
                for (size_t idx : same_dt_ops) sib_outs.push_back(mme_output_c_range(idx));

                std::vector<bool> sib_overwritten(same_dt_ops.size(), false);
                for (size_t c = same_dt_ops.front() + 1u; c < N && stride_safe; ++c) {
                    if (in_grp[c]) continue;
                    for (size_t s = 0u; s < sib_outs.size(); ++s) {
                        if (sib_overwritten[s]) continue;
                        if (fps[c].unknown) {
                            stride_safe = false;
                            break;
                        }
                        if (detail::ranges_overlap(fps[c].reads, {sib_outs[s]})) {
                            if (ops[c].kind != ge::ChainOpKind::kNormal ||
                                ops[c].engine_group != ge::kScalGroupTpc) {
                                stride_safe = false;
                                break;
                            }
                            const uint32_t mask = (c < tpc_supports_2d_strided_in_mask.size())
                                                      ? tpc_supports_2d_strided_in_mask[c]
                                                      : 0u;
                            for (size_t ti = 0u; ti < ops[c].tpc.tensors.size(); ++ti) {
                                const auto& t = ops[c].tpc.tensors[ti];
                                const uint64_t tbase = static_cast<uint64_t>(t.base_addr_low) |
                                                       (static_cast<uint64_t>(t.base_addr_high) << 32);
                                const uint64_t teb = detail::tpc_dtype_bytes(t.tensor_config & 0xFu);
                                const uint64_t tlen = static_cast<uint64_t>(t.dim_0_size) *
                                                      std::max<uint32_t>(1u, t.dim_1_size) * teb;
                                if (tbase < sib_outs[s].hi && sib_outs[s].lo < tbase + tlen) {
                                    if (ti >= 32u || ((mask & (1u << ti)) == 0u)) {
                                        stride_safe = false;
                                        break;
                                    }
                                }
                            }
                            if (!stride_safe) break;
                        }
                        if (detail::ranges_overlap(fps[c].writes, {sib_outs[s]})) {
                            sib_overwritten[s] = true;
                        }
                    }
                }
            }
            grp.consumers_2d_stride_safe = stride_safe;
            grp.eligible_for_fusion =
                (grp.weights_contiguous_in_hbm || grp.matched_table_entry) && grp.consumers_2d_stride_safe;
            out.push_back(std::move(grp));
        } else if (allow_co_schedule_mixed_dtype && mixed_dt_ops.size() >= 2u) {
            HorizontalMmeFusionGroup grp{};
            grp.kind          = HorizontalFusionKind::kCoScheduleHint;
            grp.op_indices    = mixed_dt_ops;
            grp.shared_addr_a = op0.mme_addr_a;
            grp.m             = k0.m;
            grp.k             = k0.k;
            grp.in_dtype      = k0.dtype;
            grp.out_dtype     = k0.out_dtype;
            uint32_t col_off  = 0u;
            for (size_t idx : mixed_dt_ops) {
                const auto& sop = ops[idx];
                grp.src_weight_vas.push_back(sop.mme_addr_b);
                grp.src_output_vas.push_back(sop.mme_addr_c);
                grp.col_offsets.push_back(col_off);
                col_off += sop.mme_tmpl->key.n;
                consumed[idx] = true;
            }
            grp.fused_n                  = col_off;
            grp.consumers_2d_stride_safe = false;
            grp.eligible_for_fusion      = false;
            out.push_back(std::move(grp));
        }
    }
    return out;
}

// Rewrites an eligible `HorizontalMmeFusionGroup` in-place: merges sibling MMEs into one fused MME
// and patches downstream TPC consumers' base VAs (and `dim_1_stride = fused_n` when `M > 1`).
inline bool apply_horizontal_mme_fusion(std::vector<ge::ChainOpSpec>& ops,
                                        const HorizontalMmeFusionGroup& grp,
                                        const ge::MmeDescriptorTemplate* fused_tmpl,
                                        uint64_t fused_weight_va,
                                        uint64_t fused_output_va) {
    if (!grp.eligible_for_fusion || grp.kind != HorizontalFusionKind::kFusedNConcat ||
        grp.op_indices.size() < 2u || !fused_tmpl || fused_weight_va == 0ULL || fused_output_va == 0ULL) {
        return false;
    }
    if (fused_tmpl->key.m != grp.m || fused_tmpl->key.k != grp.k || fused_tmpl->key.n != grp.fused_n ||
        fused_tmpl->key.dtype != grp.in_dtype || fused_tmpl->key.out_dtype != grp.out_dtype) {
        return false;
    }
    const uint64_t out_eb = detail::mme_dtype_bytes(grp.out_dtype);
    if (out_eb == 0ULL) return false;
    const size_t siblings = grp.op_indices.size();
    if (grp.src_output_vas.size() != siblings || grp.src_weight_vas.size() != siblings ||
        grp.col_offsets.size() != siblings || fused_tmpl->key.batch != 1u) return false;
    uint64_t columns = 0;
    for (size_t i = 0; i < siblings; ++i) {
        const size_t idx = grp.op_indices[i];
        if (idx >= ops.size() || (i && idx <= grp.op_indices[i - 1])) return false;
        const auto& op = ops[idx];
        if (!op.mme_tmpl || op.engine_group != ge::kScalGroupMme ||
            op.kind != ge::ChainOpKind::kNormal || op.mme_addr_cout1 ||
            op.mme_addr_a != grp.shared_addr_a || op.mme_addr_b != grp.src_weight_vas[i] ||
            op.mme_addr_c != grp.src_output_vas[i] || grp.col_offsets[i] != columns) return false;
        const auto& key = op.mme_tmpl->key;
        if (key.m != grp.m || key.k != grp.k || key.dtype != grp.in_dtype ||
            key.out_dtype != grp.out_dtype || key.batch != 1u ||
            key.trans_a != fused_tmpl->key.trans_a || key.trans_b != fused_tmpl->key.trans_b) return false;
        columns += key.n;
    }
    if (columns != grp.fused_n) return false;
    const auto final_fp = detail::extract_mme_footprint(
        *fused_tmpl, grp.shared_addr_a, fused_weight_va, fused_output_va, 0ULL);
    if (final_fp.unknown) return false;

    // Rewrite downstream TPC consumers of each sibling's output buffer.
    const size_t first_idx = grp.op_indices.front();
    std::vector<bool> is_removed(ops.size(), false);
    for (size_t s = 1u; s < grp.op_indices.size(); ++s) is_removed[grp.op_indices[s]] = true;

    for (size_t c = first_idx + 1u; c < ops.size(); ++c) {
        if (is_removed[c]) continue;
        auto& cop = ops[c];
        if (cop.kind != ge::ChainOpKind::kNormal || cop.engine_group != ge::kScalGroupTpc) continue;
        for (auto& t : cop.tpc.tensors) {
            const uint64_t tbase = static_cast<uint64_t>(t.base_addr_low) |
                                   (static_cast<uint64_t>(t.base_addr_high) << 32);
            for (size_t s = 0u; s < grp.src_output_vas.size(); ++s) {
                if (tbase == grp.src_output_vas[s]) {
                    const uint64_t new_va = fused_output_va + static_cast<uint64_t>(grp.col_offsets[s]) * out_eb;
                    t.base_addr_low  = static_cast<uint32_t>(new_va & 0xFFFFFFFFULL);
                    t.base_addr_high = static_cast<uint32_t>(new_va >> 32);
                    if (grp.m > 1u) {
                        t.dim_1_stride = grp.fused_n;
                    }
                    break;
                }
            }
        }
    }

    // Replace first sibling with fused MME and erase remaining siblings.
    auto& fused_op = ops[first_idx];
    fused_op.mme_tmpl       = fused_tmpl;
    fused_op.mme_addr_a     = grp.shared_addr_a;
    fused_op.mme_addr_b     = fused_weight_va;
    fused_op.mme_addr_c     = fused_output_va;
    fused_op.mme_addr_cout1 = 0ULL;
    // The first projection's hazard ranges no longer describe the fused operation.
    detail::stamp_mme_b2b_footprint(fused_op, final_fp);

    std::vector<ge::ChainOpSpec> compacted;
    compacted.reserve(ops.size() - (grp.op_indices.size() - 1u));
    for (size_t i = 0u; i < ops.size(); ++i) {
        if (!is_removed[i]) compacted.push_back(std::move(ops[i]));
    }
    ops = std::move(compacted);
    return true;
}

struct PlannedSegment {
    std::vector<ge::ChainOpSpec>   ops;
    std::vector<OpMemFootprint>    footprints;
    std::vector<uint32_t>          bar_of_op;
    std::array<uint16_t, kTotalSobSlots> sim_sob{};
    std::array<std::vector<detail::ExpectedMonArm>, 2> exp_mon;
    bool                           use_mme_epoch_patch = false;
    bool                           used_dep_waits      = false;
    bool                           used_dag_overlap    = false;
    bool                           dep_fell_back       = false;
    uint32_t                       elided_self_waits   = 0u;
    uint32_t                       rotated_single_box  = 0u;
    uint32_t                       baseline_op_waits   = 0u;
    uint32_t                       emitted_op_waits    = 0u;
    uint32_t                       baseline_mon_arms   = 0u;
    uint32_t                       emitted_mon_arms    = 0u;
    uint32_t                       baseline_signals    = 0u;
    uint32_t                       emitted_signals     = 0u;
    uint32_t                       dag_reordered_ops         = 0u;
    uint32_t                       dag_sobs_used             = 0u;
    uint32_t                       dag_concurrent_pairs      = 0u;
    uint32_t                       dag_new_overlap_ops       = 0u;
    bool                           dag_guard_rejected        = false;
    DagGuardFallbackReason         dag_guard_fallback_reason = DagGuardFallbackReason::kNone;
    uint32_t                       sram_promoted_groups      = 0u;
    uint32_t                       sram_skipped_groups       = 0u;
    uint64_t                       sram_peak_bytes_used      = 0ULL;
    uint64_t                       sram_hbm_traffic_saved    = 0ULL;
    std::vector<SramPromotionEntry> sram_promotions;
    uint32_t                       horiz_fused_groups        = 0u;
    std::deque<ge::MmeDescriptorTemplate> horiz_fused_tmpls;
};

class ChainRegistry {
public:
    struct RegisteredOp {
        ge::ChainOpSpec spec{};
        uint32_t        active_engines    = 0u;
        uint32_t        engine_mask       = 0u;
        uint32_t        write_tensor_mask = kTpcUnspecifiedWriteMask;
        bool            opaque_memory     = false;
    };

    void clear() noexcept { reg_.clear(); }
    size_t size() const noexcept { return reg_.size(); }
    bool is_registered(const ge::PreparedLaunch* k) const noexcept { return k && reg_.count(k) != 0u; }

    void register_tpc(const ge::PreparedLaunch* key, const ge::TpcLaunchParams& p,
                      uint32_t n_tpc = 24u,
                      uint32_t write_tensor_mask = kTpcUnspecifiedWriteMask,
                      bool opaque_memory = false, ge::TpcRowBalance balance = {}) {
        if (!key || n_tpc == 0u || n_tpc > 32u) return;
        uint64_t boxes = 1ULL;
        const uint64_t cap = static_cast<uint64_t>(n_tpc);
        for (int d = 0; d < 5; ++d) {
            const uint64_t g = std::max<uint64_t>(1ULL, static_cast<uint64_t>(p.grid_size[d]));
            const uint64_t b = std::max<uint64_t>(1ULL, static_cast<uint64_t>(p.box_size[d]));
            const uint64_t cnt = (g - 1ULL) / b + 1ULL;
            if (cnt >= cap || boxes > (cap / cnt)) { boxes = cap; break; }
            boxes *= cnt;
            if (boxes >= cap) { boxes = cap; break; }
        }
        const uint32_t act = static_cast<uint32_t>(boxes);
        RegisteredOp ro{};
        ro.spec.engine_group = ge::kScalGroupTpc; ro.spec.tpc = p;
        ro.spec.row_balance = balance;
        ro.active_engines = act;
        ro.engine_mask = (act == 32u) ? 0xFFFFFFFFu : ((1u << act) - 1u);
        ro.write_tensor_mask = write_tensor_mask;
        ro.opaque_memory = opaque_memory;
        reg_[key] = std::move(ro);
    }

    void register_mme(const ge::PreparedLaunch* key, const ge::MmeDescriptorTemplate* tmpl,
                      uint64_t a, uint64_t b, uint64_t c, uint64_t cout1 = 0ULL, uint32_t n_mme = 2u) {
        if (!key || !tmpl || n_mme == 0u) return;
        uint32_t mask = 0u, act = 0u;
        if (!tmpl->descs.empty()) {
            for (const auto& ed : tmpl->descs) if (ed.engine_id < n_mme) mask |= (1u << ed.engine_id);
        } else { mask = (1u << n_mme) - 1u; }
        for (uint32_t e = 0u; e < n_mme; ++e) if (mask & (1u << e)) ++act;
        RegisteredOp ro{};
        ro.spec.engine_group = ge::kScalGroupMme; ro.spec.mme_tmpl = tmpl;
        ro.spec.mme_addr_a = a; ro.spec.mme_addr_b = b; ro.spec.mme_addr_c = c; ro.spec.mme_addr_cout1 = cout1;
        ro.active_engines = act; ro.engine_mask = mask;
        reg_[key] = std::move(ro);
    }

    // CPU unit-test helper: registers an MME op with a null template to exercise fail-closed `unknown=true`.
    void register_null_mme_for_test(const ge::PreparedLaunch* key, uint32_t n_mme = 2u) {
        if (!key || n_mme == 0u) return;
        RegisteredOp ro{};
        ro.spec.engine_group = ge::kScalGroupMme;
        ro.spec.mme_tmpl = nullptr;
        ro.engine_mask = (n_mme >= 32u) ? 0xFFFFFFFFu : ((1u << n_mme) - 1u);
        ro.active_engines = n_mme;
        reg_[key] = std::move(ro);
    }

    static void free_bundle(ge::DirectScalCard& card, OwnedChainBundle& bundle) noexcept {
        for (auto& ch : bundle.chains) card.free_prepared_chain(ch);
        bundle.chains.clear();
        bundle.stats = AdapterStats{};
    }

    // Pure CPU segment planner (zero GPU access required): builds exact `ChainOpSpec` stream
    // for `staged_barriers[seg_idx]`, applying Fix #12 single-box TPC rotation and (when
    // `cfg.enable_dependency_waits`) Fix #11 VA-range dependency waits + compile-time verification.
    template <typename BarrierVec>
    PlannedSegment plan_segment(const BarrierVec& staged_barriers,
                                const std::vector<size_t>& seg_idx,
                                const CompileConfig& cfg,
                                uint32_t n_tpc = 24u,
                                uint32_t n_mme = 2u) const {
        auto plan = plan_segment_once(staged_barriers, seg_idx, cfg, n_tpc, n_mme);
        if (!cfg.try_dependency_fallback || !cfg.enable_dependency_waits ||
            !plan.dag_guard_rejected || plan.dep_fell_back) return plan;
        auto ordered = cfg;
        ordered.enable_dag_overlap = false;
        auto dep = plan_segment_once(staged_barriers, seg_idx, ordered, n_tpc, n_mme);
        if (!dep.used_dep_waits || dep.dep_fell_back ||
            dep.emitted_mon_arms > plan.emitted_mon_arms ||
            dep.emitted_op_waits > plan.emitted_op_waits ||
            (dep.emitted_mon_arms == plan.emitted_mon_arms &&
             dep.emitted_op_waits == plan.emitted_op_waits)) return plan;
        dep.dag_guard_rejected = true;
        dep.dag_guard_fallback_reason = plan.dag_guard_fallback_reason;
        dep.dag_new_overlap_ops = plan.dag_new_overlap_ops;
        return dep;
    }

private:
    template <typename BarrierVec>
    PlannedSegment plan_segment_once(const BarrierVec& staged_barriers,
                                     const std::vector<size_t>& seg_idx,
                                     const CompileConfig& cfg,
                                     uint32_t n_tpc, uint32_t n_mme) const {
        PlannedSegment out{};
        if (seg_idx.empty()) return out;
        const uint32_t eff_n_tpc = (n_tpc == 0u || n_tpc > kMaxVerifyTpc) ? kMaxVerifyTpc : n_tpc;
        const uint32_t eff_n_mme = (n_mme == 0u || n_mme > kMaxVerifyMme) ? kMaxVerifyMme : n_mme;

        struct PlacedOp {
            const RegisteredOp* ro         = nullptr;
            uint32_t            start_eng  = 0u;
            uint32_t            eng_mask   = 0u;
            uint32_t            active     = 0u;
            bool                rotated    = false;
            OpMemFootprint      fp{};
        };
        struct BarLists {
            std::vector<PlacedOp> mme_l, tpc_l;
            uint32_t tpc_sigs = 0u, tpc_union_mask = 0u, mme_union_mask = 0u;
            uint8_t  cm = 0u;
        };

        // Adapter rotates safely using explicit pinned `kChainOpExplicitTpcStart` + `kChainOpSameGroupAsPrev`
        // regardless of `ChainBuildOptions::rotate_single_box_tpc` (which defaults false for direct callers).
        const bool want_rot = cfg.rotate_single_box_tpc;
        const bool need_footprints =
            cfg.enable_dependency_waits || cfg.enable_dag_overlap || cfg.enable_auto_sram_activations ||
            cfg.chain_opts.enable_mme_b2b_no_eb;
        std::vector<BarLists> bars(seg_idx.size());
        auto by_act = [](const PlacedOp& a, const PlacedOp& b) { return a.active > b.active; };
        for (size_t bi = 0u; bi < seg_idx.size(); ++bi) {
            auto& bl = bars[bi];
            for (const auto* pl : staged_barriers[seg_idx[bi]].ops) {
                if (!pl) continue;
                const auto& ro = reg_.at(pl);
                PlacedOp po{};
                po.ro = &ro;
                if (ro.spec.engine_group == ge::kScalGroupMme) {
                    po.eng_mask = detail::mme_engine_mask_of(ro.spec, eff_n_mme);
                    po.active   = detail::popcount_u32(po.eng_mask);
                    if (need_footprints && ro.spec.mme_tmpl) {
                        po.fp = detail::extract_mme_footprint(
                            *ro.spec.mme_tmpl, ro.spec.mme_addr_a, ro.spec.mme_addr_b,
                            ro.spec.mme_addr_c, ro.spec.mme_addr_cout1);
                    } else if (need_footprints) {
                        po.fp.unknown = true;
                    }
                    bl.mme_l.push_back(std::move(po));
                } else {
                    uint32_t tmp_cur = 0u;
                    const auto base_a = ge::assign_chain_tpc_engines(ro.spec, eff_n_tpc, false, tmp_cur);
                    po.active = base_a.active_engines;
                    if (need_footprints) {
                        po.fp = detail::extract_tpc_footprint(
                            ro.spec.tpc, ro.write_tensor_mask, ro.opaque_memory, cfg.ignore_dummy_va);
                    }
                    bl.tpc_l.push_back(std::move(po));
                }
            }
            std::stable_sort(bl.mme_l.begin(), bl.mme_l.end(), by_act);
            std::stable_sort(bl.tpc_l.begin(), bl.tpc_l.end(), by_act);

            // Fable Wave 2 #12: deterministically assign TPC start engines within barrier `bi`
            // after descending active-engine sort so multi-box ops occupy [0..k-1] and trailing
            // single-box ops fan out cleanly onto idle TPCs [k, k+1, ... (mod eff_n_tpc)].
            // When Gaudi 2 eFuse binning asymmetry is present (`binned_primary_tpc in [6..23]`),
            // steer partial-width ops onto the 5-TPC under-loaded DCORE and off 7-TPC DCORE0.
            const bool binning_place =
                (cfg.binned_primary_tpc >= 6 && cfg.binned_primary_tpc < 24 && eff_n_tpc == 24u);
            uint32_t grp_cursor = 0u;
            uint32_t bar_busy_mask = 0u;
            uint32_t bar_rot_cur = 0u;
            for (size_t ti = 0u; ti < bl.tpc_l.size(); ++ti) {
                auto& po = bl.tpc_l[ti];
                if (binning_place && po.active > 0u && po.active < eff_n_tpc) {
                    const uint32_t chosen_s = detail::choose_binning_aware_tpc_start(
                        eff_n_tpc, po.active, bar_busy_mask, bar_rot_cur, cfg.binned_primary_tpc);
                    uint32_t m = 0u;
                    for (uint32_t j = 0u; j < po.active; ++j) {
                        m |= (1u << ((chosen_s + j) % eff_n_tpc));
                    }
                    po.start_eng = chosen_s;
                    po.eng_mask  = m;
                    po.rotated   = (chosen_s != 0u);
                    bar_busy_mask |= m;
                    bar_rot_cur = (chosen_s + po.active) % eff_n_tpc;
                    if (po.rotated) ++out.rotated_single_box;
                } else {
                    ge::ChainOpSpec probe = po.ro->spec;
                    probe.wait_before = ge::ChainBarrierMode::kNone;
                    probe.flags = (ti > 0u) ? ge::kChainOpSameGroupAsPrev : 0u;
                    const auto a = ge::assign_chain_tpc_engines(probe, eff_n_tpc, want_rot, grp_cursor);
                    po.start_eng = a.start_engine;
                    po.eng_mask  = a.engine_mask;
                    po.active    = a.active_engines;
                    po.rotated   = a.rotated;
                    bar_busy_mask |= a.engine_mask;
                    if (a.rotated) ++out.rotated_single_box;
                }
                bl.tpc_sigs       += po.active;
                bl.tpc_union_mask |= po.eng_mask;
            }
            for (const auto& po : bl.mme_l) {
                bl.mme_union_mask |= po.eng_mask;
            }
            bl.cm = (bl.mme_l.empty() ? 0u : 1u) | (bl.tpc_l.empty() ? 0u : 2u);
        }

        // Helper building the exact baseline schedule (with Fix #12 exact masks + optional epoch_snapshot).
        std::vector<uint32_t> base_wms;
        std::vector<bool>     base_opqs;
        auto build_baseline = [&]() -> PlannedSegment {
            PlannedSegment base{};
            base.rotated_single_box = out.rotated_single_box;
            base.ops.reserve(seg_idx.size() * 2u);
            base.footprints.reserve(seg_idx.size() * 2u);
            base.bar_of_op.reserve(seg_idx.size() * 2u);
            base_wms.clear();
            base_opqs.clear();
            base_wms.reserve(seg_idx.size() * 2u);
            base_opqs.reserve(seg_idx.size() * 2u);

            std::array<uint16_t, kTotalSobSlots> sim_sob{};
            std::array<std::array<uint16_t, kTotalSobSlots>, 2> sim_mme_wait{};
            std::array<std::vector<detail::ExpectedMonArm>, 2> exp_mon;
            uint32_t sim_tpc_slot = 0u, sim_mme_slot = kNumTpcSobSlots;
            bool sim_ok = cfg.enable_epoch_snapshot;

            uint8_t  prev_mask = 0u;
            uint32_t prev_tpc_union = 0u, prev_mme_union = 0u;
            for (size_t bi = 0u; bi < bars.size(); ++bi) {
                const auto& bl = bars[bi];
                const auto wm = (prev_mask == 1u) ? ge::ChainBarrierMode::kWaitMme :
                                (prev_mask == 2u) ? ge::ChainBarrierMode::kWaitTpc :
                                (prev_mask == 3u) ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;

                bool next_has_tpc = false;
                uint32_t next_tpc_sigs = 0u;
                for (size_t nj = bi + 1u; nj < bars.size(); ++nj) {
                    if (bars[nj].cm != 0u) {
                        next_has_tpc = ((bars[nj].cm & 2u) != 0u);
                        next_tpc_sigs = bars[nj].tpc_sigs;
                        break;
                    }
                }
                const std::array<uint16_t, kTotalSobSlots> epoch_sob = sim_sob;
                const uint32_t epoch_tpc_slot = sim_tpc_slot;
                const bool want_epoch_patch =
                    sim_ok && (prev_mask == 3u) && (bl.cm == 3u) && next_has_tpc &&
                    (epoch_sob[epoch_tpc_slot] > 0u) &&
                    (static_cast<uint32_t>(epoch_sob[epoch_tpc_slot]) + bl.tpc_sigs + next_tpc_sigs <= kHwMaxSobCount);

                auto push_grp = [&](const std::vector<PlacedOp>& lst, bool is_mme) {
                    uint32_t covered = 0u;
                    bool first_in_tpc_grp = true;
                    for (const auto& po : lst) {
                        ge::ChainOpSpec sp = po.ro->spec;
                        auto op_wait = (wm != ge::ChainBarrierMode::kNone && (po.eng_mask & ~covered))
                                           ? wm
                                           : ge::ChainBarrierMode::kNone;
                        if (cfg.enable_epoch_snapshot && op_wait != ge::ChainBarrierMode::kNone) {
                            if (is_mme && prev_mask == 1u &&
                                detail::is_single_bit(prev_mme_union) &&
                                po.eng_mask == prev_mme_union) {
                                op_wait = ge::ChainBarrierMode::kNone;
                                ++base.elided_self_waits;
                            } else if (!is_mme && prev_mask == 2u &&
                                       detail::is_single_bit(prev_tpc_union) &&
                                       po.eng_mask == prev_tpc_union) {
                                op_wait = ge::ChainBarrierMode::kNone;
                                ++base.elided_self_waits;
                            }
                        }
                        sp.wait_before  = op_wait;
                        sp.signal_after = true;
                        if (is_mme) detail::stamp_mme_b2b_footprint(sp, po.fp);
                        if (!is_mme) {
                            // Always pin exact planned start engine so `prepare_chain` and adapter
                            // masks match 100% (prevents both missed waits and false self-wait elision).
                            sp.tpc_start_engine = static_cast<uint8_t>(po.start_eng);
                            sp.flags |= ge::kChainOpExplicitTpcStart;
                            if (!first_in_tpc_grp) {
                                // Parallel TPC sibling waits on barrier-entry SOB snapshot, not on op0!
                                sp.flags |= ge::kChainOpSameGroupAsPrev;
                            }
                            first_in_tpc_grp = false;
                        }
                        covered |= po.eng_mask;

                        if (sim_ok) {
                            if (!is_mme) {
                                if (po.active > 0u) {
                                    if (static_cast<uint32_t>(sim_sob[sim_tpc_slot]) + po.active > kHwMaxSobCount) {
                                        if (sim_tpc_slot + 1u >= kNumTpcSobSlots) sim_ok = false;
                                        else ++sim_tpc_slot;
                                    }
                                    if (sim_ok) {
                                        sim_sob[sim_tpc_slot] = static_cast<uint16_t>(sim_sob[sim_tpc_slot] + po.active);
                                    }
                                }
                            } else {
                                const bool wt = (op_wait == ge::ChainBarrierMode::kWaitTpc ||
                                                 op_wait == ge::ChainBarrierMode::kWaitAll);
                                const bool wmme = (op_wait == ge::ChainBarrierMode::kWaitMme ||
                                                   op_wait == ge::ChainBarrierMode::kWaitAll);
                                for (uint32_t e = 0u; e < eff_n_mme; ++e) {
                                    if ((po.eng_mask & (1u << e)) == 0u) continue;
                                    if (wt) {
                                        for (uint32_t sl = 0u; sl < kNumTpcSobSlots; ++sl) {
                                            if (sim_sob[sl] > sim_mme_wait[e][sl]) {
                                                uint16_t target_sod = sim_sob[sl];
                                                if (want_epoch_patch && sl == epoch_tpc_slot &&
                                                    epoch_sob[sl] < sim_sob[sl]) {
                                                    target_sod = epoch_sob[sl];
                                                }
                                                exp_mon[e].push_back(detail::ExpectedMonArm{sl, sim_sob[sl], target_sod});
                                                sim_mme_wait[e][sl] = sim_sob[sl];
                                            }
                                        }
                                    }
                                    if (wmme) {
                                        for (uint32_t sl = kNumTpcSobSlots; sl < kTotalSobSlots; ++sl) {
                                            if (sim_sob[sl] > sim_mme_wait[e][sl]) {
                                                exp_mon[e].push_back(detail::ExpectedMonArm{sl, sim_sob[sl], sim_sob[sl]});
                                                sim_mme_wait[e][sl] = sim_sob[sl];
                                            }
                                        }
                                    }
                                }
                                if (po.active > 0u) {
                                    if (static_cast<uint32_t>(sim_sob[sim_mme_slot]) + po.active > kHwMaxSobCount) {
                                        if (sim_mme_slot + 1u >= kTotalSobSlots) sim_ok = false;
                                        else ++sim_mme_slot;
                                    }
                                    if (sim_ok) {
                                        sim_sob[sim_mme_slot] = static_cast<uint16_t>(sim_sob[sim_mme_slot] + po.active);
                                    }
                                }
                            }
                        }
                        base.ops.push_back(std::move(sp));
                        base.footprints.push_back(po.fp);
                        base.bar_of_op.push_back(static_cast<uint32_t>(bi));
                        base_wms.push_back(po.ro->write_tensor_mask);
                        base_opqs.push_back(po.ro->opaque_memory);
                    }
                };
                if (prev_mask == 2u) { push_grp(bl.mme_l, true);  push_grp(bl.tpc_l, false); }
                else                 { push_grp(bl.tpc_l, false); push_grp(bl.mme_l, true);  }
                if (bl.cm) {
                    prev_mask = bl.cm;
                    prev_tpc_union = bl.tpc_union_mask;
                    prev_mme_union = bl.mme_union_mask;
                }
            }
            if (sim_ok) {
                for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
                    if (sim_sob[sl] > sim_mme_wait[0][sl]) {
                        exp_mon[0].push_back(detail::ExpectedMonArm{sl, sim_sob[sl], sim_sob[sl]});
                        sim_mme_wait[0][sl] = sim_sob[sl];
                    }
                }
            }
            base.sim_sob = sim_sob;
            base.exp_mon = std::move(exp_mon);
            base.use_mme_epoch_patch = sim_ok;
            return base;
        };

        PlannedSegment base = build_baseline();
        // Trace exact baseline counts via `trace_prepare_chain_semantics`.
        {
            std::vector<detail::CompiledOpTrace> btr;
            std::array<uint16_t, kTotalSobSlots> bsob{};
            uint32_t bt = 0u, bm = 0u;
            if (detail::trace_prepare_chain_semantics(
                    base.ops, eff_n_tpc, eff_n_mme, /*rotate_single_box_tpc=*/false, true, btr, bsob, bt, bm, nullptr)) {
                for (const auto& t : btr) {
                    if (t.wait_slot_mask != 0u) {
                        ++base.baseline_op_waits;
                        base.baseline_mon_arms += detail::popcount_u32(t.wait_slot_mask);
                    }
                    if (t.do_signal) ++base.baseline_signals;
                }
            }
            base.emitted_op_waits = base.baseline_op_waits;
            base.emitted_mon_arms = base.baseline_mon_arms;
            base.emitted_signals  = base.baseline_signals;
        }

        // Wave 24 T1-02 helper: opt-in Pass 0.5 Horizontal MME Auto-Fusion (default OFF).
        auto maybe_apply_horiz_mme_fusion = [&](PlannedSegment& seg) {
            if (!cfg.enable_horiz_mme_fusion || !cfg.horiz_mme_cache || seg.ops.size() < 2u) return;
            const auto groups = detect_horizontal_mme_fusion_groups(
                seg.ops, seg.footprints, cfg.horiz_fusion_table);
            if (groups.empty()) return;
            // Apply in reverse order so earlier op_indices remain valid across compactions.
            for (size_t gi = groups.size(); gi-- > 0u;) {
                const auto& g = groups[gi];
                if (!g.eligible_for_fusion || g.kind != HorizontalFusionKind::kFusedNConcat) continue;
                const auto& op0 = seg.ops[g.op_indices.front()];
                if (!op0.mme_tmpl) continue;
                auto fk = op0.mme_tmpl->key;
                fk.n = g.fused_n;
                auto ft_opt = cfg.horiz_mme_cache->lookup_or_synthesize(fk);
                if (!ft_opt.has_value()) continue;
                seg.horiz_fused_tmpls.push_back(std::move(*ft_opt));
                const ge::MmeDescriptorTemplate* ft = &seg.horiz_fused_tmpls.back();
                const uint64_t fw_va = g.matched_table_entry
                    ? cfg.horiz_fusion_table[g.table_entry_idx].fused_weight_va
                    : g.src_weight_vas.front();
                const uint64_t fc_va = g.src_output_vas.front();
                if (apply_horizontal_mme_fusion(seg.ops, g, ft, fw_va, fc_va)) {
                    ++seg.horiz_fused_groups;
                }
            }
        };

        // Wave 24 T1-01 helper: opt-in Pass 1.5 Auto-SRAM Activation Residency (default OFF).
        auto maybe_apply_auto_sram = [&](PlannedSegment& seg,
                                         const std::vector<uint32_t>& wms,
                                         const std::vector<bool>& opqs,
                                         bool linear_reach) {
            maybe_apply_horiz_mme_fusion(seg);
            if (!cfg.enable_auto_sram_activations) return;
            const SramPromotionResult sr = promote_transient_activations_to_sram(
                seg.ops, seg.footprints, seg.bar_of_op, wms, opqs,
                cfg.sram_activation_pool, cfg.ignore_dummy_va, eff_n_tpc, eff_n_mme, linear_reach);
            seg.sram_promoted_groups   = sr.promoted_groups;
            seg.sram_skipped_groups    = sr.skipped_groups;
            seg.sram_peak_bytes_used   = sr.peak_bytes_used;
            seg.sram_hbm_traffic_saved = sr.hbm_traffic_saved;
            seg.sram_promotions        = sr.promotions;
            // MME b2b footprints were stamped from pre-promotion HBM VAs; SRAM slots are reused across
            // webs, so restamp every stamped MME op from its rewritten footprint (fails closed).
            if (sr.applied) {
                for (size_t u = 0u; u < seg.ops.size() && u < seg.footprints.size(); ++u) {
                    auto& sop = seg.ops[u];
                    if (sop.engine_group == ge::kScalGroupMme && sop.kind == ge::ChainOpKind::kNormal &&
                        sop.mme_b2b_footprint_valid) {
                        detail::stamp_mme_b2b_footprint(sop, seg.footprints[u]);
                    }
                }
            }
        };

        // ---- Wave 23 PreparedChain v2: VA-DAG List Scheduler + Transitive Reduction + 24-SOB Pool ----
        if (cfg.enable_dag_overlap) {
            // Wave 24 T1-03 O(1) small-chain fast guard (e.g. df2_draft_stk ~75 ops < 128).
            if (!cfg.force_dag_overlap && cfg.dag_guard.enable_adaptive_guard &&
                base.ops.size() < cfg.dag_guard.min_dag_ops) {
                base.dag_guard_rejected        = true;
                base.dag_guard_fallback_reason = DagGuardFallbackReason::kTooFewOps;
                maybe_apply_auto_sram(base, base_wms, base_opqs, /*linear_reach=*/true);
                return base;
            }
            struct DagNode {
                const RegisteredOp* ro       = nullptr;
                uint32_t            orig_bar = 0u;
                bool                is_mme   = false;
                uint32_t            start_eng = 0u;
                uint32_t            eng_mask  = 0u;
                uint32_t            active    = 0u;
                OpMemFootprint      fp{};
            };
            std::vector<DagNode> nodes;
            nodes.reserve(base.ops.size());
            for (size_t bi = 0u; bi < bars.size(); ++bi) {
                for (const auto& po : bars[bi].tpc_l) {
                    nodes.push_back(DagNode{po.ro, static_cast<uint32_t>(bi), false,
                                            po.start_eng, po.eng_mask, po.active, po.fp});
                }
                for (const auto& po : bars[bi].mme_l) {
                    nodes.push_back(DagNode{po.ro, static_cast<uint32_t>(bi), true,
                                            0u, po.eng_mask, po.active, po.fp});
                }
            }
            const size_t N = nodes.size();
            if (N == 0u) return base;

            // Pass 1: Build exact cross-barrier RAW/WAR/WAW hazard DAG using compact 64-bit bitsets.
            const size_t W = (N + 63u) / 64u;
            std::vector<std::vector<uint64_t>> adj(N, std::vector<uint64_t>(W, 0ULL));
            for (size_t u = 0u; u < N; ++u) {
                for (size_t v = u + 1u; v < N; ++v) {
                    if (nodes[u].orig_bar == nodes[v].orig_bar) continue;
                    if (detail::footprints_conflict(nodes[u].fp, nodes[v].fp)) {
                        adj[u][v >> 6] |= (1ULL << (v & 63u));
                    }
                }
            }

            // Pass 2: Exact transitive closure & unique transitive reduction on DAG (u < v for all edges).
            std::vector<std::vector<uint64_t>> reach(N, std::vector<uint64_t>(W, 0ULL));
            std::vector<std::vector<size_t>> reduced_succs(N);
            std::vector<std::vector<size_t>> reduced_preds(N);
            std::vector<uint64_t> indirect(W, 0ULL);
            for (size_t u = N; u-- > 0u; ) {
                std::fill(indirect.begin(), indirect.end(), 0ULL);
                for (size_t wi = (u >> 6); wi < W; ++wi) {
                    uint64_t word = adj[u][wi];
                    while (word != 0ULL) {
                        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(word));
                        const size_t v = (wi << 6) + bit;
                        word &= (word - 1ULL);
                        for (size_t k = (v >> 6); k < W; ++k) {
                            indirect[k] |= reach[v][k];
                        }
                    }
                }
                for (size_t wi = (u >> 6); wi < W; ++wi) {
                    reach[u][wi] = adj[u][wi] | indirect[wi];
                    uint64_t red = adj[u][wi] & ~indirect[wi];
                    while (red != 0ULL) {
                        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(red));
                        const size_t v = (wi << 6) + bit;
                        red &= (red - 1ULL);
                        reduced_succs[u].push_back(v);
                        reduced_preds[v].push_back(u);
                    }
                }
            }

            // Pass 3: 2-queue critical-path list scheduler (`ready_mme`, `ready_tpc`) for automatic MME||TPC overlap.
            std::vector<uint32_t> crit_len(N, 1u);
            for (size_t u = N; u-- > 0u; ) {
                uint32_t best = 0u;
                for (size_t v : reduced_succs[u]) {
                    if (crit_len[v] > best) best = crit_len[v];
                }
                crit_len[u] = 1u + best;
            }
            std::vector<uint32_t> rem_preds(N, 0u);
            std::vector<size_t> ready_mme, ready_tpc;
            ready_mme.reserve(N);
            ready_tpc.reserve(N);
            for (size_t u = 0u; u < N; ++u) {
                rem_preds[u] = static_cast<uint32_t>(reduced_preds[u].size());
                if (rem_preds[u] == 0u) {
                    if (nodes[u].is_mme) ready_mme.push_back(u);
                    else                 ready_tpc.push_back(u);
                }
            }
            auto pop_best = [&](std::vector<size_t>& q) -> size_t {
                size_t best_i = 0u;
                for (size_t i = 1u; i < q.size(); ++i) {
                    const size_t a = q[i], b = q[best_i];
                    if (crit_len[a] != crit_len[b]) {
                        if (crit_len[a] > crit_len[b]) best_i = i;
                    } else if (nodes[a].orig_bar != nodes[b].orig_bar) {
                        if (nodes[a].orig_bar < nodes[b].orig_bar) best_i = i;
                    } else if (a < b) {
                        best_i = i;
                    }
                }
                const size_t pick = q[best_i];
                q.erase(q.begin() + static_cast<std::ptrdiff_t>(best_i));
                return pick;
            };

            std::vector<size_t> sched;
            sched.reserve(N);
            std::vector<size_t> ord(N, 0u);
            bool prefer_mme = false;
            while (sched.size() < N) {
                size_t u = 0u;
                if (!ready_mme.empty() && !ready_tpc.empty()) {
                    u = prefer_mme ? pop_best(ready_mme) : pop_best(ready_tpc);
                    prefer_mme = !prefer_mme;
                } else if (!ready_mme.empty()) {
                    u = pop_best(ready_mme);
                    prefer_mme = false;
                } else if (!ready_tpc.empty()) {
                    u = pop_best(ready_tpc);
                    prefer_mme = true;
                } else {
                    break; // Should be impossible on acyclic DAG
                }
                ord[u] = sched.size();
                sched.push_back(u);
                for (size_t v : reduced_succs[u]) {
                    if (--rem_preds[v] == 0u) {
                        if (nodes[v].is_mme) ready_mme.push_back(v);
                        else                 ready_tpc.push_back(v);
                    }
                }
            }
            if (sched.size() != N) {
                base.dep_fell_back = true;
                return base;
            }

            // Pass 3B (Wave 23 Exotic Lever 2): 24-TPC Frontier Interval Bin-Packer.
            // Spatially co-schedules ANY independent `1 <= active < eff_n_tpc` TPC ops onto disjoint
            // contiguous TPC spans `[start_eng, start_eng + active)` using the 24-SOB pool, while
            // keeping dependent single-box chains pinned to their producer TPC (zero MON_ARM QMAN FIFO!).
            if (want_rot && eff_n_tpc > 0u) {
                std::array<int32_t, kMaxVerifyTpc> tpc_owner{};
                tpc_owner.fill(-1);
                uint32_t rot_cur = 0u;
                auto span_mask_for = [&](uint32_t s, uint32_t act) noexcept -> uint32_t {
                    if (act >= eff_n_tpc) {
                        return (eff_n_tpc >= 32u) ? 0xFFFFFFFFu : ((1u << eff_n_tpc) - 1u);
                    }
                    uint32_t m = 0u;
                    for (uint32_t j = 0u; j < act; ++j) {
                        m |= (1u << ((s + j) % eff_n_tpc));
                    }
                    return m;
                };

                for (size_t k = 0u; k < N; ++k) {
                    const size_t u = sched[k];
                    auto& nd = nodes[u];
                    if (nd.is_mme || nd.active == 0u) continue;

                    uint32_t busy_tpc_mask = 0u;
                    for (uint32_t t = 0u; t < eff_n_tpc; ++t) {
                        const int32_t prev_u = tpc_owner[t];
                        if (prev_u >= 0) {
                            const size_t pu = static_cast<size_t>(prev_u);
                            if ((reach[pu][u >> 6] & (1ULL << (u & 63u))) == 0ULL) {
                                busy_tpc_mask |= (1u << t);
                            }
                        }
                    }

                    if (nd.active >= eff_n_tpc) {
                        nd.start_eng = 0u;
                        nd.eng_mask  = span_mask_for(0u, eff_n_tpc);
                        rot_cur      = 0u;
                    } else {
                        int32_t inherit_eng = -1;
                        if (nd.active == 1u) {
                            for (size_t p : reduced_preds[u]) {
                                if (!nodes[p].is_mme && nodes[p].active == 1u) {
                                    inherit_eng = static_cast<int32_t>(nodes[p].start_eng);
                                    break;
                                }
                            }
                        }
                        if (inherit_eng >= 0) {
                            nd.start_eng = static_cast<uint32_t>(inherit_eng);
                            nd.eng_mask  = (1u << nd.start_eng);
                        } else {
                            int32_t chosen_s = -1;
                            if (cfg.binned_primary_tpc >= 6 && cfg.binned_primary_tpc < 24 && eff_n_tpc == 24u) {
                                chosen_s = static_cast<int32_t>(detail::choose_binning_aware_tpc_start(
                                    eff_n_tpc, nd.active, busy_tpc_mask, rot_cur, cfg.binned_primary_tpc));
                            } else {
                                // 1) Prefer non-wrapping contiguous disjoint span `[s, s + active) <= eff_n_tpc`.
                                for (uint32_t s = 0u; s + nd.active <= eff_n_tpc; ++s) {
                                    if ((span_mask_for(s, nd.active) & busy_tpc_mask) == 0u) {
                                        chosen_s = static_cast<int32_t>(s);
                                        break;
                                    }
                                }
                                // 2) Allow wrap-around disjoint span if fragmented across boundary.
                                if (chosen_s < 0) {
                                    for (uint32_t s = eff_n_tpc - nd.active + 1u; s < eff_n_tpc; ++s) {
                                        if ((span_mask_for(s, nd.active) & busy_tpc_mask) == 0u) {
                                            chosen_s = static_cast<int32_t>(s);
                                            break;
                                        }
                                    }
                                }
                                // 3) All TPCs busy: fall back to lowest-overlap cursor starting from `rot_cur`.
                                if (chosen_s < 0) {
                                    uint32_t best_ov = eff_n_tpc + 1u;
                                    uint32_t best_s  = rot_cur % eff_n_tpc;
                                    for (uint32_t off = 0u; off < eff_n_tpc; ++off) {
                                        const uint32_t s  = (rot_cur + off) % eff_n_tpc;
                                        const uint32_t ov = detail::popcount_u32(span_mask_for(s, nd.active) & busy_tpc_mask);
                                        if (ov < best_ov) {
                                            best_ov = ov;
                                            best_s  = s;
                                            if (ov == 0u) break;
                                        }
                                    }
                                    chosen_s = static_cast<int32_t>(best_s);
                                }
                            }
                            nd.start_eng = static_cast<uint32_t>(chosen_s);
                            nd.eng_mask  = span_mask_for(nd.start_eng, nd.active);
                            rot_cur      = (nd.start_eng + nd.active) % eff_n_tpc;
                        }
                    }

                    for (uint32_t t = 0u; t < eff_n_tpc; ++t) {
                        if ((nd.eng_mask & (1u << t)) != 0u) {
                            tpc_owner[t] = static_cast<int32_t>(u);
                        }
                    }
                }
            }

            // Pass 4: 24-SOB Pool Coloring (16 TPC + 8 MME) + Minimal Exact MON_ARM Wait Emission.
            using VecClk = std::array<int32_t, kMaxVerifyEngines>;
            VecClk neg1{};
            neg1.fill(-1);
            auto vc_merge = [](VecClk& dst, const VecClk& src) noexcept {
                for (uint32_t e = 0u; e < kMaxVerifyEngines; ++e) {
                    if (src[e] > dst[e]) dst[e] = src[e];
                }
            };
            auto vc_dominates = [](const VecClk& a, const VecClk& b) noexcept -> bool {
                for (uint32_t e = 0u; e < kMaxVerifyEngines; ++e) {
                    if (a[e] < b[e]) return false;
                }
                return true;
            };

            size_t last_tpc_k = N, last_mme_k = N;
            for (size_t k = 0u; k < N; ++k) {
                if (nodes[sched[k]].is_mme) last_mme_k = k;
                else                        last_tpc_k = k;
            }

            std::vector<bool>     needs_sig(N, false);
            std::vector<uint32_t> num_succs(N, 0u);
            for (size_t k = 0u; k < N; ++k) {
                const size_t u = sched[k];
                num_succs[k] = static_cast<uint32_t>(reduced_succs[u].size());
                for (size_t v : reduced_succs[u]) {
                    const bool same_single_eng =
                        (nodes[v].is_mme == nodes[u].is_mme) &&
                        detail::is_single_bit(nodes[u].eng_mask) &&
                        (nodes[v].eng_mask == nodes[u].eng_mask);
                    const bool same_tpc_part =
                        !nodes[u].is_mme && !nodes[v].is_mme &&
                        (nodes[v].eng_mask == nodes[u].eng_mask) &&
                        ((nodes[v].ro->spec.flags & ge::kChainOpSameTpcPartition) != 0u);
                    if (!same_single_eng && !same_tpc_part) {
                        needs_sig[k] = true;
                        break;
                    }
                }
            }

            std::array<VecClk, kMaxVerifyEngines> eng_vc;
            for (auto& c : eng_vc) c = neg1;
            std::array<std::array<uint16_t, kTotalSobSlots>, kMaxVerifyEngines> eng_waited{};
            for (auto& a : eng_waited) a.fill(0u);
            std::array<VecClk, kTotalSobSlots> slot_vc;
            std::array<VecClk, kTotalSobSlots> slot_max_before;
            std::array<VecClk, kTotalSobSlots> slot_waited_max_before;
            for (auto& c : slot_vc) c = neg1;
            for (auto& c : slot_max_before) c = neg1;
            for (auto& c : slot_waited_max_before) c = neg1;
            std::array<uint16_t, kTotalSobSlots> slot_count{};
            std::array<int32_t,  kTotalSobSlots> slot_last_op{};
            slot_last_op.fill(-1);
            std::array<int32_t,  kTotalSobSlots> slot_single_succ{};
            slot_single_succ.fill(-1);
            std::array<uint32_t, kTotalSobSlots> slot_pending_readers{};

            std::vector<uint32_t> op_sig_slot(N, 0u);
            std::vector<bool>     op_did_signal(N, false);

            PlannedSegment dag{};
            dag.rotated_single_box = base.rotated_single_box;
            dag.baseline_op_waits  = base.baseline_op_waits;
            dag.baseline_mon_arms  = base.baseline_mon_arms;
            dag.baseline_signals   = base.baseline_signals;
            dag.ops.reserve(N);
            dag.footprints.reserve(N);
            dag.bar_of_op.reserve(N);
            std::vector<uint32_t> dag_wms;
            std::vector<bool>     dag_opqs;
            dag_wms.reserve(N);
            dag_opqs.reserve(N);

            bool sob_alloc_ok = true;
            std::vector<size_t> pred_ks;
            std::array<VecClk, kMaxVerifyTpc> cur_vc;

            for (size_t k = 0u; k < N; ++k) {
                const size_t u = sched[k];
                const auto& nd = nodes[u];
                const uint32_t base_e = nd.is_mme ? kMaxVerifyTpc : 0u;
                const uint32_t lim_e  = nd.is_mme ? eff_n_mme : eff_n_tpc;

                if (u != k) ++dag.dag_reordered_ops;

                // 4A. Compute minimal wait_sob_mask satisfying every direct predecessor in reduced_preds[u].
                pred_ks.clear();
                for (size_t p_orig : reduced_preds[u]) pred_ks.push_back(ord[p_orig]);
                std::sort(pred_ks.begin(), pred_ks.end(), std::greater<size_t>());

                for (uint32_t le = 0u; le < lim_e; ++le) {
                    if ((nd.eng_mask & (1u << le)) != 0u) cur_vc[le] = eng_vc[base_e + le];
                }

                uint32_t wait_mask = 0u;
                for (size_t pk : pred_ks) {
                    const auto& pnd = nodes[sched[pk]];
                    if (op_did_signal[pk] && slot_pending_readers[op_sig_slot[pk]] > 0u) {
                        --slot_pending_readers[op_sig_slot[pk]];
                    }
                    const uint32_t p_base = pnd.is_mme ? kMaxVerifyTpc : 0u;
                    const uint32_t p_lim  = pnd.is_mme ? eff_n_mme : eff_n_tpc;
                    const bool same_tpc_part =
                        !pnd.is_mme && !nd.is_mme &&
                        (nd.eng_mask == pnd.eng_mask) &&
                        ((nd.ro->spec.flags & ge::kChainOpSameTpcPartition) != 0u);
                    bool satisfied = true;
                    for (uint32_t le = 0u; le < lim_e && satisfied; ++le) {
                        if ((nd.eng_mask & (1u << le)) == 0u) continue;
                        for (uint32_t lp = 0u; lp < p_lim; ++lp) {
                            if ((pnd.eng_mask & (1u << lp)) == 0u) continue;
                            if (same_tpc_part && lp != le) continue;
                            if (cur_vc[le][p_base + lp] < static_cast<int32_t>(pk)) {
                                satisfied = false;
                                break;
                            }
                        }
                    }
                    if (!satisfied) {
                        if (!op_did_signal[pk]) {
                            sob_alloc_ok = false;
                            break;
                        }
                        const uint32_t psl = op_sig_slot[pk];
                        if ((wait_mask & (1u << psl)) == 0u) {
                            wait_mask |= (1u << psl);
                            for (uint32_t le = 0u; le < lim_e; ++le) {
                                if ((nd.eng_mask & (1u << le)) == 0u) continue;
                                if (slot_count[psl] > eng_waited[base_e + le][psl]) {
                                    vc_merge(cur_vc[le], slot_vc[psl]);
                                }
                            }
                        }
                    }
                }
                if (!sob_alloc_ok) break;

                auto compute_will_wait = [&](uint32_t wm) noexcept -> bool {
                    for (uint32_t le = 0u; le < lim_e; ++le) {
                        if ((nd.eng_mask & (1u << le)) == 0u) continue;
                        for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
                            if (((wm & (1u << sl)) != 0u) && slot_count[sl] > eng_waited[base_e + le][sl]) {
                                return true;
                            }
                        }
                    }
                    return false;
                };
                bool will_emit_wait = compute_will_wait(wait_mask);
                const bool any_prior_sob =
                    std::any_of(slot_count.begin(), slot_count.end(), [](uint16_t v) { return v > 0u; });
                const bool is_last_cls = nd.is_mme ? (k == last_mme_k) : (k == last_tpc_k);
                const bool do_signal =
                    (needs_sig[k] || will_emit_wait || (is_last_cls && any_prior_sob)) && (nd.active > 0u);

                // 4B. Pick 100% spoof-free SOB slot from the class's pool (16 TPC or 8 MME).
                uint32_t sig_sl = nd.is_mme ? kNumTpcSobSlots : 0u;
                if (do_signal) {
                    const uint32_t pool_lo = nd.is_mme ? kNumTpcSobSlots : 0u;
                    const uint32_t pool_hi = nd.is_mme ? kTotalSobSlots : kNumTpcSobSlots;
                    auto is_dom_for_k = [&](uint32_t sl) noexcept -> bool {
                        for (uint32_t le = 0u; le < lim_e; ++le) {
                            if ((nd.eng_mask & (1u << le)) == 0u) continue;
                            if (!vc_dominates(cur_vc[le], slot_max_before[sl])) return false;
                        }
                        return true;
                    };
                    auto is_dom_waited_for_k = [&](uint32_t sl) noexcept -> bool {
                        for (uint32_t le = 0u; le < lim_e; ++le) {
                            if ((nd.eng_mask & (1u << le)) == 0u) continue;
                            if (!vc_dominates(cur_vc[le], slot_waited_max_before[sl])) return false;
                        }
                        return true;
                    };

                    int32_t chosen = -1;
                    // Priority 0 (Fan-in Co-Signaling): If this op has a single direct consumer `v`
                    // matching an active un-waited slot's sole consumer, share that slot so `v` emits
                    // 1 combined MON_ARM instead of N separate MON_ARMs (100% spoof-free!).
                    const int32_t my_single_succ =
                        (reduced_succs[u].size() == 1u) ? static_cast<int32_t>(reduced_succs[u][0]) : -1;
                    if (my_single_succ >= 0) {
                        for (uint32_t sl = pool_lo; sl < pool_hi; ++sl) {
                            if (slot_count[sl] > 0u &&
                                slot_pending_readers[sl] > 0u &&
                                slot_single_succ[sl] == my_single_succ &&
                                static_cast<uint32_t>(slot_count[sl]) + nd.active <= kHwMaxSobCount &&
                                is_dom_waited_for_k(sl)) {
                                chosen = static_cast<int32_t>(sl);
                                break;
                            }
                        }
                    }
                    // Priority 1: Reuse already-dominated slot with ZERO unread concurrent consumers.
                    if (chosen < 0) {
                        for (uint32_t sl = pool_lo; sl < pool_hi; ++sl) {
                            if (slot_count[sl] > 0u &&
                                static_cast<uint32_t>(slot_count[sl]) + nd.active <= kHwMaxSobCount &&
                                slot_pending_readers[sl] == 0u &&
                                is_dom_for_k(sl)) {
                                chosen = static_cast<int32_t>(sl);
                                break;
                            }
                        }
                    }
                    // Priority 2: Allocate a fresh unused slot from the 24-SOB pool (zero wait, zero spoof!).
                    if (chosen < 0) {
                        for (uint32_t sl = pool_lo; sl < pool_hi; ++sl) {
                            if (slot_count[sl] == 0u) {
                                chosen = static_cast<int32_t>(sl);
                                break;
                            }
                        }
                    }
                    // Priority 3: All 16 TPC (or 8 MME) slots simultaneously live -> reuse dominated or retire oldest.
                    if (chosen < 0) {
                        for (uint32_t sl = pool_lo; sl < pool_hi; ++sl) {
                            if (static_cast<uint32_t>(slot_count[sl]) + nd.active <= kHwMaxSobCount &&
                                is_dom_for_k(sl)) {
                                chosen = static_cast<int32_t>(sl);
                                break;
                            }
                        }
                    }
                    if (chosen < 0) {
                        int32_t oldest_op = std::numeric_limits<int32_t>::max();
                        for (uint32_t sl = pool_lo; sl < pool_hi; ++sl) {
                            if (static_cast<uint32_t>(slot_count[sl]) + nd.active <= kHwMaxSobCount &&
                                slot_last_op[sl] < oldest_op) {
                                oldest_op = slot_last_op[sl];
                                chosen = static_cast<int32_t>(sl);
                            }
                        }
                        if (chosen < 0) {
                            sob_alloc_ok = false;
                            break;
                        }
                        const uint32_t rsl = static_cast<uint32_t>(chosen);
                        if ((wait_mask & (1u << rsl)) == 0u) {
                            wait_mask |= (1u << rsl);
                            for (uint32_t le = 0u; le < lim_e; ++le) {
                                if ((nd.eng_mask & (1u << le)) == 0u) continue;
                                if (slot_count[rsl] > eng_waited[base_e + le][rsl]) {
                                    vc_merge(cur_vc[le], slot_vc[rsl]);
                                }
                            }
                            will_emit_wait = compute_will_wait(wait_mask);
                        }
                    }
                    sig_sl = static_cast<uint32_t>(chosen);
                }

                // 4C. Commit hardware watermark & vector-clock state for op k.
                uint32_t waited_slots_now = 0u;
                for (uint32_t le = 0u; le < lim_e; ++le) {
                    if ((nd.eng_mask & (1u << le)) == 0u) continue;
                    const uint32_t ge_id = base_e + le;
                    VecClk v = eng_vc[ge_id];
                    for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
                        if (((wait_mask & (1u << sl)) != 0u) && slot_count[sl] > eng_waited[ge_id][sl]) {
                            vc_merge(v, slot_vc[sl]);
                            eng_waited[ge_id][sl] = slot_count[sl];
                            waited_slots_now |= (1u << sl);
                        }
                    }
                    v[ge_id] = static_cast<int32_t>(k);
                    eng_vc[ge_id] = v;
                }
                for (uint32_t sl = 0u; sl < kTotalSobSlots; ++sl) {
                    if ((waited_slots_now & (1u << sl)) != 0u) {
                        vc_merge(slot_waited_max_before[sl], slot_max_before[sl]);
                        slot_single_succ[sl] = -1; // Once waited, no new op may co-signal this wave!
                    }
                }
                if (do_signal) {
                    const bool was_fresh_wave = (slot_pending_readers[sig_sl] == 0u);
                    slot_count[sig_sl] = static_cast<uint16_t>(slot_count[sig_sl] + nd.active);
                    slot_last_op[sig_sl] = static_cast<int32_t>(k);
                    slot_pending_readers[sig_sl] += num_succs[k];
                    if (was_fresh_wave) {
                        slot_single_succ[sig_sl] =
                            (reduced_succs[u].size() == 1u) ? static_cast<int32_t>(reduced_succs[u][0]) : -1;
                    } else if (reduced_succs[u].size() != 1u ||
                               static_cast<int32_t>(reduced_succs[u][0]) != slot_single_succ[sig_sl]) {
                        slot_single_succ[sig_sl] = -1;
                    }
                    for (uint32_t le = 0u; le < lim_e; ++le) {
                        if ((nd.eng_mask & (1u << le)) == 0u) continue;
                        const uint32_t ge_id = base_e + le;
                        vc_merge(slot_vc[sig_sl], eng_vc[ge_id]);
                        slot_max_before[sig_sl][ge_id] = static_cast<int32_t>(k);
                    }
                    op_sig_slot[k]   = sig_sl;
                    op_did_signal[k] = true;
                }

                ge::ChainOpSpec sp = nd.ro->spec;
                sp.wait_before     = ge::ChainBarrierMode::kNone;
                sp.signal_after    = do_signal;
                sp.flags          |= ge::kChainOpExplicitSobSlots;
                sp.wait_sob_mask   = wait_mask;
                sp.signal_sob_slot = static_cast<uint8_t>(nd.is_mme ? (sig_sl - kNumTpcSobSlots) : sig_sl);
                if (!nd.is_mme) {
                    sp.tpc_start_engine = static_cast<uint8_t>(nd.start_eng);
                    sp.flags |= ge::kChainOpExplicitTpcStart;
                }
                if (nd.is_mme) detail::stamp_mme_b2b_footprint(sp, nd.fp);
                dag.ops.push_back(std::move(sp));
                dag.footprints.push_back(nd.fp);
                dag.bar_of_op.push_back(nd.orig_bar);
                dag_wms.push_back(nd.ro->write_tensor_mask);
                dag_opqs.push_back(nd.ro->opaque_memory);
            }

            if (sob_alloc_ok) {
                const VerifyResult vr = verify_chain_schedule(
                    dag.ops, dag.footprints, dag.bar_of_op,
                    eff_n_tpc, eff_n_mme, /*rotate_single_box_tpc=*/false, true, /*reject_any_spoofable_mon=*/true);
                if (vr.ok) {
                    uint32_t used_cnt = 0u;
                    for (uint16_t c : vr.final_sob) {
                        if (c > 0u) ++used_cnt;
                    }
                    // Wave 24 T1-03: Post-Pass-4 O(1) adaptive cost-model guard (bypassed only via force_dag_overlap).
                    if (!cfg.force_dag_overlap) {
                        const DagGuardFallbackReason greason = evaluate_dag_cost_guard(
                            N, vr.new_overlap_ops, vr.mon_arm_slots, base.baseline_mon_arms, used_cnt, cfg.dag_guard);
                        if (greason != DagGuardFallbackReason::kNone) {
                            base.dag_guard_rejected        = true;
                            base.dag_guard_fallback_reason = greason;
                            base.dag_new_overlap_ops       = vr.new_overlap_ops;
                            maybe_apply_auto_sram(base, base_wms, base_opqs, /*linear_reach=*/true);
                            return base;
                        }
                    }
                    dag.used_dag_overlap     = true;
                    dag.used_dep_waits       = true;
                    dag.use_mme_epoch_patch  = false;
                    dag.emitted_op_waits     = vr.op_waits;
                    dag.emitted_mon_arms     = vr.mon_arm_slots;
                    dag.emitted_signals      = vr.signal_ops;
                    dag.sim_sob              = vr.final_sob;
                    dag.dag_concurrent_pairs = vr.concurrent_mme_tpc_pairs;
                    dag.dag_new_overlap_ops  = vr.new_overlap_ops;
                    dag.dag_sobs_used        = used_cnt;
                    maybe_apply_auto_sram(dag, dag_wms, dag_opqs, /*linear_reach=*/false);
                    return dag;
                }
            }
            // Fail closed to verified baseline if anything failed.
            base.dep_fell_back = true;
            maybe_apply_auto_sram(base, base_wms, base_opqs, /*linear_reach=*/true);
            return base;
        }

        if (!cfg.enable_dependency_waits) {
            maybe_apply_auto_sram(base, base_wms, base_opqs, /*linear_reach=*/true);
            return base;
        }

        // ---- Fable Wave 2 #11: Conservative VA-range dependency-based wait schedule ----
        PlannedSegment dep{};
        dep.rotated_single_box = base.rotated_single_box;
        dep.baseline_op_waits  = base.baseline_op_waits;
        dep.baseline_mon_arms  = base.baseline_mon_arms;
        dep.baseline_signals   = base.baseline_signals;
        dep.ops.reserve(base.ops.size());
        dep.footprints.reserve(base.ops.size());
        dep.bar_of_op.reserve(base.ops.size());
        std::vector<uint32_t> dep_wms;
        std::vector<bool>     dep_opqs;
        dep_wms.reserve(base.ops.size());
        dep_opqs.reserve(base.ops.size());

        // Track per-engine satisfied barrier index for TPC (`tpc_bar`) and MME (`mme_bar`),
        // plus cumulative prefix watermarks guaranteed whenever a class's shared SOB reaches
        // the barrier-entry snapshot (any signaling op in <= bi blocks that class's SOB).
        struct EngWatermark { int32_t tpc_bar = -1; int32_t mme_bar = -1; };
        std::array<EngWatermark, kMaxVerifyEngines> eng_wm{};
        EngWatermark prefix_tpc_wm{-1, -1};
        EngWatermark prefix_mme_wm{-1, -1};

        struct PriorRec {
            uint32_t              bar_idx  = 0u;
            bool                  is_mme   = false;
            uint32_t              eng_mask = 0u;
            const OpMemFootprint* fp       = nullptr;
        };
        std::vector<PriorRec> prior_ops;
        prior_ops.reserve(base.ops.size());

        for (size_t bi = 0u; bi < bars.size(); ++bi) {
            const auto& bl = bars[bi];
            if (bl.cm == 0u) continue;

            const EngWatermark entry_tpc_wm = prefix_tpc_wm;
            const EngWatermark entry_mme_wm = prefix_mme_wm;

            // Compute minimal per-op wait `(kNone / kWaitTpc / kWaitMme / kWaitAll)` accounting
            // for transitive dominance through `entry_tpc_wm` and `entry_mme_wm` (so waiting on
            // `kWaitMme` does NOT also emit a redundant `kWaitTpc` for an older TPC op already
            // transitively completed before the latest MME barrier, and vice versa).
            auto compute_class_waits = [&](const std::vector<PlacedOp>& lst, bool is_mme,
                                           std::vector<ge::ChainBarrierMode>& out_w,
                                           bool& any_wt, bool& any_wm) {
                out_w.assign(lst.size(), ge::ChainBarrierMode::kNone);
                any_wt = false;
                any_wm = false;
                const uint32_t base_e = is_mme ? kMaxVerifyTpc : 0u;
                const uint32_t lim_e  = is_mme ? eff_n_mme : eff_n_tpc;
                std::array<EngWatermark, kMaxVerifyEngines> cur_wm = eng_wm;
                std::array<int32_t, kMaxVerifyTpc> req_t{};
                std::array<int32_t, kMaxVerifyTpc> req_m{};

                for (size_t i = 0u; i < lst.size(); ++i) {
                    const auto& po = lst[i];
                    req_t.fill(-1);
                    req_m.fill(-1);
                    for (const auto& pr : prior_ops) {
                        if (!detail::footprints_conflict(*pr.fp, po.fp)) continue;
                        const int32_t pbi = static_cast<int32_t>(pr.bar_idx);
                        for (uint32_t le = 0u; le < lim_e; ++le) {
                            const uint32_t lbit = (1u << le);
                            if ((po.eng_mask & lbit) == 0u) continue;
                            // Producer ran solely on this exact same engine -> ordered by QMAN FIFO `NOP EB=1`.
                            if (pr.is_mme == is_mme && pr.eng_mask == lbit) continue;
                            if (pr.is_mme) {
                                if (pbi > req_m[le]) req_m[le] = pbi;
                            } else {
                                if (pbi > req_t[le]) req_t[le] = pbi;
                            }
                        }
                    }

                    auto satisfies = [&](bool wt, bool wm) noexcept -> bool {
                        if (wt && entry_tpc_wm.tpc_bar < 0) return false;
                        if (wm && entry_mme_wm.mme_bar < 0) return false;
                        const int32_t add_t = std::max(wt ? entry_tpc_wm.tpc_bar : -1,
                                                       wm ? entry_mme_wm.tpc_bar : -1);
                        const int32_t add_m = std::max(wt ? entry_tpc_wm.mme_bar : -1,
                                                       wm ? entry_mme_wm.mme_bar : -1);
                        for (uint32_t le = 0u; le < lim_e; ++le) {
                            if ((po.eng_mask & (1u << le)) == 0u) continue;
                            const auto& ew = cur_wm[base_e + le];
                            if (req_t[le] > std::max(ew.tpc_bar, add_t)) return false;
                            if (req_m[le] > std::max(ew.mme_bar, add_m)) return false;
                        }
                        return true;
                    };

                    bool choose_t = false, choose_m = false;
                    if (!satisfies(false, false)) {
                        const bool ok_t = satisfies(true, false);
                        const bool ok_m = satisfies(false, true);
                        if (ok_t && !ok_m) {
                            choose_t = true;
                        } else if (!ok_t && ok_m) {
                            choose_m = true;
                        } else if (ok_t && ok_m) {
                            // Both single-class waits suffice; prefer the earlier completed barrier.
                            if (entry_mme_wm.mme_bar < entry_tpc_wm.tpc_bar) choose_m = true;
                            else                                             choose_t = true;
                        } else {
                            choose_t = true;
                            choose_m = true;
                        }
                    }

                    out_w[i] = detail::combine_wait(ge::ChainBarrierMode::kNone, choose_t, choose_m);
                    if (choose_t) any_wt = true;
                    if (choose_m) any_wm = true;
                    for (uint32_t le = 0u; le < lim_e; ++le) {
                        if ((po.eng_mask & (1u << le)) == 0u) continue;
                        auto& ew = cur_wm[base_e + le];
                        if (choose_t) {
                            ew.tpc_bar = std::max(ew.tpc_bar, entry_tpc_wm.tpc_bar);
                            ew.mme_bar = std::max(ew.mme_bar, entry_tpc_wm.mme_bar);
                        }
                        if (choose_m) {
                            ew.mme_bar = std::max(ew.mme_bar, entry_mme_wm.mme_bar);
                            ew.tpc_bar = std::max(ew.tpc_bar, entry_mme_wm.tpc_bar);
                        }
                    }
                }
            };

            std::vector<ge::ChainBarrierMode> tpc_w, mme_w;
            bool t_wt = false, t_wm = false, m_wt = false, m_wm = false;
            compute_class_waits(bl.tpc_l, false, tpc_w, t_wt, t_wm);
            compute_class_waits(bl.mme_l, true,  mme_w, m_wt, m_wm);

            // Emit order inside barrier `bi`: avoid placing an un-waited signaler ahead of a
            // same-barrier waiter on that class whenever possible.
            const bool mme_first = (!bl.mme_l.empty() && !bl.tpc_l.empty()) &&
                                   ((m_wt && !t_wt) || (!t_wm && m_wt));

            bool first_in_bar = true;
            auto emit_cls = [&](const std::vector<PlacedOp>& lst,
                                const std::vector<ge::ChainBarrierMode>& ws,
                                bool is_mme) {
                const uint32_t base_e = is_mme ? kMaxVerifyTpc : 0u;
                const uint32_t lim_e  = is_mme ? eff_n_mme : eff_n_tpc;
                for (size_t i = 0u; i < lst.size(); ++i) {
                    const auto& po = lst[i];
                    ge::ChainOpSpec sp = po.ro->spec;
                    sp.wait_before  = ws[i];
                    sp.signal_after = true;
                    if (!is_mme) {
                        sp.tpc_start_engine = static_cast<uint8_t>(po.start_eng);
                        sp.flags |= ge::kChainOpExplicitTpcStart;
                    }
                    if (!first_in_bar) {
                        // Native pre-barrier epoch wait inside `prepare_chain` (zero D2H patch!).
                        sp.flags |= ge::kChainOpSameGroupAsPrev;
                    }
                    first_in_bar = false;

                    const bool wt = (ws[i] == ge::ChainBarrierMode::kWaitTpc ||
                                     ws[i] == ge::ChainBarrierMode::kWaitAll);
                    const bool wm = (ws[i] == ge::ChainBarrierMode::kWaitMme ||
                                     ws[i] == ge::ChainBarrierMode::kWaitAll);
                    for (uint32_t le = 0u; le < lim_e; ++le) {
                        if ((po.eng_mask & (1u << le)) == 0u) continue;
                        auto& ew = eng_wm[base_e + le];
                        if (wt && entry_tpc_wm.tpc_bar >= 0) {
                            ew.tpc_bar = std::max(ew.tpc_bar, entry_tpc_wm.tpc_bar);
                            ew.mme_bar = std::max(ew.mme_bar, entry_tpc_wm.mme_bar);
                        }
                        if (wm && entry_mme_wm.mme_bar >= 0) {
                            ew.mme_bar = std::max(ew.mme_bar, entry_mme_wm.mme_bar);
                            ew.tpc_bar = std::max(ew.tpc_bar, entry_mme_wm.tpc_bar);
                        }
                    }

                    if (is_mme) detail::stamp_mme_b2b_footprint(sp, po.fp);
                    dep.ops.push_back(std::move(sp));
                    dep.footprints.push_back(po.fp);
                    dep.bar_of_op.push_back(static_cast<uint32_t>(bi));
                    dep_wms.push_back(po.ro->write_tensor_mask);
                    dep_opqs.push_back(po.ro->opaque_memory);
                }
            };

            if (mme_first) {
                emit_cls(bl.mme_l, mme_w, true);
                emit_cls(bl.tpc_l, tpc_w, false);
            } else {
                emit_cls(bl.tpc_l, tpc_w, false);
                emit_cls(bl.mme_l, mme_w, true);
            }

            // Advance cumulative prefix watermarks: waiting on a class's SOB completes after
            // EVERY signaling op in that class up through barrier `bi`.
            if (!bl.tpc_l.empty()) {
                prefix_tpc_wm.tpc_bar = std::max(prefix_tpc_wm.tpc_bar, static_cast<int32_t>(bi));
                for (const auto& po : bl.tpc_l) {
                    for (uint32_t le = 0u; le < eff_n_tpc; ++le) {
                        if ((po.eng_mask & (1u << le)) == 0u) continue;
                        prefix_tpc_wm.mme_bar = std::max(prefix_tpc_wm.mme_bar, eng_wm[le].mme_bar);
                    }
                }
            }
            if (!bl.mme_l.empty()) {
                prefix_mme_wm.mme_bar = std::max(prefix_mme_wm.mme_bar, static_cast<int32_t>(bi));
                for (const auto& po : bl.mme_l) {
                    for (uint32_t le = 0u; le < eff_n_mme; ++le) {
                        if ((po.eng_mask & (1u << le)) == 0u) continue;
                        prefix_mme_wm.tpc_bar = std::max(prefix_mme_wm.tpc_bar, eng_wm[kMaxVerifyTpc + le].tpc_bar);
                    }
                }
            }

            for (const auto& po : bl.tpc_l) {
                prior_ops.push_back(PriorRec{static_cast<uint32_t>(bi), false, po.eng_mask, &po.fp});
            }
            for (const auto& po : bl.mme_l) {
                prior_ops.push_back(PriorRec{static_cast<uint32_t>(bi), true, po.eng_mask, &po.fp});
            }
        }

        // Redundant signal elision helper: checks whether non-waiting op `q` has EVERY active engine
        // covered by a later same-class op BEFORE any cross-barrier conflicting op `c` executes
        // (unlocks `a_winj`/`m_winj` zero-spoof `kNone` without extra SOB slots!).
        const size_t N = dep.ops.size();
        size_t last_tpc_op = N, last_mme_op = N;
        std::vector<uint32_t> op_masks(N, 0u);
        for (size_t i = 0u; i < N; ++i) {
            if (dep.ops[i].engine_group == ge::kScalGroupTpc) {
                last_tpc_op = i;
                uint32_t cur = 0u;
                op_masks[i] = ge::assign_chain_tpc_engines(dep.ops[i], eff_n_tpc, want_rot, cur).engine_mask;
            } else {
                last_mme_op = i;
                op_masks[i] = detail::mme_engine_mask_of(dep.ops[i], eff_n_mme);
            }
        }
        auto can_drop_signal = [&](size_t q) -> bool {
            const auto& op = dep.ops[q];
            if (op.wait_before != ge::ChainBarrierMode::kNone) return false; // internal S5 P1-1 requires signal
            const bool is_mme = (op.engine_group == ge::kScalGroupMme);
            if ((is_mme && q == last_mme_op) || (!is_mme && q == last_tpc_op)) return false;
            const uint32_t need_mask = op_masks[q];
            if (need_mask == 0u) return false;
            uint32_t covered = 0u;
            for (size_t j = q + 1u; j < N; ++j) {
                if (dep.bar_of_op[j] != dep.bar_of_op[q] &&
                    detail::footprints_conflict(dep.footprints[q], dep.footprints[j])) {
                    // Consumer reached: safe only if EVERY engine of `q` already signaled via a later op!
                    return (need_mask & ~covered) == 0u;
                }
                if ((dep.ops[j].engine_group == op.engine_group) && dep.ops[j].signal_after) {
                    covered |= op_masks[j];
                }
            }
            return (need_mask & ~covered) == 0u;
        };
        // Iterate backwards (internal P2-7) so `can_drop_signal(q)` sees final `signal_after`
        // state of all later ops `j > q` in one pass (avoids wasted repair iterations).
        for (size_t q = N; q-- > 0u; ) {
            if (can_drop_signal(q)) {
                dep.ops[q].signal_after = false;
            }
        }

        // Exact compile-time verification & bounded repair loop (zero-race guarantee!).
        const size_t max_repairs = N * 3u + 16u;
        VerifyResult vr{};
        for (size_t iter = 0u; iter <= max_repairs; ++iter) {
            vr = verify_chain_schedule(dep.ops, dep.footprints, dep.bar_of_op,
                                       eff_n_tpc, eff_n_mme, /*rotate_single_box_tpc=*/false, true, true);
            if (vr.ok) break;
            if (iter == max_repairs) break;

            if (vr.kind == VerifyFailKind::kSobSpoof) {
                const size_t q = vr.op_b;
                const bool slot_is_mme = (vr.slot >= kNumTpcSobSlots);
                if (q < N) {
                    if (dep.ops[q].signal_after && can_drop_signal(q)) {
                        dep.ops[q].signal_after = false;
                    } else {
                        const auto nw = detail::combine_wait(dep.ops[q].wait_before, !slot_is_mme, slot_is_mme);
                        if (nw != dep.ops[q].wait_before) {
                            dep.ops[q].wait_before = nw;
                            dep.ops[q].signal_after = true;
                        } else if ((dep.ops[q].flags & ge::kChainOpSameGroupAsPrev) != 0u) {
                            dep.ops[q].flags &= static_cast<uint8_t>(~ge::kChainOpSameGroupAsPrev);
                        } else {
                            // Unrepairable without full reorder -> bail out to baseline fallback.
                            break;
                        }
                    }
                } else {
                    break;
                }
            } else if (vr.kind == VerifyFailKind::kDataHazard) {
                const size_t p = vr.op_a;
                const size_t c = vr.op_b;
                if (p < N && c < N) {
                    const bool p_is_mme = (dep.ops[p].engine_group == ge::kScalGroupMme);
                    bool changed = false;
                    if (!dep.ops[p].signal_after) {
                        dep.ops[p].signal_after = true;
                        changed = true;
                    }
                    const auto nw = detail::combine_wait(dep.ops[c].wait_before, !p_is_mme, p_is_mme);
                    if (nw != dep.ops[c].wait_before) {
                        dep.ops[c].wait_before = nw;
                        dep.ops[c].signal_after = true;
                        changed = true;
                    }
                    if (!changed && (dep.ops[c].flags & ge::kChainOpSameGroupAsPrev) != 0u) {
                        dep.ops[c].flags &= static_cast<uint8_t>(~ge::kChainOpSameGroupAsPrev);
                        changed = true;
                    }
                    if (!changed) break;
                } else {
                    break;
                }
            } else if (vr.kind == VerifyFailKind::kTailResetRace) {
                if (vr.op_a < N && !dep.ops[vr.op_a].signal_after) {
                    dep.ops[vr.op_a].signal_after = true;
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        if (!vr.ok) {
            base.dep_fell_back = true;
            maybe_apply_auto_sram(base, base_wms, base_opqs, /*linear_reach=*/true);
            return base;
        }
        dep.used_dep_waits      = true;
        dep.use_mme_epoch_patch = false; // Handled natively via `kChainOpSameGroupAsPrev`
        dep.emitted_op_waits    = vr.op_waits;
        dep.emitted_mon_arms    = vr.mon_arm_slots;
        dep.emitted_signals     = vr.signal_ops;
        dep.sim_sob             = vr.final_sob;
        maybe_apply_auto_sram(dep, dep_wms, dep_opqs, /*linear_reach=*/false);
        return dep;
    }

public:
    // BarrierVec items expose `.ops` (vector<const ge::PreparedLaunch*>) and `.eng_mask` (bit 2 = EDMA).
    template <typename BarrierVec>
    bool compile_ccb(ge::DirectScalCard& card, const BarrierVec& staged_barriers,
                     const CompileConfig& cfg, std::vector<uint8_t>& out_pkt,
                     uint32_t& out_barriers, OwnedChainBundle& out_bundle,
                     std::string* err_msg = nullptr) const {
        static constexpr uint8_t kAll[4] = {ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr};
        static constexpr uint8_t kTwo[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};
        const auto t0 = std::chrono::steady_clock::now();
        free_bundle(card, out_bundle);

        ge::ChainBuildOptions opts = cfg.chain_opts;
        opts.in_chain_sob_reset    = true;  // Mandatory for race-free multi-segment & async pipelining.
        opts.rotate_single_box_tpc = false; // Adapter pins every TPC op via `kChainOpExplicitTpcStart`.
        ge::CommandStreamBuilder ccb;
        ccb.set_command_alignment(cfg.cmd_align);
        uint64_t lb_tpc = 0ULL, lb_mme = 0ULL, lb_edma = 0ULL, last_isa = 0ULL;
        AdapterStats st{};

        auto set_base = [&](uint8_t g, uint64_t va, uint64_t& lb) {
            if (lb != va) { ccb.emit_update_recipe_base0(va, &g, 1u); lb = va; }
        };
        auto emit_raw = [&](const std::vector<const ge::PreparedLaunch*>& ops, uint8_t emask) -> bool {
            const bool two = ((emask & 4u) == 0u) && cfg.use_two_grp;
            const uint8_t* grps = two ? kTwo : kAll;
            const uint8_t ngrps = two ? 2u : 4u;
            ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(cfg.cg_index),
                                      two ? cfg.two_target : cfg.all_target, grps, ngrps, true, true, 1u, false);
            for (const auto* pl : ops) {
                if (!pl) continue;
                uint16_t sc = pl->static_chunks;
                if (pl->engine_group == ge::kScalGroupTpc) {
                    const bool cold = !cfg.always_warm_icache && (!pl->tpc_kernel_va || last_isa != pl->tpc_kernel_va);
                    if (!cold && pl->warm_static_chunks) sc = pl->warm_static_chunks;
                    set_base(pl->engine_group, pl->exec_dev_va, lb_tpc);
                    if (pl->tpc_kernel_va) last_isa = pl->tpc_kernel_va;
                } else {
                    set_base(pl->engine_group, pl->exec_dev_va,
                             pl->engine_group == ge::kScalGroupEdma ? lb_edma : lb_mme);
                }
                ccb.emit_dispatch_ecb_v3(pl->engine_group, pl->dyn_core_addr, sc,
                                         pl->single_static, pl->single_dynamic, pl->eng_offset_chunks);
            }
            ccb.emit_dispatch_barrier(grps, ngrps);
            ++st.outer_barriers; ++st.fallback_barriers;
            return !ccb.has_error();
        };

        std::vector<size_t> seg_idx;
        uint32_t seg_tpc = 0u, seg_mme = 0u, chained_bars = 0u;
        auto flush_seg = [&]() -> bool {
            if (seg_idx.empty()) return true;
            if (seg_idx.size() < std::max(1u, cfg.min_barriers_to_chain)) {
                for (size_t idx : seg_idx) {
                    if (!emit_raw(staged_barriers[idx].ops, staged_barriers[idx].eng_mask)) {
                        free_bundle(card, out_bundle);
                        return false;
                    }
                }
                seg_idx.clear(); seg_tpc = seg_mme = 0u;
                return true;
            }

            // Ensure `chain_sync_` is initialized BEFORE planning segment 0 so `chain_num_tpc()` /
            // `chain_num_mme()` return the exact SCAL `numEngines` used by `prepare_chain` (internal P1-1).
            if (!card.init_chain_sync(err_msg)) { free_bundle(card, out_bundle); return false; }
            const uint32_t eff_n_tpc = card.chain_num_tpc();
            const uint32_t eff_n_mme = card.chain_num_mme();
            if (eff_n_tpc == 0u || eff_n_tpc > kMaxVerifyTpc ||
                eff_n_mme == 0u || eff_n_mme > kMaxVerifyMme) {
                if (err_msg) *err_msg = "Invalid chain engine count from DirectScalCard::chain_num_{tpc,mme}()";
                free_bundle(card, out_bundle);
                return false;
            }

            PlannedSegment ps = plan_segment(staged_barriers, seg_idx, cfg, eff_n_tpc, eff_n_mme);
            st.elided_self_waits      += ps.elided_self_waits;
            st.rotated_single_box_ops += ps.rotated_single_box;
            st.baseline_op_waits      += ps.baseline_op_waits;
            st.emitted_op_waits       += ps.emitted_op_waits;
            st.baseline_mon_arms      += ps.baseline_mon_arms;
            st.emitted_mon_arms       += ps.emitted_mon_arms;
            if (ps.baseline_op_waits > ps.emitted_op_waits) {
                st.dep_elided_op_waits += (ps.baseline_op_waits - ps.emitted_op_waits);
            }
            if (ps.baseline_mon_arms > ps.emitted_mon_arms) {
                st.dep_elided_mon_arms += (ps.baseline_mon_arms - ps.emitted_mon_arms);
            }
            if (ps.baseline_signals > ps.emitted_signals) {
                st.dep_elided_signals += (ps.baseline_signals - ps.emitted_signals);
            }
            if (ps.dep_fell_back) ++st.dep_verifier_fallbacks;
            st.dag_reordered_ops    += ps.dag_reordered_ops;
            st.dag_sobs_used         = std::max(st.dag_sobs_used, ps.dag_sobs_used);
            st.dag_concurrent_pairs += ps.dag_concurrent_pairs;
            st.dag_new_overlap_ops  += ps.dag_new_overlap_ops;
            if (ps.dag_guard_rejected) {
                ++st.dag_guard_fallbacks;
                st.dag_guard_fallback_reason = ps.dag_guard_fallback_reason;
            }
            st.sram_promoted_groups   += ps.sram_promoted_groups;
            st.sram_skipped_groups    += ps.sram_skipped_groups;
            st.sram_peak_bytes_used    = std::max(st.sram_peak_bytes_used, ps.sram_peak_bytes_used);
            st.sram_hbm_traffic_saved += ps.sram_hbm_traffic_saved;

            ge::PreparedChain ch{};
            if (!card.prepare_chain(ps.ops, ch, opts, err_msg)) { free_bundle(card, out_bundle); return false; }
            banz::chaintrace::trace_prepared_segment(ps.ops);
            if (ps.use_mme_epoch_patch && ch.has_mme()) {
                st.epoch_patched_waits += detail::apply_mme_epoch_patches(card, ch, ps.exp_mon, ps.sim_sob);
            }

            const uint8_t* grps = cfg.use_two_grp ? kTwo : kAll;
            const uint8_t ngrps = cfg.use_two_grp ? 2u : 4u;
            ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(cfg.cg_index),
                                      cfg.use_two_grp ? cfg.two_target : cfg.all_target, grps, ngrps, true, true, 1u, false);
            if (ch.has_tpc()) {
                set_base(ge::kScalGroupTpc, ch.tpc_exec_dev_va, lb_tpc);
                ccb.emit_dispatch_ecb_v3(ge::kScalGroupTpc, ch.tpc_dyn_core_addr, ch.tpc_stat_chunks,
                                         ch.tpc_single_static, true, ch.tpc_eng_off_chunks);
                last_isa = 0ULL;
            }
            if (ch.has_mme()) {
                set_base(ge::kScalGroupMme, ch.mme_exec_dev_va, lb_mme);
                ccb.emit_dispatch_ecb_v3(ge::kScalGroupMme, ch.mme_dyn_core_addr, ch.mme_stat_chunks,
                                         ch.mme_single_static, true, ch.mme_eng_off_chunks);
            }
            ccb.emit_dispatch_barrier(grps, ngrps);
            ++st.outer_barriers; ++st.chain_segments;
            st.chained_ops += ch.op_count; st.chained_tpc_ops += ch.tpc_op_count;
            st.chained_mme_ops += ch.mme_op_count; st.inner_barriers += ch.barrier_count;
            st.mme_eb_emitted += ch.mme_eb_emitted; st.mme_eb_elided += ch.mme_eb_elided;
            st.mme_eb_deferred += ch.mme_eb_deferred;
            st.max_seg_tpc_sigs = std::max(st.max_seg_tpc_sigs, seg_tpc);
            st.max_seg_mme_sigs = std::max(st.max_seg_mme_sigs, seg_mme);
            st.chain_hbm_bytes += static_cast<uint64_t>(ch.tpc_image_bytes) + ch.mme_image_bytes;
            out_bundle.chains.push_back(std::move(ch));
            seg_idx.clear(); seg_tpc = seg_mme = 0u;
            if (ccb.has_error()) {
                free_bundle(card, out_bundle);
                return false;
            }
            return true;
        };

        for (size_t i = 0; i < staged_barriers.size(); ++i) {
            const auto& pb = staged_barriers[i];
            bool ok = (!cfg.max_chained_barriers || chained_bars < cfg.max_chained_barriers) &&
                      ((pb.eng_mask & 4u) == 0u) && !pb.ops.empty();
            uint32_t bt = 0u, bm = 0u;
            if (ok) {
                for (const auto* pl : pb.ops) {
                    if (!pl) continue;
                    auto it = reg_.find(pl);
                    if (it == reg_.end()) {
                        ok = false;
                        ++st.unregistered_raw_ops;
                    } else if (ok) {
                        (it->second.spec.engine_group == ge::kScalGroupMme ? bm : bt) += it->second.active_engines;
                    }
                }
            }
            if (!ok) {
                if (!flush_seg() || !emit_raw(pb.ops, pb.eng_mask)) { free_bundle(card, out_bundle); return false; }
                continue;
            }
            if (!seg_idx.empty() && (seg_tpc + bt > cfg.max_tpc_sigs_per_seg || seg_mme + bm > cfg.max_mme_sigs_per_seg))
                if (!flush_seg()) return false;
            seg_idx.push_back(i); seg_tpc += bt; seg_mme += bm; ++chained_bars;
        }
        if (!flush_seg()) return false;
        ccb.pad_to_256();
        if (ccb.has_error()) { free_bundle(card, out_bundle); if (err_msg) *err_msg = "CCB overflow"; return false; }
        st.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out_bundle.stats = st; out_pkt = ccb.bytes(); out_barriers = st.outer_barriers;
        return true;
    }

private:
    std::unordered_map<const ge::PreparedLaunch*, RegisteredOp> reg_;
};

} // namespace banz_pchain
