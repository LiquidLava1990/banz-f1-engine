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
//   vector-clock happens-before + Gaudi 2 shared-SOB non-spoofing + Opus S5 P1-1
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
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz_pchain {

// Leave 4,767 headroom below Gaudi 2's 15-bit SOB counter cap (32,767).
inline constexpr uint32_t kSafeMaxSobSignalsPerSeg = 28000u;
inline constexpr uint16_t kHwMaxSobCount           = 32700u;
inline constexpr uint32_t kMaxVerifyTpc            = 24u;
inline constexpr uint32_t kMaxVerifyMme            = 2u;
inline constexpr uint32_t kMaxVerifyEngines        = kMaxVerifyTpc + kMaxVerifyMme; // 26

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
    uint32_t       slot               = 0u; // SOB slot index (0..5) for spoof/overflow
    uint32_t       op_waits           = 0u; // ops with >= 1 emitted MON_ARM+FENCE3
    uint32_t       mon_arm_slots      = 0u; // per-op distinct SOB-slot waits (1 for T/M, 2 for TM)
    uint32_t       eng_mon_arms       = 0u; // total per-engine MON_ARM+FENCE3 emissions
    uint32_t       signal_ops         = 0u; // ops that actually emit SOB +1 signals
    std::array<uint16_t, 6> final_sob{};
    std::string    reason;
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
                                            uint32_t write_tensor_mask = 0xFFFFFFFFu,
                                            bool opaque_memory = false,
                                            uint64_t ignore_dummy_va = 0ULL) {
    OpMemFootprint fp{};
    if (opaque_memory || p.tensors.empty() || p.tensors.size() > 16u) {
        fp.unknown = true;
        return fp;
    }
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
        if ((write_tensor_mask & (1u << ti)) != 0u) {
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

// Mirrors `DirectScalCard::prepare_chain` SOB/engine assignment verbatim.
inline bool trace_prepare_chain_semantics(const std::vector<ge::ChainOpSpec>& ops,
                                          uint32_t n_tpc,
                                          uint32_t n_mme,
                                          bool rotate_single_box_tpc,
                                          bool in_chain_sob_reset,
                                          std::vector<CompiledOpTrace>& out_trace,
                                          std::array<uint16_t, 6>& out_final_sob,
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

    std::array<std::array<uint16_t, 6>, kMaxVerifyEngines> waited{};
    for (auto& a : waited) a.fill(0u);
    std::array<uint16_t, 6> sob_counts{};
    std::array<uint16_t, 6> group_entry_sob{};
    uint32_t cur_tpc_slot = 0u;
    uint32_t cur_mme_slot = 4u;
    uint32_t tpc_group_cursor = 0u;

    for (size_t oi = 0u; oi < ops.size(); ++oi) {
        const auto& op = ops[oi];
        auto& tr = out_trace[oi];
        const bool explicit_same_grp = (op.flags & ge::kChainOpSameGroupAsPrev) != 0u;
        if (!explicit_same_grp) {
            group_entry_sob = sob_counts;
        }
        const bool any_prior_sob =
            std::any_of(sob_counts.begin(), sob_counts.end(), [](uint16_t v) { return v > 0u; });

        if (op.engine_group == ge::kScalGroupTpc) {
            tr.is_mme = false;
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

            const std::array<uint16_t, 6>& target = explicit_same_grp ? group_entry_sob : sob_counts;
            const bool wt = (op.wait_before == ge::ChainBarrierMode::kWaitTpc ||
                             op.wait_before == ge::ChainBarrierMode::kWaitAll);
            const bool wm = (op.wait_before == ge::ChainBarrierMode::kWaitMme ||
                             op.wait_before == ge::ChainBarrierMode::kWaitAll);

            bool any_will_wait = false;
            for (uint32_t t = 0u; t < n_tpc; ++t) {
                if ((tr.eng_mask & (1u << t)) == 0u) continue;
                if (wt) {
                    for (uint32_t sl = 0u; sl < 4u; ++sl) {
                        if (target[sl] > waited[t][sl]) {
                            any_will_wait = true;
                            tr.waits.push_back(CompiledOpTrace::MonWait{sl, target[sl], t, oi});
                            tr.wait_slot_mask |= (1u << sl);
                            waited[t][sl] = target[sl];
                        }
                    }
                }
                if (wm) {
                    for (uint32_t sl = 4u; sl < 6u; ++sl) {
                        if (target[sl] > waited[t][sl]) {
                            any_will_wait = true;
                            tr.waits.push_back(CompiledOpTrace::MonWait{sl, target[sl], t, oi});
                            tr.wait_slot_mask |= (1u << sl);
                            waited[t][sl] = target[sl];
                        }
                    }
                }
            }
            tr.do_signal = (op.signal_after ||
                            (in_chain_sob_reset && any_will_wait) ||
                            (in_chain_sob_reset && oi == last_tpc_idx && any_prior_sob)) &&
                           (tr.active_engs > 0u);
            if (tr.do_signal) {
                if (static_cast<uint32_t>(sob_counts[cur_tpc_slot]) + tr.active_engs > kHwMaxSobCount) {
                    if (cur_tpc_slot + 1u >= 4u) {
                        if (err_out) {
                            err_out->ok = false;
                            err_out->kind = VerifyFailKind::kSobOverflow;
                            err_out->op_a = oi;
                            err_out->slot = cur_tpc_slot;
                            err_out->reason = "TPC 4-SOB capacity exceeded";
                        }
                        return false;
                    }
                    ++cur_tpc_slot;
                }
                tr.sig_slot  = cur_tpc_slot;
                tr.sig_begin = sob_counts[cur_tpc_slot];
                sob_counts[cur_tpc_slot] = static_cast<uint16_t>(sob_counts[cur_tpc_slot] + tr.active_engs);
                tr.sig_end   = sob_counts[cur_tpc_slot];
            }
        } else {
            tr.is_mme = true;
            if (!explicit_same_grp) {
                tpc_group_cursor = 0u;
            }
            tr.eng_mask    = mme_engine_mask_of(op, n_mme);
            tr.active_engs = popcount_u32(tr.eng_mask);
            const std::array<uint16_t, 6>& target = explicit_same_grp ? group_entry_sob : sob_counts;
            const bool wt = (op.wait_before == ge::ChainBarrierMode::kWaitTpc ||
                             op.wait_before == ge::ChainBarrierMode::kWaitAll);
            const bool wm = (op.wait_before == ge::ChainBarrierMode::kWaitMme ||
                             op.wait_before == ge::ChainBarrierMode::kWaitAll);
            bool any_will_wait = false;
            for (uint32_t e = 0u; e < n_mme; ++e) {
                if ((tr.eng_mask & (1u << e)) == 0u) continue;
                const uint32_t ge_id = kMaxVerifyTpc + e;
                if (wt) {
                    for (uint32_t sl = 0u; sl < 4u; ++sl) {
                        if (target[sl] > waited[ge_id][sl]) {
                            any_will_wait = true;
                            tr.waits.push_back(CompiledOpTrace::MonWait{sl, target[sl], ge_id, oi});
                            tr.wait_slot_mask |= (1u << sl);
                            waited[ge_id][sl] = target[sl];
                        }
                    }
                }
                if (wm) {
                    for (uint32_t sl = 4u; sl < 6u; ++sl) {
                        if (target[sl] > waited[ge_id][sl]) {
                            any_will_wait = true;
                            tr.waits.push_back(CompiledOpTrace::MonWait{sl, target[sl], ge_id, oi});
                            tr.wait_slot_mask |= (1u << sl);
                            waited[ge_id][sl] = target[sl];
                        }
                    }
                }
            }
            tr.do_signal = (op.signal_after ||
                            (in_chain_sob_reset && any_will_wait) ||
                            (in_chain_sob_reset && oi == last_mme_idx && any_prior_sob)) &&
                           (tr.active_engs > 0u);
            if (tr.do_signal) {
                if (static_cast<uint32_t>(sob_counts[cur_mme_slot]) + tr.active_engs > kHwMaxSobCount) {
                    if (cur_mme_slot + 1u >= 6u) {
                        if (err_out) {
                            err_out->ok = false;
                            err_out->kind = VerifyFailKind::kSobOverflow;
                            err_out->op_a = oi;
                            err_out->slot = cur_mme_slot;
                            err_out->reason = "MME 2-SOB capacity exceeded";
                        }
                        return false;
                    }
                    ++cur_mme_slot;
                }
                tr.sig_slot  = cur_mme_slot;
                tr.sig_begin = sob_counts[cur_mme_slot];
                sob_counts[cur_mme_slot] = static_cast<uint16_t>(sob_counts[cur_mme_slot] + tr.active_engs);
                tr.sig_end   = sob_counts[cur_mme_slot];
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
                                        const std::array<uint16_t, 6>& slot_counts) {
    if (!ch.has_mme() || ch.mme_image_bytes == 0u) return 0u;
    uint32_t want_patch = 0u;
    for (uint32_t e = 0u; e < 2u; ++e) {
        for (const auto& em : exp[e]) {
            if (em.new_sod < em.old_sod) ++want_patch;
        }
    }
    if (want_patch == 0u) return 0u;

    std::array<uint16_t, 6> slot_sob{};
    std::array<bool, 6> slot_valid{};
    size_t ui = 0u;
    for (uint32_t sl = 0u; sl < 6u; ++sl) {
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
            if (em.slot >= 6u || !slot_valid[em.slot]) {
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
// Opus S5 P1-1 tail-reset verifier.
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
    std::array<std::vector<size_t>, 6> slot_sig_ops;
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
    std::array<std::vector<VecClk>, 6> slot_prefix_vc;
    for (uint32_t sl = 0u; sl < 6u; ++sl) {
        slot_prefix_vc[sl].resize(slot_sig_ops[sl].size() + 1u, neg1);
    }

    for (;;) {
        for (auto& c : eng_fifo) c = neg1;
        for (uint32_t sl = 0u; sl < 6u; ++sl) slot_prefix_vc[sl][0] = neg1;
        std::array<size_t, 6> slot_pos{};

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
            for (uint32_t lc = 0u; lc < c_lim; ++lc) {
                if ((tr[c].eng_mask & (1u << lc)) == 0u) continue;
                const size_t cev = static_cast<size_t>(op_vc_slot[c][c_base + lc]);
                const VecClk& cv = vc_start[cev];
                for (uint32_t lp = 0u; lp < p_lim; ++lp) {
                    if ((tr[p].eng_mask & (1u << lp)) == 0u) continue;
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

    // Opus S5 P1-1 tail SOB reset safety: every engine executing ANY MON_ARM must happen-before reset.
    const bool any_sob_used =
        std::any_of(res.final_sob.begin(), res.final_sob.end(), [](uint16_t v) { return v > 0u; });
    if (in_chain_sob_reset && any_sob_used) {
        const uint32_t reset_eng = (mme_cnt > 0u) ? kMaxVerifyTpc : 0u;
        VecClk tail_vc = eng_fifo[reset_eng];
        for (uint32_t sl = 0u; sl < 6u; ++sl) {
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
    std::array<uint16_t, 6> final_sob{};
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
        for (uint32_t sl = 0u; sl < 6u; ++sl) {
            if (final_sob[sl] > 0u) tk.waits.emplace_back(sl, final_sob[sl]);
        }
        queues[reset_eng].push_back(std::move(tk));
    }

    // Per-engine state: (task cursor, wait sub-index, running_exec flag).
    std::array<size_t, kMaxVerifyEngines> qpos{};
    std::array<size_t, kMaxVerifyEngines> wpos{};
    std::array<bool, kMaxVerifyEngines>   running{};
    std::array<uint16_t, 6>               hw_sob{};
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

struct PlannedSegment {
    std::vector<ge::ChainOpSpec>   ops;
    std::vector<OpMemFootprint>    footprints;
    std::vector<uint32_t>          bar_of_op;
    std::array<uint16_t, 6>        sim_sob{};
    std::array<std::vector<detail::ExpectedMonArm>, 2> exp_mon;
    bool                           use_mme_epoch_patch = false;
    bool                           used_dep_waits      = false;
    bool                           dep_fell_back       = false;
    uint32_t                       elided_self_waits   = 0u;
    uint32_t                       rotated_single_box  = 0u;
    uint32_t                       baseline_op_waits   = 0u;
    uint32_t                       emitted_op_waits    = 0u;
    uint32_t                       baseline_mon_arms   = 0u;
    uint32_t                       emitted_mon_arms    = 0u;
    uint32_t                       baseline_signals    = 0u;
    uint32_t                       emitted_signals     = 0u;
};

class ChainRegistry {
public:
    struct RegisteredOp {
        ge::ChainOpSpec spec{};
        uint32_t        active_engines    = 0u;
        uint32_t        engine_mask       = 0u;
        uint32_t        write_tensor_mask = 0xFFFFFFFFu;
        bool            opaque_memory     = false;
    };

    void clear() noexcept { reg_.clear(); }
    size_t size() const noexcept { return reg_.size(); }
    bool is_registered(const ge::PreparedLaunch* k) const noexcept { return k && reg_.count(k) != 0u; }

    void register_tpc(const ge::PreparedLaunch* key, const ge::TpcLaunchParams& p,
                      uint32_t n_tpc = 24u,
                      uint32_t write_tensor_mask = 0xFFFFFFFFu,
                      bool opaque_memory = false) {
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
                    if (cfg.enable_dependency_waits && ro.spec.mme_tmpl) {
                        po.fp = detail::extract_mme_footprint(
                            *ro.spec.mme_tmpl, ro.spec.mme_addr_a, ro.spec.mme_addr_b,
                            ro.spec.mme_addr_c, ro.spec.mme_addr_cout1);
                    } else if (cfg.enable_dependency_waits) {
                        po.fp.unknown = true;
                    }
                    bl.mme_l.push_back(std::move(po));
                } else {
                    uint32_t tmp_cur = 0u;
                    const auto base_a = ge::assign_chain_tpc_engines(ro.spec, eff_n_tpc, false, tmp_cur);
                    po.active = base_a.active_engines;
                    if (cfg.enable_dependency_waits) {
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
            uint32_t grp_cursor = 0u;
            for (size_t ti = 0u; ti < bl.tpc_l.size(); ++ti) {
                auto& po = bl.tpc_l[ti];
                ge::ChainOpSpec probe = po.ro->spec;
                probe.wait_before = ge::ChainBarrierMode::kNone;
                probe.flags = (ti > 0u) ? ge::kChainOpSameGroupAsPrev : 0u;
                const auto a = ge::assign_chain_tpc_engines(probe, eff_n_tpc, want_rot, grp_cursor);
                po.start_eng = a.start_engine;
                po.eng_mask  = a.engine_mask;
                po.active    = a.active_engines;
                po.rotated   = a.rotated;
                if (a.rotated) ++out.rotated_single_box;
                bl.tpc_sigs       += po.active;
                bl.tpc_union_mask |= po.eng_mask;
            }
            for (const auto& po : bl.mme_l) {
                bl.mme_union_mask |= po.eng_mask;
            }
            bl.cm = (bl.mme_l.empty() ? 0u : 1u) | (bl.tpc_l.empty() ? 0u : 2u);
        }

        // Helper building the exact baseline schedule (with Fix #12 exact masks + optional epoch_snapshot).
        auto build_baseline = [&]() -> PlannedSegment {
            PlannedSegment base{};
            base.rotated_single_box = out.rotated_single_box;
            base.ops.reserve(seg_idx.size() * 2u);
            base.footprints.reserve(seg_idx.size() * 2u);
            base.bar_of_op.reserve(seg_idx.size() * 2u);

            std::array<uint16_t, 6> sim_sob{};
            std::array<std::array<uint16_t, 6>, 2> sim_mme_wait{};
            std::array<std::vector<detail::ExpectedMonArm>, 2> exp_mon;
            uint32_t sim_tpc_slot = 0u, sim_mme_slot = 4u;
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
                const std::array<uint16_t, 6> epoch_sob = sim_sob;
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
                                        if (sim_tpc_slot + 1u >= 4u) sim_ok = false;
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
                                        for (uint32_t sl = 0u; sl < 4u; ++sl) {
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
                                        for (uint32_t sl = 4u; sl < 6u; ++sl) {
                                            if (sim_sob[sl] > sim_mme_wait[e][sl]) {
                                                exp_mon[e].push_back(detail::ExpectedMonArm{sl, sim_sob[sl], sim_sob[sl]});
                                                sim_mme_wait[e][sl] = sim_sob[sl];
                                            }
                                        }
                                    }
                                }
                                if (po.active > 0u) {
                                    if (static_cast<uint32_t>(sim_sob[sim_mme_slot]) + po.active > kHwMaxSobCount) {
                                        if (sim_mme_slot + 1u >= 6u) sim_ok = false;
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
                for (uint32_t sl = 0u; sl < 6u; ++sl) {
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
            std::array<uint16_t, 6> bsob{};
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

        if (!cfg.enable_dependency_waits) {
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

                    dep.ops.push_back(std::move(sp));
                    dep.footprints.push_back(po.fp);
                    dep.bar_of_op.push_back(static_cast<uint32_t>(bi));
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
            if (op.wait_before != ge::ChainBarrierMode::kNone) return false; // Opus S5 P1-1 requires signal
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
        // Iterate backwards (Opus 5.5 P2-7) so `can_drop_signal(q)` sees final `signal_after`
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
                const bool slot_is_mme = (vr.slot >= 4u);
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
            return base;
        }
        dep.used_dep_waits      = true;
        dep.use_mme_epoch_patch = false; // Handled natively via `kChainOpSameGroupAsPrev`
        dep.emitted_op_waits    = vr.op_waits;
        dep.emitted_mon_arms    = vr.mon_arm_slots;
        dep.emitted_signals     = vr.signal_ops;
        dep.sim_sob             = vr.final_sob;
        return dep;
    }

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
            // `chain_num_mme()` return the exact SCAL `numEngines` used by `prepare_chain` (Opus 5.5 P1-1).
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

            ge::PreparedChain ch{};
            if (!card.prepare_chain(ps.ops, ch, opts, err_msg)) { free_bundle(card, out_bundle); return false; }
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
