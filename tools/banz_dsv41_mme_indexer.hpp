// SPDX-License-Identifier: Apache-2.0
#pragma once
// Opt-in Exact BF16 Matrix-Engine DSA Indexer for DeepSeek V4.1 large-row prefill chunks
// (`tools/banz_dsv41_mme_indexer.hpp`).
// Controlled by BANZ_DSV41_MME_INDEXER=1 (default off).
//
// Replaces the TPC dot-product indexer kernel (`banz_dsv41_idx_score_bf16`) on prefill chunks
// (`rows >= 256`, both `use_cand == 0` and `use_cand == 1`) with a 0-ULP exact BF16 MME pipeline:
//   1. `banz_dsv41_idx_k_gather_bf16.o` (Mode 0): 24-TPC gather of compressed BF16 keys
//      `[128, K_tile]` from paged `keys_pool` via `block_tables` (and optional `cand`) into dual
//      ping-pong SRAM banks `k_tile[0..1]` (<= 512 KiB total).
//   2. Native Gaudi 2 BF16 MME GEMM:
//        `idx_q [R_tile * H, 128] (HBM) x k_tile [K_tile, 128]^T (SRAM) -> dots [K_tile, R_tile * H] (SRAM)`
//      Zero Q-copy, zero Q-quant, zero FP8 quantization error! Because `idx_q` and `keys` are
//      FP4 fake-quantized BF16, the MME's FP32 dot product + RHNE BF16 output matches
//      `banz_dsv41_idx_score_bf16.c` at 0 ULP.
//   3. `banz_dsv41_idx_mme_reduce_bf16.o` (<16 KiB, 0 B .rodata, 0 SFU LUTs):
//      24-TPC epilogue computing `relu -> * bf16(w * w_scale) -> bf16 -> ordered FP32 head sum ->
//      bf16 score` + `-inf` mask past each row's exact causal / candidate reach `nv`.
//   4. Causal upper-triangle skip (`BANZ_DSV41_MME_INDEXER_CAUSAL_SKIP=1`, default on):
//      for any `(R_tile, S_tile)` strictly past `max_reach(R_tile)`, skips the MME GEMM and emits
//      only the fast `-inf` fill pass.
//
// Total SRAM footprint inside `d.slots()[0]`: 4.5 MiB (M=1024) or 8.5 MiB (M=2048), strictly
// within the 46 MiB SRAM cap with zero HBM spill.

#include "banz_dsv41_compact_moe.hpp"

#include "banz/dsv41_kv_quant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kMmeIndexerKGatherFile = "banz_dsv41_idx_k_gather_bf16.o";
inline constexpr const char* kMmeIndexerReduceFile  = "banz_dsv41_idx_mme_reduce_bf16.o";

inline constexpr uint32_t kMmeIndexerDim             = 128u;
inline constexpr uint32_t kMmeIndexerDefaultMinRows  = 256u;
inline constexpr uint32_t kMmeIndexerDefaultRTile    = 128u;
inline constexpr uint32_t kMmeIndexerMaxRTile        = 256u;
inline constexpr uint32_t kMmeIndexerDefaultSTile    = 1024u;
inline constexpr uint32_t kMmeIndexerMaxSTile        = 1024u;
inline constexpr uint32_t kMmeIndexerMaxM            = 2048u;
inline constexpr uint32_t kMmeIndexerMaxCachedChains = 512u;
inline constexpr uint64_t kMmeIndexerMaxSramBytes    = 46ULL << 20u;

inline constexpr uint32_t kIdxKgModeGatherBf16       = 0u;
inline constexpr uint32_t kIdxKgModeCheckCand        = 1u;
inline constexpr uint32_t kIdxKgFlagUseCand          = 1u << 0;

inline constexpr uint32_t kIdxBf16FlagHeadOuter      = 1u << 0;
inline constexpr uint32_t kIdxBf16FlagDotsFp32       = 1u << 1;
inline constexpr uint32_t kIdxBf16FlagWFp32          = 1u << 2;
inline constexpr uint32_t kIdxBf16FlagPosIsNvalid    = 1u << 3;
inline constexpr uint32_t kIdxBf16FlagFillNegInf     = 1u << 4;
inline constexpr uint32_t kIdxBf16FlagAccumBf16      = 1u << 5;

inline bool mme_indexer_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_INDEXER");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline uint32_t mme_indexer_min_rows() noexcept {
    static const uint32_t min_r = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_INDEXER_MIN_ROWS"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed >= 64ul && parsed <= 4096ul) return static_cast<uint32_t>(parsed);
        }
        return kMmeIndexerDefaultMinRows;
    }();
    return min_r;
}

inline uint32_t mme_indexer_r_tile_override() noexcept {
    static const uint32_t rt = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_INDEXER_R_TILE"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed == 64ul || parsed == 128ul || parsed == 256ul) return static_cast<uint32_t>(parsed);
        }
        return 0u;
    }();
    return rt;
}

inline uint32_t mme_indexer_s_tile_cap() noexcept {
    static const uint32_t st = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_INDEXER_S_TILE"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed == 128ul || parsed == 256ul || parsed == 512ul || parsed == 1024ul) {
                return static_cast<uint32_t>(parsed);
            }
        }
        return kMmeIndexerDefaultSTile;
    }();
    return st;
}

inline bool mme_indexer_causal_skip_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_INDEXER_CAUSAL_SKIP");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline bool mme_indexer_b2b_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_INDEXER_B2B");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline bool mme_indexer_cand_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_INDEXER_CAND");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline constexpr uint32_t kMmeIndexerCandProbeTpcs    = 24u;
inline constexpr uint32_t kMmeIndexerCandProbeRowInts = 64u;
inline constexpr uint64_t kMmeIndexerCandProbeBytes =
    uint64_t(kMmeIndexerCandProbeTpcs) * uint64_t(kMmeIndexerCandProbeRowInts) * sizeof(int32_t);

// ============================================================================
// 1. Pure-CPU 256B-Aligned SRAM Planner for BF16 MME Indexer
// ============================================================================

struct MmeIndexerSramRegion {
    const char* name  = "";
    uint64_t    addr  = 0ULL;
    uint64_t    bytes = 0ULL;
};

struct MmeIndexerSramPlan {
    bool     ready       = false;
    bool     dots_fp32   = false;
    uint32_t max_m       = 0u;
    uint32_t max_s       = 0u;
    uint64_t base        = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint64_t k_tile_va[2] = {0ULL, 0ULL}; // [128, max_s] BF16 per ping-pong bank
    uint64_t dots_va[2]   = {0ULL, 0ULL}; // [max_s, max_m] BF16 (or FP32) per ping-pong bank
    uint64_t dummy_va     = 0ULL;         // 256 B scratch placeholder

    static MmeIndexerSramPlan build(uint64_t sram_base,
                                    uint64_t sram_bytes,
                                    uint32_t want_max_m = kMmeIndexerMaxM,
                                    uint32_t want_max_s = kMmeIndexerMaxSTile,
                                    bool     want_dots_fp32 = false,
                                    uint64_t sram_cap = kMmeIndexerMaxSramBytes) noexcept {
        MmeIndexerSramPlan out{};
        if (sram_base == 0ULL || sram_bytes == 0ULL || want_max_m == 0u || want_max_s == 0u) return out;
        const uint64_t base_a  = detail::align_up_256(sram_base);
        const uint64_t win_end = sram_base + sram_bytes;
        if (base_a >= win_end) return out;
        const uint64_t cap_end = (sram_cap > 0ULL && base_a + sram_cap < win_end) ? (base_a + sram_cap) : win_end;

        const uint64_t dot_elem = want_dots_fp32 ? 4ULL : 2ULL;
        const uint32_t try_m[3] = {want_max_m, std::min(want_max_m, 1024u), std::min(want_max_m, 512u)};
        for (uint32_t m : try_m) {
            if (m == 0u) continue;
            const uint64_t k_b = detail::align_up_256(uint64_t(kMmeIndexerDim) * want_max_s * 2ULL);
            const uint64_t d_b = detail::align_up_256(uint64_t(m) * want_max_s * dot_elem);
            uint64_t cur = base_a;
            MmeIndexerSramPlan cand{};
            cand.dots_fp32    = want_dots_fp32;
            cand.max_m        = m;
            cand.max_s        = want_max_s;
            cand.base         = base_a;
            cand.k_tile_va[0] = cur; cur += k_b;
            cand.k_tile_va[1] = cur; cur += k_b;
            cand.dots_va[0]   = cur; cur += d_b;
            cand.dots_va[1]   = cur; cur += d_b;
            cand.dummy_va     = cur; cur += 256ULL;
            if (cur <= cap_end) {
                cand.total_bytes = cur - base_a;
                cand.ready       = true;
                return cand;
            }
        }
        return out;
    }

    std::vector<MmeIndexerSramRegion> regions() const {
        std::vector<MmeIndexerSramRegion> regs;
        if (!ready) return regs;
        const uint64_t k_b = detail::align_up_256(uint64_t(kMmeIndexerDim) * max_s * 2ULL);
        const uint64_t d_b = detail::align_up_256(uint64_t(max_m) * max_s * (dots_fp32 ? 4ULL : 2ULL));
        regs.push_back({"k_tile_0", k_tile_va[0], k_b});
        regs.push_back({"k_tile_1", k_tile_va[1], k_b});
        regs.push_back({"dots_0",   dots_va[0],   d_b});
        regs.push_back({"dots_1",   dots_va[1],   d_b});
        regs.push_back({"dummy",    dummy_va,     256ULL});
        return regs;
    }

    bool validate(uint64_t sram_cap = kMmeIndexerMaxSramBytes) const noexcept {
        if (!ready || total_bytes > sram_cap) return false;
        const auto regs = regions();
        for (size_t i = 0u; i < regs.size(); ++i) {
            if ((regs[i].addr & 255ULL) != 0ULL || regs[i].bytes == 0ULL) return false;
            if (regs[i].addr < base || regs[i].addr + regs[i].bytes > base + total_bytes) return false;
            for (size_t j = i + 1u; j < regs.size(); ++j) {
                const uint64_t a0 = regs[i].addr, a1 = a0 + regs[i].bytes;
                const uint64_t b0 = regs[j].addr, b1 = b0 + regs[j].bytes;
                if (a0 < b1 && b0 < a1) return false;
            }
        }
        return true;
    }
};

// ============================================================================
// 2. Native Gaudi 2 BF16 MME Template Compiler & Validator
// ============================================================================

inline bool compile_bf16_idx_mme_template(uint32_t m_tile,
                                          uint32_t s_tile,
                                          ::ge::MmeDescriptorTemplate& out,
                                          std::string* err = nullptr,
                                          bool dots_fp32 = false) {
    if (m_tile == 0u || s_tile == 0u || (s_tile % 128u) != 0u) {
        if (err != nullptr) *err = "mme_indexer: invalid m_tile or s_tile";
        return false;
    }
    ::ge::MmeShapeKey key{};
    key.m         = m_tile;
    key.k         = kMmeIndexerDim;
    key.n         = s_tile;
    key.dtype     = ::ge::MmeDType::BF16;
    key.trans_a   = 0u;
    key.trans_b   = 1u;
    key.out_dtype = dots_fp32 ? ::ge::MmeDType::FP32 : ::ge::MmeDType::BF16;
    key.batch     = 1u;

    ::ge::NativeMmeOptions opts{};
    opts.mem_a           = ::ge::MmeMemorySpace::HBM;  // Direct idx_q from HBM (zero Q copy!)
    opts.mem_b           = ::ge::MmeMemorySpace::SRAM; // Gathered k_tile in SRAM
    opts.mem_c           = ::ge::MmeMemorySpace::SRAM; // Output dots in SRAM
    opts.enable_sb_reuse = true;

    ::ge::NativeMmeCompileResult cr = ::ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!cr.ok || cr.tmpl.descs.empty()) {
        if (err != nullptr) *err = "mme_indexer: compile_gaudi2_mme_descriptor failed: " + cr.error;
        return false;
    }
    std::string verr;
    if (!::ge::validate_gaudi2_mme_desc(cr.tmpl, &verr)) {
        if (err != nullptr) *err = "mme_indexer: validate_gaudi2_mme_desc failed: " + verr;
        return false;
    }
    out = std::move(cr.tmpl);
    return true;
}

struct MmeIndexerTemplates {
    bool                        ready     = false;
    bool                        dots_fp32 = false;
    uint32_t                    m_tile    = 0u;
    ::ge::MmeDescriptorTemplate tmpl_1024{};
    ::ge::MmeDescriptorTemplate tmpl_512{};
    ::ge::MmeDescriptorTemplate tmpl_256{};
    ::ge::MmeDescriptorTemplate tmpl_128{};

    bool compile_all(uint32_t mt, bool use_fp32_dots = false, std::string* err = nullptr) {
        ready     = false;
        dots_fp32 = use_fp32_dots;
        m_tile    = mt;
        if (!compile_bf16_idx_mme_template(mt, 1024u, tmpl_1024, err, use_fp32_dots) ||
            !compile_bf16_idx_mme_template(mt,  512u, tmpl_512,  err, use_fp32_dots) ||
            !compile_bf16_idx_mme_template(mt,  256u, tmpl_256,  err, use_fp32_dots) ||
            !compile_bf16_idx_mme_template(mt,  128u, tmpl_128,  err, use_fp32_dots)) {
            return false;
        }
        ready = true;
        return true;
    }

    const ::ge::MmeDescriptorTemplate* for_s_tile(uint32_t st) const noexcept {
        if (!ready) return nullptr;
        switch (st) {
            case 128u:  return &tmpl_128;
            case 256u:  return &tmpl_256;
            case 512u:  return &tmpl_512;
            case 1024u: return &tmpl_1024;
            default:    return nullptr;
        }
    }
};

// ============================================================================
// 3. Pure-CPU Chain Builder (Ping-Pong Gather -> BF16 MME -> Exact Reduce)
// ============================================================================

struct MmeIndexerChainArgs {
    uint64_t kg_kernel_va    = 0ULL;
    uint64_t kg_kernel_hash  = 0ULL;
    bool     kg_small_vlm    = true;
    uint64_t red_kernel_va   = 0ULL;
    uint64_t red_kernel_hash = 0ULL;
    bool     red_small_vlm   = true;

    const MmeIndexerSramPlan*  sram  = nullptr;
    const MmeIndexerTemplates* tmpls = nullptr;

    uint64_t             q_va           = 0ULL; // idx_q BF16 [128, H, rows]
    ::ge::BlockTpcTensor w_t{};                 // idx_w BF16 [H, rows]
    ::ge::BlockTpcTensor positions_t{};         // positions I32 [rows]
    ::ge::BlockTpcTensor bt_t{};                // block_tables I32 [MB, R_bt]
    ::ge::BlockTpcTensor keys_t{};              // keys_pool BF16 [128, B, 1, N]
    ::ge::BlockTpcTensor cand_t{};              // cand I32 [MC, R_bt]
    uint64_t             scores_out_va  = 0ULL; // scores_out BF16 [s_act, rows]

    uint32_t rows           = 0u;
    uint32_t heads          = 8u;
    uint32_t r_tile         = kMmeIndexerDefaultRTile;
    uint32_t s_act          = 0u;
    uint32_t s_tile_cap     = kMmeIndexerDefaultSTile;
    uint32_t s_valid_max    = 0u; // Max compressed row index (< s_valid_max valid in k_gather)
    uint32_t ratio          = 2u;
    uint32_t use_cand       = 0u;
    uint32_t bt_row         = 0u;
    uint32_t w_scale_bits   = 0u;
    bool     w_is_f32       = false;
    bool     accum_bf16     = false;
    bool     causal_skip    = true;
    bool     use_b2b        = true;
    uint32_t num_tpcs       = 24u;

    // Optional per-R-tile max valid slot count (length == rows / r_tile). When provided and
    // causal_skip is true, any (r_tile_idx, s_start) with r_tile_max_reach[rt] <= s_start
    // skips MME GEMM completely and emits only a fast `-inf` fill pass.
    const uint32_t* r_tile_max_reach = nullptr;
};

struct MmeIndexerChainStats {
    uint32_t total_ops             = 0u;
    uint32_t gather_ops            = 0u;
    uint32_t mme_ops               = 0u;
    uint32_t reduce_ops            = 0u;
    uint32_t neginf_fill_ops       = 0u;
    uint32_t skipped_causal_mmes   = 0u;
};

inline uint32_t mme_indexer_pick_s_step(uint32_t rem_s, uint32_t cap) noexcept {
    const uint32_t lim = std::min(rem_s, cap);
    if (lim >= 1024u) return 1024u;
    if (lim >= 512u)  return 512u;
    if (lim >= 256u)  return 256u;
    return 128u;
}

inline bool build_mme_indexer_chain_ops(const MmeIndexerChainArgs& a,
                                        std::vector<::ge::ChainOpSpec>& ops_out,
                                        MmeIndexerChainStats* stats_out = nullptr,
                                        std::string* err = nullptr) {
    ops_out.clear();
    MmeIndexerChainStats st{};
    if (a.sram == nullptr || !a.sram->ready || a.tmpls == nullptr || !a.tmpls->ready) {
        if (err != nullptr) *err = "mme_indexer: SRAM plan or MME templates not ready";
        return false;
    }
    if (a.kg_kernel_va == 0ULL || a.red_kernel_va == 0ULL || a.q_va == 0ULL || a.scores_out_va == 0ULL) {
        if (err != nullptr) *err = "mme_indexer: missing kernel or tensor VA";
        return false;
    }
    if (a.rows == 0u || a.r_tile == 0u || (a.rows % a.r_tile) != 0u) {
        if (err != nullptr) *err = "mme_indexer: rows must be a positive multiple of r_tile";
        return false;
    }
    if (a.heads == 0u || a.heads > 32u || a.r_tile * a.heads != a.tmpls->m_tile || a.tmpls->m_tile > a.sram->max_m) {
        if (err != nullptr) *err = "mme_indexer: m_tile mismatch with templates or SRAM";
        return false;
    }
    if (a.s_act < 128u || (a.s_act % 128u) != 0u) {
        if (err != nullptr) *err = "mme_indexer: s_act must be a positive multiple of 128";
        return false;
    }

    const uint32_t n_rtiles    = a.rows / a.r_tile;
    const uint32_t s_cap       = std::min(a.s_tile_cap, a.sram->max_s);
    const uint32_t eff_tpcs    = std::clamp(a.num_tpcs, 1u, 24u);
    const uint32_t dot_elem_b  = a.tmpls->dots_fp32 ? 4u : 2u;
    const auto     scores_t    = ::ge::make_tpc_tensor_2d(a.scores_out_va, ::ge::kTpcDtBf16, a.s_act, a.rows);
    const auto     dummy_t     = ::ge::make_tpc_tensor_2d(a.sram->dummy_va, ::ge::kTpcDtBf16, 1u, 1u);

    // Explicit SOB slot assignment:
    //   TPC SOB 0..1 = k_tile[0..1] ready
    //   TPC SOB 2..3 = reduce done on dots[0..1] (safe for MME to overwrite dots[bank])
    //   MME SOB 0..1 = MME done writing dots[0..1] (safe for reduce to read dots[bank])
    //   MME SOB 2..3 = MME done reading k_tile[0..1] (safe for next gather to overwrite k_tile[bank])
    auto tpc_bit = [](uint8_t s) noexcept -> uint32_t { return 1u << s; };
    auto mme_bit = [](uint8_t s) noexcept -> uint32_t { return 1u << (::ge::ChainSyncConfig::kNumTpcSobs + s); };

    bool k_bank_used_by_mme[2] = {false, false};
    bool dots_bank_used_by_red[2] = {false, false};

    uint32_t s_tile_idx = 0u;
    uint32_t dots_seq   = 0u;

    for (uint32_t s_start = 0u; s_start < a.s_act;) {
        const uint32_t s_step = mme_indexer_pick_s_step(a.s_act - s_start, s_cap);
        const ::ge::MmeDescriptorTemplate* mme_t = a.tmpls->for_s_tile(s_step);
        if (mme_t == nullptr) {
            if (err != nullptr) *err = "mme_indexer: missing MME template for s_tile=" + std::to_string(s_step);
            return false;
        }

        // Check if any R-tile in this S-tile actually needs MME dot products.
        bool any_active_rt = false;
        for (uint32_t rt = 0u; rt < n_rtiles; ++rt) {
            if (!a.causal_skip || a.r_tile_max_reach == nullptr || a.r_tile_max_reach[rt] > s_start) {
                any_active_rt = true;
                break;
            }
        }

        const uint8_t kb = static_cast<uint8_t>(s_tile_idx & 1u);
        if (any_active_rt) {
            // 1. Gather K_tile[kb] BF16 [128, s_step] into SRAM.
            ::ge::ChainOpSpec gop{};
            gop.engine_group    = ::ge::kScalGroupTpc;
            gop.wait_before     = ::ge::ChainBarrierMode::kNone;
            gop.flags           = ::ge::kChainOpExplicitSobSlots;
            gop.signal_sob_slot = kb; // TPC SOB 0 or 1
            gop.wait_sob_mask   = k_bank_used_by_mme[kb] ? mme_bit(static_cast<uint8_t>(2u + kb)) : 0u;

            ::ge::TpcLaunchParams& p = gop.tpc;
            p.kernel_text_hbm_va      = a.kg_kernel_va;
            p.code_hash               = a.kg_kernel_hash;
            p.small_vlm               = a.kg_small_vlm;
            p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
            p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
            p.grid_size[0]            = s_step;
            p.box_size[0]             = std::max(1u, (s_step + eff_tpcs - 1u) / eff_tpcs);
            p.tensors = {
                a.keys_t,
                a.bt_t,
                a.use_cand ? a.cand_t : dummy_t,
                ::ge::make_tpc_tensor_2d(a.sram->k_tile_va[kb], ::ge::kTpcDtBf16, kMmeIndexerDim, s_step),
            };
            const uint32_t kg_flags = a.use_cand ? kIdxKgFlagUseCand : 0u;
            p.srfs = {kIdxKgModeGatherBf16, s_start, s_step, a.s_valid_max, a.bt_row, kg_flags};
            ops_out.push_back(std::move(gop));
            ++st.gather_ops;
            k_bank_used_by_mme[kb] = false;
        }

        // Determine last active R-tile in this S-tile so it signals MME SOB (2 + kb) freeing k_tile[kb].
        int32_t last_active_rt = -1;
        for (uint32_t rt = 0u; rt < n_rtiles; ++rt) {
            if (!a.causal_skip || a.r_tile_max_reach == nullptr || a.r_tile_max_reach[rt] > s_start) {
                last_active_rt = static_cast<int32_t>(rt);
            }
        }

        for (uint32_t rt = 0u; rt < n_rtiles; ++rt) {
            const uint32_t r_start = rt * a.r_tile;
            const bool skip_mme =
                (a.causal_skip && a.r_tile_max_reach != nullptr && a.r_tile_max_reach[rt] <= s_start);

            if (skip_mme) {
                ++st.skipped_causal_mmes;
                if (!a.accum_bf16) {
                    // Fast `-inf` fill pass without reading dots or idx_w!
                    ::ge::ChainOpSpec fop{};
                    fop.engine_group    = ::ge::kScalGroupTpc;
                    fop.wait_before     = ::ge::ChainBarrierMode::kNone;
                    fop.flags           = ::ge::kChainOpExplicitSobSlots;
                    fop.signal_sob_slot = 4u; // Neutral TPC SOB slot
                    fop.wait_sob_mask   = 0u;

                    ::ge::TpcLaunchParams& p = fop.tpc;
                    p.kernel_text_hbm_va      = a.red_kernel_va;
                    p.code_hash               = a.red_kernel_hash;
                    p.small_vlm               = a.red_small_vlm;
                    p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
                    p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
                    const uint32_t items      = a.r_tile * (s_step / 128u);
                    p.grid_size[0]            = items;
                    p.box_size[0]             = std::max(1u, (items + eff_tpcs - 1u) / eff_tpcs);
                    p.tensors                 = {dummy_t, dummy_t, a.positions_t, dummy_t, scores_t};
                    p.srfs = {
                        a.heads, r_start, a.r_tile, a.rows, s_start, s_step,
                        a.ratio, a.use_cand, a.w_scale_bits, kIdxBf16FlagFillNegInf,
                    };
                    ops_out.push_back(std::move(fop));
                    ++st.neginf_fill_ops;
                }
                continue;
            }

            const uint8_t db = static_cast<uint8_t>(dots_seq & 1u);
            const uint64_t q_tile_va =
                a.q_va + uint64_t(r_start) * uint64_t(a.heads) * uint64_t(kMmeIndexerDim) * sizeof(uint16_t);
            const uint64_t a_bytes = uint64_t(a.tmpls->m_tile) * kMmeIndexerDim * 2ULL;
            const uint64_t b_bytes = uint64_t(s_step) * kMmeIndexerDim * 2ULL;
            const uint64_t c_bytes = uint64_t(a.tmpls->m_tile) * s_step * dot_elem_b;

            // 2. BF16 MME GEMM: A = idx_q_tile (HBM), B = k_tile[kb] (SRAM), C = dots[db] (SRAM).
            ::ge::ChainOpSpec mop{};
            mop.engine_group    = ::ge::kScalGroupMme;
            mop.wait_before     = ::ge::ChainBarrierMode::kNone;
            mop.flags           = ::ge::kChainOpExplicitSobSlots;
            // Signal MME SOB db (dots ready); if last R-tile using k_tile[kb], use MME SOB 2+kb too?
            // Note: each MME op signals ONE SOB slot; MME executes in-order, so waiting on MME SOB db
            // of the last R-tile proves k_tile[kb] is done! To keep slot tracking explicit & simple,
            // we signal db on interior tiles and signal (2 + kb) on the last tile (reduce waits on
            // the exact MME SOB slot signalled by its MME op!).
            const uint8_t mme_sig = (static_cast<int32_t>(rt) == last_active_rt)
                                        ? static_cast<uint8_t>(2u + kb)
                                        : db;
            mop.signal_sob_slot = mme_sig;
            uint32_t mme_wait   = tpc_bit(kb); // Wait for k_tile[kb] gather
            if (dots_bank_used_by_red[db]) {
                mme_wait |= tpc_bit(static_cast<uint8_t>(2u + db)); // Wait for prior reduce on dots[db]
            }
            mop.wait_sob_mask = mme_wait;
            mop.mme_tmpl      = mme_t;
            mop.mme_addr_a    = q_tile_va;
            mop.mme_addr_b    = a.sram->k_tile_va[kb];
            mop.mme_addr_c    = a.sram->dots_va[db];
            if (a.use_b2b) {
                mop.mme_b2b_reads[0]        = {q_tile_va, q_tile_va + a_bytes};
                mop.mme_b2b_reads[1]        = {a.sram->k_tile_va[kb], a.sram->k_tile_va[kb] + b_bytes};
                mop.mme_b2b_read_count      = 2u;
                mop.mme_b2b_writes[0]       = {a.sram->dots_va[db], a.sram->dots_va[db] + c_bytes};
                mop.mme_b2b_write_count     = 1u;
                mop.mme_b2b_footprint_valid = true;
            }
            ops_out.push_back(std::move(mop));
            ++st.mme_ops;
            if (static_cast<int32_t>(rt) == last_active_rt) {
                k_bank_used_by_mme[kb] = true;
            }

            // 3. Exact 0-ULP BF16 Epilogue Reduce (`banz_dsv41_idx_mme_reduce_bf16`).
            ::ge::ChainOpSpec rop{};
            rop.engine_group    = ::ge::kScalGroupTpc;
            rop.wait_before     = ::ge::ChainBarrierMode::kNone;
            rop.flags           = ::ge::kChainOpExplicitSobSlots;
            rop.signal_sob_slot = static_cast<uint8_t>(2u + db); // TPC SOB 2 or 3 (dots[db] free)
            rop.wait_sob_mask   = mme_bit(mme_sig);

            ::ge::TpcLaunchParams& rp = rop.tpc;
            rp.kernel_text_hbm_va      = a.red_kernel_va;
            rp.code_hash               = a.red_kernel_hash;
            rp.small_vlm               = a.red_small_vlm;
            rp.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
            rp.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
            const uint32_t items       = a.r_tile * (s_step / 128u);
            rp.grid_size[0]            = items;
            rp.box_size[0]             = std::max(1u, (items + eff_tpcs - 1u) / eff_tpcs);
            const auto dots_t = ::ge::make_tpc_tensor_2d(
                a.sram->dots_va[db],
                a.tmpls->dots_fp32 ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16,
                s_step, a.tmpls->m_tile);
            rp.tensors = {
                dots_t,
                a.w_t,
                a.positions_t,
                a.use_cand ? a.cand_t : dummy_t,
                scores_t,
            };
            uint32_t rflags = 0u;
            if (a.tmpls->dots_fp32) rflags |= kIdxBf16FlagDotsFp32;
            if (a.w_is_f32)         rflags |= kIdxBf16FlagWFp32;
            if (a.accum_bf16)       rflags |= kIdxBf16FlagAccumBf16;
            rp.srfs = {
                a.heads, r_start, a.r_tile, a.rows, s_start, s_step,
                a.ratio, a.use_cand, a.w_scale_bits, rflags,
            };
            ops_out.push_back(std::move(rop));
            ++st.reduce_ops;
            dots_bank_used_by_red[db] = true;
            ++dots_seq;
        }

        s_start += s_step;
        ++s_tile_idx;
    }

    st.total_ops = static_cast<uint32_t>(ops_out.size());
    if (stats_out != nullptr) *stats_out = st;
    return true;
}

// ============================================================================
// 4. Runtime Cache & CP4 / TP4 Drop-In Runner (`MmeIndexerCache`)
// ============================================================================

struct MmeIndexerLayerPlan {
    int32_t  layer_idx    = -1;
    uint32_t rows         = 0u;
    uint32_t heads_local  = 0u;
    uint32_t full_slots   = 0u;
    uint32_t ratio        = 2u;
    uint32_t use_cand     = 0u;
    uint32_t w_scale_bits = 0u;
    uint64_t q_va         = 0ULL;
    uint64_t scores_va    = 0ULL;

    ::ge::BlockTpcTensor w_t{};
    ::ge::BlockTpcTensor positions_t{};
    ::ge::BlockTpcTensor bt_t{};
    ::ge::BlockTpcTensor keys_t{};
    ::ge::BlockTpcTensor cand_t{};
};

struct MmeIndexerPlanIndex {
    bool                attempted   = false;
    bool                usable      = false;
    uint32_t            rows        = 0u;
    uint32_t            heads_local = 0u;
    uint32_t            r_tile      = kMmeIndexerDefaultRTile;
    uint32_t            s_tile_cap  = kMmeIndexerDefaultSTile;
    uint64_t            epoch       = 0ULL;
    MmeIndexerTemplates tmpls{};
    std::unordered_map<int32_t, MmeIndexerLayerPlan> layers;
    std::array<uint8_t, 128>                         layer_mask{};

    bool covers_layer(int32_t lid) const noexcept {
        return usable && lid >= 0 && static_cast<size_t>(lid) < layer_mask.size() &&
               layer_mask[static_cast<size_t>(lid)] != 0u;
    }
};

struct MmeIndexerCache {
    RoceFp32Kernel     k_kgather{};
    RoceFp32Kernel     k_reduce{};
    bool               kg_borrowed  = false;
    bool               red_borrowed = false;
    uint64_t           kg_va = 0ULL, kg_hash = 0ULL;
    uint64_t           red_va = 0ULL, red_hash = 0ULL;
    bool               kg_sv = true, red_sv = true;
    bool               kernels_tried = false;
    bool               logged_active = false;
    bool               logged_cand   = false;
    MmeIndexerSramPlan sram{};
    ::ge::HbmAlloc     cand_probe_hbm{};
    uint32_t           cand_probe_tag = 1u;
    struct CandProbeCacheEntry {
        bool     ok      = false;
        uint32_t ref_row = 0u;
    };
    std::unordered_map<uint64_t, CandProbeCacheEntry> step_cand_probe;

    std::unordered_map<uint64_t, MmeIndexerPlanIndex> plans;

    void begin_step() noexcept {
        step_cand_probe.clear();
    }

    static uint64_t mix(uint64_t h, uint64_t v) noexcept {
        return (h ^ v) * 1099511628211ULL;
    }

    static uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
        return uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u);
    }

    static ::ge::ChainBuildOptions chain_opts() noexcept {
        ::ge::ChainBuildOptions opts = CompactMoeCache::default_chain_opts();
        opts.in_chain_sob_reset            = true;
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_qman_compaction        = true;
        if (mme_indexer_b2b_on()) {
            opts.enable_mme_hw_autosignal = true;
            opts.enable_mme_b2b_no_eb     = true;
        }
        opts.min_hbm_slab_free_bytes = 110ULL * 1024ULL * 1024ULL;
        return opts;
    }

    bool load_one(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir,
                  const char* name, const char* file, RoceFp32Kernel& dst, bool& borrowed,
                  uint64_t& va, uint64_t& hash, bool& sv, std::string* err) {
        if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(name)) {
            borrowed = true;
            va       = slot->hbm_va;
            hash     = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            sv       = slot->image.small_vlm;
            return true;
        }
        std::string le;
        if (!load_roce_kernel_file(dev, elfs_dir, file, dst, le)) {
            if (err != nullptr) *err = std::string("mme_indexer: ") + le;
            return false;
        }
        borrowed = false;
        va       = dst.dev_va();
        hash     = dst.code_hash;
        sv       = dst.small_vlm;
        return true;
    }

    bool ensure_resources(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir, std::string* err) {
        if (kg_va != 0ULL && red_va != 0ULL && sram.ready) return true;
        if (kernels_tried) return false;
        kernels_tried = true;

        const bool fp4 = kv_quant_on();
        if (!load_one(dev, d, elfs_dir, fp4 ? "banz_dsv41_idx_k_gather_fp4" : "banz_dsv41_idx_k_gather_bf16",
                      fp4 ? "banz_dsv41_idx_k_gather_fp4.o" : kMmeIndexerKGatherFile,
                      k_kgather, kg_borrowed, kg_va, kg_hash, kg_sv, err) ||
            !load_one(dev, d, elfs_dir, "banz_dsv41_idx_mme_reduce_bf16", kMmeIndexerReduceFile,
                      k_reduce, red_borrowed, red_va, red_hash, red_sv, err)) {
            return false;
        }
        const uint64_t sram_base = d.slots()[0];
        const auto     sram_win  = dev.query_sram_window();
        if (sram_base == 0ULL || !sram_win.has_value() || sram_base < sram_win->base) {
            if (err != nullptr) *err = "mme_indexer: invalid SRAM window";
            return false;
        }
        const uint64_t avail = (sram_win->base + sram_win->bytes) - sram_base;
        sram = MmeIndexerSramPlan::build(sram_base, avail, kMmeIndexerMaxM, mme_indexer_s_tile_cap(), false);
        if (!sram.validate()) {
            if (err != nullptr) *err = "mme_indexer: SRAM plan does not fit budget";
            return false;
        }
        return true;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        plans.clear();
        step_cand_probe.clear();
        if (dev.is_open()) {
            if (!kg_borrowed && k_kgather.text_alloc.valid()) dev.free_hbm(k_kgather.text_alloc);
            if (!red_borrowed && k_reduce.text_alloc.valid()) dev.free_hbm(k_reduce.text_alloc);
            if (cand_probe_hbm.valid()) dev.free_hbm(cand_probe_hbm);
        }
        k_kgather = k_reduce = {};
        cand_probe_hbm = {};
        kg_va = red_va = kg_hash = red_hash = 0ULL;
        kg_borrowed = red_borrowed = false;
        sram = {};
        kernels_tried = false;
        logged_active = false;
        logged_cand   = false;
    }

    MmeIndexerPlanIndex* plan_for(::ge::DirectScalCard& dev, RankDriver& d, uint64_t arena,
                                  const LiveStepBuffers& bufs, const std::string& elfs_dir) {
        if (!dev.is_open() || !dev.has_qman_chain_sync() || !bufs.tpc_params_cb) return nullptr;
        uint32_t rows = 0u;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.op_name == "idx_score") { rows = op.rows; break; }
        }
        if (rows < mme_indexer_min_rows()) return nullptr;

        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = mix(key, arena);
        key = mix(key, static_cast<uint64_t>(rows));

        const uint64_t cur_epoch = dev.kernel_epoch();
        MmeIndexerPlanIndex& pi  = plans[key];
        if (pi.attempted && pi.epoch == cur_epoch) return pi.usable ? &pi : nullptr;
        pi = MmeIndexerPlanIndex{};
        pi.attempted = true;
        pi.epoch     = cur_epoch;
        pi.rows      = rows;

        std::string warn_err;
        if (!ensure_resources(dev, d, elfs_dir, &warn_err)) return nullptr;

        const auto& spec = d.graph().spec();
        uint32_t common_h = 0u;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || static_cast<size_t>(op.layer_idx) >= pi.layer_mask.size()) continue;
            if (op.op_name != "idx_score") continue;
            if (!spec.is_index_source_layer(static_cast<uint32_t>(op.layer_idx))) continue;

            ::ge::TpcLaunchParams p{};
            p.kernel_text_hbm_va = kg_va;
            if (!bufs.tpc_params_cb(op, p, &warn_err)) continue;
            if (p.tensors.size() < 7u || p.srfs.size() < 3u) continue;
            const uint32_t h_local = p.tensors[0].dim_1_size;
            if (p.tensors[0].dim_0_size != kMmeIndexerDim || h_local == 0u || h_local > 32u) continue;
            if (common_h == 0u) common_h = h_local;
            else if (common_h != h_local) continue;

            MmeIndexerLayerPlan lp{};
            lp.layer_idx    = op.layer_idx;
            lp.rows         = rows;
            lp.heads_local  = h_local;
            lp.full_slots   = p.tensors[6].dim_0_size;
            lp.ratio        = std::max(1u, p.srfs[0]);
            lp.use_cand     = p.srfs[1];
            lp.w_scale_bits = p.srfs[2];
            lp.q_va         = tensor_va(p.tensors[0]);
            lp.scores_va    = tensor_va(p.tensors[6]);
            lp.w_t          = p.tensors[1];
            lp.positions_t  = p.tensors[2];
            lp.bt_t         = p.tensors[3];
            lp.keys_t       = p.tensors[4];
            lp.cand_t       = p.tensors[5];
            pi.layer_mask[static_cast<size_t>(op.layer_idx)] = 1u;
            pi.layers.emplace(op.layer_idx, lp);
        }
        if (pi.layers.empty() || common_h == 0u) return nullptr;

        uint32_t rt = mme_indexer_r_tile_override();
        if (rt == 0u) {
            rt = (rows >= 512u && 256u * common_h <= sram.max_m) ? 256u
                 : ((128u * common_h <= sram.max_m) ? 128u : 64u);
        }
        while (rt > 64u && (rows % rt) != 0u) rt >>= 1u;
        if ((rows % rt) != 0u || rt * common_h > sram.max_m) return nullptr;

        if (!pi.tmpls.compile_all(rt * common_h, false, &warn_err)) return nullptr;
        pi.heads_local = common_h;
        pi.r_tile      = rt;
        pi.s_tile_cap  = std::min(sram.max_s, mme_indexer_s_tile_cap());
        pi.usable      = true;
        return &pi;
    }

    // Pure-CPU uniform block-table verifier + per-r_tile causal reach calculator for standard
    // non-CP4 prefill. Returns false fail-closed on multi-sequence batches (`row_slots` mismatch).
    // When `use_cand != 0`, `out_s_valid_max` stays unclamped to `eff_s_act` because candidate block
    // indices address compressed KV positions up to `max_comp` (which can exceed `eff_s_act`).
    static bool verify_uniform_bt_and_reach(uint32_t bt_rows,
                                            uint32_t rows,
                                            uint32_t r_tile,
                                            uint32_t r_real,
                                            uint32_t ratio,
                                            uint32_t eff_s_act,
                                            const int32_t* row_slots,
                                            size_t row_slots_count,
                                            const int32_t* positions,
                                            size_t positions_count,
                                            std::vector<uint32_t>& out_max_reach,
                                            uint32_t& out_s_valid_max,
                                            uint32_t use_cand = 0u) {
        out_max_reach.clear();
        out_s_valid_max = 0u;
        if (rows == 0u || r_tile == 0u || (rows % r_tile) != 0u || r_real == 0u ||
            r_real > rows || ratio == 0u || eff_s_act == 0u) {
            return false;
        }
        if (bt_rows > 1u) {
            if (row_slots == nullptr || row_slots_count < r_real) return false;
            const int32_t s0 = row_slots[0];
            if (s0 < 0) return false;
            for (uint32_t r = 1u; r < r_real; ++r) {
                if (row_slots[r] != s0) return false;
            }
        }
        const uint32_t n_rtiles = rows / r_tile;
        out_max_reach.assign(n_rtiles, 0u);
        if (positions != nullptr && positions_count >= r_real) {
            uint32_t max_comp = 0u;
            for (uint32_t rt = 0u; rt < n_rtiles; ++rt) {
                const uint32_t r_beg = rt * r_tile;
                const uint32_t r_end = std::min(r_real, r_beg + r_tile);
                uint32_t rt_max = 0u;
                for (uint32_t r = r_beg; r < r_end; ++r) {
                    const int32_t pv = positions[r];
                    if (pv < 0) continue;
                    const uint32_t reach = (static_cast<uint32_t>(pv) + 1u) / ratio;
                    if (reach > rt_max) rt_max = reach;
                }
                if (rt_max > max_comp) max_comp = rt_max;
                out_max_reach[rt] = (use_cand != 0u) ? eff_s_act : std::min(rt_max, eff_s_act);
            }
            out_s_valid_max = (use_cand != 0u) ? max_comp : std::min(max_comp, eff_s_act);
        } else {
            for (uint32_t rt = 0u; rt < n_rtiles; ++rt) {
                out_max_reach[rt] = (rt * r_tile < r_real) ? eff_s_act : 0u;
            }
            out_s_valid_max = (use_cand != 0u) ? 0x7FFFFFFFu : eff_s_act;
        }
        return true;
    }

    // Pure-CPU verifier for the 6 KiB `IDX_KG_MODE_CHECK_CAND` 24-TPC status output (`[64, 24]` I32).
    static bool verify_cand_probe_results(const int32_t* probe_buf,
                                          uint32_t expected_tag,
                                          uint32_t expected_ref_row,
                                          uint32_t expected_mc) noexcept {
        if (probe_buf == nullptr || expected_tag == 0u || expected_mc == 0u) return false;
        for (uint32_t tid = 0u; tid < kMmeIndexerCandProbeTpcs; ++tid) {
            const int32_t* row = probe_buf + size_t(tid) * kMmeIndexerCandProbeRowInts;
            if (row[0] != static_cast<int32_t>(expected_tag) ||
                row[1] != 1 ||
                row[2] != static_cast<int32_t>(expected_ref_row) ||
                row[3] != static_cast<int32_t>(expected_mc)) {
                return false;
            }
        }
        return true;
    }

    // On-device 24-TPC prefix-uniform `cand[]` check using `IDX_KG_MODE_CHECK_CAND` (6 KiB D2H,
    // cached per step across L24/28/32/36 which share the identical read-only `cand_va` from L20).
    bool verify_cand_prefix_on_device(::ge::DirectScalCard& dev,
                                      const MmeIndexerLayerPlan& lp,
                                      uint32_t eff_s_act,
                                      uint32_t r_real,
                                      uint32_t& out_ref_row) {
        out_ref_row = 0u;
        const uint32_t mc_full = lp.cand_t.dim_0_size;
        const uint32_t c_rows  = lp.cand_t.dim_1_size;
        const uint64_t cand_va = tensor_va(lp.cand_t);
        if (mc_full == 0u || cand_va == 0ULL || r_real == 0u || r_real > c_rows) return false;
        const uint32_t mc_check = std::min<uint32_t>(mc_full, eff_s_act >> 3u);
        if (mc_check == 0u) return false;
        if (c_rows == 1u) {
            out_ref_row = 0u;
            return true;
        }

        uint64_t pkey = 14695981039346656037ULL;
        pkey = mix(pkey, cand_va);
        pkey = mix(pkey, mc_full);
        pkey = mix(pkey, r_real);
        pkey = mix(pkey, mc_check);
        if (const auto pit = step_cand_probe.find(pkey); pit != step_cand_probe.end()) {
            if (!pit->second.ok) return false;
            out_ref_row = pit->second.ref_row;
            return true;
        }

        if (dev.scratch_host_ptr() == nullptr || dev.scratch_dev_va() == 0ULL ||
            static_cast<uint64_t>(dev.scratch_bytes()) < kMmeIndexerCandProbeBytes) {
            step_cand_probe.emplace(pkey, CandProbeCacheEntry{false, 0u});
            return false;
        }
        if (!cand_probe_hbm.valid()) {
            std::string aerr;
            cand_probe_hbm = dev.alloc_hbm(kMmeIndexerCandProbeBytes, &aerr);
            if (!cand_probe_hbm.valid()) {
                step_cand_probe.emplace(pkey, CandProbeCacheEntry{false, 0u});
                return false;
            }
        }

        const uint32_t tag = (++cand_probe_tag == 0u) ? (++cand_probe_tag) : cand_probe_tag;
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va      = kg_va;
        p.code_hash               = kg_hash;
        p.small_vlm               = kg_sv;
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        p.grid_size[0]            = kMmeIndexerCandProbeTpcs;
        p.box_size[0]             = 1u;
        const auto dummy_t        = ::ge::make_tpc_tensor_2d(sram.dummy_va, ::ge::kTpcDtInt32, 1u, 1u);
        const auto probe_t        = ::ge::make_tpc_tensor_2d(cand_probe_hbm.dev_va, ::ge::kTpcDtInt32,
                                                             kMmeIndexerCandProbeRowInts, kMmeIndexerCandProbeTpcs);
        p.tensors = {lp.positions_t, dummy_t, lp.cand_t, probe_t};
        p.srfs    = {kIdxKgModeCheckCand, mc_check, r_real, tag, 0u, 0u};

        std::string perr;
        if (!dev.launch_tpc_sync(p, nullptr, &perr) ||
            !dev.memcpy_d2h(dev.scratch_dev_va(), cand_probe_hbm.dev_va, kMmeIndexerCandProbeBytes, nullptr, &perr)) {
            step_cand_probe.emplace(pkey, CandProbeCacheEntry{false, 0u});
            return false;
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const auto* buf = static_cast<const int32_t*>(dev.scratch_host_ptr());
        const uint32_t expected_ref = r_real - 1u;
        const bool ok = verify_cand_probe_results(buf, tag, expected_ref, mc_check);
        step_cand_probe.emplace(pkey, CandProbeCacheEntry{ok, ok ? expected_ref : 0u});
        if (!ok) return false;
        out_ref_row = expected_ref;
        return true;
    }

    // Standard non-CP4 prefill runner (replaces TPC `idx_score` in `launch_active_idx_op` when
    // `BANZ_DSV41_MME_INDEXER=1` across all 8 sparse indexer layers: L2/8/14/20 dense +
    // L24/28/32/36 candidate-pruned when prefix-uniform `cand[]` verifies cleanly on device).
    bool run_layer(::ge::DirectScalCard& dev,
                   const MmeIndexerPlanIndex& pi,
                   int32_t lid,
                   uint32_t s_act,
                   uint32_t active_rows,
                   const int32_t* row_slots,
                   size_t row_slots_count,
                   const int32_t* positions,
                   size_t positions_count,
                   uint32_t rank,
                   std::string* err,
                   bool async_launch = false) {
        if (!pi.covers_layer(lid)) return false;
        const auto lit = pi.layers.find(lid);
        if (lit == pi.layers.end()) return false;
        const MmeIndexerLayerPlan& lp = lit->second;
        if (lp.scores_va == 0ULL) return false;

        const uint32_t eff_s_act = (s_act == 0u) ? lp.full_slots : std::min(s_act, lp.full_slots);
        const uint32_t r_real    = (active_rows == 0u) ? lp.rows : std::min(active_rows, lp.rows);
        if (eff_s_act < 128u || (eff_s_act % 128u) != 0u || r_real == 0u) return false;

        std::vector<uint32_t> max_reach;
        uint32_t max_comp = 0u;
        if (!verify_uniform_bt_and_reach(lp.bt_t.dim_1_size, lp.rows, pi.r_tile, r_real, lp.ratio,
                                         eff_s_act, row_slots, row_slots_count, positions, positions_count,
                                         max_reach, max_comp, lp.use_cand)) {
            return false;
        }

        uint32_t bt_row = 0u;
        if (lp.use_cand != 0u) {
            if (!mme_indexer_cand_on()) return false;
            if (!verify_cand_prefix_on_device(dev, lp, eff_s_act, r_real, bt_row)) return false;
            if (!logged_cand && rank == 0u) {
                logged_cand = true;
                std::fprintf(stderr,
                             "[INFO] dsv41 mme_indexer: use_cand=1 prefix-uniform active on L%d "
                             "(ref_row=%u, mc=%u, s_act=%u, s_valid_max=%u)\n",
                             lid, bt_row, std::min<uint32_t>(lp.cand_t.dim_0_size, eff_s_act >> 3u),
                             eff_s_act, max_comp);
            }
        }

        MmeIndexerChainArgs args{};
        args.kg_kernel_va     = kg_va;
        args.kg_kernel_hash   = kg_hash;
        args.kg_small_vlm     = kg_sv;
        args.red_kernel_va    = red_va;
        args.red_kernel_hash  = red_hash;
        args.red_small_vlm    = red_sv;
        args.sram             = &sram;
        args.tmpls            = &pi.tmpls;
        args.q_va             = lp.q_va;
        args.w_t              = lp.w_t;
        args.positions_t      = lp.positions_t;
        args.bt_t             = lp.bt_t;
        args.keys_t           = lp.keys_t;
        args.cand_t           = lp.cand_t;
        args.scores_out_va    = lp.scores_va;
        args.rows             = lp.rows;
        args.heads            = lp.heads_local;
        args.r_tile           = pi.r_tile;
        args.s_act            = eff_s_act;
        args.s_tile_cap       = pi.s_tile_cap;
        args.s_valid_max      = max_comp;
        args.ratio            = lp.ratio;
        args.use_cand         = lp.use_cand;
        args.bt_row           = bt_row;
        args.w_scale_bits     = lp.w_scale_bits;
        args.causal_skip      = (lp.use_cand == 0u) && mme_indexer_causal_skip_on();
        args.use_b2b          = mme_indexer_b2b_on();
        args.r_tile_max_reach = (lp.use_cand == 0u) ? max_reach.data() : nullptr;

        std::vector<::ge::ChainOpSpec> ops;
        if (!build_mme_indexer_chain_ops(args, ops, nullptr, err)) return false;
        if (!logged_active && rank == 0u) {
            logged_active = true;
            std::fprintf(stderr,
                         "[INFO] dsv41 mme_indexer: enabled (rows=%u, active=%u, layers=%zu, r_tile=%u, s_tile=%u, "
                         "s_act=%u, use_cand_en=%u, exact_bf16=1)\n",
                         lp.rows, r_real, pi.layers.size(), pi.r_tile, pi.s_tile_cap, eff_s_act,
                         mme_indexer_cand_on() ? 1u : 0u);
        }
        const auto opts = chain_opts();
        return async_launch ? dev.launch_temp_chain_async(ops, opts, err, 5000.0)
                            : dev.launch_temp_chain_sync(ops, opts, err, 5000.0);
    }

    // Direct CP4 8K Cold Prefill shard runner (replaces TPC `idx_score` in `banz_dsv41_session.hpp`).
    // `pos_beg` is this CP4 rank's starting sequence position; `tp_per_rank` is active token count.
    bool run_cp4_shard(::ge::DirectScalCard& dev,
                       const MmeIndexerPlanIndex& pi,
                       int32_t lid,
                       uint64_t shard_scores_va,
                       uint32_t s_act,
                       uint32_t pos_beg,
                       uint32_t tp_per_rank,
                       std::string* err,
                       bool async_launch = false) {
        if (!pi.covers_layer(lid) || shard_scores_va == 0ULL) return false;
        const auto lit = pi.layers.find(lid);
        if (lit == pi.layers.end()) return false;
        const MmeIndexerLayerPlan& lp = lit->second;
        if (lp.use_cand != 0u) {
            // Candidate-pruned layers require verified prefix-uniform cand[] across rows;
            // caller invokes `check_cand` or passes uniform hint before enabling use_cand=1.
            return false;
        }

        const uint32_t n_rtiles = lp.rows / pi.r_tile;
        std::vector<uint32_t> max_reach(n_rtiles, 0u);
        uint32_t max_comp = 0u;
        for (uint32_t rt = 0u; rt < n_rtiles; ++rt) {
            const uint32_t r_end = std::min(tp_per_rank, (rt + 1u) * pi.r_tile);
            if (r_end > rt * pi.r_tile) {
                const uint32_t last_pos = pos_beg + (r_end - 1u);
                const uint32_t reach    = (last_pos + 1u) / lp.ratio;
                max_reach[rt]           = reach;
                if (reach > max_comp) max_comp = reach;
            }
        }

        MmeIndexerChainArgs args{};
        args.kg_kernel_va     = kg_va;
        args.kg_kernel_hash   = kg_hash;
        args.kg_small_vlm     = kg_sv;
        args.red_kernel_va    = red_va;
        args.red_kernel_hash  = red_hash;
        args.red_small_vlm    = red_sv;
        args.sram             = &sram;
        args.tmpls            = &pi.tmpls;
        args.q_va             = lp.q_va;
        args.w_t              = lp.w_t;
        args.positions_t      = lp.positions_t;
        args.bt_t             = lp.bt_t;
        args.keys_t           = lp.keys_t;
        args.cand_t           = lp.cand_t;
        args.scores_out_va    = shard_scores_va;
        args.rows             = lp.rows;
        args.heads            = lp.heads_local;
        args.r_tile           = pi.r_tile;
        args.s_act            = s_act;
        args.s_tile_cap       = pi.s_tile_cap;
        args.s_valid_max      = max_comp;
        args.ratio            = lp.ratio;
        args.use_cand         = lp.use_cand;
        args.bt_row           = 0u;
        args.w_scale_bits     = lp.w_scale_bits;
        args.causal_skip      = mme_indexer_causal_skip_on();
        args.use_b2b          = mme_indexer_b2b_on();
        args.r_tile_max_reach = max_reach.data();

        std::vector<::ge::ChainOpSpec> ops;
        if (!build_mme_indexer_chain_ops(args, ops, nullptr, err)) return false;
        const auto opts = chain_opts();
        return async_launch ? dev.launch_temp_chain_async(ops, opts, err, 5000.0)
                            : dev.launch_temp_chain_sync(ops, opts, err, 5000.0);
    }
};

// ============================================================================
// 5. Pure-CPU Reference Evaluators for 0-ULP Parity Proof
// ============================================================================

namespace mme_indexer_ref {

inline uint16_t f32_to_bf16_rhne(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t ab = u & 0x7FFFFFFFu;
    if (ab > 0x7F800000u) return static_cast<uint16_t>((u | 0x00400000u) >> 16u);
    if (ab == 0x7F800000u) return static_cast<uint16_t>(u >> 16u);
    const uint32_t r = u + 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(r >> 16u);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float bf16_round_f32(float x) noexcept {
    return bf16_to_f32(f32_to_bf16_rhne(x));
}

// Exact reference matching `kernels/src/banz_dsv41_idx_score_bf16.c`.
inline void idx_score_bf16_cpu_ref(const uint16_t* q_bf16,      // [R, H, 128]
                                   const uint16_t* w_bf16,      // [R, H]
                                   const int32_t*  positions,   // [R]
                                   const int32_t*  block_tables,// [R, MB]
                                   const uint16_t* keys_pool,   // [N, B, 128]
                                   const int32_t*  cand,        // [R, MC] (nullable if use_cand==0)
                                   uint16_t*       scores_out,  // [R, S]
                                   uint32_t R, uint32_t H, uint32_t S,
                                   uint32_t B, uint32_t MB, uint32_t MC,
                                   uint32_t ratio, bool use_cand, float w_scale) {
    constexpr uint16_t kNegInfBf16 = 0xFF80u;
    for (uint32_t r = 0u; r < R; ++r) {
        const int32_t pos = positions[r];
        if (pos < 0) continue;
        const uint32_t C = static_cast<uint32_t>(pos + 1) / ratio;
        std::vector<float> weff(H);
        for (uint32_t h = 0u; h < H; ++h) {
            weff[h] = bf16_round_f32(bf16_to_f32(w_bf16[r * H + h]) * w_scale);
        }
        for (uint32_t t = 0u; t < S / 128u; ++t) {
            // Compute per-tile valid slot prefix `nv` matching `idx_tile_groups`.
            uint32_t nv = 0u;
            std::array<int32_t, 16> g_blk{}, g_row{};
            for (uint32_t g = 0u; g < 16u; ++g) {
                int32_t ci = -1;
                if (!use_cand) {
                    ci = static_cast<int32_t>(128u * t + 8u * g);
                } else {
                    const uint32_t cg = 16u * t + g;
                    if (cg < MC) {
                        const int32_t cb = cand[r * MC + cg];
                        ci = (cb < 0) ? -1 : 8 * cb;
                    }
                }
                const bool ok = (ci >= 0 && static_cast<uint32_t>(ci) < C &&
                                 static_cast<uint32_t>(ci) / B < MB);
                g_blk[g] = ok ? block_tables[r * MB + (static_cast<uint32_t>(ci) / B)] : 0;
                g_row[g] = ok ? static_cast<int32_t>(static_cast<uint32_t>(ci) % B) : 0;
                if (ok) {
                    const uint32_t rem = C - static_cast<uint32_t>(ci);
                    nv += (rem < 8u) ? rem : 8u;
                }
            }
            for (uint32_t s_loc = 0u; s_loc < 128u; ++s_loc) {
                const uint32_t s_glob = 128u * t + s_loc;
                if (s_loc >= nv) {
                    scores_out[r * S + s_glob] = kNegInfBf16;
                    continue;
                }
                const uint32_t g   = s_loc >> 3u;
                const uint32_t off = s_loc & 7u;
                const uint16_t* kptr = keys_pool + (static_cast<size_t>(g_blk[g]) * B +
                                                    static_cast<size_t>(g_row[g] + off)) * 128u;
                float acc = 0.0f;
                for (uint32_t h = 0u; h < H; ++h) {
                    const uint16_t* qptr = q_bf16 + (static_cast<size_t>(r) * H + h) * 128u;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        dot += bf16_to_f32(qptr[d]) * bf16_to_f32(kptr[d]);
                    }
                    const float d_bf = bf16_round_f32(dot);
                    const float relu = (d_bf > 0.0f) ? d_bf : 0.0f;
                    const float term = bf16_round_f32(relu * weff[h]);
                    acc += term;
                }
                scores_out[r * S + s_glob] = f32_to_bf16_rhne(acc);
            }
        }
    }
}

// Exact reference simulating our BF16 MME Indexer pipeline:
//   gather_k_bf16 -> BF16 MME GEMM (FP32 accum -> BF16 RHNE) -> idx_mme_reduce_bf16.
inline void mme_indexer_bf16_cpu_ref(const uint16_t* q_bf16,
                                     const uint16_t* w_bf16,
                                     const int32_t*  positions,
                                     const int32_t*  block_tables,
                                     const uint16_t* keys_pool,
                                     const int32_t*  cand,
                                     uint16_t*       scores_out,
                                     uint32_t R, uint32_t H, uint32_t S,
                                     uint32_t B, uint32_t N_blks, uint32_t MB, uint32_t MC,
                                     uint32_t ratio, bool use_cand, float w_scale,
                                     uint32_t r_tile, uint32_t s_tile, uint32_t bt_row) {
    constexpr uint16_t kNegInfBf16 = 0xFF80u;
    uint32_t s_valid_max = 0u;
    for (uint32_t r = 0u; r < R; ++r) {
        if (positions[r] >= 0) {
            const uint32_t C = static_cast<uint32_t>(positions[r] + 1) / ratio;
            if (C > s_valid_max) s_valid_max = C;
        }
    }
    std::vector<uint16_t> k_sram(size_t(s_tile) * 128u, 0u);
    std::vector<uint16_t> dots_sram(size_t(r_tile) * H * s_tile, 0u);

    for (uint32_t s_start = 0u; s_start < S; s_start += s_tile) {
        const uint32_t s_step = std::min(s_tile, S - s_start);
        // Step 1: `banz_dsv41_idx_k_gather_bf16` (Mode 0).
        std::fill(k_sram.begin(), k_sram.end(), uint16_t{0u});
        for (uint32_t j = 0u; j < s_step; ++j) {
            const uint32_t s = s_start + j;
            int32_t ci = static_cast<int32_t>(s);
            if (use_cand) {
                const uint32_t g = s >> 3u;
                if (g >= MC) {
                    ci = -1;
                } else {
                    const int32_t cb = cand[bt_row * MC + g];
                    ci = (cb < 0) ? -1 : (cb * 8 + static_cast<int32_t>(s & 7u));
                }
            }
            if (ci >= 0 && static_cast<uint32_t>(ci) < s_valid_max) {
                const uint32_t lb = static_cast<uint32_t>(ci) / B;
                const uint32_t bo = static_cast<uint32_t>(ci) % B;
                if (lb < MB) {
                    const int32_t pb = block_tables[bt_row * MB + lb];
                    if (pb >= 0 && static_cast<uint32_t>(pb) < N_blks) {
                        const uint16_t* src = keys_pool + (size_t(pb) * B + bo) * 128u;
                        std::memcpy(k_sram.data() + size_t(j) * 128u, src, 128u * sizeof(uint16_t));
                    }
                }
            }
        }

        // Step 2 + 3: per R-tile BF16 MME GEMM -> `banz_dsv41_idx_mme_reduce_bf16`.
        for (uint32_t r_start = 0u; r_start < R; r_start += r_tile) {
            const uint32_t r_step = std::min(r_tile, R - r_start);
            // MME GEMM [r_step * H, 128] x [s_step, 128]^T -> BF16 [r_step * H, s_step]
            for (uint32_t rl = 0u; rl < r_step; ++rl) {
                const uint32_t r = r_start + rl;
                for (uint32_t h = 0u; h < H; ++h) {
                    const uint16_t* qptr = q_bf16 + (size_t(r) * H + h) * 128u;
                    for (uint32_t j = 0u; j < s_step; ++j) {
                        const uint16_t* kptr = k_sram.data() + size_t(j) * 128u;
                        float dot = 0.0f;
                        for (uint32_t d = 0u; d < 128u; ++d) {
                            dot += bf16_to_f32(qptr[d]) * bf16_to_f32(kptr[d]);
                        }
                        dots_sram[(size_t(rl) * H + h) * s_step + j] = f32_to_bf16_rhne(dot);
                    }
                }
            }
            // Epilogue `banz_dsv41_idx_mme_reduce_bf16`.
            for (uint32_t rl = 0u; rl < r_step; ++rl) {
                const uint32_t r = r_start + rl;
                const int32_t pv = positions[r];
                if (pv < 0) continue;
                const uint32_t C = static_cast<uint32_t>(pv + 1) / ratio;
                uint32_t row_valid_s = C;
                if (use_cand) {
                    row_valid_s = s_start;
                    const uint32_t cg_lo  = s_start >> 3u;
                    const uint32_t cg_end = (s_start + s_step) >> 3u;
                    const uint32_t hi_lim = std::min(MC, cg_end);
                    for (uint32_t cg = cg_lo; cg < hi_lim; ++cg) {
                        const int32_t cb = cand[r * MC + cg];
                        if (cb < 0 || static_cast<uint32_t>(cb * 8) >= C) break;
                        const uint32_t rem = C - static_cast<uint32_t>(cb * 8);
                        row_valid_s = (cg << 3u) + ((rem < 8u) ? rem : 8u);
                    }
                }
                std::vector<float> weff(H);
                for (uint32_t h = 0u; h < H; ++h) {
                    weff[h] = bf16_round_f32(bf16_to_f32(w_bf16[r * H + h]) * w_scale);
                }
                for (uint32_t j = 0u; j < s_step; ++j) {
                    const uint32_t s_glob = s_start + j;
                    if (s_glob >= row_valid_s) {
                        scores_out[r * S + s_glob] = kNegInfBf16;
                        continue;
                    }
                    float acc = 0.0f;
                    for (uint32_t h = 0u; h < H; ++h) {
                        const float d = bf16_to_f32(dots_sram[(size_t(rl) * H + h) * s_step + j]);
                        const float r_val = (d > 0.0f) ? d : 0.0f;
                        acc += bf16_round_f32(r_val * weff[h]);
                    }
                    scores_out[r * S + s_glob] = f32_to_bf16_rhne(acc);
                }
            }
        }
    }
}

} // namespace mme_indexer_ref

} // namespace banz::dsv41
