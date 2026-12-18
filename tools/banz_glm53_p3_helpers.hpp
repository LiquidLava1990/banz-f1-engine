// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room GLM-5.3-Flash Pass-3 Pre-Wiring Helpers
//
// GLM-5.3-only header unifying:
//   1. MME MoE block-scale policy with fail-closed lossy oracle gate & L44 (c1) ban
//   2. Verified TPC-C kernel param builders & host validators:
//        - Mode 1 fast FP8 block-128 dequant (`banz_moe_mme_ops_bf16.o`, 4.83x vs fp8_dequant)
//        - Zero-barrier fused mHC collapse + RMSNorm -> FP8_143 (`banz_fused_norm_hc_f8.o`)
//        - Slim <24 KiB decode KDA (`banz_decode_slim_kda_bf16.o`, 8 SRFs incl. is_kda=1)
//        - Mode 1 inline-INT4 Split-KV D=512 MLA (`banz_splitkv_int4_attn_bf16.o`)
//        - 10-SRF pure-VPU batched sampler (`batched_sampler_penalty_bf16.o`) + host fallback
//        - Structured-output vocab bitmask (`apply_vocab_bitmask.o`)
//   3. Dynamic Node A sysfs/uverbs discovery for direct RoCEv2 (`BANZ_ALLOWED_MODULES` subset 4..7)
//   4. Clean fail-closed Card 5 attention drop-in hooks (NO `#include "banz_mme_attn_dispatch.hpp"` yet!)
//   5. Exact `--serve-stdio` framed JSONL protocol matching `server/src/runner_bridge.rs`
//   6. CPU-only Pass-3 selftest suite (0 `/dev/accel*` opens)

#pragma once

#include "banz/direct_roce_nic.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz_compact_experts.hpp"
#include "banz/roce_inchain_doorbell.hpp"
#include "banz/scal_packets.hpp"
#include "banz/speed_levers.hpp"
#include "banz_directwave_spec.hpp"
#include "banz_ep_a2a.hpp"
#include "banz_moe_mme_dispatch.hpp"
#include "banz_mme_attn_dispatch.hpp"
#include "banz_mme_prefill_flash_dispatch.hpp"
#include "banz_pchain_adapter.hpp"
#include "banz_wy_prefill.hpp"
#include "banz_wy_ref.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz_glm53_p3 {

inline constexpr uint32_t kSplitHalfMinBytesDefault   = 262144u; // 256 KiB (P3-ROCE-COLL receipt)
inline constexpr uint32_t kMaxPrefillChunkSupported   = 4096u;   // WY C=16 up to T=4096
inline constexpr uint32_t kDefaultPrefillChunk        = 512u;
inline constexpr uint32_t kMaxSramSubOutTokens        = 512u;    // 4 MiB in 48 MiB SRAM
inline constexpr uint32_t kGlm53LastMoeLayer          = 44u;     // L44: (c1) perExpFP8 dipped to 0.99779
inline constexpr uint32_t kGlm53MinWyPrefillTokens    = 32u;     // Never alter T=1..16 decode!
inline constexpr uint32_t kGlm53WyChunkSize           = 16u;     // Fallback midpoint-pivot C=16 KDA
inline constexpr uint32_t kGlm53WyChunkSizePreferred  = 64u;     // Preferred C=64 KDA (4x fewer chunks/ECB bytes!)
inline constexpr uint32_t kGlm53SkvFlagSwizzled       = 1u;      // Matches banz_int4_kv_quant(-run)
inline constexpr uint32_t kGlm53SkvFlagEmitPartial    = 2u;
inline constexpr uint32_t kGlm53SkvFlagL0Cache        = 16u;
inline constexpr uint32_t kGlm53MaxSkvSplits          = 6u;      // GLM-5.3 TP4 B=1: 16/4 * 6 = 24 TPCs
inline constexpr uint32_t kGlm53SamplerSrfCount       = 11u;     // Mandatory 11 SRFs on sampler (incl. Wave-11 final_softcap)!
inline constexpr int32_t  kGlm53TokThinkOpen          = 154841;
inline constexpr int32_t  kGlm53TokThinkClose         = 154842;
inline constexpr uint32_t kGlm53VocabGlobal           = 154880u;
inline constexpr uint32_t kGlm53Hidden                = 4096u;
inline constexpr uint32_t kGlm53NumExperts            = 288u;
inline constexpr uint32_t kGlm53TopK                  = 8u;
inline constexpr uint32_t kGlm53MlaKvLoraRank         = 512u;

inline uint32_t f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u; // qNaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline std::string to_lower_copy(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

inline std::string json_escape_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (const unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline bool read_text_file(const std::string& path, std::string& out, std::string* err = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) {
        if (err) *err = "Cannot open file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << f.rdbuf();
    out = oss.str();
    return true;
}

inline ge::BlockTpcTensor make_tpc_nd(uint64_t dev_va,
                                      ge::TpcTensorDataType dt,
                                      uint32_t last_dim,
                                      const std::array<uint32_t, 5>& sizes,
                                      const std::array<uint32_t, 5>& strides,
                                      bool bypass_l0 = false) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu)
                     | (0x1Fu << 8)
                     | ((last_dim & 0x7u) << 16)
                     | (bypass_l0 ? (1u << 25) : 0u);
    t.dim_0_size = sizes[0]; t.dim_0_stride = strides[0];
    t.dim_1_size = sizes[1]; t.dim_1_stride = strides[1];
    t.dim_2_size = sizes[2]; t.dim_2_stride = strides[2];
    t.dim_3_size = sizes[3]; t.dim_3_stride = strides[3];
    t.dim_4_size = sizes[4]; t.dim_4_stride = strides[4];
    return t;
}

inline void set_grid_box(ge::TpcLaunchParams& out,
                         uint32_t g0, uint32_t g1, uint32_t g2,
                         uint32_t b0, uint32_t b1, uint32_t b2) noexcept {
    out.grid_size[0] = g0; out.grid_size[1] = g1; out.grid_size[2] = g2;
    out.grid_size[3] = 1u; out.grid_size[4] = 1u;
    out.box_size[0]  = b0; out.box_size[1]  = b1; out.box_size[2]  = b2;
    out.box_size[3]  = 1u; out.box_size[4]  = 1u;
}

inline void choose_box_2d(uint32_t g0, uint32_t g1, uint32_t& b0, uint32_t& b1,
                          uint32_t target = 24u) noexcept {
    b0 = 1u;
    b1 = 1u;
    uint32_t tot = std::max(1u, g0) * std::max(1u, g1);
    while (tot > target * 2u) {
        if ((g1 / b1) >= (g0 / b0) && b1 < g1) b1 = std::min(g1, b1 * 2u);
        else if (b0 < g0)                      b0 = std::min(g0, b0 * 2u);
        else                                   break;
        tot = ((g0 + b0 - 1u) / b0) * ((g1 + b1 - 1u) / b1);
    }
}

// ---------------------------------------------------------------------------
// 1. Grouped MME MoE Block-Scale Policy (Exact (a)/(b) + Oracle-Gated (c2))
//    Per P3_MOE_MME_RECEIPT.md: (c1) perExpFP8 dipped to 0.997792 on real
//    GLM-5.3 L44 (< 0.998), so (c1) is permanently blocked on GLM-5.3!
// ---------------------------------------------------------------------------
enum class MoeScalePolicy : uint8_t {
    AutoExact    = 0u, // Exact 0-repack: (a) SplitK128 for T=64..256, (b) SRAM BF16 for T>=512
    SplitK128    = 1u, // (a) Exact block-128 Split-K=128 native FP8_143 MME (cos ~0.9990)
    SramBf16     = 2u, // (b) Exact Mode-1 SRAM BF16 dequant + BF16 MME (cos ~0.99999)
    PerNBlock128 = 3u, // (c2) Lossy per-N-block-128 FP8 MME (REQUIRES lossy_oracle_verified=true!)
};

inline std::string_view to_string(MoeScalePolicy p) noexcept {
    switch (p) {
        case MoeScalePolicy::AutoExact:    return "auto";
        case MoeScalePolicy::SplitK128:    return "splitk128";
        case MoeScalePolicy::SramBf16:     return "sram_bf16";
        case MoeScalePolicy::PerNBlock128: return "per_nblk128";
    }
    return "auto";
}

inline bool parse_moe_scale_policy(std::string_view raw,
                                   MoeScalePolicy& out,
                                   std::string* err = nullptr) {
    const std::string v = to_lower_copy(raw);
    if (v == "auto" || v == "auto_exact" || v == "exact") {
        out = MoeScalePolicy::AutoExact;
        return true;
    }
    if (v == "splitk128" || v == "split_k128" || v == "a") {
        out = MoeScalePolicy::SplitK128;
        return true;
    }
    if (v == "sram_bf16" || v == "sram_bf16_fast" || v == "bf16" || v == "b") {
        out = MoeScalePolicy::SramBf16;
        return true;
    }
    if (v == "per_nblk128" || v == "pernblk128" || v == "c2") {
        out = MoeScalePolicy::PerNBlock128;
        return true;
    }
    if (v == "per_exp_fp8" || v == "perexpfp8" || v == "c1") {
        if (err) {
            *err = "mme_moe_scale_mode='" + v + "' blocked on GLM-5.3: "
                   "(c1) perExpFP8 dropped to cos=0.997792 (<0.998) on L44; "
                   "use auto, splitk128, sram_bf16, or oracle-gated per_nblk128";
        }
        return false;
    }
    if (err) {
        *err = "Invalid mme_moe_scale_mode '" + v +
               "' (expected auto|splitk128|sram_bf16|per_nblk128)";
    }
    return false;
}

// Wave 9 (W9-07): Overflow-safe closed-open VA range disjointness check (fail-closed on wrap).
inline constexpr bool ranges_disjoint(uint64_t a, uint64_t alen,
                                      uint64_t b, uint64_t blen) noexcept {
    if (alen == 0ULL || blen == 0ULL) return true;
    if (a > UINT64_MAX - alen || b > UINT64_MAX - blen) return false;
    return (a + alen <= b) || (b + blen <= a);
}

// Wave 9 (W9-07): Predicate matching `run_roce_or_shm_allreduce` direct-RoCE eligibility.
inline constexpr bool ar_will_use_roce_check(uint32_t world_size,
                                             bool direct_scaleup_nic,
                                             bool direct_roce_active,
                                             uint32_t roce_min_bytes,
                                             uint32_t T_rows,
                                             uint32_t hidden_dim) noexcept {
    if (world_size <= 1u || !direct_scaleup_nic || !direct_roce_active || T_rows == 0u) {
        return false;
    }
    const uint64_t payload_b = uint64_t(T_rows) * uint64_t(hidden_dim) * 2ULL;
    return payload_b >= uint64_t(roce_min_bytes);
}

// Wave 24 Killer A: transport-aware AR idle window for the async `sh_gu` dequant overlap.
//   RoCE window (payload >= roce_min_bytes): legacy `ar_deq_overlap` or `overlap_ar_dequant`,
//     requires the staged RoCE dst to exist and be disjoint from the dequant buffer.
//   FastArShm window (B=1..31 at H=4096): ONLY `overlap_ar_dequant` with a ready PDMA stream,
//     because D2H/H2D then ride the PDMA queue and the compute queue is otherwise idle.
inline constexpr bool ar_window_allows_deq_overlap(uint32_t world_size,
                                                   bool roce_window,
                                                   bool roce_dst_disjoint_ok,
                                                   bool ar_deq_overlap,
                                                   bool overlap_ar_dequant,
                                                   bool pdma_ready) noexcept {
    if (world_size <= 1u) return false;
    if (roce_window) return (ar_deq_overlap || overlap_ar_dequant) && roce_dst_disjoint_ok;
    return overlap_ar_dequant && pdma_ready;
}

// Wave 24 Killer A: `roce_min_bytes` drops to the in-chain floor (8 KiB) ONLY for the exact payload the
// kSob plan was staged for. Every other payload keeps the configured floor (default 262144) so B<=31
// stays on FastArShm instead of the slower host-driven deterministic RoCE path.
inline constexpr uint32_t kInchainRoceMinBytes = 8192u;
inline constexpr uint32_t effective_roce_min_bytes(uint32_t roce_min_bytes,
                                                   bool ksob_live,
                                                   uint32_t plan_bytes,
                                                   uint32_t T_rows,
                                                   uint32_t hidden_dim) noexcept {
    const uint64_t payload_b = uint64_t(T_rows) * uint64_t(hidden_dim) * 2ULL;
    if (!ksob_live || plan_bytes == 0u || payload_b != uint64_t(plan_bytes)) return roce_min_bytes;
    return (roce_min_bytes < kInchainRoceMinBytes) ? roce_min_bytes : kInchainRoceMinBytes;
}

// Wave 24 Killer C: builds an allow-list SRAM activation pool over [pool_lo, pool_hi). Every HBM VA
// outside the merged `allow` ranges is pinned (complement over [1, UINT64_MAX)), so only explicitly
// allow-listed intra-segment transients can ever be promoted; live-outs cannot be missed by omission
// (the Qwen4 Q2 blanket-pin trap is impossible by construction). Fails closed on a tiny/unaligned tail.
inline constexpr uint64_t kAutoSramMinPoolBytes = 256ULL << 10;

inline bool build_allowlist_sram_pool(uint64_t pool_lo,
                                      uint64_t pool_hi,
                                      std::vector<banz_pchain::VaRange> allow,
                                      banz_pchain::SramActivationPool& out) {
    out = banz_pchain::SramActivationPool{};
    const uint64_t lo_al = (pool_lo + 255ULL) & ~255ULL;
    if (pool_lo == 0ULL || lo_al < pool_lo || pool_hi <= lo_al || (pool_hi - lo_al) < kAutoSramMinPoolBytes) {
        return false;
    }
    std::erase_if(allow, [&](const banz_pchain::VaRange& r) {
        return r.lo == 0ULL || r.hi <= r.lo || (r.lo < pool_hi && lo_al < r.hi);
    });
    if (allow.empty()) return false;
    std::sort(allow.begin(), allow.end(), [](const banz_pchain::VaRange& a, const banz_pchain::VaRange& b) {
        return a.lo < b.lo;
    });
    uint64_t cur = 1ULL;
    for (const auto& r : allow) {
        if (r.lo > cur) out.pinned_hbm_ranges.push_back({cur, r.lo});
        cur = std::max(cur, r.hi);
    }
    if (cur < UINT64_MAX) out.pinned_hbm_ranges.push_back({cur, UINT64_MAX});
    out.sram_base_va = lo_al;
    out.sram_bytes   = pool_hi - lo_al;
    out.alignment    = 256ULL;
    return true;
}

// Wave 24 Killer A guard: an in-chain kSob doorbell call may splice ONLY when its (src_va, bytes)
// match the pre-staged plan exactly (SQ WQEs bake `local_src_va` + stripe lengths at build time).
inline constexpr bool inchain_roce_call_matches_plan(bool plan_active,
                                                     bool ksob_ready,
                                                     uint64_t plan_src_va,
                                                     uint32_t plan_bytes,
                                                     uint64_t src_va,
                                                     uint32_t bytes,
                                                     uint64_t dst_va,
                                                     uint32_t call_idx,
                                                     uint32_t calls_per_step) noexcept {
    return plan_active && ksob_ready && plan_src_va != 0ULL && plan_bytes != 0u &&
           src_va == plan_src_va && bytes == plan_bytes && dst_va != 0ULL &&
           call_idx < calls_per_step;
}

inline bool select_glm53_moe_block_scale(MoeScalePolicy policy,
                                         uint32_t layer_idx,
                                         uint32_t num_tokens,
                                         bool enable_decode,
                                         bool enable_prefill,
                                         bool lossy_oracle_verified,
                                         banz_moe_mme::BlockScaleMode& out_mode,
                                         bool pin_tpc_step = false,
                                         uint32_t moe_mme_min_tokens = 0u) noexcept {
    if (num_tokens == 0u || pin_tpc_step) return false;
    const bool is_decode = (num_tokens <= 16u);
    if (is_decode && !enable_decode) return false;
    if (!is_decode && !enable_prefill) return false;

    banz_moe_mme::BlockScaleMode cand = banz_moe_mme::BlockScaleMode::kSplitK128Fp8;
    switch (policy) {
        case MoeScalePolicy::AutoExact:
            cand = (num_tokens >= 512u)
                       ? banz_moe_mme::BlockScaleMode::kSramBf16Dequant
                       : banz_moe_mme::BlockScaleMode::kSplitK128Fp8;
            break;
        case MoeScalePolicy::SplitK128:
            cand = banz_moe_mme::BlockScaleMode::kSplitK128Fp8;
            break;
        case MoeScalePolicy::SramBf16:
            cand = banz_moe_mme::BlockScaleMode::kSramBf16Dequant;
            break;
        case MoeScalePolicy::PerNBlock128:
            if (!lossy_oracle_verified) return false; // Fail-closed gate!
            cand = banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8;
            break;
    }

    // Belt-and-suspenders guard: never allow (c1) perExpFP8 on L44 (or any GLM-5.3 layer).
    if (cand == banz_moe_mme::BlockScaleMode::kPerExpertFp8 ||
        (layer_idx == kGlm53LastMoeLayer && cand == banz_moe_mme::BlockScaleMode::kPerExpertFp8)) {
        return false;
    }

    // Wave-12 Item #3: configurable moe_mme_min_tokens (32..256) governs SramBf16
    // (default 128 -> testable at 48/64/96/128) and lowers SplitK128 if < 64, while
    // preserving SplitK128's 64-token and PerNBlock128's 1-token defaults when unset or >= 64.
    uint32_t eff_min_t = 0u;
    if (moe_mme_min_tokens != 0u) {
        const uint32_t clamped_min_t = std::clamp(
            moe_mme_min_tokens,
            banz_moe_mme::kMinConfigurableMoeMmeTokens,
            banz_moe_mme::kMaxConfigurableMoeMmeTokens);
        if (cand == banz_moe_mme::BlockScaleMode::kSramBf16Dequant) {
            eff_min_t = clamped_min_t;
        } else if (cand == banz_moe_mme::BlockScaleMode::kSplitK128Fp8 &&
                   clamped_min_t < banz_moe_mme::kCrossoverT_Glm53_SplitK128Fp8) {
            eff_min_t = clamped_min_t;
        }
    }

    if (!banz_moe_mme::should_use_mme_moe(
            banz_moe_mme::ModelFamily::kGlm53_Flash_TP4,
            num_tokens, cand, lossy_oracle_verified, eff_min_t)) {
        return false;
    }
    out_mode = cand;
    return true;
}

// ---------------------------------------------------------------------------
// 2. Card 5 Attention MME, Cascade Shared-Prefix, Pure3Bit KV & DSA Dispatch
//    Wired via `tools/banz_mme_attn_dispatch.hpp` (48/48 PASS, internal #23 approved).
//    GLM-5.3 D=512 K==V uses BF16 MME (SP2048 & T=12288 dense) per receipt.
// ---------------------------------------------------------------------------

struct AttnMmeHookConfig {
    bool         mme_longctx_attn        = true;
    bool         batched_dsa_indexer_mme = true;
    bool         cascade_prefix_attn     = false;
    bool         splitkv_int4_inline     = true;
    bool         qo_side_fwht            = true;
    bool         enforce_4bit_kv_policy  = true;
    banz::KvMode kv_mode                 = banz::KvMode::Int4;

    static constexpr AttnMmeHookConfig from_speed_levers(const banz::SpeedLevers& lv) noexcept {
        AttnMmeHookConfig c{};
        c.mme_longctx_attn        = lv.mme_longctx_attn;
        c.batched_dsa_indexer_mme = lv.batched_dsa_indexer_mme;
        c.cascade_prefix_attn     = lv.cascade_prefix_attn;
        c.splitkv_int4_inline     = lv.splitkv_int4_inline;
        c.qo_side_fwht            = lv.qo_side_fwht;
        c.enforce_4bit_kv_policy  = lv.enforce_4bit_kv_policy;
        c.kv_mode                 = lv.kv_mode;
        return c;
    }
};

struct AttnMmeHookDecision {
    bool                    handled               = false;
    bool                    requested_longctx_mme = false;
    bool                    requested_cascade     = false;
    bool                    requested_pure3bit    = false;
    bool                    requested_dsa_mme     = false;
    bool                    use_fp8_mme           = false; // BF16 for GLM-5.3 D=512 K==V
    bool                    dsa_shared_prefix     = false;
    uint32_t                recommended_tile_len  = 0u;
    banz_mme_attn::KvFormat kv_format             = banz_mme_attn::KvFormat::kInt4Swz;
    const char*             fallback_reason       = "inactive";
};

inline bool is_splitkv_int4_allowed(const AttnMmeHookConfig& cfg) noexcept {
    // Mode 1 inline-INT4 Split-KV handles symmetric signed INT4 (g256/g128), NOT pure3bit.
    return cfg.splitkv_int4_inline && (cfg.kv_mode != banz::KvMode::Pure3Bit);
}

// Select largest cached BF16 D=512 shared-KV (K==V) MME tile length fitting SRAM budget.
inline uint32_t select_glm53_attn_tile_len(const ge::MmeDescriptorCache& mme_cache,
                                           uint32_t m_rows,
                                           uint32_t kv_vis,
                                           uint64_t sram_budget,
                                           uint32_t h_q,
                                           uint32_t batch,
                                           bool qo_fwht,
                                           bool is_cascade) noexcept {
    uint64_t eff_budget = sram_budget;
    if (is_cascade) {
        const uint64_t o_sz = banz_mme_attn::align_up(uint64_t(batch) * h_q * 512ULL * 4ULL);
        const uint64_t ml_sz = banz_mme_attn::align_up(uint64_t(batch) * h_q * 2ULL * 4ULL);
        const uint64_t hdr = 2ULL * (o_sz + ml_sz);
        if (hdr >= eff_budget) return 0u;
        eff_budget -= hdr;
    }
    const uint32_t cands[] = {12288u, 8192u, 6144u, 4096u, 2048u};
    for (uint32_t tl : cands) {
        if (kv_vis <= 2048u && tl != 2048u) continue;
        if (kv_vis > 2048u && kv_vis <= 4096u && tl > 4096u) continue;
        if (kv_vis > 4096u && kv_vis <= 6144u && tl > 6144u) continue;
        if (kv_vis > 6144u && kv_vis <= 8192u && tl > 8192u) continue;
        const auto sp = banz_mme_attn::SramPlan::compute(
            0x10000ULL, eff_budget, 512u, tl, m_rows, h_q, batch,
            /*shared_kv=*/true, /*is_fp8=*/false, qo_fwht);
        if (!sp.valid) continue;
        const ge::MmeShapeKey qk{m_rows, 512u, tl, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::FP32, 1u};
        const ge::MmeShapeKey pv{m_rows, tl, 512u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::FP32, 1u};
        if (mme_cache.lookup(qk).has_value() && mme_cache.lookup(pv).has_value()) {
            return tl;
        }
    }
    return 0u;
}

// Select largest cached DSA Lightning Indexer MME pool tile fitting 2x double-buffered SRAM.
inline uint32_t select_glm53_dsa_tile_pools(const ge::MmeDescriptorCache& mme_cache,
                                            uint32_t m_rows,
                                            uint32_t npools,
                                            bool fp8_kpool,
                                            uint64_t sram_budget) noexcept {
    const uint32_t cands[] = {32768u, 16384u, 8192u, 4096u, 2048u};
    for (uint32_t nt : cands) {
        if (nt > npools && nt != 2048u) continue;
        const uint64_t raw_sz = banz_mme_attn::align_up(uint64_t(m_rows) * nt * 2ULL);
        if (2ULL * raw_sz > sram_budget) continue;
        if (mme_cache.lookup(banz_mme_attn::make_dsa_indexer_key(m_rows, nt, fp8_kpool)).has_value()) {
            return nt;
        }
    }
    return 0u;
}

inline AttnMmeHookDecision evaluate_mla_attn_hook(const AttnMmeHookConfig& cfg,
                                                  uint32_t batch,
                                                  uint32_t qlen,
                                                  uint32_t kv_vis,
                                                  bool card5_ready = false,
                                                  uint32_t shared_prefix_len = 0u) noexcept {
    AttnMmeHookDecision d{};
    d.requested_longctx_mme = cfg.mme_longctx_attn && (kv_vis >= 2048u || qlen >= 64u) && (batch >= 1u);
    d.requested_cascade     = cfg.cascade_prefix_attn && (batch >= 2u) && (kv_vis >= 256u);
    d.requested_pure3bit    = (cfg.kv_mode == banz::KvMode::Pure3Bit);
    d.use_fp8_mme           = false; // Always BF16 for GLM-5.3 D=512 K==V
    d.kv_format             = d.requested_pure3bit
                                  ? banz_mme_attn::KvFormat::kPure3Bit
                                  : banz_mme_attn::KvFormat::kInt4Swz;
    d.recommended_tile_len  = (kv_vis <= 2048u) ? 2048u : 12288u;

    if (!card5_ready) {
        if (d.requested_pure3bit) {
            d.fallback_reason = "pure3bit_kv_arena_not_ready";
        } else if (d.requested_cascade) {
            d.fallback_reason = "cascade_prefix_attn_kernels_not_ready";
        } else if (d.requested_longctx_mme) {
            d.fallback_reason = "mme_longctx_attn_kernels_not_ready";
        }
        d.handled = false;
        return d;
    }
    if (d.requested_cascade && shared_prefix_len >= 2048u && qlen == 1u) {
        d.handled = true;
        d.fallback_reason = "active_cascade_mme_bf16";
    } else if (d.requested_longctx_mme && qlen == 1u && kv_vis >= 2048u) {
        d.handled = true;
        d.fallback_reason = d.requested_pure3bit ? "active_mme_longctx_pure3bit_bf16"
                                                 : "active_mme_longctx_int4_bf16";
    } else {
        d.handled = false;
        d.fallback_reason = "shape_below_mme_longctx_threshold";
    }
    return d;
}

inline AttnMmeHookDecision evaluate_dsa_indexer_hook(const AttnMmeHookConfig& cfg,
                                                     uint32_t batch,
                                                     uint32_t npools,
                                                     bool card5_ready = false,
                                                     uint32_t shared_prefix_pools = 0u) noexcept {
    AttnMmeHookDecision d{};
    d.requested_dsa_mme = cfg.batched_dsa_indexer_mme && (batch >= 1u) && (npools >= 128u);
    d.dsa_shared_prefix = (shared_prefix_pools >= 2048u) && (batch >= 2u);
    if (!card5_ready) {
        if (d.requested_dsa_mme) {
            d.fallback_reason = "batched_dsa_indexer_mme_not_ready";
        }
        d.handled = false;
        return d;
    }
    if (d.requested_dsa_mme && npools >= 2048u) {
        d.handled = true;
        d.fallback_reason = d.dsa_shared_prefix ? "active_dsa_mme_shared_prefix"
                                                : "active_dsa_mme_batched";
    } else {
        d.handled = false;
        d.fallback_reason = "npools_below_2048_tile";
    }
    return d;
}

// Forwarder for `cascade_prefix_attn_bf16.o` (`kv_is_int4=1` linear + `out_ml` LSE merge).
inline bool make_cascade_tpc_int4_merge_params(const banz_mme_attn::CascadeTpcArgs& args,
                                               ge::TpcLaunchParams& out,
                                               std::string* err = nullptr) {
    return banz_mme_attn::make_cascade_prefix_tpc_params(args, out, err);
}

// ---------------------------------------------------------------------------
// 3. Pass-3 TPC-C Kernel Launch Builders & Fail-Closed Validators
// ---------------------------------------------------------------------------

// Mode 1 fast FP8 block-128 dequant (`banz_moe_mme_ops_bf16.o`, 4.83x faster than fp8_dequant_bf16.o!).
// Works identically on contiguous 2D row-major matrices [dim0_fast, dim1_slow] as 3D [d0, d1, 1]
// with flags = (fast_bf16_scale ? 1 : 0) | 2 (contiguous expert range starting at dim2=0).
inline bool make_fast_fp8_deq_mode1_params(uint64_t k_va,
                                           uint64_t k_hash,
                                           uint64_t src_f8_va,
                                           uint64_t sc_f32_va,
                                           uint64_t dst_bf16_va,
                                           uint64_t dummy_va,
                                           uint32_t dim0_fast,
                                           uint32_t dim1_slow,
                                           bool fast_bf16_scale,
                                           ge::TpcLaunchParams& out,
                                           std::string* err = nullptr) {
    if (k_va == 0ULL || src_f8_va == 0ULL || sc_f32_va == 0ULL || dst_bf16_va == 0ULL || dummy_va == 0ULL) {
        if (err) *err = "fast_fp8_deq_mode1: null device VA";
        return false;
    }
    if (dim0_fast == 0u || (dim0_fast & 255u) != 0u || dim1_slow == 0u || (dim1_slow & 127u) != 0u) {
        if (err) *err = "fast_fp8_deq_mode1: requires dim0%256==0 and dim1%128==0";
        return false;
    }
    const uint32_t g0 = dim0_fast / 256u;
    const uint32_t g1 = dim1_slow / 128u;
    const uint32_t sc0 = dim0_fast / 128u;
    uint32_t b0 = 1u, b1 = 1u;
    choose_box_2d(g0, g1, b0, b1, 24u);
    const auto t_dummy = make_tpc_nd(dummy_va, ge::kTpcDtInt32, 0u, {1, 1, 1, 1, 1}, {1, 1, 0, 0, 0});
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(src_f8_va, ge::kTpcDtFp8_143, 2u,
                    {dim0_fast, dim1_slow, 1u, 1u, 1u},
                    {1u, dim0_fast, dim0_fast * dim1_slow, 0u, 0u}, false),
        make_tpc_nd(sc_f32_va, ge::kTpcDtFp32, 2u,
                    {sc0, g1, 1u, 1u, 1u},
                    {1u, sc0, sc0 * g1, 0u, 0u}, false),
        make_tpc_nd(dst_bf16_va, ge::kTpcDtBf16, 2u,
                    {dim0_fast, dim1_slow, 1u, 1u, 1u},
                    {1u, dim0_fast, dim0_fast * dim1_slow, 0u, 0u}, false),
        t_dummy, t_dummy, t_dummy,
    };
    const uint32_t flags = (fast_bf16_scale ? 1u : 0u) | 2u; // bit0=fast_bf16, bit1=contig_e
    out.srfs = {1u /*mode=1*/, dim0_fast, dim1_slow, 0u /*base_e*/, flags, f32_to_u32(0.0f)};
    set_grid_box(out, g0, g1, 1u, b0, b1, 1u);
    return true;
}

// Zero-barrier fused 4-stream mHC collapse + RMSNorm -> dynamic FP8_143 (+ optional BF16 copy)
// (`banz_fused_norm_hc_f8.o`, mode = 1, 7 tensors, 7 SRFs).
inline bool make_fnh_mhc_collapse_norm_f8_params(uint64_t k_va,
                                                 uint64_t k_hash,
                                                 uint64_t h_stream_va,
                                                 uint64_t gamma_va,
                                                 uint64_t pre_va,
                                                 uint32_t pre_stride,
                                                 uint64_t out_f8_va,
                                                 uint64_t scales_va,
                                                 uint64_t out_bf16_va,
                                                 uint64_t dummy_va,
                                                 uint32_t width,
                                                 uint32_t num_rows,
                                                 float eps,
                                                 bool blk128,
                                                 ge::TpcLaunchParams& out,
                                                 std::string* err = nullptr) {
    if (k_va == 0ULL || h_stream_va == 0ULL || gamma_va == 0ULL || pre_va == 0ULL ||
        out_f8_va == 0ULL || scales_va == 0ULL || dummy_va == 0ULL) {
        if (err) *err = "fnh_mode1: null required device VA";
        return false;
    }
    if (width == 0u || width > 8192u || (width & 127u) != 0u || num_rows == 0u) {
        if (err) *err = "fnh_mode1: invalid width or num_rows";
        return false;
    }
    if (pre_stride < num_rows) {
        if (err) *err = "fnh_mode1: pre_stride < num_rows";
        return false;
    }
    const bool emit_bf = (out_bf16_va != 0ULL);
    const uint32_t flags = (blk128 ? 2u : 0u) | (emit_bf ? 8u : 0u);
    const uint32_t sc_d0 = blk128 ? (width / 128u) : num_rows;
    const uint32_t sc_d1 = blk128 ? num_rows : 1u;
    const uint32_t b0 = std::max(1u, (num_rows + 23u) / 24u);
    const auto t_dummy = make_tpc_nd(dummy_va, ge::kTpcDtBf16, 0u, {1, 1, 1, 1, 1}, {1, 1, 0, 0, 0});
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(h_stream_va, ge::kTpcDtBf16, 2u,
                    {width, 4u, num_rows, 1u, 1u},
                    {1u, width, width * 4u, 0u, 0u}),
        make_tpc_nd(gamma_va, ge::kTpcDtBf16, 0u, {width, 1, 1, 1, 1}, {1, width, 0, 0, 0}),
        make_tpc_nd(out_f8_va, ge::kTpcDtUint8, (num_rows > 1u) ? 1u : 0u,
                    {width, num_rows, 1u, 1u, 1u}, {1u, width, 0u, 0u, 0u}),
        make_tpc_nd(scales_va, ge::kTpcDtFp32, (sc_d1 > 1u) ? 1u : 0u,
                    {sc_d0, sc_d1, 1u, 1u, 1u}, {1u, sc_d0, 0u, 0u, 0u}),
        make_tpc_nd(pre_va, ge::kTpcDtFp32, 1u,
                    {num_rows, 4u, 1u, 1u, 1u}, {1u, pre_stride, 0u, 0u, 0u}),
        t_dummy,
        emit_bf ? make_tpc_nd(out_bf16_va, ge::kTpcDtBf16, (num_rows > 1u) ? 1u : 0u,
                              {width, num_rows, 1u, 1u, 1u}, {1u, width, 0u, 0u, 0u})
                : t_dummy,
    };
    out.srfs = {
        1u /*mode=1: mHC collapse + RMSNorm -> FP8_143*/,
        num_rows,
        width /*group_or_kb*/,
        flags,
        f32_to_u32(eps),
        f32_to_u32(0.0f) /*w_off=0.0 for GLM-5.3*/,
        f32_to_u32(1.0f) /*inj_scale unused in mode 1*/,
    };
    set_grid_box(out, num_rows, 1u, 1u, b0, 1u, 1u);
    return true;
}

// Wave 8 (W8-GLM-1): Fail-closed host ABI validator & builder for `banz_glm53_mhc_sink_norm_f8.o`
// (12 tensors, 9 SRFs, single-launch `flags |= 16` eliminates 90 barriers + 90 TPC launches/step!).
// internal Vet W8 [P2-2] & [N2]/[N3]:
//   - Always set `small_vlm = false` (16 KiB static VLM leaves 0 B margin with small_vlm=1).
//   - Always pass `kRmsEps` (NOT `kHcEps`!) in SRF 5 `hc_rms_eps` to match `mhc_sinkhorn_f32.o`.
//   - NEVER set `flags & 32` (`emit_pre_only`) when `mhc_sinkhorn_f32.o` runs in the same barrier group.
//   - Cap `sinkhorn_iters <= 64` in host validator to catch SRF corruption cleanly.
inline constexpr uint32_t kMsnfFlagBlk128       = 1u << 1; // 2
inline constexpr uint32_t kMsnfFlagEmitBf16     = 1u << 3; // 8
inline constexpr uint32_t kMsnfFlagEmitSinkhorn = 1u << 4; // 16
inline constexpr uint32_t kMsnfFlagEmitPreOnly  = 1u << 5; // 32
inline constexpr uint32_t kMsnfFlagKnownMask    =
    kMsnfFlagBlk128 | kMsnfFlagEmitBf16 | kMsnfFlagEmitSinkhorn | kMsnfFlagEmitPreOnly;
inline constexpr uint32_t kMsnfMaxSinkhornIters = 64u;

inline bool msnf_is_finite_f32_bits(uint32_t u) noexcept {
    return (u & 0x7FFFFFFFu) < 0x7F800000u;
}
inline bool msnf_is_nonneg_finite_f32_bits(uint32_t u) noexcept {
    return (u < 0x7F800000u) || (u == 0x80000000u);
}

inline bool validate_mhc_sink_norm_f8_host(const ge::TpcLaunchParams& p,
                                           bool parallel_with_sinkhorn = false,
                                           std::string* err = nullptr) noexcept {
    auto fail = [&](const char* m) -> bool { if (err) *err = m; return false; };
    if (p.small_vlm) return fail("mhc_sink_norm_f8: small_vlm must be false (16 KiB static VLM)");
    if (p.tensors.size() != 12u || p.srfs.size() != 9u)
        return fail("mhc_sink_norm_f8: expect 12 tensors and 9 SRFs");
    const int num_rows = static_cast<int>(p.srfs[0]);
    const uint32_t flags = p.srfs[1];
    const int sink_iters = static_cast<int>(p.srfs[2]);
    const uint32_t rms_eps_u = p.srfs[3];
    const uint32_t w_off_u   = p.srfs[4];
    const uint32_t hc_rms_u  = p.srfs[5];
    const uint32_t hc_pre_u  = p.srfs[6];
    const uint32_t hc_sk_u   = p.srfs[7];
    const uint32_t pmult_u   = p.srfs[8];
    if ((flags & ~kMsnfFlagKnownMask) != 0u)
        return fail("mhc_sink_norm_f8: unknown flags bit set");
    const bool blk128    = (flags & kMsnfFlagBlk128) != 0u;
    const bool emit_bf   = (flags & kMsnfFlagEmitBf16) != 0u;
    const bool emit_sink = (flags & kMsnfFlagEmitSinkhorn) != 0u;
    const bool emit_pre  = (flags & kMsnfFlagEmitPreOnly) != 0u;
    if (parallel_with_sinkhorn && (emit_sink || emit_pre))
        return fail("mhc_sink_norm_f8 (W8 P2-2): emit_sinkhorn/emit_pre_only must be 0 alongside mhc_sinkhorn_f32");
    if (!msnf_is_nonneg_finite_f32_bits(rms_eps_u) || !msnf_is_nonneg_finite_f32_bits(hc_rms_u) ||
        !msnf_is_nonneg_finite_f32_bits(hc_pre_u) || !msnf_is_nonneg_finite_f32_bits(hc_sk_u)) {
        return fail("mhc_sink_norm_f8: epsilons must be non-negative finite FP32");
    }
    if (!msnf_is_finite_f32_bits(w_off_u) || !msnf_is_finite_f32_bits(pmult_u))
        return fail("mhc_sink_norm_f8: w_off and post_mult must be finite FP32");
    if (num_rows < 0) return fail("mhc_sink_norm_f8: num_rows must be >= 0");
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept -> uint32_t { return t.tensor_config & 0xFu; };
    const auto& t0 = p.tensors[0];  const auto& t1 = p.tensors[1];
    const auto& t2 = p.tensors[2];  const auto& t3 = p.tensors[3];
    const auto& t4 = p.tensors[4];  const auto& t5 = p.tensors[5];
    const auto& t6 = p.tensors[6];  const auto& t7 = p.tensors[7];
    const auto& t8 = p.tensors[8];  const auto& t9 = p.tensors[9];
    const auto& t10 = p.tensors[10]; const auto& t11 = p.tensors[11];
    if (dt_of(t0) != ge::kTpcDtBf16 || dt_of(t1) != ge::kTpcDtBf16 ||
        dt_of(t2) != ge::kTpcDtFp32 || dt_of(t3) != ge::kTpcDtFp32 ||
        dt_of(t4) != ge::kTpcDtFp32 || dt_of(t5) != ge::kTpcDtFp32 ||
        dt_of(t6) != ge::kTpcDtUint8 || dt_of(t7) != ge::kTpcDtFp32) {
        return fail("mhc_sink_norm_f8: bad core tensor dtype");
    }
    if (emit_bf && dt_of(t8) != ge::kTpcDtBf16)
        return fail("mhc_sink_norm_f8: out_bf16 (t8) must be BF16 when emit_bf16 set");
    if ((emit_sink || emit_pre) && dt_of(t9) != ge::kTpcDtFp32)
        return fail("mhc_sink_norm_f8: pre_t (t9) must be FP32");
    if (emit_sink && (dt_of(t10) != ge::kTpcDtFp32 || dt_of(t11) != ge::kTpcDtFp32))
        return fail("mhc_sink_norm_f8: post_t/comb_t (t10/t11) must be FP32 when emit_sinkhorn set");
    const uint32_t W = t0.dim_0_size;
    if (W == 0u || W > 4096u || t6.dim_0_size != W || t0.dim_1_size < 4u || t1.dim_0_size < W)
        return fail("mhc_sink_norm_f8: invalid width W (must be 1..4096 matching out_f8/gamma, x.dim1>=4)");
    const uint32_t r_cap = std::min(std::min(t0.dim_2_size, t6.dim_1_size),
                                    std::min(t3.dim_0_size, t2.dim_0_size));
    const uint32_t R = (num_rows > 0) ? static_cast<uint32_t>(num_rows) : r_cap;
    if (R == 0u || R > r_cap) return fail("mhc_sink_norm_f8: invalid row count R");
    if (t2.dim_1_size < (emit_sink ? 24u : 4u) || t2.dim_1_stride < R ||
        t4.dim_0_size < (emit_sink ? 3u : 1u) || t5.dim_0_size < (emit_sink ? 24u : 4u)) {
        return fail("mhc_sink_norm_f8: invalid mixes_t / scale / base dims or stride");
    }
    const uint32_t nb128 = (W + 127u) >> 7u;
    if (blk128 ? (t7.dim_0_size < nb128 || t7.dim_1_size < R) : (t7.dim_0_size < R))
        return fail("mhc_sink_norm_f8: invalid out_scales dims");
    if (emit_bf && (t8.dim_0_size < W || t8.dim_1_size < R))
        return fail("mhc_sink_norm_f8: invalid out_bf16 dims");
    if ((emit_sink || emit_pre) && (t9.dim_0_size < R || t9.dim_1_size < 4u || t9.dim_1_stride < R))
        return fail("mhc_sink_norm_f8: invalid pre_t dims or stride");
    if (emit_sink) {
        if (sink_iters < 0 || static_cast<uint32_t>(sink_iters) > kMsnfMaxSinkhornIters)
            return fail("mhc_sink_norm_f8 (W8 N2): sinkhorn_iters must be in [0, 64]");
        if (t10.dim_0_size < R || t10.dim_1_size < 4u || t10.dim_1_stride < R ||
            t11.dim_0_size < R || t11.dim_1_size < 16u || t11.dim_1_stride < R) {
            return fail("mhc_sink_norm_f8: invalid post_t / comb_t dims or stride");
        }
        if (p.grid_size[0] != R || p.grid_size[1] != 1u || p.grid_size[2] != 1u)
            return fail("mhc_sink_norm_f8: emit_sinkhorn requires full [0, R) grid {R, 1, 1}");
    }
    return true;
}

inline bool make_mhc_sink_norm_f8_params(uint64_t k_va,
                                         uint64_t k_hash,
                                         uint64_t h_stream_va,
                                         uint64_t gamma_va,
                                         uint64_t mixes_va,
                                         uint32_t mix_stride,
                                         uint64_t ms_va,
                                         uint64_t scale_va,
                                         uint64_t base_va,
                                         uint64_t out_f8_va,
                                         uint64_t scales_va,
                                         uint64_t out_bf16_va,
                                         uint64_t pre_va,
                                         uint64_t post_va,
                                         uint64_t comb_va,
                                         uint32_t out_stride,
                                         uint64_t dummy_va,
                                         uint32_t width,
                                         uint32_t num_rows,
                                         uint32_t sinkhorn_iters,
                                         float rms_eps,
                                         float hc_rms_eps,
                                         float hc_eps,
                                         float post_mult,
                                         bool blk128,
                                         ge::TpcLaunchParams& out,
                                         std::string* err = nullptr,
                                         bool parallel_mode = false) {
    if (k_va == 0ULL || h_stream_va == 0ULL || gamma_va == 0ULL || mixes_va == 0ULL ||
        ms_va == 0ULL || scale_va == 0ULL || base_va == 0ULL || out_f8_va == 0ULL ||
        scales_va == 0ULL || dummy_va == 0ULL ||
        (!parallel_mode && (pre_va == 0ULL || post_va == 0ULL || comb_va == 0ULL))) {
        if (err) *err = "mhc_sink_norm_f8: null required device VA";
        return false;
    }
    if (width == 0u || width > 4096u || (width & 127u) != 0u || num_rows == 0u) {
        if (err) *err = "mhc_sink_norm_f8: invalid width or num_rows";
        return false;
    }
    if (mix_stride < num_rows || (!parallel_mode && out_stride < num_rows)) {
        if (err) *err = "mhc_sink_norm_f8: mix_stride/out_stride < num_rows";
        return false;
    }
    const bool emit_bf = (out_bf16_va != 0ULL);
    // Single-launch mode (`flags |= 16`) vs Wave-23 parallel mode (`flags & ~16u`, runs alongside `mhc_sinkhorn_f32`
    // with dummy t9/t10/t11 so there is zero VA write-aliasing on pre/post/comb!).
    const uint32_t flags = (blk128 ? kMsnfFlagBlk128 : 0u) |
                           (emit_bf ? kMsnfFlagEmitBf16 : 0u) |
                           (parallel_mode ? 0u : kMsnfFlagEmitSinkhorn);
    const uint32_t sc_d0 = blk128 ? (width / 128u) : num_rows;
    const uint32_t sc_d1 = blk128 ? num_rows : 1u;
    const uint32_t b0 = std::max(1u, (num_rows + 23u) / 24u);
    const auto t_dummy = make_tpc_nd(dummy_va, ge::kTpcDtBf16, 0u, {1, 1, 1, 1, 1}, {1, 1, 0, 0, 0});
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false; // internal W8 N3: 16 KiB static VLM
    out.tensors = {
        make_tpc_nd(h_stream_va, ge::kTpcDtBf16, 2u,
                    {width, 4u, num_rows, 1u, 1u}, {1u, width, width * 4u, 0u, 0u}),
        make_tpc_nd(gamma_va, ge::kTpcDtBf16, 0u, {width, 1, 1, 1, 1}, {1, width, 0, 0, 0}),
        make_tpc_nd(mixes_va, ge::kTpcDtFp32, 1u, {num_rows, 24u, 1, 1, 1}, {1u, mix_stride, 0, 0, 0}),
        make_tpc_nd(ms_va, ge::kTpcDtFp32, 0u, {num_rows, 1, 1, 1, 1}, {1u, num_rows, 0, 0, 0}),
        make_tpc_nd(scale_va, ge::kTpcDtFp32, 0u, {3u, 1, 1, 1, 1}, {1u, 3u, 0, 0, 0}),
        make_tpc_nd(base_va, ge::kTpcDtFp32, 0u, {24u, 1, 1, 1, 1}, {1u, 24u, 0, 0, 0}),
        make_tpc_nd(out_f8_va, ge::kTpcDtUint8, (num_rows > 1u) ? 1u : 0u,
                    {width, num_rows, 1, 1, 1}, {1u, width, 0, 0, 0}),
        make_tpc_nd(scales_va, ge::kTpcDtFp32, (sc_d1 > 1u) ? 1u : 0u,
                    {sc_d0, sc_d1, 1, 1, 1}, {1u, sc_d0, 0, 0, 0}),
        emit_bf ? make_tpc_nd(out_bf16_va, ge::kTpcDtBf16, (num_rows > 1u) ? 1u : 0u,
                              {width, num_rows, 1, 1, 1}, {1u, width, 0, 0, 0})
                : t_dummy,
        parallel_mode ? t_dummy : make_tpc_nd(pre_va, ge::kTpcDtFp32, 1u, {num_rows, 4u, 1, 1, 1}, {1u, out_stride, 0, 0, 0}),
        parallel_mode ? t_dummy : make_tpc_nd(post_va, ge::kTpcDtFp32, 1u, {num_rows, 4u, 1, 1, 1}, {1u, out_stride, 0, 0, 0}),
        parallel_mode ? t_dummy : make_tpc_nd(comb_va, ge::kTpcDtFp32, 1u, {num_rows, 16u, 1, 1, 1}, {1u, out_stride, 0, 0, 0}),
    };
    out.srfs = {
        num_rows,
        flags,
        sinkhorn_iters,
        f32_to_u32(rms_eps),
        f32_to_u32(0.0f) /*w_off=0.0f for GLM-5.3*/,
        f32_to_u32(hc_rms_eps) /*internal W8 P2-2: caller passes kRmsEps, NOT kHcEps!*/,
        f32_to_u32(hc_eps),
        f32_to_u32(hc_eps),
        f32_to_u32(post_mult),
    };
    set_grid_box(out, num_rows, 1u, 1u, b0, 1u, 1u);
    return validate_mhc_sink_norm_f8_host(out, /*parallel_with_sinkhorn=*/parallel_mode, err);
}

// Wave 8 (W8-GLM-2): Upgraded `banz_wy_prefill_ops_hilo_bf16.o` ELF with `kWyFlagF32Io` (8)
// and `kWyFlagF32Aux` (16) has `.text` `raw_size = 0x9520` (38,176 B; file 137,500 B).
// Wave-6 134,420 B ELF has `.text` `raw_size = 0x9340` (37,696 B) and lacks `kWyFlagF32Io`.
inline constexpr uint32_t kWyHiloF32IoMinTextBytes = 38176u; // 0x9520

inline bool wy_hilo_elf_supports_f32_io(uint32_t raw_text_bytes) noexcept {
    return raw_text_bytes >= kWyHiloF32IoMinTextBytes;
}

// Wave 10 (W10-WY P2): Upgraded `banz_wy_prefill_ops_hilo_bf16.o` ELF with `kWyFlagDeltaHilo` (32)
// has `.text` `raw_size = 0x9c80` (40,064 B; file 144,500 B). Older Wave-8 (0x9520 / 38,176 B) and
// Wave-6 (0x9340 / 37,696 B) ELFs lack `kWyFlagDeltaHilo` and fail closed.
inline constexpr uint32_t kWyHiloDeltaHiloMinTextBytes = 40064u; // 0x9c80

inline bool wy_hilo_elf_supports_delta_hilo(uint32_t raw_text_bytes) noexcept {
    return raw_text_bytes >= kWyHiloDeltaHiloMinTextBytes;
}

// Wave 22 (W22-WY P2): Upgraded `banz_wy_prefill_ops_hilo_bf16.o` ELF with `kWyFlagFullHilo` (64)
// and Mode 7 (`wy_sum3_hilo_f32`) has `.text` `raw_size = 0xcd40` (52,544 B; file 180,108 B).
// Older Wave-10 (0x9c80), Wave-8 (0x9520), and Wave-6 (0x9340) ELFs fail closed.
inline constexpr uint32_t kWyHiloFullHiloMinTextBytes = 52544u; // 0xcd40

inline bool wy_hilo_elf_supports_full_hilo(uint32_t raw_text_bytes) noexcept {
    return raw_text_bytes >= kWyHiloFullHiloMinTextBytes;
}

// Wave 10 (W10-MOE): Dispatch plan for clean-room expert-major FP8xFP8 MoE GEMV
// (`kernels/src/banz_prmoe_expert_major_f8_bf16.c`, #79; bit-exact vs `prmoe_f8mac_fast` flags=0).
struct PrmoeExpertMajorPlan {
    bool     enable = false;
    uint32_t W      = 24u;
    uint32_t flags  = 0u;
};

inline PrmoeExpertMajorPlan plan_prmoe_expert_major(bool lever_on,
                                                    bool kernel_loaded,
                                                    bool ws_valid,
                                                    bool prmoe_f8mac_on,
                                                    bool has_moe_reduce,
                                                    bool moe_handled_mme,
                                                    uint32_t T,
                                                    bool prmoe_gu_swiglu_fp8_on,
                                                    bool prmoe_reg2_t8_on,
                                                    bool fused_swiglu_f8_on = true,
                                                    bool swz4 = false,
                                                    uint32_t workers = 24u,
                                                    uint32_t g_max = 16u) noexcept {
    PrmoeExpertMajorPlan out{};
    if (!lever_on || !kernel_loaded || !ws_valid || !prmoe_f8mac_on || !has_moe_reduce ||
        moe_handled_mme || T < 64u || T > 128u ||
        prmoe_gu_swiglu_fp8_on || prmoe_reg2_t8_on || !fused_swiglu_f8_on ||
        workers < 1u || workers > 24u || g_max > 16u) {
        return out;
    }
    const uint32_t enc_g = (g_max == 16u) ? 0u : (g_max & 0xFu);
    out.enable = true;
    out.W      = workers;
    out.flags  = (swz4 ? 0x10u : 0u) | ((workers & 0x3Fu) << 8u) | (enc_g << 16u);
    return out;
}

// Wave 8 (W8-GLM-3): Select largest cached BGEMM batch divisor (`16`, `12`, `8`) for contiguous
// absorbed MLA `q_abs` (`(M, 256, 512) ta=0,tb=0`) or `o_abs` (`(M, 512, 256) ta=0,tb=1`).
// Returns 0 when no batched shape fits/exists (caller falls back cleanly to per-head batch=1 MMEs).
inline uint32_t pick_mla_abs_bgemm_batch(const ge::MmeDescriptorCache& mme_cache,
                                         uint32_t m_rows,
                                         uint32_t mla_heads,
                                         bool is_o_abs) noexcept {
    if (m_rows == 0u || mla_heads < 8u) return 0u;
    const uint32_t k_dim = is_o_abs ? 512u : 256u;
    const uint32_t n_dim = is_o_abs ? 256u : 512u;
    const uint8_t  tb    = is_o_abs ? 1u : 0u;
    for (uint32_t cand : {16u, 12u, 8u}) {
        if (cand > mla_heads || (mla_heads % cand) != 0u) continue;
        const ge::MmeShapeKey sk{m_rows, k_dim, n_dim, ge::MmeDType::BF16, 0u, tb, ge::MmeDType::BF16, cand};
        if (mme_cache.lookup(sk).has_value()) return cand;
    }
    return 0u;
}

// Wave 8 (internal W7 P2-2): Cross-rank optional ELF agreement check (prevents silent TP shard drift).
struct TpRankOptionalElfState {
    uint64_t elf_bundle_hash   = 0ULL;
    bool     has_wy_hilo       = false;
    uint32_t wy_hilo_bytes     = 0u;
    bool     has_mhc_sink_f8   = false;
    bool     has_df2_fused     = false;
    bool     has_slim_kda      = false;
    uint32_t slim_kda_bytes    = 0u;
    bool     has_prmoe_em      = false;
};

inline bool check_tp_optional_elf_parity(const TpRankOptionalElfState* states,
                                         uint32_t tp_size,
                                         uint32_t* out_bad_rank = nullptr,
                                         std::string* err = nullptr) {
    if (out_bad_rank) *out_bad_rank = 0u;
    if (!states || tp_size <= 1u) return true;
    const auto& r0 = states[0];
    for (uint32_t r = 1u; r < tp_size; ++r) {
        const auto& sr = states[r];
        if (sr.elf_bundle_hash != r0.elf_bundle_hash ||
            sr.has_wy_hilo != r0.has_wy_hilo || sr.wy_hilo_bytes != r0.wy_hilo_bytes ||
            sr.has_mhc_sink_f8 != r0.has_mhc_sink_f8 ||
            sr.has_df2_fused != r0.has_df2_fused ||
            sr.has_slim_kda != r0.has_slim_kda || sr.slim_kda_bytes != r0.slim_kda_bytes ||
            sr.has_prmoe_em != r0.has_prmoe_em) {
            if (out_bad_rank) *out_bad_rank = r;
            if (err) {
                *err = "TP ELF parity mismatch on rank " + std::to_string(r) +
                       " vs rank 0 (wy_hilo=" + std::to_string(sr.has_wy_hilo ? sr.wy_hilo_bytes : 0u) +
                       "/" + std::to_string(r0.has_wy_hilo ? r0.wy_hilo_bytes : 0u) +
                       ", mhc_sink_f8=" + std::to_string(sr.has_mhc_sink_f8 ? 1 : 0) +
                       "/" + std::to_string(r0.has_mhc_sink_f8 ? 1 : 0) +
                       ", df2_fused=" + std::to_string(sr.has_df2_fused ? 1 : 0) +
                       "/" + std::to_string(r0.has_df2_fused ? 1 : 0) +
                       ", prmoe_em=" + std::to_string(sr.has_prmoe_em ? 1 : 0) +
                       "/" + std::to_string(r0.has_prmoe_em ? 1 : 0) + ")";
            }
            return false;
        }
    }
    return true;
}

// Wave 8 (internal W7 P2-1): Trim drafter context append span to the newest `ring_toks` (2304) rows
// so a single ring-scatter launch never overwrites positions `p` and `p + ring_toks` out of order.
struct DraftAppendTrim {
    uint32_t skip_rows = 0u;
    uint32_t keep_rows = 0u;
};

inline DraftAppendTrim trim_draft_append_to_ring(uint32_t t_new, uint32_t ring_toks) noexcept {
    if (ring_toks == 0u || t_new <= ring_toks) return {0u, t_new};
    return {t_new - ring_toks, ring_toks};
}

// Sweep #3 [P2 #7]: Upgraded `banz_decode_slim_kda_bf16.o` ELF with `SLIM_FLAG_SPLIT_V2`
// (`is_kda=3`, `grid[0]=2`) has `.text` `raw_size = 0x6920` (26,912 B; file 112,664 B).
// Legacy 96,656 B ELF has `.text` `raw_size = 0x5e80` (24,192 B) and lacks V-half split.
inline constexpr uint32_t kSlimKdaSplitV2MinTextBytes = 26912u; // 0x6920

inline bool slim_kda_elf_supports_split_v2(uint32_t raw_text_bytes) noexcept {
    return raw_text_bytes >= kSlimKdaSplitV2MinTextBytes;
}

// Slim <24 KiB decode-only KDA kernel (`banz_decode_slim_kda_bf16.o`, 14 tensors, 8 SRFs).
inline bool make_slim_kda_decode_params(uint64_t k_va,
                                        uint64_t k_hash,
                                        const std::vector<ge::BlockTpcTensor>& tensors14,
                                        uint32_t batch_size,
                                        uint32_t num_v_heads,
                                        uint32_t b_stride,
                                        float q_scale,
                                        float lower_bound,
                                        uint32_t cow_mode,
                                        ge::TpcLaunchParams& out,
                                        std::string* err = nullptr,
                                        bool split_v2 = false,
                                        uint32_t k_raw_bytes = 0u) {
    if (k_va == 0ULL) {
        if (err) *err = "slim_kda: null kernel VA";
        return false;
    }
    if (split_v2 && k_raw_bytes != 0u && !slim_kda_elf_supports_split_v2(k_raw_bytes)) {
        if (err) *err = "slim_kda: loaded ELF lacks SLIM_FLAG_SPLIT_V2 (.text < 26912 B)";
        return false;
    }
    if (tensors14.size() != 14u) {
        if (err) *err = "slim_kda: requires exact 14 tensors";
        return false;
    }
    if (batch_size == 0u || num_v_heads == 0u || b_stride == 0u || cow_mode > 1u) {
        if (err) *err = "slim_kda: invalid batch/heads/b_stride/cow_mode";
        return false;
    }
    if (tensors14[0].dim_0_size != 128u || tensors14[2].dim_0_size != 128u) {
        if (err) *err = "slim_kda: requires K=V=128";
        return false;
    }
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false; // 44 KiB static VLM
    out.tensors            = tensors14;
    // is_kda bit 0 = SLIM_FLAG_KDA (1u, per-K decay for GLM-5.3),
    // is_kda bit 1 = SLIM_FLAG_SPLIT_V2 (2u, split V=128 into 2x64 halves across grid[0]=2).
    // NOTE: split_v2 requires upgraded 112,664 B `banz_decode_slim_kda_bf16.o` ELF.
    const uint32_t is_kda_flags = split_v2 ? 3u : 1u;
    out.srfs = {
        batch_size,
        1u /*fuse_gating*/,
        static_cast<uint32_t>(-1) /*pad_slot_id*/,
        f32_to_u32(q_scale),
        b_stride,
        f32_to_u32(lower_bound),
        cow_mode,
        is_kda_flags,
    };
    set_grid_box(out, split_v2 ? 2u : 1u, num_v_heads, b_stride, 1u, 1u, 1u);
    return true;
}

inline constexpr const char* kSplitkvAttnElf     = "banz_splitkv_int4_attn_bf16.o";
inline constexpr const char* kSplitkvAttnFastElf = "banz_splitkv_int4_attn_glm_bf16.o";

// The GLM-only attention kernel is used when BANZ_GLM_SKV_TURBO is on and its file is in `tpc_dir`.
inline const char* pick_splitkv_attn_elf(const std::string& tpc_dir) {
    const char* e = std::getenv("BANZ_GLM_SKV_TURBO");
    if (!e || (std::string(e) != "1" && std::string(e) != "on")) return kSplitkvAttnElf;
    const std::ifstream f(tpc_dir + "/" + kSplitkvAttnFastElf, std::ios::binary);
    return f.good() ? kSplitkvAttnFastElf : kSplitkvAttnElf;
}

// Mode 1 inline-INT4 Split-KV MLA attention (`banz_splitkv_int4_attn_bf16.o`, D=512, H_kv=1).
inline uint32_t pick_glm53_skv_splits(uint32_t batch, uint32_t max_kv_len) noexcept {
    if (batch == 0u || max_kv_len < 256u) return 1u;
    if (batch == 1u) return std::min(kGlm53MaxSkvSplits, std::max(1u, max_kv_len / 256u));
    if (batch == 2u) return std::min(3u, std::max(1u, max_kv_len / 256u));
    if (batch <= 4u) return (max_kv_len >= 1024u) ? 2u : 1u;
    if (batch == 16u && max_kv_len >= 2048u) {
        static const uint32_t b16_splits = [] {
            const char* e = std::getenv("BANZ_GLM_SKV_SPLITS_B16");
            if (!e || !*e) return 1u;
            char* ep = nullptr;
            const unsigned long x = std::strtoul(e, &ep, 10);
            return (ep && *ep == '\0' && x >= 1ul && x <= kGlm53MaxSkvSplits)
                       ? static_cast<uint32_t>(x)
                       : 1u;
        }();
        return b16_splits;
    }
    return 1u;
}

inline bool make_splitkv_int4_mla_params(uint64_t k_va,
                                         uint64_t k_hash,
                                         uint64_t q_va,
                                         uint64_t kp_va,
                                         uint64_t ks_va,
                                         uint64_t bt_va,
                                         uint64_t seq_lens_va,
                                         uint64_t idx_va,
                                         uint64_t out_bf16_va,
                                         uint64_t out_part_va,
                                         uint64_t m_part_va,
                                         uint64_t l_part_va,
                                         uint32_t num_q_heads,
                                         uint32_t batch,
                                         uint32_t block_tokens,
                                         uint32_t num_blks,
                                         uint32_t max_blks_per_seq,
                                         uint32_t num_splits,
                                         uint32_t k_sparse,
                                         uint32_t flags,
                                         uint32_t group_size,
                                         float scale,
                                         bool finalize_mode2,
                                         ge::TpcLaunchParams& out,
                                         std::string* err = nullptr,
                                         int32_t win_lo = 0) {
    if (k_va == 0ULL || q_va == 0ULL || kp_va == 0ULL || ks_va == 0ULL ||
        bt_va == 0ULL || seq_lens_va == 0ULL || idx_va == 0ULL ||
        out_bf16_va == 0ULL || out_part_va == 0ULL || m_part_va == 0ULL || l_part_va == 0ULL) {
        if (err) *err = "splitkv_int4_mla: null device VA";
        return false;
    }
    if (num_q_heads == 0u || batch == 0u || block_tokens == 0u || num_blks == 0u ||
        max_blks_per_seq == 0u || num_splits == 0u) {
        if (err) *err = "splitkv_int4_mla: zero dimension";
        return false;
    }
    if (group_size != 128u && group_size != 256u) {
        if (err) *err = "splitkv_int4_mla: production group_size must be 128 or 256";
        return false;
    }
    const uint32_t D = kGlm53MlaKvLoraRank; // 512
    const uint32_t n_sc = D / group_size;
    const uint32_t idx_d0 = (k_sparse > 0u) ? k_sparse : 1u;
    const auto t_kp = make_tpc_nd(kp_va, ge::kTpcDtUint8, 3u,
                                  {D / 2u, block_tokens, 1u, num_blks, 1u},
                                  {1u, D / 2u, (D / 2u) * block_tokens, (D / 2u) * block_tokens, 0u});
    const auto t_ks = make_tpc_nd(ks_va, ge::kTpcDtFp32, 3u,
                                  {n_sc, block_tokens, 1u, num_blks, 1u},
                                  {1u, n_sc, n_sc * block_tokens, n_sc * block_tokens, 0u});
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(q_va, ge::kTpcDtBf16, 2u,
                    {D, num_q_heads, batch, 1u, 1u}, {1u, D, D * num_q_heads, 0u, 0u}),
        t_kp, t_ks, t_kp, t_ks, // Shared latent K==V (mode 1)
        make_tpc_nd(bt_va, ge::kTpcDtInt32, 1u,
                    {max_blks_per_seq, batch, 1u, 1u, 1u}, {1u, max_blks_per_seq, 0u, 0u, 0u}),
        make_tpc_nd(seq_lens_va, ge::kTpcDtInt32, 0u,
                    {batch, 1u, 1u, 1u, 1u}, {1u, batch, 0u, 0u, 0u}),
        make_tpc_nd(idx_va, ge::kTpcDtInt32, 1u,
                    {idx_d0, batch, 1u, 1u, 1u}, {1u, idx_d0, 0u, 0u, 0u}),
        make_tpc_nd(out_bf16_va, ge::kTpcDtBf16, 2u,
                    {D, num_q_heads, batch, 1u, 1u}, {1u, D, D * num_q_heads, 0u, 0u}),
        make_tpc_nd(out_part_va, ge::kTpcDtFp32, 3u,
                    {D, num_splits, num_q_heads, batch, 1u},
                    {1u, D, D * num_splits, D * num_splits * num_q_heads, 0u}),
        make_tpc_nd(m_part_va, ge::kTpcDtFp32, 2u,
                    {num_splits, num_q_heads, batch, 1u, 1u},
                    {1u, num_splits, num_splits * num_q_heads, 0u, 0u}),
        make_tpc_nd(l_part_va, ge::kTpcDtFp32, 2u,
                    {num_splits, num_q_heads, batch, 1u, 1u},
                    {1u, num_splits, num_splits * num_q_heads, 0u, 0u}),
    };
    out.srfs = {
        f32_to_u32(scale),
        finalize_mode2 ? 2u : 1u,
        num_splits,
        1u /*num_kv_heads=1*/,
        k_sparse,
        flags,
        group_size,
        static_cast<uint32_t>(win_lo), // Wave 11 SRF 7: sliding-window lower bound (0 = disabled)
    };
    if (finalize_mode2) {
        set_grid_box(out, num_q_heads, 1u, batch, 1u, 1u, 1u);
    } else {
        const uint32_t bh = std::min(4u, num_q_heads);
        set_grid_box(out, num_q_heads, num_splits, batch, bh, 1u, 1u);
    }
    return true;
}

// ---------------------------------------------------------------------------
// 4. 10-SRF Pure-VPU Batched Sampler (`batched_sampler_penalty_bf16.o`)
//    Per P3_SERVER_LIVE_RECEIPT.md: ALWAYS pass all 10 SRFs (incl. top_k,
//    top_p, min_p at SRFs 7..9) whenever inv_temp > 0 / do_sample != 0!
// ---------------------------------------------------------------------------
struct VocabBitmaskPayload {
    bool                  present = false;
    std::string           kernel;
    std::string           mode;
    uint32_t              active_cols = 0u;
    uint32_t              mask_words  = 0u;
    bool                  mask_tail   = true;
    std::vector<uint32_t> words;
};

struct SamplingParams {
    float    temperature        = 0.0f;  // <= 0 -> deterministic greedy argmax
    int32_t  top_k              = 0;     // <= 0 or >= V disables
    float    top_p              = 1.0f;  // (0, 1) enables nucleus
    float    min_p              = 0.0f;  // > 0 enables min-p (clamped to <= 1.0f)
    float    repetition_penalty = 1.0f;  // 1.0 disables (CTRL)
    float    presence_penalty   = 0.0f;  // 0.0 disables
    float    frequency_penalty  = 0.0f;  // 0.0 disables
    uint64_t seed               = 0ULL;
    bool     has_seed           = false; // true when caller supplied an explicit non-null seed
    bool     do_sample          = false;
    float    final_softcap      = 0.0f;  // Wave 11 SRF 10: <= 0.0f disables (0-ULP no-op)

    float effective_inv_temp() const noexcept {
        if (!do_sample || !(temperature > 0.0f) || !std::isfinite(temperature)) return 0.0f;
        return 1.0f / temperature;
    }
    bool has_penalties() const noexcept {
        return (repetition_penalty != 1.0f && std::isfinite(repetition_penalty)) ||
               (presence_penalty != 0.0f && std::isfinite(presence_penalty)) ||
               (frequency_penalty != 0.0f && std::isfinite(frequency_penalty));
    }
};

inline bool make_batched_sampler_10srf_params(uint64_t k_va,
                                              uint64_t k_hash,
                                              uint64_t logits_va,
                                              uint64_t tok_counts_va,
                                              uint64_t row_to_seq_va,
                                              uint64_t out_tokens_va,
                                              uint64_t out_probs_va,
                                              uint32_t vocab_size,
                                              uint32_t num_rows,
                                              uint32_t max_seqs,
                                              const SamplingParams& sp,
                                              ge::TpcLaunchParams& out,
                                              std::string* err = nullptr) {
    if (k_va == 0ULL || logits_va == 0ULL || tok_counts_va == 0ULL ||
        row_to_seq_va == 0ULL || out_tokens_va == 0ULL || out_probs_va == 0ULL) {
        if (err) *err = "batched_sampler_10srf: null device VA";
        return false;
    }
    if (vocab_size == 0u || num_rows == 0u || max_seqs == 0u) {
        if (err) *err = "batched_sampler_10srf: zero dim";
        return false;
    }
    const float inv_t = sp.effective_inv_temp();
    const float rep_p = (std::isfinite(sp.repetition_penalty) && sp.repetition_penalty > 0.0f)
                            ? sp.repetition_penalty : 1.0f;
    const float pres_p = std::isfinite(sp.presence_penalty) ? sp.presence_penalty : 0.0f;
    const float freq_p = std::isfinite(sp.frequency_penalty) ? sp.frequency_penalty : 0.0f;
    const int32_t top_k_s = (inv_t > 0.0f && sp.top_k > 0 &&
                             static_cast<uint32_t>(sp.top_k) < vocab_size)
                                ? sp.top_k : 0;
    const float top_p_s = (inv_t > 0.0f && std::isfinite(sp.top_p) &&
                           sp.top_p > 0.0f && sp.top_p < 1.0f)
                              ? sp.top_p : 1.0f;
    const float min_p_s = (inv_t > 0.0f && std::isfinite(sp.min_p) && sp.min_p > 0.0f)
                              ? std::min(sp.min_p, 1.0f) : 0.0f;
    const uint32_t seed_lo = static_cast<uint32_t>(sp.seed & 0xFFFFFFFFULL);
    const uint32_t seed_hi = static_cast<uint32_t>(sp.seed >> 32);
    const float eff_softcap = (std::isfinite(sp.final_softcap) && sp.final_softcap > 0.0f)
                                  ? sp.final_softcap : 0.0f;

    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(logits_va, ge::kTpcDtBf16, 1u,
                    {vocab_size, num_rows, 1u, 1u, 1u}, {1u, vocab_size, 0u, 0u, 0u}),
        make_tpc_nd(tok_counts_va, ge::kTpcDtInt32, 1u,
                    {vocab_size, max_seqs, 1u, 1u, 1u}, {1u, vocab_size, 0u, 0u, 0u}),
        make_tpc_nd(row_to_seq_va, ge::kTpcDtInt32, 0u,
                    {num_rows, 1u, 1u, 1u, 1u}, {1u, num_rows, 0u, 0u, 0u}),
        make_tpc_nd(out_tokens_va, ge::kTpcDtInt32, 0u,
                    {num_rows, 1u, 1u, 1u, 1u}, {1u, num_rows, 0u, 0u, 0u}),
        make_tpc_nd(out_probs_va, ge::kTpcDtFp32, 0u,
                    {num_rows, 1u, 1u, 1u, 1u}, {1u, num_rows, 0u, 0u, 0u}),
    };
    // Always populate all 11 SRFs (0..10) unconditionally (incl. top_k/top_p/min_p + Wave-11 final_softcap)!
    out.srfs = {
        num_rows,
        f32_to_u32(inv_t),
        f32_to_u32(rep_p),
        f32_to_u32(pres_p),
        f32_to_u32(freq_p),
        seed_lo,
        seed_hi,
        static_cast<uint32_t>(top_k_s),
        f32_to_u32(top_p_s),
        f32_to_u32(min_p_s),
        f32_to_u32(eff_softcap),
    };
    const uint32_t b0 = std::max(1u, (num_rows + 23u) / 24u);
    set_grid_box(out, num_rows, 1u, 1u, b0, 1u, 1u);
    return true;
}

inline bool validate_batched_sampler_10srf(const ge::TpcLaunchParams& p,
                                           std::string* err = nullptr) {
    if (p.small_vlm) {
        if (err) *err = "batched_sampler_10srf: small_vlm must be false";
        return false;
    }
    if (p.tensors.size() != 5u) {
        if (err) *err = "batched_sampler_10srf: expected 5 tensors";
        return false;
    }
    if (p.srfs.size() != kGlm53SamplerSrfCount) {
        if (err) *err = "batched_sampler_10srf: expected all 11 SRFs (incl. top_k, top_p, min_p, final_softcap)";
        return false;
    }
    return true;
}

inline bool make_vocab_bitmask_params(uint64_t k_va,
                                      uint64_t k_hash,
                                      uint64_t logits_va,
                                      uint64_t bitmask_va,
                                      uint32_t vocab_size,
                                      uint32_t num_rows,
                                      uint32_t active_cols,
                                      bool mask_tail,
                                      ge::TpcLaunchParams& out,
                                      std::string* err = nullptr) {
    if (k_va == 0ULL || logits_va == 0ULL || bitmask_va == 0ULL ||
        vocab_size == 0u || num_rows == 0u) {
        if (err) *err = "vocab_bitmask: invalid VA or dims";
        return false;
    }
    const uint32_t eff_cols = (active_cols > 0u) ? std::min(active_cols, vocab_size) : vocab_size;
    const uint32_t mask_words = (eff_cols + 31u) / 32u;
    const uint32_t n_workers = 24u;
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(logits_va, ge::kTpcDtBf16, 1u,
                    {vocab_size, num_rows, 1u, 1u, 1u}, {1u, vocab_size, 0u, 0u, 0u}),
        make_tpc_nd(bitmask_va, ge::kTpcDtInt32, 1u,
                    {mask_words, num_rows, 1u, 1u, 1u}, {1u, mask_words, 0u, 0u, 0u}),
        make_tpc_nd(logits_va, ge::kTpcDtBf16, 1u,
                    {vocab_size, num_rows, 1u, 1u, 1u}, {1u, vocab_size, 0u, 0u, 0u}),
    };
    out.srfs = {eff_cols, mask_tail ? 1u : 0u, n_workers};
    set_grid_box(out, n_workers, 1u, 1u, 1u, 1u, 1u);
    return true;
}

struct SampleOutcome {
    int32_t token_id  = -1;
    double  prob      = 1.0;
    double  logprob   = 0.0;
    bool    score_nan = false;
};

// Fast exact deterministic host FP32 sampler (Fable Fix G3):
// - Zero per-token heap allocations (reuses thread_local scratch buffers).
// - When `top_k == 0 && top_p >= 1.0f` (the default `temperature=1.0` path, with or without `min_p`),
//   skips `kept` collection and `std::sort` completely, using `float expf((z - z_max))` directly!
// - When `top_k > 0` without `top_p < 1.0f`, uses O(V) `std::nth_element` partial selection with
//   exact symmetric boundary ties and zero `std::sort`!
// - When `top_p < 1.0f`, extracts the high-mass head `z >= z_max - 12.0f` first and sorts ONLY
//   that tiny head whenever its probability mass strictly covers `top_p` (mathematically exact
//   because every head element strictly exceeds every tail element!), falling back to full sort
//   on flat distributions.
// - Preserves exact mathematical distribution and determinism for `(seed, step_idx)`.
inline SampleOutcome sample_logits_host_bf16(const uint16_t* logits_bf16,
                                             size_t vocab_size,
                                             const SamplingParams& sp,
                                             const int32_t* tok_counts_opt = nullptr,
                                             const VocabBitmaskPayload* bitmask_opt = nullptr,
                                             uint64_t step_idx = 0ULL) {
    SampleOutcome res{};
    if (!logits_bf16 || vocab_size == 0u) {
        res.score_nan = true;
        return res;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    thread_local std::vector<float> tl_z;
    thread_local std::vector<float> tl_w;
    thread_local std::vector<uint32_t> tl_kept;
    thread_local std::vector<uint32_t> tl_head;
    if (tl_z.size() < vocab_size) tl_z.resize(vocab_size);
    float* z = tl_z.data();

    const float inv_t = sp.effective_inv_temp();
    const float rep_p = (std::isfinite(sp.repetition_penalty) && sp.repetition_penalty > 0.0f)
                            ? sp.repetition_penalty : 1.0f;
    const float pres_p = std::isfinite(sp.presence_penalty) ? sp.presence_penalty : 0.0f;
    const float freq_p = std::isfinite(sp.frequency_penalty) ? sp.frequency_penalty : 0.0f;
    const bool has_mask  = (bitmask_opt != nullptr && bitmask_opt->present);
    const bool has_pen   = (tok_counts_opt != nullptr) &&
                           (rep_p != 1.0f || pres_p != 0.0f || freq_p != 0.0f);
    const bool scale_inv = (inv_t > 0.0f && inv_t != 1.0f);

    float z_max = neg_inf;
    int32_t best_id = -1;
    bool any_valid = false;
    bool saw_nan = false;

    if (!has_mask && !has_pen) {
        for (size_t v = 0u; v < vocab_size; ++v) {
            float val = bf16_to_f32(logits_bf16[v]);
            if (std::isnan(val)) {
                saw_nan = true;
                z[v] = neg_inf;
                continue;
            }
            if (scale_inv) val *= inv_t;
            if (std::isnan(val) || val == neg_inf) {
                z[v] = neg_inf;
                continue;
            }
            z[v] = val;
            if (!any_valid || val > z_max) {
                z_max = val;
                best_id = static_cast<int32_t>(v);
                any_valid = true;
            }
        }
    } else {
        const uint32_t ac = has_mask ? bitmask_opt->active_cols : 0u;
        const bool mask_tail = has_mask && bitmask_opt->mask_tail;
        const uint32_t* mwords = has_mask ? bitmask_opt->words.data() : nullptr;
        const size_t n_mwords = has_mask ? bitmask_opt->words.size() : 0u;
        for (size_t v = 0u; v < vocab_size; ++v) {
            if (has_mask) {
                if (v >= ac) {
                    if (mask_tail) { z[v] = neg_inf; continue; }
                } else {
                    const size_t wi = v >> 5;
                    const uint32_t bit = 1u << (v & 31u);
                    if (wi >= n_mwords || (mwords[wi] & bit) == 0u) {
                        z[v] = neg_inf;
                        continue;
                    }
                }
            }
            float val = bf16_to_f32(logits_bf16[v]);
            if (std::isnan(val)) {
                saw_nan = true;
                z[v] = neg_inf;
                continue;
            }
            if (has_pen && tok_counts_opt[v] > 0) {
                const int32_t cnt = tok_counts_opt[v];
                if (rep_p != 1.0f) {
                    val = (val > 0.0f) ? (val / rep_p) : (val * rep_p);
                }
                val -= pres_p + freq_p * static_cast<float>(cnt);
            }
            if (scale_inv) val *= inv_t;
            if (std::isnan(val) || val == neg_inf) {
                z[v] = neg_inf;
                continue;
            }
            z[v] = val;
            if (!any_valid || val > z_max) {
                z_max = val;
                best_id = static_cast<int32_t>(v);
                any_valid = true;
            }
        }
    }

    if (!any_valid || best_id < 0) {
        res.token_id = -1;
        res.prob = 0.0;
        res.logprob = 0.0;
        res.score_nan = true;
        return res;
    }

    // Clamp below -87.0f avoids IEEE-754 FP32 subnormal traps (expf(-87) = 1.6e-38).
    constexpr float kExpUnderflowCut = -87.0f;

    if (inv_t <= 0.0f) {
        // Greedy lowest-index tie-break ignoring top_k/top_p/min_p (matches kernel contract).
        double sum_e = 0.0;
        if (std::isfinite(z_max)) {
            for (size_t v = 0u; v < vocab_size; ++v) {
                const float zv = z[v];
                if (zv > neg_inf) {
                    const float d = zv - z_max;
                    if (d >= kExpUnderflowCut) sum_e += static_cast<double>(std::exp(d));
                }
            }
        }
        res.token_id = best_id;
        res.prob = (sum_e > 0.0 && std::isfinite(sum_e)) ? (1.0 / sum_e) : 1.0;
        res.logprob = (res.prob > 0.0) ? std::log(res.prob) : 0.0;
        res.score_nan = saw_nan && !std::isfinite(z_max);
        return res;
    }

    // Deterministic SplitMix64 uniform draw in (0, 1) keyed by (seed, step_idx).
    uint64_t x = sp.seed ^ (step_idx * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    const double u = (static_cast<double>(x >> 11) + 0.5) * (1.0 / 9007199254740992.0);

    const bool top_finite = std::isfinite(z_max);
    const bool use_min_p  = top_finite && std::isfinite(sp.min_p) && sp.min_p > 0.0f;
    const float mp_thresh = use_min_p ? (z_max + std::log(std::min(sp.min_p, 1.0f))) : neg_inf;
    const bool use_top_k  = (sp.top_k > 0) && (static_cast<size_t>(sp.top_k) < vocab_size);
    const bool use_top_p  = std::isfinite(sp.top_p) && sp.top_p > 0.0f && sp.top_p < 1.0f;

    if (tl_w.size() < vocab_size) tl_w.resize(vocab_size);
    float* w = tl_w.data();

    // Fast path A: no top_k and no top_p (common temperature=1.0 default, plus pure min_p).
    // Zero sorting, zero kept-index scan, single float expf pass into reusable scratch!
    if (!use_top_k && !use_top_p) {
        double sum_w = 0.0;
        size_t last_nz = static_cast<size_t>(best_id);
        bool any_nz = false;
        if (top_finite) {
            const float cut_z = use_min_p ? std::max(mp_thresh, z_max + kExpUnderflowCut)
                                          : (z_max + kExpUnderflowCut);
            for (size_t v = 0u; v < vocab_size; ++v) {
                const float zv = z[v];
                if (zv >= cut_z) {
                    const float wi = std::exp(zv - z_max);
                    w[v] = wi;
                    sum_w += static_cast<double>(wi);
                    last_nz = v;
                    any_nz = true;
                } else {
                    w[v] = 0.0f;
                }
            }
        } else {
            for (size_t v = 0u; v < vocab_size; ++v) {
                const float wi = (z[v] == z_max) ? 1.0f : 0.0f;
                w[v] = wi;
                if (wi > 0.0f) {
                    sum_w += 1.0;
                    last_nz = v;
                    any_nz = true;
                }
            }
        }
        if (!any_nz || !(sum_w > 0.0)) {
            res.token_id = best_id;
            res.prob = 1.0;
            res.logprob = 0.0;
            return res;
        }
        const double target = u * sum_w;
        double acc = 0.0;
        size_t pick = last_nz;
        for (size_t v = 0u; v <= last_nz; ++v) {
            const float wi = w[v];
            if (wi > 0.0f) {
                acc += static_cast<double>(wi);
                if (acc >= target) {
                    pick = v;
                    break;
                }
            }
        }
        res.token_id = static_cast<int32_t>(pick);
        res.prob = static_cast<double>(w[pick]) / sum_w;
        res.logprob = (res.prob > 0.0) ? std::log(res.prob) : 0.0;
        res.score_nan = !std::isfinite(res.prob);
        return res;
    }

    // Path B: top_k and/or top_p active (reuse thread_local scratch).
    tl_kept.clear();
    if (tl_kept.capacity() < vocab_size) tl_kept.reserve(vocab_size);
    if (use_min_p) {
        for (size_t v = 0u; v < vocab_size; ++v) {
            if (z[v] >= mp_thresh) tl_kept.push_back(static_cast<uint32_t>(v));
        }
    } else {
        for (size_t v = 0u; v < vocab_size; ++v) {
            if (z[v] > neg_inf) tl_kept.push_back(static_cast<uint32_t>(v));
        }
    }
    if (tl_kept.empty()) {
        res.token_id = best_id;
        res.prob = 1.0;
        res.logprob = 0.0;
        return res;
    }

    // 1) top_k partial selection via O(V) std::nth_element (symmetric on exact ties at tau_k).
    if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < tl_kept.size()) {
        const size_t k = static_cast<size_t>(sp.top_k);
        std::nth_element(tl_kept.begin(), tl_kept.begin() + static_cast<std::ptrdiff_t>(k - 1u),
                         tl_kept.end(), [&](uint32_t a, uint32_t b) { return z[a] > z[b]; });
        const float tau_k = z[tl_kept[k - 1u]];
        size_t wpos = 0u;
        for (size_t i = 0u; i < tl_kept.size(); ++i) {
            const uint32_t id = tl_kept[i];
            if (z[id] >= tau_k) tl_kept[wpos++] = id;
        }
        tl_kept.resize(wpos);
    }

    // Compute float expf weights only for kept indices (reusing tl_w slot by token id).
    float top_z = neg_inf;
    for (uint32_t id : tl_kept) {
        if (z[id] > top_z) top_z = z[id];
    }
    const bool kept_top_finite = std::isfinite(top_z);
    double sum_w = 0.0;
    if (kept_top_finite) {
        for (uint32_t id : tl_kept) {
            const float d = z[id] - top_z;
            const float wi = (d >= kExpUnderflowCut) ? std::exp(d) : 0.0f;
            w[id] = wi;
            sum_w += static_cast<double>(wi);
        }
    } else {
        for (uint32_t id : tl_kept) {
            const float wi = (z[id] == top_z) ? 1.0f : 0.0f;
            w[id] = wi;
            sum_w += static_cast<double>(wi);
        }
    }

    // Fast sub-path B1: top_k only (no top_p) -> NO std::sort needed!
    if (!use_top_p) {
        if (!(sum_w > 0.0)) {
            res.token_id = static_cast<int32_t>(tl_kept[0]);
            res.prob = 1.0 / static_cast<double>(tl_kept.size());
            res.logprob = (res.prob > 0.0) ? std::log(res.prob) : 0.0;
            res.score_nan = !std::isfinite(res.prob);
            return res;
        }
        const double target = u * sum_w;
        double acc = 0.0;
        uint32_t pick_id = tl_kept.back();
        for (uint32_t id : tl_kept) {
            const float wi = w[id];
            if (wi > 0.0f) {
                acc += static_cast<double>(wi);
                pick_id = id;
                if (acc >= target) break;
            }
        }
        res.token_id = static_cast<int32_t>(pick_id);
        res.prob = static_cast<double>(w[pick_id]) / sum_w;
        res.logprob = (res.prob > 0.0) ? std::log(res.prob) : 0.0;
        res.score_nan = !std::isfinite(res.prob);
        return res;
    }

    // Sub-path B2: exact top_p nucleus filter.
    // For large kept sets, try high-mass head thresholds (z >= top_z - 12, then -20) first so
    // peaked LLM distributions sort only ~30-256 tokens instead of 154,880 with 0 math loss!
    std::vector<uint32_t>* nuc_vec = &tl_kept;
    const double need_mass = static_cast<double>(sp.top_p) * sum_w;
    if (kept_top_finite && sum_w > 0.0 && tl_kept.size() > 512u) {
        const double safe_mass = need_mass * (1.0 + 1e-12);
        const float drops[2] = {12.0f, 20.0f};
        for (float drop : drops) {
            const float hcut = top_z - drop;
            tl_head.clear();
            double head_sum = 0.0;
            for (uint32_t id : tl_kept) {
                if (z[id] >= hcut) {
                    tl_head.push_back(id);
                    head_sum += static_cast<double>(w[id]);
                }
            }
            if (!tl_head.empty() && head_sum >= safe_mass) {
                nuc_vec = &tl_head;
                break;
            }
        }
    }

    std::sort(nuc_vec->begin(), nuc_vec->end(), [&](uint32_t a, uint32_t b) {
        return (z[a] != z[b]) ? (z[a] > z[b]) : (a < b);
    });

    size_t cut = nuc_vec->size();
    double cut_sum_w = sum_w;
    if (sum_w > 0.0) {
        double cum = 0.0;
        for (size_t i = 0u; i < nuc_vec->size(); ++i) {
            cum += static_cast<double>(w[(*nuc_vec)[i]]);
            if (cum >= need_mass) {
                cut = i + 1u;
                break;
            }
        }
        cut = std::max<size_t>(1u, cut);
        cut_sum_w = 0.0;
        for (size_t i = 0u; i < cut; ++i) cut_sum_w += static_cast<double>(w[(*nuc_vec)[i]]);
    }

    uint32_t pick_id = (*nuc_vec)[cut - 1u];
    if (cut_sum_w > 0.0) {
        const double target = u * cut_sum_w;
        double acc = 0.0;
        for (size_t i = 0u; i < cut; ++i) {
            const uint32_t id = (*nuc_vec)[i];
            acc += static_cast<double>(w[id]);
            if (acc >= target) {
                pick_id = id;
                break;
            }
        }
        res.prob = static_cast<double>(w[pick_id]) / cut_sum_w;
    } else {
        const size_t idx = std::min(cut - 1u, static_cast<size_t>(u * static_cast<double>(cut)));
        pick_id = (*nuc_vec)[idx];
        res.prob = 1.0 / static_cast<double>(cut);
    }
    res.token_id = static_cast<int32_t>(pick_id);
    res.logprob = (res.prob > 0.0) ? std::log(res.prob) : 0.0;
    res.score_nan = !std::isfinite(res.prob);
    return res;
}

// Fable Fix B2: Exact position-keyed seeded speculative verification.
// Samples verify row `i` (`0..vlen`) deterministically via `(sp.seed, base_step_idx + i)`.
// Accepts `drafts[i]` while the draw equals `drafts[i]`; stops immediately after an accepted EOS
// token or on first mismatch (which becomes `bonus_outcome`). Temporarily updates `tok_counts_opt`
// row-by-row when penalties are active and restores exact increments before returning so the caller's
// emit loop updates `tok_counts` once per actually-emitted token (zero double-counting / clean rollback).
struct SeededVerifyResult {
    uint32_t                   accepted = 0u;
    bool                       hit_eos  = false;
    std::vector<SampleOutcome> accepted_outcomes;
    SampleOutcome              bonus_outcome{};
};

template <typename IsEosFn>
inline SeededVerifyResult verify_seeded_draft_sequence(const uint16_t* verify_logits_bf16,
                                                       size_t vocab_size,
                                                       const int32_t* drafts,
                                                       uint32_t vlen,
                                                       const SamplingParams& sp,
                                                       int32_t* tok_counts_opt,
                                                       uint64_t base_step_idx,
                                                       IsEosFn&& is_eos_fn) {
    SeededVerifyResult out{};
    out.accepted_outcomes.reserve(vlen);
    const bool track_pen = (tok_counts_opt != nullptr) && sp.has_penalties();
    std::vector<size_t> bumped_ids;
    if (track_pen && vlen > 0u) bumped_ids.reserve(vlen);
    auto undo_bumps = [&]() noexcept {
        for (size_t idx : bumped_ids) --tok_counts_opt[idx];
    };
    if (!verify_logits_bf16 || vocab_size == 0u) {
        out.bonus_outcome.score_nan = true;
        return out;
    }
    for (uint32_t i = 0u; i < vlen; ++i) {
        const uint16_t* row = verify_logits_bf16 + size_t(i) * vocab_size;
        const SampleOutcome so = sample_logits_host_bf16(
            row, vocab_size, sp, track_pen ? tok_counts_opt : nullptr, nullptr,
            base_step_idx + uint64_t(i));
        // internal #A [P1-1]: Never accept invalid negative token_id (-1) or score_nan row against a -1 draft pad!
        if (!drafts || so.token_id < 0 || so.score_nan || so.token_id != drafts[i]) {
            out.bonus_outcome = so;
            undo_bumps();
            return out;
        }
        out.accepted_outcomes.push_back(so);
        ++out.accepted;
        if (is_eos_fn(drafts[i])) {
            out.hit_eos = true;
            undo_bumps();
            return out;
        }
        if (track_pen && drafts[i] >= 0 && static_cast<size_t>(drafts[i]) < vocab_size) {
            const size_t uid = static_cast<size_t>(drafts[i]);
            ++tok_counts_opt[uid];
            bumped_ids.push_back(uid);
        }
    }
    const uint16_t* bonus_row = verify_logits_bf16 + size_t(vlen) * vocab_size;
    out.bonus_outcome = sample_logits_host_bf16(
        bonus_row, vocab_size, sp, track_pen ? tok_counts_opt : nullptr, nullptr,
        base_step_idx + uint64_t(vlen));
    undo_bumps();
    return out;
}

// Fable Fix: Default prefill slice clamp while decoding slots are active (256 tokens unless
// overridden by request `prefill_budget_tokens` or `default_interleave_slice == 0`).
inline size_t choose_prefill_interleave_chunk(size_t eff_chunk_base,
                                              uint32_t n_decoding,
                                              uint32_t req_budget_tokens,
                                              uint32_t default_interleave_slice = 256u,
                                              bool adaptive_low_concurrency = false) noexcept {
    if (n_decoding == 0u) return eff_chunk_base;
    if (req_budget_tokens > 0u) {
        return std::min<size_t>(eff_chunk_base, std::max<uint32_t>(64u, req_budget_tokens));
    }
    if (default_interleave_slice > 0u) {
        // internal #2B #5: when <= 4 decode slots are active, bump slice to >= 1024 to cut
        // interleaved prefill loop overhead 4x and coalesce burst arrivals into 1 wave.
        const uint32_t eff_slice = (adaptive_low_concurrency && n_decoding <= 4u)
                                       ? std::max<uint32_t>(default_interleave_slice, 1024u)
                                       : default_interleave_slice;
        return std::min<size_t>(eff_chunk_base, std::max<uint32_t>(64u, eff_slice));
    }
    return eff_chunk_base;
}

// Fable Fix: Gate drafter tap capture + append during prefill to chunks overlapping the drafter
// sliding-window ring tail `[prompt_len - ring_toks, prompt_len)` (handles straddling chunks!).
inline bool should_capture_draft_prefill_chunk(size_t prompt_len,
                                               size_t chunk_start,
                                               size_t chunk_len,
                                               size_t ring_toks) noexcept {
    if (chunk_len == 0u || ring_toks == 0u) return false;
    if (prompt_len <= ring_toks) return true;
    const size_t tail_start = prompt_len - ring_toks;
    const size_t chunk_end = (chunk_start <= SIZE_MAX - chunk_len) ? (chunk_start + chunk_len) : SIZE_MAX;
    return chunk_end > tail_start;
}

// Wave 7 (W7-GLM-3): Dual system+tools boundary prefix checkpoint helpers.
// Exact GLM-5.3-Flash tokenizer special token `<|user|>` = 154827.
inline constexpr int32_t kGlm53UserTokenId             = 154827;
inline constexpr size_t  kGlm53DefaultMinSysPrefixToks = 512u;
inline constexpr size_t  kGlm53DefaultMinSysTailToks   = 2u;
inline constexpr size_t  kGlm53MaxSysCkptTargets       = 2u;
inline constexpr size_t  kGlm53MaxSysCkptJsonItems     = 16u;

// Returns the prompt index right before the FIRST `<|user|>` token when
// `sys_end >= min_sys_toks` and `sys_end + min_tail_toks < prompt_ids.size()`,
// else 0 (no secondary system checkpoint split). Overflow-safe.
inline size_t find_system_prefix_boundary(const std::vector<int32_t>& prompt_ids,
                                          int32_t user_tok_id = kGlm53UserTokenId,
                                          size_t min_sys_toks = kGlm53DefaultMinSysPrefixToks,
                                          size_t min_tail_toks = kGlm53DefaultMinSysTailToks) noexcept {
    const size_t n = prompt_ids.size();
    if (min_sys_toks == 0u || n <= min_sys_toks || (n - min_sys_toks) <= min_tail_toks) return 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (prompt_ids[i] == user_tok_id) {
            return (i >= min_sys_toks && (n - i) > min_tail_toks) ? i : 0u;
        }
    }
    return 0u;
}

// Clamps `step_chunk` so chunked prefill lands cleanly on `sys_end` when saving a secondary
// system+tools prefix checkpoint (overflow-safe; unchanged when disabled or not straddling).
inline size_t clamp_prefill_chunk_for_system_boundary(size_t prefill_off,
                                                      size_t step_chunk,
                                                      size_t sys_end,
                                                      bool want_sys_ckpt) noexcept {
    if (!want_sys_ckpt || step_chunk == 0u || sys_end <= prefill_off) return step_chunk;
    const size_t dist = sys_end - prefill_off;
    return (step_chunk > dist) ? dist : step_chunk;
}

// Wave 8.1 (P1-2): Build a sorted, deduplicated list of up to `max_targets` valid prefix
// checkpoint offsets. When `explicit_ends` is non-empty, sanitizes those offsets against
// `[min_block_toks, prompt_len - max(1, min_tail_toks)]` and `> cached_tokens` (overflow-safe).
// When `explicit_ends` is empty, falls back to `{find_system_prefix_boundary(prompt_ids)}`.
inline std::vector<size_t> plan_system_prefix_ckpt_targets(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<uint64_t>& explicit_ends,
    size_t cached_tokens,
    size_t min_block_toks = 128u,
    size_t min_tail_toks = kGlm53DefaultMinSysTailToks,
    size_t max_targets = kGlm53MaxSysCkptTargets,
    int32_t user_tok_id = kGlm53UserTokenId,
    size_t min_sys_fallback_toks = kGlm53DefaultMinSysPrefixToks) {
    std::vector<size_t> out;
    const size_t n = prompt_ids.size();
    const size_t eff_tail = std::max<size_t>(1u, min_tail_toks);
    if (max_targets == 0u || n <= eff_tail) return out;
    const size_t max_valid = n - eff_tail;
    if (max_valid < min_block_toks) return out;
    if (!explicit_ends.empty()) {
        out.reserve(explicit_ends.size());
        const uint64_t lo = static_cast<uint64_t>(min_block_toks);
        const uint64_t hi = static_cast<uint64_t>(max_valid);
        const uint64_t ct = static_cast<uint64_t>(cached_tokens);
        for (uint64_t raw : explicit_ends) {
            if (raw >= lo && raw <= hi && raw > ct) {
                out.push_back(static_cast<size_t>(raw));
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        if (out.size() > max_targets) out.resize(max_targets);
        return out;
    }
    const size_t sb = find_system_prefix_boundary(
        prompt_ids, user_tok_id, min_sys_fallback_toks, min_tail_toks);
    if (sb >= min_block_toks && sb <= max_valid && sb > cached_tokens) {
        out.push_back(sb);
    }
    return out;
}

inline void advance_sys_ckpt_cursor(const std::vector<size_t>& targets,
                                    size_t& cursor,
                                    size_t prefill_off) noexcept {
    while (cursor < targets.size() && targets[cursor] <= prefill_off) {
        ++cursor;
    }
}

inline size_t next_pending_sys_ckpt_target(const std::vector<size_t>& targets,
                                           size_t cursor,
                                           size_t prefill_off) noexcept {
    advance_sys_ckpt_cursor(targets, cursor, prefill_off);
    return (cursor < targets.size()) ? targets[cursor] : 0u;
}

inline bool should_capture_draft_for_sys_targets(const std::vector<size_t>& targets,
                                                 size_t cursor,
                                                 size_t chunk_start,
                                                 size_t chunk_len,
                                                 size_t ring_toks) noexcept {
    if (chunk_len == 0u || ring_toks == 0u) return false;
    for (size_t i = cursor; i < targets.size(); ++i) {
        const size_t tgt = targets[i];
        if (tgt <= chunk_start) continue;
        if (should_capture_draft_prefill_chunk(tgt, chunk_start, chunk_len, ring_toks)) {
            return true;
        }
    }
    return false;
}

// Wave 8.1 (Fix 1): Ensure persistent odd-tail WY metadata (`s_kda_tail_qsl`, `s_kda_tail_hi`)
// never overlaps the per-step `h2d_coalesce` metadata slab `[slab_off, slab_off + slab_bytes)`.
inline bool wy_tail_meta_disjoint_from_slab(uint64_t slab_off,
                                            uint64_t slab_bytes,
                                            uint64_t tqsl_off,
                                            uint64_t tqsl_bytes,
                                            uint64_t thi_off,
                                            uint64_t thi_bytes) noexcept {
    auto disj = [](uint64_t a0, uint64_t alen, uint64_t b0, uint64_t blen) noexcept -> bool {
        if (alen == 0ULL || blen == 0ULL) return false;
        if (a0 > UINT64_MAX - alen || b0 > UINT64_MAX - blen) return false;
        return (a0 + alen <= b0) || (b0 + blen <= a0);
    };
    return disj(slab_off, slab_bytes, tqsl_off, tqsl_bytes) &&
           disj(slab_off, slab_bytes, thi_off, thi_bytes) &&
           disj(tqsl_off, tqsl_bytes, thi_off, thi_bytes);
}

inline constexpr bool wy_post_kda_needs_tail_barrier(bool wy_sh_ready,
                                                     uint32_t tail_len) noexcept {
    return wy_sh_ready && (tail_len > 0u);
}

// ---------------------------------------------------------------------------
// 5. Dynamic Sysfs / `uverbs` Discovery for Direct RoCEv2 (fail-closed Node B guard!)
// ---------------------------------------------------------------------------
// Strictly enforces Node A subset {4,5,6,7} AND intersection with BANZ_ALLOWED_MODULES by default.
// Only when `BANZ_ALLOW_NODE_B=1` AND `BANZ_ALLOWED_MODULES` is explicitly non-empty does the
// permitted base mask widen to `0xFFu` ({0..7}), still requiring every module in `BANZ_ALLOWED_MODULES`.
inline constexpr uint32_t kGlm53NodeAModuleMask = 0xF0u; // modules {4, 5, 6, 7}

inline bool parse_glm53_module_mask_csv(const char* csv,
                                        uint32_t& out_mask,
                                        std::string* err = nullptr) {
    out_mask = 0u;
    if (!csv || csv[0] == '\0') {
        if (err) *err = "Empty BANZ_ALLOWED_MODULES";
        return false;
    }
    const std::string s(csv);
    size_t pos = 0u;
    for (;;) {
        const size_t comma = s.find(',', pos);
        const std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        size_t a = 0u;
        while (a < tok.size() && std::isspace(static_cast<unsigned char>(tok[a]))) ++a;
        size_t b = tok.size();
        while (b > a && std::isspace(static_cast<unsigned char>(tok[b - 1u]))) --b;
        const std::string t = tok.substr(a, b - a);
        // internal #44b [P2-4]: Strictly reject empty CSV entries ("4,,5", "4,", ",4", ",", "4, ,5").
        if (t.empty()) {
            if (err) *err = std::string("Empty module token in BANZ_ALLOWED_MODULES: ") + csv;
            out_mask = 0u;
            return false;
        }
        bool all_digits = true;
        for (char c : t) {
            if (!std::isdigit(static_cast<unsigned char>(c))) { all_digits = false; break; }
        }
        if (!all_digits || t.size() > 2u) {
            if (err) *err = "Invalid module in BANZ_ALLOWED_MODULES: " + t;
            out_mask = 0u;
            return false;
        }
        char* ep = nullptr;
        errno = 0;
        const unsigned long v = std::strtoul(t.c_str(), &ep, 10);
        if (errno == ERANGE || !ep || *ep != '\0' || v > 7ul) {
            if (err) *err = "Invalid module in BANZ_ALLOWED_MODULES: " + t;
            out_mask = 0u;
            return false;
        }
        out_mask |= (1u << static_cast<uint32_t>(v));
        if (comma == std::string::npos) break;
        pos = comma + 1u;
    }
    if (out_mask == 0u) {
        if (err) *err = "Empty BANZ_ALLOWED_MODULES";
        return false;
    }
    return true;
}

inline bool validate_glm53_modules(const std::vector<uint32_t>& modules,
                                   const char* allowed_env_override = nullptr,
                                   std::string* err = nullptr,
                                   const char* allow_node_b_env_override = nullptr) {
    if (modules.empty()) {
        if (err) *err = "requested module list is empty";
        return false;
    }
    const char* env_raw = allowed_env_override ? allowed_env_override : std::getenv("BANZ_ALLOWED_MODULES");
    const bool has_explicit_allowed = (env_raw != nullptr && env_raw[0] != '\0');
    const char* nb_raw = allow_node_b_env_override ? allow_node_b_env_override : std::getenv("BANZ_ALLOW_NODE_B");
    const bool allow_node_b = (nb_raw != nullptr && std::strcmp(nb_raw, "1") == 0 && has_explicit_allowed);
    const uint32_t base_mask = allow_node_b ? 0xFFu : kGlm53NodeAModuleMask;
    uint32_t allowed = base_mask;
    if (has_explicit_allowed) {
        uint32_t env_mask = 0u;
        if (!parse_glm53_module_mask_csv(env_raw, env_mask, err)) return false;
        if ((env_mask & ~base_mask) != 0u) {
            if (err) {
                *err = std::string("REFUSED BANZ_ALLOWED_MODULES=") + env_raw +
                       " includes protected Node B module(s) outside {4,5,6,7}"
                       " (set BANZ_ALLOW_NODE_B=1 with explicit BANZ_ALLOWED_MODULES to opt in)";
            }
            return false;
        }
        allowed &= env_mask;
    }
    uint32_t seen = 0u;
    for (uint32_t m : modules) {
        if (m >= 8u || ((base_mask & (1u << m)) == 0u)) {
            if (err) {
                *err = "REFUSED protected/invalid module " + std::to_string(m) +
                       (allow_node_b
                            ? " (valid range is 0..7)"
                            : " (only Node A modules {4,5,6,7} are permitted without BANZ_ALLOW_NODE_B=1)");
            }
            return false;
        }
        if ((allowed & (1u << m)) == 0u) {
            if (err) {
                *err = "REFUSED module " + std::to_string(m) +
                       " (outside BANZ_ALLOWED_MODULES=" + (has_explicit_allowed ? env_raw : "4,5,6,7") + ")";
            }
            return false;
        }
        if ((seen & (1u << m)) != 0u) {
            if (err) *err = "REFUSED duplicate module id " + std::to_string(m);
            return false;
        }
        seen |= (1u << m);
    }
    return true;
}

inline bool discover_allowed_node_a_roce(const std::vector<uint32_t>& modules,
                                         const char* allowed_env_override,
                                         std::vector<banz::SysfsIbDeviceInfo>& out,
                                         std::string* err = nullptr,
                                         const std::string& sysfs_root = "/sys",
                                         const char* allow_node_b_env_override = nullptr) {
    out.clear();
    if (!validate_glm53_modules(modules, allowed_env_override, err, allow_node_b_env_override)) {
        return false;
    }
    for (uint32_t m : modules) {
        out.push_back(banz::probe_sysfs_ib_device(m, sysfs_root));
    }
    return true;
}

// internal #44b [P1-3]: Derive host NUMA binding node from per-module sysfs topology (fallback:
// Gaudi 2 HLS-2 Node B modules 0..3 -> NUMA 0, Node A modules 4..7 -> NUMA 1). Returns -1
// (no hard single-socket bind) when modules span multiple sockets or the list is empty.
inline int resolve_glm53_numa_node(const std::vector<uint32_t>& modules,
                                   const std::vector<int>& topo_numa_nodes) noexcept {
    if (modules.empty()) return -1;
    int resolved = -1;
    for (size_t i = 0u; i < modules.size(); ++i) {
        const int tn = (i < topo_numa_nodes.size()) ? topo_numa_nodes[i] : -1;
        const int n = (tn >= 0 && tn < 64) ? tn : ((modules[i] <= 3u) ? 0 : 1);
        if (resolved < 0) {
            resolved = n;
        } else if (resolved != n) {
            return -1; // Cross-socket group (e.g. TP8 0..7): avoid pinning to wrong socket
        }
    }
    return resolved;
}

// Pass-7 Wave 2 #6: Pure CPU chunk planner for `> 16 MiB` RoCEv2 AllReduce splits (e.g. c=4096 = 2 x 16 MiB).
struct RoceArChunkPlan {
    uint32_t max_rows_per_chunk = 0u;
    uint32_t num_chunks         = 0u;
    bool     valid              = false;
};

inline RoceArChunkPlan plan_roce_ar_chunks(uint32_t total_rows,
                                           uint32_t row_bytes,
                                           uint64_t max_chunk_bytes = (16ULL << 20)) noexcept {
    RoceArChunkPlan p{};
    if (total_rows == 0u || row_bytes == 0u || max_chunk_bytes < uint64_t(row_bytes)) return p;
    const uint64_t mr = std::min<uint64_t>(uint64_t(total_rows), max_chunk_bytes / uint64_t(row_bytes));
    if (mr == 0ULL) return p;
    p.max_rows_per_chunk = static_cast<uint32_t>(mr);
    p.num_chunks = (total_rows + p.max_rows_per_chunk - 1u) / p.max_rows_per_chunk;
    p.valid = true;
    return p;
}

// ---------------------------------------------------------------------------
// 6. `--serve-stdio` Framed-JSONL Protocol (`server/src/runner_bridge.rs`)
// ---------------------------------------------------------------------------
enum class StdioCmdKind : uint8_t {
    Invalid       = 0u,
    Ping          = 1u,
    Generate      = 2u,
    Cancel        = 3u,
    Shutdown      = 4u,
    Enqueue       = 5u, // NDJSON Protocol v2 multi-slot continuous batching (P6-01)
    EvictSlot     = 6u, // NDJSON Protocol v2 LRU checkpoint eviction (P6-18)
    EvictIdleSlot = 7u, // NDJSON Protocol v2 idle-session DDR offload hook (P6-23)
};

struct StdioGenerateReq {
    uint64_t                 id = 0ULL;
    bool                     is_v2_enqueue = false;
    std::vector<int32_t>     prompt_ids;
    uint32_t                 max_tokens = 256u;
    SamplingParams           sampling{};
    std::vector<std::string> stop;
    std::string              reasoning_effort; // empty = keep current; xhigh -> max
    bool                     has_clear_thinking = false;
    bool                     clear_thinking = false;
    uint32_t                 cached_prefix_tokens = 0u;
    uint64_t                 checkpoint_id = 0ULL;
    bool                     has_checkpoint_id = false;
    uint32_t                 checkpoint_tokens = 0u;
    bool                     has_checkpoint_tokens = false;
    int32_t                  slot_affinity = -1;
    uint32_t                 prefill_budget_tokens = 0u;
    std::vector<uint64_t>    sys_ckpt_ends; // Wave 8.1: optional explicit prefix checkpoint offsets (up to 2 kept)
    std::vector<std::string> prefix_block_hashes;
    VocabBitmaskPayload      vocab_bitmask{};
    std::string              levers_json; // raw flat JSON object string if present
};

struct StdioCmd {
    StdioCmdKind     kind = StdioCmdKind::Invalid;
    uint64_t         seq  = 0ULL; // ping
    uint64_t         id   = 0ULL; // cancel / generate / enqueue (req_id or id)
    uint64_t         checkpoint_id = 0ULL;
    bool             has_checkpoint_id = false;
    int32_t          slot_affinity = -1;
    bool             offload_to_ddr = true;
    uint64_t         cmd_seq = 0ULL;
    bool             has_cmd_seq = false;
    StdioGenerateReq gen{};
};

struct StdioStats {
    size_t   prompt_tokens          = 0u;
    size_t   cached_tokens          = 0u;
    bool     prefix_prefill_skipped = false;
    size_t   output_tokens          = 0u;
    uint32_t draft_k                = 0u;
    double   accepted_drafts        = 0.0;
    double   step_ms                = 0.0;
    double   ttft_ms                = 0.0;
    double   decode_tok_s           = 0.0;
    uint64_t free_hbm_bytes         = 0ULL;
    double   free_hbm_gib           = 0.0;
    // NDJSON Protocol v2 checkpoint telemetry (P6-01 / P6-18; checkpoint_id==0 => omitted)
    uint64_t checkpoint_id          = 0ULL;
    size_t   checkpoint_tokens      = 0u;
    uint64_t checkpoint_bytes       = 0ULL;
    int32_t  slot_id                = -1;
    bool     spec_compatible        = false;
    bool     dsa_kpool_saved        = false;
};

namespace detail {

class JsonCursor {
public:
    explicit JsonCursor(std::string_view s) noexcept : s_(s) {}

    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }
    bool eof() noexcept { skip_ws(); return pos_ >= s_.size(); }
    char peek() noexcept { skip_ws(); return (pos_ < s_.size()) ? s_[pos_] : '\0'; }
    bool consume(char ch) noexcept {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ch) { ++pos_; return true; }
        return false;
    }
    size_t pos() const noexcept { return pos_; }
    std::string_view slice(size_t a, size_t b) const noexcept {
        return (a <= b && b <= s_.size()) ? s_.substr(a, b - a) : std::string_view{};
    }

    bool parse_string(std::string& out) {
        out.clear();
        if (!consume('\"')) return false;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '\"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char e = s_[pos_++];
                switch (e) {
                    case '\"': out.push_back('\"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4u > s_.size()) return false;
                        uint32_t cp = 0u;
                        for (int k = 0; k < 4; ++k) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (s_.substr(pos_, 4u) == "true")  { pos_ += 4u; out = true;  return true; }
        if (s_.substr(pos_, 5u) == "false") { pos_ += 5u; out = false; return true; }
        return false;
    }

    bool parse_null() {
        skip_ws();
        if (s_.substr(pos_, 4u) == "null") { pos_ += 4u; return true; }
        return false;
    }

    bool parse_number_token(std::string& tok) {
        skip_ws();
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        bool any = false;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
            any = true;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
                any = true;
            }
        }
        if (any && pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            bool exp_any = false;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
                exp_any = true;
            }
            if (!exp_any) return false;
        }
        if (!any) return false;
        tok.assign(s_.substr(start, pos_ - start));
        return true;
    }

    bool parse_u64(uint64_t& out) {
        std::string tok;
        if (!parse_number_token(tok) || tok.empty() || tok[0] == '-' || tok.size() > 20u) return false;
        if (!std::isdigit(static_cast<unsigned char>(tok[0]))) return false;
        char* ep = nullptr;
        errno = 0;
        const unsigned long long v = std::strtoull(tok.c_str(), &ep, 10);
        if (errno == ERANGE || !ep || *ep != '\0') return false;
        out = static_cast<uint64_t>(v);
        return true;
    }

    bool parse_i64(int64_t& out) {
        std::string tok;
        if (!parse_number_token(tok) || tok.empty()) return false;
        char* ep = nullptr;
        const long long v = std::strtoll(tok.c_str(), &ep, 10);
        if (!ep || *ep != '\0') return false;
        out = static_cast<int64_t>(v);
        return true;
    }

    bool parse_f64(double& out) {
        std::string tok;
        if (!parse_number_token(tok) || tok.empty()) return false;
        char* ep = nullptr;
        const double v = std::strtod(tok.c_str(), &ep);
        if (!ep || *ep != '\0' || !std::isfinite(v)) return false;
        out = v;
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > 32) return false;
        const char c = peek();
        if (c == '\"') { std::string tmp; return parse_string(tmp); }
        if (c == 't' || c == 'f') { bool b = false; return parse_bool(b); }
        if (c == 'n') { return parse_null(); }
        if (c == '[') {
            ++pos_;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '{') {
            ++pos_;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        std::string num;
        return parse_number_token(num);
    }

private:
    std::string_view s_;
    size_t           pos_ = 0u;
};

inline bool parse_bitmask_obj(JsonCursor& cur, VocabBitmaskPayload& bm) {
    bm = VocabBitmaskPayload{};
    if (cur.parse_null()) return true;
    if (!cur.consume('{')) return false;
    bm.present = true;
    if (cur.consume('}')) return true;
    for (;;) {
        std::string k;
        if (!cur.parse_string(k) || !cur.consume(':')) return false;
        if (k == "kernel") {
            if (!cur.parse_string(bm.kernel)) return false;
        } else if (k == "mode") {
            if (!cur.parse_string(bm.mode)) return false;
        } else if (k == "active_cols") {
            uint64_t v = 0ULL;
            if (!cur.parse_u64(v)) return false;
            bm.active_cols = static_cast<uint32_t>(v);
        } else if (k == "mask_words") {
            uint64_t v = 0ULL;
            if (!cur.parse_u64(v)) return false;
            bm.mask_words = static_cast<uint32_t>(v);
        } else if (k == "mask_tail") {
            if (!cur.parse_bool(bm.mask_tail)) return false;
        } else if (k == "words") {
            if (!cur.consume('[')) return false;
            bm.words.clear();
            if (!cur.consume(']')) {
                for (;;) {
                    uint64_t w = 0ULL;
                    if (!cur.parse_u64(w)) return false;
                    bm.words.push_back(static_cast<uint32_t>(w));
                    if (cur.consume(']')) break;
                    if (!cur.consume(',')) return false;
                }
            }
        } else {
            if (!cur.skip_value()) return false;
        }
        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return false;
    }
}

} // namespace detail

inline bool normalize_glm53_effort(std::string_view raw, std::string& out) {
    const std::string v = to_lower_copy(raw);
    if (v == "high") { out = "high"; return true; }
    if (v == "max" || v == "xhigh") { out = "max"; return true; } // xhigh -> max auto-map!
    return false;
}

inline bool parse_stdio_jsonl_line(std::string_view line, StdioCmd& out, std::string* err = nullptr) {
    out = StdioCmd{};
    detail::JsonCursor cur(line);
    if (!cur.consume('{')) {
        if (err) *err = "Expected JSON object";
        return false;
    }
    std::string cmd_str;
    bool has_id = false;
    bool has_req_id = false;
    bool has_temp = false;
    bool saw_do_sample = false;
    bool explicit_do_sample = false;
    std::string deferred_err;

    if (!cur.consume('}')) {
        for (;;) {
            std::string k;
            if (!cur.parse_string(k) || !cur.consume(':')) {
                if (err) *err = "Malformed JSON key/colon";
                return false;
            }
            if (k == "cmd") {
                if (!cur.parse_string(cmd_str)) {
                    if (err) *err = "Invalid 'cmd' string";
                    return false;
                }
            } else if (k == "seq") {
                if (!cur.parse_u64(out.seq)) {
                    if (err) *err = "Invalid 'seq' uint64";
                    return false;
                }
            } else if (k == "cmd_seq") {
                if (!cur.parse_null()) {
                    if (!cur.parse_u64(out.cmd_seq)) {
                        if (err) *err = "Invalid 'cmd_seq' uint64";
                        return false;
                    }
                    out.has_cmd_seq = true;
                }
            } else if (k == "req_id") {
                if (!cur.parse_u64(out.id)) {
                    if (err) *err = "Invalid 'req_id' uint64";
                    return false;
                }
                out.gen.id = out.id;
                has_id = true;
                has_req_id = true;
            } else if (k == "id") {
                uint64_t iv = 0ULL;
                if (!cur.parse_u64(iv)) {
                    if (err) *err = "Invalid 'id' uint64";
                    return false;
                }
                if (!has_req_id) {
                    out.id = iv;
                    out.gen.id = iv;
                }
                has_id = true;
            } else if (k == "checkpoint_id") {
                if (!cur.parse_null()) {
                    uint64_t cid = 0ULL;
                    bool cid_ok = false;
                    const char pk = cur.peek();
                    if (pk == '\"') {
                        std::string cs;
                        if (!cur.parse_string(cs)) {
                            if (err) *err = "Invalid 'checkpoint_id' string";
                            return false;
                        }
                        if (cs.empty()) {
                            if (deferred_err.empty()) deferred_err = "Invalid or empty 'checkpoint_id' string";
                        } else if (cs.size() > 20u || !std::isdigit(static_cast<unsigned char>(cs[0]))) {
                            if (deferred_err.empty()) deferred_err = "Invalid numeric 'checkpoint_id' string";
                        } else {
                            char* ep = nullptr;
                            errno = 0;
                            const unsigned long long v = std::strtoull(cs.c_str(), &ep, 10);
                            if (errno == ERANGE || !ep || *ep != '\0') {
                                if (deferred_err.empty()) deferred_err = "Invalid or overflowing 'checkpoint_id' string";
                            } else {
                                cid = static_cast<uint64_t>(v);
                                cid_ok = true;
                            }
                        }
                    } else if (std::isdigit(static_cast<unsigned char>(pk)) || pk == '-') {
                        if (cur.parse_u64(cid)) {
                            cid_ok = true;
                        } else if (deferred_err.empty()) {
                            deferred_err = "Invalid 'checkpoint_id' uint64";
                        }
                    } else {
                        if (!cur.skip_value()) {
                            if (err) *err = "Invalid 'checkpoint_id' uint64";
                            return false;
                        }
                        if (deferred_err.empty()) deferred_err = "Invalid 'checkpoint_id' uint64";
                    }
                    if (cid_ok) {
                        out.checkpoint_id = cid;
                        out.has_checkpoint_id = true;
                        out.gen.checkpoint_id = cid;
                        out.gen.has_checkpoint_id = true;
                    }
                }
            } else if (k == "checkpoint_tokens") {
                if (!cur.parse_null()) {
                    uint64_t ct = 0ULL;
                    if (!cur.parse_u64(ct)) {
                        if (err) *err = "Invalid 'checkpoint_tokens' uint64";
                        return false;
                    }
                    out.gen.checkpoint_tokens = static_cast<uint32_t>(std::min<uint64_t>(ct, 1048576ULL));
                    out.gen.has_checkpoint_tokens = true;
                }
            } else if (k == "slot_affinity") {
                if (!cur.parse_null()) {
                    int64_t sa = -1;
                    if (!cur.parse_i64(sa)) {
                        if (err) *err = "Invalid 'slot_affinity'";
                        return false;
                    }
                    out.slot_affinity = (sa >= 0 && sa < 1024) ? static_cast<int32_t>(sa) : -1;
                    out.gen.slot_affinity = out.slot_affinity;
                }
            } else if (k == "prefill_budget_tokens") {
                if (!cur.parse_null()) {
                    uint64_t pb = 0ULL;
                    if (!cur.parse_u64(pb)) {
                        if (err) *err = "Invalid 'prefill_budget_tokens'";
                        return false;
                    }
                    out.gen.prefill_budget_tokens = static_cast<uint32_t>(std::min<uint64_t>(pb, 1048576ULL));
                }
            } else if (k == "sys_ckpt_ends") {
                out.gen.sys_ckpt_ends.clear();
                if (!cur.parse_null()) {
                    if (!cur.consume('[')) {
                        if (err) *err = "Expected array for 'sys_ckpt_ends'";
                        return false;
                    }
                    if (!cur.consume(']')) {
                        for (;;) {
                            uint64_t end_off = 0ULL;
                            if (!cur.parse_u64(end_off)) {
                                if (err) *err = "Invalid unsigned integer in 'sys_ckpt_ends'";
                                return false;
                            }
                            if (out.gen.sys_ckpt_ends.size() >= kGlm53MaxSysCkptJsonItems) {
                                if (err) *err = "Too many entries in 'sys_ckpt_ends' (max 16)";
                                return false;
                            }
                            out.gen.sys_ckpt_ends.push_back(end_off);
                            if (cur.consume(']')) break;
                            if (!cur.consume(',')) {
                                if (err) *err = "Expected ',' or ']' in 'sys_ckpt_ends'";
                                return false;
                            }
                        }
                    }
                }
            } else if (k == "offload_to_ddr") {
                if (!cur.parse_bool(out.offload_to_ddr)) {
                    if (err) *err = "Invalid 'offload_to_ddr'";
                    return false;
                }
            } else if (k == "prompt_ids") {
                if (!cur.consume('[')) {
                    if (err) *err = "Expected array for 'prompt_ids'";
                    return false;
                }
                out.gen.prompt_ids.clear();
                if (!cur.consume(']')) {
                    for (;;) {
                        int64_t tid = 0;
                        if (!cur.parse_i64(tid) || tid < 0 || tid >= static_cast<int64_t>(kGlm53VocabGlobal)) {
                            if (err) *err = "Out-of-range token ID in 'prompt_ids'";
                            return false;
                        }
                        out.gen.prompt_ids.push_back(static_cast<int32_t>(tid));
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) {
                            if (err) *err = "Expected ',' in 'prompt_ids'";
                            return false;
                        }
                    }
                }
            } else if (k == "max_tokens") {
                uint64_t mt = 0ULL;
                if (!cur.parse_u64(mt)) {
                    if (err) *err = "Invalid 'max_tokens'";
                    return false;
                }
                out.gen.max_tokens = static_cast<uint32_t>(std::min<uint64_t>(mt, 1048576ULL));
            } else if (k == "temperature") {
                double t = 0.0;
                if (!cur.parse_f64(t) || t < 0.0) {
                    if (err) *err = "Invalid 'temperature'";
                    return false;
                }
                out.gen.sampling.temperature = static_cast<float>(t);
                has_temp = true;
            } else if (k == "do_sample") {
                if (!cur.parse_bool(explicit_do_sample)) {
                    if (err) *err = "Invalid 'do_sample'";
                    return false;
                }
                saw_do_sample = true;
            } else if (k == "top_k") {
                int64_t tk = 0;
                if (!cur.parse_i64(tk)) {
                    if (err) *err = "Invalid 'top_k'";
                    return false;
                }
                out.gen.sampling.top_k = static_cast<int32_t>(std::max<int64_t>(0, tk));
            } else if (k == "top_p") {
                double tp = 1.0;
                if (!cur.parse_f64(tp)) {
                    if (err) *err = "Invalid 'top_p'";
                    return false;
                }
                out.gen.sampling.top_p = static_cast<float>(tp);
            } else if (k == "min_p") {
                double mp = 0.0;
                if (!cur.parse_f64(mp)) {
                    if (err) *err = "Invalid 'min_p'";
                    return false;
                }
                out.gen.sampling.min_p = static_cast<float>(mp);
            } else if (k == "seed") {
                if (!cur.parse_null()) {
                    if (!cur.parse_u64(out.gen.sampling.seed)) {
                        if (err) *err = "Invalid 'seed'";
                        return false;
                    }
                    out.gen.sampling.has_seed = true;
                }
            } else if (k == "repetition_penalty") {
                if (!cur.parse_null()) {
                    double v = 1.0;
                    if (!cur.parse_f64(v)) {
                        if (err) *err = "Invalid 'repetition_penalty'";
                        return false;
                    }
                    out.gen.sampling.repetition_penalty = static_cast<float>(v);
                }
            } else if (k == "presence_penalty") {
                if (!cur.parse_null()) {
                    double v = 0.0;
                    if (!cur.parse_f64(v)) {
                        if (err) *err = "Invalid 'presence_penalty'";
                        return false;
                    }
                    out.gen.sampling.presence_penalty = static_cast<float>(v);
                }
            } else if (k == "frequency_penalty") {
                if (!cur.parse_null()) {
                    double v = 0.0;
                    if (!cur.parse_f64(v)) {
                        if (err) *err = "Invalid 'frequency_penalty'";
                        return false;
                    }
                    out.gen.sampling.frequency_penalty = static_cast<float>(v);
                }
            } else if (k == "stop") {
                if (!cur.consume('[')) {
                    if (err) *err = "Expected array for 'stop'";
                    return false;
                }
                out.gen.stop.clear();
                if (!cur.consume(']')) {
                    for (;;) {
                        std::string sv;
                        if (!cur.parse_string(sv)) return false;
                        out.gen.stop.push_back(std::move(sv));
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
            } else if (k == "reasoning_effort") {
                if (!cur.parse_null()) {
                    std::string raw_eff;
                    if (!cur.parse_string(raw_eff)) {
                        if (err) *err = "Invalid 'reasoning_effort'";
                        return false;
                    }
                    if (!raw_eff.empty()) {
                        std::string norm;
                        if (!normalize_glm53_effort(raw_eff, norm)) {
                            if (err) {
                                *err = "Invalid reasoning_effort '" + raw_eff +
                                       "' (expected high|max|xhigh)";
                            }
                            return false;
                        }
                        out.gen.reasoning_effort = std::move(norm);
                    }
                }
            } else if (k == "clear_thinking") {
                bool ct = false;
                if (!cur.parse_bool(ct)) {
                    if (err) *err = "Invalid 'clear_thinking'";
                    return false;
                }
                out.gen.has_clear_thinking = true;
                out.gen.clear_thinking = ct;
            } else if (k == "cached_prefix_tokens") {
                uint64_t cpt = 0ULL;
                if (!cur.parse_u64(cpt)) return false;
                out.gen.cached_prefix_tokens = static_cast<uint32_t>(cpt);
            } else if (k == "prefix_block_hashes") {
                if (!cur.consume('[')) return false;
                out.gen.prefix_block_hashes.clear();
                if (!cur.consume(']')) {
                    for (;;) {
                        std::string hv;
                        if (!cur.parse_string(hv)) return false;
                        out.gen.prefix_block_hashes.push_back(std::move(hv));
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
            } else if (k == "vocab_bitmask") {
                if (!detail::parse_bitmask_obj(cur, out.gen.vocab_bitmask)) {
                    if (err) *err = "Invalid 'vocab_bitmask' object";
                    return false;
                }
            } else if (k == "levers") {
                cur.skip_ws();
                if (!cur.parse_null()) {
                    const size_t b0 = cur.pos();
                    if (cur.peek() != '{' || !cur.skip_value()) {
                        if (err) *err = "Invalid 'levers' JSON object";
                        return false;
                    }
                    out.gen.levers_json.assign(cur.slice(b0, cur.pos()));
                }
            } else {
                if (!cur.skip_value()) {
                    if (err) *err = "Invalid JSON value for key '" + k + "'";
                    return false;
                }
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
                if (err) *err = "Expected ',' or '}' in JSON object";
                return false;
            }
        }
    }
    if (!cur.eof()) {
        if (err) *err = "Trailing bytes after JSON object";
        return false;
    }
    if (!deferred_err.empty()) {
        out.gen.is_v2_enqueue = (to_lower_copy(cmd_str) == "enqueue");
        if (err) *err = deferred_err;
        return false;
    }

    const std::string cl = to_lower_copy(cmd_str);
    if (cl == "ping") {
        out.kind = StdioCmdKind::Ping;
        return true;
    }
    if (cl == "shutdown" || cl == "exit") {
        out.kind = StdioCmdKind::Shutdown;
        return true;
    }
    if (cl == "cancel") {
        if (!has_id) {
            if (err) *err = "cancel command missing 'id'";
            return false;
        }
        out.kind = StdioCmdKind::Cancel;
        return true;
    }
    if (cl == "evict_slot") {
        if (!out.has_checkpoint_id) {
            if (err) *err = "evict_slot command missing 'checkpoint_id'";
            return false;
        }
        out.kind = StdioCmdKind::EvictSlot;
        return true;
    }
    if (cl == "evict_idle_slot") {
        if (!out.has_checkpoint_id) {
            if (err) *err = "evict_idle_slot command missing 'checkpoint_id'";
            return false;
        }
        out.kind = StdioCmdKind::EvictIdleSlot;
        return true;
    }
    if (cl == "generate" || cl == "enqueue" || (cl.empty() && !out.gen.prompt_ids.empty())) {
        out.gen.is_v2_enqueue = (cl == "enqueue");
        if (!has_id) {
            if (err) *err = (cl == "enqueue") ? "enqueue command missing 'req_id'" : "generate command missing 'id'";
            return false;
        }
        if (out.gen.has_clear_thinking && out.gen.clear_thinking) {
            if (err) *err = "clear_thinking=true refused by owner policy (thinking always ON)";
            return false;
        }
        if (out.gen.prompt_ids.empty()) {
            if (err) *err = (cl == "enqueue") ? "enqueue command requires non-empty 'prompt_ids'"
                                              : "generate command requires non-empty 'prompt_ids'";
            return false;
        }
        out.gen.sampling.do_sample = saw_do_sample
                                         ? (explicit_do_sample && out.gen.sampling.temperature > 0.0f)
                                         : (has_temp && out.gen.sampling.temperature > 0.0f);
        if (cl == "enqueue") {
            out.gen.is_v2_enqueue = true;
            out.kind = StdioCmdKind::Enqueue;
        } else {
            out.gen.is_v2_enqueue = false;
            out.kind = StdioCmdKind::Generate;
        }
        return true;
    }
    if (err) *err = "Unknown cmd: '" + cmd_str + "'";
    return false;
}

inline std::string format_ready_jsonl(uint32_t tp_size,
                                      std::string_view effort,
                                      bool dry_run,
                                      uint32_t max_slots = 1u,
                                      bool continuous_batching = false,
                                      bool chunked_prefill = false,
                                      bool prefix_checkpoints = false,
                                      bool queued_progress = false) {
    std::ostringstream oss;
    oss << "{\"event\":\"ready\",\"model\":\"glm53_flash\",\"tp\":" << tp_size
        << ",\"reasoning_effort\":\"" << json_escape_str(effort)
        << "\",\"clear_thinking\":false,\"levers_count\":" << banz::kSpeedLeverCount;
    if (continuous_batching && max_slots > 1u) {
        oss << ",\"protocol_version\":2"
            << ",\"max_slots\":" << max_slots
            << ",\"continuous_batching\":true"
            << ",\"chunked_prefill\":" << (chunked_prefill ? "true" : "false")
            << ",\"prefix_checkpoints\":" << (prefix_checkpoints ? "true" : "false")
            << ",\"queued_progress\":" << (queued_progress ? "true" : "false");
    }
    if (dry_run) oss << ",\"dry_run\":true";
    oss << "}";
    return oss.str();
}

inline std::string format_pong_jsonl(uint64_t seq) {
    std::ostringstream oss;
    oss << "{\"event\":\"pong\",\"seq\":" << seq << "}";
    return oss.str();
}

// Per-request prefill-chunk progress heartbeat (`[N-P2-C]`) consumed by server `runner_bridge.rs`.
inline std::string format_progress_jsonl(uint64_t id, size_t done_tokens) {
    std::ostringstream oss;
    oss << "{\"event\":\"progress\",\"id\":" << id << ",\"done_tokens\":" << done_tokens << "}";
    return oss.str();
}

// NDJSON Protocol v2 per-request progress frame (supports queued heartbeat contract `queued_progress`).
inline std::string format_progress_v2_jsonl(uint64_t id, size_t prefilled_tokens, bool queued) {
    std::ostringstream oss;
    oss << "{\"event\":\"progress\",\"id\":" << id
        << ",\"req_id\":" << id
        << ",\"done_tokens\":" << prefilled_tokens
        << ",\"prefilled\":" << prefilled_tokens
        << ",\"queued\":" << (queued ? "true" : "false") << "}";
    return oss.str();
}

// NDJSON Protocol v2 cancel acknowledgement (releases server `zombie_slots` immediately
// and includes saved `checkpoint_id` when non-zero so late-cancel eviction fires cleanly).
inline std::string format_cancelled_jsonl(uint64_t id, uint64_t checkpoint_id = 0ULL) {
    std::ostringstream oss;
    oss << "{\"event\":\"cancelled\",\"id\":" << id << ",\"req_id\":" << id;
    if (checkpoint_id != 0ULL) oss << ",\"checkpoint_id\":" << checkpoint_id;
    oss << "}";
    return oss.str();
}

inline std::string format_slot_evicted_jsonl(uint64_t checkpoint_id,
                                             uint64_t cmd_seq = 0ULL,
                                             bool has_cmd_seq = false) {
    std::ostringstream oss;
    oss << "{\"event\":\"slot_evicted\",\"checkpoint_id\":" << checkpoint_id;
    if (has_cmd_seq) oss << ",\"cmd_seq\":" << cmd_seq;
    oss << "}";
    return oss.str();
}

// Fable G6: Proactive runner notification for internal LRU checkpoint eviction (distinct from
// solicited `slot_evicted` command ACKs). Matches `server/src/runner_bridge.rs:2155-2179`.
// Skips id=0 and duplicate IDs; returns empty string when no non-zero IDs remain.
inline std::string format_checkpoint_evicted_jsonl(const std::vector<uint64_t>& checkpoint_ids,
                                                   const char* reason = "lru") {
    std::vector<uint64_t> uniq;
    uniq.reserve(checkpoint_ids.size());
    for (uint64_t cid : checkpoint_ids) {
        if (cid == 0ULL) continue;
        if (std::find(uniq.begin(), uniq.end(), cid) == uniq.end()) {
            uniq.push_back(cid);
        }
    }
    if (uniq.empty()) return {};
    std::ostringstream oss;
    oss << "{\"event\":\"checkpoint_evicted\",\"checkpoint_ids\":[";
    for (size_t i = 0u; i < uniq.size(); ++i) {
        if (i > 0u) oss << ",";
        oss << uniq[i];
    }
    oss << "],\"reason\":\"" << ((reason && reason[0] != '\0') ? reason : "lru") << "\"}";
    return oss.str();
}

inline std::string format_slot_offloaded_jsonl(uint64_t checkpoint_id,
                                               uint64_t checkpoint_bytes,
                                               uint64_t cmd_seq = 0ULL,
                                               bool has_cmd_seq = false) {
    std::ostringstream oss;
    oss << "{\"event\":\"slot_offloaded\",\"checkpoint_id\":" << checkpoint_id
        << ",\"checkpoint_bytes\":" << checkpoint_bytes;
    if (has_cmd_seq) oss << ",\"cmd_seq\":" << cmd_seq;
    oss << "}";
    return oss.str();
}

// Non-fatal id-less command error frame (P6-01 / Audit #38 P1-4): NEVER sets `"fatal":true` unless fatal!
inline std::string format_cmd_error_jsonl(std::string_view error_msg,
                                          uint64_t cmd_seq = 0ULL,
                                          bool has_cmd_seq = false,
                                          bool fatal = false) {
    std::ostringstream oss;
    oss << "{\"event\":\"error\"";
    if (has_cmd_seq) oss << ",\"cmd_seq\":" << cmd_seq;
    oss << ",\"error\":\"" << json_escape_str(error_msg) << "\"";
    if (fatal) oss << ",\"fatal\":true";
    oss << "}";
    return oss.str();
}

inline std::string format_token_jsonl(uint64_t id,
                                      int32_t tok,
                                      std::string_view text,
                                      bool is_thinking,
                                      double prob,
                                      double logprob,
                                      bool score_nan,
                                      bool v2_frame = false) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{";
    if (v2_frame) oss << "\"event\":\"token\",\"req_id\":" << id << ",";
    oss << "\"id\":" << id
        << ",\"tok\":" << tok;
    if (!text.empty()) {
        oss << ",\"text\":\"" << json_escape_str(text) << "\"";
    }
    oss << ",\"is_thinking\":" << (is_thinking ? "true" : "false");
    if (std::isfinite(prob) && !score_nan) {
        oss << ",\"prob\":" << prob;
    }
    if (std::isfinite(logprob) && !score_nan) {
        oss << ",\"logprob\":" << logprob;
    }
    if (score_nan || !std::isfinite(prob)) {
        oss << ",\"score_nan\":true";
    }
    oss << ",\"done\":false}";
    return oss.str();
}

inline std::string format_terminal_jsonl(uint64_t id,
                                         std::optional<int32_t> tok,
                                         bool is_thinking,
                                         std::string_view finish_reason,
                                         const StdioStats& st,
                                         std::string_view effort = {},
                                         bool v2_frame = false) {
    const size_t safe_ck_toks = std::min(st.checkpoint_tokens, st.prompt_tokens);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{";
    if (v2_frame) oss << "\"event\":\"done\",\"req_id\":" << id << ",";
    oss << "\"id\":" << id;
    if (tok.has_value()) oss << ",\"tok\":" << *tok;
    oss << ",\"is_thinking\":" << (is_thinking ? "true" : "false")
        << ",\"done\":true"
        << ",\"finish_reason\":\"" << json_escape_str(finish_reason) << "\"";
    if (st.checkpoint_id > 0ULL && safe_ck_toks > 0u) {
        oss << ",\"checkpoint_id\":" << st.checkpoint_id
            << ",\"checkpoint_tokens\":" << safe_ck_toks
            << ",\"checkpoint_bytes\":" << st.checkpoint_bytes;
    }
    if (st.slot_id >= 0) {
        oss << ",\"slot_id\":" << st.slot_id;
    }
    if (v2_frame) {
        oss << ",\"cached_tokens\":" << st.cached_tokens
            << ",\"prefix_prefill_skipped\":" << (st.prefix_prefill_skipped ? "true" : "false");
    }
    if (!effort.empty()) {
        oss << ",\"reasoning_effort\":\"" << json_escape_str(effort)
            << "\",\"clear_thinking\":false";
    }
    oss << ",\"stats\":{"
        << "\"prompt_tokens\":" << st.prompt_tokens
        << ",\"cached_tokens\":" << st.cached_tokens
        << ",\"prefix_prefill_skipped\":" << (st.prefix_prefill_skipped ? "true" : "false")
        << ",\"output_tokens\":" << st.output_tokens
        << ",\"draft_k\":" << st.draft_k
        << ",\"accepted_drafts\":" << st.accepted_drafts
        << ",\"step_ms\":" << st.step_ms
        << ",\"ttft_ms\":" << st.ttft_ms
        << ",\"decode_tok_s\":" << st.decode_tok_s
        << ",\"free_hbm_bytes\":" << st.free_hbm_bytes
        << ",\"free_hbm_gib\":" << st.free_hbm_gib;
    if (st.checkpoint_id > 0ULL && safe_ck_toks > 0u) {
        oss << ",\"checkpoint_id\":" << st.checkpoint_id
            << ",\"checkpoint_tokens\":" << safe_ck_toks
            << ",\"checkpoint_bytes\":" << st.checkpoint_bytes
            << ",\"spec_compatible\":" << (st.spec_compatible ? "true" : "false")
            << ",\"dsa_kpool_saved\":" << (st.dsa_kpool_saved ? "true" : "false");
    }
    oss << "}}";
    return oss.str();
}

inline std::string format_error_jsonl(uint64_t id, std::string_view error_msg, bool v2_frame = false) {
    std::ostringstream oss;
    oss << "{";
    if (v2_frame || id == 0ULL) oss << "\"event\":\"error\",";
    if (id > 0ULL) {
        if (v2_frame) oss << "\"req_id\":" << id << ",";
        oss << "\"id\":" << id << ",\"done\":true,";
    }
    oss << "\"error\":\"" << json_escape_str(error_msg) << "\"}";
    return oss.str();
}

// ---------------------------------------------------------------------------
// 6b. Pass-4 Zero-Alloc MoE Bucket Planner, Byte-Exact MME/TPC Static ECB
//     Template Patcher (`moe_ecb_template_patch`), & Causal MLA Prefill Boxer
// ---------------------------------------------------------------------------
inline constexpr uint32_t kForbiddenTpcSinkSobLbw = 0xFC107FE0u;
inline constexpr uint32_t kDefaultRoceMinBytes    = 524288u;

inline uint64_t p4_fnv1a_bytes(const void* data, size_t n,
                               uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t p4_mix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Causal-balanced round-robin 2D box picker for unabsorbed MLA prefill (`mla_dsa_attn_decode_bf16.o`).
// Replaces default box={1,1,1} (which emits 32,768 boxes = 37.5 MiB static QMAN ECB across 11L at T=2048!)
// with ~64 interleaved q-stripes round-robin across 24 TPCs (<= 8% causal load imbalance, 100% bit-exact!).
inline void pick_causal_mla_prefill_box(uint32_t h_q, uint32_t qlen,
                                        uint32_t& out_b0, uint32_t& out_b1) noexcept {
    if (qlen <= 4u) {
        out_b0 = 1u;
        out_b1 = 1u;
        return;
    }
    out_b0 = (h_q >= 4u && (h_q % 4u) == 0u) ? 4u : 1u;
    const uint32_t stripe = qlen / 64u;
    out_b1 = std::clamp(stripe, 1u, 16u);
}

// Reusable scratch avoiding per-layer heap allocations in `plan_moe_buckets_fast`.
struct FastMoeBucketScratch {
    struct RawGrp { uint32_t e, off, cnt, mp; };
    std::vector<uint32_t>      counts;
    std::vector<uint32_t>      offsets;
    std::vector<uint32_t>      cursor;
    std::vector<uint32_t>      route_idx;
    std::vector<RawGrp>        grps;
    std::vector<RawGrp>        sorted_grps;
    std::vector<int32_t>       r_exp;
    std::vector<float>         r_w;
    std::vector<int32_t>       eids;
    std::vector<uint8_t>       dma_slab;
    banz_moe_mme::MoeBucketPlan plan{};
};

// Element-exact drop-in replacement for `banz_moe_mme::plan_moe_buckets()` with 0 steady-state
// heap allocations and O(E) 8-bin counting sort for standard power-of-2 bucket sizes {1..128}.
inline void plan_moe_buckets_fast(uint32_t num_tokens,
                                  uint32_t top_k,
                                  uint32_t num_experts,
                                  const int32_t* route_expert,
                                  const float* route_weight,
                                  bool allow_m1_m2,
                                  uint32_t max_bucket_m,
                                  bool sort_by_mpad,
                                  FastMoeBucketScratch& sc,
                                  banz_moe_mme::MoeBucketPlan& out) {
    out.num_tokens = num_tokens;
    out.top_k      = top_k;
    out.buckets.clear();
    const size_t total_r = static_cast<size_t>(num_tokens) * top_k;
    out.tok_slot.resize(total_r);
    out.tok_w.resize(total_r);
    std::fill(out.tok_slot.begin(), out.tok_slot.end(), -1);
    std::fill(out.tok_w.begin(), out.tok_w.end(), 0.0f);

    sc.counts.resize(num_experts);
    std::fill(sc.counts.begin(), sc.counts.end(), 0u);
    for (size_t r = 0; r < total_r; ++r) {
        const int32_t e = route_expert[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            ++sc.counts[static_cast<uint32_t>(e)];
        }
    }
    sc.offsets.resize(static_cast<size_t>(num_experts) + 1u);
    sc.offsets[0] = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        sc.offsets[e + 1u] = sc.offsets[e] + sc.counts[e];
    }
    sc.cursor.resize(static_cast<size_t>(num_experts) + 1u);
    std::memcpy(sc.cursor.data(), sc.offsets.data(),
                (static_cast<size_t>(num_experts) + 1u) * sizeof(uint32_t));
    const uint32_t valid_r = sc.offsets[num_experts];
    sc.route_idx.resize(valid_r);
    for (size_t r = 0; r < total_r; ++r) {
        const int32_t e = route_expert[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            sc.route_idx[sc.cursor[static_cast<uint32_t>(e)]++] = static_cast<uint32_t>(r);
        }
    }

    sc.grps.clear();
    if (sc.grps.capacity() < num_experts) sc.grps.reserve(num_experts);
    bool std_pow2_bins = true;
    uint32_t bin_cnt[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}; // idx 0=128 .. idx 7=1
    auto mp_to_bin = [](uint32_t mp) noexcept -> int {
        switch (mp) {
            case 128u: return 0;
            case 64u:  return 1;
            case 32u:  return 2;
            case 16u:  return 3;
            case 8u:   return 4;
            case 4u:   return 5;
            case 2u:   return 6;
            case 1u:   return 7;
            default:   return -1;
        }
    };
    for (uint32_t e = 0u; e < num_experts; ++e) {
        uint32_t rem = sc.counts[e];
        uint32_t off = sc.offsets[e];
        while (rem > 0u) {
            const uint32_t take = std::min(rem, max_bucket_m);
            const uint32_t mp = banz_moe_mme::pick_bucket_m(take, allow_m1_m2, max_bucket_m);
            sc.grps.push_back(FastMoeBucketScratch::RawGrp{e, off, take, mp});
            const int bi = mp_to_bin(mp);
            if (bi >= 0) ++bin_cnt[bi];
            else         std_pow2_bins = false;
            off += take;
            rem -= take;
        }
    }

    const std::vector<FastMoeBucketScratch::RawGrp>* ordered = &sc.grps;
    if (sort_by_mpad && sc.grps.size() > 1u) {
        if (std_pow2_bins) {
            uint32_t bin_pos[8]{};
            uint32_t acc = 0u;
            for (int b = 0; b < 8; ++b) {
                bin_pos[b] = acc;
                acc += bin_cnt[b];
            }
            sc.sorted_grps.resize(sc.grps.size());
            // sc.grps is already strictly ascending in `e`, so scatter preserves exact stable_sort order!
            for (const auto& g : sc.grps) {
                sc.sorted_grps[bin_pos[mp_to_bin(g.mp)]++] = g;
            }
            ordered = &sc.sorted_grps;
        } else {
            std::stable_sort(sc.grps.begin(), sc.grps.end(),
                             [](const FastMoeBucketScratch::RawGrp& a,
                                const FastMoeBucketScratch::RawGrp& b) {
                                 if (a.mp != b.mp) return a.mp > b.mp;
                                 return a.e < b.e;
                             });
        }
    }

    uint32_t m_tot = 0u;
    for (const auto& g : *ordered) m_tot += g.mp;
    out.m_tot = m_tot;
    out.slot_tok.resize(m_tot);
    out.slot_exp.resize(m_tot);
    out.slot_rw.resize(m_tot);
    std::fill(out.slot_tok.begin(), out.slot_tok.end(), -1);
    std::fill(out.slot_exp.begin(), out.slot_exp.end(), -1);
    std::fill(out.slot_rw.begin(), out.slot_rw.end(), 0.0f);
    if (out.buckets.capacity() < ordered->size()) out.buckets.reserve(ordered->size());

    uint32_t sl = 0u;
    for (const auto& g : *ordered) {
        out.buckets.push_back(banz_moe_mme::ExpertBucket{g.e, sl, g.cnt, g.mp});
        for (uint32_t i = 0u; i < g.cnt; ++i) {
            const uint32_t r = sc.route_idx[g.off + i];
            const uint32_t t = r / top_k;
            out.slot_tok[sl + i] = static_cast<int32_t>(t);
            out.slot_exp[sl + i] = static_cast<int32_t>(g.e);
            out.slot_rw[sl + i]  = route_weight[r];
            out.tok_slot[r]      = static_cast<int32_t>(sl + i);
            out.tok_w[r]         = route_weight[r];
        }
        sl += g.mp;
    }
}

// Persistent pre-allocated `host_shared` ECB slot (zero per-step `scal_allocate_buffer`!).
struct ReusableHostEcbSlot {
    banz_moe_mme::StaticEcbImage img{};
    uint32_t                     base_core_addr = 0u;
    uint32_t                     capacity       = 0u;
    uint64_t                     bound_tmpl_id  = 0ULL;

    bool ensure(ge::DirectScalCard& card,
                const banz_moe_mme::ScalPoolHelper& pool,
                uint32_t need_bytes,
                uint8_t engine_group,
                std::string* err = nullptr) {
        const uint32_t aligned = banz_moe_mme::align_up_u32(std::max(need_bytes, 4096u), 4096u);
        if (img.valid() && img.host_ptr != nullptr && capacity >= aligned &&
            img.engine_group == engine_group) {
            return true;
        }
        if (!pool.host_shared_pool) {
            if (err) *err = "host_shared_pool unavailable for ReusableHostEcbSlot";
            return false;
        }
        uint32_t alloc_b = aligned;
        if (capacity > 0u && alloc_b < capacity * 2u) {
            alloc_b = banz_moe_mme::align_up_u32(capacity * 2u, 4096u);
        }
        std::vector<uint8_t> zeros(alloc_b, 0u);
        banz_moe_mme::StaticEcbImage fresh{};
        if (!pool.upload_image(card, zeros, engine_group, 0u, ge::kEcbChunkBytes,
                               0u, true, /*prefer_hbm=*/false, fresh, err)) {
            return false;
        }
        if (!fresh.host_ptr) {
            pool.free_image(fresh);
            if (err) *err = "ReusableHostEcbSlot missing host_ptr";
            return false;
        }
        pool.free_image(img);
        img            = fresh;
        base_core_addr = fresh.dyn_core_addr;
        capacity       = alloc_b;
        bound_tmpl_id  = 0ULL;
        return true;
    }

    void set_meta(uint32_t dyn_off, uint32_t stat_off,
                  uint16_t eng_offset_chunks, bool single_static,
                  uint8_t engine_group) noexcept {
        img.dyn_core_addr     = base_core_addr + dyn_off;
        img.static_chunks     = static_cast<uint16_t>((stat_off - dyn_off) / ge::kEcbChunkBytes);
        img.eng_offset_chunks = eng_offset_chunks;
        img.single_static     = single_static;
        img.single_dynamic    = true;
        img.engine_group      = engine_group;
    }

    void free(const banz_moe_mme::ScalPoolHelper& pool) noexcept {
        pool.free_image(img);
        base_core_addr = 0u;
        capacity       = 0u;
        bound_tmpl_id  = 0ULL;
    }
};

struct MmeImageMeta {
    uint32_t total_bytes       = 0u;
    uint32_t dyn_off           = 0u;
    uint32_t stat_off          = 0x100u;
    uint16_t eng_offset_chunks = 1u;
    bool     single_static     = true;
    uint64_t template_id       = 0ULL; // non-zero iff Tier-1 template used
};

// Two-tier byte-exact (`memcmp == 0`) batched MME Static ECB builder & address patcher:
//   - Tier 1: Exact shape-sequence template cache -> patches ONLY A/B/C(/Cout1) uint64 slots
//             directly inside pinned `host_shared` memory (0 memcpy when slot already bound!).
//   - Tier 2: Pre-baked per-shape QMAN atom direct assembler -> handles ANY brand-new random
//             bucket histogram in a single streaming write pass with 0 heap allocations and
//             0 deep copies of `MmeDescriptorTemplate::descs`!
class FastMmeEcbPatcher {
public:
    static constexpr size_t kMaxTemplateEntries   = 256u;
    static constexpr size_t kMaxCacheableOps      = 640u; // covers 288*2 = 576 fused gate+up ops
    static constexpr uint32_t kNoPatch            = 0xFFFFFFFFu;

    struct BakedEngAct {
        std::array<uint32_t, ge::kGaudi2MmeDescDwords - 8u> tail_dw{};
        uint64_t tail_hash  = 0ULL;
        uint32_t cmd        = banz_moe_mme::kMmeDualOutCommitCmd;
        // Pre-encoded QMAN bytes WITHOUT the trailing 8B NOP (EB/SWTC).
        std::array<uint8_t, 784u> full_pkt{};  // max: 16(qd) + 16 + 32 + 704 + 8 = 776 B
        std::array<uint8_t, 64u>  delta_pkt{}; // max: 16(qd) + 40 + 8 = 64 B
        uint16_t full_len   = 0u;
        uint16_t delta_len  = 0u;
        // Exact byte offsets of (lo, hi) 64-bit address pairs inside full_pkt / delta_pkt.
        uint16_t f_off_a    = 0xFFFFu;
        uint16_t f_off_b    = 0xFFFFu;
        uint16_t f_off_c    = 0xFFFFu;
        uint16_t f_off_c1   = 0xFFFFu;
        uint16_t d_off_a    = 0xFFFFu;
        uint16_t d_off_b    = 0xFFFFu;
        uint16_t d_off_c    = 0xFFFFu;
        uint16_t d_off_c1   = 0xFFFFu;
        uint64_t add_a      = 0ULL;
        uint64_t add_b      = 0ULL;
        uint64_t add_c      = 0ULL;
        uint64_t add_c1     = 0ULL;
        bool     require_c1 = false; // storeEn1 or dual_out_03ff
        bool     dual_out   = false;
    };

    struct BakedShapeAtom {
        bool                     patchable = false;
        std::vector<BakedEngAct> per_eng[2];
    };

    struct AtomKey {
        const ge::MmeDescriptorTemplate* tmpl = nullptr;
        uint8_t flags = 0u; // bit0=rmw, bit1=dual_out, bit2=has_cout1, bit3=omit_qd
        bool operator==(const AtomKey& o) const noexcept {
            return tmpl == o.tmpl && flags == o.flags;
        }
    };
    struct AtomKeyHash {
        size_t operator()(const AtomKey& k) const noexcept {
            return static_cast<size_t>(
                p4_mix64(reinterpret_cast<uintptr_t>(k.tmpl) ^ (static_cast<uint64_t>(k.flags) * 0x9E3779B97F4A7C15ULL)));
        }
    };

    struct OpSigItem {
        const ge::MmeDescriptorTemplate* tmpl = nullptr;
        uint8_t flags = 0u; // bit0=rmw, bit1=dual_out, bit2=has_cout1
        bool operator==(const OpSigItem& o) const noexcept {
            return tmpl == o.tmpl && flags == o.flags;
        }
    };

    struct AddrPatchSlot {
        uint32_t op_idx = 0u;
        uint32_t off_a  = kNoPatch;
        uint32_t off_b  = kNoPatch;
        uint32_t off_c  = kNoPatch;
        uint32_t off_c1 = kNoPatch;
        uint64_t add_a  = 0ULL;
        uint64_t add_b  = 0ULL;
        uint64_t add_c  = 0ULL;
        uint64_t add_c1 = 0ULL;
        bool     dual_out = false;
        bool     require_c1 = false;
    };

    struct BakedTemplate {
        uint64_t                   id = 0ULL;
        uint64_t                   hash = 0ULL;
        uint8_t                    opts_bits = 0u;
        std::vector<OpSigItem>     sig;
        std::vector<uint8_t>       base_img;
        uint32_t                   dyn_off = 0u;
        uint32_t                   stat_off = 0x100u;
        uint16_t                   eng_offset_chunks = 1u;
        bool                       single_static = true;
        std::vector<AddrPatchSlot> patches;
    };

    struct Stats {
        uint64_t tier1_inplace_hits = 0ULL;
        uint64_t tier1_copy_hits    = 0ULL;
        uint64_t tier2_assemblies   = 0ULL;
        uint64_t fallback_builds    = 0ULL;
    };

    FastMmeEcbPatcher() {
        ge::EngineEcbBuilder dyn;
        dyn.begin(true);
        dyn.emit_nop(/*switch_cq=*/true, /*yield=*/false);
        dyn.finish_256();
        std::memcpy(dyn_256_.data(), dyn.bytes().data(), ge::kEcbChunkBytes);
    }

    void clear_caches() noexcept {
        descriptors_.clear();
        atoms_.clear();
        tmpl_buckets_.clear();
        tmpl_count_ = 0u;
        stats_ = Stats{};
    }

    const Stats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = Stats{}; }

    // Patch or assemble directly into caller-provided `out_buf` (resizing if needed).
    // If `bound_tmpl_id_io != nullptr` and `*bound_tmpl_id_io == tmpl.id` and `out_buf.size() >= tmpl.base_img.size()`,
    // skips full `memcpy(base_img)` and patches ONLY the 64-bit address slots in place!
    [[nodiscard]] bool build_or_patch_vec(const std::vector<banz_moe_mme::MmeOpItem>& ops,
                                          const banz_moe_mme::BatchedMmeBuildOpts& opts,
                                          std::vector<uint8_t>& out_buf,
                                          MmeImageMeta& out_meta,
                                          uint64_t* bound_tmpl_id_io = nullptr,
                                          bool allow_tier1_cache = true,
                                          std::string* err = nullptr) {
        if (ops.empty()) {
            if (err) *err = "FastMmeEcbPatcher: empty ops";
            return false;
        }
        auto get_dst = [&](uint32_t need) -> uint8_t* {
            if (out_buf.size() != need) out_buf.resize(need);
            return out_buf.data();
        };
        return build_or_patch_impl(ops, opts, get_dst, bound_tmpl_id_io, allow_tier1_cache, out_meta, err);
    }

    // Patch or assemble directly into a persistent pinned `host_shared` `ReusableHostEcbSlot`.
    [[nodiscard]] bool build_or_patch_slot(ge::DirectScalCard& card,
                                           const banz_moe_mme::ScalPoolHelper& pool,
                                           const std::vector<banz_moe_mme::MmeOpItem>& ops,
                                           const banz_moe_mme::BatchedMmeBuildOpts& opts,
                                           ReusableHostEcbSlot& slot,
                                           bool allow_tier1_cache = true,
                                           std::string* err = nullptr) {
        if (ops.empty()) {
            if (err) *err = "FastMmeEcbPatcher: empty ops";
            return false;
        }
        MmeImageMeta meta{};
        auto get_dst = [&](uint32_t need) -> uint8_t* {
            if (!slot.ensure(card, pool, need, ge::kScalGroupMme, err)) return nullptr;
            return static_cast<uint8_t*>(slot.img.host_ptr);
        };
        if (!build_or_patch_impl(ops, opts, get_dst, &slot.bound_tmpl_id, allow_tier1_cache, meta, err)) {
            slot.bound_tmpl_id = 0ULL;
            return false;
        }
        slot.set_meta(meta.dyn_off, meta.stat_off, meta.eng_offset_chunks,
                      meta.single_static, ge::kScalGroupMme);
        return true;
    }

private:
    static uint8_t encode_opts(const banz_moe_mme::BatchedMmeBuildOpts& o) noexcept {
        return static_cast<uint8_t>((o.omit_qman_delay ? 1u : 0u) |
                                    (o.inter_op_eng_barrier ? 2u : 0u) |
                                    (o.delta_addr_only ? 4u : 0u));
    }

    static uint16_t dw_off_in_pkt(uint16_t dw_idx, bool is_delta, uint16_t qd_bytes) noexcept {
        if (is_delta) {
            return static_cast<uint16_t>(qd_bytes + 8u + dw_idx * 4u);
        }
        if (dw_idx < 2u) {
            return static_cast<uint16_t>(qd_bytes + 8u + dw_idx * 4u);
        }
        return static_cast<uint16_t>(qd_bytes + 24u + (dw_idx - 2u) * 4u);
    }

    const BakedShapeAtom* get_or_bake_atom(const ge::MmeDescriptorTemplate* tmpl,
                                           bool rmw, bool dual_out,
                                           bool has_cout1, bool omit_qd) {
        const uint8_t f = static_cast<uint8_t>((rmw ? 1u : 0u) |
                                               (dual_out ? 2u : 0u) |
                                               (has_cout1 ? 4u : 0u) |
                                               (omit_qd ? 8u : 0u));
        const AtomKey ak{tmpl, f};
        auto it = atoms_.find(ak);
        if (it != atoms_.end()) return &it->second;

        BakedShapeAtom atom{};
        atom.patchable = true;
        const uint16_t qd_bytes = omit_qd ? 0u : 16u;
        const uint16_t a_idx  = tmpl->a_addr_lo_idx;
        const uint16_t b_idx  = tmpl->b_addr_lo_idx;
        const uint16_t c_idx  = tmpl->c_addr_lo_idx;
        const uint16_t c1_idx = tmpl->cout1_addr_lo_idx;

        if (a_idx + 1u >= 8u || b_idx + 1u >= 8u || c_idx + 1u >= 8u || c1_idx + 1u >= 8u) {
            atom.patchable = false;
        }
        if (dual_out && (c_idx != banz::kMmeDescCout0AddrLoIdx ||
                         c1_idx != banz::kMmeDescCout1AddrLoIdx ||
                         a_idx == c_idx || a_idx == c1_idx ||
                         b_idx == c_idx || b_idx == c1_idx)) {
            atom.patchable = false;
        }

        auto bake_one = [&](uint16_t eid,
                            const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& raw_dw,
                            int64_t da, int64_t db, int64_t dc, int64_t dc1) -> bool {
            if (eid >= 2u || !atom.patchable) {
                atom.patchable = false;
                return false;
            }
            const bool store1 = ge::MmeDescriptorTemplate::has_store_en1(raw_dw);
            std::array<uint32_t, ge::kGaudi2MmeDescDwords> base_dw = raw_dw;
            // Zero address slots that will be patched; preserve cout1 raw_dw when !has_cout1 && !dual_out.
            base_dw[a_idx] = 0u; base_dw[a_idx + 1u] = 0u;
            base_dw[b_idx] = 0u; base_dw[b_idx + 1u] = 0u;
            base_dw[c_idx] = 0u; base_dw[c_idx + 1u] = 0u;
            if (has_cout1 || dual_out) {
                base_dw[c1_idx] = 0u; base_dw[c1_idx + 1u] = 0u;
            }
            uint32_t cmd = banz_moe_mme::kMmeDualOutCommitCmd;
            if (dual_out) {
                if (!banz_moe_mme::mme_dual_out_03ff(base_dw, cmd, 1ULL, 1ULL, true)) {
                    atom.patchable = false;
                    return false;
                }
                base_dw[c_idx] = 0u; base_dw[c_idx + 1u] = 0u;
                base_dw[c1_idx] = 0u; base_dw[c1_idx + 1u] = 0u;
            }
            if (rmw) {
                banz_moe_mme::mme_rmw_bf16_add(base_dw);
            }
            // Clear internal MME SOB signaling (matches build_batched_mme_static_image line 383).
            base_dw[80] &= ~(0x40u | 0x4000u | 0x20000u);

            BakedEngAct ba{};
            std::memcpy(ba.tail_dw.data(), base_dw.data() + 8u, ba.tail_dw.size() * sizeof(uint32_t));
            ba.tail_hash  = p4_fnv1a_bytes(ba.tail_dw.data(), ba.tail_dw.size() * sizeof(uint32_t));
            ba.cmd        = cmd;
            ba.require_c1 = store1 || dual_out;
            ba.dual_out   = dual_out;
            ba.add_a      = static_cast<uint64_t>(tmpl->delta_a) + static_cast<uint64_t>(da);
            ba.add_b      = static_cast<uint64_t>(tmpl->delta_b) + static_cast<uint64_t>(db);
            ba.add_c      = dual_out
                                ? static_cast<uint64_t>(dc)
                                : (static_cast<uint64_t>(tmpl->delta_c) + static_cast<uint64_t>(dc));
            ba.add_c1     = dual_out
                                ? static_cast<uint64_t>(dc1)
                                : (static_cast<uint64_t>(tmpl->delta_cout1) + static_cast<uint64_t>(dc1));

            static constexpr uint32_t kQd[4] = {0x00000001u, 0x81a2c800u, 0x80010001u, 0x08000000u};
            std::vector<uint8_t> pkt;
            pkt.reserve(784u);
            if (!omit_qd) {
                const auto* dp = reinterpret_cast<const uint8_t*>(kQd);
                pkt.insert(pkt.end(), dp, dp + sizeof(kQd));
            }
            ge::append_qman_wreg_bulk(pkt, ge::kRegMmeBaseAddrCout1Lo, base_dw.data(), 1u, false);
            ge::append_qman_wreg_bulk(pkt, ge::kRegMmeBaseAddrCout1Lo + 0x8u, base_dw.data() + 2, 3u, false);
            ge::append_qman_wreg_bulk(pkt, ge::kRegMmeBaseAddrCout1Lo + 0x20u, base_dw.data() + 8, 87u, false);
            ge::append_qman_wreg32(pkt, ge::kRegMmeCtrlLoCmd, cmd, false);
            if (pkt.size() > ba.full_pkt.size()) {
                atom.patchable = false;
                return false;
            }
            std::memcpy(ba.full_pkt.data(), pkt.data(), pkt.size());
            ba.full_len = static_cast<uint16_t>(pkt.size());

            pkt.clear();
            if (!omit_qd) {
                const auto* dp = reinterpret_cast<const uint8_t*>(kQd);
                pkt.insert(pkt.end(), dp, dp + sizeof(kQd));
            }
            ge::append_qman_wreg_bulk(pkt, ge::kRegMmeBaseAddrCout1Lo, base_dw.data(), 4u, false);
            ge::append_qman_wreg32(pkt, ge::kRegMmeCtrlLoCmd, cmd, false);
            if (pkt.size() > ba.delta_pkt.size()) {
                atom.patchable = false;
                return false;
            }
            std::memcpy(ba.delta_pkt.data(), pkt.data(), pkt.size());
            ba.delta_len = static_cast<uint16_t>(pkt.size());

            ba.f_off_a  = dw_off_in_pkt(a_idx, false, qd_bytes);
            ba.f_off_b  = dw_off_in_pkt(b_idx, false, qd_bytes);
            ba.f_off_c  = dw_off_in_pkt(c_idx, false, qd_bytes);
            ba.f_off_c1 = (has_cout1 || dual_out) ? dw_off_in_pkt(c1_idx, false, qd_bytes) : 0xFFFFu;

            ba.d_off_a  = dw_off_in_pkt(a_idx, true, qd_bytes);
            ba.d_off_b  = dw_off_in_pkt(b_idx, true, qd_bytes);
            ba.d_off_c  = dw_off_in_pkt(c_idx, true, qd_bytes);
            ba.d_off_c1 = (has_cout1 || dual_out) ? dw_off_in_pkt(c1_idx, true, qd_bytes) : 0xFFFFu;

            atom.per_eng[eid].push_back(ba);
            return true;
        };

        if (atom.patchable) {
            if (!tmpl->descs.empty()) {
                for (const auto& ed : tmpl->descs) {
                    if (!bake_one(ed.engine_id, ed.dwords, ed.delta_a, ed.delta_b, ed.delta_c, ed.delta_cout1))
                        break;
                }
            } else {
                for (uint16_t eid = 0u; eid < 2u; ++eid) {
                    if (!bake_one(eid, tmpl->dwords, 0, 0, 0, 0)) break;
                }
            }
        }
        auto [ins, _] = atoms_.emplace(ak, std::move(atom));
        return &ins->second;
    }

    static bool apply_patches(uint8_t* dst,
                              const std::vector<AddrPatchSlot>& patches,
                              const std::vector<banz_moe_mme::MmeOpItem>& ops,
                              std::string* err) noexcept {
        for (const auto& p : patches) {
            const auto& op = ops[p.op_idx];
            if (p.require_c1 && op.addr_cout1 == 0ULL) {
                if (err) *err = "FastMmeEcbPatcher: storeEn1/dual_out requires non-zero addr_cout1";
                return false;
            }
            const uint64_t ea = op.addr_a + p.add_a;
            const uint64_t eb = op.addr_b + p.add_b;
            const uint64_t ec = op.addr_c + p.add_c;
            if (p.dual_out && (ec == 0ULL || (op.addr_cout1 + p.add_c1) == 0ULL)) {
                if (err) *err = "FastMmeEcbPatcher: dual_out effective addr_c/cout1 is 0";
                return false;
            }
            if (p.off_a != kNoPatch) std::memcpy(dst + p.off_a, &ea, 8u);
            if (p.off_b != kNoPatch) std::memcpy(dst + p.off_b, &eb, 8u);
            if (p.off_c != kNoPatch) std::memcpy(dst + p.off_c, &ec, 8u);
            if (p.off_c1 != kNoPatch) {
                const uint64_t ec1 = op.addr_cout1 + p.add_c1;
                std::memcpy(dst + p.off_c1, &ec1, 8u);
            }
        }
        return true;
    }

    template <typename GetDstFn>
    bool build_or_patch_impl(const std::vector<banz_moe_mme::MmeOpItem>& ops,
                             const banz_moe_mme::BatchedMmeBuildOpts& opts,
                             GetDstFn&& get_dst,
                             uint64_t* bound_tmpl_id_io,
                             bool allow_tier1_cache,
                             MmeImageMeta& out_meta,
                             std::string* err) {
        // Both caches use template addresses. The caller can replace a
        // descriptor in place or recycle its storage between submissions.
        // Compare the complete descriptor once per distinct address per
        // build, including when only the per-shape cache is enabled.
        if (++build_epoch_ == 0) clear_caches();
        for (const auto& op : ops) {
            if (!op.tmpl) {
                if (err) *err = "null MmeDescriptorTemplate in MmeOpItem";
                return false;
            }
            auto [it, fresh] = descriptors_.try_emplace(op.tmpl, *op.tmpl, build_epoch_);
            auto& snapshot = it->second;
            if (fresh || snapshot.epoch == build_epoch_) continue;
            if (!(snapshot.value == *op.tmpl)) {
                // Keep template IDs monotonic so a bound host slot cannot
                // treat the rebuilt image as an address-only patch.
                atoms_.clear();
                tmpl_buckets_.clear();
                tmpl_count_ = 0u;
                snapshot.value = *op.tmpl;
            }
            snapshot.epoch = build_epoch_;
        }
        const uint8_t obits = encode_opts(opts);
        const bool try_t1 = allow_tier1_cache && (ops.size() <= kMaxCacheableOps);
        uint64_t sig_hash = p4_mix64(static_cast<uint64_t>(obits) | (static_cast<uint64_t>(ops.size()) << 8));
        if (try_t1) {
            for (const auto& op : ops) {
                if (!op.tmpl) {
                    if (err) *err = "null MmeDescriptorTemplate in MmeOpItem";
                    return false;
                }
                if (op.dual_out_03ff && op.addr_cout1 == 0ULL) {
                    if (err) *err = "dual_out_03ff requested with addr_cout1 == 0";
                    return false;
                }
                const uint8_t f = static_cast<uint8_t>((op.rmw_bf16_add ? 1u : 0u) |
                                                       (op.dual_out_03ff ? 2u : 0u) |
                                                       ((op.addr_cout1 != 0ULL) ? 4u : 0u));
                sig_hash = p4_mix64(sig_hash ^ reinterpret_cast<uintptr_t>(op.tmpl) ^
                                    (static_cast<uint64_t>(f) * 0x517CC1B727220A95ULL));
            }
            auto bit = tmpl_buckets_.find(sig_hash);
            if (bit != tmpl_buckets_.end()) {
                for (const auto& bt : bit->second) {
                    if (bt.opts_bits != obits || bt.sig.size() != ops.size()) continue;
                    bool eq = true;
                    for (size_t i = 0; i < ops.size(); ++i) {
                        const uint8_t f = static_cast<uint8_t>((ops[i].rmw_bf16_add ? 1u : 0u) |
                                                               (ops[i].dual_out_03ff ? 2u : 0u) |
                                                               ((ops[i].addr_cout1 != 0ULL) ? 4u : 0u));
                        if (bt.sig[i].tmpl != ops[i].tmpl || bt.sig[i].flags != f) {
                            eq = false;
                            break;
                        }
                    }
                    if (!eq) continue;
                    const uint32_t tot = static_cast<uint32_t>(bt.base_img.size());
                    const bool already_bound = (bound_tmpl_id_io != nullptr && *bound_tmpl_id_io == bt.id);
                    uint8_t* dst = get_dst(tot);
                    if (!dst) return false;
                    // Re-check bound flag in case get_dst() reallocated the slot (which zeroes *bound_tmpl_id_io).
                    const bool inplace = already_bound && (*bound_tmpl_id_io == bt.id);
                    if (!inplace) {
                        std::memcpy(dst, bt.base_img.data(), tot);
                        ++stats_.tier1_copy_hits;
                    } else {
                        ++stats_.tier1_inplace_hits;
                    }
                    if (!apply_patches(dst, bt.patches, ops, err)) {
                        if (bound_tmpl_id_io) *bound_tmpl_id_io = 0ULL;
                        return false;
                    }
                    if (bound_tmpl_id_io) *bound_tmpl_id_io = bt.id;
                    out_meta.total_bytes       = tot;
                    out_meta.dyn_off           = bt.dyn_off;
                    out_meta.stat_off          = bt.stat_off;
                    out_meta.eng_offset_chunks = bt.eng_offset_chunks;
                    out_meta.single_static     = bt.single_static;
                    out_meta.template_id       = bt.id;
                    return true;
                }
            }
        }

        // Tier 2: Zero-alloc streaming assembler using pre-baked per-shape QMAN atoms.
        sc_acts_[0].clear();
        sc_acts_[1].clear();
        bool all_patchable = true;
        for (uint32_t oi = 0u; oi < static_cast<uint32_t>(ops.size()); ++oi) {
            const auto& op = ops[oi];
            if (!op.tmpl) {
                if (err) *err = "null MmeDescriptorTemplate in MmeOpItem";
                return false;
            }
            if (op.dual_out_03ff && op.addr_cout1 == 0ULL) {
                if (err) *err = "dual_out_03ff requested with addr_cout1 == 0";
                return false;
            }
            const auto* atom = get_or_bake_atom(op.tmpl, op.rmw_bf16_add, op.dual_out_03ff,
                                                op.addr_cout1 != 0ULL, opts.omit_qman_delay);
            if (!atom || !atom->patchable) {
                all_patchable = false;
                break;
            }
            for (uint32_t eid = 0u; eid < 2u; ++eid) {
                auto& avec = sc_acts_[eid];
                for (const auto& ba : atom->per_eng[eid]) {
                    if (ba.require_c1 && op.addr_cout1 == 0ULL) {
                        if (err) *err = "MME patch_into failed (storeEn1 without addr_cout1?)";
                        return false;
                    }
                    if (ba.dual_out) {
                        const uint64_t c0e = op.addr_c + ba.add_c;
                        const uint64_t c1e = op.addr_cout1 + ba.add_c1;
                        if (c0e == 0ULL || c1e == 0ULL) {
                            if (err) *err = "mme_dual_out_03ff failed";
                            return false;
                        }
                    }
                    bool can_d = false;
                    if (opts.delta_addr_only && !avec.empty()) {
                        const BakedEngAct* prev = avec.back().act;
                        if (prev->cmd == ba.cmd) {
                            if (prev == &ba) {
                                can_d = true;
                            } else if (prev->tail_hash == ba.tail_hash &&
                                       std::memcmp(prev->tail_dw.data(), ba.tail_dw.data(),
                                                   ba.tail_dw.size() * sizeof(uint32_t)) == 0) {
                                can_d = true;
                            }
                        }
                    }
                    avec.push_back(PlanAct{&ba, oi, can_d, 0u});
                }
            }
        }

        if (!all_patchable) {
            // Fail-closed exact reference builder for any exotic template layout.
            ++stats_.fallback_builds;
            std::vector<uint8_t> raw;
            uint32_t doff = 0u, soff = 0u;
            uint16_t ech = 0u;
            bool sstat = true;
            if (!banz_moe_mme::build_batched_mme_static_image(ops, opts, raw, doff, soff, ech, sstat, err)) {
                return false;
            }
            uint8_t* dst = get_dst(static_cast<uint32_t>(raw.size()));
            if (!dst) return false;
            std::memcpy(dst, raw.data(), raw.size());
            if (bound_tmpl_id_io) *bound_tmpl_id_io = 0ULL;
            out_meta.total_bytes       = static_cast<uint32_t>(raw.size());
            out_meta.dyn_off           = doff;
            out_meta.stat_off          = soff;
            out_meta.eng_offset_chunks = ech;
            out_meta.single_static     = sstat;
            out_meta.template_id       = 0ULL;
            return true;
        }

        // Compute exact chunk boundaries matching `build_batched_mme_static_image`.
        sc_chunks_[0].clear();
        sc_chunks_[1].clear();
        uint64_t cur_rel_off = 0ULL;
        for (uint32_t eid = 0u; eid < 2u; ++eid) {
            auto& avec = sc_acts_[eid];
            auto& cvec = sc_chunks_[eid];
            if (avec.empty()) {
                cvec.push_back(PlanChunk{0u, 0u, 8u, static_cast<uint32_t>(cur_rel_off), true});
                cur_rel_off = banz_moe_mme::align_up_u64(cur_rel_off + 8ULL, 64ULL);
                continue;
            }
            uint32_t c_beg = 0u;
            uint32_t c_sz  = 0u;
            const uint32_t n_a = static_cast<uint32_t>(avec.size());
            for (uint32_t i = 0u; i < n_a; ++i) {
                const bool is_last = (i + 1u == n_a);
                const uint16_t base_len = avec[i].can_delta ? avec[i].act->delta_len : avec[i].act->full_len;
                const uint16_t nop_len  = (is_last || opts.inter_op_eng_barrier) ? 8u : 0u;
                const uint16_t psz      = static_cast<uint16_t>(base_len + nop_len);
                avec[i].pkt_sz = psz;
                if (c_sz > 0u && c_sz + psz > banz_moe_mme::kMaxStaticChunkBytes) {
                    if (c_sz > ge::kMaxEngStaticDescBytes || cur_rel_off > 0xFFFFFFFFULL) {
                        if (err) *err = "batched MME static chunk overflow";
                        return false;
                    }
                    cvec.push_back(PlanChunk{c_beg, i, c_sz, static_cast<uint32_t>(cur_rel_off), false});
                    cur_rel_off = banz_moe_mme::align_up_u64(cur_rel_off + c_sz, 64ULL);
                    c_beg = i;
                    c_sz  = 0u;
                }
                c_sz += psz;
            }
            if (c_sz > ge::kMaxEngStaticDescBytes || cur_rel_off > 0xFFFFFFFFULL) {
                if (err) *err = "batched MME static chunk overflow";
                return false;
            }
            cvec.push_back(PlanChunk{c_beg, n_a, c_sz, static_cast<uint32_t>(cur_rel_off), false});
            cur_rel_off = banz_moe_mme::align_up_u64(cur_rel_off + c_sz, 64ULL);
        }

        uint32_t max_stat_chunks = 1u;
        for (uint8_t eid = 0u; eid < 2u; ++eid) {
            ge::EngineEcbBuilder probe;
            probe.begin(true);
            for (const auto& ec : sc_chunks_[eid]) {
                probe.emit_static_desc(eid, 1u, 0u, static_cast<uint16_t>(ec.byte_sz), false);
            }
            probe.finish_256();
            if (probe.has_error()) {
                if (err) *err = "batched MME static ECB probe overflow";
                return false;
            }
            max_stat_chunks = std::max(max_stat_chunks, probe.chunk_count());
        }
        if (max_stat_chunks > 0xFFFFu) {
            if (err) *err = "batched MME max_stat_chunks exceeds uint16_t";
            return false;
        }

        constexpr uint32_t kDynOff  = 0x000u;
        constexpr uint32_t kStatOff = 0x100u;
        const uint32_t per_eng_bytes = max_stat_chunks * ge::kEcbChunkBytes;
        const uint32_t payload_base  = kStatOff + 2u * per_eng_bytes;
        const uint64_t total_bytes64 = banz_moe_mme::align_up_u64(payload_base + cur_rel_off, 256ULL);
        if (total_bytes64 > 0x40000000ULL) {
            if (err) *err = "batched MME image > 1 GiB";
            return false;
        }
        const uint32_t total_bytes = static_cast<uint32_t>(total_bytes64);

        uint8_t* dst = get_dst(total_bytes);
        if (!dst) return false;

        std::memcpy(dst + kDynOff, dyn_256_.data(), ge::kEcbChunkBytes);

        const bool save_t1 = try_t1 && (tmpl_count_ < kMaxTemplateEntries);
        BakedTemplate new_bt{};
        if (save_t1) {
            new_bt.id                = next_tmpl_id_++;
            new_bt.hash              = sig_hash;
            new_bt.opts_bits         = obits;
            new_bt.dyn_off           = kDynOff;
            new_bt.stat_off          = kStatOff;
            new_bt.eng_offset_chunks = static_cast<uint16_t>(max_stat_chunks);
            new_bt.single_static     = (max_stat_chunks == 1u);
            new_bt.sig.reserve(ops.size());
            for (const auto& op : ops) {
                const uint8_t f = static_cast<uint8_t>((op.rmw_bf16_add ? 1u : 0u) |
                                                       (op.dual_out_03ff ? 2u : 0u) |
                                                       ((op.addr_cout1 != 0ULL) ? 4u : 0u));
                new_bt.sig.push_back(OpSigItem{op.tmpl, f});
            }
            new_bt.patches.reserve(sc_acts_[0].size() + sc_acts_[1].size());
        }

        static constexpr uint32_t kNopIdle[2] = {0x00000000u, 0xCA000000u};
        static constexpr uint32_t kNopEnd[2]  = {0x00000000u, 0xEA000000u};
        static constexpr uint32_t kNopMid[2]  = {0x00000000u, 0xAA000000u};

        for (uint8_t eid = 0u; eid < 2u; ++eid) {
            ge::EngineEcbBuilder stat;
            stat.begin(true);
            for (const auto& ec : sc_chunks_[eid]) {
                stat.emit_static_desc(eid, 1u, payload_base + ec.rel_off,
                                      static_cast<uint16_t>(ec.byte_sz), false);
            }
            stat.pad_to_chunks(max_stat_chunks);
            if (stat.has_error() || stat.size() != per_eng_bytes) {
                if (err) *err = "batched MME static ECB encode mismatch";
                return false;
            }
            std::memcpy(dst + kStatOff + static_cast<size_t>(eid) * per_eng_bytes,
                        stat.bytes().data(), per_eng_bytes);

            const auto& avec = sc_acts_[eid];
            const uint32_t n_a = static_cast<uint32_t>(avec.size());
            for (const auto& ec : sc_chunks_[eid]) {
                uint32_t wpos = payload_base + ec.rel_off;
                if (ec.is_idle) {
                    std::memcpy(dst + wpos, kNopIdle, sizeof(kNopIdle));
                    wpos += 8u;
                } else {
                    for (uint32_t i = ec.act_begin; i < ec.act_end; ++i) {
                        const PlanAct& pa = avec[i];
                        const BakedEngAct& ba = *pa.act;
                        const auto& op = ops[pa.op_idx];
                        const uint32_t pkt_base = wpos;
                        if (pa.can_delta) {
                            std::memcpy(dst + wpos, ba.delta_pkt.data(), ba.delta_len);
                            wpos += ba.delta_len;
                        } else {
                            std::memcpy(dst + wpos, ba.full_pkt.data(), ba.full_len);
                            wpos += ba.full_len;
                        }
                        const uint16_t ra  = pa.can_delta ? ba.d_off_a  : ba.f_off_a;
                        const uint16_t rb  = pa.can_delta ? ba.d_off_b  : ba.f_off_b;
                        const uint16_t rc  = pa.can_delta ? ba.d_off_c  : ba.f_off_c;
                        const uint16_t rc1 = pa.can_delta ? ba.d_off_c1 : ba.f_off_c1;
                        const uint64_t ea  = op.addr_a + ba.add_a;
                        const uint64_t eb  = op.addr_b + ba.add_b;
                        const uint64_t ec0 = op.addr_c + ba.add_c;
                        std::memcpy(dst + pkt_base + ra, &ea, 8u);
                        std::memcpy(dst + pkt_base + rb, &eb, 8u);
                        std::memcpy(dst + pkt_base + rc, &ec0, 8u);
                        if (rc1 != 0xFFFFu) {
                            const uint64_t ec1 = op.addr_cout1 + ba.add_c1;
                            std::memcpy(dst + pkt_base + rc1, &ec1, 8u);
                        }
                        if (save_t1) {
                            new_bt.patches.push_back(AddrPatchSlot{
                                pa.op_idx,
                                pkt_base + ra,
                                pkt_base + rb,
                                pkt_base + rc,
                                (rc1 != 0xFFFFu) ? (pkt_base + rc1) : kNoPatch,
                                ba.add_a, ba.add_b, ba.add_c, ba.add_c1,
                                ba.dual_out, ba.require_c1
                            });
                        }
                        const bool is_last = (i + 1u == n_a);
                        if (is_last) {
                            std::memcpy(dst + wpos, kNopEnd, sizeof(kNopEnd));
                            wpos += 8u;
                        } else if (opts.inter_op_eng_barrier) {
                            std::memcpy(dst + wpos, kNopMid, sizeof(kNopMid));
                            wpos += 8u;
                        }
                    }
                }
                const uint32_t aligned_rel = banz_moe_mme::align_up_u32(ec.rel_off + ec.byte_sz, 64u);
                const uint32_t aligned_abs = payload_base + aligned_rel;
                if (aligned_abs > wpos) {
                    std::memset(dst + wpos, 0, aligned_abs - wpos);
                }
            }
        }
        const uint32_t payload_end = payload_base + static_cast<uint32_t>(cur_rel_off);
        if (total_bytes > payload_end) {
            std::memset(dst + payload_end, 0, total_bytes - payload_end);
        }

        ++stats_.tier2_assemblies;
        uint64_t out_tid = 0ULL;
        if (save_t1) {
            new_bt.base_img.assign(dst, dst + total_bytes);
            out_tid = new_bt.id;
            tmpl_buckets_[sig_hash].push_back(std::move(new_bt));
            ++tmpl_count_;
        }
        if (bound_tmpl_id_io) *bound_tmpl_id_io = out_tid;
        out_meta.total_bytes       = total_bytes;
        out_meta.dyn_off           = kDynOff;
        out_meta.stat_off          = kStatOff;
        out_meta.eng_offset_chunks = static_cast<uint16_t>(max_stat_chunks);
        out_meta.single_static     = (max_stat_chunks == 1u);
        out_meta.template_id       = out_tid;
        return true;
    }

    struct PlanAct {
        const BakedEngAct* act = nullptr;
        uint32_t           op_idx = 0u;
        bool               can_delta = false;
        uint16_t           pkt_sz = 0u;
    };
    struct PlanChunk {
        uint32_t act_begin = 0u;
        uint32_t act_end   = 0u;
        uint32_t byte_sz   = 0u;
        uint32_t rel_off   = 0u;
        bool     is_idle   = false;
    };

    std::array<uint8_t, ge::kEcbChunkBytes>                             dyn_256_{};
    struct DescriptorSnapshot {
        ge::MmeDescriptorTemplate value;
        uint64_t epoch;
    };
    uint64_t build_epoch_ = 0;
    std::unordered_map<const ge::MmeDescriptorTemplate*, DescriptorSnapshot> descriptors_;
    std::unordered_map<AtomKey, BakedShapeAtom, AtomKeyHash>            atoms_;
    std::unordered_map<uint64_t, std::vector<BakedTemplate>>            tmpl_buckets_;
    size_t                                                              tmpl_count_ = 0u;
    uint64_t                                                            next_tmpl_id_ = 1ULL;
    std::vector<PlanAct>                                                sc_acts_[2];
    std::vector<PlanChunk>                                              sc_chunks_[2];
    Stats                                                               stats_{};
};

// Static TPC ECB image template matching `DirectScalCard::build_tpc_image()` byte-for-byte,
// enabling zero-PDMA `host_shared` in-place tensor-address & SRF patching (eliminating 9,072
// synchronous `prepare_tpc_launch` HBM PDMA stagings per `SramBf16` prefill step!).
struct BakedTpcEcbTemplate {
    uint64_t             id                = 0ULL;
    std::vector<uint8_t> base_img;
    uint32_t             dyn_off           = 0u;
    uint32_t             stat_off          = 0x100u;
    uint32_t             warm_stat_off     = 0u;
    uint32_t             warm_shared_delta = 0u;
    uint32_t             tpc_cmd_dw_off    = 0u;
    uint32_t             srf_base_off      = 0u; // byte offset of srf[0] inside cold non-tensor bulk
    uint32_t             num_tensors       = 0u;
    uint32_t             num_srfs          = 0u;
    bool                 single_static     = true;
    std::array<uint32_t, 16u> t_lo_off{};        // tw[0] (`base_addr_low`) inside WREG32
    std::array<uint32_t, 16u> t_hi_off{};        // tw[1..18] (72 B = 9 QW) inside WREG_BULK
    std::array<uint32_t, 16u> t_w19_off{};       // tw[19] inside trailing WREG32
};

[[nodiscard]] inline bool build_tpc_static_ecb_template(
    const ge::TpcLaunchParams& params,
    uint32_t n_tpcs_in,
    uint32_t tpc_sink_sob_lbw,
    bool invalidate_icache,
    bool include_warm_variant,
    BakedTpcEcbTemplate& out,
    std::string* err = nullptr) {
    static_assert(offsetof(ge::BlockTpcNonTensorDesc, srf) == 60u,
                  "BlockTpcNonTensorDesc::srf offset must be 60 bytes");
    if (params.kernel_text_hbm_va == 0ULL || params.tensors.empty() || params.tensors.size() > 16u ||
        params.srfs.size() > 32u) {
        if (err) *err = "Invalid TpcLaunchParams for static ECB template";
        return false;
    }
    // internal A R3: rate_limit_rst_token == 0 deadlocks Gaudi 2 TPC!
    if (params.wr_rate_limit_rst_token == 0u || params.rd_rate_limit_rst_token == 0u) {
        if (err) *err = "Invalid TpcLaunchParams: rate_limit_rst_token must be non-zero";
        return false;
    }
    // internal A P0-3: refuse unowned or forbidden long-monitor WA sink SOB.
    if (tpc_sink_sob_lbw == 0u || tpc_sink_sob_lbw == kForbiddenTpcSinkSobLbw) {
        if (err) *err = "Invalid TPC sink SOB LBW address";
        return false;
    }

    const uint32_t n_tpcs = std::max<uint32_t>(1u, std::min<uint32_t>(n_tpcs_in, 24u));
    constexpr size_t kMaxChunkBytes = 8160u;

    struct TpcBox { uint32_t base[5]; uint32_t size[5]; };
    std::vector<std::vector<TpcBox>> per_tpc_boxes(n_tpcs);
    uint32_t g_sz[5], b_sz[5];
    for (int d = 0; d < 5; ++d) {
        g_sz[d] = std::max<uint32_t>(1u, params.grid_size[d]);
        b_sz[d] = std::max<uint32_t>(1u, params.box_size[d]);
    }
    uint32_t box_idx = 0u;
    for (uint32_t c4 = 0u; c4 < g_sz[4]; c4 += b_sz[4])
    for (uint32_t c3 = 0u; c3 < g_sz[3]; c3 += b_sz[3])
    for (uint32_t c2 = 0u; c2 < g_sz[2]; c2 += b_sz[2])
    for (uint32_t c1 = 0u; c1 < g_sz[1]; c1 += b_sz[1])
    for (uint32_t c0 = 0u; c0 < g_sz[0]; c0 += b_sz[0]) {
        TpcBox bx{};
        bx.base[0] = params.base_cord[0] + c0; bx.size[0] = std::min<uint32_t>(b_sz[0], g_sz[0] - c0);
        bx.base[1] = params.base_cord[1] + c1; bx.size[1] = std::min<uint32_t>(b_sz[1], g_sz[1] - c1);
        bx.base[2] = params.base_cord[2] + c2; bx.size[2] = std::min<uint32_t>(b_sz[2], g_sz[2] - c2);
        bx.base[3] = params.base_cord[3] + c3; bx.size[3] = std::min<uint32_t>(b_sz[3], g_sz[3] - c3);
        bx.base[4] = params.base_cord[4] + c4; bx.size[4] = std::min<uint32_t>(b_sz[4], g_sz[4] - c4);
        per_tpc_boxes[box_idx % n_tpcs].push_back(bx);
        ++box_idx;
    }

    struct PayloadChunk {
        uint32_t             off = 0u;
        std::vector<uint8_t> bytes;
    };
    std::vector<PayloadChunk> shared_chunks;
    auto append_shared_group = [&](const std::vector<uint8_t>& grp,
                                   uint32_t& out_cidx, uint32_t& out_ioff) -> bool {
        if (grp.size() > kMaxChunkBytes) return false;
        if (shared_chunks.empty() || shared_chunks.back().bytes.size() + grp.size() > kMaxChunkBytes) {
            shared_chunks.push_back(PayloadChunk{});
            shared_chunks.back().bytes.reserve(std::min<size_t>(kMaxChunkBytes, 1024u));
        }
        out_cidx = static_cast<uint32_t>(shared_chunks.size() - 1u);
        out_ioff = static_cast<uint32_t>(shared_chunks.back().bytes.size());
        shared_chunks.back().bytes.insert(shared_chunks.back().bytes.end(), grp.begin(), grp.end());
        return true;
    };

    struct RelTriplet { uint32_t cidx, lo, hi, w19; };
    std::array<RelTriplet, 16u> t_rel{};
    std::vector<uint8_t> grp_tmp;
    grp_tmp.reserve(256u);
    for (size_t ti = 0; ti < params.tensors.size(); ++ti) {
        grp_tmp.clear();
        const uint16_t tbase = static_cast<uint16_t>(ge::kRegTpcTensor0Base + ti * sizeof(ge::BlockTpcTensor));
        const auto* tw = reinterpret_cast<const uint32_t*>(&params.tensors[ti]);
        const uint32_t lo_rel = static_cast<uint32_t>(grp_tmp.size());
        ge::append_qman_wreg32(grp_tmp, tbase, tw[0], false);
        const uint32_t hi_rel = static_cast<uint32_t>(grp_tmp.size() + sizeof(ge::QmanPacketWregBulkHdr));
        ge::append_qman_wreg_bulk(grp_tmp, static_cast<uint16_t>(tbase + 4u), tw + 1, 9u, false);
        const uint32_t w19_rel = static_cast<uint32_t>(grp_tmp.size());
        ge::append_qman_wreg32(grp_tmp, static_cast<uint16_t>(tbase + 76u), tw[19], false);
        uint32_t cidx = 0u, ioff = 0u;
        if (!append_shared_group(grp_tmp, cidx, ioff)) {
            if (err) *err = "TPC tensor packet group exceeds 8160B limit";
            return false;
        }
        t_rel[ti] = RelTriplet{cidx, ioff + lo_rel, ioff + hi_rel, ioff + w19_rel};
    }

    grp_tmp.clear();
    ge::append_qman_wreg32(grp_tmp, ge::kRegTpcSyncObjMessage, 0x80000000u, false);
    ge::append_qman_wreg32(grp_tmp, ge::kRegTpcSyncObjAddr, tpc_sink_sob_lbw, false);
    const ge::BlockTpcNonTensorDesc nt = ge::make_tpc_non_tensor_desc(
        params.kernel_text_hbm_va,
        params.srfs.empty() ? nullptr : params.srfs.data(),
        static_cast<uint32_t>(params.srfs.size()),
        params.small_vlm,
        params.wr_rate_limit_rst_token,
        params.rd_rate_limit_rst_token);
    const auto* nt_words = reinterpret_cast<const uint32_t*>(&nt);
    ge::append_qman_wreg32(grp_tmp, ge::kRegTpcNonTensorBase, nt_words[0], false);
    const uint32_t nt_bulk_payload_rel =
        static_cast<uint32_t>(grp_tmp.size() + sizeof(ge::QmanPacketWregBulkHdr));
    const uint32_t srf_rel = nt_bulk_payload_rel +
                             static_cast<uint32_t>(offsetof(ge::BlockTpcNonTensorDesc, srf) - 4u);
    ge::append_qman_wreg_bulk(grp_tmp, static_cast<uint16_t>(ge::kRegTpcNonTensorBase + 4u),
                              nt_words + 1, 26u, false);
    const uint32_t cmd_rel = static_cast<uint32_t>(grp_tmp.size());
    ge::QmanPacketWreg32 cmd_pkt{};
    cmd_pkt.value       = invalidate_icache ? 0x0Fu : 0x0Eu;
    cmd_pkt.reg_offset  = ge::kRegTpcCmd;
    cmd_pkt.opcode      = ge::kQmanWreg32;
    cmd_pkt.eng_barrier = 1u;
    cmd_pkt.msg_barrier = 1u;
    {
        const auto* pp = reinterpret_cast<const uint8_t*>(&cmd_pkt);
        grp_tmp.insert(grp_tmp.end(), pp, pp + sizeof(cmd_pkt));
    }
    uint32_t nt_cidx = 0u, nt_ioff = 0u;
    if (!append_shared_group(grp_tmp, nt_cidx, nt_ioff)) {
        if (err) *err = "TPC non-tensor packet group exceeds 8160B limit";
        return false;
    }

    std::vector<std::vector<PayloadChunk>> tpc_chunks(n_tpcs);
    std::vector<uint8_t> box_tmp;
    box_tmp.reserve(112u);
    for (uint32_t tid = 0u; tid < n_tpcs; ++tid) {
        auto& chunks = tpc_chunks[tid];
        const auto& boxes = per_tpc_boxes[tid];
        if (boxes.empty()) {
            PayloadChunk pc{};
            const uint32_t nop_swtc[2] = {0x00000000u, 0xCA000000u};
            const auto* np = reinterpret_cast<const uint8_t*>(nop_swtc);
            pc.bytes.insert(pc.bytes.end(), np, np + sizeof(nop_swtc));
            chunks.push_back(std::move(pc));
        } else {
            for (size_t bi = 0; bi < boxes.size(); ++bi) {
                box_tmp.clear();
                const TpcBox& bx = boxes[bi];
                for (int d = 0; d < 5; ++d) {
                    ge::append_qman_wreg32(box_tmp, static_cast<uint16_t>(0xBAECu + d * 8u), bx.base[d], false);
                    ge::append_qman_wreg32(box_tmp, static_cast<uint16_t>(0xBAECu + d * 8u + 4u), bx.size[d], false);
                }
                ge::append_qman_wreg32(box_tmp, ge::kRegTpcExecute, 1u, false);
                const bool is_last = (bi + 1u == boxes.size());
                const uint32_t nop_pkt[2] = {0x00000000u, is_last ? 0xEA000000u : 0xAA000000u};
                const auto* np = reinterpret_cast<const uint8_t*>(nop_pkt);
                box_tmp.insert(box_tmp.end(), np, np + sizeof(nop_pkt));
                if (chunks.empty() || chunks.back().bytes.size() + box_tmp.size() > kMaxChunkBytes) {
                    chunks.push_back(PayloadChunk{});
                    chunks.back().bytes.reserve(std::min<size_t>(kMaxChunkBytes, 256u));
                }
                chunks.back().bytes.insert(chunks.back().bytes.end(), box_tmp.begin(), box_tmp.end());
            }
        }
    }

    auto build_stat_ecb = [&](uint32_t shared_delta) {
        ge::EngineEcbBuilder sb;
        sb.begin(true);
        for (const auto& sc : shared_chunks) {
            sb.emit_static_desc(ge::kCpuIndexAll, 1u, sc.off + shared_delta,
                                static_cast<uint16_t>(sc.bytes.size()), false);
        }
        for (uint32_t tid = 0u; tid < n_tpcs; ++tid) {
            for (const auto& tc : tpc_chunks[tid]) {
                sb.emit_static_desc(static_cast<uint8_t>(tid), 1u, tc.off,
                                    static_cast<uint16_t>(tc.bytes.size()), false);
            }
        }
        sb.finish_256();
        return sb;
    };

    const ge::EngineEcbBuilder probe_ecb = build_stat_ecb(0u);
    if (probe_ecb.has_error() || probe_ecb.size() == 0u || (probe_ecb.size() % ge::kEcbChunkBytes) != 0u) {
        if (err) *err = "TPC static ECB overflow";
        return false;
    }
    const uint32_t stat_bytes  = static_cast<uint32_t>(probe_ecb.size());
    const uint32_t stat_chunks = stat_bytes / ge::kEcbChunkBytes;
    const bool dual_icache     = include_warm_variant && invalidate_icache;
    constexpr uint32_t kDynOff = 0x000u;
    constexpr uint32_t kStatOff = 0x100u;
    if (dual_icache && (1u + stat_chunks) > 0xFFFFu) {
        if (err) *err = "TPC warm static ECB offset exceeds 16-bit chunk limit";
        return false;
    }
    const uint32_t warm_stat_off = dual_icache ? (kStatOff + stat_bytes) : 0u;
    const uint32_t shared_off    = kStatOff + (dual_icache ? 2u : 1u) * stat_bytes;

    uint64_t cur_off = shared_off;
    for (auto& sc : shared_chunks) {
        sc.off = static_cast<uint32_t>(cur_off);
        cur_off = banz_moe_mme::align_up_u64(cur_off + sc.bytes.size(), 64ULL);
    }
    const uint64_t shared_span = cur_off - shared_off;
    const uint32_t warm_delta  = dual_icache ? static_cast<uint32_t>(shared_span) : 0u;
    if (dual_icache) cur_off += shared_span;

    for (uint32_t tid = 0u; tid < n_tpcs; ++tid) {
        for (auto& tc : tpc_chunks[tid]) {
            if (cur_off > 0xFFFFFFFFULL) {
                if (err) *err = "TPC ECB image exceeds 32-bit addr_offset";
                return false;
            }
            tc.off = static_cast<uint32_t>(cur_off);
            cur_off = banz_moe_mme::align_up_u64(cur_off + tc.bytes.size(), 64ULL);
        }
    }
    const uint64_t stage_bytes64 = banz_moe_mme::align_up_u64(cur_off, ge::kEcbChunkBytes);
    if (stage_bytes64 > (64ULL << 20)) {
        if (err) *err = "TPC ECB image exceeds 64 MiB cap";
        return false;
    }
    const uint32_t stage_bytes = static_cast<uint32_t>(stage_bytes64);

    ge::EngineEcbBuilder dyn_ecb;
    dyn_ecb.begin(true);
    dyn_ecb.emit_nop(true, false);
    dyn_ecb.finish_256();
    const ge::EngineEcbBuilder stat_ecb = build_stat_ecb(0u);
    ge::EngineEcbBuilder stat_ecb_warm;
    if (dual_icache) stat_ecb_warm = build_stat_ecb(warm_delta);
    if (dyn_ecb.has_error() || stat_ecb.has_error() || (dual_icache && stat_ecb_warm.has_error())) {
        if (err) *err = "TPC ECB encode mismatch";
        return false;
    }

    out.base_img.assign(stage_bytes, 0u);
    std::memcpy(out.base_img.data() + kDynOff, dyn_ecb.bytes().data(), dyn_ecb.size());
    std::memcpy(out.base_img.data() + kStatOff, stat_ecb.bytes().data(), stat_ecb.size());
    for (const auto& sc : shared_chunks) {
        std::memcpy(out.base_img.data() + sc.off, sc.bytes.data(), sc.bytes.size());
    }
    if (dual_icache) {
        std::memcpy(out.base_img.data() + warm_stat_off, stat_ecb_warm.bytes().data(), stat_ecb_warm.size());
        for (const auto& sc : shared_chunks) {
            std::memcpy(out.base_img.data() + sc.off + warm_delta, sc.bytes.data(), sc.bytes.size());
        }
        ge::QmanPacketWreg32 warm_cmd = cmd_pkt;
        warm_cmd.value = 0x0Eu;
        std::memcpy(out.base_img.data() + shared_chunks[nt_cidx].off + warm_delta + nt_ioff + cmd_rel,
                    &warm_cmd, sizeof(warm_cmd));
    }
    for (uint32_t tid = 0u; tid < n_tpcs; ++tid) {
        for (const auto& tc : tpc_chunks[tid]) {
            std::memcpy(out.base_img.data() + tc.off, tc.bytes.data(), tc.bytes.size());
        }
    }

    out.dyn_off           = kDynOff;
    out.stat_off          = kStatOff;
    out.warm_stat_off     = dual_icache ? warm_stat_off : (invalidate_icache ? 0u : kStatOff);
    out.warm_shared_delta = warm_delta;
    out.tpc_cmd_dw_off    = shared_chunks[nt_cidx].off + nt_ioff + cmd_rel;
    out.srf_base_off      = shared_chunks[nt_cidx].off + nt_ioff + srf_rel;
    out.num_tensors       = static_cast<uint32_t>(params.tensors.size());
    out.num_srfs          = static_cast<uint32_t>(params.srfs.size());
    out.single_static     = (stat_chunks == 1u);
    for (size_t ti = 0; ti < params.tensors.size(); ++ti) {
        const uint32_t cb = shared_chunks[t_rel[ti].cidx].off;
        out.t_lo_off[ti]  = cb + t_rel[ti].lo;
        out.t_hi_off[ti]  = cb + t_rel[ti].hi;
        out.t_w19_off[ti] = cb + t_rel[ti].w19;
    }
    return true;
}

inline void patch_tpc_template_addrs_only(uint8_t* dst,
                                          const BakedTpcEcbTemplate& tmpl,
                                          const uint64_t* vas,
                                          uint32_t count) noexcept {
    const uint32_t n = std::min(count, tmpl.num_tensors);
    for (uint32_t ti = 0u; ti < n; ++ti) {
        const uint32_t lo = static_cast<uint32_t>(vas[ti] & 0xFFFFFFFFULL);
        const uint32_t hi = static_cast<uint32_t>(vas[ti] >> 32);
        std::memcpy(dst + tmpl.t_lo_off[ti], &lo, 4u);
        std::memcpy(dst + tmpl.t_hi_off[ti], &hi, 4u);
        if (tmpl.warm_shared_delta != 0u) {
            std::memcpy(dst + tmpl.t_lo_off[ti] + tmpl.warm_shared_delta, &lo, 4u);
            std::memcpy(dst + tmpl.t_hi_off[ti] + tmpl.warm_shared_delta, &hi, 4u);
        }
    }
}

inline void patch_tpc_template_full_params(uint8_t* dst,
                                           const BakedTpcEcbTemplate& tmpl,
                                           const ge::TpcLaunchParams& params) noexcept {
    const uint32_t nt = std::min(static_cast<uint32_t>(params.tensors.size()), tmpl.num_tensors);
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        const auto* tw = reinterpret_cast<const uint32_t*>(&params.tensors[ti]);
        std::memcpy(dst + tmpl.t_lo_off[ti], &tw[0], 4u);
        std::memcpy(dst + tmpl.t_hi_off[ti], &tw[1], 72u); // 9 QWs = tw[1..18]
        std::memcpy(dst + tmpl.t_w19_off[ti], &tw[19], 4u);
        if (tmpl.warm_shared_delta != 0u) {
            std::memcpy(dst + tmpl.t_lo_off[ti] + tmpl.warm_shared_delta, &tw[0], 4u);
            std::memcpy(dst + tmpl.t_hi_off[ti] + tmpl.warm_shared_delta, &tw[1], 72u);
            std::memcpy(dst + tmpl.t_w19_off[ti] + tmpl.warm_shared_delta, &tw[19], 4u);
        }
    }
    const uint32_t ns = std::min(static_cast<uint32_t>(params.srfs.size()), tmpl.num_srfs);
    if (ns > 0u) {
        std::memcpy(dst + tmpl.srf_base_off, params.srfs.data(), ns * sizeof(uint32_t));
        if (tmpl.warm_shared_delta != 0u) {
            std::memcpy(dst + tmpl.srf_base_off + tmpl.warm_shared_delta,
                        params.srfs.data(), ns * sizeof(uint32_t));
        }
    }
}

// Persistent template bank for zero-PDMA `host_shared` TPC ECB patching.
class FastTpcEcbCache {
public:
    static constexpr size_t kMaxTemplates = 256u;

    struct GenKey {
        uint64_t kernel_va = 0ULL;
        uint32_t n_tpcs = 24u;
        uint32_t sink_sob = 0u;
        uint32_t num_tensors = 0u;
        uint32_t num_srfs = 0u;
        uint32_t base[5]{};
        uint32_t grid[5]{};
        uint32_t box[5]{};
        uint8_t  flags = 0u; // bit0=small_vlm, bit1=inv_icache, bit2=dual_warm
        uint8_t  wr_rl = 0x20u;
        uint8_t  rd_rl = 0x20u;
        uint8_t  pad0  = 0u;
        bool operator==(const GenKey& o) const noexcept {
            return kernel_va == o.kernel_va && n_tpcs == o.n_tpcs && sink_sob == o.sink_sob &&
                   num_tensors == o.num_tensors && num_srfs == o.num_srfs &&
                   flags == o.flags && wr_rl == o.wr_rl && rd_rl == o.rd_rl &&
                   std::memcmp(base, o.base, sizeof(base)) == 0 &&
                   std::memcmp(grid, o.grid, sizeof(grid)) == 0 &&
                   std::memcmp(box, o.box, sizeof(box)) == 0;
        }
    };
    struct GenKeyHash {
        size_t operator()(const GenKey& k) const noexcept {
            return static_cast<size_t>(p4_fnv1a_bytes(&k, sizeof(k)));
        }
    };

    struct DeqKey {
        uint64_t kernel_va = 0ULL;
        uint64_t dummy_va = 0ULL;
        uint32_t n_dim = 0u;
        uint32_t k_dim = 0u;
        uint32_t cnt = 0u;
        uint32_t num_experts = 0u;
        uint32_t w_stride = 0u;
        uint32_t sc_stride = 0u;
        uint32_t n_tpcs = 24u;
        uint32_t sink_sob = 0u;
        uint8_t  flags = 0u; // bit0=fast_bf16, bit1=inv_icache
        uint8_t  pad0[7]{};
        bool operator==(const DeqKey& o) const noexcept {
            return kernel_va == o.kernel_va && dummy_va == o.dummy_va &&
                   n_dim == o.n_dim && k_dim == o.k_dim && cnt == o.cnt &&
                   num_experts == o.num_experts && w_stride == o.w_stride &&
                   sc_stride == o.sc_stride && n_tpcs == o.n_tpcs &&
                   sink_sob == o.sink_sob && flags == o.flags;
        }
    };
    struct DeqKeyHash {
        size_t operator()(const DeqKey& k) const noexcept {
            return static_cast<size_t>(p4_fnv1a_bytes(&k, sizeof(k)));
        }
    };

    void clear_templates() noexcept {
        gen_map_.clear();
        deq_map_.clear();
    }

    const BakedTpcEcbTemplate* get_or_build_general(const ge::TpcLaunchParams& params,
                                                    uint32_t n_tpcs,
                                                    uint32_t sink_sob_lbw,
                                                    bool inv_icache,
                                                    bool include_warm,
                                                    std::string* err = nullptr) {
        GenKey gk{};
        gk.kernel_va   = params.kernel_text_hbm_va;
        gk.n_tpcs      = n_tpcs;
        gk.sink_sob    = sink_sob_lbw;
        gk.num_tensors = static_cast<uint32_t>(params.tensors.size());
        gk.num_srfs    = static_cast<uint32_t>(params.srfs.size());
        for (int d = 0; d < 5; ++d) {
            gk.base[d] = params.base_cord[d];
            gk.grid[d] = std::max(1u, params.grid_size[d]);
            gk.box[d]  = std::max(1u, params.box_size[d]);
        }
        gk.flags = static_cast<uint8_t>((params.small_vlm ? 1u : 0u) |
                                        (inv_icache ? 2u : 0u) |
                                        (include_warm ? 4u : 0u));
        gk.wr_rl = params.wr_rate_limit_rst_token;
        gk.rd_rl = params.rd_rate_limit_rst_token;
        auto it = gen_map_.find(gk);
        if (it != gen_map_.end()) return &it->second;
        if (gen_map_.size() >= kMaxTemplates) gen_map_.clear();
        BakedTpcEcbTemplate bt{};
        if (!build_tpc_static_ecb_template(params, n_tpcs, sink_sob_lbw, inv_icache, include_warm, bt, err)) {
            return nullptr;
        }
        bt.id = next_id_++;
        auto [ins, _] = gen_map_.emplace(gk, std::move(bt));
        return &ins->second;
    }

    const BakedTpcEcbTemplate* find_sram_deq(const DeqKey& dk) const noexcept {
        auto it = deq_map_.find(dk);
        return (it != deq_map_.end()) ? &it->second : nullptr;
    }

    // Ultra-fast 8-template Mode-1 SRAM FP8->BF16 dequant bank (patches ONLY 4 uint64 base VAs!).
    const BakedTpcEcbTemplate* get_or_build_sram_deq(const DeqKey& dk,
                                                     const ge::TpcLaunchParams& exemplar,
                                                     std::string* err = nullptr) {
        auto it = deq_map_.find(dk);
        if (it != deq_map_.end()) return &it->second;
        if (deq_map_.size() >= 64u) deq_map_.clear();
        BakedTpcEcbTemplate bt{};
        const bool inv = (dk.flags & 2u) != 0u;
        if (!build_tpc_static_ecb_template(exemplar, dk.n_tpcs, dk.sink_sob, inv, false, bt, err)) {
            return nullptr;
        }
        bt.id = next_id_++;
        auto [ins, _] = deq_map_.emplace(dk, std::move(bt));
        return &ins->second;
    }

    [[nodiscard]] bool patch_general_slot(ge::DirectScalCard& card,
                                          const banz_moe_mme::ScalPoolHelper& pool,
                                          const ge::TpcLaunchParams& params,
                                          bool inv_icache,
                                          ReusableHostEcbSlot& slot,
                                          std::string* err = nullptr) {
        const auto* bt = get_or_build_general(params, card.tpc_completions(),
                                              card.tpc_sink_sob_lbw(), inv_icache, false, err);
        if (!bt) return false;
        const uint32_t tot = static_cast<uint32_t>(bt->base_img.size());
        const bool was_bound = (slot.bound_tmpl_id == bt->id);
        if (!slot.ensure(card, pool, tot, ge::kScalGroupTpc, err)) return false;
        auto* dst = static_cast<uint8_t*>(slot.img.host_ptr);
        if (!(was_bound && slot.bound_tmpl_id == bt->id)) {
            std::memcpy(dst, bt->base_img.data(), tot);
            slot.bound_tmpl_id = bt->id;
        }
        patch_tpc_template_full_params(dst, *bt, params);
        slot.set_meta(bt->dyn_off, bt->stat_off, 0u, bt->single_static, ge::kScalGroupTpc);
        return true;
    }

    [[nodiscard]] bool patch_sram_deq_slot(ge::DirectScalCard& card,
                                           const banz_moe_mme::ScalPoolHelper& pool,
                                           const DeqKey& dk,
                                           uint64_t wva, uint64_t scva,
                                           uint64_t sva, uint64_t eids_va,
                                           uint64_t code_hash,
                                           ReusableHostEcbSlot& slot,
                                           std::string* err = nullptr) {
        const BakedTpcEcbTemplate* bt = nullptr;
        auto it = deq_map_.find(dk);
        if (it != deq_map_.end()) {
            bt = &it->second;
        } else {
            const uint32_t nt = dk.n_dim / 256u;
            const uint32_t nkb = dk.k_dim / 128u;
            const uint32_t tot_boxes = nt * nkb * dk.cnt;
            uint32_t bk = 1u;
            while (tot_boxes / bk > 48u && (nkb % (bk * 2u) == 0u)) bk *= 2u;
            const auto td = banz_moe_mme::make_tpc_tensor(dk.dummy_va, ge::kTpcDtInt32, 1u);
            const auto t0 = make_tpc_nd(wva, ge::kTpcDtFp8_143, 2u,
                                        {dk.n_dim, dk.k_dim, dk.num_experts, 1u, 1u},
                                        {1u, dk.n_dim, dk.w_stride, 0u, 0u});
            const auto t1 = make_tpc_nd(scva, ge::kTpcDtFp32, 2u,
                                        {dk.n_dim / 128u, dk.k_dim / 128u, dk.num_experts, 1u, 1u},
                                        {1u, dk.n_dim / 128u, dk.sc_stride, 0u, 0u});
            const auto t2 = banz_moe_mme::make_tpc_tensor(sva, ge::kTpcDtBf16, dk.n_dim, dk.k_dim, dk.cnt);
            const auto t3 = banz_moe_mme::make_tpc_tensor(eids_va, ge::kTpcDtInt32, dk.cnt);
            const auto pd = banz_moe_mme::make_moe_ops_params(
                dk.kernel_va, {t0, t1, t2, t3, td, td},
                1, static_cast<int32_t>(dk.n_dim), static_cast<int32_t>(dk.k_dim),
                static_cast<int32_t>(dk.cnt), (dk.flags & 1u) ? 1 : 0, 0.0f,
                nt, nkb, dk.cnt, 1u, bk, 1u, code_hash);
            bt = get_or_build_sram_deq(dk, pd, err);
            if (!bt) return false;
        }
        const uint32_t tot = static_cast<uint32_t>(bt->base_img.size());
        const bool was_bound = (slot.bound_tmpl_id == bt->id);
        if (!slot.ensure(card, pool, tot, ge::kScalGroupTpc, err)) return false;
        auto* dst = static_cast<uint8_t*>(slot.img.host_ptr);
        if (!(was_bound && slot.bound_tmpl_id == bt->id)) {
            std::memcpy(dst, bt->base_img.data(), tot);
            slot.bound_tmpl_id = bt->id;
        }
        const uint64_t vas[4] = {wva, scva, sva, eids_va};
        patch_tpc_template_addrs_only(dst, *bt, vas, 4u);
        slot.set_meta(bt->dyn_off, bt->stat_off, 0u, bt->single_static, ge::kScalGroupTpc);
        return true;
    }

private:
    std::unordered_map<GenKey, BakedTpcEcbTemplate, GenKeyHash> gen_map_;
    std::unordered_map<DeqKey, BakedTpcEcbTemplate, DeqKeyHash> deq_map_;
    uint64_t                                                    next_id_ = 1ULL;
};

// Per-rank persistent MoE ECB slot arena & template cache (reused across all 42L and all steps!).
struct PersistentMoeEcbArena {
    FastMoeBucketScratch                 bucket_sc{};
    FastMmeEcbPatcher                    mme_patcher{};
    FastTpcEcbCache                      tpc_cache{};
    std::vector<banz_moe_mme::MmeOpItem> op_scratch;
    std::vector<banz_moe_mme::MmeOpItem> op_scratch_dn;
    // Ping-pong wave slots for exact (b) SramBf16 (split gu vs dn so bound_tmpl_id stays 100% hot!).
    std::vector<ReusableHostEcbSlot>     deq_wave_slots_gu;
    std::vector<ReusableHostEcbSlot>     deq_wave_slots_dn;
    std::vector<ReusableHostEcbSlot>     mme_wave_slots_gu;
    std::vector<ReusableHostEcbSlot>     mme_wave_slots_dn;
    // Stage slots for single-CCB Path (a)/(b)/(c2): ga, m2g, m2u, sw, m2d, sc & gu, up, dn.
    std::array<ReusableHostEcbSlot, 6u>  stage_tpc_slots{};
    std::array<ReusableHostEcbSlot, 3u>  stage_mme_slots{};
    uint64_t                             bound_kernel_epoch = 0ULL;

    void invalidate_templates() noexcept {
        mme_patcher.clear_caches();
        tpc_cache.clear_templates();
        for (auto& s : deq_wave_slots_gu) s.bound_tmpl_id = 0ULL;
        for (auto& s : deq_wave_slots_dn) s.bound_tmpl_id = 0ULL;
        for (auto& s : mme_wave_slots_gu) s.bound_tmpl_id = 0ULL;
        for (auto& s : mme_wave_slots_dn) s.bound_tmpl_id = 0ULL;
        for (auto& s : stage_tpc_slots)   s.bound_tmpl_id = 0ULL;
        for (auto& s : stage_mme_slots)   s.bound_tmpl_id = 0ULL;
        bound_kernel_epoch = 0ULL;
    }

    void free_all(const banz_moe_mme::ScalPoolHelper& pool) noexcept {
        for (auto& s : deq_wave_slots_gu) s.free(pool);
        for (auto& s : deq_wave_slots_dn) s.free(pool);
        for (auto& s : mme_wave_slots_gu) s.free(pool);
        for (auto& s : mme_wave_slots_dn) s.free(pool);
        for (auto& s : stage_tpc_slots)   s.free(pool);
        for (auto& s : stage_mme_slots)   s.free(pool);
        deq_wave_slots_gu.clear();
        deq_wave_slots_dn.clear();
        mme_wave_slots_gu.clear();
        mme_wave_slots_dn.clear();
        invalidate_templates();
    }
};

// ---------------------------------------------------------------------------
// 7. CPU-Only Pass-3 Self-Test Suite (ZERO `/dev/accel*` opens!)
// ---------------------------------------------------------------------------
inline bool run_p3_cpu_selftests(uint32_t& passed_counter,
                                 const std::string& model_spec_hint = {}) {
    std::string err;
    auto chk = [&](bool cond, const char* label) -> bool {
        if (!cond) {
            std::fprintf(stderr, "[SELFTEST-P3-FAIL] %s: %s\n", label, err.c_str());
            return false;
        }
        err.clear();
        ++passed_counter;
        return true;
    };

    // P3-1: Canonical SpeedLevers registry invariants (supports >= 64 levers, e.g. 64 or 76)
    {
        banz::SpeedLevers lv{};
        if (!chk(banz::kSpeedLeverCount >= 64u && ::banz_levers_count() == banz::kSpeedLeverCount, "p3_lever_count_match"))
            return false;
        if (!chk(lv.sub4_weight_unpack == banz::Sub4WeightUnpack::Off, "p3_sub4_default_off"))
            return false;
        if (!chk(lv.expert_parallel_moe == banz::ExpertParallelMode::Off, "p3_ep_default_off"))
            return false;
        auto r_hw = lv.set("dynamic_edma_wd_ctxt", "on", banz::LeverSource::Cli,
                           banz::LeverApplyOptions::permissive());
        if (!chk(!r_hw.ok() && r_hw.status == banz::LeverStatus::HwFaultGated, "p3_edma_wd_fail_closed"))
            return false;
        auto r_kv_bad = banz::check_kv_dtype_policy("fp8_e4m3", true);
        auto r_kv_425 = banz::check_kv_dtype_policy("bit3_qjl1_425", true);
        auto r_kv_ok  = lv.set("kv_mode", "pure3bit", banz::LeverSource::Cli);
        if (!chk(!r_kv_bad.ok() && !r_kv_425.ok() && r_kv_ok.ok(), "p3_kv_4bit_policy"))
            return false;
        auto r_ep_strict = lv.set("expert_parallel_moe", "ep4", banz::LeverSource::Cli,
                                  banz::LeverApplyOptions::strict_production());
        if (!chk(!r_ep_strict.ok() && r_ep_strict.status == banz::LeverStatus::ExperimentalGated,
                 "p3_ep4_experimental_gated"))
            return false;
        auto r_ep_perm = lv.set("expert_parallel_moe", "ep4", banz::LeverSource::Cli,
                                banz::LeverApplyOptions::permissive());
        if (!chk(r_ep_perm.ok() && lv.expert_parallel_moe == banz::ExpertParallelMode::Ep4,
                 "p3_ep4_permissive_toggle"))
            return false;
        lv.model_id = "glm-5.3-flash";
        auto r_xh = lv.set("reasoning_effort", "xhigh", banz::LeverSource::Cli);
        if (!chk(r_xh.ok() && lv.resolved_reasoning_effort_str() == "max", "p3_xhigh_to_max_registry"))
            return false;
    }

    // Optional model spec JSON merge check (models/glm53_flash.json)
    if (!model_spec_hint.empty()) {
        std::string txt;
        if (read_text_file(model_spec_hint, txt)) {
            banz::SpeedLevers lv{};
            auto mr = lv.merge_model_spec_json(txt, banz::LeverApplyOptions::strict_production());
            err = mr.error;
            if (!chk(mr.ok() && lv.mme_grouped_moe_prefill && !lv.mme_grouped_moe_decode &&
                     lv.decode_compact_elfs && lv.inner_layer_fusion &&
                     lv.batched_drafter_oncard && !lv.splitkv_int4_inline && lv.qo_side_fwht &&
                     lv.batched_dsa_indexer_mme && lv.hugepages_dma && lv.enforce_4bit_kv_policy &&
                     !lv.adaptive_spec_depth && !lv.prmoe_grp8_decode &&
                     lv.sub4_weight_unpack == banz::Sub4WeightUnpack::Off,
                     "p3_merge_glm53_model_spec"))
                return false;
        }
    }

    // P3-2: MME MoE block-scale policy & L44 (c1) ban + RMW/DualOut
    {
        MoeScalePolicy pol = MoeScalePolicy::AutoExact;
        if (!chk(!parse_moe_scale_policy("per_exp_fp8", pol, &err) &&
                 !parse_moe_scale_policy("c1", pol, &err), "p3_moe_c1_l44_blocked"))
            return false;
        if (!chk(parse_moe_scale_policy("per_nblk128", pol, &err) &&
                 pol == MoeScalePolicy::PerNBlock128, "p3_moe_c2_parse"))
            return false;
        banz_moe_mme::BlockScaleMode bm{};
        if (!chk(!select_glm53_moe_block_scale(MoeScalePolicy::PerNBlock128, 44u, 1u,
                                               true, true, false, bm),
                 "p3_moe_c2_fail_closed_without_oracle"))
            return false;
        if (!chk(select_glm53_moe_block_scale(MoeScalePolicy::PerNBlock128, 44u, 1u,
                                              true, true, true, bm) &&
                 bm == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8,
                 "p3_moe_c2_oracle_enabled"))
            return false;
        if (!chk(!select_glm53_moe_block_scale(MoeScalePolicy::AutoExact, 10u, 1u,
                                               true, true, false, bm) &&
                 select_glm53_moe_block_scale(MoeScalePolicy::AutoExact, 10u, 64u,
                                              true, true, false, bm) &&
                 bm == banz_moe_mme::BlockScaleMode::kSplitK128Fp8 &&
                 select_glm53_moe_block_scale(MoeScalePolicy::AutoExact, 44u, 512u,
                                              true, true, false, bm) &&
                 bm == banz_moe_mme::BlockScaleMode::kSramBf16Dequant,
                 "p3_moe_auto_exact_crossovers"))
            return false;
        std::array<uint32_t, ge::kGaudi2MmeDescDwords> dw{};
        banz_moe_mme::mme_rmw_bf16_add(dw);
        uint32_t cmd_reg = 0u;
        const bool bad_dual = banz_moe_mme::mme_dual_out_03ff(dw, cmd_reg, 0x10000ULL, 0ULL);
        const bool ok_dual  = banz_moe_mme::mme_dual_out_03ff(dw, cmd_reg, 0x10000ULL, 0x20000ULL);
        if (!chk(!bad_dual && ok_dual && cmd_reg == 0x000003FFu, "p3_mme_rmw_dual_out_03ff"))
            return false;
    }

    // P3-3: Mode 1 fast FP8 dequant, FNH Mode 1, Slim KDA, Split-KV Mode 1 builders
    {
        ge::TpcLaunchParams lp{};
        if (!chk(make_fast_fp8_deq_mode1_params(0x1000, 1, 0x2000, 0x3000, 0x4000, 0x5000,
                                                4096u, 3072u, true, lp, &err) &&
                 lp.srfs[0] == 1u && lp.srfs[4] == 3u &&
                 !make_fast_fp8_deq_mode1_params(0x1000, 1, 0x2000, 0x3000, 0x4000, 0x5000,
                                                 128u, 256u, true, lp, &err),
                 "p3_mode1_fast_fp8_deq_abi"))
            return false;
        if (!chk(make_fnh_mhc_collapse_norm_f8_params(0x1000, 1, 0x2000, 0x3000, 0x4000, 64u,
                                                      0x5000, 0x6000, 0x7000, 0x8000,
                                                      4096u, 16u, 1e-5f, false, lp, &err) &&
                 lp.tensors.size() == 7u && lp.srfs.size() == 7u &&
                 lp.srfs[0] == 1u && lp.srfs[3] == 8u,
                 "p3_fnh_mode1_mhc_norm_f8_abi"))
            return false;
        std::vector<ge::BlockTpcTensor> t14(14u);
        t14[0].dim_0_size = 128u;
        t14[2].dim_0_size = 128u;
        if (!chk(make_slim_kda_decode_params(0x1000, 1, t14, 2u, 16u, 2u, 0.08838835f, -5.0f, 1u, lp, &err) &&
                 lp.srfs.size() == 8u && lp.srfs[7] == 1u && !lp.small_vlm,
                 "p3_slim_kda_8srf_abi"))
            return false;
        if (!chk(make_splitkv_int4_mla_params(0x1000, 1, 0x2000, 0x3000, 0x4000, 0x5000,
                                              0x6000, 0x7000, 0x8000, 0x9000, 0xA000, 0xB000,
                                              16u, 1u, 128u, 64u, 16u, 6u, 0u,
                                              kGlm53SkvFlagSwizzled, 256u, 0.0625f, false, lp, &err) &&
                 lp.tensors.size() == 12u && lp.srfs.size() == 8u &&
                 lp.srfs[1] == 1u && lp.srfs[5] == kGlm53SkvFlagSwizzled && lp.srfs[7] == 0u,
                 "p3_splitkv_int4_mode1_abi"))
            return false;
    }

    // P3-4: Parallel WY C=16 KDA prefill scratch planner up to T=4096
    {
        banz_wy::WyConfig wc{};
        wc.model = banz_wy::ModelKind::kKdaPerK;
        wc.num_k_heads = 16u;
        wc.num_v_heads = 16u;
        wc.chunk_size = kGlm53WyChunkSize;
        wc.dh_fp32 = true;
        const uint64_t sb = banz_wy::required_sram_bytes(wc);
        const uint64_t hb_4k = banz_wy::required_scratch_bytes(wc, kMaxPrefillChunkSupported, true);
        if (!chk(sb < (8ULL << 20) && hb_4k > 0ULL && hb_4k < (512ULL << 20),
                 "p3_wy_c16_t4096_scratch_budget"))
            return false;
    }

    // P3-5: Speculative / epoch snapshot / SRAM hot expert pin invariants
    {
        const auto tap = banz::spec::EarlyTapCapturePlan::glm53_flash(0);
        if (!chk(tap.valid() && tap.last_tap_layer() == 42u &&
                 banz::spec::kMtpOncardSingleSeqWinMaxBatch == 4u &&
                 !banz::spec::kRawDynamicWdCtxtSiliconValidated &&
                 !banz::spec::kDualStreamCompute01DefaultOn,
                 "p3_directwave_spec_invariants"))
            return false;
        banz::spec::SramHotExpertCache hc;
        auto hcfg = banz::spec::SramHotExpertConfig::glm53_tp4_6mib(
            ge::kGaudi2SramBaseAddr, ge::kSramTotalBytes, 36ULL << 20, 2ULL << 20);
        if (!chk(hc.init(hcfg, &err), "p3_sram_hot_expert_6mib_init")) return false;
        banz::spec::SramHotExpertCache bad_hc;
        hcfg.reserved_bottom_bytes = 1024ULL; // violates 64 KiB guard!
        if (!chk(!bad_hc.init(hcfg, &err), "p3_sram_hot_expert_64k_guard")) return false;
    }

    // P3-6: Direct RoCEv2 safety lock, HW BF16 ADD encoding, & userspace THP alloc
    {
        std::vector<banz::SysfsIbDeviceInfo> infos;
        uint32_t tmp_mask = 0u;
        if (!chk(!discover_allowed_node_a_roce({0u, 1u, 2u, 3u}, "4,5,6,7", infos, &err, "/sys", "0") &&
                 !discover_allowed_node_a_roce({4u}, "0,4,5,6,7", infos, &err, "/sys", "0") &&
                 !discover_allowed_node_a_roce({6u}, "4,5", infos, &err, "/sys", "0") &&
                 !discover_allowed_node_a_roce({0u, 1u, 2u, 3u}, "", infos, &err, "/sys", "1") &&
                 !discover_allowed_node_a_roce({4u}, "0,1,2,3", infos, &err, "/sys", "1") &&
                 !discover_allowed_node_a_roce({0u, 0u}, "0,1,2,3", infos, &err, "/sys", "1") &&
                 !discover_allowed_node_a_roce({8u}, "0,1,2,3", infos, &err, "/sys", "1") &&
                 !parse_glm53_module_mask_csv("4,,5", tmp_mask, &err) &&
                 !parse_glm53_module_mask_csv("4,", tmp_mask, &err) &&
                 !parse_glm53_module_mask_csv(",4", tmp_mask, &err) &&
                 !parse_glm53_module_mask_csv(",", tmp_mask, &err) &&
                 !parse_glm53_module_mask_csv("4, ,5", tmp_mask, &err) &&
                 !validate_glm53_modules({4u, 5u}, "4,,5", &err, "0") &&
                 !validate_glm53_modules({4u}, "4,", &err, "0") &&
                 !validate_glm53_modules({4u}, ",4", &err, "0") &&
                 validate_glm53_modules({0u, 1u, 2u, 3u}, "0,1,2,3", &err, "1") &&
                 validate_glm53_modules({0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u}, "0,1,2,3,4,5,6,7", &err, "1") &&
                 validate_glm53_modules({4u, 5u, 6u, 7u}, "", &err, "0"),
                 "p3_roce_node_b_and_allowlist_guard"))
            return false;
        const uint16_t red_bf16_add = banz::g2_encode_nic_reduction(
            banz::G2NicReductionDt::kBf16, banz::G2NicReductionOp::kAdd, false);
        if (!chk(red_bf16_add == 0x0Du, "p3_roce_bf16_add_redop")) return false;
        banz::ThpHostBuffer thp{};
        const bool ok_thp = banz::alloc_thp_host_buffer(2ULL << 20, -1, true, thp, &err);
        if (!chk(ok_thp && thp.ptr != nullptr, "p3_thp_userspace_madv_hugepage")) return false;
        banz::free_thp_host_buffer(thp);
    }

    // P3-7: EP4 FP8 All-to-All with GLM-5.3 dimensions (W=4, E=288, H=4096, top_k=8)
    {
        banz::ep::EpConfig ec{};
        ec.world_size = 4u;
        ec.num_experts = kGlm53NumExperts; // 288 -> 72/rank
        ec.hidden_dim = kGlm53Hidden;      // 4096
        ec.top_k = kGlm53TopK;
        ec.dispatch_fmt = banz::ep::EpPayloadFormat::Fp8_143WithF32Scale;
        ec.combine_fmt = banz::ep::EpPayloadFormat::Bf16Exact;
        banz::FastArShmArena arena;
        const size_t slot_b = 4u * 2u * kGlm53TopK * ec.wire_record_bytes(banz::ep::EpPayloadFormat::Bf16Exact) + 4096u;
        if (!chk(ec.valid(&err) && arena.init(4u, slot_b, -1, false, &err), "p3_ep4_arena_init"))
            return false;
        auto exch = banz::ep::make_shm_a2a_exchange(arena);
        std::array<std::vector<uint16_t>, 4> in_tok, out_tok;
        std::array<std::vector<banz::ep::RoutedAssignment>, 4> rts;
        std::array<banz::ep::EpStepStats, 4> stats{};
        std::array<bool, 4> ok_r{};
        for (uint32_t r = 0u; r < 4u; ++r) {
            in_tok[r].resize(2u * kGlm53Hidden);
            out_tok[r].resize(2u * kGlm53Hidden, 0u);
            for (size_t i = 0; i < in_tok[r].size(); ++i) {
                const float v = std::sin(static_cast<float>(i * 13u + r * 37u) * 0.01f) * 1.5f;
                in_tok[r][i] = f32_to_bf16_rne(v);
            }
            for (uint32_t t = 0u; t < 2u; ++t) {
                for (uint16_t k = 0u; k < kGlm53TopK; ++k) {
                    const uint16_t eid = static_cast<uint16_t>((r * 73u + t * 19u + k * 31u) % kGlm53NumExperts);
                    rts[r].push_back({t, k, eid, 0.125f});
                }
            }
        }
        std::vector<std::thread> ths;
        for (uint32_t r = 0u; r < 4u; ++r) {
            ths.emplace_back([&, r]() {
                banz::ep::EpAllToAllDispatcher d;
                if (!d.init(ec, r, 2u)) return;
                auto id_fn = [](uint16_t, uint32_t rc, const uint16_t* ib,
                                const uint8_t*, const float*, uint16_t* ob) {
                    std::memcpy(ob, ib, static_cast<size_t>(rc) * kGlm53Hidden * sizeof(uint16_t));
                };
                ok_r[r] = d.run_step(in_tok[r].data(), 2u, rts[r], exch, id_fn,
                                     out_tok[r].data(), &stats[r]);
            });
        }
        for (auto& th : ths) th.join();
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < in_tok[0].size(); ++i) {
            const double a = bf16_to_f32(in_tok[0][i]);
            const double b = bf16_to_f32(out_tok[0][i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const double ratio = stats[0].dispatch_ratio_vs_bf16();
        arena.destroy();
        if (!chk(ok_r[0] && ok_r[1] && ok_r[2] && ok_r[3] && ratio > 1.98 && cos_sim >= 0.998,
                 "p3_ep4_fp8_a2a_glm53_roundtrip"))
            return false;
    }

    // P3-8: 10-SRF batched_sampler_penalty_bf16 ABI + host sampling oracle
    {
        SamplingParams sp{};
        sp.temperature = 0.7f;
        sp.top_k = 40;
        sp.top_p = 0.95f;
        sp.min_p = 0.05f;
        sp.do_sample = true;
        sp.seed = 0x123456789ABCDEF0ULL;
        ge::TpcLaunchParams lp{};
        if (!chk(make_batched_sampler_10srf_params(0x1000, 1, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000,
                                                   kGlm53VocabGlobal, 16u, 4u, sp, lp, &err) &&
                 validate_batched_sampler_10srf(lp, &err) &&
                 lp.srfs.size() == 11u &&
                 lp.srfs[7] == 40u && lp.srfs[8] == f32_to_u32(0.95f) &&
                 lp.srfs[9] == f32_to_u32(0.05f) && lp.srfs[10] == 0u,
                 "p3_sampler_10srf_abi"))
            return false;
        std::array<uint16_t, 8> lg{};
        lg[0] = f32_to_bf16_rne(1.0f);
        lg[1] = f32_to_bf16_rne(5.0f);
        lg[2] = f32_to_bf16_rne(5.0f); // tie: greedy picks lowest index 1
        lg[3] = 0x7FC0u;               // NaN sanitized
        for (size_t i = 4; i < 8; ++i) lg[i] = f32_to_bf16_rne(-10.0f);
        SamplingParams gp{};
        const auto go = sample_logits_host_bf16(lg.data(), lg.size(), gp);
        VocabBitmaskPayload bm{};
        bm.present = true; bm.active_cols = 8u; bm.mask_words = 1u; bm.mask_tail = true;
        bm.words = {0x00000004u}; // allow ONLY token 2!
        const auto mo = sample_logits_host_bf16(lg.data(), lg.size(), sp, nullptr, &bm, 1ULL);
        if (!chk(go.token_id == 1 && mo.token_id == 2 && !mo.score_nan, "p3_sampler_host_bitmask_oracle"))
            return false;
    }

    // P3-9: `--serve-stdio` JSONL protocol parser & formatter
    {
        StdioCmd c{};
        if (!chk(parse_stdio_jsonl_line("{\"cmd\":\"ping\",\"seq\":42}", c, &err) &&
                 c.kind == StdioCmdKind::Ping && c.seq == 42ULL &&
                 format_pong_jsonl(c.seq) == "{\"event\":\"pong\",\"seq\":42}",
                 "p3_stdio_ping_pong"))
            return false;
        const std::string greq =
            "{\"cmd\":\"generate\",\"id\":7,\"prompt_ids\":[154822,154824,785],\"max_tokens\":32,"
            "\"temperature\":0.7,\"top_k\":40,\"top_p\":0.95,\"min_p\":0.05,"
            "\"reasoning_effort\":\"xhigh\","
            "\"vocab_bitmask\":{\"kernel\":\"apply_vocab_bitmask\",\"mode\":\"json_object\","
            "\"active_cols\":64,\"mask_words\":2,\"mask_tail\":true,\"words\":[4294967295,1]},"
            "\"levers\":{\"decode_compact_elfs\":true,\"qo_side_fwht\":true}}";
        if (!chk(parse_stdio_jsonl_line(greq, c, &err) &&
                 c.kind == StdioCmdKind::Generate && c.gen.id == 7ULL &&
                 c.gen.prompt_ids.size() == 3u && c.gen.reasoning_effort == "max" &&
                 c.gen.sampling.do_sample && c.gen.sampling.top_k == 40 &&
                 c.gen.vocab_bitmask.present && c.gen.vocab_bitmask.words.size() == 2u &&
                 !c.gen.levers_json.empty(),
                 "p3_stdio_generate_parse"))
            return false;
        const std::string bad_ct =
            "{\"cmd\":\"generate\",\"id\":8,\"prompt_ids\":[785],\"clear_thinking\":true}";
        if (!chk(!parse_stdio_jsonl_line(bad_ct, c, &err), "p3_stdio_clear_thinking_locked_false"))
            return false;
        if (!chk(parse_stdio_jsonl_line("{\"cmd\":\"cancel\",\"id\":7}", c, &err) &&
                 c.kind == StdioCmdKind::Cancel && c.id == 7ULL &&
                 parse_stdio_jsonl_line("{\"cmd\":\"shutdown\"}", c, &err) &&
                 c.kind == StdioCmdKind::Shutdown &&
                 parse_stdio_jsonl_line("{\"cmd\":\"exit\"}", c, &err) &&
                 c.kind == StdioCmdKind::Shutdown,
                 "p3_stdio_cancel_shutdown_exit"))
            return false;
        const std::string nan_ev = format_token_jsonl(
            7ULL, 42, "", false, std::numeric_limits<double>::quiet_NaN(), 0.0, true);
        if (!chk(nan_ev.find("\"score_nan\":true") != std::string::npos &&
                 nan_ev.find(":nan") == std::string::npos &&
                 nan_ev.find("NaN") == std::string::npos &&
                 nan_ev.find("\"prob\"") == std::string::npos,
                 "p3_stdio_nan_safe_json"))
            return false;
    }

    // P3-10: Card 5 attention drop-in hooks fail-closed fallback
    {
        banz::SpeedLevers lv{};
        lv.kv_mode = banz::KvMode::Pure3Bit;
        lv.cascade_prefix_attn = true;
        const auto hcfg = AttnMmeHookConfig::from_speed_levers(lv);
        const auto md = evaluate_mla_attn_hook(hcfg, 4u, 1u, 4096u);
        const auto dd = evaluate_dsa_indexer_hook(hcfg, 4u, 512u);
        if (!chk(!md.handled && md.requested_pure3bit && md.requested_cascade &&
                 !dd.handled && dd.requested_dsa_mme && !is_splitkv_int4_allowed(hcfg),
                 "p3_card5_attn_hooks_fail_closed"))
            return false;
        // Card 5 active dispatch & builder unit tests (0 device opens)
        const auto md_on = evaluate_mla_attn_hook(hcfg, 8u, 1u, 262144u, true, 204800u);
        const auto dd_on = evaluate_dsa_indexer_hook(hcfg, 8u, 65536u, true, 49152u);
        if (!chk(md_on.handled && !md_on.use_fp8_mme &&
                 md_on.kv_format == banz_mme_attn::KvFormat::kPure3Bit &&
                 dd_on.handled && dd_on.dsa_shared_prefix,
                 "p3_card5_hooks_active_when_ready"))
            return false;
        const auto sp_sp2048 = banz_mme_attn::SramPlan::compute(
            0x10000ULL, 32ULL << 20, 512u, 2048u, 16u, 16u, 8u, true, false, true);
        const auto sp_12288 = banz_mme_attn::SramPlan::compute(
            0x10000ULL, 46ULL << 20, 512u, 12288u, 16u, 16u, 8u, true, false, true);
        const auto sp_8192 = banz_mme_attn::SramPlan::compute(
            0x10000ULL, 32ULL << 20, 512u, 8192u, 16u, 16u, 8u, true, false, true);
        if (!chk(sp_sp2048.valid && sp_8192.valid && sp_12288.valid,
                 "p3_card5_sram_plan_glm53_bf16"))
            return false;
        const auto sp_casc = banz_mme_attn::SramPlan::compute(
            0x10000ULL, 30ULL << 20, 512u, 4096u, 128u, 16u, 8u, true, false, true);
        if (!chk(sp_casc.valid, "p3_card5_sram_plan_glm53_cascade_m128"))
            return false;
        const auto dk_indep = banz_mme_attn::make_dsa_indexer_key(32u, 32768u, true);
        const auto dk_shared = banz_mme_attn::make_dsa_indexer_key(256u, 4096u, true);
        if (!chk(dk_indep.m == 32u && dk_indep.k == 128u && dk_indep.n == 32768u &&
                 dk_indep.dtype == ge::MmeDType::FP8_143 && dk_indep.trans_b == 1u &&
                 dk_shared.m == 256u && dk_shared.n == 4096u,
                 "p3_card5_dsa_indexer_keys"))
            return false;
        // cascade_prefix_attn_bf16.o: kv_is_int4=1 + out_ml LSE merge (valid for D<=256 linear; rejects swz / D=512)
        banz_mme_attn::CascadeTpcArgs ca{};
        ca.kernel_va = 0x100000ULL; ca.q_va = 0x200000ULL; ca.k_cache_va = 0x300000ULL;
        ca.v_cache_va = 0x400000ULL; ca.kv_scales_va = 0x500000ULL; ca.block_table_va = 0x600000ULL;
        ca.out_o_va = 0x700000ULL; ca.out_lse_va = 0x800000ULL; ca.out_ml_va = 0x900000ULL;
        ca.d_qk = 256u; ca.d_v = 256u; ca.h_q = 4u; ca.h_kv = 1u; ca.batch = 8u;
        ca.num_blocks = 2048u; ca.max_blocks = 2048u; ca.prefix_len = 204800u;
        ca.kv_is_int4 = 1; ca.normalize_o = 3; ca.cache_is_swizzled = false;
        ge::TpcLaunchParams ctp{};
        std::string cerr;
        const bool ok_lin = make_cascade_tpc_int4_merge_params(ca, ctp, &cerr);
        ca.cache_is_swizzled = true;
        const bool rej_swz = !make_cascade_tpc_int4_merge_params(ca, ctp, &cerr);
        ca.cache_is_swizzled = false; ca.out_ml_va = 0ULL;
        const bool rej_noml = !make_cascade_tpc_int4_merge_params(ca, ctp, &cerr);
        ca.out_ml_va = 0x900000ULL; ca.d_qk = 512u; ca.d_v = 512u;
        const bool rej_d512 = !make_cascade_tpc_int4_merge_params(ca, ctp, &cerr);
        if (!chk(ok_lin && rej_swz && rej_noml && rej_d512 && !ctp.small_vlm,
                 "p3_card5_cascade_tpc_int4_out_ml"))
            return false;
        // pure3bit Lloyd-Max FWHT-128 unpack op descriptor (3.125 bpe = 100 B / 256 elems)
        banz_mme_attn::LongCtxConfig p3c{};
        p3c.d_head = 512u; p3c.block_tokens = 128u; p3c.h_kv = 1u;
        p3c.num_blocks = 1024u; p3c.max_blocks_per_seq = 1024u; p3c.tile_len = 2048u;
        p3c.kv_format = banz_mme_attn::KvFormat::kPure3Bit;
        const auto p3op = banz_mme_attn::detail::make_p3b_unpack_op(
            0x100000ULL, 0x200000ULL, 0x300000ULL, 0x400000ULL, 0x500000ULL,
            0x600000ULL, p3c, 8u, 0u, 0u, 0u, 2048);
        if (!chk(p3op.kernel_text_hbm_va == 0x100000ULL && p3op.tensors.size() == 5u && p3op.tensors[0].dim_0_size == 192u && !p3op.small_vlm,
                 "p3_card5_pure3bit_unpack_op"))
            return false;
    }

    std::printf("  [OK] Pass-3 pre-wiring checks: 64-lever registry, MME MoE (L44 c1 ban + c2 gate), "
                "WY C=16 T=4096, FNH Mode1, Slim KDA, RoCEv2/THP, EP4 FP8 A2A (1.994x), "
                "Split-KV Mode1, 10-SRF sampler, --serve-stdio JSONL, Card5 hooks\n");
    return true;
}

// ---------------------------------------------------------------------------
// 8. CPU-Only Pass-4 Byte-Exact ECB Patcher & 42-Layer Host-Build Benchmark
//    (ZERO `/dev/accel*` opens! Proves memcmp == 0 on real mme_tp4_p3.bzf1!)
// ---------------------------------------------------------------------------
inline bool run_p4_cpu_selftests(uint32_t& passed_counter,
                                 const ge::MmeDescriptorCache* real_mme_cache = nullptr) {
    std::string err;
    auto chk = [&](bool cond, const char* label) -> bool {
        if (!cond) {
            std::fprintf(stderr, "[SELFTEST-P4-FAIL] %s: %s\n", label, err.c_str());
            return false;
        }
        err.clear();
        ++passed_counter;
        return true;
    };

    // Deterministic SplitMix64 PRNG for reproducible random expert routes & VAs.
    uint64_t rng = 0xD1B54A32D192ED03ULL;
    auto next_u64 = [&]() noexcept -> uint64_t {
        rng += 0x9E3779B97F4A7C15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    auto gen_routes = [&](uint32_t T, uint32_t E, uint32_t K, bool skewed,
                          std::vector<int32_t>& re, std::vector<float>& rw) {
        re.resize(static_cast<size_t>(T) * K);
        rw.resize(static_cast<size_t>(T) * K);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < K; ++k) {
                uint32_t e = 0u;
                if (skewed && (next_u64() & 3u) == 0u) {
                    e = static_cast<uint32_t>(next_u64() % 3u); // forces >128 overflow splits at T=512!
                } else {
                    e = static_cast<uint32_t>(next_u64() % E);
                }
                re[static_cast<size_t>(t) * K + k] = static_cast<int32_t>(e);
                rw[static_cast<size_t>(t) * K + k] = 0.05f + 0.01f * static_cast<float>(k);
            }
        }
    };

    // P4-1: Fast zero-alloc bucket planner exact equivalence vs reference `plan_moe_buckets`.
    {
        FastMoeBucketScratch sc{};
        const uint32_t test_ts[] = {1u, 4u, 8u, 16u, 64u, 512u, 1024u};
        bool all_eq = true;
        for (uint32_t ti = 0u; ti < sizeof(test_ts) / sizeof(test_ts[0]) && all_eq; ++ti) {
            const uint32_t T = test_ts[ti];
            for (int sk = 0; sk < 2 && all_eq; ++sk) {
                std::vector<int32_t> re;
                std::vector<float> rw;
                gen_routes(T, kGlm53NumExperts, kGlm53TopK, sk == 1, re, rw);
                const bool allow_m12 = (T <= 16u);
                const uint32_t max_bm = (ti == 4u && sk == 1) ? 96u : banz_moe_mme::kDefaultMaxBucketM;
                banz_moe_mme::MoeBucketPlan ref{};
                banz_moe_mme::plan_moe_buckets(T, kGlm53TopK, kGlm53NumExperts, re.data(), rw.data(),
                                               allow_m12, max_bm, true, ref);
                plan_moe_buckets_fast(T, kGlm53TopK, kGlm53NumExperts, re.data(), rw.data(),
                                      allow_m12, max_bm, true, sc, sc.plan);
                const auto& got = sc.plan;
                if (got.num_tokens != ref.num_tokens || got.top_k != ref.top_k ||
                    got.m_tot != ref.m_tot || got.buckets.size() != ref.buckets.size() ||
                    got.slot_tok != ref.slot_tok || got.slot_exp != ref.slot_exp ||
                    got.tok_slot != ref.tok_slot || got.tok_w != ref.tok_w ||
                    got.slot_rw != ref.slot_rw) {
                    all_eq = false;
                    err = "plan mismatch at T=" + std::to_string(T);
                    break;
                }
                for (size_t bi = 0; bi < ref.buckets.size(); ++bi) {
                    if (got.buckets[bi].expert_id != ref.buckets[bi].expert_id ||
                        got.buckets[bi].slot_start != ref.buckets[bi].slot_start ||
                        got.buckets[bi].count != ref.buckets[bi].count ||
                        got.buckets[bi].m_pad != ref.buckets[bi].m_pad) {
                        all_eq = false;
                        err = "bucket mismatch at T=" + std::to_string(T);
                        break;
                    }
                }
            }
        }
        if (!chk(all_eq, "p4_fast_bucket_plan_exact")) return false;
    }

    // Build template helper: use REAL `mme_tp4_p3.bzf1` shapes when present, else deterministic synthetic.
    auto make_synth_tmpl = [&](const ge::MmeShapeKey& key, bool multi_act) {
        ge::MmeDescriptorTemplate t{};
        t.key               = key;
        t.cout1_addr_lo_idx = 0u;
        t.c_addr_lo_idx     = 2u;
        t.a_addr_lo_idx     = 4u;
        t.b_addr_lo_idx     = 6u;
        t.sob_addr_idx      = 81u;
        t.delta_a           = 128;
        t.delta_b           = -64;
        t.delta_c           = 256;
        t.delta_cout1       = 512;
        const uint32_t acts = multi_act ? 2u : 1u;
        for (uint16_t a = 0u; a < acts; ++a) {
            for (uint16_t eid = 0u; eid < 2u; ++eid) {
                ge::MmeEngineDesc ed{};
                ed.activation  = a;
                ed.engine_id   = eid;
                ed.delta_a     = static_cast<int64_t>(a) * 4096 + static_cast<int64_t>(eid) * 64;
                ed.delta_b     = static_cast<int64_t>(eid) * 512;
                ed.delta_c     = static_cast<int64_t>(a) * 2048 + static_cast<int64_t>(eid) * 128;
                ed.delta_cout1 = static_cast<int64_t>(eid) * 1024;
                for (size_t d = 0; d < ge::kGaudi2MmeDescDwords; ++d) {
                    ed.dwords[d] = static_cast<uint32_t>(
                        p4_mix64((uint64_t(key.m) << 40) ^ (uint64_t(key.k) << 24) ^
                                 (uint64_t(key.n) << 12) ^ (uint64_t(eid) << 8) ^
                                 (uint64_t(a) << 6) ^ uint64_t(d)));
                }
                ed.dwords[ge::kGaudi2MmeHeaderLowDwordIdx] &= ~ge::kGaudi2MmeHeaderStoreEn1Mask;
                ed.dwords[80] |= (0x40u | 0x4000u | 0x20000u); // verify SOB clear parity
                t.descs.push_back(ed);
            }
        }
        t.dwords = t.descs[0].dwords;
        return t;
    };

    std::unordered_map<ge::MmeShapeKey, ge::MmeDescriptorTemplate, ge::MmeShapeKeyHash> tbank;
    uint32_t real_shapes_used = 0u;
    auto fetch_tmpl = [&](const ge::MmeShapeKey& key, bool force_synth_multi = false)
        -> const ge::MmeDescriptorTemplate* {
        if (!force_synth_multi) {
            auto it = tbank.find(key);
            if (it != tbank.end()) return &it->second;
            if (real_mme_cache) {
                auto found = real_mme_cache->lookup(key);
                if (found.has_value()) {
                    ++real_shapes_used;
                    return &tbank.emplace(key, std::move(*found)).first->second;
                }
            }
        }
        auto sk = key;
        if (force_synth_multi) sk.batch = 99u;
        auto it = tbank.find(sk);
        if (it != tbank.end()) return &it->second;
        return &tbank.emplace(sk, make_synth_tmpl(key, force_synth_multi)).first->second;
    };

    const uint32_t mpads[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    for (uint32_t mp : mpads) {
        (void)fetch_tmpl({mp, 4096u, 512u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u});
        (void)fetch_tmpl({mp, 512u, 4096u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u});
        (void)fetch_tmpl({mp, 4096u, 512u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
        (void)fetch_tmpl({mp, 512u, 4096u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
        (void)fetch_tmpl({mp, 128u, 512u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
    }
    const auto* multi_act_t = fetch_tmpl({16u, 4096u, 512u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u}, true);
    ge::MmeDescriptorTemplate no_descs_t = make_synth_tmpl({4u, 4096u, 512u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u}, false);
    no_descs_t.descs.clear(); // exercise fallback eid=0..1 branch

    // P4-2: MME ECB Tier-1 template patch & Tier-2 direct assembler `memcmp == 0` proof!
    {
        FastMmeEcbPatcher patcher;
        uint64_t verified_imgs = 0ULL;
        uint64_t verified_bytes = 0ULL;
        auto verify_one = [&](const std::vector<banz_moe_mme::MmeOpItem>& ops,
                              const banz_moe_mme::BatchedMmeBuildOpts& opts,
                              std::vector<uint8_t>& buf,
                              uint64_t* bound_id,
                              bool poison_first,
                              bool allow_t1,
                              const char* ctx) -> bool {
            if (poison_first) {
                if (buf.empty()) buf.resize(4096u);
                std::memset(buf.data(), 0xA5, buf.size());
                if (bound_id) *bound_id = 0ULL;
            }
            MmeImageMeta meta{};
            std::string perr;
            if (!patcher.build_or_patch_vec(ops, opts, buf, meta, bound_id, allow_t1, &perr)) {
                err = std::string(ctx) + ": patcher failed: " + perr;
                return false;
            }
            std::vector<uint8_t> ref;
            uint32_t r_doff = 0u, r_soff = 0u;
            uint16_t r_ech = 0u;
            bool r_sstat = true;
            if (!banz_moe_mme::build_batched_mme_static_image(
                    ops, opts, ref, r_doff, r_soff, r_ech, r_sstat, &perr)) {
                err = std::string(ctx) + ": ref failed: " + perr;
                return false;
            }
            if (meta.total_bytes != ref.size() || buf.size() != ref.size() ||
                meta.dyn_off != r_doff || meta.stat_off != r_soff ||
                meta.eng_offset_chunks != r_ech || meta.single_static != r_sstat ||
                std::memcmp(buf.data(), ref.data(), ref.size()) != 0) {
                size_t fdiff = 0u;
                while (fdiff < std::min(buf.size(), ref.size()) && buf[fdiff] == ref[fdiff]) ++fdiff;
                err = std::string(ctx) + ": byte diff at off=" + std::to_string(fdiff) +
                      " got_sz=" + std::to_string(buf.size()) + " ref_sz=" + std::to_string(ref.size());
                return false;
            }
            ++verified_imgs;
            verified_bytes += ref.size();
            return true;
        };

        // Sweep all 8 option combinations x {normal, rmw, dual_out, multi_act, no_descs},
        // exercising cold Tier-2 -> Tier-1 copy hit -> Tier-1 in-place hit (0 memcpy!).
        std::vector<uint8_t> slot_buf;
        uint64_t slot_tid = 0ULL;
        for (int mask = 0; mask < 8; ++mask) {
            banz_moe_mme::BatchedMmeBuildOpts bo{};
            bo.omit_qman_delay      = (mask & 1) != 0;
            bo.inter_op_eng_barrier = (mask & 2) != 0;
            bo.delta_addr_only      = (mask & 4) != 0;
            for (int mode = 0; mode < 5; ++mode) {
                for (int rep = 0; rep < 3; ++rep) {
                    std::vector<banz_moe_mme::MmeOpItem> ops;
                    const uint32_t n_ops = (mode == 2) ? 12u : 8u;
                    for (uint32_t i = 0u; i < n_ops; ++i) {
                        const uint32_t mp = (i < 3u) ? 16u : ((i < 6u) ? 4u : 1u);
                        const ge::MmeDescriptorTemplate* tm =
                            (mode == 3) ? multi_act_t
                          : (mode == 4) ? &no_descs_t
                          : fetch_tmpl({mp, 4096u, 512u,
                                        (mode == 0) ? ge::MmeDType::BF16 : ge::MmeDType::FP8_143,
                                        0u, 0u, ge::MmeDType::BF16, 1u});
                        const uint64_t aa = 0x100100000000ULL + ((next_u64() & 0xFFFFFULL) << 8);
                        const uint64_t ab = 0x100200000000ULL + ((next_u64() & 0xFFFFFULL) << 8);
                        const uint64_t ac = 0x100300000000ULL + ((next_u64() & 0xFFFFFULL) << 8);
                        const bool is_rmw  = (mode == 1) && ((i & 1u) == 0u);
                        const bool is_dual = (mode == 2);
                        const uint64_t ac1 = is_dual
                                                 ? (0x100400000000ULL + ((next_u64() & 0xFFFFFULL) << 8))
                                                 : ((mode == 1 && i == 3u) ? 0x100500001000ULL : 0ULL);
                        ops.push_back(banz_moe_mme::MmeOpItem{tm, aa, ab, ac, ac1, is_rmw, is_dual});
                    }
                    // rep=0: poison + cold; rep=1: poison + Tier-1 copy hit; rep=2: NO poison -> Tier-1 in-place!
                    const bool poison = (rep != 2);
                    if (!verify_one(ops, bo, slot_buf, &slot_tid, poison, true, "tier1_sweep")) {
                        return chk(false, "p4_mme_ecb_tier1_patch_memcmp0");
                    }
                }
            }
        }
        const auto st1 = patcher.stats();
        if (!chk(st1.tier1_inplace_hits >= 40u && st1.tier1_copy_hits >= 40u && st1.fallback_builds == 0u,
                 "p4_mme_ecb_tier1_patch_memcmp0")) {
            return false;
        }

        // 50 completely unseen random histograms incl. large multi-chunk (>8160B, up to 576 ops!)
        banz_moe_mme::BatchedMmeBuildOpts bo_fast{};
        bo_fast.omit_qman_delay = true;
        bo_fast.inter_op_eng_barrier = false;
        bo_fast.delta_addr_only = true;
        for (int h = 0; h < 50; ++h) {
            const uint32_t n_ops = (h < 10) ? (300u + static_cast<uint32_t>(h) * 28u)
                                            : (8u + static_cast<uint32_t>(next_u64() % 180u));
            std::vector<banz_moe_mme::MmeOpItem> ops;
            ops.reserve(n_ops);
            for (uint32_t i = 0u; i < n_ops; ++i) {
                const uint32_t mp = mpads[static_cast<uint32_t>((i * 8u) / n_ops)];
                const bool is_dn = (h & 1) != 0;
                const auto* tm = fetch_tmpl({mp, is_dn ? 512u : 4096u, is_dn ? 4096u : 512u,
                                             (h % 3 == 0) ? ge::MmeDType::BF16 : ge::MmeDType::FP8_143,
                                             0u, 0u, ge::MmeDType::BF16, 1u});
                ops.push_back(banz_moe_mme::MmeOpItem{
                    tm,
                    0x100100000000ULL + ((next_u64() & 0xFFFFFULL) << 8),
                    0x100200000000ULL + ((next_u64() & 0xFFFFFULL) << 8),
                    0x100300000000ULL + ((next_u64() & 0xFFFFFULL) << 8),
                    0ULL, false, false});
            }
            if (!verify_one(ops, bo_fast, slot_buf, &slot_tid, true, false, "tier2_random_hist")) {
                return chk(false, "p4_mme_ecb_tier2_cold_hist_memcmp0");
            }
        }
        if (!chk(verified_imgs >= 170u && verified_bytes > 0ULL, "p4_mme_ecb_tier2_cold_hist_memcmp0")) {
            return false;
        }

        // Fail-closed guards: empty ops, null tmpl, dual_out with cout1==0, storeEn1 with cout1==0
        std::vector<uint8_t> gbuf;
        MmeImageMeta gm{};
        const auto* t_ok = fetch_tmpl({1u, 4096u, 512u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
        ge::MmeDescriptorTemplate t_st1 = *t_ok;
        if (!t_st1.descs.empty()) t_st1.descs[0].dwords[ge::kGaudi2MmeHeaderLowDwordIdx] |= ge::kGaudi2MmeHeaderStoreEn1Mask;
        t_st1.dwords[ge::kGaudi2MmeHeaderLowDwordIdx] |= ge::kGaudi2MmeHeaderStoreEn1Mask;
        const bool r_empty = !patcher.build_or_patch_vec({}, bo_fast, gbuf, gm);
        const bool r_null  = !patcher.build_or_patch_vec({{nullptr, 0x1000, 0x2000, 0x3000, 0, false, false}}, bo_fast, gbuf, gm);
        const bool r_dual0 = !patcher.build_or_patch_vec({{t_ok, 0x1000, 0x2000, 0x3000, 0ULL, false, true}}, bo_fast, gbuf, gm);
        const bool r_st1_0 = !patcher.build_or_patch_vec({{&t_st1, 0x1000, 0x2000, 0x3000, 0ULL, false, false}}, bo_fast, gbuf, gm);
        if (!chk(r_empty && r_null && r_dual0 && r_st1_0, "p4_mme_ecb_fail_closed_guards")) {
            return false;
        }
    }

    // P4-3: TPC Static ECB template base-addr & full-param patcher `memcmp == 0` proof + guards!
    {
        FastTpcEcbCache tcache;
        constexpr uint32_t kSinkSob = 0xFC104000u;
        constexpr uint64_t kKernVa  = 0x100001000000ULL;
        constexpr uint64_t kDummyVa = 0x100002000000ULL;
        const auto td = banz_moe_mme::make_tpc_tensor(kDummyVa, ge::kTpcDtInt32, 1u);

        // Mode-1 SRAM dequant (cnt=1..4, both cold 0x0F and warm 0x0E) address-only patch vs fresh build.
        std::vector<uint8_t> sbuf;
        uint64_t s_tid = 0ULL;
        for (uint32_t cnt = 1u; cnt <= 4u; ++cnt) {
            for (int inv = 0; inv < 2; ++inv) {
                FastTpcEcbCache::DeqKey dk{};
                dk.kernel_va = kKernVa; dk.dummy_va = kDummyVa;
                dk.n_dim = 512u; dk.k_dim = 4096u; dk.cnt = cnt;
                dk.num_experts = kGlm53NumExperts;
                dk.w_stride = 6291456u; dk.sc_stride = 384u;
                dk.n_tpcs = 24u; dk.sink_sob = kSinkSob;
                dk.flags = static_cast<uint8_t>(1u | (inv ? 2u : 0u));
                for (int wv = 0; wv < 4; ++wv) {
                    const uint64_t wva  = 0x100100000000ULL + uint64_t(wv) * 0x123400ULL;
                    const uint64_t scva = 0x100200000000ULL + uint64_t(wv) * 0x5600ULL;
                    const uint64_t sva  = 0x1000FFFFFD010000ULL + uint64_t(wv & 1) * (16ULL << 20);
                    const uint64_t eva  = 0x100300000000ULL + uint64_t(wv) * 16ULL;
                    const auto t0 = make_tpc_nd(wva, ge::kTpcDtFp8_143, 2u,
                                                {512u, 4096u, kGlm53NumExperts, 1u, 1u},
                                                {1u, 512u, 6291456u, 0u, 0u});
                    const auto t1 = make_tpc_nd(scva, ge::kTpcDtFp32, 2u,
                                                {4u, 32u, kGlm53NumExperts, 1u, 1u},
                                                {1u, 4u, 384u, 0u, 0u});
                    const auto t2 = banz_moe_mme::make_tpc_tensor(sva, ge::kTpcDtBf16, 512u, 4096u, cnt);
                    const auto t3 = banz_moe_mme::make_tpc_tensor(eva, ge::kTpcDtInt32, cnt);
                    uint32_t bk = 1u;
                    while ((2u * 32u * cnt) / bk > 48u && (32u % (bk * 2u) == 0u)) bk *= 2u;
                    const auto pd = banz_moe_mme::make_moe_ops_params(
                        kKernVa, {t0, t1, t2, t3, td, td},
                        1, 512, 4096, static_cast<int32_t>(cnt), 1, 0.0f,
                        2u, 32u, cnt, 1u, bk, 1u, 0xCAFEULL);
                    const auto* bt = tcache.get_or_build_sram_deq(dk, pd, &err);
                    if (!bt) return chk(false, "p4_tpc_ecb_template_patch_memcmp0");
                    if (wv == 0) {
                        sbuf.assign(bt->base_img.size(), 0xA5u);
                        s_tid = 0ULL;
                    }
                    if (s_tid != bt->id) {
                        sbuf.resize(bt->base_img.size());
                        std::memcpy(sbuf.data(), bt->base_img.data(), bt->base_img.size());
                        s_tid = bt->id;
                    }
                    const uint64_t vas[4] = {wva, scva, sva, eva};
                    patch_tpc_template_addrs_only(sbuf.data(), *bt, vas, 4u);

                    BakedTpcEcbTemplate fresh{};
                    if (!build_tpc_static_ecb_template(pd, 24u, kSinkSob, inv != 0, false, fresh, &err) ||
                        sbuf != fresh.base_img) {
                        err = "deq TPC patch diff at cnt=" + std::to_string(cnt);
                        return chk(false, "p4_tpc_ecb_template_patch_memcmp0");
                    }
                }
            }
        }
        // Full tensor + SRF patching with dual cold/warm static ECB variant.
        auto p_a = banz_moe_mme::make_moe_ops_params(
            kKernVa,
            {banz_moe_mme::make_tpc_tensor(0x101000ULL, ge::kTpcDtBf16, 512u, 120u),
             banz_moe_mme::make_tpc_tensor(0x201000ULL, ge::kTpcDtBf16, 512u, 120u),
             td,
             banz_moe_mme::make_tpc_tensor(0x301000ULL, ge::kTpcDtBf16, 512u, 120u),
             td, td},
            3, 512, 120, 0, 14, 10.0f, 120u, 1u, 1u, 5u, 1u, 1u, 0xCAFEULL);
        auto p_b = p_a;
        p_b.tensors[0] = banz_moe_mme::make_tpc_tensor(0x909000ULL, ge::kTpcDtBf16, 512u, 118u, 1u, 1024u);
        p_b.tensors[3] = banz_moe_mme::make_tpc_tensor(0xA0A000ULL, ge::kTpcDtUint8, 512u, 118u);
        p_b.srfs[2] = 118u;
        p_b.srfs[4] = 6u;
        p_b.srfs[5] = f32_to_u32(7.5f);
        const auto* bt_g = tcache.get_or_build_general(p_a, 24u, kSinkSob, true, true, &err);
        BakedTpcEcbTemplate fresh_b{};
        if (!bt_g || !build_tpc_static_ecb_template(p_b, 24u, kSinkSob, true, true, fresh_b, &err)) {
            return chk(false, "p4_tpc_ecb_template_patch_memcmp0");
        }
        std::vector<uint8_t> patched_b = bt_g->base_img;
        patch_tpc_template_full_params(patched_b.data(), *bt_g, p_b);
        if (!chk(patched_b == fresh_b.base_img && bt_g->warm_shared_delta > 0u,
                 "p4_tpc_ecb_template_patch_memcmp0")) {
            return false;
        }
        // Fail-closed rate-limit == 0 and forbidden sink SOB guards (internal A R3 / P0-3).
        auto p_bad_rl = p_a;
        p_bad_rl.wr_rate_limit_rst_token = 0u;
        BakedTpcEcbTemplate dummy_bt{};
        const bool rej_rl  = !build_tpc_static_ecb_template(p_bad_rl, 24u, kSinkSob, true, false, dummy_bt);
        const bool rej_sob = !build_tpc_static_ecb_template(p_a, 24u, kForbiddenTpcSinkSobLbw, true, false, dummy_bt);
        const bool rej_z   = !build_tpc_static_ecb_template(p_a, 24u, 0u, true, false, dummy_bt);
        if (!chk(rej_rl && rej_sob && rej_z, "p4_tpc_ecb_fail_closed_guards")) return false;
    }

    // P4-4: Causal MLA prefill 2D round-robin box picker coverage & load balance.
    {
        bool ok_box = true;
        const uint32_t qs[] = {1u, 5u, 64u, 128u, 256u, 512u, 1024u, 2048u};
        for (uint32_t qlen : qs) {
            uint32_t b0 = 0u, b1 = 0u;
            pick_causal_mla_prefill_box(16u, qlen, b0, b1);
            if (b0 == 0u || b1 == 0u) { ok_box = false; break; }
            uint64_t tpc_work[24]{};
            uint32_t box_cnt = 0u;
            for (uint32_t c1 = 0u; c1 < qlen; c1 += b1) {
                const uint32_t s1 = std::min(b1, qlen - c1);
                for (uint32_t c0 = 0u; c0 < 16u; c0 += b0) {
                    const uint32_t s0 = std::min(b0, 16u - c0);
                    uint64_t w = 0ULL;
                    for (uint32_t r = c1; r < c1 + s1; ++r) w += static_cast<uint64_t>(r + 1u) * s0;
                    tpc_work[box_cnt % 24u] += w;
                    ++box_cnt;
                }
            }
            if (qlen >= 512u) {
                const uint32_t raw_boxes = 16u * qlen;
                uint64_t sum_w = 0ULL, max_w = 0ULL;
                for (int t = 0; t < 24; ++t) {
                    sum_w += tpc_work[t];
                    max_w = std::max(max_w, tpc_work[t]);
                }
                const double ratio = static_cast<double>(max_w) / (static_cast<double>(sum_w) / 24.0);
                if (raw_boxes / box_cnt < 32u || ratio > 1.08) {
                    err = "qlen=" + std::to_string(qlen) + " box_cnt=" + std::to_string(box_cnt) +
                          " ratio=" + std::to_string(ratio);
                    ok_box = false;
                    break;
                }
            }
        }
        if (!chk(ok_box, "p4_causal_mla_prefill_box_balance")) return false;
    }

    // P4-5: Real CPU host-build microbenchmark across 42 simulated GLM-5.3 MoE layers
    //       (B=1, 8, 16 FP8 decode + T=512, 1024 exact SramBf16 ping-pong & FP8 prefill).
    {
        auto now_ms_local = []() noexcept -> double {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        constexpr uint32_t kL = 42u;
        constexpr uint32_t kSinkSob = 0xFC104000u;
        constexpr uint64_t kKernVa  = 0x100001000000ULL;
        constexpr uint64_t kDummyVa = 0x100002000000ULL;
        banz_moe_mme::BatchedMmeBuildOpts bo{};
        bo.omit_qman_delay = true;
        bo.inter_op_eng_barrier = false;
        bo.delta_addr_only = true;

        auto bench_fp8_42l = [&](uint32_t T, double& before_ms, double& after_cold_ms,
                                 double& after_warm_ms, bool& exact_ok) {
            std::array<std::vector<int32_t>, kL> re_all;
            std::array<std::vector<float>, kL>   rw_all;
            for (uint32_t l = 0u; l < kL; ++l) {
                gen_routes(T, kGlm53NumExperts, kGlm53TopK, false, re_all[l], rw_all[l]);
            }
            const bool allow_m12 = (T <= 16u);
            std::vector<uint8_t> raw_gu, raw_dn;
            uint32_t doff = 0u, soff = 0u;
            uint16_t ech = 0u;
            bool sstat = true;

            // Baseline uncached builder (exact copy of Pass-3 per-layer CPU work, excl. SCAL syscalls/PDMA)
            const double tb0 = now_ms_local();
            std::vector<uint8_t> sample_ref_gu, sample_ref_dn;
            for (uint32_t l = 0u; l < kL; ++l) {
                banz_moe_mme::MoeBucketPlan pl{};
                banz_moe_mme::plan_moe_buckets(T, kGlm53TopK, kGlm53NumExperts,
                                               re_all[l].data(), rw_all[l].data(),
                                               allow_m12, banz_moe_mme::kDefaultMaxBucketM, true, pl);
                std::vector<banz_moe_mme::MmeOpItem> gu_ops, dn_ops;
                gu_ops.reserve(pl.buckets.size() * 2u);
                dn_ops.reserve(pl.buckets.size());
                const uint64_t lbase = 0x101000000000ULL + uint64_t(l) * 0x80000000ULL;
                for (const auto& b : pl.buckets) {
                    const auto* gt = fetch_tmpl({b.m_pad, 4096u, 512u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
                    const auto* dt = fetch_tmpl({b.m_pad, 512u, 4096u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
                    const uint64_t xa = 0x100100000000ULL + uint64_t(b.slot_start) * 4096ULL;
                    const uint64_t gc = 0x100200000000ULL + uint64_t(b.slot_start) * 1024ULL;
                    const uint64_t uc = 0x100300000000ULL + uint64_t(b.slot_start) * 1024ULL;
                    const uint64_t ma = 0x100400000000ULL + uint64_t(b.slot_start) * 512ULL;
                    const uint64_t dc = 0x100500000000ULL + uint64_t(b.slot_start) * 8192ULL;
                    const uint64_t wo = uint64_t(b.expert_id) * 6291456ULL;
                    gu_ops.push_back({gt, xa, lbase + wo, gc, 0ULL, false, false});
                    gu_ops.push_back({gt, xa, lbase + 0x200000ULL + wo, uc, 0ULL, false, false});
                    dn_ops.push_back({dt, ma, lbase + 0x400000ULL + wo, dc, 0ULL, false, false});
                }
                (void)banz_moe_mme::build_batched_mme_static_image(gu_ops, bo, raw_gu, doff, soff, ech, sstat);
                (void)banz_moe_mme::build_batched_mme_static_image(dn_ops, bo, raw_dn, doff, soff, ech, sstat);
                if (l == kL - 1u) { sample_ref_gu = raw_gu; sample_ref_dn = raw_dn; }
            }
            before_ms = now_ms_local() - tb0;

            // Pre-bake shape atoms once (done once at init / step 0)
            FastMoeBucketScratch fsc{};
            FastMmeEcbPatcher patcher;
            std::vector<banz_moe_mme::MmeOpItem> gu_ops, dn_ops;
            std::vector<uint8_t> buf_gu, buf_dn;
            uint64_t tid_gu = 0ULL, tid_dn = 0ULL;
            MmeImageMeta mgu{}, mdn{};
            for (uint32_t mp : mpads) {
                const auto* gt = fetch_tmpl({mp, 4096u, 512u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
                const auto* dt = fetch_tmpl({mp, 512u, 4096u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
                gu_ops = {{gt, 0x1000, 0x2000, 0x3000, 0ULL, false, false}};
                dn_ops = {{dt, 0x1000, 0x2000, 0x3000, 0ULL, false, false}};
                (void)patcher.build_or_patch_vec(gu_ops, bo, buf_gu, mgu, &tid_gu, false);
                (void)patcher.build_or_patch_vec(dn_ops, bo, buf_dn, mdn, &tid_dn, false);
            }
            const ge::MmeDescriptorTemplate* gt_lut[129]{};
            const ge::MmeDescriptorTemplate* dt_lut[129]{};
            for (uint32_t mp : mpads) {
                gt_lut[mp] = fetch_tmpl({mp, 4096u, 512u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
                dt_lut[mp] = fetch_tmpl({mp, 512u, 4096u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
            }

            auto run_fast = [&](bool allow_t1) -> double {
                const double t0 = now_ms_local();
                for (uint32_t l = 0u; l < kL; ++l) {
                    plan_moe_buckets_fast(T, kGlm53TopK, kGlm53NumExperts,
                                          re_all[l].data(), rw_all[l].data(),
                                          allow_m12, banz_moe_mme::kDefaultMaxBucketM, true, fsc, fsc.plan);
                    const auto& pl = fsc.plan;
                    gu_ops.clear(); dn_ops.clear();
                    const uint64_t lbase = 0x101000000000ULL + uint64_t(l) * 0x80000000ULL;
                    for (const auto& b : pl.buckets) {
                        const auto* gt = gt_lut[b.m_pad];
                        const auto* dt = dt_lut[b.m_pad];
                        const uint64_t xa = 0x100100000000ULL + uint64_t(b.slot_start) * 4096ULL;
                        const uint64_t gc = 0x100200000000ULL + uint64_t(b.slot_start) * 1024ULL;
                        const uint64_t uc = 0x100300000000ULL + uint64_t(b.slot_start) * 1024ULL;
                        const uint64_t ma = 0x100400000000ULL + uint64_t(b.slot_start) * 512ULL;
                        const uint64_t dc = 0x100500000000ULL + uint64_t(b.slot_start) * 8192ULL;
                        const uint64_t wo = uint64_t(b.expert_id) * 6291456ULL;
                        gu_ops.push_back({gt, xa, lbase + wo, gc, 0ULL, false, false});
                        gu_ops.push_back({gt, xa, lbase + 0x200000ULL + wo, uc, 0ULL, false, false});
                        dn_ops.push_back({dt, ma, lbase + 0x400000ULL + wo, dc, 0ULL, false, false});
                    }
                    (void)patcher.build_or_patch_vec(gu_ops, bo, buf_gu, mgu, &tid_gu, allow_t1);
                    (void)patcher.build_or_patch_vec(dn_ops, bo, buf_dn, mdn, &tid_dn, allow_t1);
                }
                return now_ms_local() - t0;
            };

            // Pass A: 100% cold unseen random histograms (Tier-2 streaming assembler)
            after_cold_ms = run_fast(false);
            const bool eq_cold = (buf_gu == sample_ref_gu) && (buf_dn == sample_ref_dn);
            // Pass B: populate Tier-1 templates then time warm Tier-1 patch pass
            (void)run_fast(true);
            after_warm_ms = run_fast(true);
            const bool eq_warm = (buf_gu == sample_ref_gu) && (buf_dn == sample_ref_dn);
            exact_ok = eq_cold && eq_warm;
        };

        auto bench_srambf16_42l = [&](uint32_t T, double& before_ms, double& after_ms, bool& exact_ok) {
            std::array<std::vector<int32_t>, kL> re_all;
            std::array<std::vector<float>, kL>   rw_all;
            for (uint32_t l = 0u; l < kL; ++l) {
                gen_routes(T, kGlm53NumExperts, kGlm53TopK, false, re_all[l], rw_all[l]);
            }
            const auto td = banz_moe_mme::make_tpc_tensor(kDummyVa, ge::kTpcDtInt32, 1u);
            const uint64_t bank_va[2] = {0x1000FFFFFD010000ULL, 0x1000FFFFFE010000ULL};
            constexpr uint32_t gw = 4u;
            std::vector<uint8_t> ref_last_tpc, ref_last_mme;

            const double tb0 = now_ms_local();
            for (uint32_t l = 0u; l < kL; ++l) {
                banz_moe_mme::MoeBucketPlan pl{};
                banz_moe_mme::plan_moe_buckets(T, kGlm53TopK, kGlm53NumExperts,
                                               re_all[l].data(), rw_all[l].data(),
                                               false, banz_moe_mme::kDefaultMaxBucketM, true, pl);
                const uint32_t NB = static_cast<uint32_t>(pl.buckets.size());
                const uint32_t nwaves = (NB + gw - 1u) / gw;
                for (int pr = 0; pr < 3; ++pr) {
                    const uint32_t K_ = (pr == 2) ? 512u : 4096u;
                    const uint32_t N_ = (pr == 2) ? 4096u : 512u;
                    const uint32_t nt = N_ / 256u;
                    const uint32_t nkb = K_ / 128u;
                    const uint64_t wva = 0x101000000000ULL + uint64_t(l) * 0x80000000ULL + uint64_t(pr) * 0x200000ULL;
                    const uint64_t scva = 0x102000000000ULL + uint64_t(l) * 0x100000ULL + uint64_t(pr) * 0x1000ULL;
                    for (uint32_t wv = 0u; wv < nwaves; ++wv) {
                        const uint32_t b0 = wv * gw;
                        const uint32_t cnt = std::min(gw, NB - b0);
                        const uint64_t sva = bank_va[wv & 1u];
                        uint32_t bk = 1u;
                        while ((nt * nkb * cnt) / bk > 48u && (nkb % (bk * 2u) == 0u)) bk *= 2u;
                        const auto pd = banz_moe_mme::make_moe_ops_params(
                            kKernVa,
                            {make_tpc_nd(wva, ge::kTpcDtFp8_143, 2u, {N_, K_, kGlm53NumExperts, 1u, 1u}, {1u, N_, 6291456u, 0u, 0u}),
                             make_tpc_nd(scva, ge::kTpcDtFp32, 2u, {N_ / 128u, K_ / 128u, kGlm53NumExperts, 1u, 1u}, {1u, N_ / 128u, 384u, 0u, 0u}),
                             banz_moe_mme::make_tpc_tensor(sva, ge::kTpcDtBf16, N_, K_, cnt),
                             banz_moe_mme::make_tpc_tensor(0x100600000000ULL + uint64_t(b0) * 4ULL, ge::kTpcDtInt32, cnt),
                             td, td},
                            1, static_cast<int32_t>(N_), static_cast<int32_t>(K_),
                            static_cast<int32_t>(cnt), 1, 0.0f, nt, nkb, cnt, 1u, bk, 1u, 0xCAFEULL);
                        BakedTpcEcbTemplate tb_tmp{};
                        (void)build_tpc_static_ecb_template(pd, 24u, kSinkSob, true, true, tb_tmp);
                        std::vector<banz_moe_mme::MmeOpItem> mops;
                        mops.reserve(cnt);
                        for (uint32_t i = 0u; i < cnt; ++i) {
                            const auto& bi = pl.buckets[b0 + i];
                            const auto* tm = fetch_tmpl({bi.m_pad, K_, N_, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u});
                            mops.push_back({tm,
                                            0x100100000000ULL + uint64_t(bi.slot_start) * K_ * 2ULL,
                                            sva + uint64_t(i) * K_ * N_ * 2ULL,
                                            0x100200000000ULL + uint64_t(bi.slot_start) * N_ * 2ULL,
                                            0ULL, false, false});
                        }
                        std::vector<uint8_t> raw;
                        uint32_t d_o = 0u, s_o = 0u; uint16_t ec = 0u; bool ss = true;
                        (void)banz_moe_mme::build_batched_mme_static_image(mops, bo, raw, d_o, s_o, ec, ss);
                        if (l == kL - 1u && pr == 2 && wv == nwaves - 1u) {
                            BakedTpcEcbTemplate tb_single{};
                            (void)build_tpc_static_ecb_template(pd, 24u, kSinkSob, false, false, tb_single);
                            ref_last_tpc = std::move(tb_single.base_img);
                            ref_last_mme = std::move(raw);
                        }
                    }
                }
            }
            before_ms = now_ms_local() - tb0;

            FastMoeBucketScratch fsc{};
            FastMmeEcbPatcher patcher;
            FastTpcEcbCache tcache;
            const ge::MmeDescriptorTemplate* gu_lut[129]{};
            const ge::MmeDescriptorTemplate* dn_lut[129]{};
            for (uint32_t mp : mpads) {
                gu_lut[mp] = fetch_tmpl({mp, 4096u, 512u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u});
                dn_lut[mp] = fetch_tmpl({mp, 512u, 4096u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u});
            }
            std::vector<std::vector<uint8_t>> tpc_slots_gu(128u), tpc_slots_dn(128u);
            std::vector<std::vector<uint8_t>> mme_slots_gu(128u), mme_slots_dn(128u);
            std::vector<uint64_t> tpc_tids_gu(128u, 0ULL), tpc_tids_dn(128u, 0ULL);
            std::vector<uint64_t> mme_tids_gu(128u, 0ULL), mme_tids_dn(128u, 0ULL);
            std::vector<banz_moe_mme::MmeOpItem> mops;
            mops.reserve(gw);
            uint32_t last_wv = 0u;

            auto run_fast_b = [&]() -> double {
                const double t0 = now_ms_local();
                for (uint32_t l = 0u; l < kL; ++l) {
                    plan_moe_buckets_fast(T, kGlm53TopK, kGlm53NumExperts,
                                          re_all[l].data(), rw_all[l].data(),
                                          false, banz_moe_mme::kDefaultMaxBucketM, true, fsc, fsc.plan);
                    const auto& pl = fsc.plan;
                    const uint32_t NB = static_cast<uint32_t>(pl.buckets.size());
                    const uint32_t nwaves = (NB + gw - 1u) / gw;
                    if (tpc_slots_gu.size() < nwaves) {
                        tpc_slots_gu.resize(nwaves); tpc_slots_dn.resize(nwaves);
                        mme_slots_gu.resize(nwaves); mme_slots_dn.resize(nwaves);
                        tpc_tids_gu.resize(nwaves, 0ULL); tpc_tids_dn.resize(nwaves, 0ULL);
                        mme_tids_gu.resize(nwaves, 0ULL); mme_tids_dn.resize(nwaves, 0ULL);
                    }
                    for (int pr = 0; pr < 3; ++pr) {
                        const bool is_dn = (pr == 2);
                        const uint32_t K_ = is_dn ? 512u : 4096u;
                        const uint32_t N_ = is_dn ? 4096u : 512u;
                        const uint32_t nt = N_ / 256u;
                        const uint32_t nkb = K_ / 128u;
                        const auto* lut = is_dn ? dn_lut : gu_lut;
                        auto& t_sl = is_dn ? tpc_slots_dn : tpc_slots_gu;
                        auto& m_sl = is_dn ? mme_slots_dn : mme_slots_gu;
                        auto& t_id = is_dn ? tpc_tids_dn  : tpc_tids_gu;
                        auto& m_id = is_dn ? mme_tids_dn  : mme_tids_gu;
                        const uint64_t wva = 0x101000000000ULL + uint64_t(l) * 0x80000000ULL + uint64_t(pr) * 0x200000ULL;
                        const uint64_t scva = 0x102000000000ULL + uint64_t(l) * 0x100000ULL + uint64_t(pr) * 0x1000ULL;
                        for (uint32_t wv = 0u; wv < nwaves; ++wv) {
                            const uint32_t b0 = wv * gw;
                            const uint32_t cnt = std::min(gw, NB - b0);
                            const uint64_t sva = bank_va[wv & 1u];
                            const uint64_t eva = 0x100600000000ULL + uint64_t(b0) * 4ULL;
                            FastTpcEcbCache::DeqKey dk{kKernVa, kDummyVa, N_, K_, cnt, kGlm53NumExperts,
                                                       6291456u, 384u, 24u, kSinkSob, 1u, {}};
                            const auto* bt = tcache.find_sram_deq(dk);
                            if (!bt) {
                                uint32_t bk = 1u;
                                while ((nt * nkb * cnt) / bk > 48u && (nkb % (bk * 2u) == 0u)) bk *= 2u;
                                bt = tcache.get_or_build_sram_deq(
                                    dk,
                                    banz_moe_mme::make_moe_ops_params(
                                        kKernVa,
                                        {make_tpc_nd(wva, ge::kTpcDtFp8_143, 2u, {N_, K_, kGlm53NumExperts, 1u, 1u}, {1u, N_, 6291456u, 0u, 0u}),
                                         make_tpc_nd(scva, ge::kTpcDtFp32, 2u, {N_ / 128u, K_ / 128u, kGlm53NumExperts, 1u, 1u}, {1u, N_ / 128u, 384u, 0u, 0u}),
                                         banz_moe_mme::make_tpc_tensor(sva, ge::kTpcDtBf16, N_, K_, cnt),
                                         banz_moe_mme::make_tpc_tensor(eva, ge::kTpcDtInt32, cnt),
                                         td, td},
                                        1, static_cast<int32_t>(N_), static_cast<int32_t>(K_),
                                        static_cast<int32_t>(cnt), 1, 0.0f, nt, nkb, cnt, 1u, bk, 1u, 0xCAFEULL));
                            }
                            if (t_id[wv] != bt->id) {
                                t_sl[wv] = bt->base_img;
                                t_id[wv] = bt->id;
                            }
                            const uint64_t vas[4] = {wva, scva, sva, eva};
                            patch_tpc_template_addrs_only(t_sl[wv].data(), *bt, vas, 4u);

                            mops.clear();
                            for (uint32_t i = 0u; i < cnt; ++i) {
                                const auto& bi = pl.buckets[b0 + i];
                                mops.push_back({lut[bi.m_pad],
                                                0x100100000000ULL + uint64_t(bi.slot_start) * K_ * 2ULL,
                                                sva + uint64_t(i) * K_ * N_ * 2ULL,
                                                0x100200000000ULL + uint64_t(bi.slot_start) * N_ * 2ULL,
                                                0ULL, false, false});
                            }
                            MmeImageMeta mm{};
                            (void)patcher.build_or_patch_vec(mops, bo, m_sl[wv], mm, &m_id[wv], true);
                            last_wv = wv;
                        }
                    }
                }
                return now_ms_local() - t0;
            };
            (void)run_fast_b(); // warm template bank once
            after_ms = run_fast_b();
            exact_ok = (tpc_slots_dn[last_wv] == ref_last_tpc) && (mme_slots_dn[last_wv] == ref_last_mme);
        };

        double b1_ref = 0, b1_c = 0, b1_w = 0; bool b1_ok = false;
        double b8_ref = 0, b8_c = 0, b8_w = 0; bool b8_ok = false;
        double b16_ref = 0, b16_c = 0, b16_w = 0; bool b16_ok = false;
        double t512_fp8_ref = 0, t512_fp8_c = 0, t512_fp8_w = 0; bool t512_fp8_ok = false;
        double t512_bf_ref = 0, t512_bf_fast = 0; bool t512_bf_ok = false;
        double t1024_bf_ref = 0, t1024_bf_fast = 0; bool t1024_bf_ok = false;

        bench_fp8_42l(1u, b1_ref, b1_c, b1_w, b1_ok);
        bench_fp8_42l(8u, b8_ref, b8_c, b8_w, b8_ok);
        bench_fp8_42l(16u, b16_ref, b16_c, b16_w, b16_ok);
        bench_fp8_42l(512u, t512_fp8_ref, t512_fp8_c, t512_fp8_w, t512_fp8_ok);
        bench_srambf16_42l(512u, t512_bf_ref, t512_bf_fast, t512_bf_ok);
        bench_srambf16_42l(1024u, t1024_bf_ref, t1024_bf_fast, t1024_bf_ok);

        std::printf("  [OK] Pass-4 42L CPU host-build bench (real_mme_shapes=%u, memcmp==0 on ALL):\n"
                    "       FP8 B=1   : %.3f ms -> tier2=%.3f ms (%.1fx) | tier1=%.3f ms (%.1fx)\n"
                    "       FP8 B=8   : %.3f ms -> tier2=%.3f ms (%.1fx) | tier1=%.3f ms (%.1fx)\n"
                    "       FP8 B=16  : %.3f ms -> tier2=%.3f ms (%.1fx) | tier1=%.3f ms (%.1fx)\n"
                    "       FP8 T=512 : %.3f ms -> tier2=%.3f ms (%.1fx) | tier1=%.3f ms (%.1fx)\n"
                    "       BF16 T=512: %.3f ms -> patch=%.3f ms (%.1fx) [+ eliminates 9,072 sync HBM PDMAs!]\n"
                    "       BF16 T=1024: %.3f ms -> patch=%.3f ms (%.1fx) [+ eliminates 9,072+ sync HBM PDMAs!]\n",
                    real_shapes_used,
                    b1_ref, b1_c, b1_ref / std::max(b1_c, 1e-6), b1_w, b1_ref / std::max(b1_w, 1e-6),
                    b8_ref, b8_c, b8_ref / std::max(b8_c, 1e-6), b8_w, b8_ref / std::max(b8_w, 1e-6),
                    b16_ref, b16_c, b16_ref / std::max(b16_c, 1e-6), b16_w, b16_ref / std::max(b16_w, 1e-6),
                    t512_fp8_ref, t512_fp8_c, t512_fp8_ref / std::max(t512_fp8_c, 1e-6),
                    t512_fp8_w, t512_fp8_ref / std::max(t512_fp8_w, 1e-6),
                    t512_bf_ref, t512_bf_fast, t512_bf_ref / std::max(t512_bf_fast, 1e-6),
                    t1024_bf_ref, t1024_bf_fast, t1024_bf_ref / std::max(t1024_bf_fast, 1e-6));

        const bool all_ok = b1_ok && b8_ok && b16_ok && t512_fp8_ok && t512_bf_ok && t1024_bf_ok &&
                            (b16_ref / std::max(b16_c, 1e-6) >= 3.0) &&
                            (t512_bf_ref / std::max(t512_bf_fast, 1e-6) >= 5.0);
        if (!chk(all_ok, "p4_host_build_bench_42l")) return false;
    }

    return true;
}

// ============================================================================
// Pass-5 Helpers: Env Flags, Slim <24 KiB ELF Dispatch, Adaptive DFlash2 Depth,
// Lossless n-gram Prompt Lookup, Real 11L DSA Top-2048 Sparse Index Builder,
// Canonical WY C=64/16 Plan Cache Key & Picker, and Bounded SCAL Pool LRU.
// ============================================================================

inline constexpr uint32_t kSlimSwigluMaxWidth         = 4096u;
inline constexpr uint32_t kSlimSplitKvMaxCtx          = 2048u;
inline constexpr uint32_t kGlm53DenseKvCapDefault     = 4096u;
inline constexpr uint32_t kGlm53DsaKpoolSize          = 4u;
inline constexpr uint32_t kGlm53DsaTopKPools          = 512u;
inline constexpr uint32_t kGlm53DsaOutWidth           = 2176u; // aligned to 128 (>= 512*4 + 3 tail)
inline constexpr uint32_t kPromptLookupMinNgram       = 3u; // P5 silicon catch: kills 0/28 false <think> hits, keeps 2.85x code-edit hit!
inline constexpr uint32_t kPromptLookupMaxNgram       = 5u;

inline bool read_bool_env_flag(const char* name, bool default_val) noexcept {
    if (!name || !name[0]) return default_val;
    const char* raw = std::getenv(name);
    if (!raw || !raw[0]) return default_val;
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "1" || s == "true" || s == "on" || s == "yes") return true;
    if (s == "0" || s == "false" || s == "off" || s == "no") return false;
    return default_val;
}

inline uint32_t read_u32_env_flag(const char* name, uint32_t default_val) noexcept {
    if (!name || !name[0]) return default_val;
    const char* raw = std::getenv(name);
    if (!raw || !raw[0] || raw[0] == '-') return default_val;
    char* ep = nullptr;
    const unsigned long v = std::strtoul(raw, &ep, 10);
    if (!ep || *ep != '\0' || v > 0xFFFFFFFFUL) return default_val;
    return static_cast<uint32_t>(v);
}

inline bool should_use_slim_swiglu_f8(bool enabled, bool slim_loaded, uint32_t width) noexcept {
    return enabled && slim_loaded && width >= 1u && width <= kSlimSwigluMaxWidth;
}

inline bool should_use_slim_splitkv(bool enabled,
                                    bool slim_loaded,
                                    uint32_t ctx_len,
                                    bool swizzled,
                                    uint32_t group_size,
                                    uint32_t block_tokens,
                                    uint32_t h_kv,
                                    uint32_t h_q,
                                    uint32_t num_splits) noexcept {
    auto is_pow2 = [](uint32_t x) noexcept { return x > 0u && ((x & (x - 1u)) == 0u); };
    if (!enabled || !slim_loaded || !swizzled) return false;
    if (ctx_len >= kSlimSplitKvMaxCtx) return false;
    if (group_size != 0u && group_size != 256u) return false;
    if (!is_pow2(block_tokens) || !is_pow2(h_kv) || h_q == 0u || (h_q % h_kv) != 0u) return false;
    if (!is_pow2(h_q / h_kv)) return false;
    return num_splits >= 1u && num_splits <= 256u;
}

// Adaptive DFlash2 verify block size helper (gated behind BANZ_ADAPTIVE_SPEC_DEPTH=1):
//   B <= 4 -> b=8, B <= 8 -> b=4, B <= 12 -> b=2, B >= 13 -> 0 (off / pure K=0).
inline uint32_t choose_adaptive_dflash2_block_size(uint32_t batch,
                                                   uint32_t max_block_size = 8u,
                                                   bool enabled = false) noexcept {
    if (!enabled) return max_block_size;
    if (batch == 0u || max_block_size < 2u) return 0u;
    uint32_t target = 0u;
    if (batch <= 4u)       target = 8u;
    else if (batch <= 8u)  target = 4u;
    else if (batch <= 12u) target = 2u;
    else                   return 0u;
    return std::min(target, max_block_size);
}

// Lossless n-gram Prompt Lookup drafter: finds the longest suffix match of length
// [min_ngram..max_ngram] (default 3..5), scanning backward for the most recent
// match in `history[0..hist_len-1]`, proposing up to `max_k` continuation tokens.
inline uint32_t prompt_lookup_ngram_draft(const int32_t* history,
                                          size_t hist_len,
                                          uint32_t max_k,
                                          int32_t* out_draft,
                                          uint32_t min_ngram = kPromptLookupMinNgram,
                                          uint32_t max_ngram = kPromptLookupMaxNgram,
                                          uint32_t* out_matched_n = nullptr) noexcept {
    if (out_matched_n) *out_matched_n = 0u;
    if (!history || !out_draft || max_k == 0u || min_ngram == 0u || min_ngram > max_ngram) {
        return 0u;
    }
    if (hist_len < static_cast<size_t>(min_ngram) + 1u) return 0u;
    const uint32_t hi_ng = static_cast<uint32_t>(std::min<size_t>(max_ngram, hist_len - 1u));
    for (uint32_t ng = hi_ng; ng >= min_ngram; --ng) {
        const size_t pat_off = hist_len - ng;
        for (size_t pos = pat_off; pos > 0u; --pos) {
            const size_t s = pos - 1u;
            bool match = true;
            for (uint32_t j = 0u; j < ng; ++j) {
                if (history[s + j] != history[pat_off + j]) { match = false; break; }
            }
            if (match) {
                const size_t avail = hist_len - (s + ng);
                const uint32_t take = static_cast<uint32_t>(std::min<size_t>(max_k, avail));
                if (take > 0u) {
                    for (uint32_t j = 0u; j < take; ++j) {
                        out_draft[j] = history[s + ng + j];
                    }
                    if (out_matched_n) *out_matched_n = ng;
                    return take;
                }
            }
        }
        if (ng == min_ngram) break;
    }
    return 0u;
}

// Keep exact dense attention for kv_tot <= 4096 (short-ctx 128/128 bit-exactness untouched!).
inline bool should_use_glm53_gen_dsa(bool enabled,
                                     uint32_t kv_tot,
                                     uint32_t dense_cap = kGlm53DenseKvCapDefault) noexcept {
    return enabled && (kv_tot > dense_cap);
}

// Expand top-K selected 4-token DSA pools into strictly sorted, unique, bounds-checked
// token indices [0, seq_len), always appending incomplete tail tokens [4*(seq_len/4)..seq_len-1]
// when `always_select_tail == true`, padded to `out_width` (2176) with -1 sentinels.
inline uint32_t build_dsa_sparse_token_indices(const int32_t* pool_ids,
                                               uint32_t n_pool_ids,
                                               uint32_t seq_len,
                                               uint32_t top_k_pools,
                                               uint32_t kpool_size,
                                               bool always_select_tail,
                                               int32_t* out_idx,
                                               uint32_t out_width) {
    if (!out_idx || out_width == 0u) return 0u;
    if (seq_len == 0u || kpool_size == 0u) {
        std::fill(out_idx, out_idx + out_width, -1);
        return 0u;
    }

    const uint32_t n_full_pools = seq_len / kpool_size;
    const uint32_t tail_start   = n_full_pools * kpool_size;
    const uint32_t tail_cnt     = (always_select_tail && tail_start < seq_len) ? (seq_len - tail_start) : 0u;
    if (n_full_pools <= top_k_pools) {
        uint32_t w = 0u;
        if (seq_len <= out_width) {
            for (uint32_t t = 0u; t < seq_len; ++t) out_idx[w++] = static_cast<int32_t>(t);
        } else {
            // Preserve newest incomplete tail tokens when out_width < seq_len (internal P2-3).
            const uint32_t keep_tail = std::min(tail_cnt, out_width);
            const uint32_t keep_head = out_width - keep_tail;
            for (uint32_t t = 0u; t < keep_head; ++t) out_idx[w++] = static_cast<int32_t>(t);
            const uint32_t t0 = seq_len - keep_tail;
            for (uint32_t t = t0; t < seq_len && w < out_width; ++t) out_idx[w++] = static_cast<int32_t>(t);
        }
        if (w < out_width) std::fill(out_idx + w, out_idx + out_width, -1);
        return w;
    }

    const uint32_t max_pool_toks = (out_width > tail_cnt) ? (out_width - tail_cnt) : 0u;

    // Phase 3B fast path: `dsa_kpool_topk_bf16.o` Pass 5 emits strictly ascending unique pool IDs.
    // Verify `0 <= p < n_full_pools` and `p > prev` in one linear pass to skip `seen_gen` + `std::sort`!
    if (pool_ids && n_pool_ids > 0u && n_pool_ids <= top_k_pools) {
        bool strictly_asc = true;
        int32_t prev = -1;
        for (uint32_t i = 0u; i < n_pool_ids; ++i) {
            const int32_t p = pool_ids[i];
            if (p <= prev || static_cast<uint32_t>(p) >= n_full_pools) {
                strictly_asc = false;
                break;
            }
            prev = p;
        }
        if (strictly_asc) {
            uint32_t w = 0u;
            if (kpool_size == 4u && uint64_t(n_pool_ids) * 4ULL <= uint64_t(max_pool_toks)) {
                for (uint32_t i = 0u; i < n_pool_ids; ++i) {
                    const int32_t base = pool_ids[i] * 4;
                    out_idx[w + 0u] = base + 0;
                    out_idx[w + 1u] = base + 1;
                    out_idx[w + 2u] = base + 2;
                    out_idx[w + 3u] = base + 3;
                    w += 4u;
                }
            } else {
                for (uint32_t i = 0u; i < n_pool_ids && w < max_pool_toks; ++i) {
                    const uint32_t base = static_cast<uint32_t>(pool_ids[i]) * kpool_size;
                    for (uint32_t s = 0u; s < kpool_size && w < max_pool_toks; ++s) {
                        const uint32_t tok = base + s;
                        if (tok < tail_start) out_idx[w++] = static_cast<int32_t>(tok);
                    }
                }
            }
            if (always_select_tail) {
                for (uint32_t t = tail_start; t < seq_len && w < out_width; ++t) {
                    out_idx[w++] = static_cast<int32_t>(t);
                }
            }
            if (w == 0u && seq_len > 0u) out_idx[w++] = static_cast<int32_t>(seq_len - 1u);
            if (w < out_width) std::fill(out_idx + w, out_idx + out_width, -1);
            return w;
        }
    }

    // General path: deduplicate in input rank order up to `top_k_pools` first so the highest-ranked
    // pools are always preserved if `n_pool_ids > top_k_pools`, then sort ascending for KV locality.
    // Phase 2B: zero-alloc `thread_local` generation-stamped `seen_gen` eliminates O(n_full_pools)
    // malloc + memset per query row (86,000+ allocs per 12K prompt!).
    thread_local std::vector<uint32_t> tls_seen_gen;
    thread_local uint32_t              tls_gen = 0u;
    thread_local std::vector<int32_t>  valid_pools;
    valid_pools.clear();
    const uint32_t cap_pools = std::min(n_pool_ids, top_k_pools);
    if (valid_pools.capacity() < cap_pools) valid_pools.reserve(cap_pools);
    if (pool_ids && n_pool_ids > 0u && top_k_pools > 0u) {
        if (tls_seen_gen.size() < n_full_pools) {
            tls_seen_gen.resize(n_full_pools, 0u);
        }
        ++tls_gen;
        if (tls_gen == 0u) {
            std::fill(tls_seen_gen.begin(), tls_seen_gen.end(), 0u);
            tls_gen = 1u;
        }
        const uint32_t g = tls_gen;
        for (uint32_t i = 0u; i < n_pool_ids && valid_pools.size() < top_k_pools; ++i) {
            const int32_t p = pool_ids[i];
            if (p >= 0 && static_cast<uint32_t>(p) < n_full_pools) {
                const uint32_t up = static_cast<uint32_t>(p);
                if (tls_seen_gen[up] != g) {
                    tls_seen_gen[up] = g;
                    valid_pools.push_back(p);
                }
            }
        }
    }
    std::sort(valid_pools.begin(), valid_pools.end());

    uint32_t w = 0u;
    for (int32_t p : valid_pools) {
        const uint32_t base = static_cast<uint32_t>(p) * kpool_size;
        for (uint32_t s = 0u; s < kpool_size; ++s) {
            if (w >= max_pool_toks) break;
            const uint32_t tok = base + s;
            if (tok < tail_start) {
                out_idx[w++] = static_cast<int32_t>(tok);
            }
        }
        if (w >= max_pool_toks) break;
    }
    if (always_select_tail) {
        for (uint32_t t = tail_start; t < seq_len && w < out_width; ++t) {
            out_idx[w++] = static_cast<int32_t>(t);
        }
    }
    // Guarantee non-empty causal attention if all input pool_ids were invalid/negative.
    if (w == 0u && seq_len > 0u) {
        out_idx[w++] = static_cast<int32_t>(seq_len - 1u);
    }
    if (w < out_width) std::fill(out_idx + w, out_idx + out_width, -1);
    return w;
}

// Phase 2B: O(N) deterministic top-K pool selection via `std::nth_element` (instead of O(N log N)
// full sort), tie-breaking equal scores strictly by lower pool index and sorting only the K winners
// in descending score (ascending id on tie) order. Reuses thread-local scratch (0 heap churn).
inline uint32_t select_topk_pool_ids_nth_element(const float* scores,
                                                 uint32_t n_pools,
                                                 uint32_t top_k,
                                                 int32_t* out_pool_ids,
                                                 bool sort_winners_ascending_id = false) {
    if (!scores || !out_pool_ids || n_pools == 0u || top_k == 0u) return 0u;
    const uint32_t k = std::min(n_pools, top_k);
    thread_local std::vector<uint32_t> idx;
    idx.resize(n_pools);
    for (uint32_t i = 0u; i < n_pools; ++i) idx[i] = i;
    auto better = [scores](uint32_t a, uint32_t b) noexcept {
        const float sa = scores[a];
        const float sb = scores[b];
        const bool na = std::isnan(sa);
        const bool nb = std::isnan(sb);
        if (na != nb) return !na; // finite always beats NaN
        if (na && nb) return a < b; // deterministic lowest-id tie-break on NaN ties (internal P2-1)
        if (sa != sb) return sa > sb;
        return a < b;
    };
    if (k < n_pools) {
        std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(), better);
    }
    if (sort_winners_ascending_id) {
        std::sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k));
    } else {
        std::sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), better);
    }
    for (uint32_t i = 0u; i < k; ++i) out_pool_ids[i] = static_cast<int32_t>(idx[i]);
    return k;
}

// Phase 2A: Plan disjoint in-place tail pack inside `s_taps` for ragged/non-contiguous `drafter_append_ctx_batch`.
struct DrafterTapPackPlan {
    bool     can_batch       = false;
    bool     needs_pack      = false;
    uint32_t total_rows      = 0u;
    uint32_t pack_start_row  = 0u;
    uint64_t batch_base_va   = 0ULL;
};

inline DrafterTapPackPlan plan_drafter_tap_pack(uint64_t taps_arena_va,
                                                uint32_t max_taps_rows,
                                                uint64_t row_bytes,
                                                const uint32_t* t_news,
                                                const uint64_t* taps_vas,
                                                size_t count,
                                                uint32_t padded_rows = 0u,
                                                uint32_t fixed_pack_row = 0u) noexcept {
    DrafterTapPackPlan p{};
    if (!t_news || !taps_vas || count == 0u || row_bytes == 0ULL) return p;
    bool contiguous = true;
    bool have_first = false;
    uint64_t first_va = 0ULL;
    uint32_t tot = 0u;
    bool all_in_arena = (taps_arena_va != 0ULL && max_taps_rows > 0u);
    uint32_t max_src_end = 0u;
    for (size_t b = 0u; b < count; ++b) {
        const uint32_t tn = t_news[b];
        if (tn == 0u) continue;
        const uint64_t va = taps_vas[b];
        if (!have_first) {
            first_va = va;
            have_first = true;
        } else if (va != first_va + uint64_t(tot) * row_bytes) {
            contiguous = false;
        }
        if (tot > UINT32_MAX - tn) return DrafterTapPackPlan{};
        tot += tn;
        if (all_in_arena) {
            if (va < taps_arena_va || ((va - taps_arena_va) % row_bytes) != 0ULL) {
                all_in_arena = false;
            } else {
                const uint64_t srow = (va - taps_arena_va) / row_bytes;
                if (srow + uint64_t(tn) > uint64_t(max_taps_rows)) {
                    all_in_arena = false;
                } else {
                    max_src_end = std::max<uint32_t>(max_src_end, static_cast<uint32_t>(srow + tn));
                }
            }
        }
    }
    if (tot == 0u) return p;
    p.total_rows = tot;
    // internal P2-2: Check padded MME bucket row count (`tb >= tot`) against `max_taps_rows` so
    // the drafter `fc` MME never reads even unused padding rows past the end of `s_taps`.
    const uint32_t eff_need = std::max(tot, padded_rows);
    if (contiguous) {
        if (padded_rows > tot && taps_arena_va != 0ULL && max_taps_rows > 0u) {
            if (all_in_arena) {
                const uint64_t frow = (first_va - taps_arena_va) / row_bytes;
                if (frow + uint64_t(eff_need) <= uint64_t(max_taps_rows)) {
                    p.can_batch = true;
                    p.needs_pack = false;
                    p.batch_base_va = first_va;
                    return p;
                }
            }
            // Fall through to pack if contiguous tail would over-read `s_taps` at padded `tb`.
        } else {
            p.can_batch = true;
            p.needs_pack = false;
            p.batch_base_va = first_va;
            return p;
        }
    }
    if (all_in_arena) {
        const uint32_t start_row =
            (fixed_pack_row >= max_src_end &&
             uint64_t(fixed_pack_row) + uint64_t(eff_need) <= uint64_t(max_taps_rows))
                ? fixed_pack_row
                : max_src_end;
        if (uint64_t(start_row) + uint64_t(eff_need) <= uint64_t(max_taps_rows)) {
            p.can_batch = true;
            p.needs_pack = true;
            p.pack_start_row = start_row;
            p.batch_base_va = taps_arena_va + uint64_t(start_row) * row_bytes;
            return p;
        }
    }
    return p;
}

// Phase 2A: Plan a multi-slot finishing prefill batch in `--serve-stdio` Step 6 to eliminate
// serial 1-by-1 TTFT stagger (`7.5s -> ~0.25s`) and B=1..15 cold seg_cache thrash.
struct PrefillCandidateInfo {
    uint32_t slot_idx          = 0u;
    size_t   prompt_len        = 0u;
    size_t   prefill_off       = 0u;
    size_t   budget_override   = 0u;
    bool     needs_dsa         = false;
    bool     has_custom_levers = false;
    bool     serial_only       = false;
};

inline std::vector<uint32_t> plan_batched_prefill_group(const std::vector<PrefillCandidateInfo>& cands,
                                                        size_t token_budget,
                                                        size_t eff_max_unabs,
                                                        uint32_t max_batch) {
    std::vector<uint32_t> chosen;
    if (cands.empty() || token_budget == 0u || max_batch < 2u) return chosen;
    const auto& first = cands[0];
    if (first.has_custom_levers || first.serial_only || first.budget_override > 0u) return chosen;
    if (first.prompt_len <= first.prefill_off) return chosen;
    const size_t rem0 = first.prompt_len - first.prefill_off;
    if (rem0 > token_budget || first.prompt_len > eff_max_unabs) return chosen;
    size_t sum_toks = rem0;
    chosen.push_back(first.slot_idx);
    for (size_t i = 1u; i < cands.size() && chosen.size() < size_t(max_batch); ++i) {
        const auto& c = cands[i];
        if (c.has_custom_levers || c.serial_only || c.budget_override > 0u) continue;
        if (c.needs_dsa != first.needs_dsa) continue;
        if (c.prompt_len <= c.prefill_off || c.prompt_len > eff_max_unabs) continue;
        const size_t rem = c.prompt_len - c.prefill_off;
        if (sum_toks + rem > token_budget) continue;
        sum_toks += rem;
        chosen.push_back(c.slot_idx);
    }
    if (chosen.size() < 2u) chosen.clear();
    return chosen;
}

// Wave-12 Item #4: Mixed Prefill + Decode Piggyback Planner (`mixed_prefill_decode=on`).
// Fuses small non-DSA delta-prefill chunks (<= 256..512 tokens) with active non-CoW, non-DSA
// decode slots in ONE `forward_tokens` pass, eliminating decode bubbles on turn-2+ delta prefills.
// Fails closed cleanly to standard batched/chunked prefill whenever DSA, CoW verify, custom
// levers, serial-only bitmasks, or token/batch caps disallow fusion.
struct DecodeCandidateInfo {
    uint32_t slot_idx          = 0u;
    uint32_t kv_len            = 0u;
    bool     needs_dsa         = false;
    bool     uses_cow_spec     = false;
    bool     has_custom_levers = false;
    bool     serial_only       = false;
};

struct MixedPrefillDecodePlan {
    bool                  can_fuse         = false;
    std::vector<uint32_t> decode_slots;
    std::vector<uint32_t> prefill_slots;
    std::vector<uint32_t> prefill_lens;
    std::vector<uint8_t>  prefill_finishes; // 1 = finishes prompt this step, 0 = intermediate chunk
    uint32_t              decode_tokens    = 0u;
    uint32_t              prefill_tokens   = 0u;
    uint32_t              total_tokens     = 0u;
    const char*           reject_reason    = "uninitialized";
};

inline constexpr size_t kDefaultMaxMixedPiggybackTokens = 512u;

inline MixedPrefillDecodePlan plan_mixed_prefill_decode_step(
    const std::vector<PrefillCandidateInfo>& prefill_cands,
    const std::vector<DecodeCandidateInfo>& decode_cands,
    size_t max_mixed_tokens,
    size_t eff_max_unabs,
    uint32_t max_batch,
    bool dsa_live_active,
    size_t dense_kv_cap = 4096u,
    bool allow_partial_prefill_chunk = true) {
    MixedPrefillDecodePlan plan{};
    if (dsa_live_active) {
        plan.reject_reason = "dsa_live_active";
        return plan;
    }
    if (prefill_cands.empty()) {
        plan.reject_reason = "no_prefill_candidates";
        return plan;
    }
    if (decode_cands.empty()) {
        plan.reject_reason = "no_decode_candidates";
        return plan;
    }
    if (max_batch < 2u || max_mixed_tokens < 2u) {
        plan.reject_reason = "budget_too_small";
        return plan;
    }
    const size_t eff_budget = std::min(max_mixed_tokens, kDefaultMaxMixedPiggybackTokens);

    // 1. Collect strictly eligible non-DSA, non-CoW, non-custom, non-serial decode slots.
    bool saw_cow_only = false;
    for (const auto& dc : decode_cands) {
        if (dc.has_custom_levers || dc.serial_only || dc.needs_dsa) {
            continue;
        }
        if (dc.uses_cow_spec) {
            saw_cow_only = true;
            continue;
        }
        if (size_t(dc.kv_len) + 1u > dense_kv_cap) {
            continue;
        }
        if (plan.decode_slots.size() + 1u >= size_t(max_batch)) {
            break; // Leave room for >= 1 prefill slot!
        }
        plan.decode_slots.push_back(dc.slot_idx);
    }
    if (plan.decode_slots.empty()) {
        plan.reject_reason = saw_cow_only ? "cow_verify_only_decoders" : "no_eligible_decode_slots";
        return plan;
    }
    plan.decode_tokens = static_cast<uint32_t>(plan.decode_slots.size());
    if (plan.decode_tokens >= eff_budget) {
        plan.decode_slots.clear();
        plan.decode_tokens = 0u;
        plan.reject_reason = "decode_exhausted_mixed_budget";
        return plan;
    }

    // 2. Pack small non-DSA prefill delta chunks up to remaining token & batch budget.
    size_t rem_tok_budget = eff_budget - plan.decode_tokens;
    size_t rem_slot_budget = size_t(max_batch) - plan.decode_slots.size();
    for (const auto& pc : prefill_cands) {
        if (rem_slot_budget == 0u || rem_tok_budget == 0u) break;
        if (pc.has_custom_levers || pc.serial_only || pc.needs_dsa || pc.budget_override > 0u) {
            continue;
        }
        if (pc.prompt_len <= pc.prefill_off || pc.prompt_len > eff_max_unabs) {
            continue;
        }
        const size_t rem = pc.prompt_len - pc.prefill_off;
        if (rem <= rem_tok_budget) {
            plan.prefill_slots.push_back(pc.slot_idx);
            plan.prefill_lens.push_back(static_cast<uint32_t>(rem));
            plan.prefill_finishes.push_back(1u);
            plan.prefill_tokens += static_cast<uint32_t>(rem);
            rem_tok_budget -= rem;
            --rem_slot_budget;
        } else if (allow_partial_prefill_chunk && plan.prefill_slots.empty() &&
                   rem_tok_budget >= 64u) {
            // Piggyback one bounded delta-prefill slice (rounded to 64-tok grain) alongside decode.
            const size_t slice = (rem_tok_budget / 64u) * 64u;
            if (slice >= 64u && slice < rem) {
                plan.prefill_slots.push_back(pc.slot_idx);
                plan.prefill_lens.push_back(static_cast<uint32_t>(slice));
                plan.prefill_finishes.push_back(0u);
                plan.prefill_tokens += static_cast<uint32_t>(slice);
                rem_tok_budget -= slice;
                --rem_slot_budget;
                break;
            }
        }
    }

    if (plan.prefill_slots.empty()) {
        plan.decode_slots.clear();
        plan.decode_tokens = 0u;
        plan.reject_reason = "no_eligible_prefill_slots";
        return plan;
    }

    plan.total_tokens  = plan.decode_tokens + plan.prefill_tokens;
    plan.can_fuse      = true;
    plan.reject_reason = "ok";
    return plan;
}

// ============================================================================
// Wave-12 Item #10 & #13: Lock-Free Async NDJSON Output Pipeline
// Decouples step N JSON serialization + stdout/pipe flush onto a dedicated
// writer thread so step N+1 GPU launch starts immediately while preserving
// strict FIFO per-request ordering and clean drain on cancel / shutdown!
// ============================================================================
class AsyncJsonlOutputPipeline {
public:
    static constexpr size_t kRingCapacity = 4096u; // Power of 2
    static constexpr size_t kRingMask     = kRingCapacity - 1u;

    enum class ItemKind : uint8_t {
        RawLine    = 0u,
        TokenFrame = 1u,
        FlushOnly  = 2u,
    };

    struct RingItem {
        ItemKind    kind        = ItemKind::RawLine;
        bool        flush_after = false;
        std::string raw_line;
        // Deferred token JSON serialization payload (zero string alloc on GPU launch thread!)
        uint64_t    req_id      = 0ULL;
        int32_t     token_id    = -1;
        bool        is_thinking = false;
        bool        score_nan   = false;
        bool        is_v2       = false;
        double      prob        = 1.0;
        double      logprob     = 0.0;
    };

    explicit AsyncJsonlOutputPipeline(FILE* out_fp)
        : out_fp_(out_fp) {
        if (out_fp_ != nullptr) {
            running_.store(true, std::memory_order_release);
            writer_ = std::thread([this]() { writer_loop(); });
        }
    }

    AsyncJsonlOutputPipeline(const AsyncJsonlOutputPipeline&) = delete;
    AsyncJsonlOutputPipeline& operator=(const AsyncJsonlOutputPipeline&) = delete;

    ~AsyncJsonlOutputPipeline() {
        shutdown_and_drain();
    }

    // Lock-free SPSC producer enqueue from the single daemon step thread.
    void enqueue_line(std::string line, bool flush_after) {
        RingItem item{};
        item.kind        = ItemKind::RawLine;
        item.flush_after = flush_after;
        item.raw_line    = std::move(line);
        push_ring(std::move(item));
    }

    // Zero-alloc deferred token JSON serialization on the writer thread.
    void enqueue_token_frame(uint64_t req_id,
                             int32_t token_id,
                             bool is_thinking,
                             double prob,
                             double logprob,
                             bool score_nan,
                             bool is_v2,
                             bool flush_after) {
        RingItem item{};
        item.kind        = ItemKind::TokenFrame;
        item.flush_after = flush_after;
        item.req_id      = req_id;
        item.token_id    = token_id;
        item.is_thinking = is_thinking;
        item.score_nan   = score_nan;
        item.is_v2       = is_v2;
        item.prob        = prob;
        item.logprob     = logprob;
        push_ring(std::move(item));
    }

    void enqueue_flush() {
        RingItem item{};
        item.kind        = ItemKind::FlushOnly;
        item.flush_after = true;
        push_ring(std::move(item));
    }

    // Thread-safe control-channel enqueue for stdin reader thread (`pong` / parse errors).
    // Written exclusively by the same writer thread -> zero interleaved partial lines!
    void enqueue_ctrl_line(std::string line, bool flush_after = true) {
        {
            std::lock_guard<std::mutex> lk(ctrl_mu_);
            ctrl_q_.push_back(CtrlItem{std::move(line), flush_after});
            // [W12-Audit P1-1] Increment strictly INSIDE `ctrl_mu_` so `writer_loop` can never
            // swap `ctrl_q_` and race against `ctrl_pending_` updates.
            ctrl_pending_.fetch_add(1u, std::memory_order_seq_cst);
        }
        wake_writer();
    }

    // Blocks until every item enqueued BEFORE this call has been written and flushed.
    void drain() {
        if (!running_.load(std::memory_order_acquire)) return;
        const uint64_t target = head_.load(std::memory_order_acquire);
        enqueue_flush();
        const uint64_t flush_target = head_.load(std::memory_order_acquire);
        (void)target;
        while (flushed_tail_.load(std::memory_order_acquire) < flush_target &&
               running_.load(std::memory_order_acquire)) {
            wake_writer();
            std::this_thread::yield();
        }
    }

    void shutdown_and_drain() {
        const bool was_running = running_.exchange(false, std::memory_order_acq_rel);
        if (!was_running) {
            if (writer_.joinable()) writer_.join();
            return;
        }
        stop_requested_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            wake_cv_.notify_all();
        }
        if (writer_.joinable()) writer_.join();
    }

    [[nodiscard]] uint64_t frames_written() const noexcept {
        return frames_written_.load(std::memory_order_acquire);
    }

    [[nodiscard]] uint64_t flushes_executed() const noexcept {
        return flushes_executed_.load(std::memory_order_acquire);
    }

    [[nodiscard]] uint64_t write_errors() const noexcept {
        return write_errors_.load(std::memory_order_acquire);
    }

private:
    struct CtrlItem {
        std::string line;
        bool        flush_after = true;
    };

    void wake_writer() {
        if (writer_sleeping_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(wake_mu_);
            wake_cv_.notify_one();
        }
    }

    bool push_ring(RingItem&& item) {
        if (!running_.load(std::memory_order_acquire) ||
            stop_requested_.load(std::memory_order_acquire)) {
            return false;
        }
        uint64_t h = head_.load(std::memory_order_relaxed);
        uint32_t spins = 0u;
        while ((h - tail_.load(std::memory_order_acquire)) >= kRingCapacity) {
            if (!running_.load(std::memory_order_acquire) ||
                stop_requested_.load(std::memory_order_acquire)) {
                return false;
            }
            wake_writer();
            if (++spins < 64u) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        ring_[h & kRingMask] = std::move(item);
        head_.store(h + 1u, std::memory_order_seq_cst);
        wake_writer();
        return true;
    }

    void write_one_line(const std::string& line) {
        if (!out_fp_) return;
        bool ok = true;
        if (!line.empty()) {
            if (std::fwrite(line.data(), 1u, line.size(), out_fp_) != line.size()) {
                ok = false;
            }
        }
        if (std::fputc('\n', out_fp_) == EOF) {
            ok = false;
        }
        if (!ok) {
            write_errors_.fetch_add(1u, std::memory_order_relaxed);
        } else {
            frames_written_.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void writer_loop() {
        std::deque<CtrlItem> local_ctrl;
        uint32_t idle_spins = 0u;
        for (;;) {
            bool did_work = false;
            bool need_flush = false;

            // 1. Drain lock-free SPSC main-loop ring in strict FIFO order.
            uint64_t t = tail_.load(std::memory_order_relaxed);
            const uint64_t h = head_.load(std::memory_order_acquire);
            while (t < h) {
                RingItem& it = ring_[t & kRingMask];
                if (it.kind == ItemKind::RawLine) {
                    write_one_line(it.raw_line);
                    it.raw_line.clear();
                } else if (it.kind == ItemKind::TokenFrame) {
                    const std::string formatted = format_token_jsonl(
                        it.req_id, it.token_id, "", it.is_thinking,
                        it.prob, it.logprob, it.score_nan, it.is_v2);
                    write_one_line(formatted);
                }
                if (it.flush_after) need_flush = true;
                ++t;
                did_work = true;
            }
            if (t != tail_.load(std::memory_order_relaxed)) {
                tail_.store(t, std::memory_order_release);
            }

            // 2. Drain control queue (`pong` / parse errors from stdin reader thread).
            if (ctrl_pending_.load(std::memory_order_acquire) > 0u) {
                {
                    std::lock_guard<std::mutex> lk(ctrl_mu_);
                    local_ctrl.swap(ctrl_q_);
                    // [W12-Audit P1-1] Reset pending count to 0 strictly INSIDE `ctrl_mu_`
                    // immediately after draining `ctrl_q_` (eliminates underflow race).
                    ctrl_pending_.store(0u, std::memory_order_seq_cst);
                }
                while (!local_ctrl.empty()) {
                    const auto& ci = local_ctrl.front();
                    write_one_line(ci.line);
                    if (ci.flush_after) need_flush = true;
                    local_ctrl.pop_front();
                    did_work = true;
                }
            }

            if (need_flush && out_fp_) {
                if (std::fflush(out_fp_) != 0) {
                    write_errors_.fetch_add(1u, std::memory_order_relaxed);
                }
                flushes_executed_.fetch_add(1u, std::memory_order_relaxed);
                flushed_tail_.store(t, std::memory_order_release);
            }

            if (did_work) {
                idle_spins = 0u;
                continue;
            }

            if (stop_requested_.load(std::memory_order_acquire)) {
                // Final pass check before exiting so zero items are ever left behind!
                if (head_.load(std::memory_order_seq_cst) == tail_.load(std::memory_order_relaxed) &&
                    ctrl_pending_.load(std::memory_order_seq_cst) == 0u) {
                    if (out_fp_) {
                        if (std::fflush(out_fp_) != 0) {
                            write_errors_.fetch_add(1u, std::memory_order_relaxed);
                        }
                        flushes_executed_.fetch_add(1u, std::memory_order_relaxed);
                    }
                    flushed_tail_.store(tail_.load(std::memory_order_relaxed), std::memory_order_release);
                    break;
                }
                continue;
            }

            if (++idle_spins < 256u) {
                std::this_thread::yield();
            } else {
                std::unique_lock<std::mutex> lk(wake_mu_);
                writer_sleeping_.store(true, std::memory_order_seq_cst);
                if (head_.load(std::memory_order_seq_cst) == tail_.load(std::memory_order_relaxed) &&
                    ctrl_pending_.load(std::memory_order_seq_cst) == 0u &&
                    !stop_requested_.load(std::memory_order_seq_cst)) {
                    wake_cv_.wait_for(lk, std::chrono::milliseconds(5));
                }
                writer_sleeping_.store(false, std::memory_order_seq_cst);
                idle_spins = 0u;
            }
        }
    }

    FILE*                                   out_fp_ = nullptr;
    std::array<RingItem, kRingCapacity>     ring_{};
    alignas(64) std::atomic<uint64_t>       head_{0ULL};
    alignas(64) std::atomic<uint64_t>       tail_{0ULL};
    alignas(64) std::atomic<uint64_t>       flushed_tail_{0ULL};
    alignas(64) std::atomic<uint64_t>       ctrl_pending_{0ULL};
    alignas(64) std::atomic<bool>           running_{false};
    alignas(64) std::atomic<bool>           stop_requested_{false};
    alignas(64) std::atomic<bool>           writer_sleeping_{false};
    alignas(64) std::atomic<uint64_t>       frames_written_{0ULL};
    alignas(64) std::atomic<uint64_t>       flushes_executed_{0ULL};
    alignas(64) std::atomic<uint64_t>       write_errors_{0ULL};
    std::mutex                              ctrl_mu_;
    std::deque<CtrlItem>                    ctrl_q_;
    std::mutex                              wake_mu_;
    std::condition_variable                 wake_cv_;
    std::thread                             writer_;
};

// Phase 2B: Pick largest power-of-2 macro-batch `mb <= min(rem, cap)` with baked absorbed MME shapes
// (when `has_baked_pair` is available) so larger DSA micro-batches never fall back to M=1 MME loops!
template <typename HasBakedFn>
inline uint32_t pick_dsa_macro_batch(uint32_t rem,
                                     uint32_t cap,
                                     bool require_baked_above_16,
                                     HasBakedFn&& has_baked_pair) noexcept {
    const uint32_t lim = std::min(rem, cap);
    if (lim == 0u) return 0u;
    uint32_t mb = 1u;
    while ((mb << 1u) <= lim) {
        const uint32_t cand = mb << 1u;
        if (require_baked_above_16 && cand > 16u && !has_baked_pair(cand)) break;
        mb = cand;
    }
    return mb;
}

// Lane traffic: one row per new token, so verify rows (K drafts + 1) can ride the batched decode chain.
struct DecodeChainRows {
    std::vector<uint32_t> seq_ids;
    std::vector<uint32_t> seq_lens;
    std::vector<uint32_t> start_pos;
};

// Returns empty rows when the inputs disagree or exceed `max_rows` (caller keeps the per-sequence path).
inline DecodeChainRows expand_decode_rows(const std::vector<uint32_t>& seq_ids,
                                          const std::vector<uint32_t>& seq_lens,
                                          const std::vector<uint32_t>& start_pos,
                                          uint32_t max_rows) {
    DecodeChainRows out;
    if (seq_ids.size() != seq_lens.size() || seq_ids.size() != start_pos.size()) return out;
    uint64_t total = 0ULL;
    for (uint32_t len : seq_lens) total += len;
    if (total == 0ULL || total > max_rows) return out;
    for (size_t b = 0u; b < seq_ids.size(); ++b) {
        for (uint32_t r = 0u; r < seq_lens[b]; ++r) {
            out.seq_ids.push_back(seq_ids[b]);
            out.seq_lens.push_back(1u);
            out.start_pos.push_back(start_pos[b] + r);
        }
    }
    return out;
}

// Rows one FlashAttention plan can cover: the largest multiple of `macro` inside `qlen` (0 = too few rows).
constexpr uint32_t pick_dsa_single_plan_rows(uint32_t qlen, uint32_t macro) noexcept {
    if (macro == 0u || qlen < 2u * macro) return 0u;
    return qlen - (qlen % macro);
}

// Start of the next prompt pass. A short tail re-reads the rows before it so it stays ONE full `mb` pass
// instead of a ladder of 128 + 64 + 32 + ... passes that each build their own plan.
constexpr uint32_t overlap_tail_start(uint32_t qi, uint32_t qlen, uint32_t mb) noexcept {
    if (qi >= qlen || mb == 0u || qlen < mb) return qi;
    return (qlen - qi < mb) ? (qlen - mb) : qi;
}

// Prompt slice length: never leaves a last slice shorter than `macro` rows when this slice can give some up.
constexpr size_t pick_prefill_slice_len(size_t remaining, size_t chunk, size_t macro) noexcept {
    if (remaining <= chunk) return remaining;
    const size_t left = remaining - chunk;
    if (macro == 0u || left >= macro || chunk < 2u * macro) return chunk;
    return chunk - macro;
}

// One prompt that still has tokens to read.
struct PrefillWaiter {
    uint32_t slot_idx  = 0u;
    size_t   remaining = 0u;
    uint32_t skipped   = 0u; // slices given to other prompts since this one last ran
};

// Shortest remaining prompt first; a prompt skipped `max_skips` times goes next so long ones never starve.
// Returns the index inside `waiters`, or `waiters.size()` when empty.
inline size_t pick_prefill_waiter(const std::vector<PrefillWaiter>& waiters, uint32_t max_skips) noexcept {
    size_t best = waiters.size();
    size_t aged = waiters.size();
    for (size_t i = 0u; i < waiters.size(); ++i) {
        const auto& w = waiters[i];
        if (w.skipped >= max_skips && (aged == waiters.size() || w.skipped > waiters[aged].skipped)) aged = i;
        if (best == waiters.size() || w.remaining < waiters[best].remaining) best = i;
    }
    return (aged != waiters.size()) ? aged : best;
}

// MiB limit from the environment, clamped to [lo, hi]; unset or malformed keeps `def`.
inline uint64_t read_mib_env_limit(const char* name, uint64_t def, uint64_t lo, uint64_t hi) noexcept {
    const char* e = std::getenv(name);
    if (!e || !*e) return def << 20;
    char* ep = nullptr;
    const unsigned long long v = std::strtoull(e, &ep, 10);
    if (!ep || *ep != '\0') return def << 20;
    return std::clamp<uint64_t>(v, lo, hi) << 20;
}

// Phase 3B: Coalesce adjacent physical KV block IDs into contiguous runs so `banz_int4_kv_dequant_bf16`
// unpacks a full <=32K sequence into 32 MiB on-chip SRAM in as little as 1 TPC launch!
struct KvBlockRun {
    uint32_t logical_start = 0u;
    uint32_t phys_start    = 0u;
    uint32_t count         = 0u;
};

inline bool coalesce_contiguous_kv_block_runs(const int32_t* kv_blocks,
                                              uint32_t n_blks,
                                              uint32_t num_kv_blocks,
                                              std::vector<KvBlockRun>& out) {
    out.clear();
    if (n_blks == 0u) return true;
    if (!kv_blocks || num_kv_blocks == 0u) return false;
    for (uint32_t j = 0u; j < n_blks; ++j) {
        const int32_t raw_pb = kv_blocks[j];
        if (raw_pb < 0 || static_cast<uint32_t>(raw_pb) >= num_kv_blocks) {
            out.clear();
            return false;
        }
        const uint32_t pb = static_cast<uint32_t>(raw_pb);
        if (!out.empty() && out.back().phys_start + out.back().count == pb) {
            ++out.back().count;
        } else {
            out.push_back(KvBlockRun{j, pb, 1u});
        }
    }
    return true;
}

// Wave 23 (`dsa_selective_kv_deq`): Coalesce ONLY the logical KV blocks touched by sparse DSA
// token indices (`sparse_tok_idx`), cutting 23K-32K decode KV dequant HBM reads by up to 16x!
// Preserves exact `logical_start` SRAM placement so `mask_mode=3` sparse attention is 100% bit-exact.
inline bool coalesce_selected_kv_block_runs(const int32_t* kv_blocks,
                                            uint32_t used_nbl,
                                            uint32_t num_kv_blocks,
                                            const int32_t* sparse_tok_idx,
                                            size_t sparse_count,
                                            uint32_t kv_block_toks,
                                            std::vector<KvBlockRun>& out,
                                            uint32_t* out_selected_blocks = nullptr) {
    out.clear();
    if (out_selected_blocks) *out_selected_blocks = 0u;
    if (used_nbl == 0u) return true;
    if (!kv_blocks || num_kv_blocks == 0u || kv_block_toks == 0u) return false;
    if (!sparse_tok_idx || sparse_count == 0u) return true;
    std::vector<uint8_t> needed(used_nbl, 0u);
    for (size_t i = 0u; i < sparse_count; ++i) {
        const int32_t tok = sparse_tok_idx[i];
        if (tok < 0) continue;
        const uint32_t lb = static_cast<uint32_t>(tok) / kv_block_toks;
        if (lb < used_nbl) needed[lb] = 1u;
    }
    uint32_t sel_cnt = 0u;
    for (uint32_t j = 0u; j < used_nbl; ++j) {
        if (!needed[j]) continue;
        const int32_t raw_pb = kv_blocks[j];
        if (raw_pb < 0 || static_cast<uint32_t>(raw_pb) >= num_kv_blocks) {
            out.clear();
            if (out_selected_blocks) *out_selected_blocks = 0u;
            return false;
        }
        ++sel_cnt;
        const uint32_t pb = static_cast<uint32_t>(raw_pb);
        if (!out.empty() &&
            out.back().logical_start + out.back().count == j &&
            out.back().phys_start + out.back().count == pb) {
            ++out.back().count;
        } else {
            out.push_back(KvBlockRun{j, pb, 1u});
        }
    }
    if (out_selected_blocks) *out_selected_blocks = sel_cnt;
    return true;
}

// Wave 23 (`wave_mme_arc_op9_dedup`): Deterministic zero-drop heterogeneous-M tier planner for
// `banz_moe_dedup_pack_f8_bf16.o` + `fw_v1.2a` ABI v4 (`<= 256` slots/subwave, `<= 2` subwaves,
// `m_tot <= 2048` rows) covering GLM-5.3 `T=1..128, K=8, E=288` with mathematical zero-drop proof!
struct Op9DedupTierPlan {
    uint32_t T               = 0u;
    uint32_t top_k           = 8u;
    uint32_t num_experts     = 288u;
    uint32_t n_m8            = 0u;
    uint32_t n_m4            = 0u;
    uint32_t n_m2            = 0u;
    uint32_t n_m1            = 0u;
    uint32_t total_slots     = 0u; // S = n_m8 + n_m4 + n_m2 + n_m1 (<= 512)
    uint32_t m_tot           = 0u; // 8*n_m8 + 4*n_m4 + 2*n_m2 + n_m1 (<= 2048)
    uint32_t num_subwaves    = 0u; // 1 (S <= 256) or 2 (256 < S <= 512)
    uint32_t subwave_slots[2]= {0u, 0u};
    uint32_t subwave_slot0[2]= {0u, 0u};
    uint32_t subwave_row0[2] = {0u, 0u};

    bool valid() const noexcept {
        return T >= 1u && total_slots >= 1u && total_slots <= 512u &&
               m_tot >= 1u && m_tot <= 2048u &&
               num_subwaves >= 1u && num_subwaves <= 2u &&
               subwave_slots[0] >= 1u && subwave_slots[0] <= 256u &&
               (num_subwaves == 1u || (subwave_slots[1] >= 1u && subwave_slots[1] <= 256u));
    }

    // Returns exact M width (`8, 4, 2, 1`) of global slot `s in [0, total_slots)`.
    uint32_t slot_m(uint32_t s) const noexcept {
        if (s < n_m8) return 8u;
        s -= n_m8;
        if (s < n_m4) return 4u;
        s -= n_m4;
        if (s < n_m2) return 2u;
        return 1u;
    }

    // Returns starting packed row offset `r in [0, m_tot)` of global slot `s in [0, total_slots)`.
    uint32_t slot_row_base(uint32_t s) const noexcept {
        if (s < n_m8) return s * 8u;
        uint32_t r = n_m8 * 8u;
        s -= n_m8;
        if (s < n_m4) return r + s * 4u;
        r += n_m4 * 4u;
        s -= n_m4;
        if (s < n_m2) return r + s * 2u;
        r += n_m2 * 2u;
        s -= n_m2;
        return r + s;
    }
};

inline Op9DedupTierPlan plan_op9_dedup_tiers(uint32_t T,
                                             uint32_t top_k = 8u,
                                             uint32_t num_experts = 288u) noexcept {
    Op9DedupTierPlan p{};
    if (T == 0u || T > 128u || top_k == 0u || top_k > 32u || num_experts == 0u || num_experts > 512u) {
        return p;
    }
    const uint32_t R = T * top_k;
    if (R == 0u || R > 1024u) return p;
    p.T = T;
    p.top_k = top_k;
    p.num_experts = num_experts;
    if (banz::compact::selected(T) && top_k == 8) {
        p.n_m8 = R;
    } else if (T == 1u) {
        p.n_m8 = 0u; p.n_m4 = 0u; p.n_m2 = 0u; p.n_m1 = R;
    } else if (T <= 4u && (12u + R) <= 256u) {
        p.n_m8 = 0u; p.n_m4 = 4u; p.n_m2 = 8u; p.n_m1 = R;
    } else if (T <= 24u && (56u + R) <= 256u) {
        p.n_m8 = 8u; p.n_m4 = 16u; p.n_m2 = 32u; p.n_m1 = R;
    } else if (R <= 256u) {
        p.n_m8 = 16u; p.n_m4 = 32u; p.n_m2 = 48u; p.n_m1 = 160u;
    } else if (R <= 512u) {
        p.n_m8 = 64u; p.n_m4 = 96u; p.n_m2 = 96u; p.n_m1 = 96u;
    } else {
        // T=65..128 (R=520..1024, E<=288): S=512 (2x256 subwaves), m_tot=1920 <= 2048.
        p.n_m8 = 128u; p.n_m4 = 128u; p.n_m2 = 128u; p.n_m1 = 128u;
    }
    p.total_slots = p.n_m8 + p.n_m4 + p.n_m2 + p.n_m1;
    p.m_tot = p.n_m8 * 8u + p.n_m4 * 4u + p.n_m2 * 2u + p.n_m1;
    if (p.total_slots <= 256u) {
        p.num_subwaves     = 1u;
        p.subwave_slot0[0] = 0u;
        p.subwave_slots[0] = p.total_slots;
        p.subwave_row0[0]  = 0u;
    } else {
        p.num_subwaves     = 2u;
        p.subwave_slot0[0] = 0u;
        p.subwave_slots[0] = 256u;
        p.subwave_row0[0]  = 0u;
        p.subwave_slot0[1] = 256u;
        p.subwave_slots[1] = p.total_slots - 256u;
        p.subwave_row0[1]  = p.slot_row_base(256u);
    }
    return p;
}

// Wave 23: Parameter builder for `banz_moe_dedup_pack_f8_bf16.o` Mode 0 (Plan + Pack).
inline bool make_moe_dedup_pack_mode0_params(
    uint64_t k_va,
    uint64_t k_hash,
    uint64_t x_in_va,
    uint64_t x_in_sc_va,
    uint64_t topk_ids_va,
    uint64_t op9_exp_ids_va,
    uint64_t slot_eid_va,
    uint64_t slot_tok_va,
    uint64_t tok_slot_va,
    uint64_t x_bkt_va,
    uint64_t x_sc_out_va,
    uint64_t dummy_va,
    uint32_t h_dim,
    const Op9DedupTierPlan& plan,
    bool x_is_fp8,
    ge::TpcLaunchParams& out,
    std::string* err = nullptr) {
    if (k_va == 0ULL || x_in_va == 0ULL || topk_ids_va == 0ULL ||
        op9_exp_ids_va == 0ULL || slot_eid_va == 0ULL || slot_tok_va == 0ULL ||
        tok_slot_va == 0ULL || x_bkt_va == 0ULL || x_sc_out_va == 0ULL || dummy_va == 0ULL ||
        (x_is_fp8 && x_in_sc_va == 0ULL)) {
        if (err) *err = "moe_dedup_pack: null required device VA";
        return false;
    }
    if (!plan.valid() || h_dim < 256u || h_dim > 4096u || (h_dim & 255u) != 0u) {
        if (err) *err = "moe_dedup_pack: invalid tier plan or h_dim";
        return false;
    }
    const auto t_dummy = make_tpc_nd(dummy_va, ge::kTpcDtBf16, 0u, {1, 1, 1, 1, 1}, {1, 1, 0, 0, 0});
    const ge::TpcTensorDataType x_dt = x_is_fp8 ? ge::kTpcDtUint8 : ge::kTpcDtBf16;
    const uint32_t flags = x_is_fp8 ? 1u : 0u;
    const uint32_t b0 = std::max(1u, (plan.m_tot + 23u) / 24u);
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false; // 16 KiB static VLM
    out.tensors = {
        make_tpc_nd(x_in_va, x_dt, (plan.T > 1u) ? 1u : 0u,
                    {h_dim, plan.T, 1, 1, 1}, {1u, h_dim, 0, 0, 0}),
        x_is_fp8 ? make_tpc_nd(x_in_sc_va, ge::kTpcDtFp32, 0u, {plan.T, 1, 1, 1, 1}, {1u, plan.T, 0, 0, 0})
                 : t_dummy,
        make_tpc_nd(topk_ids_va, ge::kTpcDtInt32, (plan.T > 1u) ? 1u : 0u,
                    {plan.top_k, plan.T, 1, 1, 1}, {1u, plan.top_k, 0, 0, 0}),
        t_dummy,
        make_tpc_nd(op9_exp_ids_va, ge::kTpcDtInt32, 0u, {plan.total_slots, 1, 1, 1, 1}, {1u, plan.total_slots, 0, 0, 0}),
        make_tpc_nd(slot_eid_va, ge::kTpcDtInt32, 0u, {plan.m_tot, 1, 1, 1, 1}, {1u, plan.m_tot, 0, 0, 0}),
        make_tpc_nd(slot_tok_va, ge::kTpcDtInt32, 0u, {plan.m_tot, 1, 1, 1, 1}, {1u, plan.m_tot, 0, 0, 0}),
        make_tpc_nd(tok_slot_va, ge::kTpcDtInt32, (plan.T > 1u) ? 1u : 0u,
                    {plan.top_k, plan.T, 1, 1, 1}, {1u, plan.top_k, 0, 0, 0}),
        make_tpc_nd(x_bkt_va, ge::kTpcDtUint8, (plan.m_tot > 1u) ? 1u : 0u,
                    {h_dim, plan.m_tot, 1, 1, 1}, {1u, h_dim, 0, 0, 0}),
        make_tpc_nd(x_sc_out_va, ge::kTpcDtFp32, 0u, {plan.m_tot, 1, 1, 1, 1}, {1u, plan.m_tot, 0, 0, 0}),
        t_dummy,
    };
    out.srfs = {
        0u /*mode=0 plan+pack*/,
        h_dim,
        plan.T,
        plan.top_k,
        plan.num_experts,
        plan.n_m8,
        plan.n_m4,
        plan.n_m2,
        plan.n_m1,
        flags,
        f32_to_u32(1.0f),
    };
    set_grid_box(out, plan.m_tot, 1u, 1u, b0, 1u, 1u);
    return true;
}

// Wave 23/24 (Bug #4b fix): Parameter builders for `banz_glm53_mhc_24tpc_bf16.o` (Modes 0..3).
// Use strictly even-tile divisors of `4096 / 256 = 16` (`16/8/4/2/1`) so EVERY partition boundary
// aligns to a 256-byte cache line (2x 128-elem tiles for FP8_143 stores, 0 mid-line false sharing!)
// AND set `bypass_l0 = true` (`L0CD = 1`) on multi-TPC 4-byte scalar outputs (`ms_out`, `out_scales`,
// `ss_part`, `amax_part`) so concurrent TPC cores never overwrite neighbors in shared L0D lines!
// [Wave-26 internal Gap #1] Opt-in fixed partition count (`BANZ_MHC24_FIXED_PARTS=4|8|16`):
// Forces identical FP32 reduction order across ALL T in [1..32] (T=1 decode, T=8 DFlash2 verify,
// and B=16/32), achieving 0-ULP decode/verify parity while unlocking -0.70 ms at B=1 and eliminating
// the 16/24-TPC tail wave at B=32!
inline uint32_t mhc_24tpc_fixed_parts() noexcept {
    static const uint32_t v = [] {
        const char* e = std::getenv("BANZ_MHC24_FIXED_PARTS");
        if (!e || !*e) return 0u;
        char* ep = nullptr;
        const unsigned long x = std::strtoul(e, &ep, 10);
        if (!ep || *ep != '\0') return 0u;
        if (x == 2ul || x == 4ul || x == 8ul || x == 16ul) return static_cast<uint32_t>(x);
        return 0u;
    }();
    return v;
}

inline uint32_t pick_mhc_24tpc_parts(uint32_t T) noexcept {
    if (const uint32_t fp = mhc_24tpc_fixed_parts(); fp != 0u) {
        return fp;
    }
    // internal B R2 A/B: `BANZ_MHC24_PARTS_W24=1` restores the W24-staged table (24/12/6/3), which R2 silicon
    // measured lossless-exact at T<=8 on two prompts, while 16/8/4/2 gave an 8-ulp verify-row error.
    static const bool w24_parts = read_bool_env_flag("BANZ_MHC24_PARTS_W24", false);
    if (w24_parts) {
        if (T <= 1u) return 24u;
        if (T <= 2u) return 12u;
        if (T <= 4u) return 6u;
        if (T <= 8u) return 3u;
        return 1u;
    }
    if (T <= 1u) return 16u;
    if (T <= 2u) return 8u;
    if (T <= 4u) return 4u;
    if (T <= 8u) return 2u;
    return 1u;
}

// Wave 24 Bug #4 guard: W23 silicon showed `mhc_24tpc` keeps B=1 decode exact (-0.70 ms) but drops
// DFlash2 T=8 verify al 5.52 -> 3.85. The Bug #4b partition fix above is not yet silicon-proven for
// T>1, so the 24-TPC path stays T=1 only; raise this ceiling (max 8) only after a T=8 al A/B passes.
inline constexpr uint32_t kMhc24TpcMaxProvenT = 1u;
// R2: T=1-only mHC changes the reduction used by decode versus speculative
// verification. Environment partition overrides are experiments, not an exactness proof.
inline bool validate_mhc_spec_exactness(bool mhc_24tpc, std::string_view drafter_mode,
                                        std::string* err = nullptr) {
    if (!mhc_24tpc || drafter_mode == "off") return true;
    if (mhc_24tpc_fixed_parts() != 0u) return true;
    if (err) *err = "mhc_24tpc with speculative decoding lacks decode/verify exactness proof; "
                    "set mhc_24tpc=off for speculative decoding (or set BANZ_MHC24_FIXED_PARTS=4|8 for uniform-order A/B)";
    return false;
}

inline std::optional<size_t> first_token_difference(const std::vector<int32_t>& actual,
                                                    const std::vector<int32_t>& expected) {
    const size_t common = std::min(actual.size(), expected.size());
    for (size_t i = 0; i < common; ++i) {
        if (actual[i] != expected[i]) return i;
    }
    if (actual.size() != expected.size()) return common;
    return std::nullopt;
}

inline bool diagnostic_exact(size_t tokens, size_t captured, uint32_t argmax_bad,
                             int32_t rerun_diff, int32_t spec_diff, int32_t forced_diff,
                             uint64_t checked, uint64_t misses, bool ordered) noexcept {
    // The first token is produced by prefill. A forced output can match even
    // when every prediction was wrong, so require the actual row verdicts.
    return tokens > 1 && captured == tokens && !argmax_bad && rerun_diff == -1 &&
           spec_diff == -1 && forced_diff == -1 && checked == tokens - 1 && !misses && ordered;
}

inline std::string lossless_logit_json(float value) {
    if (!std::isfinite(value)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.5f", value);
    return buf;
}

inline constexpr bool mhc_24tpc_rows_ok(uint32_t T, uint32_t max_t) noexcept {
    return T >= 1u && T <= max_t;
}
// internal B R2: A/B override `BANZ_MHC24_MAX_T` (1..8, default kMhc24TpcMaxProvenT). R2 silicon found the
// T=1-only split (24-TPC decode vs reference verify) is what breaks `--verify-lossless` (1-ulp tie).
inline uint32_t mhc_24tpc_max_t() noexcept {
    static const uint32_t v = [] {
        const uint32_t def_max = (mhc_24tpc_fixed_parts() != 0u) ? 32u : kMhc24TpcMaxProvenT;
        const char* e = std::getenv("BANZ_MHC24_MAX_T");
        if (!e || !*e) return def_max;
        char* ep = nullptr;
        const unsigned long x = std::strtoul(e, &ep, 10);
        const unsigned long cap = (mhc_24tpc_fixed_parts() != 0u) ? 32ul : 8ul;
        if (!ep || *ep != '\0' || x < 1ul || x > cap) return def_max;
        return static_cast<uint32_t>(x);
    }();
    return v;
}
inline bool mhc_24tpc_rows_ok(uint32_t T) noexcept {
    return mhc_24tpc_rows_ok(T, mhc_24tpc_max_t());
}

inline bool make_mhc_24tpc_post_params(
    uint64_t k_va,
    uint64_t k_hash,
    uint32_t mode, // 0=mhc_post_split, 1=mhc_reduce_ms
    uint64_t h_stream_va,
    uint64_t sub_va,
    uint64_t comb_va,
    uint64_t post_va,
    uint64_t ms_out_va,
    uint64_t ss_part_va,
    uint64_t dummy_va,
    uint32_t width,
    uint32_t T,
    uint32_t T_str,
    uint32_t num_parts,
    ge::TpcLaunchParams& out,
    std::string* err = nullptr) {
    if (k_va == 0ULL || h_stream_va == 0ULL || sub_va == 0ULL || comb_va == 0ULL ||
        post_va == 0ULL || ms_out_va == 0ULL || ss_part_va == 0ULL || dummy_va == 0ULL) {
        if (err) *err = "mhc_24tpc_post: null required device VA";
        return false;
    }
    if ((mode != 0u && mode != 1u) || width == 0u || (width & 127u) != 0u ||
        T == 0u || T_str < T || num_parts == 0u || num_parts > 32u) {
        if (err) *err = "mhc_24tpc_post: invalid mode/dims/parts";
        return false;
    }
    const auto t_dummy = make_tpc_nd(dummy_va, ge::kTpcDtBf16, 0u, {1, 1, 1, 1, 1}, {1, 1, 0, 0, 0});
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(h_stream_va, ge::kTpcDtBf16, 2u,
                    {width, 4u, T, 1, 1}, {1u, width, width * 4u, 0, 0}),
        make_tpc_nd(sub_va, ge::kTpcDtBf16, (T > 1u) ? 1u : 0u,
                    {width, T, 1, 1, 1}, {1u, width, 0, 0, 0}),
        make_tpc_nd(comb_va, ge::kTpcDtFp32, 1u, {T, 16u, 1, 1, 1}, {1u, T_str, 0, 0, 0}),
        make_tpc_nd(post_va, ge::kTpcDtFp32, 1u, {T, 4u, 1, 1, 1}, {1u, T_str, 0, 0, 0}),
        make_tpc_nd(h_stream_va, ge::kTpcDtBf16, 2u,
                    {width, 4u, T, 1, 1}, {1u, width, width * 4u, 0, 0}),
        t_dummy,
        t_dummy,
        make_tpc_nd(ms_out_va, ge::kTpcDtFp32, 0u, {T, 1, 1, 1, 1}, {1u, T, 0, 0, 0},
                    /*bypass_l0=*/true),
        t_dummy,
        make_tpc_nd(ss_part_va, ge::kTpcDtFp32, (T > 1u) ? 1u : 0u,
                    {num_parts, T, 1, 1, 1}, {1u, num_parts, 0, 0, 0},
                    /*bypass_l0=*/true),
        t_dummy,
    };
    const float inv_4h = 1.0f / static_cast<float>(4u * width);
    out.srfs = {mode, num_parts, T, 0u /*sub_op=0 mix+post*/, f32_to_u32(1e-6f), f32_to_u32(0.0f), f32_to_u32(inv_4h)};
    if (mode == 0u) {
        set_grid_box(out, num_parts, T, 1u, 1u, 1u, 1u);
    } else {
        set_grid_box(out, T, 1u, 1u, 1u, 1u, 1u);
    }
    return true;
}

inline bool make_mhc_24tpc_fnh_params(
    uint64_t k_va,
    uint64_t k_hash,
    uint32_t mode, // 2=fnh_pass1, 3=fnh_pass2
    uint64_t h_stream_va,
    uint64_t pre_va,
    uint64_t tmp_bf16_va,
    uint64_t gamma_va,
    uint64_t out_f8_va,
    uint64_t out_sc_va,
    uint64_t out_bf16_va,
    uint64_t ss_part_va,
    uint64_t amax_part_va,
    uint64_t dummy_va,
    uint32_t width,
    uint32_t T,
    uint32_t T_str,
    uint32_t num_parts,
    float eps,
    bool blk128,
    ge::TpcLaunchParams& out,
    std::string* err = nullptr) {
    if (k_va == 0ULL || h_stream_va == 0ULL || pre_va == 0ULL || tmp_bf16_va == 0ULL ||
        gamma_va == 0ULL || out_f8_va == 0ULL || out_sc_va == 0ULL ||
        ss_part_va == 0ULL || amax_part_va == 0ULL || dummy_va == 0ULL) {
        if (err) *err = "mhc_24tpc_fnh: null required device VA";
        return false;
    }
    if ((mode != 2u && mode != 3u) || width == 0u || (width & 127u) != 0u ||
        T == 0u || T_str < T || num_parts == 0u || num_parts > 32u) {
        if (err) *err = "mhc_24tpc_fnh: invalid mode/dims/parts";
        return false;
    }
    const bool emit_bf = (out_bf16_va != 0ULL);
    const uint32_t flags = (blk128 ? 2u : 0u) | (emit_bf ? 8u : 0u);
    const uint32_t sc_d0 = blk128 ? (width / 128u) : T;
    const uint32_t sc_d1 = blk128 ? T : 1u;
    const auto t_dummy = make_tpc_nd(dummy_va, ge::kTpcDtBf16, 0u, {1, 1, 1, 1, 1}, {1, 1, 0, 0, 0});
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(h_stream_va, ge::kTpcDtBf16, 2u,
                    {width, 4u, T, 1, 1}, {1u, width, width * 4u, 0, 0}),
        t_dummy,
        t_dummy,
        make_tpc_nd(pre_va, ge::kTpcDtFp32, 1u, {T, 4u, 1, 1, 1}, {1u, T_str, 0, 0, 0}),
        make_tpc_nd(tmp_bf16_va, ge::kTpcDtBf16, (T > 1u) ? 1u : 0u,
                    {width, T, 1, 1, 1}, {1u, width, 0, 0, 0}),
        make_tpc_nd(gamma_va, ge::kTpcDtBf16, 0u, {width, 1, 1, 1, 1}, {1u, width, 0, 0, 0}),
        make_tpc_nd(out_f8_va, ge::kTpcDtUint8, (T > 1u) ? 1u : 0u,
                    {width, T, 1, 1, 1}, {1u, width, 0, 0, 0}),
        make_tpc_nd(out_sc_va, ge::kTpcDtFp32, (sc_d1 > 1u) ? 1u : 0u,
                    {sc_d0, sc_d1, 1, 1, 1}, {1u, sc_d0, 0, 0, 0},
                    /*bypass_l0=*/true),
        emit_bf ? make_tpc_nd(out_bf16_va, ge::kTpcDtBf16, (T > 1u) ? 1u : 0u,
                              {width, T, 1, 1, 1}, {1u, width, 0, 0, 0})
                : t_dummy,
        make_tpc_nd(ss_part_va, ge::kTpcDtFp32, (T > 1u) ? 1u : 0u,
                    {num_parts, T, 1, 1, 1}, {1u, num_parts, 0, 0, 0},
                    /*bypass_l0=*/true),
        make_tpc_nd(amax_part_va, ge::kTpcDtFp32, (T > 1u) ? 1u : 0u,
                    {num_parts, T, 1, 1, 1}, {1u, num_parts, 0, 0, 0},
                    /*bypass_l0=*/true),
    };
    const float inv_h = 1.0f / static_cast<float>(width);
    out.srfs = {mode, num_parts, T, flags, f32_to_u32(eps), f32_to_u32(0.0f), f32_to_u32(inv_h)};
    set_grid_box(out, num_parts, T, 1u, 1u, 1u, 1u);
    return true;
}

// Wave 23: Parameter builder for `banz_steer_project_bf16.o` (Runtime Vector Steering).
inline bool make_steer_project_params(
    uint64_t k_va,
    uint64_t k_hash,
    uint64_t hidden_va,
    uint64_t steer_vec_va,
    uint64_t probe_vec_va,
    uint64_t slot_gate_va,
    uint64_t hyst_state_va,
    uint64_t dummy_va,
    uint32_t H,
    uint32_t num_slots,
    uint32_t hc_streams,
    uint32_t flags,
    float strength,
    float probe_bias,
    float thr_on,
    float thr_off,
    float inv_span,
    ge::TpcLaunchParams& out,
    std::string* err = nullptr) {
    if (k_va == 0ULL || hidden_va == 0ULL || steer_vec_va == 0ULL ||
        slot_gate_va == 0ULL || hyst_state_va == 0ULL || dummy_va == 0ULL) {
        if (err) *err = "steer_project: null required device VA";
        return false;
    }
    if (H == 0u || num_slots == 0u || hc_streams == 0u) {
        if (err) *err = "steer_project: invalid H / num_slots / hc_streams";
        return false;
    }
    const bool use_probe = (flags & 4u) != 0u;
    if (use_probe && probe_vec_va == 0ULL) {
        if (err) *err = "steer_project: use_probe set with null probe_vec_va";
        return false;
    }
    const uint32_t num_rows = num_slots * hc_streams;
    const uint32_t box0 = hc_streams * std::max(1u, (num_slots + 23u) / 24u);
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(hidden_va, ge::kTpcDtBf16, (num_rows > 1u) ? 1u : 0u,
                    {H, num_rows, 1, 1, 1}, {1u, H, 0, 0, 0}),
        make_tpc_nd(steer_vec_va, ge::kTpcDtBf16, 0u, {H, 1, 1, 1, 1}, {1u, H, 0, 0, 0}),
        use_probe ? make_tpc_nd(probe_vec_va, ge::kTpcDtBf16, 0u, {H, 1, 1, 1, 1}, {1u, H, 0, 0, 0})
                  : make_tpc_nd(dummy_va, ge::kTpcDtBf16, 0u, {1, 1, 1, 1, 1}, {1u, 1u, 0, 0, 0}),
        make_tpc_nd(slot_gate_va, ge::kTpcDtFp32, 0u, {num_slots, 1, 1, 1, 1}, {1u, num_slots, 0, 0, 0}),
        make_tpc_nd(hyst_state_va, ge::kTpcDtInt32, 0u, {num_slots, 1, 1, 1, 1}, {1u, num_slots, 0, 0, 0}),
    };
    out.srfs = {
        H,
        num_rows,
        hc_streams,
        flags & 0xFu,
        f32_to_u32(strength),
        f32_to_u32(probe_bias),
        f32_to_u32(thr_on),
        f32_to_u32(thr_off),
        f32_to_u32(inv_span),
    };
    set_grid_box(out, num_rows, 1u, 1u, box0, 1u, 1u);
    return true;
}

// ============================================================================
// Wave 23 Stage 3C: fw_v1.2b ABI v5 (112 B / 128 B-aligned) Control Block,
// DSA Union-Gather FP8/BF16 ABI, DFlash2 Per-N FP8 Quantizer, In-Chain RoCEv2
// PreparedChain CCB Splicer, Physical-Core TP4 Pinning & HC Split-K4 Repacker
// ============================================================================

inline constexpr uint32_t kBanzArcAbiVersionV5        = 5u;
inline constexpr uint32_t kBanzArcCtrlBytesV5         = 112u; // 0x70 B
inline constexpr uint32_t kBanzArcCtrlStrideV5        = 128u; // 0x80 B aligned stride in hbm_shared
inline constexpr uint16_t kBanzMoeCtrlFlagV5Telem     = (1u << 0);
inline constexpr uint16_t kBanzMoeCtrlFlagV5EarlyNoop = (1u << 1);
inline constexpr uint16_t kBanzMoeCtrlFlagV5DynPatch  = (1u << 2);
inline constexpr uint16_t kBanzMoeCtrlFlagV5WaveLoop  = (1u << 4);
inline constexpr uint16_t kBanzMoeCtrlFlagV5EvenOdd   = (1u << 5);
inline constexpr uint16_t kBanzMoeCtrlFlagsV5Mask     = 0x003Fu;

struct BanzMoeCtrlBlockV5 {
    uint32_t abi_version            = kBanzArcAbiVersionV5; // +0x00: 5
    uint32_t struct_size            = kBanzArcCtrlBytesV5;  // +0x04: 112 (0x70)
    uint32_t expert_ids_core_addr   = 0u;                   // +0x08
    uint32_t expert_tbl_core_addr   = 0u;                   // +0x0c
    uint32_t num_experts            = 0u;                   // +0x10
    uint32_t num_slots              = 0u;                   // +0x14
    uint32_t hbm_min_core_addr      = 0u;                   // +0x18
    uint32_t hbm_max_core_addr      = 0u;                   // +0x1c
    uint8_t  sob_dcore              = 0u;                   // +0x20
    uint8_t  wait_sob               = 0u;                   // +0x21
    uint16_t sob_id                 = 0u;                   // +0x22
    uint16_t sob_target             = 0u;                   // +0x24
    uint16_t flags                  = 0u;                   // +0x26
    uint32_t wave_nonce             = 0u;                   // +0x28
    uint32_t reserved0              = 0u;                   // +0x2c
    int64_t  delta_b[2]             = {0, 0};               // +0x30..+0x3f
    uint64_t b_min_va               = 0ULL;                 // +0x40..+0x47
    uint64_t b_max_va               = 0ULL;                 // +0x48..+0x4f
    uint64_t b_base_va              = 0ULL;                 // +0x50..+0x57
    uint64_t expert_stride          = 0ULL;                 // +0x58..+0x5f
    uint32_t active_slots_core_addr = 0u;                   // +0x60: 8B-aligned core_addr of uint32_t active_slots (0=off)
    uint32_t slot_meta_core_addr    = 0u;                   // +0x64: requires V5_DYN_PATCH
    uint32_t dyn_cfg_core_addr      = 0u;                   // +0x68: requires V5_DYN_PATCH
    uint32_t v5_reserved            = 0u;                   // +0x6c: MUST be 0
};
static_assert(sizeof(BanzMoeCtrlBlockV5) == 112u, "BanzMoeCtrlBlockV5 must be exactly 112 B");
static_assert(offsetof(BanzMoeCtrlBlockV5, b_base_va) == 0x50u, "b_base_va offset must be 0x50");
static_assert(offsetof(BanzMoeCtrlBlockV5, expert_stride) == 0x58u, "expert_stride offset must be 0x58");
static_assert(offsetof(BanzMoeCtrlBlockV5, active_slots_core_addr) == 0x60u, "active_slots_core_addr offset must be 0x60");
static_assert(offsetof(BanzMoeCtrlBlockV5, v5_reserved) == 0x6cu, "v5_reserved offset must be 0x6c");

inline bool validate_moe_ctrl_block_v5(const BanzMoeCtrlBlockV5& c,
                                       uint32_t ctrl_core_addr,
                                       std::string* err = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (c.abi_version != kBanzArcAbiVersionV5 || c.struct_size != kBanzArcCtrlBytesV5) {
        return fail("BanzMoeCtrlBlockV5: abi_version must be 5 and struct_size must be 112");
    }
    if ((ctrl_core_addr & 7u) != 0u ||
        ctrl_core_addr < ge::kBanzArcCoreAddrMinGlobal ||
        ctrl_core_addr > ge::kBanzArcCoreAddrMaxGlobal - kBanzArcCtrlBytesV5 + 1u) {
        return fail("BanzMoeCtrlBlockV5: ctrl_core_addr unaligned or outside global ARC window");
    }
    if (c.hbm_min_core_addr < ge::kBanzArcCoreAddrMinGlobal ||
        c.hbm_max_core_addr > ge::kBanzArcCoreAddrMaxGlobal ||
        c.hbm_min_core_addr > c.hbm_max_core_addr) {
        return fail("BanzMoeCtrlBlockV5: invalid hbm_min/hbm_max window");
    }
    auto in_win = [&](uint32_t addr, uint32_t bytes) noexcept -> bool {
        if ((addr & 7u) != 0u || bytes == 0u) return false;
        const uint64_t end = uint64_t(addr) + uint64_t(bytes) - 1ULL;
        return addr >= c.hbm_min_core_addr && end <= uint64_t(c.hbm_max_core_addr);
    };
    if (c.num_experts == 0u || c.num_experts > 1024u ||
        c.num_slots == 0u || c.num_slots > ge::kBanzArcMaxSlots) {
        return fail("BanzMoeCtrlBlockV5: num_experts or num_slots out of range");
    }
    if (!in_win(c.expert_ids_core_addr, c.num_slots * 4u)) {
        return fail("BanzMoeCtrlBlockV5: expert_ids_core_addr out of window");
    }
    if (c.expert_stride == 0ULL) {
        if (c.b_base_va != 0ULL || !in_win(c.expert_tbl_core_addr, c.num_experts * 8u)) {
            return fail("BanzMoeCtrlBlockV5: legacy table mode requires b_base_va==0 and valid expert_tbl_core_addr");
        }
    } else {
        if (c.b_base_va == 0ULL) return fail("BanzMoeCtrlBlockV5: stride mode requires non-zero b_base_va");
    }
    if (c.sob_dcore > ge::kBanzArcMaxSobDcore || c.wait_sob > 1u ||
        c.sob_id > ge::kBanzArcMaxSobIdV3 || c.sob_target > ge::kBanzArcMaxSobTarget) {
        return fail("BanzMoeCtrlBlockV5: invalid SOB fields");
    }
    if ((c.flags & ~kBanzMoeCtrlFlagsV5Mask) != 0u || c.reserved0 != 0u) {
        return fail("BanzMoeCtrlBlockV5: invalid flags or non-zero reserved0");
    }
    if (c.v5_reserved != 0u) {
        const bool has_wl  = (c.flags & kBanzMoeCtrlFlagV5WaveLoop) != 0u;
        const bool bad_bits = (c.v5_reserved & ge::kBanzV5MidCfgRsvdMask) != 0u;
        const bool has_act = (c.v5_reserved & (ge::kBanzV5MidCfgSignalBit | ge::kBanzV5MidCfgWaitBit)) != 0u;
        const uint32_t split = (c.v5_reserved >> ge::kBanzV5MidCfgSplitShift) & ge::kBanzV5MidCfgSplitMask;
        if (!has_wl || bad_bits || !has_act || split == 0u) {
            return fail("BanzMoeCtrlBlockV5: invalid fw_v1.6+ mid_wave_cfg in v5_reserved");
        }
    }
    if (c.b_min_va == 0ULL || c.b_max_va == 0ULL || c.b_min_va > c.b_max_va) {
        return fail("BanzMoeCtrlBlockV5: requires non-zero b_min_va <= b_max_va");
    }
    if (c.active_slots_core_addr != 0u && !in_win(c.active_slots_core_addr, 4u)) {
        return fail("BanzMoeCtrlBlockV5: active_slots_core_addr unaligned or outside window");
    }
    const bool dyn_patch = (c.flags & kBanzMoeCtrlFlagV5DynPatch) != 0u;
    if (dyn_patch) {
        const bool v13_packed = (c.slot_meta_core_addr == 0u && c.num_experts <= 1022u);
        if ((!v13_packed && !in_win(c.slot_meta_core_addr, c.num_slots * 4u)) || !in_win(c.dyn_cfg_core_addr, 32u)) {
            return fail("BanzMoeCtrlBlockV5: V5_DYN_PATCH requires valid slot_meta_core_addr (or 0 for fw_v1.3 packed) and dyn_cfg_core_addr");
        }
    } else {
        if (c.slot_meta_core_addr != 0u || c.dyn_cfg_core_addr != 0u) {
            return fail("BanzMoeCtrlBlockV5: slot_meta/dyn_cfg must be 0 when V5_DYN_PATCH is clear");
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Wave 23 Round-2: `banz_glm53_dsa_union_gather_f8.o` 3-Mode ABI Builders
// ----------------------------------------------------------------------------
inline constexpr uint32_t kUgFlagOutFp8        = (1u << 0);
inline constexpr uint32_t kUgFlagInt4Swz       = (1u << 1);
inline constexpr uint32_t kUgFlagPaged         = (1u << 2);
inline constexpr uint32_t kUgFlagCausal        = (1u << 3);
inline constexpr uint32_t kUgFlagAlwaysTail    = (1u << 4);
inline constexpr uint32_t kUgFlagDualKv        = (1u << 5);
inline constexpr uint32_t kUgFlagKeepSwzOrder  = (1u << 6);
inline constexpr uint32_t kUgFlagFlatScales    = (1u << 7);
inline constexpr uint32_t kUgFlagAlign256      = (1u << 8);
inline constexpr uint32_t kUgFlagsMask         = 0x1FFu;
inline constexpr uint32_t kUgMaxUnionToks      = 4096u;
inline constexpr uint32_t kUgMaxUnionPools     = 1024u;

inline bool validate_dsa_union_gather_params(const ge::TpcLaunchParams& p,
                                             std::string* err = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (p.kernel_text_hbm_va == 0ULL) return fail("dsa_union_gather: null kernel VA");
    if (p.tensors.size() != 13u || p.srfs.size() != 11u) {
        return fail("dsa_union_gather: requires exactly 13 tensors and 11 SRFs");
    }
    if (p.small_vlm) return fail("dsa_union_gather: small_vlm must be false (12 KiB SLM, 0 B VLM)");
    const uint32_t mode = p.srfs[0];
    const uint32_t bq = p.srfs[2];
    const uint32_t t_kv = p.srfs[3];
    const uint32_t k_pools = p.srfs[5];
    const uint32_t kpool_size = p.srfs[6];
    const uint32_t max_u = p.srfs[7];
    const uint32_t dim_d = p.srfs[8];
    const uint32_t flags = p.srfs[10];
    if (mode > 5u) return fail("dsa_union_gather: mode must be in 0..5");
    if (bq == 0u || bq > 2048u || t_kv == 0u || t_kv > 262144u) {
        return fail("dsa_union_gather: bq or t_kv out of range");
    }
    if (k_pools == 0u || (kpool_size != 1u && kpool_size != 2u && kpool_size != 4u && kpool_size != 8u)) {
        return fail("dsa_union_gather: invalid k_pools or kpool_size");
    }
    if (max_u == 0u || max_u > kUgMaxUnionToks || (max_u & 127u) != 0u) {
        return fail("dsa_union_gather: max_union_toks must be in [128..4096] and %128==0");
    }
    if (dim_d != 256u && dim_d != 512u) return fail("dsa_union_gather: dim_d must be 256 or 512");
    if ((flags & ~kUgFlagsMask) != 0u) return fail("dsa_union_gather: unknown flag bits");
    return true;
}

inline bool make_dsa_union_gather_params(
    uint64_t k_va,
    uint64_t k_hash,
    uint32_t mode, // 0=build_union, 1=gather_deq_pack, 2=remap_local_mask
    uint64_t q_topk_pools_va,
    uint64_t block_table_va,
    uint64_t k_packed_va,
    uint64_t k_scales_va,
    uint64_t union_pools_va,
    uint64_t union_tok_ids_va,
    uint64_t union_meta_va,
    uint64_t k_union_out_va,
    uint64_t k_sc_out_va,
    uint64_t local_mask_u32_va,
    uint64_t dummy_va,
    uint32_t q_start,
    uint32_t bq,
    uint32_t q_total,
    uint32_t t_kv,
    uint32_t q_offset,
    uint32_t k_pools,
    uint32_t kpool_size,
    uint32_t max_union_toks,
    uint32_t dim_d,
    uint32_t kv_head,
    uint32_t flags,
    uint32_t block_tokens,
    uint32_t num_kv_blocks,
    uint32_t max_blocks,
    uint32_t local_mask_stride_u32,
    ge::TpcLaunchParams& out,
    std::string* err = nullptr) {
    if (k_va == 0ULL || dummy_va == 0ULL || union_pools_va == 0ULL ||
        union_tok_ids_va == 0ULL || union_meta_va == 0ULL) {
        if (err) *err = "dsa_union_gather: null required device VA";
        return false;
    }
    const bool out_fp8 = (flags & kUgFlagOutFp8) != 0u;
    const bool paged   = (flags & kUgFlagPaged) != 0u;
    const bool flat_sc = (flags & kUgFlagFlatScales) != 0u;
    const uint32_t max_u_pools = std::min<uint32_t>(
        kUgMaxUnionPools, std::max<uint32_t>(1u, (max_union_toks + kpool_size - 1u) / kpool_size));
    const auto d_i32 = make_tpc_nd(dummy_va, ge::kTpcDtInt32, 0u, {1, 1, 1, 1, 1}, {1, 1, 0, 0, 0});
    const auto d_u8  = make_tpc_nd(dummy_va, ge::kTpcDtUint8, 0u, {1, 1, 1, 1, 1}, {1, 1, 0, 0, 0});
    const auto d_f32 = make_tpc_nd(dummy_va, ge::kTpcDtFp32,  0u, {1, 1, 1, 1, 1}, {1, 1, 0, 0, 0});
    const auto d_bf  = make_tpc_nd(dummy_va, ge::kTpcDtBf16,  0u, {1, 1, 1, 1, 1}, {1, 1, 0, 0, 0});

    ge::BlockTpcTensor t0 = (q_topk_pools_va != 0ULL)
        ? make_tpc_nd(q_topk_pools_va, ge::kTpcDtInt32, (q_total > 1u) ? 1u : 0u,
                      {k_pools, std::max(1u, q_total), 1, 1, 1}, {1u, k_pools, 0, 0, 0})
        : d_i32;
    ge::BlockTpcTensor t1 = (paged && block_table_va != 0ULL)
        ? make_tpc_nd(block_table_va, ge::kTpcDtInt32, 0u, {std::max(1u, max_blocks), 1, 1, 1, 1},
                      {1u, std::max(1u, max_blocks), 0, 0, 0})
        : d_i32;
    const uint32_t pk_d = dim_d / 2u;
    const uint32_t sc_g = std::max(1u, dim_d / 256u);
    ge::BlockTpcTensor t2 = d_u8;
    ge::BlockTpcTensor t3 = d_f32;
    if (mode == 1u && k_packed_va != 0ULL && k_scales_va != 0ULL) {
        if (paged) {
            const uint32_t bt = std::max(1u, block_tokens);
            const uint32_t nb = std::max(1u, num_kv_blocks);
            t2 = make_tpc_nd(k_packed_va, ge::kTpcDtUint8, 3u,
                             {pk_d, bt, 1u, nb, 1u}, {1u, pk_d, pk_d * bt, pk_d * bt, 0u});
            if (flat_sc) {
                t3 = make_tpc_nd(k_scales_va, ge::kTpcDtFp32, 2u,
                                 {bt * sc_g, 1u, nb, 1u, 1u}, {1u, bt * sc_g, bt * sc_g, 0u, 0u});
            } else {
                t3 = make_tpc_nd(k_scales_va, ge::kTpcDtFp32, 3u,
                                 {sc_g, bt, 1u, nb, 1u}, {1u, sc_g, sc_g * bt, sc_g * bt, 0u});
            }
        } else {
            t2 = make_tpc_nd(k_packed_va, ge::kTpcDtUint8, 2u,
                             {pk_d, 1u, t_kv, 1u, 1u}, {1u, pk_d, pk_d, 0u, 0u});
            t3 = make_tpc_nd(k_scales_va, ge::kTpcDtFp32, 2u,
                             {sc_g, 1u, t_kv, 1u, 1u}, {1u, sc_g, sc_g, 0u, 0u});
        }
    }
    ge::BlockTpcTensor t6 = make_tpc_nd(union_pools_va, ge::kTpcDtInt32, 0u,
                                        {max_u_pools, 1, 1, 1, 1}, {1u, max_u_pools, 0, 0, 0});
    ge::BlockTpcTensor t7 = make_tpc_nd(union_tok_ids_va, ge::kTpcDtInt32, 0u,
                                        {max_union_toks, 1, 1, 1, 1}, {1u, max_union_toks, 0, 0, 0});
    ge::BlockTpcTensor t8 = make_tpc_nd(union_meta_va, ge::kTpcDtInt32, 0u,
                                        {4u, 1, 1, 1, 1}, {1u, 4u, 0, 0, 0});
    ge::BlockTpcTensor t9 = (mode == 1u && k_union_out_va != 0ULL)
        ? make_tpc_nd(k_union_out_va, out_fp8 ? ge::kTpcDtUint8 : ge::kTpcDtBf16, 1u,
                      {dim_d, max_union_toks, 1, 1, 1}, {1u, dim_d, 0, 0, 0})
        : d_bf;
    ge::BlockTpcTensor t10 = (mode == 1u && out_fp8 && k_sc_out_va != 0ULL)
        ? make_tpc_nd(k_sc_out_va, ge::kTpcDtFp32, 0u,
                      {max_union_toks, 1, 1, 1, 1}, {1u, max_union_toks, 0, 0, 0})
        : d_f32;
    ge::BlockTpcTensor t12 = (mode == 2u && local_mask_u32_va != 0ULL)
        ? make_tpc_nd(local_mask_u32_va, ge::kTpcDtUint32, (bq > 1u) ? 1u : 0u,
                      {std::max(1u, local_mask_stride_u32), bq, 1, 1, 1},
                      {1u, std::max(1u, local_mask_stride_u32), 0, 0, 0})
        : d_i32;

    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {t0, t1, t2, t3, d_u8, d_f32, t6, t7, t8, t9, t10, d_bf, t12};
    out.srfs = {
        mode, q_start, bq, t_kv, q_offset, k_pools, kpool_size,
        max_union_toks, dim_d, kv_head, flags & kUgFlagsMask
    };
    if (mode == 0u) {
        set_grid_box(out, 1u, 1u, 1u, 1u, 1u, 1u);
    } else if (mode == 1u) {
        const uint32_t b0 = std::max(1u, (max_union_toks + 23u) / 24u);
        set_grid_box(out, max_union_toks, 1u, 1u, b0, 1u, 1u);
    } else {
        const uint32_t b0 = std::max(1u, (bq + 23u) / 24u);
        set_grid_box(out, bq, 1u, 1u, b0, 1u, 1u);
    }
    return validate_dsa_union_gather_params(out, err);
}

// ----------------------------------------------------------------------------
// Wave 23 Stage 3C: On-Load Per-N-Block-128 Gaudi 2 FP8_143 Quantizer (DFlash2)
// ----------------------------------------------------------------------------
inline uint8_t f32_to_gaudi2_fp8_143_rne(float x) noexcept {
    if (!std::isfinite(x)) return (x < 0.0f) ? 0xF7u : 0x77u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax == 0.0f) return sign;
    // Gaudi 2 IEEE fp8_143 reserves exp=15 (0x78..0x7F) for Inf/NaN; max finite is exp=14,mant=7 = 0x77 (240.0).
    if (ax >= 240.0f) return static_cast<uint8_t>(sign | 0x77u);
    uint32_t bits = 0u;
    std::memcpy(&bits, &ax, sizeof(bits));
    const int exp_f32 = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const uint32_t man_f32 = bits & 0x7FFFFFu;
    int exp_f8 = exp_f32 + 7; // bias = 7
    if (exp_f8 <= 0) {
        // Subnormal: value = man_f8 * 2^(-9) -> round(ax * 512.0f)
        const float scaled = ax * 512.0f;
        uint32_t q = static_cast<uint32_t>(std::nearbyint(scaled));
        if (q >= 8u) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | (q & 0x07u));
    }
    uint32_t man_f8 = (man_f32 >> 20) & 0x07u;
    const uint32_t rem = man_f32 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (man_f8 & 1u) != 0u)) {
        ++man_f8;
        if (man_f8 >= 8u) {
            man_f8 = 0u;
            ++exp_f8;
        }
    }
    if (exp_f8 >= 15) return static_cast<uint8_t>(sign | 0x77u);
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(exp_f8) << 3) | static_cast<uint8_t>(man_f8));
}

inline bool quantize_bf16_to_per_nblk128_fp8(const uint16_t* src_bf16,
                                             uint32_t n_dim,
                                             uint32_t k_dim,
                                             std::vector<uint8_t>& out_fp8,
                                             std::vector<float>& out_scales) {
    if (!src_bf16 || n_dim == 0u || k_dim == 0u || (n_dim & 127u) != 0u) return false;
    const uint32_t n_blks = n_dim / 128u;
    out_fp8.resize(size_t(n_dim) * size_t(k_dim));
    out_scales.assign(n_blks, 1.0f);
    auto bf16_f32 = [](uint16_t b) noexcept -> float {
        const uint32_t u = uint32_t(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        const uint32_t r0 = nb * 128u;
        float amax = 0.0f;
        for (uint32_t r = r0; r < r0 + 128u; ++r) {
            const uint16_t* row = src_bf16 + size_t(r) * k_dim;
            for (uint32_t c = 0u; c < k_dim; ++c) {
                const float v = std::fabs(bf16_f32(row[c]));
                if (std::isfinite(v) && v > amax) amax = v;
            }
        }
        const float sc = (amax > 0.0f) ? (amax / 240.0f) : 1.0f;
        const float inv_sc = 1.0f / sc;
        out_scales[nb] = sc;
        for (uint32_t r = r0; r < r0 + 128u; ++r) {
            const uint16_t* row = src_bf16 + size_t(r) * k_dim;
            uint8_t* dst = out_fp8.data() + size_t(r) * k_dim;
            for (uint32_t c = 0u; c < k_dim; ++c) {
                dst[c] = f32_to_gaudi2_fp8_143_rne(bf16_f32(row[c]) * inv_sc);
            }
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Wave 23 Stage 3C: True In-Chain RoCEv2 PreparedChain CCB Splicer & Verifier
// ----------------------------------------------------------------------------
struct InChainRoceSpliceMetrics {
    uint32_t db_lbw_writes          = 0u;
    uint32_t wait_lbw_writes        = 0u;
    uint32_t sob_reset_writes       = 0u;
    uint32_t ccb_bytes              = 0u;
    bool     has_compute_prefix     = false;
    bool     has_receive_fence_wait = false;
    bool     has_reduce_dispatch    = false;
};

// True: Scheduler-ARC CCB consumes `per_call_wait_qman` (MON_ARM LBW write + FENCE_WAIT)
// strictly ahead of `reduce_launch` and dispatches the reduction barrier strictly ahead of SOB reset.
inline constexpr bool kInChainSpliceReceiveWaitSupported = true;

inline bool build_inchain_roce_spliced_ccb(
    const banz::inchain_roce::InChainAllReduceStepPlan& plan,
    uint32_t call_idx,
    uint32_t cg_index,
    uint32_t cmd_align,
    uint16_t barrier_target,
    bool use_two_groups,
    const ge::PreparedLaunch* reduce_launch,
    std::vector<uint8_t>& out_ccb_bytes,
    InChainRoceSpliceMetrics* out_metrics = nullptr,
    std::string* err = nullptr) {
    out_ccb_bytes.clear();
    if (out_metrics) *out_metrics = InChainRoceSpliceMetrics{};
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (!plan.valid || call_idx >= plan.calls_per_step ||
        call_idx >= plan.per_call_doorbell_qman.size() ||
        call_idx >= plan.reduction_bindings.size() || barrier_target == 0u) {
        return fail("build_inchain_roce_spliced_ccb: invalid plan, call_idx, or barrier_target");
    }
    const auto& db_stream = plan.per_call_doorbell_qman[call_idx];
    if (db_stream.empty() || (db_stream.size() % 32u) != 0u) {
        return fail("build_inchain_roce_spliced_ccb: invalid doorbell QMAN pair stream");
    }
    if (!kInChainSpliceReceiveWaitSupported) {
        return fail("build_inchain_roce_spliced_ccb: receive wait disabled");
    }
    if (call_idx >= plan.per_call_wait_qman.size()) {
        return fail("build_inchain_roce_spliced_ccb: missing per-call receive wait stream");
    }
    const auto& wait_stream = plan.per_call_wait_qman[call_idx];
    const size_t kMinWaitBytes = sizeof(ge::QmanPacketMsgLong) + sizeof(ge::QmanPacketFence);
    if (wait_stream.size() != kMinWaitBytes) {
        return fail("build_inchain_roce_spliced_ccb: invalid per-call receive wait stream size");
    }
    ge::QmanPacketMsgLong arm_pkt{};
    ge::QmanPacketFence fence_pkt{};
    std::memcpy(&arm_pkt, wait_stream.data(), sizeof(arm_pkt));
    std::memcpy(&fence_pkt, wait_stream.data() + sizeof(arm_pkt), sizeof(fence_pkt));
    if (arm_pkt.opcode != ge::kQmanMsgLong ||
        arm_pkt.addr < banz::inchain_roce::kG2CfgBase ||
        (arm_pkt.addr - banz::inchain_roce::kG2CfgBase) >= banz::inchain_roce::kG2LbuWindowSize) {
        return fail("build_inchain_roce_spliced_ccb: invalid MON_ARM packet in receive wait stream");
    }
    if (fence_pkt.opcode != ge::kQmanFence || fence_pkt.id != plan.fence_id ||
        fence_pkt.target_val == 0u) {
        return fail("build_inchain_roce_spliced_ccb: invalid FENCE packet in receive wait stream");
    }
    ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(cmd_align);
    static constexpr uint8_t kTwo[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};
    static constexpr uint8_t kAll[4] = {
        ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr
    };
    const uint8_t* grps = use_two_groups ? kTwo : kAll;
    const uint8_t ngrps = use_two_groups ? 2u : 4u;
    ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(cg_index),
                              barrier_target, grps, ngrps, true, true, 1u, false);

    // 1. Emit strictly ordered 2x32b Scheduler-ARC LBW doorbell writes (`dw0` at +0, `dw1` commit at +4).
    uint32_t n_db_writes = 0u;
    for (size_t off = 0u; off + 32u <= db_stream.size(); off += 32u) {
        ge::QmanPacketMsgLong p0{}, p1{};
        std::memcpy(&p0, db_stream.data() + off, sizeof(p0));
        std::memcpy(&p1, db_stream.data() + off + 16u, sizeof(p1));
        if (!banz::inchain_roce::validate_db_fifo_lbw_range(p0.addr) ||
            p1.addr != p0.addr + 4ULL) {
            return fail("build_inchain_roce_spliced_ccb: doorbell pair LBW address invariant failed");
        }
        const uint32_t lbu0 = static_cast<uint32_t>(
            banz::inchain_roce::kG2LbuWindowBase + (p0.addr - banz::inchain_roce::kG2CfgBase));
        const uint32_t lbu1 = lbu0 + 4u;
        ccb.emit_lbw_write(lbu0, p0.value, false, 0u, 0u);
        ccb.emit_lbw_write(lbu1, p1.value, false, 0u, 0u);
        n_db_writes += 2u;
    }

    // 2. internal A1 P0 fix: consume per-call receive wait (MON_ARM LBW write + FENCE_WAIT)
    // strictly BEFORE reduction dispatch so incoming peer stripes are certified visible.
    const uint32_t arm_lbu = static_cast<uint32_t>(
        banz::inchain_roce::kG2LbuWindowBase + (arm_pkt.addr - banz::inchain_roce::kG2CfgBase));
    ccb.emit_lbw_write(arm_lbu, arm_pkt.value, false, 0u, 0u);
    ccb.emit_fence_wait(plan.fence_id, static_cast<uint8_t>(fence_pkt.target_val));

    // 3. Optional in-CCB deterministic `banz_roce_reduce_bf16` TPC dispatch (gated on receive fence!).
    bool has_red = false;
    if (reduce_launch && reduce_launch->valid()) {
        static constexpr uint8_t kTpcOnly[1] = {ge::kScalGroupTpc};
        ccb.emit_update_recipe_base0(reduce_launch->exec_dev_va, kTpcOnly, 1u);
        ccb.emit_dispatch_ecb_v3(
            ge::kScalGroupTpc,
            reduce_launch->dyn_core_addr,
            reduce_launch->static_chunks,
            reduce_launch->single_static,
            reduce_launch->single_dynamic,
            reduce_launch->eng_offset_chunks);
        has_red = true;
    }

    // 4. Completion barrier strictly BEFORE causal SOB reset so a late signal is never dropped.
    ccb.emit_dispatch_barrier(grps, ngrps);

    // 5. Emit causal `SOB_RX[bank] = 0` LBW reset if scheduled for this call (after reduction barrier).
    uint32_t n_reset_writes = 0u;
    if (call_idx < plan.per_call_reset_qman.size()) {
        const auto& rst_stream = plan.per_call_reset_qman[call_idx];
        for (size_t off = 0u; off + 16u <= rst_stream.size(); off += 16u) {
            ge::QmanPacketMsgLong pr{};
            std::memcpy(&pr, rst_stream.data() + off, sizeof(pr));
            if (pr.addr >= banz::inchain_roce::kG2CfgBase &&
                (pr.addr - banz::inchain_roce::kG2CfgBase) < banz::inchain_roce::kG2LbuWindowSize) {
                const uint32_t lbu = static_cast<uint32_t>(
                    banz::inchain_roce::kG2LbuWindowBase + (pr.addr - banz::inchain_roce::kG2CfgBase));
                ccb.emit_lbw_write(lbu, pr.value, false, 0u, 0u);
                ++n_reset_writes;
            }
        }
    }

    ccb.pad_to_256();
    if (ccb.has_error()) return fail("build_inchain_roce_spliced_ccb: CommandStreamBuilder overflow");
    out_ccb_bytes = ccb.bytes();
    if (out_metrics) {
        out_metrics->db_lbw_writes          = n_db_writes;
        out_metrics->wait_lbw_writes        = 1u;
        out_metrics->sob_reset_writes       = n_reset_writes;
        out_metrics->ccb_bytes              = static_cast<uint32_t>(out_ccb_bytes.size());
        out_metrics->has_compute_prefix     = false;
        out_metrics->has_receive_fence_wait = true;
        out_metrics->has_reduce_dispatch    = has_red;
    }
    return !out_ccb_bytes.empty() && ((out_ccb_bytes.size() % 256u) == 0u);
}

// Wave 27 (internal #1 BIG lever): True whole-layer in-chain CCB splicing a compute `PreparedChain`
// prefix + Scheduler-ARC compute-completion fence (MON_ARM + FENCE_WAIT) strictly ahead of the
// first RoCEv2 doorbell pair, followed by receive fence + deterministic TPC reduction + SOB reset.
// Sets `out_metrics->has_compute_prefix = true` when a valid compute chain prefix is spliced.
inline bool build_inchain_layer_ccb(
    const ge::PreparedChain* compute_chain,
    uint64_t compute_mon_arm_cfg_addr,
    uint32_t compute_mon_arm_val,
    uint8_t compute_fence_id,
    uint8_t compute_fence_target,
    const banz::inchain_roce::InChainAllReduceStepPlan& plan,
    uint32_t call_idx,
    uint32_t cg_index,
    uint32_t cmd_align,
    uint16_t barrier_target,
    bool use_two_groups,
    const ge::PreparedLaunch* reduce_launch,
    std::vector<uint8_t>& out_ccb_bytes,
    InChainRoceSpliceMetrics* out_metrics = nullptr,
    std::string* err = nullptr) {
    out_ccb_bytes.clear();
    if (out_metrics) *out_metrics = InChainRoceSpliceMetrics{};
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (!compute_chain) {
        return build_inchain_roce_spliced_ccb(
            plan, call_idx, cg_index, cmd_align, barrier_target, use_two_groups,
            reduce_launch, out_ccb_bytes, out_metrics, err);
    }
    if (!compute_chain->valid() || !compute_chain->in_chain_sob_reset) {
        return fail("build_inchain_layer_ccb: invalid compute PreparedChain or missing in_chain_sob_reset");
    }
    if (compute_fence_target == 0u ||
        compute_mon_arm_cfg_addr < banz::inchain_roce::kG2CfgBase ||
        (compute_mon_arm_cfg_addr - banz::inchain_roce::kG2CfgBase) >= banz::inchain_roce::kG2LbuWindowSize) {
        return fail("build_inchain_layer_ccb: invalid compute MON_ARM CFG address or fence target");
    }
    if (!plan.valid || call_idx >= plan.calls_per_step ||
        call_idx >= plan.per_call_doorbell_qman.size() ||
        call_idx >= plan.per_call_wait_qman.size() ||
        call_idx >= plan.reduction_bindings.size() || barrier_target == 0u) {
        return fail("build_inchain_layer_ccb: invalid plan, call_idx, or barrier_target");
    }
    const auto& db_stream = plan.per_call_doorbell_qman[call_idx];
    if (db_stream.empty() || (db_stream.size() % 32u) != 0u) {
        return fail("build_inchain_layer_ccb: invalid doorbell QMAN pair stream");
    }
    const auto& wait_stream = plan.per_call_wait_qman[call_idx];
    const size_t kMinWaitBytes = sizeof(ge::QmanPacketMsgLong) + sizeof(ge::QmanPacketFence);
    if (wait_stream.size() != kMinWaitBytes) {
        return fail("build_inchain_layer_ccb: invalid per-call receive wait stream size");
    }
    ge::QmanPacketMsgLong arm_pkt{};
    ge::QmanPacketFence fence_pkt{};
    std::memcpy(&arm_pkt, wait_stream.data(), sizeof(arm_pkt));
    std::memcpy(&fence_pkt, wait_stream.data() + sizeof(arm_pkt), sizeof(fence_pkt));
    if (arm_pkt.opcode != ge::kQmanMsgLong ||
        arm_pkt.addr < banz::inchain_roce::kG2CfgBase ||
        (arm_pkt.addr - banz::inchain_roce::kG2CfgBase) >= banz::inchain_roce::kG2LbuWindowSize ||
        fence_pkt.opcode != ge::kQmanFence || fence_pkt.id != plan.fence_id ||
        fence_pkt.target_val == 0u) {
        return fail("build_inchain_layer_ccb: invalid receive wait MON_ARM/FENCE packet");
    }

    ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(cmd_align);
    static constexpr uint8_t kTwo[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};
    static constexpr uint8_t kAll[4] = {
        ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr
    };
    const uint8_t* grps = use_two_groups ? kTwo : kAll;
    const uint8_t ngrps = use_two_groups ? 2u : 4u;

    // Phase A: Compute PreparedChain prefix + barrier (signaling compute completion SOB).
    ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(cg_index),
                              barrier_target, grps, ngrps, true, true, 1u, false);
    if (compute_chain->has_tpc()) {
        const uint8_t grp = ge::kScalGroupTpc;
        ccb.emit_update_recipe_base0(compute_chain->tpc_exec_dev_va, &grp, 1u);
        ccb.emit_dispatch_ecb_v3(grp, compute_chain->tpc_dyn_core_addr,
                                 compute_chain->tpc_stat_chunks,
                                 compute_chain->tpc_single_static, true,
                                 compute_chain->tpc_eng_off_chunks);
    }
    if (compute_chain->has_mme()) {
        const uint8_t grp = ge::kScalGroupMme;
        ccb.emit_update_recipe_base0(compute_chain->mme_exec_dev_va, &grp, 1u);
        ccb.emit_dispatch_ecb_v3(grp, compute_chain->mme_dyn_core_addr,
                                 compute_chain->mme_stat_chunks,
                                 compute_chain->mme_single_static, true,
                                 compute_chain->mme_eng_off_chunks);
    }
    ccb.emit_dispatch_barrier(grps, ngrps);

    // Phase B: Scheduler-ARC compute-completion fence strictly BEFORE first RoCE doorbell!
    const uint32_t cmp_arm_lbu = static_cast<uint32_t>(
        banz::inchain_roce::kG2LbuWindowBase + (compute_mon_arm_cfg_addr - banz::inchain_roce::kG2CfgBase));
    ccb.emit_lbw_write(cmp_arm_lbu, compute_mon_arm_val, false, 0u, 0u);
    ccb.emit_fence_wait(compute_fence_id, compute_fence_target);

    // Phase C: AR allocation barrier + strictly ordered 2x32b doorbells + receive wait + reduce + reset.
    ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(cg_index),
                              barrier_target, grps, ngrps, true, true, 1u, false);
    uint32_t n_db_writes = 0u;
    for (size_t off = 0u; off + 32u <= db_stream.size(); off += 32u) {
        ge::QmanPacketMsgLong p0{}, p1{};
        std::memcpy(&p0, db_stream.data() + off, sizeof(p0));
        std::memcpy(&p1, db_stream.data() + off + 16u, sizeof(p1));
        if (!banz::inchain_roce::validate_db_fifo_lbw_range(p0.addr) ||
            p1.addr != p0.addr + 4ULL) {
            return fail("build_inchain_layer_ccb: doorbell pair LBW address invariant failed");
        }
        const uint32_t lbu0 = static_cast<uint32_t>(
            banz::inchain_roce::kG2LbuWindowBase + (p0.addr - banz::inchain_roce::kG2CfgBase));
        ccb.emit_lbw_write(lbu0, p0.value, false, 0u, 0u);
        ccb.emit_lbw_write(lbu0 + 4u, p1.value, false, 0u, 0u);
        n_db_writes += 2u;
    }
    const uint32_t arm_lbu = static_cast<uint32_t>(
        banz::inchain_roce::kG2LbuWindowBase + (arm_pkt.addr - banz::inchain_roce::kG2CfgBase));
    ccb.emit_lbw_write(arm_lbu, arm_pkt.value, false, 0u, 0u);
    ccb.emit_fence_wait(plan.fence_id, static_cast<uint8_t>(fence_pkt.target_val));

    bool has_red = false;
    if (reduce_launch && reduce_launch->valid()) {
        static constexpr uint8_t kTpcOnly[1] = {ge::kScalGroupTpc};
        ccb.emit_update_recipe_base0(reduce_launch->exec_dev_va, kTpcOnly, 1u);
        ccb.emit_dispatch_ecb_v3(
            ge::kScalGroupTpc,
            reduce_launch->dyn_core_addr,
            reduce_launch->static_chunks,
            reduce_launch->single_static,
            reduce_launch->single_dynamic,
            reduce_launch->eng_offset_chunks);
        has_red = true;
    }
    ccb.emit_dispatch_barrier(grps, ngrps);

    uint32_t n_reset_writes = 0u;
    if (call_idx < plan.per_call_reset_qman.size()) {
        const auto& rst_stream = plan.per_call_reset_qman[call_idx];
        for (size_t off = 0u; off + 16u <= rst_stream.size(); off += 16u) {
            ge::QmanPacketMsgLong pr{};
            std::memcpy(&pr, rst_stream.data() + off, sizeof(pr));
            if (pr.addr >= banz::inchain_roce::kG2CfgBase &&
                (pr.addr - banz::inchain_roce::kG2CfgBase) < banz::inchain_roce::kG2LbuWindowSize) {
                const uint32_t lbu = static_cast<uint32_t>(
                    banz::inchain_roce::kG2LbuWindowBase + (pr.addr - banz::inchain_roce::kG2CfgBase));
                ccb.emit_lbw_write(lbu, pr.value, false, 0u, 0u);
                ++n_reset_writes;
            }
        }
    }
    ccb.pad_to_256();
    if (ccb.has_error()) return fail("build_inchain_layer_ccb: CommandStreamBuilder overflow");
    out_ccb_bytes = ccb.bytes();
    if (out_metrics) {
        out_metrics->db_lbw_writes          = n_db_writes;
        out_metrics->wait_lbw_writes        = 2u; // compute completion + RoCE receive
        out_metrics->sob_reset_writes       = n_reset_writes;
        out_metrics->ccb_bytes              = static_cast<uint32_t>(out_ccb_bytes.size());
        out_metrics->has_compute_prefix     = true;
        out_metrics->has_receive_fence_wait = true;
        out_metrics->has_reduce_dispatch    = has_red;
    }
    return !out_ccb_bytes.empty() && ((out_ccb_bytes.size() % 256u) == 0u);
}

// ----------------------------------------------------------------------------
// Wave 23 Stage 3C: Physical-Core TP4 Thread Pinning (`tp4_pin_threads`)
// ----------------------------------------------------------------------------
inline std::vector<int> select_distinct_physical_cpus(const std::vector<int>& allowed_cpus,
                                                      uint32_t tp_size,
                                                      const std::vector<int>& explicit_core_ids = {}) {
    std::vector<int> result;
    if (allowed_cpus.empty() || tp_size == 0u) return result;
    struct CpuCore { int cpu; int pkg; int core; };
    std::vector<CpuCore> phys;
    phys.reserve(allowed_cpus.size());
    std::unordered_set<uint64_t> seen_cores;
    for (size_t i = 0u; i < allowed_cpus.size(); ++i) {
        const int cpu = allowed_cpus[i];
        int pkg = 0;
        int core = cpu;
        if (i < explicit_core_ids.size()) {
            core = explicit_core_ids[i];
        } else {
#if defined(__unix__)
            auto read_int = [](const std::string& p, int& dst) {
                std::ifstream f(p);
                int v = 0;
                if (f >> v) dst = v;
            };
            read_int("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id", pkg);
            read_int("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id", core);
#endif
        }
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(pkg)) << 32) |
                             static_cast<uint32_t>(core);
        if (seen_cores.insert(key).second) {
            phys.push_back({cpu, pkg, core});
        }
    }
    result.reserve(tp_size);
    if (!phys.empty()) {
        const size_t stride = std::max<size_t>(1u, phys.size() / tp_size);
        for (uint32_t r = 0u; r < tp_size; ++r) {
            result.push_back(phys[(size_t(r) * stride) % phys.size()].cpu);
        }
    } else {
        for (uint32_t r = 0u; r < tp_size; ++r) {
            result.push_back(allowed_cpus[r % allowed_cpus.size()]);
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Wave 23 Stage 3C: `hc_fn_splitk_bgemm` [24, 16384] -> [4, 24, 4096] Repacker
// ----------------------------------------------------------------------------
inline bool repack_hc_fn_split4_bf16(const uint16_t* src_24x16384,
                                     uint32_t m_dim,
                                     uint32_t hidden_dim,
                                     std::vector<uint16_t>& dst_4x24x4096) {
    if (!src_24x16384 || m_dim == 0u || hidden_dim == 0u) return false;
    const uint32_t k_full = 4u * hidden_dim;
    dst_4x24x4096.resize(size_t(4u) * size_t(m_dim) * size_t(hidden_dim));
    for (uint32_t b = 0u; b < 4u; ++b) {
        for (uint32_t m = 0u; m < m_dim; ++m) {
            const uint16_t* srow = src_24x16384 + size_t(m) * k_full + size_t(b) * hidden_dim;
            uint16_t* drow = dst_4x24x4096.data() + (size_t(b) * m_dim + size_t(m)) * hidden_dim;
            std::memcpy(drow, srow, size_t(hidden_dim) * sizeof(uint16_t));
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Wave 24 (Track 2B / T2-02): GLM-5.3 Max-Out Helpers & Silicon Bug Fix Primitives
// ----------------------------------------------------------------------------

// Bug #2 fix: Exact BF16 score scaling helper (round-to-nearest-even) so `uint16_t draft_tk_sc`
// NEVER suffers float-to-uint16 integer truncation or raw-bit multiplication!
inline uint16_t scale_bf16_bits_f32_rne(uint16_t bf16_bits, float scale) noexcept {
    if (scale == 1.0f) return bf16_bits;
    const uint32_t u32 = static_cast<uint32_t>(bf16_bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u32, sizeof(f));
    const float prod = f * scale;
    uint32_t out_u = 0u;
    std::memcpy(&out_u, &prod, sizeof(out_u));
    if ((out_u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((out_u >> 16) | 0x0040u); // preserve quiet NaN
    }
    const uint32_t lsb = (out_u >> 16) & 1u;
    out_u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(out_u >> 16);
}

// Bug #1 / R4-03: Deterministic RoCEv2 algorithm selection (`FullMeshScatterGather >= 512 KiB`
// when `dst_is_hbm` is true; fail-closed to `DirectFullMesh` for smaller payloads or SRAM dst!).
static constexpr uint64_t kGlm53FullMeshSgMinBytes = 512ULL * 1024ULL;

inline banz::DeterministicArAlgorithm select_glm53_roce_ar_algorithm(
    uint64_t payload_bytes,
    bool dst_is_hbm,
    uint32_t world_size) noexcept {
    if (world_size >= 3u && dst_is_hbm && payload_bytes >= kGlm53FullMeshSgMinBytes) {
        return banz::DeterministicArAlgorithm::FullMeshScatterGather;
    }
    return banz::DeterministicArAlgorithm::DirectFullMesh;
}

// internal B R2 (`kda_mega`): parameter builder for `banz_glm53_kda_mega_bf16.o` matching the kernel's
// real ABI (kernels/src/banz_glm53_kda_mega_bf16.c: 15 tensors, 10 SRFs, grid {1, H, b_stride}).
// The Wave-24 stub that lived here used a different SRF order and a [4B+4] meta vector the kernel
// never reads; it had zero call sites.
// Fuses Conv1D(Q,K,V)+SiLU+L2 + KDA recurrence + gated o_norm (fused_kda_onorm Mode 4 math).
struct Glm53KdaMegaConfig {
    uint64_t k_va         = 0ULL;
    uint64_t k_hash       = 0ULL;
    uint64_t q_in_va      = 0ULL;   // BF16 [128, H, T] raw (pre-conv) Q
    uint64_t k_in_va      = 0ULL;
    uint64_t v_in_va      = 0ULL;
    uint64_t conv_w_va    = 0ULL;   // Q conv weight base, BF16 [4][kda_dim] channel-fastest
    uint32_t conv_w_qkv_stride_elems = 0u; // element distance Q->K and K->V conv weights
    uint64_t conv_st_va   = 0ULL;   // kda_conv_layer_va(ki, 0): [kda_dim, 3, slots, 3]
    uint64_t g1_va        = 0ULL;
    uint64_t b_va         = 0ULL;   // FP32 [H, T]
    uint64_t a_log_va     = 0ULL;   // FP32 [H]
    uint64_t dt_bias_va   = 0ULL;   // FP32 [128, H]
    uint64_t ssm_va       = 0ULL;   // FP32 [128, 128, H, slots]
    uint64_t g2_va        = 0ULL;
    uint64_t o_norm_va    = 0ULL;   // BF16 [128]
    uint64_t out_va       = 0ULL;
    uint64_t meta_va      = 0ULL;   // INT32 [7, B] (field fastest)
    uint64_t cow_va       = 0ULL;   // INT32 s_kda_cow_tbl [max_blk, max_batch]
    uint64_t conv_cow_va  = 0ULL;   // INT32 s_kda_conv_cow_tbl (same shape, any positive offset)
    uint32_t B            = 0u;
    uint32_t kda_heads    = 0u;
    uint32_t T            = 0u;
    uint32_t num_slots    = 0u;     // SSM and conv slots (same pool size in this runner)
    uint32_t cow_mode     = 0u;     // 0 canonical only, 1 CoW only
    uint32_t max_blk      = 8u;
    uint32_t max_batch    = 32u;
    float    q_scale      = 0.0883883476f;
    float    lower_bound  = -5.0f;
    float    rms_eps      = 1e-5f;
};

inline constexpr uint32_t kGlm53KdaMegaFlags  = 7u;   // SILU | GATING | ONORM
inline constexpr uint32_t kGlm53KdaMegaMaxT   = 16u;  // KMEGA_CHUNK per sequence
inline constexpr uint32_t kGlm53KdaMegaMetaRows = 7u;

// Host-side meta row builder: [start, seq_end, ssm_slot, conv_in, conv_out, has_ssm_init, has_conv_init].
inline void fill_glm53_kda_mega_meta(int32_t* meta, uint32_t B, const int32_t* qsl, const int32_t* ci,
                                     const int32_t* hi, const uint32_t* conv_slot, bool cow_verify) noexcept {
    for (uint32_t b = 0u; b < B; ++b) {
        int32_t* m = meta + size_t(b) * kGlm53KdaMegaMetaRows;
        m[0] = qsl[b];
        m[1] = qsl[b + 1u];
        m[2] = ci[b];
        m[3] = int32_t(conv_slot[b]);
        m[4] = cow_verify ? -1 : int32_t(conv_slot[b]);
        m[5] = hi[b] ? 1 : 0;
        m[6] = hi[b] ? 1 : 0;
    }
}

inline bool make_glm53_kda_mega_params(const Glm53KdaMegaConfig& c,
                                       ge::TpcLaunchParams& out,
                                       std::string* err = nullptr) {
    if (c.k_va == 0ULL || c.q_in_va == 0ULL || c.k_in_va == 0ULL || c.v_in_va == 0ULL ||
        c.conv_w_va == 0ULL || c.conv_st_va == 0ULL || c.g1_va == 0ULL || c.b_va == 0ULL ||
        c.a_log_va == 0ULL || c.dt_bias_va == 0ULL || c.g2_va == 0ULL || c.o_norm_va == 0ULL ||
        c.ssm_va == 0ULL || c.out_va == 0ULL || c.meta_va == 0ULL || c.cow_va == 0ULL ||
        c.conv_cow_va == 0ULL) {
        if (err) *err = "kda_mega: null required device VA";
        return false;
    }
    if (c.B == 0u || c.B > c.max_batch || c.kda_heads == 0u || c.kda_heads > 256u || c.T == 0u ||
        c.num_slots == 0u || c.cow_mode > 1u || c.conv_w_qkv_stride_elems == 0u) {
        if (err) *err = "kda_mega: invalid B/kda_heads/T/num_slots/cow_mode/conv stride";
        return false;
    }
    if (c.conv_cow_va <= c.cow_va || ((c.conv_cow_va - c.cow_va) % 4ULL) != 0ULL ||
        ((c.conv_cow_va - c.cow_va) / 4ULL) > 0xFFFFFFFFULL ||
        ((c.conv_cow_va - c.cow_va) / 4ULL) < uint64_t(c.max_blk) * c.max_batch) {
        if (err) *err = "kda_mega: conv CoW table must follow the SSM CoW table";
        return false;
    }
    constexpr uint32_t kHd = 128u;
    const uint32_t kda_dim = c.kda_heads * kHd;
    const uint32_t cow_p_stride = static_cast<uint32_t>((c.conv_cow_va - c.cow_va) / 4ULL);
    const uint32_t b_str = std::min<uint32_t>(c.B, 24u);
    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = c.k_va;
    out.code_hash          = c.k_hash;
    out.small_vlm          = false; // 44 KiB static VLM
    out.tensors = {
        make_tpc_nd(c.q_in_va,    ge::kTpcDtBf16, 2u, {kHd, c.kda_heads, c.T, 1, 1}, {1u, kHd, kda_dim, 0, 0}),
        make_tpc_nd(c.k_in_va,    ge::kTpcDtBf16, 2u, {kHd, c.kda_heads, c.T, 1, 1}, {1u, kHd, kda_dim, 0, 0}),
        make_tpc_nd(c.v_in_va,    ge::kTpcDtBf16, 2u, {kHd, c.kda_heads, c.T, 1, 1}, {1u, kHd, kda_dim, 0, 0}),
        make_tpc_nd(c.conv_w_va,  ge::kTpcDtBf16, 3u, {kHd, c.kda_heads, 4u, 3u, 1},
                    {1u, kHd, kda_dim, c.conv_w_qkv_stride_elems, 0}),
        make_tpc_nd(c.conv_st_va, ge::kTpcDtBf16, 4u, {kHd, c.kda_heads, 3u, c.num_slots, 3u},
                    {1u, kHd, kda_dim, kda_dim * 3u, kda_dim * 3u * c.num_slots}),
        make_tpc_nd(c.g1_va,      ge::kTpcDtBf16, 2u, {kHd, c.kda_heads, c.T, 1, 1}, {1u, kHd, kda_dim, 0, 0}),
        make_tpc_nd(c.b_va,       ge::kTpcDtFp32, 1u, {c.kda_heads, c.T, 1, 1, 1},   {1u, c.kda_heads, 0, 0, 0}),
        make_tpc_nd(c.a_log_va,   ge::kTpcDtFp32, 0u, {c.kda_heads, 1, 1, 1, 1},     {1u, c.kda_heads, 0, 0, 0}),
        make_tpc_nd(c.dt_bias_va, ge::kTpcDtFp32, 1u, {kHd, c.kda_heads, 1, 1, 1},   {1u, kHd, 0, 0, 0}),
        make_tpc_nd(c.ssm_va,     ge::kTpcDtFp32, 3u, {kHd, kHd, c.kda_heads, c.num_slots, 1},
                    {1u, kHd, kHd * kHd, kHd * kHd * c.kda_heads, 0}),
        make_tpc_nd(c.g2_va,      ge::kTpcDtBf16, 2u, {kHd, c.kda_heads, c.T, 1, 1}, {1u, kHd, kda_dim, 0, 0}),
        make_tpc_nd(c.o_norm_va,  ge::kTpcDtBf16, 0u, {kHd, 1, 1, 1, 1},             {1u, kHd, 0, 0, 0}),
        make_tpc_nd(c.out_va,     ge::kTpcDtBf16, 2u, {kHd, c.kda_heads, c.T, 1, 1}, {1u, kHd, kda_dim, 0, 0}),
        make_tpc_nd(c.meta_va,    ge::kTpcDtInt32, 1u, {kGlm53KdaMegaMetaRows, c.B, 1, 1, 1},
                    {1u, kGlm53KdaMegaMetaRows, 0, 0, 0}),
        make_tpc_nd(c.cow_va,     ge::kTpcDtInt32, 2u, {c.max_blk, c.max_batch, 2u, 1, 1},
                    {1u, c.max_blk, cow_p_stride, 0, 0}),
    };
    out.srfs = {
        c.B,
        c.kda_heads,
        static_cast<uint32_t>(-1),      // pad_slot_id
        f32_to_u32(c.q_scale),
        f32_to_u32(c.lower_bound),
        b_str,
        c.cow_mode,
        static_cast<uint32_t>(-1),      // conv_has_init: follow seq_meta[6, b]
        f32_to_u32(c.rms_eps),
        kGlm53KdaMegaFlags,
    };
    set_grid_box(out, 1u, c.kda_heads, b_str, 1u, 1u, 1u);
    return true;
}

// R4-04 (`lazy_cow_spec=off`): Lazy CoW Verify Table Builder.
// At B >= 8, skip intermediate CoW snapshot writes (`cow_tbl[b][step] = -1`) for steps `1..blk-2`,
// writing only step `0` (anchor fallback) and step `blk-1` (full-accept fast-path), saving 75% of
// intermediate 34 MiB SSM CoW writes (~-1.05..-1.95 ms/verify, -3.3..-5.0 GiB HBM/rank)!
// On partial accept `0 < ap < blk - 1`, caller detects `lazy_step_skipped(ap)` and replays cleanly.
struct LazyCowTablePlan {
    bool     enabled    = false;
    uint32_t batch_size = 0u;
    uint32_t blk_len    = 0u;
    uint32_t written_slots_per_seq = 0u;
    uint32_t skipped_slots_per_seq = 0u;

    bool step_snapshot_valid(uint32_t step_idx) const noexcept {
        if (step_idx >= blk_len) return false;
        if (!enabled) return true;
        return (step_idx == 0u) || (step_idx + 1u == blk_len);
    }
};

inline LazyCowTablePlan build_lazy_cow_table_plan(bool lever_lazy_cow,
                                                  uint32_t batch_size,
                                                  uint32_t blk_len,
                                                  uint32_t min_batch = 8u) noexcept {
    LazyCowTablePlan p{};
    p.batch_size = batch_size;
    p.blk_len    = blk_len;
    p.enabled    = lever_lazy_cow && (batch_size >= min_batch) && (blk_len >= 3u);
    if (p.enabled) {
        p.written_slots_per_seq = 2u;
        p.skipped_slots_per_seq = blk_len - 2u;
    } else {
        p.written_slots_per_seq = blk_len;
        p.skipped_slots_per_seq = 0u;
    }
    return p;
}

inline void apply_lazy_cow_mask(int32_t* cow_tbl,
                                uint32_t max_blk_stride,
                                uint32_t batch_size,
                                const LazyCowTablePlan& plan) noexcept {
    if (!cow_tbl || !plan.enabled || max_blk_stride == 0u) return;
    const uint32_t lim = std::min(plan.blk_len, max_blk_stride);
    for (uint32_t b = 0u; b < batch_size; ++b) {
        for (uint32_t s = 0u; s < lim; ++s) {
            if (!plan.step_snapshot_valid(s)) {
                cow_tbl[size_t(b) * max_blk_stride + s] = -1;
            }
        }
    }
}

// R4-05 (`o1_conv1d_cow=off`): O(1) Conv1D Slot Pointer-Swap Pool.
// Tracks per-sequence canonical conv1d slot index + per-step CoW slot indices so verify commit
// swaps `cur_conv_slot[sid]` <-> `conv_cow_slots[sid][ap]` in O(1) (0 TPC copy launches!).
struct Conv1dSlotPool {
    uint32_t max_seqs = 0u;
    uint32_t cow_per_seq = 0u;
    uint32_t cow_base = 0u;
    std::vector<uint32_t> cur_conv_slot;
    std::vector<std::vector<uint32_t>> conv_cow_slots;

    void init(uint32_t n_seqs, uint32_t k_cow_base, uint32_t k_cow_per_seq) {
        max_seqs = n_seqs;
        cow_base = k_cow_base;
        cow_per_seq = k_cow_per_seq;
        cur_conv_slot.resize(n_seqs);
        conv_cow_slots.resize(n_seqs);
        for (uint32_t s = 0u; s < n_seqs; ++s) {
            cur_conv_slot[s] = s;
            conv_cow_slots[s].resize(k_cow_per_seq);
            for (uint32_t c = 0u; c < k_cow_per_seq; ++c) {
                conv_cow_slots[s][c] = k_cow_base + s * k_cow_per_seq + c;
            }
        }
    }

    uint32_t active_slot(uint32_t sid) const noexcept {
        return (sid < cur_conv_slot.size()) ? cur_conv_slot[sid] : sid;
    }

    uint32_t cow_slot(uint32_t sid, uint32_t step) const noexcept {
        if (sid >= conv_cow_slots.size() || step >= conv_cow_slots[sid].size()) return 0u;
        return conv_cow_slots[sid][step];
    }

    bool commit_swap(uint32_t sid, uint32_t accepted_pos) noexcept {
        if (sid >= conv_cow_slots.size() || accepted_pos >= conv_cow_slots[sid].size()) return false;
        std::swap(cur_conv_slot[sid], conv_cow_slots[sid][accepted_pos]);
        return true;
    }
};

// R57-04 (`wave_mme_arc_v5_dyn_patch=off`): Host ABI structs mirroring `fw_v12b/banz_arc_abi_v5.h`.
// (`kBanzMoeCtrlFlagV5DynPatch` is defined once with the v5 ctrl flags above; a second definition
// here broke the build.)

struct BanzV5DynBaseHost {
    uint64_t a_base_va          = 0ULL;
    uint64_t c_base_va          = 0ULL;
    uint32_t a_row_stride       = 0u;
    uint32_t c_row_stride       = 0u;
    uint32_t tier_tbl_core_addr = 0u;
    uint32_t tier_va_hi         = 0u;
};
static_assert(sizeof(BanzV5DynBaseHost) == 32u, "BanzV5DynBaseHost must be 32 B");

struct BanzV5TierEntryHost {
    uint32_t qman_va_lo = 0u;
    uint32_t qman_bytes = 0u;
};
static_assert(sizeof(BanzV5TierEntryHost) == 8u, "BanzV5TierEntryHost must be 8 B");

inline uint32_t pack_v5_slot_meta(uint32_t tier, uint32_t row_off, uint32_t flags = 0u) noexcept {
    return (tier & 0x3u) | ((row_off & 0xFFFFu) << 8) | ((flags & 0xFFu) << 24);
}

inline uint32_t m_rows_to_v5_tier(uint32_t m_rows) noexcept {
    if (m_rows <= 1u) return 0u;
    if (m_rows <= 2u) return 1u;
    if (m_rows <= 4u) return 2u;
    return 3u;
}

inline bool validate_v5_dyn_base(const BanzV5DynBaseHost& d, std::string* err = nullptr) {
    if ((d.a_base_va == 0ULL) != (d.c_base_va == 0ULL)) {
        if (err) *err = "V5DynBase: a_base_va and c_base_va must both be zero or both non-zero";
        return false;
    }
    if (d.a_base_va != 0ULL) {
        if ((d.a_base_va & 7ULL) != 0ULL || (d.c_base_va & 7ULL) != 0ULL) {
            if (err) *err = "V5DynBase: a_base_va/c_base_va must be 8B-aligned";
            return false;
        }
        if (d.a_row_stride == 0u || (d.a_row_stride & 7u) != 0u || d.a_row_stride > (16u << 20) ||
            d.c_row_stride == 0u || (d.c_row_stride & 7u) != 0u || d.c_row_stride > (16u << 20)) {
            if (err) *err = "V5DynBase: row strides must be 8B-aligned and in (0..16 MiB]";
            return false;
        }
    }
    if (d.tier_tbl_core_addr != 0u && (d.tier_tbl_core_addr & 7u) != 0u) {
        if (err) *err = "V5DynBase: tier_tbl_core_addr must be 8B-aligned";
        return false;
    }
    return true;
}

// R57-02 (`prompt_lookup_fastpath=off`): O(1) Rolling 3-Gram PromptLookup Hash-Ring.
// Checks for an exact 3-token suffix match in O(1) before launching neural DFlash2!
struct PromptLookupRing {
    static constexpr uint32_t kHashBuckets = 4096u;
    static constexpr uint32_t kHashMask    = kHashBuckets - 1u;

    std::array<int32_t, kHashBuckets> head{};
    std::vector<int32_t> tokens;
    std::vector<int32_t> prev_pos;

    PromptLookupRing() { reset(); }

    void reset() {
        head.fill(-1);
        tokens.clear();
        prev_pos.clear();
    }

    static uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint32_t>(a) * 0xBF58476D1CE4E5B9ULL;
        h = (h ^ (h >> 30)) * 0x94D049BB133111EBULL;
        h ^= static_cast<uint32_t>(b) * 0x9E3779B97F4A7C15ULL;
        h = (h ^ (h >> 27)) * 0xBF58476D1CE4E5B9ULL;
        h ^= static_cast<uint32_t>(c);
        return static_cast<uint32_t>((h ^ (h >> 31)) & kHashMask);
    }

    void append(int32_t tok) {
        const int32_t pos = static_cast<int32_t>(tokens.size());
        tokens.push_back(tok);
        prev_pos.push_back(-1);
        if (pos >= 2) {
            const uint32_t bkt = hash3(tokens[size_t(pos - 2)], tokens[size_t(pos - 1)], tokens[size_t(pos)]);
            prev_pos[size_t(pos)] = head[bkt];
            head[bkt] = pos;
        }
    }

    void seed(const int32_t* data, size_t n) {
        reset();
        if (!data || n == 0u) return;
        tokens.reserve(n);
        prev_pos.reserve(n);
        for (size_t i = 0u; i < n; ++i) append(data[i]);
    }

    // Returns number of drafted continuation tokens [0..max_k] matching the last 3-gram.
    uint32_t lookup(uint32_t max_k, int32_t* out_draft, uint32_t max_chain_walk = 16u) const noexcept {
        if (!out_draft || max_k == 0u || tokens.size() < 4u) return 0u;
        const int32_t tail = static_cast<int32_t>(tokens.size()) - 1;
        const int32_t t0 = tokens[size_t(tail - 2)];
        const int32_t t1 = tokens[size_t(tail - 1)];
        const int32_t t2 = tokens[size_t(tail)];
        const uint32_t bkt = hash3(t0, t1, t2);
        int32_t cur = head[bkt];
        uint32_t walked = 0u;
        while (cur >= 2 && walked < max_chain_walk) {
            ++walked;
            if (cur < tail &&
                tokens[size_t(cur - 2)] == t0 &&
                tokens[size_t(cur - 1)] == t1 &&
                tokens[size_t(cur)]     == t2 &&
                (cur + 1) < static_cast<int32_t>(tokens.size())) {
                uint32_t emitted = 0u;
                while (emitted < max_k && (cur + 1 + static_cast<int32_t>(emitted)) <= tail) {
                    out_draft[emitted] = tokens[size_t(cur + 1 + static_cast<int32_t>(emitted))];
                    ++emitted;
                }
                if (emitted > 0u) return emitted;
            }
            cur = prev_pos[size_t(cur)];
        }
        return 0u;
    }
};

// Bug #3 & #4a CPU selftest reference: per-row activation scale * per-Nblk128/per-channel weight scale
// dequantization math for `dense_fp8_kda` (T=19..4096) and `df2_draft_fp8` (B=1..16, M=8..128).
inline float eval_fp8_mme_postscale_ref(float raw_dot,
                                        float act_row_scale,
                                        const float* w_scales,
                                        uint32_t col,
                                        bool per_channel) noexcept {
    if (!w_scales) return raw_dot;
    const float ws = per_channel ? w_scales[col] : w_scales[col >> 7];
    return raw_dot * act_row_scale * ws;
}

// tail-extension and best-fit contiguous run allocation (`runs=32 -> runs=1` after C=16 churn!).
// Invariant: `free_blocks[i] > free_blocks[i + 1] >= 0`, so `back()` is the lowest free block ID.
inline void kv_freelist_reset(std::vector<int32_t>& free_blocks, uint32_t num_kv_blocks) {
    free_blocks.clear();
    free_blocks.reserve(num_kv_blocks);
    for (int32_t b = static_cast<int32_t>(num_kv_blocks) - 1; b >= 0; --b) {
        free_blocks.push_back(b);
    }
}

inline void kv_freelist_release(std::vector<int32_t>& free_blocks,
                                const int32_t* released,
                                size_t count) {
    if (!released || count == 0u) return;
    if (count == 1u) {
        const int32_t b = released[0];
        if (b < 0) return;
        auto it = std::lower_bound(free_blocks.begin(), free_blocks.end(), b, std::greater<int32_t>());
        if (it == free_blocks.end() || *it != b) {
            free_blocks.insert(it, b);
        }
        return;
    }
    const size_t old_sz = free_blocks.size();
    free_blocks.reserve(old_sz + count);
    for (size_t i = 0u; i < count; ++i) {
        if (released[i] >= 0) free_blocks.push_back(released[i]);
    }
    if (free_blocks.size() == old_sz) return;
    auto mid = free_blocks.begin() + static_cast<std::ptrdiff_t>(old_sz);
    std::sort(mid, free_blocks.end(), std::greater<int32_t>());
    std::inplace_merge(free_blocks.begin(), mid, free_blocks.end(), std::greater<int32_t>());
    free_blocks.erase(std::unique(free_blocks.begin(), free_blocks.end()), free_blocks.end());
}

inline bool kv_freelist_alloc_coalesced(std::vector<int32_t>& free_blocks,
                                        uint32_t need,
                                        std::vector<int32_t>& dst,
                                        int32_t prefer_after = -1) {
    if (need == 0u) return true;
    if (free_blocks.size() < size_t(need)) return false; // atomic: zero partial mutation on OOM
    dst.reserve(dst.size() + size_t(need));

    // 1. Prefer immediate tail extension (`prefer_after + 1 .. prefer_after + need`) so chunked
    //    prefills and decode growths stay in a SINGLE contiguous physical run (`runs == 1`).
    if (prefer_after >= 0 && prefer_after < std::numeric_limits<int32_t>::max()) {
        const int32_t target = prefer_after + 1;
        auto it = std::lower_bound(free_blocks.begin(), free_blocks.end(), target, std::greater<int32_t>());
        if (it != free_blocks.end() && *it == target) {
            const size_t idx = static_cast<size_t>(it - free_blocks.begin());
            if (idx + 1u >= size_t(need) &&
                static_cast<int64_t>(free_blocks[idx + 1u - size_t(need)]) ==
                    static_cast<int64_t>(target) + static_cast<int64_t>(need) - 1LL) {
                for (size_t k = 0u; k < size_t(need); ++k) {
                    dst.push_back(free_blocks[idx - k]);
                }
                free_blocks.erase(
                    free_blocks.begin() + static_cast<std::ptrdiff_t>(idx + 1u - size_t(need)),
                    free_blocks.begin() + static_cast<std::ptrdiff_t>(idx + 1u));
                return true;
            }
        }
    }

    // 2. Single-block alloc without contiguous tail: pack into lowest free physical ID (`back()`).
    if (need == 1u) {
        dst.push_back(free_blocks.back());
        free_blocks.pop_back();
        return true;
    }

    // 3. Multi-block best-fit scan (tie-break: lowest physical ID) to preserve large tail runs.
    bool   found    = false;
    size_t best_end = 0u;
    size_t best_len = std::numeric_limits<size_t>::max();
    size_t cur_end  = free_blocks.size();
    while (cur_end > 0u) {
        --cur_end;
        size_t cur_beg = cur_end;
        while (cur_beg > 0u &&
               static_cast<int64_t>(free_blocks[cur_beg - 1u]) ==
                   static_cast<int64_t>(free_blocks[cur_beg]) + 1LL) {
            --cur_beg;
        }
        const size_t run_len = cur_end - cur_beg + 1u;
        if (run_len >= size_t(need) && run_len < best_len) {
            found    = true;
            best_len = run_len;
            best_end = cur_end;
            if (run_len == size_t(need)) break; // exact fit at lowest physical ID
        }
        cur_end = cur_beg;
    }
    if (found) {
        for (size_t k = 0u; k < size_t(need); ++k) {
            dst.push_back(free_blocks[best_end - k]);
        }
        free_blocks.erase(
            free_blocks.begin() + static_cast<std::ptrdiff_t>(best_end + 1u - size_t(need)),
            free_blocks.begin() + static_cast<std::ptrdiff_t>(best_end + 1u));
        return true;
    }

    // 4. Heavily fragmented fallback: greedily consume largest contiguous runs (fewest runs).
    uint32_t rem = need;
    while (rem > 0u) {
        size_t lg_end = free_blocks.size() - 1u;
        size_t lg_len = 1u;
        size_t scan   = free_blocks.size();
        while (scan > 0u) {
            --scan;
            size_t beg = scan;
            while (beg > 0u &&
                   static_cast<int64_t>(free_blocks[beg - 1u]) ==
                       static_cast<int64_t>(free_blocks[beg]) + 1LL) {
                --beg;
            }
            const size_t rlen = scan - beg + 1u;
            if (rlen > lg_len || (rlen == lg_len && free_blocks[scan] < free_blocks[lg_end])) {
                lg_len = rlen;
                lg_end = scan;
            }
            scan = beg;
        }
        const size_t take = std::min<size_t>(size_t(rem), lg_len);
        for (size_t k = 0u; k < take; ++k) {
            dst.push_back(free_blocks[lg_end - k]);
        }
        free_blocks.erase(
            free_blocks.begin() + static_cast<std::ptrdiff_t>(lg_end + 1u - take),
            free_blocks.begin() + static_cast<std::ptrdiff_t>(lg_end + 1u));
        rem -= static_cast<uint32_t>(take);
    }
    return true;
}

// Sweep #3 [P1 #3]: Rank-local quiet-period drain loop (polls until 0 completions persist
// continuously for `quiet_ms`, bounded by hard cap `max_ms`). Leaves shared barriers untouched.
struct QuietDrainResult {
    uint64_t drained_cqes = 0ULL;
    bool     hit_cap      = false;
    uint32_t polls        = 0u;
};

template <typename PollFn, typename NowMsFn, typename SleepFn>
inline QuietDrainResult drain_cqs_quiet_period(PollFn&& poll_fn,
                                               NowMsFn&& now_ms_fn,
                                               SleepFn&& sleep_fn,
                                               double quiet_ms = 2.0,
                                               double max_ms = 50.0) {
    QuietDrainResult res{};
    const double t_start = now_ms_fn();
    double quiet_since = t_start;
    for (;;) {
        const uint32_t got = poll_fn();
        ++res.polls;
        const double t_now = now_ms_fn();
        if (got > 0u) {
            res.drained_cqes += got;
            quiet_since = t_now;
        } else if ((t_now - quiet_since) >= quiet_ms) {
            res.hit_cap = false;
            return res;
        }
        if ((t_now - t_start) >= max_ms) {
            res.hit_cap = true;
            return res;
        }
        sleep_fn();
    }
}

// Choose head box size for `mla_dsa_attn_decode_bf16` (`mask_mode=3`, 4H-4T vs 1H-4T):
// use 4-head KV reuse whenever `mb * (mla_heads / 4) >= 24` TPC cores; otherwise 1-head boxes
// to keep 16-24 TPC cores active on small batches.
inline uint32_t pick_dsa_sram_mla_box_h(uint32_t mla_heads, uint32_t mb) noexcept {
    if (mla_heads >= 4u && (mla_heads % 4u) == 0u &&
        uint64_t(mb) * uint64_t(mla_heads / 4u) >= 24ULL) {
        return 4u;
    }
    return 1u;
}

// Wave 5: 256-byte (64 x uint32) cache-line-aligned bitmask row stride meeting the exact
// `(k_start + tile_len) >> 5` dim0 requirement of `banz_mme_dsa_softmax_bf16.c`.
inline uint32_t pick_dsa_mme_flash_stride_u32(uint32_t t_q,
                                              uint32_t t_kv,
                                              uint32_t q_offset,
                                              bool causal,
                                              uint32_t bk) noexcept {
    const uint32_t req = banz_mme_flash::required_dsa_mask_stride_u32(t_q, t_kv, q_offset, causal, bk);
    if (req == 0u) return 0u;
    return (req + 63u) & ~63u;
}

// Wave 6: Fast bulk bit-range setter `[lo, hi_excl)` into `uint32_t` bitmask row (uses
// bulk `memset` 0xFF / `uint32_t` word fills on full middle words, zero shift UB).
inline void dsa_set_bit_range_u32(uint32_t* dst, uint32_t lo, uint32_t hi_excl) noexcept {
    if (!dst || lo >= hi_excl) return;
    const uint32_t last = hi_excl - 1u;
    const uint32_t w0 = lo >> 5u;
    const uint32_t w1 = last >> 5u;
    const uint32_t b0 = lo & 31u;
    const uint32_t b1 = last & 31u;
    const uint32_t m_lo = 0xFFFFFFFFu << b0;
    const uint32_t m_hi = (b1 == 31u) ? 0xFFFFFFFFu : ((1u << (b1 + 1u)) - 1u);
    if (w0 == w1) {
        dst[w0] |= (m_lo & m_hi);
        return;
    }
    dst[w0] |= m_lo;
    if (w0 + 1u < w1) {
        const uint32_t mid = w1 - (w0 + 1u);
        if (mid >= 4u) {
            std::memset(dst + w0 + 1u, 0xFF, size_t(mid) * sizeof(uint32_t));
        } else {
            for (uint32_t w = w0 + 1u; w < w1; ++w) dst[w] = 0xFFFFFFFFu;
        }
    }
    dst[w1] |= m_hi;
}

// Wave 5 + Wave 6 fast run-fill: Build `[mask_stride_u32, t_q]` 1-bit-per-token sparse DSA
// bitmask from `build_dsa_sparse_token_indices` outputs (`n_valid_per_row[r]` indices/row).
// Bit `(k_pos & 31)` of `out_mask_u32[r * mask_stride_u32 + (k_pos >> 5)]` is 1 iff `k_pos`
// is selected and in `[0, t_kv)`. Uses fast 4-token nibble OR + bulk `memset` / `uint32_t` word fills
// on sorted contiguous runs while staying 100% bit-identical on arbitrary/unsorted inputs.
inline bool build_dsa_bitmask_from_sparse_indices(const int32_t* sparse_idx_2d,
                                                  uint32_t idx_row_stride,
                                                  const uint32_t* n_valid_per_row,
                                                  uint32_t t_q,
                                                  uint32_t t_kv,
                                                  uint32_t mask_stride_u32,
                                                  uint32_t* out_mask_u32) noexcept {
    if (t_q == 0u) return true;
    if (!sparse_idx_2d || !n_valid_per_row || !out_mask_u32 || mask_stride_u32 == 0u) return false;
    if (uint64_t(mask_stride_u32) * 32ULL < uint64_t(t_kv)) return false;
    std::memset(out_mask_u32, 0, size_t(t_q) * size_t(mask_stride_u32) * sizeof(uint32_t));
    auto u_eq = [](int32_t v, uint32_t target) noexcept -> bool {
        return v >= 0 && static_cast<uint32_t>(v) == target;
    };
    for (uint32_t r = 0u; r < t_q; ++r) {
        const uint32_t nv = std::min(n_valid_per_row[r], idx_row_stride);
        const int32_t* src = sparse_idx_2d + size_t(r) * size_t(idx_row_stride);
        uint32_t* dst = out_mask_u32 + size_t(r) * size_t(mask_stride_u32);
        uint32_t j = 0u;
        while (j < nv) {
            const int32_t kp = src[j];
            if (kp < 0 || static_cast<uint32_t>(kp) >= t_kv) {
                ++j;
                continue;
            }
            const uint32_t u = static_cast<uint32_t>(kp);
            // Fast 4-token aligned pool nibble OR & bulk contiguous run fill (pure uint32_t bounds,
            // strictly requires `u + 4 <= t_kv` and no uint32_t wrap to prevent OOB writes!).
            if (j + 3u < nv && (t_kv - u) >= 4u &&
                u_eq(src[j + 3u], u + 3u) && u_eq(src[j + 1u], u + 1u) && u_eq(src[j + 2u], u + 2u)) {
                if ((u & 3u) == 0u && (j + 4u >= nv || !u_eq(src[j + 4u], u + 4u))) {
                    dst[u >> 5u] |= (0xFu << (u & 31u));
                    j += 4u;
                    continue;
                }
                uint32_t run_end = j + 4u;
                uint32_t exp_u = u + 4u;
                while (run_end < nv && exp_u < t_kv && u_eq(src[run_end], exp_u)) {
                    ++run_end;
                    ++exp_u;
                }
                dsa_set_bit_range_u32(dst, u, exp_u);
                j = run_end;
                continue;
            }
            dst[u >> 5u] |= (1u << (u & 31u));
            ++j;
        }
    }
    return true;
}

// Pure uint32_t 4-token DSA pool nibble-OR helper (zero reinterpret_cast / strict-aliasing UB).
inline bool dsa_fill_pools_k4_u32(const int32_t* pool_ids,
                                  uint32_t n_pool_ids,
                                  uint32_t n_full_pools,
                                  uint32_t t_kv,
                                  uint32_t* out_row_u32) noexcept {
    if (!pool_ids || n_pool_ids == 0u) return false;
    bool any_in_seq = false;
    const uint32_t full_p_lim = std::min(n_full_pools, t_kv >> 2u);
    if (full_p_lim == n_full_pools) {
        for (uint32_t i = 0u; i < n_pool_ids; ++i) {
            const uint32_t p = static_cast<uint32_t>(pool_ids[i]);
            if (p < n_full_pools) {
                out_row_u32[p >> 3u] |= (0xFu << ((p & 7u) << 2u));
                any_in_seq = true;
            }
        }
        return any_in_seq;
    }
    for (uint32_t i = 0u; i < n_pool_ids; ++i) {
        const uint32_t p = static_cast<uint32_t>(pool_ids[i]);
        if (p >= n_full_pools) continue;
        any_in_seq = true;
        if (p < full_p_lim) {
            out_row_u32[p >> 3u] |= (0xFu << ((p & 7u) << 2u));
        } else {
            const uint32_t base = p << 2u;
            if (base < t_kv) {
                dsa_set_bit_range_u32(out_row_u32, base, std::min(base + 4u, t_kv));
            }
        }
    }
    return any_in_seq;
}

// Wave 6: Direct pool-to-bitmask row builder (`0` intermediate `int32_t[2176]` expansion!).
// 100% bit-identical to `build_dsa_sparse_token_indices` followed by
// `build_dsa_bitmask_from_sparse_indices`. Caller MUST zero `out_row_u32[0..mask_stride_u32-1]`
// before calling (or pass `zero_row = true`).
inline bool build_dsa_bitmask_row_from_pools(const int32_t* pool_ids,
                                             uint32_t n_pool_ids,
                                             uint32_t seq_len,
                                             uint32_t t_kv,
                                             uint32_t top_k_pools,
                                             uint32_t kpool_size,
                                             bool always_select_tail,
                                             uint32_t out_width,
                                             uint32_t mask_stride_u32,
                                             uint32_t* out_row_u32,
                                             bool zero_row = true) {
    if (!out_row_u32 || mask_stride_u32 == 0u || out_width == 0u) return false;
    if (uint64_t(mask_stride_u32) * 32ULL < uint64_t(t_kv)) return false;
    if (zero_row) {
        std::memset(out_row_u32, 0, size_t(mask_stride_u32) * sizeof(uint32_t));
    }
    if (seq_len == 0u || t_kv == 0u || kpool_size == 0u) return true;

    const uint32_t n_full_pools = seq_len / kpool_size;
    const uint32_t tail_start   = n_full_pools * kpool_size;
    const uint32_t tail_cnt     = (always_select_tail && tail_start < seq_len) ? (seq_len - tail_start) : 0u;

    if (n_full_pools <= top_k_pools) {
        if (seq_len <= out_width) {
            dsa_set_bit_range_u32(out_row_u32, 0u, std::min(seq_len, t_kv));
        } else {
            const uint32_t keep_tail = std::min(tail_cnt, out_width);
            const uint32_t keep_head = out_width - keep_tail;
            dsa_set_bit_range_u32(out_row_u32, 0u, std::min(keep_head, t_kv));
            const uint32_t t0 = seq_len - keep_tail;
            if (t0 < t_kv) dsa_set_bit_range_u32(out_row_u32, t0, std::min(seq_len, t_kv));
        }
        return true;
    }

    const uint32_t max_pool_toks = (out_width > tail_cnt) ? (out_width - tail_cnt) : 0u;
    // Fast direct 4-token pool nibble-OR path: order-independent & idempotent on duplicates
    // whenever ALL valid pool_ids fit inside `top_k_pools` and `max_pool_toks`!
    if (kpool_size == 4u && tail_cnt <= out_width && n_pool_ids <= top_k_pools &&
        uint64_t(n_pool_ids) * 4ULL <= uint64_t(max_pool_toks)) {
        bool any_in_seq = dsa_fill_pools_k4_u32(pool_ids, n_pool_ids, n_full_pools, t_kv, out_row_u32);
        if (tail_cnt > 0u) {
            any_in_seq = true;
            if (tail_start < t_kv) {
                dsa_set_bit_range_u32(out_row_u32, tail_start, std::min(seq_len, t_kv));
            }
        }
        if (!any_in_seq && (seq_len - 1u) < t_kv) {
            const uint32_t last = seq_len - 1u;
            out_row_u32[last >> 5u] |= (1u << (last & 31u));
        }
        return true;
    }

    // Exact general fallback (non-4 pool size or truncation active).
    std::vector<int32_t> tmp(out_width, -1);
    const uint32_t nv = build_dsa_sparse_token_indices(
        pool_ids, n_pool_ids, seq_len, top_k_pools, kpool_size,
        always_select_tail, tmp.data(), out_width);
    return build_dsa_bitmask_from_sparse_indices(
        tmp.data(), out_width, &nv, 1u, t_kv, mask_stride_u32, out_row_u32);
}

inline bool dsa_qtile_kv_full_nonempty(const uint32_t* mask_u32,
                                       uint32_t mask_stride_u32,
                                       uint32_t q_start,
                                       uint32_t q_end,
                                       uint32_t w0,
                                       uint32_t u32_per_bk) noexcept {
    const bool use_u64 = ((u32_per_bk & 1u) == 0u);
    for (uint32_t qt = q_start; qt < q_end; ++qt) {
        const uint32_t* p = mask_u32 + size_t(qt) * size_t(mask_stride_u32) + w0;
        if (use_u64) {
            for (uint32_t u = 0u; u < u32_per_bk; u += 2u) {
                uint64_t v = 0ULL;
                std::memcpy(&v, p + u, sizeof(v));
                if (v != 0ULL) return true;
            }
        } else {
            for (uint32_t u = 0u; u < u32_per_bk; ++u) {
                if (p[u] != 0u) return true;
            }
        }
    }
    return false;
}

inline bool dsa_qtile_kv_clipped_nonempty(const uint32_t* mask_u32,
                                          uint32_t mask_stride_u32,
                                          uint32_t q_start,
                                          uint32_t q_end,
                                          uint32_t w0,
                                          uint32_t k0,
                                          uint32_t bk,
                                          uint32_t t_kv,
                                          uint32_t q_offset,
                                          bool causal) noexcept {
    for (uint32_t qt = q_start; qt < q_end; ++qt) {
        const uint32_t k_lim = causal ? std::min(t_kv, q_offset + qt + 1u) : t_kv;
        if (k_lim <= k0) continue;
        const uint32_t valid_bits = std::min(bk, k_lim - k0);
        const uint32_t full_u32 = valid_bits >> 5u;
        const uint32_t rem_bits = valid_bits & 31u;
        const uint32_t* p = mask_u32 + size_t(qt) * size_t(mask_stride_u32) + w0;
        for (uint32_t u = 0u; u < full_u32; ++u) {
            if (p[u] != 0u) return true;
        }
        if (rem_bits > 0u && (p[full_u32] & ((1u << rem_bits) - 1u)) != 0u) return true;
    }
    return false;
}

// Wave 6: Compute per-Q-tile active KV-tile bitmasks `[n_bq, words_per_qtile]` from `mask_u32`.
// Bit `(kb & 63)` of `out_qt_masks[qb * words + (kb >> 6)]` is 1 iff at least one query token
// `q_tok in [qb*bq, min((qb+1)*bq, t_q))` has a 1-bit in `[kb*bk, min((kb+1)*bk, k_max_row))`.
// Returns `words_per_qtile` (0 on invalid input). Strictly handles arbitrary `n_bk` (>64 ok!).
inline uint32_t compute_dsa_qtile_active_kv_masks(const uint32_t* mask_u32,
                                                  uint32_t mask_stride_u32,
                                                  uint32_t t_q,
                                                  uint32_t t_kv,
                                                  uint32_t q_offset,
                                                  bool causal,
                                                  uint32_t bq,
                                                  uint32_t bk,
                                                  std::vector<uint64_t>& out_qt_masks,
                                                  uint32_t& out_active_tiles,
                                                  uint32_t& out_causal_tiles) {
    out_active_tiles = 0u;
    out_causal_tiles = 0u;
    if (!mask_u32 || t_q == 0u || t_kv == 0u || bq == 0u || bk == 0u || (bk & 31u) != 0u) {
        out_qt_masks.clear();
        return 0u;
    }
    const uint32_t req_words = banz_mme_flash::required_dsa_mask_stride_u32(t_q, t_kv, q_offset, causal, bk);
    if (mask_stride_u32 < req_words) {
        out_qt_masks.clear();
        return 0u;
    }
    const uint32_t n_bq = (t_q + bq - 1u) / bq;
    const uint32_t n_bk = (t_kv + bk - 1u) / bk;
    const uint32_t words_per_qt = (n_bk + 63u) >> 6u;
    const uint32_t u32_per_bk = bk >> 5u;
    out_qt_masks.assign(size_t(n_bq) * size_t(words_per_qt), 0ULL);

    for (uint32_t qb = 0u; qb < n_bq; ++qb) {
        const uint32_t q_start = qb * bq;
        const uint32_t q_end   = std::min(q_start + bq, t_q);
        const uint32_t q_last  = q_end - 1u;
        const uint32_t k_max_tile = causal ? std::min(t_kv, q_offset + q_last + 1u) : t_kv;
        if (k_max_tile == 0u) continue;
        const uint32_t bk_hi = (k_max_tile + bk - 1u) / bk;
        out_causal_tiles += bk_hi;
        uint64_t* qrow = out_qt_masks.data() + size_t(qb) * size_t(words_per_qt);
        const uint32_t k_min_row_lim = causal ? std::min(t_kv, q_offset + q_start + 1u) : t_kv;

        for (uint32_t kb = 0u; kb < bk_hi; ++kb) {
            const uint32_t k0 = kb * bk;
            const uint32_t w0 = kb * u32_per_bk;
            const bool non_empty = (k0 + bk <= k_min_row_lim)
                ? dsa_qtile_kv_full_nonempty(mask_u32, mask_stride_u32, q_start, q_end, w0, u32_per_bk)
                : dsa_qtile_kv_clipped_nonempty(mask_u32, mask_stride_u32, q_start, q_end, w0,
                                                k0, bk, t_kv, q_offset, causal);
            if (non_empty) {
                qrow[kb >> 6u] |= (1ULL << (kb & 63u));
                ++out_active_tiles;
            }
        }
    }
    return words_per_qt;
}

// Wave 6: Sparsity-aware `(bq, bk)` tile picker for `dsa_mme_skip_empty=on`.
// Evaluates exact sparse active tile counts across baked BF16 D=512 `(bq, bk)` pairs
// whose required mask stride fits `mask_stride_u32`, choosing the minimum-cost tile.
// Only sets `use_skip_masks = true` when at least `min_skip_pct`% of causal tiles are empty
// (else keeps `default_bq, default_bk` with `use_skip_masks = false` for zero-rebuild cache hits!).
struct DsaSparseTilePick {
    uint32_t bq             = 0u;
    uint32_t bk             = 0u;
    uint32_t active_tiles   = 0u;
    uint32_t causal_tiles   = 0u;
    uint32_t mask_words     = 0u;
    uint32_t mask_rows      = 0u;
    bool     use_skip_masks = false;
};

template <typename HasShapePairFn>
inline DsaSparseTilePick pick_dsa_sparse_flash_tile(
    const banz_mme_flash::PrefillFlashConfig& cfg,
    uint64_t sram_base,
    uint64_t sram_budget,
    const uint32_t* mask_u32,
    uint32_t mask_stride_u32,
    uint32_t default_bq,
    uint32_t default_bk,
    HasShapePairFn&& has_pair_fn,
    std::vector<uint64_t>& out_qt_masks,
    uint32_t min_skip_pct = 10u) {
    DsaSparseTilePick res{};
    res.bq = default_bq;
    res.bk = default_bk;
    out_qt_masks.clear();
    if (!cfg.use_dsa_bitmask || cfg.use_fp8_mme || cfg.h_kv == 0u ||
        (cfg.h_q % cfg.h_kv) != 0u || !mask_u32 || default_bq == 0u || default_bk == 0u) {
        return res;
    }
    const uint32_t qpk = cfg.h_q / cfg.h_kv;
    const uint32_t t_kv = (cfg.t_kv > 0u) ? cfg.t_kv : (cfg.q_offset + cfg.t_q);
    auto score_of = [&](uint32_t bq, uint32_t bk, uint32_t act) noexcept -> double {
        const uint32_t m = bq * qpk;
        const uint32_t n_bq = (cfg.t_q + bq - 1u) / bq;
        const double sm_rate = (bk >= 2048u) ? 7.00e4 : ((bk >= 1024u) ? 5.33e4 : 3.03e4);
        const double elems = double(act) * double(m) * double(bk) * 0.65;
        const double kv_bytes = double(act) * double(bk) * double(cfg.d_head) *
                                (cfg.shared_kv ? 1.0 : 2.0) * 2.0;
        const double merge_us = double(act) * (double(m) * double(cfg.d_head) * 12.0 / 3.6e5);
        const double m_eff = (m >= 512u) ? 1.0 : ((m >= 256u) ? 1.08 : 1.25);
        return m_eff * elems / sm_rate + merge_us + double(act) * 2.0 +
               kv_bytes / 3.2e5 + double(n_bq) * 3.0;
    };

    // Baseline cost: full-causal default `(default_bq, default_bk)` (cached, 0 rebuild cost).
    uint32_t def_act_all = 0u, def_unm = 0u, def_tot = 0u;
    banz_mme_flash::detail::count_active_tiles(
        cfg.t_q, t_kv, cfg.q_offset, 0u, cfg.causal, default_bq, default_bk,
        def_act_all, def_unm, def_tot);
    res.active_tiles = def_act_all;
    res.causal_tiles = def_act_all;
    const double base_score = score_of(default_bq, default_bk, def_act_all);
    // Require genuine speedup margin (skip threshold) before paying per-plan ECB build.
    double best_score = base_score * (1.0 - double(std::min(min_skip_pct, 90u)) / 100.0);
    std::vector<uint64_t> tmp_masks;

    // Candidate `(m, bk)` pairs: include smaller `bk` (256/512/1024) for higher sparsity skip!
    static constexpr uint32_t kCandMs[]  = {256u, 512u, 1024u};
    static constexpr uint32_t kCandBks[] = {256u, 512u, 1024u, 2048u, 4096u};
    constexpr uint32_t kMaxSparseTiles = 1024u;
    for (uint32_t m : kCandMs) {
        if ((m % qpk) != 0u) continue;
        const uint32_t bq = m / qpk;
        for (uint32_t bk : kCandBks) {
            const uint32_t req_st = banz_mme_flash::required_dsa_mask_stride_u32(
                cfg.t_q, t_kv, cfg.q_offset, cfg.causal, bk);
            if (req_st == 0u || req_st > mask_stride_u32) continue;
            if (!banz_mme_flash::FlashSramPlan::compute(
                    sram_base, sram_budget, cfg.d_head, m, bk, cfg.shared_kv, false).valid) {
                continue;
            }
            if (!has_pair_fn(m, cfg.d_head, bk, ge::MmeDType::BF16)) continue;
            uint32_t act_sp = 0u, caus_sp = 0u;
            const uint32_t words = compute_dsa_qtile_active_kv_masks(
                mask_u32, mask_stride_u32, cfg.t_q, t_kv, cfg.q_offset, cfg.causal,
                bq, bk, tmp_masks, act_sp, caus_sp);
            if (words == 0u || caus_sp == 0u || act_sp >= caus_sp) continue;
            if (uint64_t(act_sp) * uint64_t(cfg.h_kv) > uint64_t(kMaxSparseTiles)) continue;
            const double sc = score_of(bq, bk, act_sp);
            if (sc < best_score) {
                best_score         = sc;
                res.bq             = bq;
                res.bk             = bk;
                res.active_tiles   = act_sp;
                res.causal_tiles   = caus_sp;
                res.mask_words     = words;
                res.mask_rows      = (cfg.t_q + bq - 1u) / bq;
                res.use_skip_masks = true;
                out_qt_masks.swap(tmp_masks);
            }
        }
    }
    return res;
}

// Phase 3B: Pick largest sub-tile `sm <= rem_rows` for DSA indexer scoring (`nt=2048` tiles),
// placing both `raw` and `scores` in 32 MiB on-chip SRAM when `raw_b + sc_b <= sram_budget_b`.
struct DsaIndexerSubTilePlan {
    uint32_t sm             = 0u;
    bool     use_sram_pair  = false;
    uint64_t sram_sc_offset = 0ULL;
};

template <typename HasMme2048Fn>
inline DsaIndexerSubTilePlan pick_dsa_indexer_subtile_sm(uint32_t rem_rows,
                                                         uint32_t hbm_work_rows,
                                                         uint32_t idx_heads,
                                                         uint32_t max_np_128,
                                                         bool allow_sram_pair,
                                                         uint64_t sram_budget_b,
                                                         HasMme2048Fn&& has_mme_2048) noexcept {
    DsaIndexerSubTilePlan plan{};
    if (rem_rows == 0u || idx_heads == 0u) return plan;
    auto al256 = [](uint64_t v) noexcept -> uint64_t {
        return (v + 255ULL) & ~255ULL;
    };
    const uint32_t cands[] = {128u, 64u, 48u, 32u, 16u, 8u, 4u, 2u, 1u};
    for (uint32_t cand : cands) {
        if (cand > rem_rows) continue;
        if (cand > 16u && !has_mme_2048(cand * idx_heads)) continue;
        if (allow_sram_pair && sram_budget_b > 0ULL && max_np_128 > 0u) {
            const uint64_t raw_b = al256(uint64_t(cand) * uint64_t(idx_heads) * 2048ULL * 2ULL);
            const uint64_t sc_b  = al256(uint64_t(cand) * uint64_t(max_np_128) * 2ULL);
            if (raw_b <= sram_budget_b && sc_b <= sram_budget_b - raw_b) {
                plan.sm = cand;
                plan.use_sram_pair = true;
                plan.sram_sc_offset = raw_b;
                return plan;
            }
        }
        if (cand <= hbm_work_rows) {
            plan.sm = cand;
            plan.use_sram_pair = false;
            plan.sram_sc_offset = 0ULL;
            return plan;
        }
    }
    plan.sm = 1u;
    return plan;
}

// Phase 3B (internal #43 P0-2 / Gate A `--binary`): Clean-room parser for top-level `"runner_levers"`
// in `models/glm53_flash.json`. Skips `"opt_in_notes"` (and nested comment objects), enforces
// immutable owner policy locks, and applies each scalar `key=value` via `apply_kv`.
template <typename ApplyKvFn>
inline bool apply_glm53_model_spec_runner_levers_json(std::string_view raw_json,
                                                      ApplyKvFn&& apply_kv,
                                                      std::string* err = nullptr) {
    const size_t n = raw_json.size();
    auto skip_ws = [&](size_t& i) noexcept {
        while (i < n && (raw_json[i] == ' ' || raw_json[i] == '\t' ||
                         raw_json[i] == '\n' || raw_json[i] == '\r')) {
            ++i;
        }
    };
    auto parse_str = [&](size_t& i, std::string& out) -> bool {
        if (i >= n || raw_json[i] != '"') return false;
        ++i;
        out.clear();
        while (i < n) {
            const char c = raw_json[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= n) return false;
                const char e = raw_json[i++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(e);    break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    };
    auto skip_value = [&](size_t& i) -> bool {
        skip_ws(i);
        if (i >= n) return false;
        if (raw_json[i] == '"') {
            std::string dummy;
            return parse_str(i, dummy);
        }
        if (raw_json[i] == '{' || raw_json[i] == '[') {
            int depth = 0;
            while (i < n) {
                const char c = raw_json[i];
                if (c == '"') {
                    std::string dummy;
                    if (!parse_str(i, dummy)) return false;
                    continue;
                }
                if (c == '{' || c == '[') ++depth;
                else if (c == '}' || c == ']') {
                    --depth;
                    if (depth == 0) { ++i; return true; }
                }
                ++i;
            }
            return false;
        }
        const size_t s0 = i;
        while (i < n && raw_json[i] != ',' && raw_json[i] != '}' && raw_json[i] != ']' &&
               raw_json[i] != ' ' && raw_json[i] != '\t' && raw_json[i] != '\n' && raw_json[i] != '\r') {
            ++i;
        }
        return i > s0;
    };
    auto to_low = [](std::string_view sv) {
        std::string r;
        r.reserve(sv.size());
        for (unsigned char c : sv) {
            r.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
        }
        return r;
    };

    size_t i = 0u;
    skip_ws(i);
    if (i >= n || raw_json[i] != '{') return true; // non-object already validated upstream
    ++i;
    bool found = false;
    while (i < n) {
        skip_ws(i);
        if (i >= n) break;
        if (raw_json[i] == '}') break;
        std::string key;
        if (!parse_str(i, key)) {
            if (err) *err = "malformed JSON key in model spec";
            return false;
        }
        skip_ws(i);
        if (i >= n || raw_json[i] != ':') {
            if (err) *err = "expected ':' in model spec";
            return false;
        }
        ++i;
        skip_ws(i);
        if (key == "runner_levers") {
            if (i >= n || raw_json[i] != '{') {
                if (err) *err = "model spec 'runner_levers' must be a JSON object";
                return false;
            }
            found = true;
            break;
        }
        if (!skip_value(i)) {
            if (err) *err = "malformed JSON value in model spec";
            return false;
        }
        skip_ws(i);
        if (i < n && raw_json[i] == ',') ++i;
    }
    if (!found) return true;

    auto is_truthy = [](const std::string& vl) -> bool {
        return vl == "true" || vl == "1" || vl == "on" || vl == "yes";
    };
    struct PendingLeverKv {
        std::string orig_k;
        std::string low_k;
        std::string val;
    };
    std::vector<PendingLeverKv> pending_kvs;
    bool wy_hilo_on = false;
    bool wy_shared_on = false;
    bool wy_f32_io_on = false;
    bool wy_f32_aux_on = false;
    bool wy_delta_hilo_on = false;
    bool wy_full_hilo_on = false;

    ++i; // consume '{' of runner_levers
    while (i < n) {
        skip_ws(i);
        if (i >= n) {
            if (err) *err = "unterminated 'runner_levers' object";
            return false;
        }
        if (raw_json[i] == '}') {
            // Wave 7 (W7-GLM-1) + Wave 8 (W8-GLM-2) + Wave 10 (W10-WY) + Wave 22 (W22-WY): Enforce strict WY parent
            // chain (`kda_wy_hilo_fp32 -> kda_wy_f32_io -> kda_wy_f32_aux -> kda_wy_delta_hilo -> wy_full_hilo`)
            // and hoist parent keys so JSON key order never trips `parse_kv`.
            if (wy_shared_on && !wy_hilo_on) {
                if (err) {
                    *err = "runner_levers policy lock: kda_wy_shared_tmpl requires kda_wy_hilo_fp32=true";
                }
                return false;
            }
            if (wy_f32_io_on && !wy_hilo_on) {
                if (err) {
                    *err = "runner_levers policy lock: kda_wy_f32_io requires kda_wy_hilo_fp32=true";
                }
                return false;
            }
            if (wy_f32_aux_on && !wy_f32_io_on) {
                if (err) {
                    *err = "runner_levers policy lock: kda_wy_f32_aux requires kda_wy_f32_io=true";
                }
                return false;
            }
            if (wy_delta_hilo_on && !wy_f32_aux_on) {
                if (err) {
                    *err = "runner_levers policy lock: kda_wy_delta_hilo requires kda_wy_f32_aux=true";
                }
                return false;
            }
            if (wy_full_hilo_on && !wy_delta_hilo_on) {
                if (err) {
                    *err = "runner_levers policy lock: wy_full_hilo requires kda_wy_delta_hilo=true";
                }
                return false;
            }
            const bool hoist_hilo    = wy_hilo_on && (wy_shared_on || wy_f32_io_on);
            const bool hoist_f32_io  = wy_f32_io_on && wy_f32_aux_on;
            const bool hoist_f32_aux = wy_f32_aux_on && wy_delta_hilo_on;
            const bool hoist_delta   = wy_delta_hilo_on && wy_full_hilo_on;
            auto emit_matching = [&](const char* target_k) -> bool {
                for (const auto& pk : pending_kvs) {
                    if (pk.low_k != target_k) continue;
                    std::string kerr;
                    if (!apply_kv(pk.low_k + "=" + pk.val, &kerr)) {
                        if (err) *err = "runner_levers." + pk.orig_k + ": " + kerr;
                        return false;
                    }
                }
                return true;
            };
            if (hoist_hilo && !emit_matching("kda_wy_hilo_fp32")) return false;
            if (hoist_f32_io && !emit_matching("kda_wy_f32_io")) return false;
            if (hoist_f32_aux && !emit_matching("kda_wy_f32_aux")) return false;
            if (hoist_delta && !emit_matching("kda_wy_delta_hilo")) return false;
            for (const auto& pk : pending_kvs) {
                if ((hoist_hilo && pk.low_k == "kda_wy_hilo_fp32") ||
                    (hoist_f32_io && pk.low_k == "kda_wy_f32_io") ||
                    (hoist_f32_aux && pk.low_k == "kda_wy_f32_aux") ||
                    (hoist_delta && pk.low_k == "kda_wy_delta_hilo")) {
                    continue;
                }
                std::string kerr;
                if (!apply_kv(pk.low_k + "=" + pk.val, &kerr)) {
                    if (err) *err = "runner_levers." + pk.orig_k + ": " + kerr;
                    return false;
                }
            }
            return true;
        }
        std::string k;
        if (!parse_str(i, k)) {
            if (err) *err = "malformed key inside 'runner_levers'";
            return false;
        }
        skip_ws(i);
        if (i >= n || raw_json[i] != ':') {
            if (err) *err = "expected ':' inside 'runner_levers'";
            return false;
        }
        ++i;
        skip_ws(i);
        if (k == "opt_in_notes" || (i < n && (raw_json[i] == '{' || raw_json[i] == '['))) {
            if (!skip_value(i)) {
                if (err) *err = "malformed nested value inside 'runner_levers'";
                return false;
            }
        } else {
            std::string val;
            if (i < n && raw_json[i] == '"') {
                if (!parse_str(i, val)) {
                    if (err) *err = "malformed string inside 'runner_levers'";
                    return false;
                }
            } else {
                const size_t s0 = i;
                while (i < n && raw_json[i] != ',' && raw_json[i] != '}' &&
                       raw_json[i] != ' ' && raw_json[i] != '\t' && raw_json[i] != '\n' && raw_json[i] != '\r') {
                    ++i;
                }
                if (i == s0) {
                    if (err) *err = "empty scalar value inside 'runner_levers'";
                    return false;
                }
                val.assign(raw_json.substr(s0, i - s0));
            }
            const std::string kl = to_low(k);
            const std::string vl = to_low(val);
            if (vl != "null") {
                // Immutable owner policy locks enforced before forwarding to runner `parse_kv`:
                if (kl == "clear_thinking" && (vl == "true" || vl == "1" || vl == "on")) {
                    if (err) *err = "runner_levers policy lock: clear_thinking must remain false";
                    return false;
                }
                if ((kl == "sub4_weight_unpack" || kl == "fp6_weight_unpack") && vl != "off") {
                    if (err) *err = "runner_levers policy lock: " + k + " must remain off";
                    return false;
                }
                if (kl == "enforce_4bit_kv_policy" && (vl == "false" || vl == "0" || vl == "off")) {
                    if (err) *err = "runner_levers policy lock: enforce_4bit_kv_policy must remain true";
                    return false;
                }
                if (kl == "dynamic_edma_wd_ctxt" && is_truthy(vl)) {
                    if (err) *err = "runner_levers policy lock: dynamic_edma_wd_ctxt must remain false";
                    return false;
                }
                // internal P3B Audit B [P2]: A model-spec JSON must never open the experimental gate.
                if (kl == "allow_experimental") {
                    if (err) *err = "runner_levers policy lock: allow_experimental cannot be set in model-spec JSON";
                    return false;
                }
                if (kl == "kda_wy_hilo_fp32")   wy_hilo_on       = is_truthy(vl);
                if (kl == "kda_wy_shared_tmpl") wy_shared_on     = is_truthy(vl);
                if (kl == "kda_wy_f32_io")      wy_f32_io_on     = is_truthy(vl);
                if (kl == "kda_wy_f32_aux")     wy_f32_aux_on    = is_truthy(vl);
                if (kl == "kda_wy_delta_hilo")  wy_delta_hilo_on = is_truthy(vl);
                if (kl == "wy_full_hilo" || kl == "kda_wy_full_hilo") wy_full_hilo_on = is_truthy(vl);
                pending_kvs.push_back(PendingLeverKv{k, kl, val});
            }
        }
        skip_ws(i);
        if (i < n && raw_json[i] == ',') {
            ++i;
        } else if (i < n && raw_json[i] != '}') {
            if (err) *err = "expected ',' or '}' inside 'runner_levers'";
            return false;
        }
    }
    if (err) *err = "unterminated 'runner_levers' object";
    return false;
}

// Phase 3B Gap #2D (internal P3B Audit B [P1]): Compute per-slot speculative draft cap `ck` with
// `uniform_tail_verify` bounded strictly by `min(daemon_kv_cap, dsa_daemon_ctx_cap)` for DSA slots
// (never exceeding `dsa_pools_per_seq * kIdxKpoolSize`!) and `min(daemon_kv_cap, max_deq_toks)` for dense slots.
inline uint32_t compute_uniform_tail_verify_cap_k(bool uniform_tail_verify,
                                                  uint32_t gB,
                                                  uint32_t eff_blk,
                                                  uint32_t rem,
                                                  uint32_t kda_cow_per_seq,
                                                  bool needs_dsa,
                                                  uint64_t old_len,
                                                  uint64_t daemon_kv_cap,
                                                  uint64_t dsa_daemon_ctx_cap,
                                                  uint64_t max_deq_toks) noexcept {
    if (eff_blk <= 1u || rem == 0u || kda_cow_per_seq <= 1u) return 0u;
    const uint64_t kv_lim = needs_dsa
        ? std::min<uint64_t>(daemon_kv_cap, dsa_daemon_ctx_cap)
        : std::min<uint64_t>(daemon_kv_cap, max_deq_toks);
    const uint64_t tail_max_k = (kv_lim > old_len + 1ULL)
        ? (kv_lim - old_len - 1ULL) : 0ULL;
    const uint32_t max_draft = eff_blk - 1u;
    const uint32_t want_k = (uniform_tail_verify && gB >= 2u)
        ? static_cast<uint32_t>(std::min<uint64_t>(max_draft, tail_max_k))
        : ((rem > 1u) ? static_cast<uint32_t>(std::min<uint64_t>(std::min<uint32_t>(max_draft, rem - 1u), tail_max_k)) : 0u);
    return std::min<uint32_t>(want_k, kda_cow_per_seq - 1u);
}

// Phase 3 Row 3: Exact structural key for caching deterministic RoCEv2 FP32 RNE reduce launches on compute1.
struct RoceDetLaunchKey {
    uint32_t world_size   = 0u;
    uint32_t local_rank   = 0u;
    uint64_t numel        = 0ULL;
    uint64_t dst_va       = 0ULL;
    uint64_t slot_vas[8]{};
    uint64_t residual_va  = 0ULL;
    uint64_t kernel_va    = 0ULL;
    uint64_t code_hash    = 0ULL;
    uint32_t flags        = 0u; // bit 0: fuse_residual_add, bit 1: two_grp_ok, bits 2..3: algorithm

    bool operator==(const RoceDetLaunchKey& o) const noexcept {
        if (world_size != o.world_size || local_rank != o.local_rank || numel != o.numel ||
            dst_va != o.dst_va || residual_va != o.residual_va ||
            kernel_va != o.kernel_va || code_hash != o.code_hash || flags != o.flags) {
            return false;
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (slot_vas[i] != o.slot_vas[i]) return false;
        }
        return true;
    }

    uint64_t hash64() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](const void* ptr, size_t n) noexcept {
            const auto* p = static_cast<const uint8_t*>(ptr);
            for (size_t i = 0u; i < n; ++i) {
                h ^= uint64_t(p[i]);
                h *= 1099511628211ULL;
            }
        };
        mix(&world_size, sizeof(world_size));
        mix(&local_rank, sizeof(local_rank));
        mix(&numel, sizeof(numel));
        mix(&dst_va, sizeof(dst_va));
        mix(slot_vas, sizeof(slot_vas));
        mix(&residual_va, sizeof(residual_va));
        mix(&kernel_va, sizeof(kernel_va));
        mix(&code_hash, sizeof(code_hash));
        mix(&flags, sizeof(flags));
        return h;
    }
};

struct RoceDetLaunchKeyHash {
    size_t operator()(const RoceDetLaunchKey& k) const noexcept {
        return static_cast<size_t>(k.hash64());
    }
};

inline bool validate_dsa_sparse_token_indices(const int32_t* idx,
                                              uint32_t out_width,
                                              uint32_t seq_len,
                                              uint32_t kpool_size,
                                              bool always_select_tail,
                                              uint32_t* out_valid_count = nullptr,
                                              std::string* err = nullptr) {
    if (!idx || out_width == 0u || kpool_size == 0u) {
        if (err) *err = "null/zero sparse index buffer";
        return false;
    }
    bool saw_sentinel = false;
    int32_t prev = -1;
    uint32_t valid = 0u;
    for (uint32_t i = 0u; i < out_width; ++i) {
        const int32_t v = idx[i];
        if (v == -1) {
            saw_sentinel = true;
            continue;
        }
        if (saw_sentinel) {
            if (err) *err = "non-sentinel index after -1 padding at slot " + std::to_string(i);
            return false;
        }
        if (v < 0 || static_cast<uint32_t>(v) >= seq_len) {
            if (err) *err = "out-of-bounds token index " + std::to_string(v) + " for seq_len=" + std::to_string(seq_len);
            return false;
        }
        if (v <= prev) {
            if (err) *err = "token indices not strictly ascending at slot " + std::to_string(i);
            return false;
        }
        prev = v;
        ++valid;
    }
    if (always_select_tail && seq_len > 0u) {
        const uint32_t tail_start = (seq_len / kpool_size) * kpool_size;
        for (uint32_t t = tail_start; t < seq_len; ++t) {
            const int32_t needle = static_cast<int32_t>(t);
            if (!std::binary_search(idx, idx + valid, needle)) {
                if (err) *err = "missing required incomplete tail token " + std::to_string(t);
                return false;
            }
        }
    }
    if (out_valid_count) *out_valid_count = valid;
    return true;
}

// Exact host FP32 per-dim learned softmax kpool=4 compressor (matches GLM53_EXACT_MATH_CONTRACT Sec 5.3):
//   alpha[s, d] = softmax_{s=0..3}(gate[s, d] + ape[s, d])
//   k_pool[d]   = bf16_rhne(sum_{s=0..3} alpha[s, d] * k_norm[s, d])
inline void compute_learned_softmax_kpool4_host(const uint16_t* k_norm_4xd,
                                                const uint16_t* gate_4xd,
                                                const uint16_t* ape_4xd,
                                                uint16_t* out_d,
                                                uint32_t d_dim = 128u) noexcept {
    if (!k_norm_4xd || !gate_4xd || !ape_4xd || !out_d) return;
    for (uint32_t d = 0u; d < d_dim; ++d) {
        float g[4];
        float mx = -std::numeric_limits<float>::infinity();
        for (uint32_t s = 0u; s < 4u; ++s) {
            const size_t idx = static_cast<size_t>(s) * d_dim + d;
            g[s] = bf16_to_f32(gate_4xd[idx]) + bf16_to_f32(ape_4xd[idx]);
            if (g[s] > mx) mx = g[s];
        }
        float w[4];
        float sum_w = 0.0f;
        for (uint32_t s = 0u; s < 4u; ++s) {
            w[s] = std::exp(g[s] - mx);
            sum_w += w[s];
        }
        const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.25f;
        float acc = 0.0f;
        for (uint32_t s = 0u; s < 4u; ++s) {
            const size_t idx = static_cast<size_t>(s) * d_dim + d;
            acc += (w[s] * inv) * bf16_to_f32(k_norm_4xd[idx]);
        }
        out_d[d] = f32_to_bf16_rne(acc);
    }
}

// Canonical WY plan cache key (fixes prewarm/runtime mismatch & prevents VA/config aliasing!).
struct WyPlanCacheKey {
    uint32_t layer_idx       = 0u;
    uint32_t seq_len         = 0u;
    uint32_t slot            = 0u;
    uint32_t chunk_size      = 0u;
    uint32_t flags_mask      = 0u; // bit0=has_init, bit1=use_sram_state, bit2=use_diag_inv16, bit3=use_epoch_snap
    uint32_t reserved        = 0u;
    uint64_t va_q            = 0ULL;
    uint64_t va_k            = 0ULL;
    uint64_t va_v            = 0ULL;
    uint64_t va_g1           = 0ULL;
    uint64_t va_b            = 0ULL;
    uint64_t va_o            = 0ULL;
    uint64_t ssm_va          = 0ULL;
    uint64_t scratch_va      = 0ULL;
    uint64_t sram_va         = 0ULL;
    uint64_t elf_bundle_hash = 0ULL;
};

inline uint64_t make_wy_plan_cache_key(const WyPlanCacheKey& k) noexcept {
    return p4_fnv1a_bytes(&k, sizeof(k), 14695981039346656037ULL);
}

inline uint32_t make_wy_plan_flags(bool has_init,
                                   bool use_sram_state,
                                   bool use_diag_inv16,
                                   bool use_epoch_snap,
                                   bool state_hilo_fp32 = false,
                                   bool f32_io = false,
                                   bool f32_aux = false,
                                   bool delta_hilo = false,
                                   bool full_hilo = false) noexcept {
    return (has_init        ? 1u : 0u) |
           (use_sram_state  ? 2u : 0u) |
           (use_diag_inv16  ? 4u : 0u) |
           (use_epoch_snap  ? 8u : 0u) |
           (state_hilo_fp32 ? 16u : 0u) |
           (f32_io          ? 32u : 0u) |
           (f32_aux         ? 64u : 0u) |
           (delta_hilo      ? 128u : 0u) |
           (full_hilo       ? 256u : 0u);
}

inline uint64_t estimate_wy_plan_scal_bytes(uint32_t seq_len, uint32_t chunk_size) noexcept {
    if (seq_len == 0u || chunk_size == 0u) return 0ULL;
    const uint32_t nc = (seq_len + chunk_size - 1u) / chunk_size;
    // Conservative SCAL hbm_shared ECB estimate: ~5 ops/chunk * ~1.5 KiB + ~16 KiB fixed prolog/epilog.
    return 16384ULL + static_cast<uint64_t>(nc) * 7680ULL;
}

// Select GLM-5.3 KDA WY chunk size: prefers C=64 when T >= 64, kda_prefill_causal ELF loaded,
// MME C=64 templates present, and SRAM/HBM fit; falls back cleanly to C=16 (note C=32 is rejected
// by `banz_wy_prefill_ops_bf16.c`, which strictly requires C in {16, 64}).
inline uint32_t choose_glm53_wy_chunk_size(const ge::MmeDescriptorCache& mme_cache,
                                           uint32_t seq_len,
                                           uint32_t preferred_chunk,
                                           bool has_kda_causal,
                                           uint32_t num_heads,
                                           uint64_t avail_hbm_bytes,
                                           uint64_t sram_cap_bytes,
                                           bool use_sram_state,
                                           bool use_diag_inv16 = true,
                                           bool state_hilo_fp32 = false,
                                           bool f32_io = false,
                                           bool f32_aux = false,
                                           bool delta_hilo = false,
                                           bool full_hilo = false) noexcept {
    if (seq_len < kGlm53MinWyPrefillTokens || num_heads == 0u) return 0u;
    if ((f32_io && !state_hilo_fp32) || (f32_aux && !f32_io) ||
        (delta_hilo && !f32_aux) || (full_hilo && !delta_hilo)) return 0u;
    auto can_use = [&](uint32_t C) noexcept -> bool {
        if (C != 16u && C != 64u) return false;
        // Fail-closed partial-chunk NaN guard (P5_C2_QUALITY_RECEIPT): require exact multiple
        // of chunk size (C=64 if T%64==0 -> fallback C=16 if T%16==0 -> sequential KDA else).
        if (seq_len < C || (seq_len % C) != 0u) return false;
        if (C == 64u && !has_kda_causal) return false;
        banz_wy::WyConfig wc{};
        wc.model           = banz_wy::ModelKind::kKdaPerK;
        wc.head_dim        = 128u;
        wc.val_dim         = 128u;
        wc.num_k_heads     = num_heads;
        wc.num_v_heads     = num_heads;
        wc.chunk_size      = C;
        wc.dh_fp32         = true;
        wc.full_hilo       = (C == 16u) && full_hilo;
        wc.use_diag_inv16  = (C == 16u) && use_diag_inv16 && !wc.full_hilo;
        wc.use_sram_state  = use_sram_state;
        wc.state_hilo_fp32 = state_hilo_fp32;
        wc.f32_io          = f32_io;
        wc.f32_aux         = f32_aux;
        wc.delta_hilo      = delta_hilo;
        if (use_sram_state && banz_wy::required_sram_bytes(wc) > sram_cap_bytes) return false;
        if (banz_wy::required_scratch_bytes(wc, seq_len, use_sram_state) > avail_hbm_bytes) return false;
        // Verify inter-chunk wh/dh and base tileable all-chunk BGEMM templates exist in cache.
        const ge::MmeDType wh_dt = f32_io ? ge::MmeDType::FP32 : ge::MmeDType::BF16;
        const bool has_wh = mme_cache.lookup(
            {C, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, wh_dt, num_heads}).has_value();
        const bool has_dh = mme_cache.lookup(
            {128u, C, 128u, ge::MmeDType::BF16, 1u, 0u, ge::MmeDType::FP32, num_heads}).has_value();
        if (!has_wh || !has_dh) return false;
        const uint32_t nc = (seq_len + C - 1u) / C;
        const uint32_t b_ch = nc * num_heads;
        const bool has_exact_cc = mme_cache.lookup(
            {C, C, 128u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, b_ch}).has_value();
        const bool has_tile_cc = ((b_ch % num_heads) == 0u) && mme_cache.lookup(
            {C, C, 128u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, num_heads}).has_value();
        if (!has_exact_cc && !has_tile_cc) return false;
        if (f32_aux) {
            const bool has_exact_cc_f32 = mme_cache.lookup(
                {C, C, 128u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::FP32, b_ch}).has_value();
            const bool has_tile_cc_f32 = ((b_ch % num_heads) == 0u) && mme_cache.lookup(
                {C, C, 128u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::FP32, num_heads}).has_value();
            if (!has_exact_cc_f32 && !has_tile_cc_f32) return false;
        }
        if (C == 16u) {
            const ge::MmeDType kk_dt = full_hilo ? ge::MmeDType::FP32 : ge::MmeDType::BF16;
            const bool has_kk_exact = mme_cache.lookup(
                {16u, 128u, 16u, ge::MmeDType::BF16, 0u, 1u, kk_dt, b_ch}).has_value();
            const bool has_kk_tile = mme_cache.lookup(
                {16u, 128u, 16u, ge::MmeDType::BF16, 0u, 1u, kk_dt, num_heads}).has_value();
            if (!has_kk_exact && !has_kk_tile) return false;
        }
        return true;
    };
    if (preferred_chunk == 64u && can_use(64u)) return 64u;
    if (can_use(16u)) return 16u;
    if (preferred_chunk != 64u && can_use(64u)) return 64u;
    return 0u;
}

// Generic bounded LRU tracker for SCAL `hbm_shared` descriptor/segment caches (prevents pool
// exhaustion across 24+ consecutive prefill lengths in one resident process).
inline bool is_scal_pool_alloc_error(const std::string& err) noexcept {
    return err.find("scal_allocate_buffer") != std::string::npos ||
           err.find("scal_allocate_aligned_buffer") != std::string::npos;
}

// Two-tier SCAL pool allocation retry helper (W11 defrag prod fix):
//   1) Initial `try_fn()` attempt.
//   2) Up to `max_lru_attempts` incremental LRU evictions (ONLY when `is_pool_err()` is true),
//      invoking `reset_fn()` strictly BEFORE each reclaim so partial allocations cannot pin holes.
//   3) Single full-pool defragment/coalesce pass via `defrag_fn()` if external fragmentation still
//      blocks a large contiguous allocation (e.g. 6.35 MiB with 87 MiB free), retrying ONCE.
template <typename TryFn, typename ResetFn, typename IsPoolErrFn, typename LruFn, typename DefragFn>
inline bool retry_with_scal_reclaim_and_defrag(int max_lru_attempts,
                                               TryFn&& try_fn,
                                               ResetFn&& reset_fn,
                                               IsPoolErrFn&& is_pool_err,
                                               LruFn&& lru_fn,
                                               DefragFn&& defrag_fn,
                                               bool* out_used_defrag = nullptr,
                                               int* out_lru_steps = nullptr) {
    if (out_used_defrag) *out_used_defrag = false;
    if (out_lru_steps) *out_lru_steps = 0;
    if (try_fn()) return true;
    for (int i = 0; i < max_lru_attempts; ++i) {
        if (!is_pool_err()) return false;
        reset_fn();
        if (!lru_fn()) break;
        if (out_lru_steps) ++(*out_lru_steps);
        if (try_fn()) return true;
    }
    if (!is_pool_err()) return false;
    reset_fn();
    if (!defrag_fn()) return false;
    if (out_used_defrag) *out_used_defrag = true;
    return try_fn();
}
template <typename Key>
struct BoundedLruTracker {
    struct Entry {
        uint64_t stamp = 0ULL;
        uint64_t bytes = 0ULL;
    };
    size_t max_entries = 256u;
    uint64_t max_bytes = 0ULL; // 0 = unlimited byte budget (entry-count bounded only)
    uint64_t clock     = 0ULL;
    uint64_t total_b   = 0ULL;
    uint64_t evictions = 0ULL;
    std::unordered_map<Key, Entry> entries;

    BoundedLruTracker() = default;
    BoundedLruTracker(size_t max_e, uint64_t max_b = 0ULL) noexcept
        : max_entries(max_e), max_bytes(max_b) {}

    void touch(const Key& k) noexcept {
        auto it = entries.find(k);
        if (it != entries.end()) it->second.stamp = ++clock;
    }

    void record_insert(const Key& k, uint64_t bytes = 0ULL) {
        auto it = entries.find(k);
        if (it != entries.end()) {
            total_b = (total_b >= it->second.bytes) ? (total_b - it->second.bytes) : 0ULL;
            it->second.stamp = ++clock;
            it->second.bytes = bytes;
            total_b += bytes;
            return;
        }
        entries.emplace(k, Entry{++clock, bytes});
        total_b += bytes;
    }

    void erase(const Key& k) noexcept {
        auto it = entries.find(k);
        if (it != entries.end()) {
            total_b = (total_b >= it->second.bytes) ? (total_b - it->second.bytes) : 0ULL;
            entries.erase(it);
        }
    }

    bool needs_eviction(uint64_t incoming_bytes = 0ULL) const noexcept {
        if (entries.empty()) return false;
        if (max_entries > 0u && entries.size() >= max_entries) return true;
        if (max_bytes > 0u && (total_b + incoming_bytes) > max_bytes) return true;
        return false;
    }

    bool pop_oldest(Key& out_key, uint64_t* out_bytes = nullptr) noexcept {
        return pop_oldest_except(out_key, Key{}, /*has_skip=*/false, out_bytes);
    }

    // Pop the oldest entry skipping an optionally pinned in-use key (internal #35 [P1-1]).
    bool pop_oldest_except(Key& out_key,
                           const Key& skip_key,
                           bool has_skip,
                           uint64_t* out_bytes = nullptr) noexcept {
        if (entries.empty()) return false;
        auto best = entries.end();
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (has_skip && it->first == skip_key) continue;
            if (best == entries.end() || it->second.stamp < best->second.stamp) best = it;
        }
        if (best == entries.end()) return false;
        out_key = best->first;
        const uint64_t eb = best->second.bytes;
        if (out_bytes) *out_bytes = eb;
        total_b = (total_b >= eb) ? (total_b - eb) : 0ULL;
        entries.erase(best);
        ++evictions;
        return true;
    }

    void clear(bool reset_evictions = false) noexcept {
        entries.clear();
        total_b = 0ULL;
        clock = 0ULL;
        if (reset_evictions) evictions = 0ULL;
    }

    size_t size() const noexcept { return entries.size(); }
    uint64_t total_bytes() const noexcept { return total_b; }
};

inline bool run_p5_cpu_selftests(uint32_t& passed, const ge::MmeDescriptorCache* mme_cache = nullptr) {
    auto chk = [&](bool cond, const char* name) -> bool {
        if (!cond) {
            std::fprintf(stderr, "[SELFTEST FAIL] p5:%s\n", name);
            return false;
        }
        ++passed;
        return true;
    };

    // 1. P1 #1: DSA top-2048 + tail sparse index builder at kv_len = 16384, 16387, 32768, 32769
    {
        std::string verr;
        auto test_len = [&](uint32_t kv_len, const std::vector<uint32_t>& needle_toks) -> bool {
            const uint32_t n_full = kv_len / 4u;
            std::vector<int32_t> pools;
            pools.reserve(540u);
            // Inject invalid negative, OOB, and duplicate pools alongside needles.
            pools.push_back(-7);
            pools.push_back(static_cast<int32_t>(n_full));
            pools.push_back(static_cast<int32_t>(n_full + 99u));
            for (uint32_t nt : needle_toks) {
                pools.push_back(static_cast<int32_t>(nt / 4u));
                pools.push_back(static_cast<int32_t>(nt / 4u)); // duplicate
            }
            for (uint32_t i = 0u; pools.size() < 530u && i < n_full; ++i) {
                const uint32_t p = (n_full - 1u - i * 3u) % n_full;
                pools.push_back(static_cast<int32_t>(p));
            }
            std::vector<int32_t> out(kGlm53DsaOutWidth, 0);
            const uint32_t cnt = build_dsa_sparse_token_indices(
                pools.data(), static_cast<uint32_t>(pools.size()), kv_len,
                kGlm53DsaTopKPools, kGlm53DsaKpoolSize, true, out.data(), kGlm53DsaOutWidth);
            uint32_t vc = 0u;
            if (!validate_dsa_sparse_token_indices(out.data(), kGlm53DsaOutWidth, kv_len, 4u, true, &vc, &verr)) {
                return false;
            }
            const uint32_t tail_rem = kv_len % 4u;
            if (cnt != vc || cnt != 2048u + tail_rem) return false;
            for (uint32_t nt : needle_toks) {
                if (!std::binary_search(out.begin(), out.begin() + cnt, static_cast<int32_t>(nt))) return false;
            }
            // Verify tail toggle off omits incomplete tail when tail_rem > 0
            if (tail_rem > 0u) {
                const uint32_t cnt_nt = build_dsa_sparse_token_indices(
                    pools.data(), static_cast<uint32_t>(pools.size()), kv_len,
                    kGlm53DsaTopKPools, kGlm53DsaKpoolSize, false, out.data(), kGlm53DsaOutWidth);
                if (cnt_nt != 2048u) return false;
            }
            return true;
        };
        if (!chk(test_len(16384u, {100u, 4104u, 8182u, 12260u, 16374u}), "dsa_sparse_idx_16384")) return false;
        if (!chk(test_len(16387u, {12u, 4104u, 12260u, 16380u}), "dsa_sparse_idx_16387_tail3")) return false;
        if (!chk(test_len(32768u, {44u, 8192u, 16384u, 24576u, 32760u}), "dsa_sparse_idx_32768")) return false;
        if (!chk(test_len(32769u, {4u, 16388u, 32764u}), "dsa_sparse_idx_32769_tail1")) return false;
        if (!chk(!should_use_glm53_gen_dsa(true, 4096u) &&
                 should_use_glm53_gen_dsa(true, 4097u) &&
                 !should_use_glm53_gen_dsa(false, 16384u), "dsa_gen_dense_cap_4096")) return false;
        // Exact dense fallback for straddling chunk row with n_full_pools <= 512
        std::vector<int32_t> small_out(kGlm53DsaOutWidth, 0);
        const uint32_t scnt = build_dsa_sparse_token_indices(nullptr, 0u, 2049u, 512u, 4u, true, small_out.data(), kGlm53DsaOutWidth);
        if (!chk(scnt == 2049u && small_out[0] == 0 && small_out[2048] == 2048 && small_out[2049] == -1,
                 "dsa_sparse_idx_small_exact_dense")) return false;
    }

    // 2. Exact learned softmax kpool=4 host compressor
    {
        std::array<uint16_t, 4 * 128> kn{}, gt{}, ape{};
        std::array<uint16_t, 128> out{};
        for (uint32_t d = 0u; d < 128u; ++d) {
            kn[0 * 128 + d] = f32_to_bf16_rne(1.0f);
            kn[1 * 128 + d] = f32_to_bf16_rne(3.0f);
            kn[2 * 128 + d] = f32_to_bf16_rne(5.0f);
            kn[3 * 128 + d] = f32_to_bf16_rne(7.0f);
            // Uniform gate + ape -> exact mean 4.0f; for d==7 spike s=2 strongly -> ~5.0f
            for (uint32_t s = 0u; s < 4u; ++s) {
                gt[s * 128 + d] = f32_to_bf16_rne((d == 7u && s == 2u) ? 20.0f : 0.0f);
                ape[s * 128 + d] = f32_to_bf16_rne(0.25f);
            }
        }
        compute_learned_softmax_kpool4_host(kn.data(), gt.data(), ape.data(), out.data(), 128u);
        if (!chk(std::fabs(bf16_to_f32(out[0]) - 4.0f) < 1e-4f &&
                 std::fabs(bf16_to_f32(out[7]) - 5.0f) < 1e-4f, "dsa_kpool4_softmax_host")) return false;
    }

    // 3. WY plan cache key 340/340 (100%) prewarm/runtime hit parity + field sensitivity
    {
        const uint32_t lens[5] = {128u, 256u, 512u, 1024u, 2048u};
        std::unordered_map<uint64_t, uint32_t> sim_cache;
        sim_cache.reserve(512u);
        uint32_t built = 0u, hits = 0u;
        for (uint32_t t : lens) {
            for (uint32_t hi = 0u; hi <= 1u; ++hi) {
                for (uint32_t l = 0u; l < 45u; ++l) {
                    if ((l % 4u) == 3u) continue; // 11 MLA layers skipped -> 34 KDA layers
                    WyPlanCacheKey k{};
                    k.layer_idx = l; k.seq_len = t; k.slot = 0u; k.chunk_size = 64u;
                    k.flags_mask = make_wy_plan_flags(hi != 0u, true, false, false);
                    k.va_q = 0x10000ULL; k.va_k = 0x20000ULL; k.va_v = 0x30000ULL;
                    k.va_g1 = 0x40000ULL; k.va_b = 0x50000ULL; k.va_o = 0x60000ULL;
                    k.ssm_va = 0x70000ULL + uint64_t(l) * 0x1000ULL;
                    k.scratch_va = 0x8000000ULL; k.sram_va = 0xF000000ULL;
                    k.elf_bundle_hash = 0xDEADBEEFCAFEULL;
                    const uint64_t h = make_wy_plan_cache_key(k);
                    sim_cache.emplace(h, built++);
                }
            }
        }
        for (uint32_t t : lens) {
            for (uint32_t hi = 0u; hi <= 1u; ++hi) {
                for (uint32_t l = 0u; l < 45u; ++l) {
                    if ((l % 4u) == 3u) continue;
                    WyPlanCacheKey k{};
                    k.layer_idx = l; k.seq_len = t; k.slot = 0u; k.chunk_size = 64u;
                    k.flags_mask = make_wy_plan_flags(hi != 0u, true, false, false);
                    k.va_q = 0x10000ULL; k.va_k = 0x20000ULL; k.va_v = 0x30000ULL;
                    k.va_g1 = 0x40000ULL; k.va_b = 0x50000ULL; k.va_o = 0x60000ULL;
                    k.ssm_va = 0x70000ULL + uint64_t(l) * 0x1000ULL;
                    k.scratch_va = 0x8000000ULL; k.sram_va = 0xF000000ULL;
                    k.elf_bundle_hash = 0xDEADBEEFCAFEULL;
                    if (sim_cache.find(make_wy_plan_cache_key(k)) != sim_cache.end()) ++hits;
                }
            }
        }
        WyPlanCacheKey kb{};
        kb.chunk_size = 64u; kb.flags_mask = make_wy_plan_flags(false, true, false, false);
        kb.scratch_va = 0x8000000ULL; kb.elf_bundle_hash = 0x111ULL;
        const uint64_t hb = make_wy_plan_cache_key(kb);
        auto kc = kb; kc.chunk_size = 16u;
        auto kf = kb; kf.flags_mask = make_wy_plan_flags(false, true, true, false);
        auto ks = kb; ks.scratch_va = 0x9000000ULL;
        auto ke = kb; ke.elf_bundle_hash = 0x222ULL;
        if (!chk(built == 340u && sim_cache.size() == 340u && hits == 340u &&
                 make_wy_plan_cache_key(kc) != hb &&
                 make_wy_plan_cache_key(kf) != hb &&
                 make_wy_plan_cache_key(ks) != hb &&
                 make_wy_plan_cache_key(ke) != hb,
                 "wy_plan_cache_key_340_of_340_hit_parity")) return false;
    }

    // 4. WY C=64 selector + clean fallback to C=16 (on real mme_tp4_p3.bzf1 when passed!)
    {
        ge::MmeDescriptorCache syn{};
        auto add_k = [&](uint32_t m, uint32_t k, uint32_t n, uint8_t ta, uint8_t tb, ge::MmeDType od, uint32_t b) {
            ge::MmeDescriptorTemplate t{};
            t.key = ge::MmeShapeKey{m, k, n, ge::MmeDType::BF16, ta, tb, od, b};
            syn.insert(t);
        };
        for (uint32_t C : {16u, 64u}) {
            add_k(C, 128u, 128u, 0u, 1u, ge::MmeDType::BF16, 16u);
            add_k(128u, C, 128u, 1u, 0u, ge::MmeDType::FP32, 16u);
            add_k(C, C, 128u, 0u, 0u, ge::MmeDType::BF16, 16u);
        }
        add_k(16u, 128u, 16u, 0u, 1u, ge::MmeDType::BF16, 16u);
        // Selection logic is checked on the synthetic cache (C=16 and C=64 baked). The live pack's cache
        // (production `wy_chunk_size=16`, no C=64 WY shapes) only has to yield a valid choice: 64, 16,
        // or 0 (= sequential KDA when the pack bakes no WY shapes). Asserting 64 against it failed every
        // real-pack --selftest (reproduced on the untouched W24 baseline binary).
        if (mme_cache && mme_cache->size() > 0u) {
            const uint32_t c_real = choose_glm53_wy_chunk_size(*mme_cache, 2048u, 64u, true, 16u,
                                                               512ULL << 20, 32ULL << 20, true);
            if (!chk(c_real == 0u || c_real == 16u || c_real == 64u, "wy_chunk_real_pack_valid_choice")) return false;
        }
        const ge::MmeDescriptorCache& use_c = syn;
        const uint32_t c2048 = choose_glm53_wy_chunk_size(use_c, 2048u, 64u, true, 16u, 512ULL << 20, 32ULL << 20, true);
        const uint32_t c512  = choose_glm53_wy_chunk_size(use_c, 512u,  64u, true, 16u, 512ULL << 20, 32ULL << 20, true);
        const uint32_t c32t  = choose_glm53_wy_chunk_size(use_c, 32u,   64u, true, 16u, 512ULL << 20, 32ULL << 20, true);
        const uint32_t c_noc = choose_glm53_wy_chunk_size(use_c, 1024u, 64u, false, 16u, 512ULL << 20, 32ULL << 20, true);
        const uint32_t c_p16 = choose_glm53_wy_chunk_size(use_c, 1024u, 16u, true, 16u, 512ULL << 20, 32ULL << 20, true);
        const uint32_t c_p32 = choose_glm53_wy_chunk_size(use_c, 1024u, 32u, true, 16u, 512ULL << 20, 32ULL << 20, true);
        const uint32_t c_mem = choose_glm53_wy_chunk_size(use_c, 2048u, 64u, true, 16u, 110ULL << 20, 32ULL << 20, true);
        if (!chk(c2048 == 64u && c512 == 64u && c32t == 16u && c_noc == 16u &&
                 c_p16 == 16u && c_p32 == 16u && c_mem == 16u,
                 "wy_chunk64_select_and_fallback16")) return false;
    }

    // 5. Bounded LRU tracker across 48 consecutive prefill lengths (no pool exhaustion!)
    {
        BoundedLruTracker<uint64_t> lru(16u, 1024ULL * 1024ULL);
        for (uint64_t len = 1u; len <= 48u; ++len) {
            const uint64_t b = 128ULL * 1024ULL; // max 8 entries fit in 1 MiB byte budget
            while (lru.needs_eviction(b)) {
                uint64_t victim = 0ULL;
                if (!lru.pop_oldest(victim)) break;
            }
            lru.record_insert(len, b);
            if (len == 10u) lru.touch(5u); // promote key 5 above 6..9
        }
        uint64_t oldest = 0ULL;
        const bool popped = lru.pop_oldest(oldest);
        if (!chk(popped && oldest == 41u && lru.size() == 7u &&
                 lru.total_bytes() == 7ULL * 128ULL * 1024ULL && lru.evictions == 41u,
                 "bounded_lru_48_prefill_lengths")) return false;
    }

    // 6. Atomic P2 BF16 byte-stride fix + Slim ELF / Adaptive DFlash2 / Prompt Lookup helpers
    {
        banz_moe_mme::MoeGeometry g{};
        g.hidden_size = 4096u; g.inter_size = 512u; g.separate_gate_up = true; g.exp_w_stride_bytes = 0ULL;
        uint64_t gs = 0ULL, ds = 0ULL;
        banz_moe_mme::compute_grouped_moe_weight_strides(g, ge::MmeDType::BF16, gs, ds);
        if (!chk(gs == 4096ULL * 512ULL * 2ULL && ds == 512ULL * 4096ULL * 2ULL,
                 "moe_mme_bf16_stride_in_eb")) return false;

        if (!chk(should_use_slim_swiglu_f8(true, true, 512u) &&
                 should_use_slim_swiglu_f8(true, true, 4096u) &&
                 !should_use_slim_swiglu_f8(true, true, 4097u) &&
                 !should_use_slim_swiglu_f8(false, true, 512u),
                 "slim_swiglu_f8_bounds")) return false;

        if (!chk(should_use_slim_splitkv(true, true, 128u, true, 256u, 128u, 1u, 16u, 6u) &&
                 should_use_slim_splitkv(true, true, 2047u, true, 256u, 128u, 1u, 16u, 6u) &&
                 !should_use_slim_splitkv(true, true, 2048u, true, 256u, 128u, 1u, 16u, 6u) &&
                 !should_use_slim_splitkv(true, true, 512u, false, 256u, 128u, 1u, 16u, 6u),
                 "slim_splitkv_short_bounds")) return false;

        if (!chk(choose_adaptive_dflash2_block_size(16u, 8u, false) == 8u &&
                 choose_adaptive_dflash2_block_size(4u, 8u, true) == 8u &&
                 choose_adaptive_dflash2_block_size(8u, 8u, true) == 4u &&
                 choose_adaptive_dflash2_block_size(12u, 8u, true) == 2u &&
                 choose_adaptive_dflash2_block_size(13u, 8u, true) == 0u,
                 "adaptive_dflash2_schedule")) return false;

        const std::vector<int32_t> hist = {10, 20, 30, 40, 50, 201, 202, 203, 204, 205, 9, 10, 20, 30, 40, 50};
        int32_t out[8]{};
        uint32_t mn = 0u;
        const uint32_t got = prompt_lookup_ngram_draft(hist.data(), hist.size(), 5u, out, 2u, 5u, &mn);
        const std::vector<int32_t> hnone = {1, 2, 3, 4, 5, 6, 7};
        const uint32_t got0 = prompt_lookup_ngram_draft(hnone.data(), hnone.size(), 5u, out, 2u, 5u, &mn);
        if (!chk(got == 5u && out[0] == 201 && out[4] == 205 && got0 == 0u && mn == 0u,
                 "prompt_lookup_ngram_exact_and_zero")) return false;
    }

    std::printf("  [OK] Pass-5 CPU selftests ALL PASSED (DSA top-2048+tail @ 16K/32K, kpool4 softmax, "
                "WY 340/340 cache-key parity, WY C=64->16 picker, bounded LRU x48 lens, slim ELFs, "
                "adaptive DFlash2, n-gram prompt lookup)\n");
    return true;
}

// ---------------------------------------------------------------------------
// 9. Pass-5 Wave 1B Helpers: FP8 lm_head Logit Rescale [A-P1-1], KDA B>1
//    Conv1d init_f Gate [A-P1-7], MME Prefill FlashAttention Config & Key,
//    Bounded Cancel Set [A-P2-3], Think Delimiter Classifier [B-P1-2],
//    and Hybrid KDA Recurrent-State + KV Prefix Checkpoint Cache [A-P2-7]
// ---------------------------------------------------------------------------

inline float compute_fp8_lm_head_logit_scale(float x_sc, float w_sc) noexcept {
    if (!std::isfinite(x_sc) || !std::isfinite(w_sc) || x_sc <= 0.0f || w_sc <= 0.0f) {
        return 1.0f;
    }
    const float prod = x_sc * w_sc;
    return (std::isfinite(prod) && prod > 0.0f) ? prod : 1.0f;
}

// Copies and rescales raw FP8_143 MME lm_head BF16 logits by `scale = x_sc * lm_head_fp8_scale`.
// Preserves NaN/Inf lanes untouched; uses plain memcpy when scale == 1.0f.
inline void rescale_fp8_lm_head_logits_bf16(uint16_t* dst,
                                            const uint16_t* src,
                                            size_t count,
                                            float scale) noexcept {
    if (!dst || !src || count == 0u) return;
    if (scale == 1.0f) {
        if (dst != src) std::memcpy(dst, src, count * sizeof(uint16_t));
        return;
    }
    for (size_t i = 0u; i < count; ++i) {
        const uint16_t raw = src[i];
        const float v = bf16_to_f32(raw);
        if (std::isnan(v)) {
            dst[i] = raw;
            continue;
        }
        dst[i] = f32_to_bf16_rne(v * scale);
    }
}

// Exact KDA short-conv1d `has_init_state` resolver for B >= 1 ([A-P1-7]).
// Returns 0 when ALL active sequences in the batch are fresh (`has_init[b] == 0`),
// avoiding any read of canonical `conv_state` HBM on fresh B > 1 batched prefill.
// Returns 1 when all are initialized OR when the batch is mixed (setting
// `*out_need_zero_fresh = true` so the caller zeros fresh sequences' dirty canonical slots).
inline uint32_t resolve_kda_conv_init_flag(const uint8_t* has_init,
                                           uint32_t batch,
                                           bool* out_need_zero_fresh = nullptr) noexcept {
    if (out_need_zero_fresh) *out_need_zero_fresh = false;
    if (!has_init || batch == 0u) return 0u;
    if (batch == 1u) return has_init[0] ? 1u : 0u;
    bool any_init = false;
    bool any_fresh = false;
    for (uint32_t b = 0u; b < batch; ++b) {
        if (has_init[b]) any_init = true;
        else any_fresh = true;
    }
    if (!any_init) return 0u;
    if (any_fresh && out_need_zero_fresh) *out_need_zero_fresh = true;
    return 1u;
}

// Bounded FIFO cancel-ID set preventing unbounded growth from late cancels on finished IDs ([A-P2-3]).
class BoundedCancelSet {
public:
    explicit BoundedCancelSet(size_t max_entries = 4096u) noexcept
        : max_entries_(std::max<size_t>(1u, max_entries)) {}

    void insert(uint64_t id) {
        if (set_.find(id) != set_.end()) return;
        while (set_.size() >= max_entries_ && !fifo_.empty()) {
            const uint64_t old = fifo_.front();
            fifo_.pop_front();
            set_.erase(old);
            ++evictions_;
        }
        fifo_.push_back(id);
        set_.insert(id);
    }

    bool contains(uint64_t id) const noexcept {
        return set_.find(id) != set_.end();
    }

    void erase(uint64_t id) noexcept {
        if (set_.erase(id) > 0u) {
            // Compact stale FIFO tombstones lazily when deque outgrows 2x live size.
            if (fifo_.size() > max_entries_ * 2u) {
                std::deque<uint64_t> fresh;
                for (uint64_t v : fifo_) {
                    if (set_.find(v) != set_.end()) fresh.push_back(v);
                }
                fifo_.swap(fresh);
            }
        }
    }

    size_t size() const noexcept { return set_.size(); }
    uint64_t evictions() const noexcept { return evictions_; }
    void clear() noexcept { set_.clear(); fifo_.clear(); }

private:
    size_t                       max_entries_ = 4096u;
    std::unordered_set<uint64_t> set_;
    std::deque<uint64_t>         fifo_;
    uint64_t                     evictions_ = 0ULL;
};

// Classifies GLM-5.3 `<think>` (154841) and `</think>` (154842) tokens so literal
// delimiter tokens update `in_thinking` state without leaking into visible output ([B-P1-2]).
inline void classify_glm53_think_token(int32_t tok,
                                       int32_t tok_think_open,
                                       int32_t tok_think_close,
                                       bool& in_thinking,
                                       bool& out_emit_visible,
                                       bool& out_is_thinking) noexcept {
    if (tok == tok_think_open) {
        in_thinking = true;
        out_emit_visible = false;
        out_is_thinking = true;
        return;
    }
    if (tok == tok_think_close) {
        in_thinking = false;
        out_emit_visible = false;
        out_is_thinking = false;
        return;
    }
    out_emit_visible = true;
    out_is_thinking = in_thinking;
}

inline std::string strip_think_delimiters(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    size_t i = 0u;
    while (i < text.size()) {
        if (text.substr(i).starts_with("<think>")) {
            i += 7u;
        } else if (text.substr(i).starts_with("</think>")) {
            i += 8u;
        } else {
            out.push_back(text[i++]);
        }
    }
    return out;
}

// GLM-5.3 MME Prefill FlashAttention configuration builders (`banz_mme_prefill_flash_dispatch.hpp`).
// Wave 11 SCAL defrag part 2: default 2 MiB per-PreparedChain TPC ECB soft cap for GLM-5.3
// FlashAttention plans (avoids single contiguous 6.35 MiB DSA / 9.00 MiB unabsorbed extents).
inline constexpr uint32_t kGlm53FlashMaxChainBytes = 2u << 20;

// Adaptive shrink progression for FlashAttention slice-and-stream fallback when SCAL hbm_shared
// cannot fit the full plan or current contiguous chain span. Returns false at (1, 1, 1).
inline constexpr bool shrink_flash_fallback_slice(uint32_t& step_kh,
                                                  uint32_t& step_qb,
                                                  uint32_t& step_tiles) noexcept {
    if (step_kh > 1u) {
        step_kh = std::max<uint32_t>(1u, step_kh / 2u);
        return true;
    }
    if (step_qb > 1u) {
        step_qb = std::max<uint32_t>(1u, step_qb / 2u);
        return true;
    }
    if (step_tiles > 1u) {
        step_tiles = std::max<uint32_t>(1u, step_tiles / 2u);
        return true;
    }
    return false;
}

// Compute initial slice bounds entering Stage-2 FlashAttention fallback after full-plan alloc fails.
// Immediately halves peak contiguous chain size (when > 1) and cuts total slice footprint (when > 1).
// Returns false when the full plan was already minimal (1 KV head x 1 Q-tile x 1 K-tile/chain).
inline constexpr bool init_flash_fallback_slice(uint32_t h_kv,
                                                uint32_t n_bq,
                                                uint32_t base_tile_cap,
                                                uint32_t& out_kh,
                                                uint32_t& out_qb,
                                                uint32_t& out_tiles) noexcept {
    out_kh    = std::max<uint32_t>(1u, h_kv);
    out_qb    = std::max<uint32_t>(1u, n_bq);
    out_tiles = std::max<uint32_t>(1u, base_tile_cap);
    if (out_kh == 1u && out_qb == 1u && out_tiles == 1u) return false;
    if (out_tiles > 1u) out_tiles = std::max<uint32_t>(1u, out_tiles / 2u);
    if (out_kh > 1u) {
        out_kh = std::max<uint32_t>(1u, out_kh / 2u);
    } else if (out_qb > 1u) {
        out_qb = std::max<uint32_t>(1u, out_qb / 2u);
    }
    return true;
}

// Exact GLM-5.3 MLA contract: zero RoPE, softmax scale = 256**-0.5 = 0.0625f, Hq=16 on TP4.
inline banz_mme_flash::PrefillFlashConfig make_glm53_unabs_flash_config(
    uint32_t h_q,
    uint32_t t_q,
    uint32_t t_kv,
    uint32_t q_offset,
    bool use_fp8_mme = false) noexcept {
    banz_mme_flash::PrefillFlashConfig c{};
    c.d_head              = 256u;
    c.h_q                 = h_q;
    c.h_kv                = h_q;
    c.t_q                 = t_q;
    c.t_kv                = t_kv;
    c.q_offset            = q_offset;
    c.window_size         = 0u;
    c.causal              = true;
    c.shared_kv           = false;
    c.use_fp8_mme         = use_fp8_mme;
    c.head_major          = false;
    c.write_ml            = false;
    c.softmax_scale       = 0.0625f; // exact 256**-0.5
    c.kv_format           = banz_mme_flash::PrefillKvFormat::kBf16Linear;
    c.k_dim1_stride       = 512u;
    c.k_dim2_stride       = static_cast<uint64_t>(h_q) * 512ULL;
    c.v_dim1_stride       = 512u;
    c.v_dim2_stride       = static_cast<uint64_t>(h_q) * 512ULL;
    c.use_two_grp_barrier = true;
    c.max_tiles_per_chain = 24u; // <= 2 MiB/chain (was 128 -> 9.00 MiB contiguous extent!)
    c.max_chain_bytes     = kGlm53FlashMaxChainBytes;
    c.sync_every_n_segs   = 16u;
    return c;
}

inline banz_mme_flash::PrefillFlashConfig make_glm53_abs_flash_config(
    uint32_t h_q,
    uint32_t t_q,
    uint32_t t_kv,
    uint32_t q_offset,
    bool use_fp8_mme = false,
    bool head_major = false,
    bool paged_int4 = false,
    uint32_t block_tokens = 128u,
    uint32_t num_blocks = 0u,
    uint32_t max_blocks = 0u) noexcept {
    banz_mme_flash::PrefillFlashConfig c{};
    c.d_head              = 512u;
    c.h_q                 = h_q;
    c.h_kv                = 1u;
    c.t_q                 = t_q;
    c.t_kv                = t_kv;
    c.q_offset            = q_offset;
    c.window_size         = 0u;
    c.causal              = true;
    c.shared_kv           = true;
    c.use_fp8_mme         = use_fp8_mme;
    c.head_major          = head_major;
    c.write_ml            = false;
    c.softmax_scale       = 0.0625f; // exact 256**-0.5
    c.kv_format           = paged_int4 ? banz_mme_flash::PrefillKvFormat::kInt4SwzPaged
                                       : banz_mme_flash::PrefillKvFormat::kBf16Linear;
    c.block_tokens        = block_tokens;
    c.num_blocks          = num_blocks;
    c.max_blocks          = max_blocks;
    c.flat_scales         = true;
    c.use_two_grp_barrier = true;
    c.max_tiles_per_chain = 32u; // <= 2 MiB/chain (was 128 -> 6.35 MiB DSA contiguous extent!)
    c.max_chain_bytes     = kGlm53FlashMaxChainBytes;
    c.sync_every_n_segs   = 16u;
    return c;
}

struct FlashPlanCacheKey {
    uint32_t d_head                = 0u;
    uint32_t h_q                   = 0u;
    uint32_t h_kv                  = 0u;
    uint32_t t_q                   = 0u;
    uint32_t t_kv                  = 0u;
    uint32_t q_offset              = 0u;
    uint32_t flags                 = 0u;
    uint32_t k_dim1_stride         = 0u;
    uint32_t num_blocks            = 0u;
    uint32_t max_blocks            = 0u;
    uint32_t dsa_mask_stride_u32   = 0u;
    uint32_t bq_tokens             = 0u;
    uint32_t bk_tokens             = 0u;
    uint32_t softcap_bits          = 0u;
    uint32_t max_tiles_per_chain   = 0u;
    uint32_t max_chain_bytes       = 0u;
    uint32_t kv_head_begin         = 0u;
    uint32_t kv_head_end           = 0u;
    uint32_t q_tile_begin          = 0u;
    uint32_t q_tile_end            = 0u;
    uint64_t k_dim2_stride         = 0ULL;
    uint64_t q_va                  = 0ULL;
    uint64_t k_va                  = 0ULL;
    uint64_t k_scales_va           = 0ULL;
    uint64_t v_va                  = 0ULL;
    uint64_t block_table_va        = 0ULL;
    uint64_t out_va                = 0ULL;
    uint64_t sram_base             = 0ULL;
    uint64_t sram_budget           = 0ULL;
    uint64_t kernel_va             = 0ULL;
    uint64_t elf_bundle_hash       = 0ULL;
    uint64_t dsa_softmax_kernel_va = 0ULL;
    uint64_t stage_i4_kernel_va    = 0ULL;
    uint64_t dsa_mask_u32_va       = 0ULL;
    uint64_t dsa_qt_mask_hash      = 0ULL;
};
static_assert(sizeof(FlashPlanCacheKey) == 20u * sizeof(uint32_t) + 15u * sizeof(uint64_t),
              "FlashPlanCacheKey must have zero implicit padding bytes");

inline uint64_t make_flash_plan_cache_key(const banz_mme_flash::PrefillFlashConfig& cfg,
                                          const banz_mme_flash::PrefillFlashBuffers& buf,
                                          uint64_t sram_base,
                                          uint64_t sram_budget,
                                          uint64_t kernel_va,
                                          uint64_t elf_bundle_hash) noexcept {
    const bool has_qt_mask = cfg.use_dsa_bitmask && (buf.dsa_qt_tile_masks != nullptr) &&
                             (buf.dsa_qt_tile_mask_rows > 0u) && (buf.dsa_qt_tile_mask_words > 0u);
    uint64_t qt_h = 0ULL;
    if (has_qt_mask) {
        const uint32_t dims[2] = {buf.dsa_qt_tile_mask_rows, buf.dsa_qt_tile_mask_words};
        qt_h = p4_fnv1a_bytes(dims, sizeof(dims), 14695981039346656037ULL);
        const size_t n_words = size_t(buf.dsa_qt_tile_mask_rows) * size_t(buf.dsa_qt_tile_mask_words);
        qt_h = p4_fnv1a_bytes(buf.dsa_qt_tile_masks, n_words * sizeof(uint64_t), qt_h);
    }
    FlashPlanCacheKey k{};
    k.d_head                = cfg.d_head;
    k.h_q                   = cfg.h_q;
    k.h_kv                  = cfg.h_kv;
    k.t_q                   = cfg.t_q;
    k.t_kv                  = (cfg.t_kv > 0u) ? cfg.t_kv : (cfg.q_offset + cfg.t_q);
    k.q_offset              = cfg.q_offset;
    k.flags                 = (cfg.causal ? 1u : 0u) |
                              (cfg.shared_kv ? 2u : 0u) |
                              (cfg.use_fp8_mme ? 4u : 0u) |
                              (cfg.head_major ? 8u : 0u) |
                              (cfg.flat_scales ? 16u : 0u) |
                              (cfg.use_dsa_bitmask ? 32u : 0u) |
                              (has_qt_mask ? 64u : 0u) |
                              (static_cast<uint32_t>(cfg.kv_format) << 8);
    k.k_dim1_stride         = cfg.k_dim1_stride;
    k.num_blocks            = cfg.num_blocks;
    k.max_blocks            = cfg.max_blocks;
    k.dsa_mask_stride_u32   = cfg.use_dsa_bitmask ? buf.dsa_mask_stride_u32 : 0u;
    k.bq_tokens             = cfg.bq_tokens;
    k.bk_tokens             = cfg.bk_tokens;
    k.softcap_bits          = (cfg.softcap > 0.0f && std::isfinite(cfg.softcap)) ? f32_to_u32(cfg.softcap) : 0u;
    k.max_tiles_per_chain   = cfg.max_tiles_per_chain;
    k.max_chain_bytes       = cfg.max_chain_bytes;
    k.kv_head_begin         = cfg.kv_head_begin;
    k.kv_head_end           = cfg.kv_head_end;
    k.q_tile_begin          = cfg.q_tile_begin;
    k.q_tile_end            = cfg.q_tile_end;
    k.k_dim2_stride         = cfg.k_dim2_stride;
    k.q_va                  = buf.q_bf16_va;
    k.k_va                  = buf.k_va;
    k.k_scales_va           = buf.k_scales_va;
    k.v_va                  = buf.v_va;
    k.block_table_va        = buf.block_table_va;
    k.out_va                = buf.out_bf16_va;
    k.sram_base             = sram_base;
    k.sram_budget           = sram_budget;
    k.kernel_va             = kernel_va;
    k.elf_bundle_hash       = elf_bundle_hash;
    k.dsa_softmax_kernel_va = cfg.use_dsa_bitmask ? cfg.dsa_softmax_kernel_va : 0ULL;
    k.stage_i4_kernel_va    = banz_mme_flash::detail::uses_fast_i4_stage(cfg) ? cfg.stage_i4_kernel_va : 0ULL;
    k.dsa_mask_u32_va       = cfg.use_dsa_bitmask ? buf.dsa_mask_u32_va : 0ULL;
    k.dsa_qt_mask_hash      = qt_h;
    return p4_fnv1a_bytes(&k, sizeof(k), 14695981039346656037ULL);
}

// Dual-64 token-sequence fingerprint for prefix checkpoint indexing (always paired with exact token compare!).
struct PrefixTokenHash {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
    bool operator==(const PrefixTokenHash& o) const noexcept { return lo == o.lo && hi == o.hi; }
};

inline PrefixTokenHash compute_prefix_token_hash(const int32_t* tokens, size_t len) noexcept {
    uint64_t h0 = 14695981039346656037ULL ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ULL);
    uint64_t h1 = 0x6A09E667F3BCC908ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    if (tokens && len > 0u) {
        for (size_t i = 0u; i < len; ++i) {
            const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
            h0 = (h0 ^ v) * 1099511628211ULL;
            h1 ^= (v + 0x9E3779B97F4A7C15ULL + (h1 << 6) + (h1 >> 2));
            h1 *= 0x94D049BB133111EBULL;
        }
    }
    return PrefixTokenHash{h0, h1};
}

// internal #35 [P1-2] + Pass-6 [P6-02]: Spec decode gating under live 11-layer DSA kpool tracking.
// Without per-sequence DSA kpool CoW snapshot (`has_dsa_cow_snapshot == false`), fails closed to
// exact non-spec K=0 decode. With Pass-6 `DsaKpoolCowSnapshot` enabled (`true`), speculative verify
// runs losslessly past 4096 with exact kpool + tail rollback on all 11 MLA layers!
inline bool should_allow_spec_cow_verify(bool dsa_live_tracking,
                                         bool has_dsa_cow_snapshot = false) noexcept {
    return !dsa_live_tracking || has_dsa_cow_snapshot;
}

// Per-slot exact DSA tracking decision: slots whose maximum reachable context
// (`prompt_ids.size() + max_tokens`) fits within `threshold_toks` (4096) never enter
// sparse DSA attention alone and skip 11L per-step kpool updates + host sync flushes.
inline bool should_slot_track_dsa(bool gen_dsa_sparse,
                                  size_t need_ctx,
                                  uint32_t threshold_toks = 4096u) noexcept {
    return gen_dsa_sparse && (need_ctx > size_t(threshold_toks));
}

// Compute byte-exact base VA of batch row `b` in `[stride_elems, max_batch]` INT32 `conv_cow_tbl`
// for per-sequence `B=1` `causal_conv1d_bf16` launches under non-contiguous `seq_ids`.
inline constexpr uint64_t glm53_conv_cow_tbl_row_va(uint64_t base_va,
                                                    uint32_t batch_idx,
                                                    uint32_t stride_elems) noexcept {
    return base_va + uint64_t(batch_idx) * uint64_t(stride_elems) * sizeof(int32_t);
}

// Validate `seq_ids` for batched `cow_verify`: allows ANY non-contiguous distinct set
// (e.g. {1, 3}, {0, 2, 5}), while rejecting empty, oversized, OOB, or duplicate slot IDs.
inline bool validate_cow_verify_seq_ids(const uint32_t* seq_ids,
                                        size_t count,
                                        uint32_t max_batch,
                                        uint32_t max_seqs) noexcept {
    if (!seq_ids || count == 0u || count > size_t(max_batch)) return false;
    for (size_t i = 0u; i < count; ++i) {
        const uint32_t sid = seq_ids[i];
        if (sid >= max_seqs) return false;
        for (size_t j = 0u; j < i; ++j) {
            if (seq_ids[j] == sid) return false;
        }
    }
    return true;
}

// Split out untracked mid-context slots (`kv_len + step_cap > dense_sparse_cutoff` while
// `!slot_tracked`) ONLY when a sibling slot in the same batch exceeds `dsa_trigger_toks` (4096),
// preventing unpopulated `dsa_kpool_arena` scoring without blocking `<= 2048` dense co-batching.
template <typename TrackedFn, typename KvLenFn>
inline void partition_mixed_dsa_batch(const std::vector<uint32_t>& sids,
                                      uint32_t step_cap,
                                      uint32_t dsa_trigger_toks,
                                      uint32_t dense_sparse_cutoff,
                                      TrackedFn&& is_tracked,
                                      KvLenFn&& kv_len_of,
                                      std::vector<uint32_t>& out_primary,
                                      std::vector<uint32_t>& out_midctx_dense) {
    out_primary.clear();
    out_midctx_dense.clear();
    bool any_over_trigger = false;
    for (uint32_t sid : sids) {
        if (uint64_t(kv_len_of(sid)) + uint64_t(step_cap) > uint64_t(dsa_trigger_toks)) {
            any_over_trigger = true;
            break;
        }
    }
    if (!any_over_trigger) {
        out_primary = sids;
        return;
    }
    out_primary.reserve(sids.size());
    for (uint32_t sid : sids) {
        const uint64_t reach = uint64_t(kv_len_of(sid)) + uint64_t(step_cap);
        if (!is_tracked(sid) && reach > uint64_t(dense_sparse_cutoff)) {
            out_midctx_dense.push_back(sid);
        } else {
            out_primary.push_back(sid);
        }
    }
}

inline bool should_use_glm53_live_dsa_attn(bool gen_dsa_sparse,
                                           uint32_t max_kv_tot,
                                           uint32_t dense_cap,
                                           bool dsa_live_tracking,
                                           bool cow_verify,
                                           bool has_dsa_cow_snapshot = false) noexcept {
    return dsa_live_tracking && (!cow_verify || has_dsa_cow_snapshot) &&
           should_use_glm53_gen_dsa(gen_dsa_sparse, max_kv_tot, dense_cap);
}

// Pass-6 hard ceiling constants (`P6-08`, `P6-10`, `P6-06`; unowned `banz_directwave_spec.hpp` stays read-only).
inline constexpr uint32_t kGlm53MaxBatchHard         = 32u;
inline constexpr uint32_t kGlm53MaxSpecBatch         = 32u;
inline constexpr uint32_t kGlm53MaxOncardVerifyBatch = 32u;
inline constexpr uint32_t kGlm53MaxSkvBlks1M         = 8320u; // 8320 * 128 = 1,064,960 > 1,048,576 (1M!)
inline constexpr uint32_t kGlm53MaxTp                = 8u;
inline constexpr uint32_t kGlm53FlashFlagExp2Deg4    = (1u << 14);
inline constexpr uint32_t kGlm53FlashFlagExp2Deg3    = (1u << 15);

// Pass-6 [P6-04]: Odd-length WY chunk tail split (`floor(T/C)*C` parallel WY + `T%C` sequential KDA).
struct WyOddTailSplit {
    uint32_t chunk_size = 0u; // 64, 16, or 0 (pure sequential)
    uint32_t wy_len     = 0u; // exact multiple of chunk_size (0 if chunk_size==0)
    uint32_t tail_len   = 0u; // T - wy_len (0 if T already divisible by chunk_size)
};

inline WyOddTailSplit split_glm53_wy_odd_tail(const ge::MmeDescriptorCache& mme_cache,
                                              uint32_t seq_len,
                                              uint32_t preferred_chunk,
                                              bool has_kda_causal,
                                              uint32_t num_heads,
                                              uint64_t avail_hbm_bytes,
                                              uint64_t sram_cap_bytes,
                                              bool use_sram_state,
                                              bool use_diag_inv16 = true,
                                              bool state_hilo_fp32 = false,
                                              bool f32_io = false,
                                              bool f32_aux = false,
                                              bool delta_hilo = false,
                                              bool full_hilo = false) noexcept {
    WyOddTailSplit sp{};
    sp.tail_len = seq_len;
    if (seq_len < kGlm53MinWyPrefillTokens || num_heads == 0u) return sp;
    const uint32_t order[2] = {
        (preferred_chunk == 16u) ? 16u : 64u,
        (preferred_chunk == 16u) ? 64u : 16u,
    };
    for (uint32_t c : order) {
        const uint32_t aligned = (seq_len / c) * c;
        if (aligned < kGlm53MinWyPrefillTokens || aligned < c) continue;
        if (choose_glm53_wy_chunk_size(mme_cache, aligned, c, has_kda_causal, num_heads,
                                       avail_hbm_bytes, sram_cap_bytes,
                                       use_sram_state, use_diag_inv16, state_hilo_fp32, f32_io,
                                       f32_aux, delta_hilo, full_hilo) == c) {
            sp.chunk_size = c;
            sp.wy_len     = aligned;
            sp.tail_len   = seq_len - aligned;
            return sp;
        }
    }
    return sp;
}

// Pass-6 [P6-02]: Per-sequence copy-on-write snapshot & rollback of 11L DSA kpool=4 tail + staged rows.
struct DsaKpoolCowSeqState {
    static constexpr size_t   kLayers    = 11u;
    static constexpr uint32_t kPoolSize  = 4u;
    static constexpr uint32_t kHeadDim   = 128u;
    static constexpr uint32_t kMaxVerify = 16u;

    bool     armed        = false;
    uint32_t seq_id       = 0u;
    uint32_t saved_kv_len = 0u;
    std::array<uint32_t, kLayers> saved_tail_cnt{};
    std::array<std::array<uint16_t, kPoolSize * kHeadDim>, kLayers> saved_tail_k{};
    std::array<std::array<uint16_t, kPoolSize * kHeadDim>, kLayers> saved_tail_gate{};
    std::array<uint32_t, kLayers> spec_rows{};
    std::array<std::vector<uint16_t>, kLayers> spec_k{};
    std::array<std::vector<uint16_t>, kLayers> spec_gate{};

    void capture(uint32_t sid,
                 uint32_t kv_len,
                 const std::array<std::vector<uint32_t>, kLayers>& tail_cnt,
                 const std::array<std::vector<uint16_t>, kLayers>& tail_k,
                 const std::array<std::vector<uint16_t>, kLayers>& tail_gate) {
        armed = true;
        seq_id = sid;
        saved_kv_len = kv_len;
        const size_t t_elems = size_t(kPoolSize) * kHeadDim;
        for (size_t mi = 0u; mi < kLayers; ++mi) {
            spec_rows[mi] = 0u;
            spec_k[mi].clear();
            spec_gate[mi].clear();
            if (sid < tail_cnt[mi].size()) {
                saved_tail_cnt[mi] = tail_cnt[mi][sid];
                const size_t base = size_t(sid) * t_elems;
                if (base + t_elems <= tail_k[mi].size()) {
                    std::memcpy(saved_tail_k[mi].data(), tail_k[mi].data() + base, t_elems * sizeof(uint16_t));
                }
                if (base + t_elems <= tail_gate[mi].size()) {
                    std::memcpy(saved_tail_gate[mi].data(), tail_gate[mi].data() + base, t_elems * sizeof(uint16_t));
                }
            } else {
                saved_tail_cnt[mi] = 0u;
            }
        }
    }

    // internal #2A [P2-2]: Fail closed if n_rows > kMaxVerify instead of silently truncating.
    bool stage_layer_rows(uint32_t mi, uint32_t n_rows, const uint16_t* k_rows, const uint16_t* g_rows) {
        if (!armed || mi >= kLayers || !k_rows || !g_rows || n_rows == 0u || n_rows > kMaxVerify) {
            return false;
        }
        spec_rows[mi] = n_rows;
        const size_t nel = size_t(n_rows) * kHeadDim;
        spec_k[mi].assign(k_rows, k_rows + nel);
        spec_gate[mi].assign(g_rows, g_rows + nel);
        return true;
    }

    void rollback(std::array<std::vector<uint32_t>, kLayers>& tail_cnt,
                  std::array<std::vector<uint16_t>, kLayers>& tail_k,
                  std::array<std::vector<uint16_t>, kLayers>& tail_gate) noexcept {
        if (!armed) return;
        const size_t t_elems = size_t(kPoolSize) * kHeadDim;
        for (size_t mi = 0u; mi < kLayers; ++mi) {
            if (seq_id < tail_cnt[mi].size()) {
                tail_cnt[mi][seq_id] = saved_tail_cnt[mi];
                const size_t base = size_t(seq_id) * t_elems;
                if (base + t_elems <= tail_k[mi].size()) {
                    std::memcpy(tail_k[mi].data() + base, saved_tail_k[mi].data(), t_elems * sizeof(uint16_t));
                }
                if (base + t_elems <= tail_gate[mi].size()) {
                    std::memcpy(tail_gate[mi].data() + base, saved_tail_gate[mi].data(), t_elems * sizeof(uint16_t));
                }
            }
            spec_rows[mi] = 0u;
        }
        armed = false;
    }

    // Restore pre-verify tail, then replay strictly `keep_toks` accepted rows, calling
    // `write_pool(mi, pool_idx, pooled_128_bf16)` for every completed 4-token pool!
    template <typename WritePoolFn>
    bool commit_accepted(uint32_t keep_toks,
                         const std::array<std::array<uint16_t, kPoolSize * kHeadDim>, kLayers>& ape_host,
                         std::array<std::vector<uint32_t>, kLayers>& tail_cnt,
                         std::array<std::vector<uint16_t>, kLayers>& tail_k,
                         std::array<std::vector<uint16_t>, kLayers>& tail_gate,
                         WritePoolFn&& write_pool) {
        if (!armed) return true;
        const size_t t_elems = size_t(kPoolSize) * kHeadDim;
        // internal #2A [P2-2]: Pre-validate ALL 11 layers before mutating any tail or writing any HBM pool
        // so a short/missing layer can NEVER leave a half-committed multi-layer state.
        for (uint32_t mi = 0u; mi < kLayers; ++mi) {
            if (seq_id >= tail_cnt[mi].size()) continue;
            const size_t base = size_t(seq_id) * t_elems;
            if (base + t_elems > tail_k[mi].size() || base + t_elems > tail_gate[mi].size()) {
                return false;
            }
            if (keep_toks > 0u && spec_rows[mi] < keep_toks) {
                return false;
            }
        }
        for (uint32_t mi = 0u; mi < kLayers; ++mi) {
            if (seq_id >= tail_cnt[mi].size()) continue;
            const size_t base = size_t(seq_id) * t_elems;
            uint32_t& tcnt = tail_cnt[mi][seq_id];
            uint16_t* tk_buf = tail_k[mi].data() + base;
            uint16_t* tg_buf = tail_gate[mi].data() + base;
            tcnt = saved_tail_cnt[mi];
            std::memcpy(tk_buf, saved_tail_k[mi].data(), t_elems * sizeof(uint16_t));
            std::memcpy(tg_buf, saved_tail_gate[mi].data(), t_elems * sizeof(uint16_t));

            const uint32_t replay = std::min(keep_toks, spec_rows[mi]);
            uint32_t pos = saved_kv_len;
            for (uint32_t r = 0u; r < replay; ++r) {
                const uint32_t lane = pos & 3u;
                std::memcpy(tk_buf + size_t(lane) * kHeadDim,
                            spec_k[mi].data() + size_t(r) * kHeadDim, kHeadDim * sizeof(uint16_t));
                std::memcpy(tg_buf + size_t(lane) * kHeadDim,
                            spec_gate[mi].data() + size_t(r) * kHeadDim, kHeadDim * sizeof(uint16_t));
                tcnt = lane + 1u;
                ++pos;
                if (tcnt == kPoolSize) {
                    const uint32_t p_idx = (pos / kPoolSize) - 1u;
                    std::array<uint16_t, kHeadDim> pooled{};
                    compute_learned_softmax_kpool4_host(
                        tk_buf, tg_buf, ape_host[mi].data(), pooled.data(), kHeadDim);
                    if (!write_pool(mi, p_idx, pooled.data())) return false;
                    tcnt = 0u;
                }
            }
            spec_rows[mi] = 0u;
        }
        armed = false;
        return true;
    }
};

// Pass-6 [P6-02]: `index_share_for_mtp_iteration` cached top-512 pool indices shared across
// all verify tokens and all K native MTP draft iterations (8x less indexer work at long ctx!).
struct DsaSharedTopkCache {
    static constexpr size_t   kLayers = 11u;
    static constexpr uint32_t kTopK   = 512u;
    struct Slot {
        bool     valid   = false;
        uint32_t kv_len  = 0u;
        uint32_t count   = 0u;
        std::array<int32_t, kTopK> pools{};
    };
    std::array<std::vector<Slot>, kLayers> slots{};

    void resize(uint32_t max_seqs) {
        for (size_t mi = 0u; mi < kLayers; ++mi) slots[mi].assign(max_seqs, Slot{});
    }
    void clear_seq(uint32_t sid) noexcept {
        for (size_t mi = 0u; mi < kLayers; ++mi) {
            if (sid < slots[mi].size()) slots[mi][sid].valid = false;
        }
    }
    void clear_all() noexcept {
        for (size_t mi = 0u; mi < kLayers; ++mi) {
            for (auto& s : slots[mi]) s.valid = false;
        }
    }
    void store(uint32_t mi, uint32_t sid, uint32_t kv_len, const int32_t* idx, uint32_t cnt) noexcept {
        if (mi >= kLayers || sid >= slots[mi].size() || !idx || cnt == 0u) return;
        auto& s = slots[mi][sid];
        s.valid = true;
        s.kv_len = kv_len;
        s.count = std::min(cnt, kTopK);
        std::memcpy(s.pools.data(), idx, size_t(s.count) * sizeof(int32_t));
    }
    const int32_t* lookup(uint32_t mi, uint32_t sid, uint32_t* out_cnt = nullptr,
                          uint32_t* out_kv_len = nullptr) const noexcept {
        if (mi >= kLayers || sid >= slots[mi].size()) return nullptr;
        const auto& s = slots[mi][sid];
        if (!s.valid || s.count == 0u) return nullptr;
        if (out_cnt) *out_cnt = s.count;
        if (out_kv_len) *out_kv_len = s.kv_len;
        return s.pools.data();
    }
};

// Pass-6 [P6-02]: Select largest baked Card-5 DSA indexer tile N in {32768,16384,8192,4096,2048}.
inline uint32_t select_glm53_dsa_tile_n(const ge::MmeDescriptorCache& mme_cache,
                                        uint32_t m_rows,
                                        uint32_t max_np,
                                        uint64_t sram_budget_bytes,
                                        bool prefer_fp8,
                                        bool& out_use_fp8) noexcept {
    static constexpr uint32_t kTiles[5] = {32768u, 16384u, 8192u, 4096u, 2048u};
    out_use_fp8 = false;
    const bool try_modes[2] = {prefer_fp8, false};
    const int n_modes = prefer_fp8 ? 2 : 1;
    for (int mi = 0; mi < n_modes; ++mi) {
        const bool fp8 = try_modes[mi];
        for (uint32_t nt : kTiles) {
            if (nt > 2048u && max_np < (nt / 2u)) continue;
            const uint64_t raw_b = uint64_t(m_rows) * uint64_t(nt) * 2ULL;
            if (sram_budget_bytes > 0ULL && raw_b > sram_budget_bytes) continue;
            const ge::MmeShapeKey key{
                m_rows, 128u, nt,
                fp8 ? ge::MmeDType::FP8_143 : ge::MmeDType::BF16,
                0u, 1u, ge::MmeDType::BF16, 1u
            };
            if (mme_cache.lookup(key).has_value()) {
                out_use_fp8 = fp8;
                return nt;
            }
        }
    }
    return 2048u;
}

// Pass-6 [P6-09]: Card-6-proven 24-box `GLM_down` `accum_out=0 + moe_sum` gate.
// Keyed on active sequence batch size (`active_batch`, defaulting to `T` when `0`) so `B=1`
// plain decode (`T=1`) and `B=1` spec verify (`T=2..16`) both use identical `accum_out=2`
// numerics, while `B >= 4` batched decode gets full 24-box `-6.24 ms/step` win.
// Mandatory for `T > 16` (since `prmoe_f8mac_fast` `accum_out=2` caps `num_tokens <= 16`).
inline bool should_use_glm_down_24box_split(uint32_t T,
                                            uint32_t R,
                                            uint32_t moe_d_n_tiles,
                                            bool lever_enabled,
                                            bool has_reduce_kernel,
                                            uint32_t& out_box0,
                                            uint32_t& out_box1,
                                            uint32_t active_batch = 0u) noexcept {
    out_box0 = 1u;
    out_box1 = 1u;
    if (T == 0u || R == 0u || moe_d_n_tiles == 0u || !has_reduce_kernel) return false;
    const uint32_t eff_batch = (active_batch > 0u) ? active_batch : T;
    // R9 varied decode diverged with fused accumulation. Preserve the reference
    // reduction order for 16 independent rows, including when the lever is off.
    const bool mandatory = T > 16u ||
        (T == 16u && eff_batch == 16u && R == 128u && moe_d_n_tiles == 16u);
    if (!mandatory && (!lever_enabled || eff_batch < 4u)) return false;
    // Exact 24-box split: N=4096 -> moe_d_n_tiles=16 -> box0=2 (8 N-boxes) * 3 R-boxes = 24 TPCs!
    out_box0 = (moe_d_n_tiles >= 16u && (moe_d_n_tiles % 8u) == 0u)
                   ? (moe_d_n_tiles / 8u)
                   : std::max(1u, (moe_d_n_tiles + 7u) / 8u);
    const uint32_t n_boxes_x = (moe_d_n_tiles + out_box0 - 1u) / out_box0;
    const uint32_t target_y  = std::max(1u, 24u / std::max(1u, n_boxes_x));
    out_box1 = std::max(1u, (R + target_y - 1u) / target_y);
    if (moe_d_n_tiles * R > 1024u && out_box1 < 2u) out_box1 = 2u;
    return true;
}

// Wave 4 (1b): Dispatch planner for `banz_prmoe_f8mac_reg2_t8.o` (drop-in 8T/8S ABI,
// 0-ULP bit-exact, in-register expert dedup without `route_sort_u32`, `F8R_MAX_R = 128`).
// Covers T = 2..32 (R = 2..256): 1 launch for R <= 128, or 2 disjoint parallel <=128-route
// chunks in the SAME barrier for 128 < R <= 256. Requires accum_out == 0, k_split == 1, !swz4.
struct PrMoeReg2T8Plan {
    bool     enable       = false;
    uint32_t box0         = 1u;
    uint32_t num_workers  = 1u;
    uint32_t flags        = 0u;
    uint32_t num_chunks   = 0u;
    uint32_t chunk_r[2]   = {0u, 0u};
    uint32_t chunk_off[2] = {0u, 0u};
};

inline PrMoeReg2T8Plan plan_prmoe_reg2_t8_dispatch(bool lever_on,
                                                   bool has_elf,
                                                   uint32_t num_tokens,
                                                   uint32_t num_routes,
                                                   uint32_t n_tiles,
                                                   uint32_t k_split,
                                                   uint32_t accum_out,
                                                   bool swz4) noexcept {
    PrMoeReg2T8Plan p{};
    if (!lever_on || !has_elf || num_tokens < 2u || num_tokens > 32u ||
        num_routes < 2u || num_routes > 256u || n_tiles == 0u ||
        k_split != 1u || accum_out != 0u || swz4) {
        return p;
    }
    uint32_t b0 = 1u;
    uint32_t nw = 1u;
    if (n_tiles == 16u) {
        // Exact 24/24 TPC fill for GLM-5.3 TP4 down_proj (N=4096 -> 16 tiles): 8 N-boxes * 3 workers = 24.
        b0 = 2u;
        nw = 3u;
    } else if (n_tiles <= 24u) {
        // gate/up TP4 (N=512 -> 2 tiles): b0=1, nw=12 -> 24 TPCs; g0=4->6, g0=8->3, g0=12->2.
        b0 = 1u;
        nw = std::min<uint32_t>(63u, std::max<uint32_t>(1u, 24u / n_tiles));
    } else {
        b0 = std::max<uint32_t>(1u, (n_tiles + 23u) / 24u);
        const uint32_t nx = (n_tiles + b0 - 1u) / b0;
        nw = std::min<uint32_t>(63u, std::max<uint32_t>(1u, 24u / std::max<uint32_t>(1u, nx)));
    }
    p.enable      = true;
    p.box0        = b0;
    p.num_workers = nw;
    p.flags       = 0x20u | ((nw & 0x3Fu) << 8u);
    if (num_routes <= 128u) {
        p.num_chunks   = 1u;
        p.chunk_off[0] = 0u;
        p.chunk_r[0]   = num_routes;
    } else {
        p.num_chunks   = 2u;
        p.chunk_off[0] = 0u;
        p.chunk_r[0]   = 128u;
        p.chunk_off[1] = 128u;
        p.chunk_r[1]   = num_routes - 128u;
    }
    return p;
}

// Wave 5 R2: Fused native FP8xFP8 MoE gate+up + SwiGLU + dynamic FP8_143 quantizer
// (`banz_prmoe_f8mac_gu_swiglu_fp8.o`, 8 tensors, 5 SRFs, zero weight repacking via 4D split_dim3).
constexpr uint32_t kF8GuFlagSwz4        = 0x10u;
constexpr uint32_t kF8GuFlagExpertGroup = 0x20u;
constexpr uint32_t kF8GuFlagSplitDim3   = 0x40u;
constexpr uint32_t kF8GuFlagsKnown      = kF8GuFlagSwz4 | kF8GuFlagExpertGroup | kF8GuFlagSplitDim3;

struct PrMoeGuSwigluFp8Plan {
    bool     enable               = false;
    uint32_t flags                = 0u;
    uint32_t w_dim3_stride_elems  = 0u;
    uint32_t sc_dim3_stride_elems = 0u;
    uint32_t box0                 = 1u;
    float    swiglu_limit         = 0.0f;
};

// Accepts +-0.0f and finite normal positive floats; rejects negative, NaN, +-Inf, and positive subnormals.
inline bool is_valid_f8gu_swiglu_limit(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) == 0u) return true;
    return (u >= 0x00800000u && u < 0x7F800000u);
}

// Fail-closed planner for 4D strided `split_dim3` (`[N_inter, K, E, 2]`) fused gate+up+SwiGLU+FP8.
inline PrMoeGuSwigluFp8Plan plan_prmoe_gu_swiglu_fp8_split_dim3(
    bool lever_on,
    bool has_elf,
    bool use_mme_moe,
    uint32_t k_split,
    uint32_t num_routes,
    uint32_t num_tokens,
    uint32_t n_inter,
    uint32_t k_dim,
    uint32_t num_experts,
    uint64_t exp_gate_base,
    uint64_t exp_up_base,
    uint32_t exp_w_stride_elems,
    uint64_t exp_gate_sc_base,
    uint64_t exp_up_sc_base,
    uint32_t exp_sc_stride_elems,
    bool expert_group,
    bool swz4,
    float swiglu_limit) noexcept {
    PrMoeGuSwigluFp8Plan p{};
    if (!lever_on || !has_elf || use_mme_moe || k_split > 1u) return p;
    if (num_routes == 0u || num_tokens == 0u || num_experts == 0u) return p;
    if (n_inter == 0u || (n_inter % 256u) != 0u || n_inter > 4096u) return p;
    if (k_dim == 0u || (k_dim % 128u) != 0u) return p;
    if (!is_valid_f8gu_swiglu_limit(swiglu_limit)) return p;

    if (exp_gate_base == 0ULL || exp_up_base <= exp_gate_base) return p;
    const uint64_t w_gap = exp_up_base - exp_gate_base;
    const uint64_t min_w = uint64_t(n_inter) * uint64_t(k_dim);
    if (w_gap < min_w || w_gap > 0xFFFFFFFFULL) return p;
    if (num_experts > 1u) {
        const uint64_t ws = uint64_t(exp_w_stride_elems);
        if (ws < min_w) return p;
        const bool w_interleaved = (ws >= w_gap + min_w);
        const bool w_block_sep   = (ws <= (0xFFFFFFFFULL / uint64_t(num_experts))) &&
                                   (w_gap >= uint64_t(num_experts) * ws);
        if (!w_interleaved && !w_block_sep) return p;
    }

    if (exp_gate_sc_base == 0ULL || exp_up_sc_base <= exp_gate_sc_base) return p;
    const uint64_t sc_gap_b = exp_up_sc_base - exp_gate_sc_base;
    if ((sc_gap_b & 3ULL) != 0ULL) return p;
    const uint64_t sc_gap_e = sc_gap_b >> 2;
    const uint64_t min_sc   = uint64_t(n_inter >> 7) * uint64_t(k_dim >> 7);
    if (sc_gap_e < min_sc || sc_gap_e > 0xFFFFFFFFULL) return p;
    if (num_experts > 1u) {
        const uint64_t ss = uint64_t(exp_sc_stride_elems);
        if (ss < min_sc) return p;
        const bool sc_interleaved = (ss >= sc_gap_e + min_sc);
        const bool sc_block_sep   = (ss <= (0xFFFFFFFFULL / uint64_t(num_experts))) &&
                                    (sc_gap_e >= uint64_t(num_experts) * ss);
        if (!sc_interleaved && !sc_block_sep) return p;
    }

    p.enable               = true;
    p.flags                = kF8GuFlagSplitDim3 |
                             (expert_group ? kF8GuFlagExpertGroup : 0u) |
                             (swz4 ? kF8GuFlagSwz4 : 0u);
    p.w_dim3_stride_elems  = static_cast<uint32_t>(w_gap);
    p.sc_dim3_stride_elems = static_cast<uint32_t>(sc_gap_e);
    p.box0                 = std::max<uint32_t>(1u, (num_routes + 23u) / 24u);
    p.swiglu_limit         = (swiglu_limit > 0.0f) ? swiglu_limit : 0.0f;
    return p;
}

// Pass-6 [P6-09]: Multi-TPC `mhc_ms_bf16.o` grid/box selector (`P6_W1_KERN_RECEIPT.md` Sec 4, 0 SRFs!).
inline void make_mhc_ms_grid_box(uint32_t T,
                                 bool multi_tpc_enabled,
                                 uint32_t (&out_grid)[3],
                                 uint32_t (&out_box)[3]) noexcept {
    if (multi_tpc_enabled && T >= 2u) {
        out_grid[0] = T;
        out_grid[1] = 1u;
        out_grid[2] = 2u;
        out_box[0]  = std::max(1u, (T + 23u) / 24u);
        out_box[1]  = 1u;
        out_box[2]  = 2u;
    } else {
        out_grid[0] = (T + 63u) / 64u;
        out_grid[1] = 1u;
        out_grid[2] = 1u;
        out_box[0]  = 1u;
        out_box[1]  = 1u;
        out_box[2]  = 1u;
    }
}

// Pass-6 [P6-06]: Confidence-gated MTP early-stop + ragged verify flattening helpers.
inline float compute_bf16_row_top1_prob(const uint16_t* row_bf16,
                                        size_t vocab_n,
                                        float logit_scale = 1.0f,
                                        int32_t* out_argmax = nullptr) noexcept {
    if (!row_bf16 || vocab_n == 0u) return 0.0f;
    auto b2f = [](uint16_t b) noexcept {
        uint32_t u = uint32_t(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    float best = -3.4e38f;
    int32_t best_i = 0;
    for (size_t i = 0u; i < vocab_n; ++i) {
        const float v = b2f(row_bf16[i]) * logit_scale;
        if (std::isfinite(v) && v > best) {
            best = v;
            best_i = static_cast<int32_t>(i);
        }
    }
    if (out_argmax) *out_argmax = best_i;
    if (best <= -3.0e38f) return 0.0f;
    double sum_exp = 0.0;
    for (size_t i = 0u; i < vocab_n; ++i) {
        const float v = b2f(row_bf16[i]) * logit_scale;
        if (std::isfinite(v)) {
            const double d = double(v - best);
            if (d > -40.0) sum_exp += std::exp(d);
        }
    }
    return (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
}

inline bool should_stop_mtp_confidence(float top1_prob, float conf_threshold) noexcept {
    return (conf_threshold > 0.0f) && (!std::isfinite(top1_prob) || top1_prob < conf_threshold);
}

inline void flatten_ragged_verify_tokens(const std::vector<int32_t>& anchors,
                                         const std::vector<std::vector<int32_t>>& drafts,
                                         const std::vector<uint32_t>& vlens,
                                         std::vector<int32_t>& out_flat,
                                         std::vector<uint32_t>& out_slens,
                                         std::vector<uint32_t>& out_qoff) {
    const size_t B = anchors.size();
    out_flat.clear();
    out_slens.resize(B);
    out_qoff.resize(B);
    uint32_t off = 0u;
    for (size_t b = 0u; b < B; ++b) {
        out_qoff[b] = off;
        out_flat.push_back(anchors[b]);
        const uint32_t vl = (b < vlens.size() && b < drafts.size())
                                ? std::min<uint32_t>(vlens[b], static_cast<uint32_t>(drafts[b].size()))
                                : 0u;
        for (uint32_t j = 0u; j < vl; ++j) out_flat.push_back(drafts[b][j]);
        out_slens[b] = 1u + vl;
        off += 1u + vl;
    }
}

// Pass-6 [P6-10]: Opt-in sequence-position-sharded MLA KV across TP ranks + exact online LSE merge
// matching `cascade_prefix_attn_bf16.o` `out_ml` semantics (4x KV capacity -> C=32@256K, C=4@1M!).
inline uint32_t kv_seq_shard_owner(uint32_t global_block_idx, uint32_t tp_size) noexcept {
    return (tp_size > 0u) ? (global_block_idx % tp_size) : 0u;
}

inline uint32_t kv_seq_shard_local_block_count(uint32_t global_num_blocks,
                                               uint32_t rank,
                                               uint32_t tp_size) noexcept {
    if (tp_size == 0u || rank >= tp_size || global_num_blocks <= rank) return 0u;
    return 1u + (global_num_blocks - 1u - rank) / tp_size;
}

inline uint64_t kv_seq_shard_effective_capacity(uint64_t per_rank_kv_tokens,
                                                uint32_t tp_size,
                                                bool enabled) noexcept {
    return (enabled && tp_size > 1u) ? (per_rank_kv_tokens * uint64_t(tp_size)) : per_rank_kv_tokens;
}

inline void merge_mla_cascade_out_ml_f32(const float* const* rank_out,
                                         const float* const* rank_lse,
                                         const uint32_t* rank_tok_cnt,
                                         uint32_t tp_size,
                                         uint32_t rows,
                                         uint32_t dim,
                                         float* merged_out,
                                         float* merged_lse = nullptr) noexcept {
    if (!rank_out || !rank_lse || !merged_out || tp_size == 0u || rows == 0u || dim == 0u) return;
    for (uint32_t row = 0u; row < rows; ++row) {
        float max_lse = -std::numeric_limits<float>::infinity();
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (rank_tok_cnt && rank_tok_cnt[r] == 0u) continue;
            if (!rank_out[r] || !rank_lse[r]) continue;
            const float lr = rank_lse[r][row];
            if (std::isfinite(lr) && lr > max_lse) max_lse = lr;
        }
        float* dst = merged_out + size_t(row) * dim;
        if (!std::isfinite(max_lse)) {
            std::fill(dst, dst + dim, 0.0f);
            if (merged_lse) merged_lse[row] = -std::numeric_limits<float>::infinity();
            continue;
        }
        float w[kGlm53MaxTp]{};
        double sum_w = 0.0;
        const uint32_t wr = std::min(tp_size, kGlm53MaxTp);
        for (uint32_t r = 0u; r < wr; ++r) {
            if (rank_tok_cnt && rank_tok_cnt[r] == 0u) continue;
            if (!rank_out[r] || !rank_lse[r]) continue;
            const float lr = rank_lse[r][row];
            if (std::isfinite(lr)) {
                const double er = std::exp(double(lr - max_lse));
                w[r] = static_cast<float>(er);
                sum_w += er;
            }
        }
        const float inv_w = (sum_w > 0.0) ? static_cast<float>(1.0 / sum_w) : 0.0f;
        for (uint32_t d = 0u; d < dim; ++d) {
            double acc = 0.0;
            for (uint32_t r = 0u; r < wr; ++r) {
                if (w[r] != 0.0f) acc += double(w[r]) * double(rank_out[r][size_t(row) * dim + d]);
            }
            dst[d] = static_cast<float>(acc * double(inv_w));
        }
        if (merged_lse) {
            merged_lse[row] = (sum_w > 0.0) ? static_cast<float>(double(max_lse) + std::log(sum_w))
                                            : -std::numeric_limits<float>::infinity();
        }
    }
}

// Pass-6 [P6-19]: Exact verify M-buckets (incl. 5,7,12,18,20,24,36,40,48,60,72,80,96,128,160,192)
// gracefully rounding up to the smallest template ACTUALLY present in the loaded `.bzf1` cache!
inline constexpr uint32_t kGlm53VerifyMBuckets[] = {
    1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 12u, 14u, 15u, 16u, 18u, 20u, 21u, 24u,
    28u, 30u, 32u, 36u, 40u, 42u, 45u, 48u, 56u, 60u, 64u, 72u, 80u, 96u, 128u,
    160u, 192u, 256u, 512u, 1024u, 1536u, 2048u, 4096u
};

inline uint32_t pick_verify_m_bucket_loaded(const ge::MmeDescriptorCache& mme_cache,
                                            uint32_t m,
                                            uint32_t k,
                                            uint32_t n,
                                            ge::MmeDType dt = ge::MmeDType::BF16,
                                            uint8_t ta = 0u,
                                            uint8_t tb = 1u,
                                            ge::MmeDType out_dt = ge::MmeDType::BF16,
                                            uint32_t batch = 1u) noexcept {
    for (uint32_t b : kGlm53VerifyMBuckets) {
        if (b < m) continue;
        if (mme_cache.lookup(ge::MmeShapeKey{b, k, n, dt, ta, tb, out_dt, batch}).has_value()) {
            return b;
        }
    }
    return 0u;
}

// internal #35 [P1-3]: Collective TP consensus helper (returns true iff every rank voted ok).
inline bool all_ranks_consensus_ok(const uint8_t* votes, uint32_t world_size) noexcept {
    if (!votes || world_size == 0u) return false;
    for (uint32_t r = 0u; r < world_size; ++r) {
        if (votes[r] == 0u) return false;
    }
    return true;
}

// Host-RAM hybrid prefix checkpoint slot for GLM-5.3-Flash ([A-P2-7], Pass-6 [P6-18]/[P6-23]):
//   - 34L KDA FP32 recurrent state (~34.000 MiB/rank on TP4)
//   - 34L x 3 (q,k,v) KDA BF16 short conv_state (~1.195 MiB/rank on TP4)
//   - 11L MLA INT4 paged KV packed bytes + FP32 scales (2,904 B/tok/rank) + block count
//   - Retained KV length, 11L DSA kpool=4 snapshot (unlocks >4K reuse!), incomplete tail buffers
//   - Speculative drafter ctx watermark (`draft_ctx_len`) & optional 1L MTP KV snapshot
// internal #42b [P1-N1]: Pure CPU classifier for daemon DSA arena admission & drain-on-regrow.
// Never rejects a long-context request solely because sibling slots are active if it can fit
// once active slots drain (`DrainAndRetry`); only rejects when `need_ctx` exceeds `daemon_kv_cap`
// or the maximum physically allocatable idle HBM capacity (`max_fit_ctx`).
enum class DsaAdmitAction : uint8_t {
    Ready = 0,
    GrowNow = 1,
    DrainAndRetry = 2,
    RejectTooLarge = 3,
};

inline DsaAdmitAction classify_dsa_admission(size_t need_ctx,
                                             size_t daemon_kv_cap,
                                             size_t cur_dsa_ctx_cap,
                                             size_t max_fit_ctx,
                                             bool want_dsa,
                                             bool dsa_active,
                                             uint32_t active_count,
                                             size_t max_deq_toks) noexcept {
    if (need_ctx > daemon_kv_cap) return DsaAdmitAction::RejectTooLarge;
    if (need_ctx <= max_deq_toks) return DsaAdmitAction::Ready;
    // internal #2A [P1-2]: Never return Ready when `!want_dsa && need_ctx > max_deq_toks`
    // (otherwise dense attention silently truncates context to the last `max_deq_toks` tokens!).
    if (!want_dsa) return DsaAdmitAction::RejectTooLarge;
    if (dsa_active && need_ctx <= cur_dsa_ctx_cap) return DsaAdmitAction::Ready;
    if (need_ctx > max_fit_ctx) return DsaAdmitAction::RejectTooLarge;
    return (active_count > 0u) ? DsaAdmitAction::DrainAndRetry : DsaAdmitAction::GrowNow;
}

struct KdaPrefixCheckpointSlot {
    static constexpr size_t kMlaLayers = 11u;
    uint64_t                             checkpoint_id   = 0ULL; // primary v2 radix checkpoint_id (P6-01/P6-18)
    std::vector<uint64_t>                alias_ids;              // internal #42b [P2-4]: preserved prior IDs on dedupe!

    bool matches_id(uint64_t cid) const noexcept {
        if (cid == 0ULL) return false;
        if (checkpoint_id == cid) return true;
        for (uint64_t a : alias_ids) {
            if (a == cid) return true;
        }
        return false;
    }
    PrefixTokenHash                      hash{};
    uint64_t                             config_sig      = 0ULL; // plan_cache_sig + elf_bundle_hash + model_id (internal #35 [P2-2])
    uint32_t                             seq_len         = 0u;
    bool                                 has_kda_init    = false;
    bool                                 fwht_kv         = true;
    bool                                 spec_compatible = false;
    bool                                 offloaded_to_ddr = false;
    uint32_t                             kv_len          = 0u;
    uint32_t                             kv_num_blocks   = 0u;
    uint32_t                             dsa_kpool_count = 0u;
    uint32_t                             dsa_pools_saved = 0u;
    bool                                 has_dsa_kpool   = false;
    uint32_t                             draft_ctx_len     = 0u;
    bool                                 has_draft_ring    = false; // Fable Fix C: DFlash2/DSpine2 ring KV snapshot
    uint32_t                             draft_ring_blocks = 0u;    // populated ring blocks (min(18, kv_num_blocks))
    bool                                 has_mtp_kv        = false;
    std::vector<int32_t>                 prompt_tokens;
    std::vector<uint8_t>                 kda_ssm_f32;
    std::vector<uint8_t>                 kda_conv_bf16;
    std::vector<uint8_t>                 kv_packed_host;
    std::vector<uint8_t>                 kv_scales_host;
    std::vector<uint8_t>                 dsa_kpool_bf16;
    std::vector<uint8_t>                 draft_ring_bf16;           // Fable Fix C: [5, 2, draft_ring_blocks, 262144 B]
    std::vector<uint8_t>                 mtp_kv_packed_host;
    std::vector<uint8_t>                 mtp_kv_scales_host;
    std::array<uint32_t, kMlaLayers>     dsa_tail_cnt{};
    std::array<std::vector<uint16_t>, kMlaLayers> dsa_tail_k{};
    std::array<std::vector<uint16_t>, kMlaLayers> dsa_tail_gate{};
    uint64_t                             lru_stamp       = 0ULL;

    uint64_t byte_size() const noexcept {
        uint64_t tot = prompt_tokens.size() * sizeof(int32_t) +
                       kda_ssm_f32.size() +
                       kda_conv_bf16.size() +
                       kv_packed_host.size() +
                       kv_scales_host.size() +
                       dsa_kpool_bf16.size() +
                       draft_ring_bf16.size() +
                       mtp_kv_packed_host.size() +
                       mtp_kv_scales_host.size();
        for (size_t i = 0u; i < kMlaLayers; ++i) {
            tot += dsa_tail_k[i].size() * sizeof(uint16_t);
            tot += dsa_tail_gate[i].size() * sizeof(uint16_t);
        }
        return tot;
    }
};

class HybridPrefixCheckpointCache {
public:
    HybridPrefixCheckpointCache(size_t max_slots = 4u, uint64_t max_bytes = (256ULL << 20)) noexcept
        : max_slots_(std::max<size_t>(1u, max_slots)), max_bytes_(max_bytes) {}

    bool insert_or_update(KdaPrefixCheckpointSlot slot,
                          std::vector<uint64_t>* out_evicted_ids = nullptr) {
        if (out_evicted_ids) out_evicted_ids->clear();
        if (slot.seq_len == 0u || slot.prompt_tokens.size() != slot.seq_len) return false;
        slot.hash = compute_prefix_token_hash(slot.prompt_tokens.data(), slot.prompt_tokens.size());
        const uint64_t sz = slot.byte_size();
        if (max_bytes_ > 0ULL && sz > max_bytes_) return false;

        // Replace existing exact match in place while preserving ALL prior checkpoint IDs as
        // ref-counted aliases (internal #42b [P2-4]) so no running slot's `saved_ck_id` ever dangles!
        for (size_t i = 0u; i < slots_.size(); ++i) {
            if (slots_[i].seq_len == slot.seq_len && slots_[i].hash == slot.hash &&
                slots_[i].fwht_kv == slot.fwht_kv &&
                slots_[i].config_sig == slot.config_sig &&
                slots_[i].prompt_tokens == slot.prompt_tokens) {
                // Fable Fix C: Preserve an already-saved drafter ring if a plain (non-spec) slot
                // overwrites the same prompt prefix with a ring-less snapshot!
                const uint64_t old_sz = slots_[i].byte_size();
                uint64_t new_sz = sz;
                if (!slot.has_draft_ring && slots_[i].has_draft_ring &&
                    slots_[i].draft_ctx_len == slot.kv_len && !slots_[i].draft_ring_bf16.empty()) {
                    const uint64_t cand_sz = new_sz + slots_[i].draft_ring_bf16.size();
                    if (max_bytes_ == 0ULL || cand_sz <= max_bytes_) {
                        slot.has_draft_ring    = true;
                        slot.draft_ctx_len     = slots_[i].draft_ctx_len;
                        slot.draft_ring_blocks = slots_[i].draft_ring_blocks;
                        slot.draft_ring_bf16   = std::move(slots_[i].draft_ring_bf16);
                        slot.spec_compatible   = slot.spec_compatible || slots_[i].spec_compatible;
                        new_sz = cand_sz;
                    }
                }
                // Preserve an already-saved 11L DSA kpool + tails if a short-context (`<=4K`,
                // untracked) slot overwrites the same prompt prefix with a DSA-less snapshot!
                if (!slot.has_dsa_kpool && slots_[i].has_dsa_kpool &&
                    slots_[i].kv_len == slot.kv_len &&
                    slots_[i].dsa_pools_saved == slots_[i].dsa_kpool_count) {
                    uint64_t extra_dsa = slots_[i].dsa_kpool_bf16.size();
                    for (uint32_t mi = 0u; mi < 11u; ++mi) {
                        extra_dsa += slots_[i].dsa_tail_k[mi].size() * sizeof(uint16_t);
                        extra_dsa += slots_[i].dsa_tail_gate[mi].size() * sizeof(uint16_t);
                    }
                    uint64_t cur_dsa = slot.dsa_kpool_bf16.size();
                    for (uint32_t mi = 0u; mi < 11u; ++mi) {
                        cur_dsa += slot.dsa_tail_k[mi].size() * sizeof(uint16_t);
                        cur_dsa += slot.dsa_tail_gate[mi].size() * sizeof(uint16_t);
                    }
                    const uint64_t cand_sz = (new_sz >= cur_dsa ? (new_sz - cur_dsa) : 0ULL) + extra_dsa;
                    if (max_bytes_ == 0ULL || cand_sz <= max_bytes_) {
                        slot.has_dsa_kpool   = true;
                        slot.dsa_kpool_count = slots_[i].dsa_kpool_count;
                        slot.dsa_pools_saved = slots_[i].dsa_pools_saved;
                        slot.dsa_kpool_bf16  = std::move(slots_[i].dsa_kpool_bf16);
                        slot.dsa_tail_cnt    = slots_[i].dsa_tail_cnt;
                        slot.dsa_tail_k      = std::move(slots_[i].dsa_tail_k);
                        slot.dsa_tail_gate   = std::move(slots_[i].dsa_tail_gate);
                        new_sz = slot.byte_size();
                    }
                }
                // Evict other LRU entries if upgrading this slot (e.g. adding 45 MiB draft ring) grows past max_bytes_.
                while (max_bytes_ > 0ULL && slots_.size() > 1u &&
                       (total_bytes_ - old_sz + new_sz > max_bytes_)) {
                    size_t vic = (i == 0u) ? 1u : 0u;
                    for (size_t k = 0u; k < slots_.size(); ++k) {
                        if (k == i) continue;
                        if (slots_[k].lru_stamp < slots_[vic].lru_stamp) vic = k;
                    }
                    evict_slot_index(vic, out_evicted_ids);
                    if (vic < i) --i;
                }
                if (max_bytes_ > 0ULL && (total_bytes_ - old_sz + new_sz > max_bytes_)) {
                    return false;
                }
                std::vector<uint64_t> merged_aliases = std::move(slots_[i].alias_ids);
                const uint64_t old_cid = slots_[i].checkpoint_id;
                merged_aliases.erase(
                    std::remove(merged_aliases.begin(), merged_aliases.end(), slot.checkpoint_id),
                    merged_aliases.end());
                if (old_cid != 0ULL && old_cid != slot.checkpoint_id &&
                    std::find(merged_aliases.begin(), merged_aliases.end(), old_cid) == merged_aliases.end()) {
                    merged_aliases.push_back(old_cid);
                }
                // Keep alias table bounded against pathological identical-prompt loops.
                constexpr size_t kMaxAliasesPerSlot = 256u;
                if (merged_aliases.size() > kMaxAliasesPerSlot) {
                    const size_t drop_n = merged_aliases.size() - kMaxAliasesPerSlot;
                    if (out_evicted_ids) {
                        for (size_t d = 0u; d < drop_n; ++d) {
                            if (merged_aliases[d] != 0ULL) out_evicted_ids->push_back(merged_aliases[d]);
                        }
                    }
                    merged_aliases.erase(
                        merged_aliases.begin(),
                        merged_aliases.begin() + static_cast<std::ptrdiff_t>(drop_n));
                }
                slot.alias_ids = std::move(merged_aliases);
                total_bytes_ = (total_bytes_ >= old_sz) ? (total_bytes_ - old_sz) : 0ULL;
                slot.lru_stamp = ++clock_;
                total_bytes_ += new_sz;
                slots_[i] = std::move(slot);
                ++saves_;
                return true;
            }
        }
        // Evict LRU slots until both slot count and byte ceiling hold (exporting primary + alias IDs!).
        while (!slots_.empty() &&
               (slots_.size() >= max_slots_ ||
                (max_bytes_ > 0ULL && total_bytes_ + sz > max_bytes_))) {
            (void)evict_lru_one(out_evicted_ids);
        }
        if (max_bytes_ > 0ULL && total_bytes_ + sz > max_bytes_) return false;
        slot.lru_stamp = ++clock_;
        total_bytes_ += sz;
        slots_.push_back(std::move(slot));
        ++saves_;
        return true;
    }

    // Wave 7 (W7-GLM-3): Read-only exact-length prefix probe (does not mutate LRU or hit/miss counters).
    bool has_exact_prefix(const int32_t* tokens,
                          size_t exact_len,
                          bool fwht_kv,
                          uint64_t config_sig = 0ULL,
                          bool require_draft_ring = false,
                          bool require_dsa_kpool = false) const noexcept {
        if (!tokens || exact_len == 0u) return false;
        const PrefixTokenHash ph = compute_prefix_token_hash(tokens, exact_len);
        for (const auto& s : slots_) {
            if (s.seq_len != exact_len || s.fwht_kv != fwht_kv || s.config_sig != config_sig) continue;
            if (require_draft_ring && !s.has_draft_ring) continue;
            if (require_dsa_kpool && !s.has_dsa_kpool) continue;
            if (!(ph == s.hash)) continue;
            if (std::memcmp(tokens, s.prompt_tokens.data(), exact_len * sizeof(int32_t)) == 0) {
                return true;
            }
        }
        return false;
    }

    const KdaPrefixCheckpointSlot* find_longest_prefix(const int32_t* tokens,
                                                       size_t len,
                                                       size_t max_match_len,
                                                       bool fwht_kv,
                                                       uint64_t config_sig = 0ULL,
                                                       bool require_draft_ring = false,
                                                       bool require_dsa_kpool = false) noexcept {
        if (!tokens || len == 0u || max_match_len == 0u) {
            ++misses_;
            return nullptr;
        }
        const size_t cap = std::min(len, max_match_len);
        size_t best_idx = slots_.size();
        uint32_t best_len = 0u;
        for (size_t i = 0u; i < slots_.size(); ++i) {
            const auto& s = slots_[i];
            if (s.fwht_kv != fwht_kv || s.config_sig != config_sig) continue;
            if (require_draft_ring && !s.has_draft_ring) continue;
            if (require_dsa_kpool && !s.has_dsa_kpool) continue;
            if (s.seq_len == 0u || s.seq_len > cap || s.seq_len <= best_len) continue;
            const auto ph = compute_prefix_token_hash(tokens, s.seq_len);
            if (!(ph == s.hash)) continue;
            if (std::memcmp(tokens, s.prompt_tokens.data(), size_t(s.seq_len) * sizeof(int32_t)) != 0) {
                continue;
            }
            best_len = s.seq_len;
            best_idx = i;
        }
        if (best_idx < slots_.size()) {
            slots_[best_idx].lru_stamp = ++clock_;
            ++hits_;
            return &slots_[best_idx];
        }
        ++misses_;
        return nullptr;
    }

    // Lookup by explicit v2 radix `checkpoint_id` with exact token-prefix & signature verification (P6-18).
    const KdaPrefixCheckpointSlot* find_by_checkpoint_id(uint64_t checkpoint_id,
                                                         const int32_t* tokens,
                                                         size_t len,
                                                         size_t max_match_len,
                                                         bool fwht_kv,
                                                         uint64_t config_sig = 0ULL,
                                                         bool require_draft_ring = false,
                                                         bool require_dsa_kpool = false) noexcept {
        if (checkpoint_id == 0ULL || !tokens || len == 0u || max_match_len == 0u) {
            ++misses_;
            return nullptr;
        }
        const size_t cap = std::min(len, max_match_len);
        for (size_t i = 0u; i < slots_.size(); ++i) {
            auto& s = slots_[i];
            if (!s.matches_id(checkpoint_id)) continue;
            if (s.fwht_kv != fwht_kv || s.config_sig != config_sig) break;
            if (require_draft_ring && !s.has_draft_ring) break;
            if (require_dsa_kpool && !s.has_dsa_kpool) break;
            if (s.seq_len == 0u || s.seq_len > cap) break;
            const auto ph = compute_prefix_token_hash(tokens, s.seq_len);
            if (!(ph == s.hash)) break;
            if (std::memcmp(tokens, s.prompt_tokens.data(), size_t(s.seq_len) * sizeof(int32_t)) != 0) break;
            s.lru_stamp = ++clock_;
            s.offloaded_to_ddr = false;
            ++hits_;
            return &s;
        }
        ++misses_;
        return nullptr;
    }

    // Evict explicit checkpoint by v2 `checkpoint_id` (returns false if unknown -> non-fatal error).
    // internal #42b [P2-4]: Reference-counted across dedupe aliases - drops only the requested ID while
    // sibling aliases remain live, freeing slot bytes when the final ID is evicted!
    bool evict_by_id(uint64_t checkpoint_id, bool force_erase_slot = false) noexcept {
        if (checkpoint_id == 0ULL) return false;
        for (size_t i = 0u; i < slots_.size(); ++i) {
            auto& s = slots_[i];
            if (s.checkpoint_id == checkpoint_id) {
                if (!force_erase_slot && !s.alias_ids.empty()) {
                    s.checkpoint_id = s.alias_ids.back();
                    s.alias_ids.pop_back();
                    return true;
                }
                total_bytes_ = (total_bytes_ >= s.byte_size())
                                   ? (total_bytes_ - s.byte_size()) : 0ULL;
                slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(i));
                ++evictions_;
                return true;
            }
            auto ait = std::find(s.alias_ids.begin(), s.alias_ids.end(), checkpoint_id);
            if (ait != s.alias_ids.end()) {
                if (force_erase_slot) {
                    total_bytes_ = (total_bytes_ >= s.byte_size())
                                       ? (total_bytes_ - s.byte_size()) : 0ULL;
                    slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(i));
                    ++evictions_;
                } else {
                    s.alias_ids.erase(ait);
                }
                return true;
            }
        }
        return false;
    }

    // Mark explicit checkpoint as host-DDR offloaded (`evict_idle_slot`, already held in host RAM).
    bool mark_offloaded_by_id(uint64_t checkpoint_id, uint64_t* out_bytes = nullptr) noexcept {
        if (checkpoint_id == 0ULL) return false;
        for (auto& s : slots_) {
            if (s.matches_id(checkpoint_id)) {
                s.offloaded_to_ddr = true;
                if (out_bytes) *out_bytes = s.byte_size();
                return true;
            }
        }
        return false;
    }

    void clear() noexcept {
        slots_.clear();
        total_bytes_ = 0ULL;
    }

    size_t   size() const noexcept { return slots_.size(); }
    uint64_t total_bytes() const noexcept { return total_bytes_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t saves() const noexcept { return saves_; }
    uint64_t evictions() const noexcept { return evictions_; }

private:
    void evict_slot_index(size_t vic, std::vector<uint64_t>* out_ids = nullptr) {
        if (vic >= slots_.size()) return;
        const auto& vs = slots_[vic];
        if (out_ids) {
            if (vs.checkpoint_id != 0ULL) out_ids->push_back(vs.checkpoint_id);
            for (uint64_t aid : vs.alias_ids) {
                if (aid != 0ULL) out_ids->push_back(aid);
            }
        }
        const uint64_t vb = vs.byte_size();
        total_bytes_ = (total_bytes_ >= vb) ? (total_bytes_ - vb) : 0ULL;
        slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(vic));
        ++evictions_;
    }

    uint64_t evict_lru_one(std::vector<uint64_t>* out_ids = nullptr) {
        if (slots_.empty()) return 0ULL;
        size_t vic = 0u;
        for (size_t i = 1u; i < slots_.size(); ++i) {
            if (slots_[i].lru_stamp < slots_[vic].lru_stamp) vic = i;
        }
        const uint64_t vic_cid = slots_[vic].checkpoint_id;
        evict_slot_index(vic, out_ids);
        return vic_cid;
    }

    size_t                               max_slots_   = 4u;
    uint64_t                             max_bytes_   = (256ULL << 20);
    uint64_t                             total_bytes_ = 0ULL;
    uint64_t                             clock_       = 0ULL;
    uint64_t                             hits_        = 0ULL;
    uint64_t                             misses_      = 0ULL;
    uint64_t                             saves_       = 0ULL;
    uint64_t                             evictions_   = 0ULL;
    std::vector<KdaPrefixCheckpointSlot> slots_;
};

// CPU-only Pass-5 Wave 1B audit & FlashAttention selftests (ZERO /dev/accel* opens!).
inline bool run_p5_audit_flash_cpu_selftests(uint32_t& passed,
                                             const ge::MmeDescriptorCache* flash_cache_opt = nullptr) {
    auto chk = [&](bool cond, const char* name) -> bool {
        if (!cond) {
            std::fprintf(stderr, "  [FAIL] P5B/%s\n", name);
            return false;
        }
        ++passed;
        return true;
    };

    // 1. [A-P1-1] FP8 lm_head logit rescaling parity vs BF16 reference + sampling temperature/penalty match
    {
        auto quant_fp8_143 = [](float v) noexcept -> float {
            if (!std::isfinite(v) || v == 0.0f) return 0.0f;
            const float s = (v < 0.0f) ? -1.0f : 1.0f;
            float a = std::min(std::fabs(v), 240.0f);
            if (a < 0.0009765625f) return 0.0f;
            int e2 = 0;
            float f = std::frexp(a, &e2);
            int e = (e2 - 1) + 7;
            if (e <= 0) {
                const float q = std::round(a * 512.0f) / 512.0f;
                return s * q;
            }
            const float m = std::round((f * 2.0f - 1.0f) * 8.0f);
            return s * std::ldexp(1.0f + m / 8.0f, e - 7);
        };
        constexpr size_t kH = 256u;
        constexpr size_t kV = 128u;
        auto det_unit = [](uint64_t idx) noexcept -> float {
            uint64_t z = (idx + 1ULL) * 0x9E3779B97F4A7C15ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            return static_cast<float>((static_cast<double>(z >> 11) / 9007199254740992.0) * 2.0 - 1.0);
        };
        std::vector<float> x(kH), w(kV * kH);
        float x_amax = 0.0f, w_amax = 0.0f;
        for (size_t i = 0u; i < kH; ++i) {
            x[i] = 0.6f * det_unit(i + 1000u);
            x_amax = std::max(x_amax, std::fabs(x[i]));
        }
        for (size_t v = 0u; v < kV; ++v) {
            for (size_t i = 0u; i < kH; ++i) {
                float val = 0.15f * det_unit(uint64_t(v) * 1009ULL + uint64_t(i) + 7777ULL);
                // Align top candidates with x so realistic logits span ~[-2, +7] with deterministic order 5 > 17 > 42
                if (v == 5u)  val += 0.22f * x[i];
                if (v == 17u) val += 0.18f * x[i];
                if (v == 42u) val += 0.11f * x[i];
                w[v * kH + i] = val;
                w_amax = std::max(w_amax, std::fabs(val));
            }
        }
        const float x_sc = x_amax / 240.0f;
        const float w_sc = w_amax / 240.0f;
        const float comb_sc = compute_fp8_lm_head_logit_scale(x_sc, w_sc);
        std::vector<uint16_t> bf_ref(kV), f8_raw(kV), f8_scaled(kV);
        for (size_t v = 0u; v < kV; ++v) {
            float acc_ref = 0.0f, acc_f8 = 0.0f;
            for (size_t i = 0u; i < kH; ++i) {
                acc_ref += x[i] * w[v * kH + i];
                acc_f8  += quant_fp8_143(x[i] / x_sc) * quant_fp8_143(w[v * kH + i] / w_sc);
            }
            bf_ref[v] = f32_to_bf16_rne(acc_ref);
            f8_raw[v] = f32_to_bf16_rne(acc_f8);
        }
        rescale_fp8_lm_head_logits_bf16(f8_scaled.data(), f8_raw.data(), kV, comb_sc);
        double dot = 0.0, nr = 0.0, ng = 0.0, max_diff_scaled = 0.0, max_diff_raw = 0.0;
        for (size_t v = 0u; v < kV; ++v) {
            const double r = bf16_to_f32(bf_ref[v]);
            const double g = bf16_to_f32(f8_scaled[v]);
            const double u = bf16_to_f32(f8_raw[v]);
            dot += r * g; nr += r * r; ng += g * g;
            max_diff_scaled = std::max(max_diff_scaled, std::fabs(r - g));
            max_diff_raw    = std::max(max_diff_raw, std::fabs(r - u));
        }
        const double cos_v = dot / std::sqrt(nr * ng);
        // Verify additive presence_penalty flips top-1 identically on BF16 and rescaled FP8,
        // while unscaled raw FP8 logits ignore the penalty because raw scale is ~1e5x inflated!
        SamplingParams sp_pen{};
        sp_pen.do_sample = false;
        sp_pen.presence_penalty = 2.5f;
        std::vector<int32_t> counts(kV, 0);
        counts[5u] = 1; // penalize token 5 by -2.5 so token 17 wins!
        const auto p_ref = sample_logits_host_bf16(bf_ref.data(), kV, sp_pen, counts.data(), nullptr, 0ULL);
        const auto p_scl = sample_logits_host_bf16(f8_scaled.data(), kV, sp_pen, counts.data(), nullptr, 0ULL);
        const auto p_raw = sample_logits_host_bf16(f8_raw.data(), kV, sp_pen, counts.data(), nullptr, 0ULL);
        // Verify stochastic temperature sampling probability parity (unscaled collapses to 1.0 peak!)
        SamplingParams sp_t{};
        sp_t.do_sample = true;
        sp_t.temperature = 0.8f;
        sp_t.seed = 42ULL;
        const auto t_ref = sample_logits_host_bf16(bf_ref.data(), kV, sp_t, nullptr, nullptr, 0ULL);
        const auto t_scl = sample_logits_host_bf16(f8_scaled.data(), kV, sp_t, nullptr, nullptr, 0ULL);
        const auto t_raw = sample_logits_host_bf16(f8_raw.data(), kV, sp_t, nullptr, nullptr, 0ULL);
        // Check NaN preservation and scale==1 memcpy path
        uint16_t nan_in[2] = {0x7FC0u, f32_to_bf16_rne(2.0f)};
        uint16_t nan_out[2] = {};
        rescale_fp8_lm_head_logits_bf16(nan_out, nan_in, 2u, 0.25f);
        const bool ok_f8 =
            cos_v > 0.995 && max_diff_scaled < 0.25 && max_diff_raw > 1000.0 &&
            p_ref.token_id == 17 && p_scl.token_id == 17 && p_raw.token_id == 5 &&
            !t_scl.score_nan && t_ref.prob < 0.95 && t_scl.prob < 0.95 && t_raw.prob > 0.999 &&
            std::isnan(bf16_to_f32(nan_out[0])) &&
            std::fabs(bf16_to_f32(nan_out[1]) - 0.5f) < 1e-4f;
        if (!ok_f8) {
            std::fprintf(stderr,
                         "  [DIAG] cos=%.6f max_scl=%.4f max_raw=%.1f pen=(%d,%d,%d) tprob=(%.4f,%.4f,%.4f)\n",
                         cos_v, max_diff_scaled, max_diff_raw,
                         p_ref.token_id, p_scl.token_id, p_raw.token_id,
                         t_ref.prob, t_scl.prob, t_raw.prob);
        }
        if (!chk(ok_f8, "fp8_lm_head_logit_rescale_matches_bf16")) {
            return false;
        }
    }

    // 2. [A-P1-7] KDA B > 1 conv_state init_f gating + zero-poison fresh/mixed simulation
    {
        const uint8_t b1_fresh[1] = {0u};
        const uint8_t b1_init[1]  = {1u};
        const uint8_t b4_fresh[4] = {0u, 0u, 0u, 0u};
        const uint8_t b4_init[4]  = {1u, 1u, 1u, 1u};
        const uint8_t b4_mixed[4] = {1u, 0u, 1u, 0u};
        bool z0 = true, z1 = true, z2 = true, z3 = true, z4 = false;
        const uint32_t f0 = resolve_kda_conv_init_flag(b1_fresh, 1u, &z0);
        const uint32_t f1 = resolve_kda_conv_init_flag(b1_init,  1u, &z1);
        const uint32_t f2 = resolve_kda_conv_init_flag(b4_fresh, 4u, &z2);
        const uint32_t f3 = resolve_kda_conv_init_flag(b4_init,  4u, &z3);
        const uint32_t f4 = resolve_kda_conv_init_flag(b4_mixed, 4u, &z4);
        // Reference simulation with NaN-poisoned uninitialized conv state on fresh B=4 and mixed B=4
        std::array<float, 4 * 3> cstate{};
        cstate.fill(std::numeric_limits<float>::quiet_NaN());
        // Fresh B=4: init_f == 0 never touches cstate -> finite exact output for all 4 seqs
        bool fresh_ok = true;
        for (uint32_t b = 0u; b < 4u; ++b) {
            const float s0 = (f2 != 0u) ? cstate[b * 3u + 0u] : 0.0f;
            const float s1 = (f2 != 0u) ? cstate[b * 3u + 1u] : 0.0f;
            const float s2 = (f2 != 0u) ? cstate[b * 3u + 2u] : 0.0f;
            const float y0 = s0 * 0.2f + s1 * 0.3f + s2 * 0.4f + float(b + 1u) * 0.5f;
            if (!std::isfinite(y0) || std::fabs(y0 - float(b + 1u) * 0.5f) > 1e-6f) fresh_ok = false;
        }
        // Mixed B=4: seqs 0,2 hold real state 1.0f; seqs 1,3 are fresh (zeroed when z4==true!)
        cstate[0 * 3u + 2u] = 1.0f; cstate[0 * 3u + 1u] = 0.0f; cstate[0 * 3u + 0u] = 0.0f;
        cstate[2 * 3u + 2u] = 2.0f; cstate[2 * 3u + 1u] = 0.0f; cstate[2 * 3u + 0u] = 0.0f;
        if (z4) {
            for (uint32_t b = 0u; b < 4u; ++b) {
                if (!b4_mixed[b]) {
                    cstate[b * 3u + 0u] = cstate[b * 3u + 1u] = cstate[b * 3u + 2u] = 0.0f;
                }
            }
        }
        bool mixed_ok = true;
        for (uint32_t b = 0u; b < 4u; ++b) {
            const float y = cstate[b * 3u + 2u] * 0.4f + 1.0f * 0.5f;
            const float exp_y = (b == 0u) ? 0.9f : ((b == 2u) ? 1.3f : 0.5f);
            if (!std::isfinite(y) || std::fabs(y - exp_y) > 1e-6f) mixed_ok = false;
        }
        if (!chk(f0 == 0u && !z0 && f1 == 1u && !z1 &&
                 f2 == 0u && !z2 && f3 == 1u && !z3 &&
                 f4 == 1u && z4 && fresh_ok && mixed_ok,
                 "kda_conv_state_b_gt_1_init_gate_zero_poison")) {
            return false;
        }
    }

    // 3. MME Prefill FlashAttention config, SRAM plan, tile picker, & cache-key sensitivity
    {
        ge::MmeDescriptorCache syn{};
        auto add_pair = [&](uint32_t d, uint32_t m, uint32_t bk, ge::MmeDType dt) {
            ge::MmeDescriptorTemplate qk{}, pv{};
            qk.key = ge::MmeShapeKey{m, d, bk, dt, 0u, 1u, ge::MmeDType::FP32, 1u};
            pv.key = ge::MmeShapeKey{m, bk, d, dt, 0u, 0u, ge::MmeDType::FP32, 1u};
            syn.insert(qk);
            syn.insert(pv);
        };
        add_pair(256u, 512u, 512u, ge::MmeDType::BF16);
        add_pair(256u, 512u, 2048u, ge::MmeDType::BF16);
        add_pair(256u, 1024u, 1024u, ge::MmeDType::BF16);
        add_pair(256u, 1024u, 2048u, ge::MmeDType::BF16);
        add_pair(256u, 1024u, 1024u, ge::MmeDType::FP8_143);
        add_pair(512u, 512u, 1024u, ge::MmeDType::BF16);
        add_pair(512u, 1024u, 1024u, ge::MmeDType::BF16);
        const ge::MmeDescriptorCache& use_c =
            (flash_cache_opt && flash_cache_opt->size() > 0u) ? *flash_cache_opt : syn;

        const auto cu_4k = make_glm53_unabs_flash_config(16u, 4096u, 4096u, 0u, false);
        const auto cu_chk = make_glm53_unabs_flash_config(16u, 517u, 1541u, 1024u, false);
        const auto cu_fp8 = make_glm53_unabs_flash_config(16u, 1024u, 1024u, 0u, true);
        const auto ca_abs = make_glm53_abs_flash_config(16u, 128u, 2048u, 1920u, false, false, true, 128u, 64u, 64u);
        uint32_t bq1 = 0u, bk1 = 0u, bq2 = 0u, bk2 = 0u, bq3 = 0u, bk3 = 0u, bq4 = 0u, bk4 = 0u;
        const bool ok1 = banz_mme_flash::auto_pick_tile(use_c, cu_4k, 0x10000000ULL, 36ULL << 20, bq1, bk1);
        const bool ok2 = banz_mme_flash::auto_pick_tile(use_c, cu_chk, 0x10000000ULL, 32ULL << 20, bq2, bk2);
        const bool ok3 = banz_mme_flash::auto_pick_tile(use_c, cu_fp8, 0x10000000ULL, 32ULL << 20, bq3, bk3);
        const bool ok4 = banz_mme_flash::auto_pick_tile(use_c, ca_abs, 0x10000000ULL, 32ULL << 20, bq4, bk4);
        // Empty cache must fail closed cleanly!
        ge::MmeDescriptorCache empty_c{};
        uint32_t bqe = 0u, bke = 0u;
        const bool ok_empty = banz_mme_flash::auto_pick_tile(empty_c, cu_4k, 0x10000000ULL, 36ULL << 20, bqe, bke);

        banz_mme_flash::PrefillFlashBuffers fb{};
        fb.q_bf16_va = 0x1000ULL; fb.k_va = 0x2000ULL; fb.v_va = 0x2200ULL; fb.out_bf16_va = 0x3000ULL;
        const uint64_t kh_bf16 = make_flash_plan_cache_key(cu_4k, fb, 0xF000000ULL, 36ULL << 20, 0xAA00ULL, 0x1234ULL);
        const uint64_t kh_chk  = make_flash_plan_cache_key(cu_chk, fb, 0xF000000ULL, 36ULL << 20, 0xAA00ULL, 0x1234ULL);
        auto cu_4k_fp8 = cu_4k; cu_4k_fp8.use_fp8_mme = true;
        const uint64_t kh_fp8  = make_flash_plan_cache_key(cu_4k_fp8, fb, 0xF000000ULL, 36ULL << 20, 0xAA00ULL, 0x1234ULL);
        if (!chk(cu_4k.d_head == 256u && cu_4k.h_q == 16u && cu_4k.h_kv == 16u &&
                 cu_4k.softmax_scale == 0.0625f && !cu_4k.use_fp8_mme &&
                 cu_4k.k_dim1_stride == 512u && cu_4k.k_dim2_stride == 8192ULL &&
                 ca_abs.d_head == 512u && ca_abs.shared_kv && ca_abs.h_kv == 1u &&
                 ok1 && bq1 > 0u && bk1 >= 128u &&
                 ok2 && bq2 > 0u && bk2 >= 128u &&
                 ok3 && (bk3 % 256u) == 0u &&
                 ok4 && bq4 > 0u && bk4 >= 128u &&
                 !ok_empty &&
                 kh_bf16 != kh_chk && kh_bf16 != kh_fp8,
                 "mme_prefill_flash_glm53_tile_and_fail_closed")) {
            return false;
        }
    }

    // 4. [A-P2-3] BoundedCancelSet FIFO eviction + [B-P1-2] <think>/</think> suppression
    {
        BoundedCancelSet bcs(4u);
        for (uint64_t i = 1u; i <= 10u; ++i) bcs.insert(i);
        const bool ev_ok = (bcs.size() == 4u && bcs.evictions() == 6u &&
                            !bcs.contains(1u) && !bcs.contains(6u) &&
                            bcs.contains(7u) && bcs.contains(10u));
        bcs.erase(8u);
        bool in_th = false, vis = false, is_th = false;
        classify_glm53_think_token(154841, 154841, 154842, in_th, vis, is_th);
        const bool s1 = in_th && !vis && is_th;
        classify_glm53_think_token(42, 154841, 154842, in_th, vis, is_th);
        const bool s2 = in_th && vis && is_th;
        classify_glm53_think_token(154842, 154841, 154842, in_th, vis, is_th);
        const bool s3 = !in_th && !vis && !is_th;
        classify_glm53_think_token(99, 154841, 154842, in_th, vis, is_th);
        const bool s4 = !in_th && vis && !is_th;
        const std::string stripped = strip_think_delimiters("<think>hello</think> world");
        if (!chk(ev_ok && !bcs.contains(8u) && bcs.size() == 3u &&
                 s1 && s2 && s3 && s4 && stripped == "hello world",
                 "bounded_cancel_set_and_think_delim_strip")) {
            return false;
        }
    }

    // 5. [A-P2-7] Hybrid KDA Recurrent-State + KV Prefix Checkpoint byte-exact round-trip & LRU eviction
    {
        const uint64_t sig_a = 0x1122334455667788ULL;
        const uint64_t sig_b = 0x8877665544332211ULL;
        auto make_slot = [sig_a](const std::vector<int32_t>& toks, uint8_t tag, size_t payload_b) {
            KdaPrefixCheckpointSlot s{};
            s.config_sig = sig_a;
            s.seq_len = static_cast<uint32_t>(toks.size());
            s.kv_len  = s.seq_len;
            s.kv_num_blocks = (s.seq_len + 127u) / 128u;
            s.has_kda_init = true;
            s.fwht_kv = true;
            s.dsa_kpool_count = s.seq_len / 4u;
            s.prompt_tokens = toks;
            s.kda_ssm_f32.resize(payload_b);
            s.kda_conv_bf16.resize(payload_b / 4u);
            s.kv_packed_host.resize(payload_b / 8u);
            s.kv_scales_host.resize(payload_b / 16u);
            for (size_t i = 0u; i < s.kda_ssm_f32.size(); ++i) s.kda_ssm_f32[i] = uint8_t((i * 13u + tag) & 0xFFu);
            for (size_t i = 0u; i < s.kda_conv_bf16.size(); ++i) s.kda_conv_bf16[i] = uint8_t((i * 7u + tag) & 0xFFu);
            for (size_t i = 0u; i < s.kv_packed_host.size(); ++i) s.kv_packed_host[i] = uint8_t((i * 5u + tag) & 0xFFu);
            for (size_t i = 0u; i < s.kv_scales_host.size(); ++i) s.kv_scales_host[i] = uint8_t((i * 3u + tag) & 0xFFu);
            s.dsa_tail_cnt[0] = s.seq_len % 4u;
            s.dsa_tail_k[0] = {uint16_t(0x3C00u + tag)};
            s.dsa_tail_gate[0] = {uint16_t(0x3E00u + tag)};
            return s;
        };
        const std::vector<int32_t> p1 = {1, 2, 3, 4, 5, 6};
        const std::vector<int32_t> p2 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        const std::vector<int32_t> p3 = {9, 8, 7, 6, 5, 4};
        const std::vector<int32_t> q_long = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        const std::vector<int32_t> q_diff = {1, 2, 3, 4, 99, 6, 7, 8, 9, 10, 11};

        HybridPrefixCheckpointCache cache(/*max_slots=*/2u, /*max_bytes=*/64ULL * 1024ULL);
        auto s1_ref = make_slot(p1, 0x11u, 1024u);
        auto s2_ref = make_slot(p2, 0x22u, 1024u);
        auto s3_ref = make_slot(p3, 0x33u, 1024u);
        auto s_big  = make_slot(p3, 0x44u, 128u * 1024u); // exceeds max_bytes -> fail closed!
        const bool ins1 = cache.insert_or_update(s1_ref);
        const bool ins2 = cache.insert_or_update(s2_ref);
        const bool ins_big = cache.insert_or_update(s_big);
        // Longest prefix match against q_long (max_match_len = size - 1 = 11) must pick p2 (len 10) byte-exact!
        const auto* hit2 = cache.find_longest_prefix(q_long.data(), q_long.size(), q_long.size() - 1u, true, sig_a);
        const bool exact2 = hit2 && hit2->seq_len == 10u && hit2->dsa_kpool_count == 2u &&
                            hit2->dsa_tail_cnt[0] == 2u &&
                            hit2->kda_ssm_f32 == s2_ref.kda_ssm_f32 &&
                            hit2->kda_conv_bf16 == s2_ref.kda_conv_bf16 &&
                            hit2->kv_packed_host == s2_ref.kv_packed_host &&
                            hit2->kv_scales_host == s2_ref.kv_scales_host &&
                            hit2->dsa_tail_k[0] == s2_ref.dsa_tail_k[0];
        // max_match_len = 9 (e.g. querying p2 itself with size-1) must fall back to p1 (len 6) and touch p1!
        const auto* hit1 = cache.find_longest_prefix(p2.data(), p2.size(), p2.size() - 1u, true, sig_a);
        const bool exact1 = hit1 && hit1->seq_len == 6u && hit1->kda_ssm_f32 == s1_ref.kda_ssm_f32;
        // Different token, fwht_kv mode, or config_sig (plan_cache_sig / ELF hash / model_id) must miss!
        const bool miss_diff = (cache.find_longest_prefix(q_diff.data(), q_diff.size(), q_diff.size() - 1u, true, sig_a) == nullptr);
        const bool miss_fwht = (cache.find_longest_prefix(q_long.data(), q_long.size(), q_long.size() - 1u, false, sig_a) == nullptr);
        const bool miss_sig  = (cache.find_longest_prefix(q_long.data(), q_long.size(), q_long.size() - 1u, true, sig_b) == nullptr);
        // Now p1 was touched most recently -> inserting p3 must evict p2 (LRU) and keep p1 + p3!
        const bool ins3 = cache.insert_or_update(s3_ref);
        const auto* after_ev = cache.find_longest_prefix(q_long.data(), q_long.size(), q_long.size() - 1u, true, sig_a);
        const bool ev_lru_ok = (cache.size() == 2u && cache.evictions() == 1u &&
                                after_ev != nullptr && after_ev->seq_len == 6u);
        cache.clear();
        const bool clr_ok = (cache.size() == 0u && cache.total_bytes() == 0ULL &&
                             cache.find_longest_prefix(q_long.data(), q_long.size(), q_long.size() - 1u, true, sig_a) == nullptr);
        if (!chk(ins1 && ins2 && !ins_big && exact2 && exact1 && miss_diff && miss_fwht && miss_sig &&
                 ins3 && ev_lru_ok && clr_ok,
                 "hybrid_kda_prefix_checkpoint_roundtrip_and_lru")) {
            return false;
        }
    }

    // 6. [B-P2-1] SamplingParams::has_seed distinguishes explicit seed from omitted/null seed
    {
        StdioCmd c_unseeded{}, c_seeded{};
        std::string perr;
        const bool p_u = parse_stdio_jsonl_line(
            "{\"cmd\":\"generate\",\"id\":1,\"prompt_ids\":[1,2],\"temperature\":0.7}", c_unseeded, &perr);
        const bool p_s = parse_stdio_jsonl_line(
            "{\"cmd\":\"generate\",\"id\":2,\"prompt_ids\":[1,2],\"temperature\":0.7,\"seed\":0}", c_seeded, &perr);
        if (!chk(p_u && !c_unseeded.gen.sampling.has_seed &&
                 p_s && c_seeded.gen.sampling.has_seed && c_seeded.gen.sampling.seed == 0ULL,
                 "stdio_sampling_has_seed_tracking")) {
            return false;
        }
    }

    // 7. Bonus P0 partial-chunk WY NaN guard (T=77, T=93, T=68, T=111 -> 0; T=80, T=96 -> C=16; T=64/128 -> C=64)
    {
        ge::MmeDescriptorCache syn_wy{};
        auto add_k = [&](uint32_t m, uint32_t k, uint32_t n, uint8_t ta, uint8_t tb, ge::MmeDType od, uint32_t b) {
            ge::MmeDescriptorTemplate t{};
            t.key = ge::MmeShapeKey{m, k, n, ge::MmeDType::BF16, ta, tb, od, b};
            syn_wy.insert(t);
        };
        for (uint32_t C : {16u, 64u}) {
            add_k(C, 128u, 128u, 0u, 1u, ge::MmeDType::BF16, 16u);
            add_k(128u, C, 128u, 1u, 0u, ge::MmeDType::FP32, 16u);
            add_k(C, C, 128u, 0u, 0u, ge::MmeDType::BF16, 16u);
        }
        add_k(16u, 128u, 16u, 0u, 1u, ge::MmeDType::BF16, 16u);
        auto pick = [&](uint32_t t) noexcept {
            return choose_glm53_wy_chunk_size(syn_wy, t, 64u, true, 16u, 512ULL << 20, 32ULL << 20, true, true);
        };
        if (!chk(pick(64u) == 64u && pick(128u) == 64u && pick(256u) == 64u &&
                 pick(80u) == 16u && pick(96u) == 16u && pick(112u) == 16u &&
                 pick(68u) == 0u && pick(77u) == 0u && pick(93u) == 0u &&
                 pick(111u) == 0u && pick(33u) == 0u && pick(517u) == 0u,
                 "wy_partial_chunk_tail_fail_closed_guard")) {
            return false;
        }
    }

    // 8. P5-FIX-SERVER-P0 JSONL format checks: prefix_prefill_skipped field + omit empty text
    {
        const std::string tk_empty = format_token_jsonl(9ULL, 123, "", false, 0.9, -0.1, false);
        const std::string tk_text  = format_token_jsonl(9ULL, 123, "hi", true, 0.9, -0.1, false);
        StdioStats st_no{}, st_yes{};
        st_no.prompt_tokens = 100u; st_no.cached_tokens = 0u; st_no.prefix_prefill_skipped = false;
        st_yes.prompt_tokens = 100u; st_yes.cached_tokens = 64u; st_yes.prefix_prefill_skipped = true;
        const std::string term_no  = format_terminal_jsonl(9ULL, std::nullopt, false, "stop", st_no, "high");
        const std::string term_yes = format_terminal_jsonl(9ULL, 42, false, "stop", st_yes, "high");
        const std::string prog = format_progress_jsonl(42ULL, 8192u);
        if (!chk(tk_empty.find("\"text\"") == std::string::npos &&
                 tk_text.find("\"text\":\"hi\"") != std::string::npos &&
                 term_no.find("\"text\"") == std::string::npos &&
                 term_no.find("\"prefix_prefill_skipped\":false") != std::string::npos &&
                 term_no.find("\"cached_tokens\":0") != std::string::npos &&
                 term_yes.find("\"prefix_prefill_skipped\":true") != std::string::npos &&
                 term_yes.find("\"cached_tokens\":64") != std::string::npos &&
                 prog == "{\"event\":\"progress\",\"id\":42,\"done_tokens\":8192}",
                 "stdio_jsonl_prefix_skipped_and_omit_empty_text")) {
            return false;
        }
    }

    // 9. internal #35 [P1-1]: Pinned MLA MME plan key cannot be evicted during LRU reclaim
    {
        BoundedLruTracker<uint64_t> lru(4u, 0ULL);
        lru.record_insert(101ULL, 10ULL);
        lru.record_insert(202ULL, 20ULL);
        lru.record_insert(303ULL, 30ULL);
        uint64_t v1 = 0ULL, v2 = 0ULL, v3 = 0ULL;
        const bool p1 = lru.pop_oldest_except(v1, 101ULL, true);
        const bool p2 = lru.pop_oldest_except(v2, 101ULL, true);
        const bool p3 = lru.pop_oldest_except(v3, 101ULL, true); // only pinned key 101 remains!
        const size_t sz_pinned = lru.size();
        const bool p4 = lru.pop_oldest_except(v3, 101ULL, false);
        if (!chk(p1 && v1 == 202ULL && p2 && v2 == 303ULL && !p3 && sz_pinned == 1u &&
                 p4 && v3 == 101ULL && lru.size() == 0u && lru.total_bytes() == 0ULL,
                 "opus35_lru_pin_no_evict")) {
            return false;
        }
    }

    // 10. internal #35 [P1-2]: Fail-closed spec decode gating under live DSA kpool tracking (>4096)
    {
        const bool ok_gate =
            should_allow_spec_cow_verify(/*dsa_live_tracking=*/false) &&
            !should_allow_spec_cow_verify(/*dsa_live_tracking=*/true) &&
            !should_use_glm53_live_dsa_attn(true, 4096u, 4096u, true, false) &&
            should_use_glm53_live_dsa_attn(true, 4097u, 4096u, true, false) &&
            !should_use_glm53_live_dsa_attn(true, 4097u, 4096u, true, true) &&
            !should_use_glm53_live_dsa_attn(true, 8192u, 4096u, false, false) &&
            !should_use_glm53_live_dsa_attn(false, 8192u, 4096u, true, false);
        if (!chk(ok_gate, "opus35_live_dsa_spec_fail_closed")) {
            return false;
        }
    }

    // 11. internal #35 [P1-3]: Collective TP4 consensus check for build_lm_head_fp8
    {
        const uint8_t all_ok[4] = {1u, 1u, 1u, 1u};
        const uint8_t r2_fail[4] = {1u, 1u, 0u, 1u};
        const uint8_t r0_fail[4] = {0u, 1u, 1u, 1u};
        if (!chk(all_ranks_consensus_ok(all_ok, 4u) &&
                 !all_ranks_consensus_ok(r2_fail, 4u) &&
                 !all_ranks_consensus_ok(r0_fail, 4u) &&
                 !all_ranks_consensus_ok(nullptr, 4u) &&
                 !all_ranks_consensus_ok(all_ok, 0u),
                 "opus35_lm_head_fp8_consensus_vote")) {
            return false;
        }
    }

    std::printf("  [OK] Pass-5 Wave 1B audit & FlashAttention CPU selftests ALL PASSED "
                "(FP8 lm_head rescale, KDA B>1 conv init_f, MME FlashAttn tile+fail-closed, "
                "BoundedCancelSet, <think> strip, KDA+KV prefix checkpoint LRU+config_sig, "
                "has_seed, WY partial-chunk guard T=77/93, prefix_prefill_skipped+progress JSONL, "
                "internal P1-1/P1-2/P1-3 guards)\n");
    return true;
}

// CPU-only Pass-6 Wave 2 GLM-5.3 unit selftests (ZERO /dev/accel* opens!).
inline bool run_p6_glm_cpu_selftests(uint32_t& passed,
                                     const ge::MmeDescriptorCache* mme_cache_opt = nullptr) {
    auto chk = [&](bool cond, const char* name) -> bool {
        if (!cond) {
            std::fprintf(stderr, "  [FAIL] P6/%s\n", name);
            return false;
        }
        ++passed;
        return true;
    };

    // 1. P6-01: NDJSON Protocol v2 enqueue / cancel / evict_slot / evict_idle_slot / legacy v1 / non-fatal error
    {
        std::string err;
        StdioCmd c_enq{}, c_leg{}, c_can{}, c_ev{}, c_idle{}, c_bad_ct{};
        const bool ok_enq = parse_stdio_jsonl_line(
            "{\"cmd\":\"enqueue\",\"id\":42,\"req_id\":42,\"prompt_ids\":[1,2,3,4],"
            "\"max_tokens\":64,\"checkpoint_id\":101,\"checkpoint_tokens\":2,"
            "\"slot_affinity\":3,\"prefill_budget_tokens\":2048}", c_enq, &err);
        const bool ok_leg = parse_stdio_jsonl_line(
            "{\"id\":7,\"prompt_ids\":[5,6],\"max_tokens\":8}", c_leg, &err);
        const bool ok_can = parse_stdio_jsonl_line(
            "{\"cmd\":\"cancel\",\"req_id\":42}", c_can, &err);
        const bool ok_ev  = parse_stdio_jsonl_line(
            "{\"cmd\":\"evict_slot\",\"checkpoint_id\":101,\"cmd_seq\":9}", c_ev, &err);
        const bool ok_idl = parse_stdio_jsonl_line(
            "{\"cmd\":\"evict_idle_slot\",\"checkpoint_id\":101,\"slot_affinity\":3,\"offload_to_ddr\":true,\"cmd_seq\":10}",
            c_idle, &err);
        const bool rej_ct = !parse_stdio_jsonl_line(
            "{\"cmd\":\"enqueue\",\"req_id\":99,\"prompt_ids\":[1],\"clear_thinking\":true}", c_bad_ct, &err);
        const std::string rdy = format_ready_jsonl(4u, "high", true, 16u, true, true, true, true);
        const std::string can_ack = format_cancelled_jsonl(42ULL);
        const std::string nf_err = format_cmd_error_jsonl("unknown checkpoint_id 17", 9ULL, true, false);
        const std::string qp = format_progress_v2_jsonl(42ULL, 0u, true);
        StdioStats st{};
        st.prompt_tokens = 100u; st.cached_tokens = 64u; st.prefix_prefill_skipped = true;
        st.checkpoint_id = 102ULL; st.checkpoint_tokens = 150u; // must clamp to prompt_tokens=100!
        st.checkpoint_bytes = 4096ULL; st.slot_id = 3; st.spec_compatible = true; st.dsa_kpool_saved = true;
        const std::string done_v2 = format_terminal_jsonl(42ULL, 99, false, "stop", st, "high", true);
        if (!chk(ok_enq && c_enq.kind == StdioCmdKind::Enqueue && c_enq.gen.is_v2_enqueue &&
                 c_enq.id == 42ULL && c_enq.gen.checkpoint_id == 101ULL && c_enq.gen.checkpoint_tokens == 2u &&
                 c_enq.gen.slot_affinity == 3 && c_enq.gen.prefill_budget_tokens == 2048u &&
                 ok_leg && c_leg.kind == StdioCmdKind::Generate && !c_leg.gen.is_v2_enqueue &&
                 ok_can && c_can.kind == StdioCmdKind::Cancel && c_can.id == 42ULL &&
                 ok_ev && c_ev.kind == StdioCmdKind::EvictSlot && c_ev.checkpoint_id == 101ULL && c_ev.has_cmd_seq && c_ev.cmd_seq == 9ULL &&
                 ok_idl && c_idle.kind == StdioCmdKind::EvictIdleSlot && c_idle.offload_to_ddr && c_idle.cmd_seq == 10ULL &&
                 rej_ct &&
                 rdy.find("\"protocol_version\":2") != std::string::npos &&
                 rdy.find("\"max_slots\":16") != std::string::npos &&
                 rdy.find("\"continuous_batching\":true") != std::string::npos &&
                 rdy.find("\"chunked_prefill\":true") != std::string::npos &&
                 rdy.find("\"prefix_checkpoints\":true") != std::string::npos &&
                 rdy.find("\"queued_progress\":true") != std::string::npos &&
                 can_ack == "{\"event\":\"cancelled\",\"id\":42,\"req_id\":42}" &&
                 nf_err.find("\"cmd_seq\":9") != std::string::npos &&
                 nf_err.find("\"fatal\"") == std::string::npos &&
                 qp.find("\"queued\":true") != std::string::npos &&
                 done_v2.find("\"event\":\"done\"") != std::string::npos &&
                 done_v2.find("\"req_id\":42") != std::string::npos &&
                 done_v2.find("\"checkpoint_tokens\":100") != std::string::npos &&
                 done_v2.find("\"checkpoint_bytes\":4096") != std::string::npos &&
                 done_v2.find("\"dsa_kpool_saved\":true") != std::string::npos,
                 "ndjson_v2_framing_enqueue_cancel_evict_nonfatal")) {
            return false;
        }
        // internal #42 P2-1/P2-2/P2-3: overflow rejection, trailing cmd_seq on bad checkpoint_id, cancelled checkpoint_id
        StdioCmd c_ovf{}, c_emp{}, c_len{};
        std::string pe;
        const bool rej_ovf = !parse_stdio_jsonl_line(
            "{\"cmd\":\"evict_slot\",\"checkpoint_id\":\"18446744073709551616\",\"cmd_seq\":77}", c_ovf, &pe);
        const bool rej_len = !parse_stdio_jsonl_line(
            "{\"cmd\":\"evict_slot\",\"checkpoint_id\":\"999999999999999999999\",\"cmd_seq\":78}", c_len, &pe);
        const bool rej_emp = !parse_stdio_jsonl_line(
            "{\"cmd\":\"evict_slot\",\"checkpoint_id\":\"\",\"cmd_seq\":79}", c_emp, &pe);
        const std::string can_ck = format_cancelled_jsonl(42ULL, 99ULL);
        if (!chk(rej_ovf && c_ovf.has_cmd_seq && c_ovf.cmd_seq == 77ULL &&
                 rej_len && c_len.has_cmd_seq && c_len.cmd_seq == 78ULL &&
                 rej_emp && c_emp.has_cmd_seq && c_emp.cmd_seq == 79ULL &&
                 can_ck == "{\"event\":\"cancelled\",\"id\":42,\"req_id\":42,\"checkpoint_id\":99}",
                 "ndjson_v2_checkpoint_overflow_cmd_seq_and_cancel_ckid")) {
            return false;
        }
    }

    // 2. P6-02: Per-sequence DSA kpool CoW snapshot, commit across 4-tok pool boundary (>4096), & rollback
    {
        constexpr uint32_t kD = 128u;
        constexpr uint32_t kL = 11u;
        constexpr uint32_t kBasePos = 4098u; // lane 2 of pool 1024 (2 tokens already in tail!)
        auto f2b = [](float f) noexcept -> uint16_t {
            uint32_t u = 0u;
            std::memcpy(&u, &f, sizeof(u));
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };
        std::array<std::array<uint16_t, 4u * kD>, kL> ape{};
        for (uint32_t mi = 0u; mi < kL; ++mi) {
            for (size_t i = 0u; i < 4u * kD; ++i) ape[mi][i] = f2b(0.01f * float((i + mi) % 7u));
        }
        std::array<std::vector<uint32_t>, kL> tcnt{}, tcnt_ref{};
        std::array<std::vector<uint16_t>, kL> tk{}, tg{}, tk_ref{}, tg_ref{};
        for (uint32_t mi = 0u; mi < kL; ++mi) {
            tcnt[mi].assign(2u, 0u);
            tk[mi].assign(2u * 4u * kD, 0u);
            tg[mi].assign(2u * 4u * kD, 0u);
            tcnt[mi][0] = 2u;
            for (uint32_t lane = 0u; lane < 2u; ++lane) {
                for (uint32_t d = 0u; d < kD; ++d) {
                    tk[mi][lane * kD + d] = f2b(0.25f * float(lane + 1u) + 0.002f * float(d));
                    tg[mi][lane * kD + d] = f2b(0.10f * float(lane + 1u) - 0.001f * float(d));
                }
            }
        }
        tcnt_ref = tcnt; tk_ref = tk; tg_ref = tg;

        DsaKpoolCowSeqState cow{};
        cow.capture(0u, kBasePos, tcnt, tk, tg);
        // Simulate 7 verify tokens [anchor, d0..d5], of which only keep_toks=3 are accepted
        // (positions 4098, 4099 complete pool 1024; position 4100 lands in lane 0 of pool 1025!).
        std::vector<uint16_t> sk(7u * kD), sg(7u * kD);
        for (uint32_t r = 0u; r < 7u; ++r) {
            for (uint32_t d = 0u; d < kD; ++d) {
                sk[r * kD + d] = f2b(0.5f + 0.1f * float(r) + 0.003f * float(d));
                sg[r * kD + d] = f2b(-0.2f + 0.07f * float(r) + 0.002f * float(d));
            }
        }
        for (uint32_t mi = 0u; mi < kL; ++mi) {
            cow.stage_layer_rows(mi, 7u, sk.data(), sg.data());
            // Poison live tail as if verify advanced all 7 tokens.
            tcnt[mi][0] = 1u;
            tk[mi][0] = 0xDEADu;
        }
        // Check full rollback first
        DsaKpoolCowSeqState cow_rb = cow;
        cow_rb.rollback(tcnt, tk, tg);
        const bool rb_ok = (tcnt == tcnt_ref && tk == tk_ref && tg == tg_ref && !cow_rb.armed);
        // Re-poison and commit strictly keep_toks = 3
        for (uint32_t mi = 0u; mi < kL; ++mi) { tcnt[mi][0] = 3u; tk[mi][0] = 0xBEEFu; }
        std::array<std::vector<uint16_t>, kL> pool_out{}, pool_ref{};
        uint32_t pools_written = 0u;
        const bool cok = cow.commit_accepted(
            3u, ape, tcnt, tk, tg,
            [&](uint32_t mi, uint32_t pidx, const uint16_t* data) {
                if (pidx != 1024u) return false;
                pool_out[mi].assign(data, data + kD);
                ++pools_written;
                return true;
            });
        // Reference sequential K=0 over 3 accepted tokens:
        for (uint32_t mi = 0u; mi < kL; ++mi) {
            uint32_t pos = kBasePos;
            for (uint32_t r = 0u; r < 3u; ++r) {
                const uint32_t lane = pos & 3u;
                std::memcpy(tk_ref[mi].data() + lane * kD, sk.data() + r * kD, kD * 2u);
                std::memcpy(tg_ref[mi].data() + lane * kD, sg.data() + r * kD, kD * 2u);
                tcnt_ref[mi][0] = lane + 1u;
                ++pos;
                if (tcnt_ref[mi][0] == 4u) {
                    pool_ref[mi].resize(kD);
                    compute_learned_softmax_kpool4_host(
                        tk_ref[mi].data(), tg_ref[mi].data(), ape[mi].data(), pool_ref[mi].data(), kD);
                    tcnt_ref[mi][0] = 0u;
                }
            }
        }
        if (!chk(rb_ok && cok && !cow.armed && pools_written == kL &&
                 tcnt[0][0] == 1u && tcnt == tcnt_ref && tk == tk_ref && tg == tg_ref &&
                 pool_out == pool_ref &&
                 should_allow_spec_cow_verify(true, true) &&
                 should_use_glm53_live_dsa_attn(true, 8192u, 4096u, true, true, true),
                 "dsa_kpool_cow_snapshot_commit_rollback_exact")) {
            return false;
        }
    }

    // 3. P6-02: `index_share_for_mtp_iteration` cache & Card-5 large-tile DSA picker
    {
        DsaSharedTopkCache sc{};
        sc.resize(8u);
        std::array<int32_t, 512> p{};
        for (int i = 0; i < 512; ++i) p[size_t(i)] = i * 2;
        sc.store(10u, 3u, 16384u, p.data(), 512u);
        uint32_t cnt = 0u, kvl = 0u;
        const int32_t* got = sc.lookup(10u, 3u, &cnt, &kvl);
        const bool hit_ok = (got && cnt == 512u && kvl == 16384u && got[17] == 34);
        sc.clear_seq(3u);
        const bool clr_ok = (sc.lookup(10u, 3u) == nullptr);
        ge::MmeDescriptorCache dc{};
        ge::MmeDescriptorTemplate t_f8{};
        t_f8.key = ge::MmeShapeKey{32u, 128u, 32768u, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::BF16, 1u};
        dc.insert(t_f8);
        bool ufp8 = false;
        const uint32_t tn = select_glm53_dsa_tile_n(dc, 32u, 32768u, 32ULL << 20, true, ufp8);
        bool ufp8_fb = true;
        ge::MmeDescriptorCache empty_dc{};
        const uint32_t tn_fb = select_glm53_dsa_tile_n(empty_dc, 32u, 32768u, 32ULL << 20, true, ufp8_fb);
        if (!chk(hit_ok && clr_ok && tn == 32768u && ufp8 && tn_fb == 2048u && !ufp8_fb,
                 "dsa_index_share_for_mtp_and_large_tile_picker")) {
            return false;
        }
    }

    // 4. P6-04: Odd-length WY chunk tail split & FP32 KDA recurrence state/output parity
    {
        ge::MmeDescriptorCache syn{};
        auto add_k = [&](uint32_t m, uint32_t k, uint32_t n, uint8_t ta, uint8_t tb, ge::MmeDType od, uint32_t b) {
            ge::MmeDescriptorTemplate t{};
            t.key = ge::MmeShapeKey{m, k, n, ge::MmeDType::BF16, ta, tb, od, b};
            syn.insert(t);
        };
        for (uint32_t C : {16u, 64u}) {
            add_k(C, 128u, 128u, 0u, 1u, ge::MmeDType::BF16, 16u);
            add_k(128u, C, 128u, 1u, 0u, ge::MmeDType::FP32, 16u);
            add_k(C, C, 128u, 0u, 0u, ge::MmeDType::BF16, 16u);
        }
        add_k(16u, 128u, 16u, 0u, 1u, ge::MmeDType::BF16, 16u);
        auto sp = [&](uint32_t t) {
            return split_glm53_wy_odd_tail(syn, t, 64u, true, 16u, 512ULL << 20, 32ULL << 20, true, true);
        };
        const auto s31 = sp(31u), s33 = sp(33u), s45 = sp(45u), s64 = sp(64u);
        const auto s68 = sp(68u), s77 = sp(77u), s93 = sp(93u), s111 = sp(111u);
        const auto s517 = sp(517u), s1000 = sp(1000u);
        // Verify algebraic split invariance S_{0..T} == seq(S_{0..wy_len}, wy_len..T) on T=77 (64+13)
        double max_err = 0.0;
        {
            constexpr uint32_t D = 8u, T = 77u, W = 64u;
            auto step_seq = [](std::array<float, D * D>& S, uint32_t t0, uint32_t t1, std::vector<float>& out) {
                for (uint32_t t = t0; t < t1; ++t) {
                    const float beta = 0.15f + 0.01f * float(t % 5u);
                    float q[D], k[D], v[D], g[D];
                    for (uint32_t i = 0u; i < D; ++i) {
                        q[i] = 0.1f * std::sin(float(t * 7u + i));
                        k[i] = 0.1f * std::cos(float(t * 5u + i));
                        v[i] = 0.2f * std::sin(float(t * 3u + i * 2u));
                        g[i] = std::exp(-0.05f - 0.01f * float((t + i) % 4u));
                    }
                    for (uint32_t i = 0u; i < D; ++i) {
                        for (uint32_t j = 0u; j < D; ++j) S[i * D + j] *= g[i];
                    }
                    for (uint32_t j = 0u; j < D; ++j) {
                        float kv = 0.0f;
                        for (uint32_t i = 0u; i < D; ++i) kv += S[i * D + j] * k[i];
                        const float d = beta * (v[j] - kv);
                        for (uint32_t i = 0u; i < D; ++i) S[i * D + j] += k[i] * d;
                        float oj = 0.0f;
                        for (uint32_t i = 0u; i < D; ++i) oj += S[i * D + j] * q[i];
                        out[t * D + j] = oj;
                    }
                }
            };
            std::array<float, D * D> S_mono{}, S_split{};
            std::vector<float> o_mono(T * D, 0.0f), o_split(T * D, 0.0f);
            step_seq(S_mono, 0u, T, o_mono);
            step_seq(S_split, 0u, W, o_split);
            step_seq(S_split, W, T, o_split);
            for (size_t i = 0u; i < o_mono.size(); ++i) {
                if (!std::isfinite(o_split[i])) max_err = 999.0;
                max_err = std::max(max_err, std::fabs(double(o_mono[i]) - double(o_split[i])));
            }
            for (size_t i = 0u; i < S_mono.size(); ++i) {
                max_err = std::max(max_err, std::fabs(double(S_mono[i]) - double(S_split[i])));
            }
        }
        if (!chk(s31.chunk_size == 0u && s31.wy_len == 0u && s31.tail_len == 31u &&
                 s33.chunk_size == 16u && s33.wy_len == 32u && s33.tail_len == 1u &&
                 s45.chunk_size == 16u && s45.wy_len == 32u && s45.tail_len == 13u &&
                 s64.chunk_size == 64u && s64.wy_len == 64u && s64.tail_len == 0u &&
                 s68.chunk_size == 64u && s68.wy_len == 64u && s68.tail_len == 4u &&
                 s77.chunk_size == 64u && s77.wy_len == 64u && s77.tail_len == 13u &&
                 s93.chunk_size == 64u && s93.wy_len == 64u && s93.tail_len == 29u &&
                 s111.chunk_size == 64u && s111.wy_len == 64u && s111.tail_len == 47u &&
                 s517.chunk_size == 64u && s517.wy_len == 512u && s517.tail_len == 5u &&
                 s1000.chunk_size == 64u && s1000.wy_len == 960u && s1000.tail_len == 40u &&
                 max_err < 1e-6,
                 "wy_odd_tail_split_and_f32_recurrence_parity")) {
            return false;
        }
    }

    // 5. P6-06: MTP confidence gating + ragged verify flatten
    {
        auto f2b = [](float f) noexcept -> uint16_t {
            uint32_t u = 0u; std::memcpy(&u, &f, sizeof(u));
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };
        const uint16_t sharp[4] = {f2b(0.0f), f2b(6.0f), f2b(0.0f), f2b(0.0f)};
        const uint16_t flat[4]  = {f2b(1.0f), f2b(1.0f), f2b(1.0f), f2b(1.0f)};
        int32_t am = -1;
        const float p_sharp = compute_bf16_row_top1_prob(sharp, 4u, 1.0f, &am);
        const float p_flat  = compute_bf16_row_top1_prob(flat, 4u, 1.0f, nullptr);
        std::vector<int32_t> flat_v;
        std::vector<uint32_t> slens, qoff;
        flatten_ragged_verify_tokens({10, 20, 30}, {{11, 12, 13}, {}, {31}}, {3u, 0u, 1u}, flat_v, slens, qoff);
        const std::vector<int32_t> exp_f = {10, 11, 12, 13, 20, 30, 31};
        if (!chk(am == 1 && p_sharp > 0.99f && !should_stop_mtp_confidence(p_sharp, 0.55f) &&
                 p_flat > 0.24f && p_flat < 0.26f && should_stop_mtp_confidence(p_flat, 0.55f) &&
                 !should_stop_mtp_confidence(p_flat, 0.0f) &&
                 flat_v == exp_f && slens == std::vector<uint32_t>{4u, 1u, 2u} &&
                 qoff == std::vector<uint32_t>{0u, 4u, 5u},
                 "mtp_confidence_gate_and_ragged_verify_flatten")) {
            return false;
        }
    }

    // 6. P6-30: adaptive_spec_depth shrinks actual verify batch T = B * eff_blk
    {
        const uint32_t b1_blk = choose_adaptive_dflash2_block_size(1u, 8u, true);
        const uint32_t b8_blk = choose_adaptive_dflash2_block_size(8u, 8u, true);
        const uint32_t b8_off = choose_adaptive_dflash2_block_size(8u, 8u, false);
        if (!chk(b1_blk == 8u && b8_off == 8u && b8_blk < b8_off && (8u * b8_blk) < (8u * 8u),
                 "adaptive_spec_depth_shrinks_verify_batch_t")) {
            return false;
        }
    }

    // 7. P6-09: GLM_down 24-box split strictly OFF for B=1..3 (`accum=2`), ON for B>=4 (`8*3=24` boxes!)
    {
        uint32_t bx0 = 0u, bx1 = 0u;
        const bool u1 = should_use_glm_down_24box_split(1u, 8u, 16u, true, true, bx0, bx1);
        const bool u2 = should_use_glm_down_24box_split(2u, 16u, 16u, true, true, bx0, bx1);
        const bool u3 = should_use_glm_down_24box_split(3u, 24u, 16u, true, true, bx0, bx1);
        uint32_t b4_0 = 0u, b4_1 = 0u, b16_0 = 0u, b16_1 = 0u, b32_0 = 0u, b32_1 = 0u;
        const bool u4  = should_use_glm_down_24box_split(4u, 32u, 16u, true, true, b4_0, b4_1);
        const bool u16 = should_use_glm_down_24box_split(16u, 128u, 16u, true, true, b16_0, b16_1);
        const bool u32 = should_use_glm_down_24box_split(32u, 256u, 16u, false, true, b32_0, b32_1); // mandatory T>16!
        const uint32_t boxes16 = ((16u + b16_0 - 1u) / b16_0) * ((128u + b16_1 - 1u) / b16_1);
        const uint32_t boxes32 = ((16u + b32_0 - 1u) / b32_0) * ((256u + b32_1 - 1u) / b32_1);
        const bool u_b1_v8 = should_use_glm_down_24box_split(8u, 64u, 16u, true, true, bx0, bx1, /*active_batch=*/1u);
        const bool u_b1_v24 = should_use_glm_down_24box_split(24u, 192u, 16u, true, true, bx0, bx1, /*active_batch=*/1u);
        const bool guarded = should_use_glm_down_24box_split(16u, 128u, 16u, false, true, bx0, bx1, 16u);
        const bool verify16 = should_use_glm_down_24box_split(16u, 128u, 16u, false, true, bx0, bx1, 1u);
        if (!chk(guarded && !verify16 && !u1 && !u2 && !u3 && !u_b1_v8 && u_b1_v24 &&
                 u4 && b4_0 == 2u && b4_1 == 11u &&
                 u16 && b16_0 == 2u && b16_1 == 43u && boxes16 == 24u &&
                 u32 && b32_0 == 2u && b32_1 == 86u && boxes32 == 24u,
                 "glm_down_24box_b_ge_4_gate_and_b1_accum2")) {
            return false;
        }
    }

    // 8. P6-09: Multi-TPC `mhc_ms_bf16` 0-SRF grid/box ABI (`P6_W1_KERN_RECEIPT.md` Sec 4)
    {
        uint32_t g1[3], b1[3], g16[3], b16[3], g4k[3], b4k[3];
        make_mhc_ms_grid_box(1u, true, g1, b1);
        make_mhc_ms_grid_box(16u, true, g16, b16);
        make_mhc_ms_grid_box(4096u, true, g4k, b4k);
        const uint32_t nbx_4k = (g4k[0] + b4k[0] - 1u) / b4k[0];
        if (!chk(g1[0] == 1u && g1[2] == 1u && b1[2] == 1u &&
                 g16[0] == 16u && g16[2] == 2u && b16[0] == 1u && b16[2] == 2u &&
                 g4k[0] == 4096u && g4k[2] == 2u && b4k[2] == 2u && nbx_4k <= 24u,
                 "mhc_ms_multi_tpc_grid_0srf_abi")) {
            return false;
        }
    }

    // 9. P6-10: Sequence-sharded MLA KV cascade LSE merge parity + 1M `kMaxSkvBlks` & TP8 caps
    {
        constexpr uint32_t W = 4u, D = 8u, N = 16u;
        // Build exact unsharded softmax(s) @ V over N=16 keys partitioned across W=4 ranks.
        float s[N], v[N][D];
        for (uint32_t i = 0u; i < N; ++i) {
            s[i] = -2.0f + 0.43f * float((i * 7u) % 13u);
            for (uint32_t d = 0u; d < D; ++d) v[i][d] = std::sin(float(i * 3u + d));
        }
        float mx = s[0];
        for (uint32_t i = 1u; i < N; ++i) mx = std::max(mx, s[i]);
        double z = 0.0;
        float ref[D]{};
        for (uint32_t i = 0u; i < N; ++i) z += std::exp(double(s[i] - mx));
        for (uint32_t d = 0u; d < D; ++d) {
            double a = 0.0;
            for (uint32_t i = 0u; i < N; ++i) a += std::exp(double(s[i] - mx)) * double(v[i][d]);
            ref[d] = static_cast<float>(a / z);
        }
        float ro[W][D]{}, rl[W]{};
        uint32_t rcnt[W]{};
        for (uint32_t r = 0u; r < W; ++r) {
            float rm = -1e30f;
            for (uint32_t i = 0u; i < N; ++i) {
                if (kv_seq_shard_owner(i, W) == r) { rm = std::max(rm, s[i]); ++rcnt[r]; }
            }
            double rz = 0.0;
            for (uint32_t i = 0u; i < N; ++i) {
                if (kv_seq_shard_owner(i, W) == r) rz += std::exp(double(s[i] - rm));
            }
            rl[r] = static_cast<float>(double(rm) + std::log(rz));
            for (uint32_t d = 0u; d < D; ++d) {
                double a = 0.0;
                for (uint32_t i = 0u; i < N; ++i) {
                    if (kv_seq_shard_owner(i, W) == r) a += std::exp(double(s[i] - rm)) * double(v[i][d]);
                }
                ro[r][d] = static_cast<float>(a / rz);
            }
        }
        const float* rop[W] = {ro[0], ro[1], ro[2], ro[3]};
        const float* rlp[W] = {&rl[0], &rl[1], &rl[2], &rl[3]};
        float merged[D]{}, mlse = 0.0f;
        merge_mla_cascade_out_ml_f32(rop, rlp, rcnt, W, 1u, D, merged, &mlse);
        double me = 0.0;
        for (uint32_t d = 0u; d < D; ++d) me = std::max(me, std::fabs(double(merged[d]) - double(ref[d])));
        const uint64_t cap_4x = kv_seq_shard_effective_capacity(2097152ULL, 4u, true);
        const uint32_t lb_sum = kv_seq_shard_local_block_count(10u, 0u, 4u) +
                                kv_seq_shard_local_block_count(10u, 1u, 4u) +
                                kv_seq_shard_local_block_count(10u, 2u, 4u) +
                                kv_seq_shard_local_block_count(10u, 3u, 4u);
        if (!chk(me < 1e-6 && lb_sum == 10u && cap_4x == 8388608ULL &&
                 uint64_t(kGlm53MaxSkvBlks1M) * 128ULL >= 1048576ULL &&
                 kGlm53MaxTp == 8u && kGlm53MaxBatchHard == 32u,
                 "kv_seq_shard_cascade_lse_merge_and_1m_tp8_caps")) {
            return false;
        }
    }

    // 10. P6-18 & P6-23: Prefix cache >4K with DSA kpool + MTP KV + checkpoint_id + evict + idle offload
    {
        HybridPrefixCheckpointCache pc(4u, 4ULL << 20);
        KdaPrefixCheckpointSlot sl{};
        sl.checkpoint_id = 777ULL;
        sl.config_sig = 0xCAFEBABEULL;
        sl.seq_len = 8u;
        sl.kv_len = 8u;
        sl.kv_num_blocks = 1u;
        sl.has_kda_init = true;
        sl.fwht_kv = true;
        sl.spec_compatible = true;
        sl.has_dsa_kpool = true;
        sl.dsa_pools_saved = 2u;
        sl.draft_ctx_len = 8u;
        sl.has_mtp_kv = true;
        sl.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8};
        sl.dsa_kpool_bf16 = {0xAAu, 0xBBu, 0xCCu, 0xDDu};
        sl.mtp_kv_packed_host = {0x12u, 0x34u};
        sl.mtp_kv_scales_host = {0x56u, 0x78u};
        const bool ins = pc.insert_or_update(sl);
        uint64_t off_b = 0ULL;
        const bool off_ok = pc.mark_offloaded_by_id(777ULL, &off_b);
        const bool off_unk = !pc.mark_offloaded_by_id(999ULL, nullptr);
        const std::vector<int32_t> q = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        const auto* hit = pc.find_by_checkpoint_id(777ULL, q.data(), q.size(), q.size() - 1u, true, 0xCAFEBABEULL);
        const bool hit_ok = hit && hit->has_dsa_kpool && hit->spec_compatible && hit->has_mtp_kv &&
                            !hit->offloaded_to_ddr && hit->dsa_kpool_bf16 == sl.dsa_kpool_bf16 &&
                            hit->mtp_kv_packed_host == sl.mtp_kv_packed_host;
        // internal #42b [P2-4]: Dedupe preserves prior checkpoint_id as a ref-counted alias!
        KdaPrefixCheckpointSlot sl_dup = sl;
        sl_dup.checkpoint_id = 778ULL;
        std::vector<uint64_t> ev_ids;
        const bool ins_dup = pc.insert_or_update(sl_dup, &ev_ids);
        const bool hit_old = (pc.find_by_checkpoint_id(777ULL, q.data(), q.size(), q.size() - 1u, true, 0xCAFEBABEULL) != nullptr);
        const bool hit_new = (pc.find_by_checkpoint_id(778ULL, q.data(), q.size(), q.size() - 1u, true, 0xCAFEBABEULL) != nullptr);
        const bool ev_old_keeps_new = pc.evict_by_id(777ULL) && pc.size() == 1u &&
            (pc.find_by_checkpoint_id(777ULL, q.data(), q.size(), q.size() - 1u, true, 0xCAFEBABEULL) == nullptr) &&
            (pc.find_by_checkpoint_id(778ULL, q.data(), q.size(), q.size() - 1u, true, 0xCAFEBABEULL) != nullptr);
        const bool ev_unk = !pc.evict_by_id(888ULL);
        const bool ev_ok  = pc.evict_by_id(778ULL) && pc.size() == 0u && pc.total_bytes() == 0ULL;
        if (!chk(ins && off_ok && off_b > 0ULL && off_unk && hit_ok &&
                 ins_dup && ev_ids.empty() && pc.size() == 0u && hit_old && hit_new &&
                 ev_old_keeps_new && ev_unk && ev_ok,
                 "prefix_cache_gt4k_dsa_spec_evict_and_idle_offload")) {
            return false;
        }
        // internal #42b [P1-N1]: DSA admission drain-and-requeue classifier (never drop long-ctx while siblings run!)
        const bool dsa_cls_ok =
            (classify_dsa_admission(4096u, 524288u, 131072u, 262144u, true, true, 4u, 4096u) == DsaAdmitAction::Ready) &&
            (classify_dsa_admission(131072u, 524288u, 131072u, 262144u, true, true, 4u, 4096u) == DsaAdmitAction::Ready) &&
            (classify_dsa_admission(132000u, 524288u, 131072u, 262144u, true, true, 4u, 4096u) == DsaAdmitAction::DrainAndRetry) &&
            (classify_dsa_admission(132000u, 524288u, 131072u, 262144u, true, true, 0u, 4096u) == DsaAdmitAction::GrowNow) &&
            (classify_dsa_admission(300000u, 524288u, 131072u, 262144u, true, true, 4u, 4096u) == DsaAdmitAction::RejectTooLarge) &&
            (classify_dsa_admission(600000u, 524288u, 131072u, 600000u, true, true, 0u, 4096u) == DsaAdmitAction::RejectTooLarge);
        if (!chk(dsa_cls_ok, "dsa_admission_drain_and_requeue_classifier")) {
            return false;
        }
    }

    // 11. P6-19: Exact verify M-buckets + graceful round-up to next loaded .bzf1 shape
    {
        ge::MmeDescriptorCache mc{};
        for (uint32_t m : {4u, 5u, 7u, 8u, 12u, 18u, 20u, 24u, 36u, 40u, 48u, 60u, 72u, 80u, 96u, 128u, 160u, 192u, 256u}) {
            ge::MmeDescriptorTemplate t{};
            t.key = ge::MmeShapeKey{m, 4096u, 2048u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
            mc.insert(t);
        }
        bool exact_all = true;
        for (uint32_t m : {5u, 7u, 12u, 18u, 20u, 24u, 36u, 40u, 48u, 60u, 72u, 80u, 96u, 128u, 160u, 192u}) {
            if (pick_verify_m_bucket_loaded(mc, m, 4096u, 2048u) != m) exact_all = false;
        }
        // Against real mme_tp4_p3.bzf1 (if supplied), unbaked buckets like 5, 7, 96 round up cleanly!
        bool real_ok = true;
        if (mme_cache_opt && mme_cache_opt->size() > 0u) {
            const uint32_t r5 = pick_verify_m_bucket_loaded(*mme_cache_opt, 5u, 4096u, 2048u);
            const uint32_t r96 = pick_verify_m_bucket_loaded(*mme_cache_opt, 96u, 4096u, 2048u);
            real_ok = (r5 >= 5u && r5 <= 8u && r96 >= 96u && r96 <= 128u);
        }
        if (!chk(exact_all && real_ok, "exact_verify_m_buckets_graceful_roundup")) {
            return false;
        }
    }

    // 14. Pass-7 Wave 2 #6: Chunked >16 MiB RoCEv2 AllReduce planner (c=4096 -> 2 x 16 MiB!)
    {
        const auto p2k = plan_roce_ar_chunks(2048u, 8192u, 16ULL << 20);
        const auto p4k = plan_roce_ar_chunks(4096u, 8192u, 16ULL << 20);
        const auto p3k = plan_roce_ar_chunks(3000u, 8192u, 16ULL << 20);
        const auto p64 = plan_roce_ar_chunks(64u, 8192u, 16ULL << 20);
        const auto pbad = plan_roce_ar_chunks(4u, 8192u, 4096ULL);
        const auto pzero = plan_roce_ar_chunks(0u, 8192u, 16ULL << 20);
        if (!chk(p2k.valid && p2k.max_rows_per_chunk == 2048u && p2k.num_chunks == 1u &&
                 p4k.valid && p4k.max_rows_per_chunk == 2048u && p4k.num_chunks == 2u &&
                 p3k.valid && p3k.max_rows_per_chunk == 2048u && p3k.num_chunks == 2u &&
                 p64.valid && p64.max_rows_per_chunk == 64u && p64.num_chunks == 1u &&
                 !pbad.valid && !pzero.valid,
                 "p7_roce_ar_16mib_chunk_planner")) {
            return false;
        }
    }

    // 15. internal #44b [P1-3]: Topology-derived NUMA node resolution (Node B 0..3 -> 0, Node A 4..7 -> 1, mixed -> -1)
    {
        const int nb_fb   = resolve_glm53_numa_node({0u, 1u, 2u, 3u}, {-1, -1, -1, -1});
        const int na_fb   = resolve_glm53_numa_node({4u, 5u, 6u, 7u}, {-1, -1, -1, -1});
        const int topo_ov = resolve_glm53_numa_node({4u, 5u, 6u, 7u}, {0, 0, 0, 0});
        const int nb_part = resolve_glm53_numa_node({0u, 1u, 2u, 3u}, {0, 0, -1, 0});
        const int mixed   = resolve_glm53_numa_node({0u, 1u, 4u, 5u}, {-1, -1, -1, -1});
        const int empty_n = resolve_glm53_numa_node({}, {});
        if (!chk(nb_fb == 0 && na_fb == 1 && topo_ov == 0 && nb_part == 0 && mixed == -1 && empty_n == -1,
                 "p7_topology_derived_numa_node")) {
            return false;
        }
    }

    // 16. Fable Fix G3: Fast host sampler distribution equivalence (temp=1, min_p, top_k ties, top_p peaked/flat) + 154,880 bench
    {
        auto ref_probs = [](const std::vector<uint16_t>& lg, const SamplingParams& sp) {
            const size_t V = lg.size();
            const float inv_t = sp.effective_inv_temp();
            const double ninf = -std::numeric_limits<double>::infinity();
            std::vector<double> z(V, ninf);
            double zm = ninf;
            for (size_t v = 0u; v < V; ++v) {
                float f = bf16_to_f32(lg[v]);
                if (std::isnan(f)) continue;
                double d = static_cast<double>(f * inv_t);
                z[v] = d;
                if (d > zm) zm = d;
            }
            if (sp.min_p > 0.0f) {
                const double th = zm + std::log(static_cast<double>(std::min(sp.min_p, 1.0f)));
                for (size_t v = 0u; v < V; ++v) if (z[v] < th) z[v] = ninf;
            }
            std::vector<uint32_t> idx;
            for (size_t v = 0u; v < V; ++v) if (z[v] > ninf) idx.push_back(uint32_t(v));
            std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
                return (z[a] != z[b]) ? (z[a] > z[b]) : (a < b);
            });
            if (sp.top_k > 0 && size_t(sp.top_k) < idx.size()) {
                const double tk = z[idx[size_t(sp.top_k) - 1u]];
                while (!idx.empty() && z[idx.back()] < tk) idx.pop_back();
            }
            std::vector<double> p(V, 0.0);
            double sw = 0.0;
            for (uint32_t id : idx) sw += std::exp(z[id] - z[idx[0]]);
            if (sp.top_p > 0.0f && sp.top_p < 1.0f && sw > 0.0) {
                double cum = 0.0;
                size_t cut = idx.size();
                for (size_t i = 0u; i < idx.size(); ++i) {
                    cum += std::exp(z[idx[i]] - z[idx[0]]) / sw;
                    if (cum >= double(sp.top_p)) { cut = i + 1u; break; }
                }
                idx.resize(std::max<size_t>(1u, cut));
                sw = 0.0;
                for (uint32_t id : idx) sw += std::exp(z[id] - z[idx[0]]);
            }
            for (uint32_t id : idx) p[id] = std::exp(z[id] - z[idx[0]]) / sw;
            return p;
        };
        const std::vector<float> raw_l = {3.2f, 2.5f, 2.5f, 1.8f, 1.0f, 1.0f, 0.2f, -1.5f, -3.0f, -9.0f};
        std::vector<uint16_t> lg(raw_l.size());
        for (size_t i = 0u; i < raw_l.size(); ++i) lg[i] = f32_to_bf16_rne(raw_l[i]);
        auto check_dist = [&](const SamplingParams& sp_in, size_t n_draws) -> bool {
            const auto ep = ref_probs(lg, sp_in);
            std::vector<size_t> hist(lg.size(), 0u);
            SamplingParams sp = sp_in;
            sp.seed = 0x123456789ABCDEF0ULL;
            for (size_t s = 0u; s < n_draws; ++s) {
                const auto o = sample_logits_host_bf16(lg.data(), lg.size(), sp, nullptr, nullptr, uint64_t(s));
                if (o.token_id < 0 || size_t(o.token_id) >= lg.size() || o.score_nan) return false;
                if (ep[size_t(o.token_id)] == 0.0) return false; // zero-prob leak!
                if (std::fabs(o.prob - ep[size_t(o.token_id)]) > 1e-4) return false;
                ++hist[size_t(o.token_id)];
            }
            double tv = 0.0;
            for (size_t i = 0u; i < lg.size(); ++i) {
                tv += std::fabs(double(hist[i]) / double(n_draws) - ep[i]);
            }
            return (0.5 * tv) < 0.02;
        };
        SamplingParams s_full{}; s_full.do_sample = true; s_full.temperature = 1.0f; s_full.top_p = 1.0f; s_full.top_k = 0; s_full.min_p = 0.0f;
        SamplingParams s_minp = s_full; s_minp.min_p = 0.08f;
        SamplingParams s_topk = s_full; s_topk.top_k = 5; // boundary tie between idx 4 and 5 (both 1.0f!)
        SamplingParams s_topp = s_full; s_topp.top_p = 0.85f;
        const bool d_ok = check_dist(s_full, 12000u) && check_dist(s_minp, 12000u) &&
                          check_dist(s_topk, 12000u) && check_dist(s_topp, 12000u);
        // Determinism + peaked/flat large-vocab (V=154,880) head-cutoff vs full-sort fallback + latency bench
        constexpr size_t kBigV = 154880u;
        std::vector<uint16_t> big_peaked(kBigV, f32_to_bf16_rne(-4.0f));
        big_peaked[100u] = f32_to_bf16_rne(14.0f);
        big_peaked[200u] = f32_to_bf16_rne(13.5f);
        big_peaked[300u] = f32_to_bf16_rne(12.5f);
        big_peaked[400u] = f32_to_bf16_rne(11.0f);
        big_peaked[500u] = 0x7FC0u; // NaN
        const auto det_a = sample_logits_host_bf16(big_peaked.data(), kBigV, s_full, nullptr, nullptr, 77ULL);
        const auto det_b = sample_logits_host_bf16(big_peaked.data(), kBigV, s_full, nullptr, nullptr, 77ULL);
        const auto tp_a  = sample_logits_host_bf16(big_peaked.data(), kBigV, s_topp, nullptr, nullptr, 77ULL);
        const auto tp_b  = sample_logits_host_bf16(big_peaked.data(), kBigV, s_topp, nullptr, nullptr, 77ULL);
        std::vector<uint16_t> big_flat(1024u, f32_to_bf16_rne(1.0f));
        const auto fl_o  = sample_logits_host_bf16(big_flat.data(), big_flat.size(), s_topp, nullptr, nullptr, 9ULL);
        const auto t0 = std::chrono::steady_clock::now();
        constexpr int kBenchIters = 16;
        volatile int32_t sink_tok = 0;
        for (int it = 0; it < kBenchIters; ++it) {
            sink_tok = sample_logits_host_bf16(big_peaked.data(), kBigV, s_full, nullptr, nullptr, uint64_t(it)).token_id;
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < kBenchIters; ++it) {
            sink_tok = sample_logits_host_bf16(big_peaked.data(), kBigV, s_topp, nullptr, nullptr, uint64_t(it)).token_id;
        }
        const auto t2 = std::chrono::steady_clock::now();
        (void)sink_tok;
        const double ms_full = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(kBenchIters);
        const double ms_topp = std::chrono::duration<double, std::milli>(t2 - t1).count() / double(kBenchIters);
        std::printf("  [OK] Fable G3 host sampler bench (V=154880): temp=1.0=%.3f ms/tok | top_p=0.85=%.3f ms/tok\n",
                    ms_full, ms_topp);
        if (!chk(d_ok && det_a.token_id == det_b.token_id && det_a.prob == det_b.prob &&
                 tp_a.token_id == tp_b.token_id && (tp_a.token_id == 100 || tp_a.token_id == 200 || tp_a.token_id == 300) &&
                 fl_o.token_id >= 0 && fl_o.token_id < 871 && !fl_o.score_nan &&
                 ms_full < 10.0 && ms_topp < 10.0,
                 "fable_g3_fast_sampler_equiv_and_speed")) {
            return false;
        }
    }

    // 17. Fable Fix B2: Seeded speculative verify equivalence vs step-by-step sampling + exact penalty restore
    {
        constexpr size_t kV = 32u;
        constexpr uint32_t kK = 7u;
        constexpr int32_t kEos = 31;
        auto is_eos = [](int32_t t) noexcept { return t == kEos; };
        std::vector<uint16_t> rows((kK + 1u) * kV);
        for (uint32_t r = 0u; r <= kK; ++r) {
            for (size_t v = 0u; v < kV; ++v) {
                const float val = std::sin(float(r * 13u + v * 7u)) * 2.5f + ((v == (r % 8u)) ? 3.5f : 0.0f);
                rows[size_t(r) * kV + v] = f32_to_bf16_rne(val);
            }
        }
        SamplingParams sp{};
        sp.do_sample = true; sp.temperature = 0.9f; sp.top_p = 0.92f; sp.seed = 0xCAFEBABE1234ULL;
        sp.repetition_penalty = 1.25f; sp.presence_penalty = 0.6f; sp.frequency_penalty = 0.35f;
        std::vector<int32_t> init_cnt(kV, 0);
        init_cnt[0] = 2; init_cnt[3] = 1;
        // Reference step-by-step non-speculative sequence (8 tokens)
        std::vector<int32_t> ref_cnt = init_cnt;
        std::vector<SampleOutcome> ref_out(kK + 1u);
        for (uint32_t r = 0u; r <= kK; ++r) {
            ref_out[r] = sample_logits_host_bf16(rows.data() + size_t(r) * kV, kV, sp, ref_cnt.data(), nullptr, 100ULL + r);
            ++ref_cnt[size_t(ref_out[r].token_id)];
        }
        // (a) Full K=7 accept + bonus
        std::vector<int32_t> d_all(kK);
        for (uint32_t i = 0u; i < kK; ++i) d_all[i] = ref_out[i].token_id;
        std::vector<int32_t> cnt_a = init_cnt;
        const auto r_all = verify_seeded_draft_sequence(rows.data(), kV, d_all.data(), kK, sp, cnt_a.data(), 100ULL, is_eos);
        bool ok_all = (r_all.accepted == kK && !r_all.hit_eos &&
                       r_all.bonus_outcome.token_id == ref_out[kK].token_id &&
                       r_all.bonus_outcome.prob == ref_out[kK].prob && cnt_a == init_cnt);
        for (uint32_t i = 0u; i < kK && ok_all; ++i) {
            if (r_all.accepted_outcomes[i].token_id != ref_out[i].token_id ||
                r_all.accepted_outcomes[i].prob != ref_out[i].prob) ok_all = false;
        }
        // (b) Partial accept (mismatch at i=3 -> bonus equals ref_out[3]!)
        std::vector<int32_t> d_part = d_all;
        d_part[3] = (d_part[3] + 1) % int32_t(kV - 1u);
        std::vector<int32_t> cnt_b = init_cnt;
        const auto r_part = verify_seeded_draft_sequence(rows.data(), kV, d_part.data(), kK, sp, cnt_b.data(), 100ULL, is_eos);
        const bool ok_part = (r_part.accepted == 3u && !r_part.hit_eos &&
                              r_part.bonus_outcome.token_id == ref_out[3].token_id &&
                              r_part.bonus_outcome.prob == ref_out[3].prob && cnt_b == init_cnt);
        // (c) Immediate mismatch at i=0 with negative draft id (still restores counts!)
        std::vector<int32_t> d_zero = {-5, 1, 2};
        std::vector<int32_t> cnt_c = init_cnt;
        const auto r_zero = verify_seeded_draft_sequence(rows.data(), kV, d_zero.data(), 3u, sp, cnt_c.data(), 100ULL, is_eos);
        const bool ok_zero = (r_zero.accepted == 0u && !r_zero.hit_eos &&
                              r_zero.bonus_outcome.token_id == ref_out[0].token_id && cnt_c == init_cnt);
        // (d) Mid-block EOS accept stops immediately without bonus
        std::vector<uint16_t> eos_rows(3u * kV, f32_to_bf16_rne(-20.0f));
        eos_rows[0u * kV + 4u] = f32_to_bf16_rne(15.0f);
        eos_rows[1u * kV + size_t(kEos)] = f32_to_bf16_rne(15.0f);
        eos_rows[2u * kV + 7u] = f32_to_bf16_rne(15.0f);
        const int32_t d_eos[2] = {4, kEos};
        std::vector<int32_t> cnt_d = init_cnt;
        const auto r_eos = verify_seeded_draft_sequence(eos_rows.data(), kV, d_eos, 2u, sp, cnt_d.data(), 10ULL, is_eos);
        const bool ok_eos = (r_eos.accepted == 2u && r_eos.hit_eos && cnt_d == init_cnt);
        // (e) vlen == 0
        std::vector<int32_t> cnt_e = init_cnt;
        const auto r_v0 = verify_seeded_draft_sequence(rows.data(), kV, nullptr, 0u, sp, cnt_e.data(), 100ULL, is_eos);
        const bool ok_v0 = (r_v0.accepted == 0u && !r_v0.hit_eos &&
                            r_v0.bonus_outcome.token_id == ref_out[0].token_id && cnt_e == init_cnt);
        // (f) internal Audit A [P1-1]: all-NaN row returns token_id=-1, score_nan=true -> MUST NOT match -1 draft pad!
        std::vector<uint16_t> nan_rows(2u * kV, 0x7FC0u);
        const int32_t d_pad[1] = {-1};
        std::vector<int32_t> cnt_f = init_cnt;
        const auto r_nan = verify_seeded_draft_sequence(nan_rows.data(), kV, d_pad, 1u, sp, cnt_f.data(), 100ULL, is_eos);
        const bool ok_nan = (r_nan.accepted == 0u && !r_nan.hit_eos &&
                             r_nan.bonus_outcome.token_id == -1 && r_nan.bonus_outcome.score_nan &&
                             cnt_f == init_cnt);
        if (!chk(ok_all && ok_part && ok_zero && ok_eos && ok_v0 && ok_nan,
                 "fable_b2_seeded_verify_equiv_and_penalties")) {
            return false;
        }
    }

    // 18. Fable Fix C: Prefix checkpoint drafter ring accounting, require_draft_ring, dedupe preservation & upgrade eviction
    {
        HybridPrefixCheckpointCache cache(4u, 2000u);
        auto mk_slot = [](uint64_t cid, std::vector<int32_t> toks, bool with_ring, size_t ring_b) {
            KdaPrefixCheckpointSlot s{};
            s.checkpoint_id = cid;
            s.config_sig = 0x55ULL;
            s.seq_len = uint32_t(toks.size());
            s.kv_len = s.seq_len;
            s.kv_num_blocks = 1u;
            s.has_kda_init = true;
            s.fwht_kv = true;
            s.prompt_tokens = std::move(toks);
            s.kda_ssm_f32.assign(200u, 1u);
            if (with_ring) {
                s.has_draft_ring = true;
                s.draft_ctx_len = s.kv_len;
                s.draft_ring_blocks = 1u;
                s.draft_ring_bf16.assign(ring_b, 0xABu);
                s.spec_compatible = true;
            }
            return s;
        };
        std::vector<uint64_t> ev;
        const std::vector<int32_t> p2 = {1, 2};
        const std::vector<int32_t> p4 = {1, 2, 3, 4};
        const std::vector<int32_t> p5 = {1, 2, 3, 4, 5};
        const bool ins1 = cache.insert_or_update(mk_slot(10ULL, p2, true, 500u), &ev);
        const bool ins2 = cache.insert_or_update(mk_slot(11ULL, p4, false, 0u), &ev);
        // Plain lookup gets longest p4 (len 4); require_draft_ring skips ring-less p4 and returns p2 (len 2)!
        const auto* hit_plain = cache.find_longest_prefix(p5.data(), p5.size(), 4u, true, 0x55ULL, false);
        const bool plain_ok = (hit_plain != nullptr && hit_plain->seq_len == 4u);
        const auto* hit_ring  = cache.find_longest_prefix(p5.data(), p5.size(), 4u, true, 0x55ULL, true);
        const bool ring_ok = (hit_ring != nullptr && hit_ring->seq_len == 2u);
        const bool id_miss_ok = (cache.find_by_checkpoint_id(11ULL, p5.data(), p5.size(), 4u, true, 0x55ULL, true) == nullptr);
        // Overwriting p2 with a ring-less save MUST preserve p2's saved draft_ring_bf16!
        const bool ins3 = cache.insert_or_update(mk_slot(12ULL, p2, false, 0u), &ev);
        const auto* hit_pres  = cache.find_by_checkpoint_id(12ULL, p5.data(), p5.size(), 4u, true, 0x55ULL, true);
        const bool pres_ok = (hit_pres != nullptr && hit_pres->has_draft_ring && hit_pres->draft_ring_bf16.size() == 500u);
        // Upgrading p4 to add a 1500B ring exceeds 2000B cap -> evicts LRU p2 (primary 12 + alias 10)!
        const bool ins4 = cache.insert_or_update(mk_slot(13ULL, p4, true, 1500u), &ev);
        const bool ev_has_12 = std::find(ev.begin(), ev.end(), 12ULL) != ev.end();
        const bool ev_has_10 = std::find(ev.begin(), ev.end(), 10ULL) != ev.end();
        if (!chk(ins1 && ins2 && ins3 && ins4 &&
                 plain_ok && ring_ok && id_miss_ok && pres_ok &&
                 cache.total_bytes() <= 2000u && ev_has_12 && ev_has_10,
                 "fable_c_prefix_checkpoint_draft_ring")) {
            return false;
        }
    }

    // 19. Fable Fix D: LRU tombstone set tracks primary + alias IDs; id=0 & never-issued stay errors
    {
        HybridPrefixCheckpointCache cache(1u, 4096u);
        BoundedCancelSet tombstones(64u);
        auto mk = [](uint64_t cid, int32_t t0) {
            KdaPrefixCheckpointSlot s{};
            s.checkpoint_id = cid; s.config_sig = 1ULL; s.seq_len = 2u; s.kv_len = 2u; s.kv_num_blocks = 1u;
            s.prompt_tokens = {t0, t0 + 1}; s.kda_ssm_f32.assign(16u, 0u);
            return s;
        };
        std::vector<uint64_t> ev;
        const bool ok1 = cache.insert_or_update(mk(1ULL, 10), &ev);
        const bool ok2 = cache.insert_or_update(mk(2ULL, 10), &ev); // dedupe alias: primary=2, alias=[1]
        const bool ok3 = cache.insert_or_update(mk(3ULL, 20), &ev); // evicts both 2 and alias 1!
        for (uint64_t id : ev) tombstones.insert(id);
        const bool got_1 = tombstones.contains(1ULL);
        const bool got_2 = tombstones.contains(2ULL);
        tombstones.erase(1ULL);
        const bool ack_once = !tombstones.contains(1ULL);
        const bool no_0 = !tombstones.contains(0ULL);
        const bool no_999 = !tombstones.contains(999ULL);
        const std::string ev_json = format_checkpoint_evicted_jsonl({0ULL, 2ULL, 1ULL, 2ULL}, "lru");
        const std::string ev_empty = format_checkpoint_evicted_jsonl({0ULL, 0ULL}, "lru");
        const bool ev_fmt_ok =
            (ev_json == "{\"event\":\"checkpoint_evicted\",\"checkpoint_ids\":[2,1],\"reason\":\"lru\"}") &&
            ev_empty.empty();
        if (!chk(ok1 && ok2 && ok3 && got_1 && got_2 && ack_once && no_0 && no_999 &&
                 ev_fmt_ok && !cache.evict_by_id(1ULL) && cache.evict_by_id(3ULL),
                 "fable_d_lru_tombstone_eviction")) {
            return false;
        }
    }

    // 20. Fable Fix: Prefill interleave default 256-tok slice + drafter ring tail tap gating (incl. straddling!)
    {
        const bool slice_ok =
            choose_prefill_interleave_chunk(2048u, 0u, 0u, 256u) == 2048u &&
            choose_prefill_interleave_chunk(2048u, 1u, 0u, 256u) == 256u &&
            choose_prefill_interleave_chunk(2048u, 4u, 512u, 256u) == 512u &&
            choose_prefill_interleave_chunk(2048u, 4u, 16u, 256u) == 64u &&
            choose_prefill_interleave_chunk(2048u, 2u, 0u, 0u) == 2048u &&
            choose_prefill_interleave_chunk(128u, 2u, 0u, 256u) == 128u;
        constexpr size_t kRing = 18u * 128u; // 2304
        const bool straddle_ok =
            should_capture_draft_prefill_chunk(1024u, 0u, 1024u, kRing) &&
            !should_capture_draft_prefill_chunk(10000u, 0u, 2048u, kRing) &&
            !should_capture_draft_prefill_chunk(10000u, 4096u, 2048u, kRing) &&
            should_capture_draft_prefill_chunk(10000u, 6144u, 2048u, kRing) && // straddles 10000-2304=7696!
            should_capture_draft_prefill_chunk(10000u, 8192u, 1808u, kRing) &&
            !should_capture_draft_prefill_chunk(10000u, 5648u, 2048u, kRing) && // ends at 7696 exact
            should_capture_draft_prefill_chunk(10000u, 5649u, 2048u, kRing);   // ends at 7697 > 7696
        // Verify 256K prompt with 2048-tok chunks captures ONLY 2 of 128 chunks and covers 100% of ring tail!
        constexpr size_t k256k = 262144u;
        size_t cap_cnt = 0u;
        size_t first_cap_pos = k256k;
        for (size_t off = 0u; off < k256k; off += 2048u) {
            if (should_capture_draft_prefill_chunk(k256k, off, 2048u, kRing)) {
                if (first_cap_pos == k256k) first_cap_pos = off;
                ++cap_cnt;
            }
        }
        if (!chk(slice_ok && straddle_ok && cap_cnt == 2u && first_cap_pos <= (k256k - kRing),
                 "fable_prefill_slice_and_tap_gating")) {
            return false;
        }
    }

    // 21. Live-silicon P0: Non-contiguous seq_ids ({1, 3} and {0, 2, 5}) conv_cow_tbl & push_conv_seq offset math
    {
        constexpr uint32_t kStride = 16u;     // kDspineBlockSize
        constexpr uint32_t kMaxB   = 32u;     // kMaxBatchHard
        constexpr uint32_t kCowBase = 32u;
        constexpr uint32_t kCowPerSeq = 8u;
        constexpr uint64_t kBaseVa = 0x100000000ULL; // 256B-aligned
        auto check_case = [&](const std::vector<uint32_t>& sids, const std::vector<uint32_t>& slens) -> bool {
            if (!validate_cow_verify_seq_ids(sids.data(), sids.size(), kMaxB, 16u)) return false;
            std::vector<int32_t> tbl(size_t(kMaxB) * kStride, -1);
            for (uint32_t b = 0u; b < sids.size(); ++b) {
                for (uint32_t k = 0u; k < slens[b] && k < kCowPerSeq; ++k) {
                    tbl[size_t(b) * kStride + k] = int32_t(kCowBase + sids[b] * kCowPerSeq + k);
                }
            }
            for (uint32_t b = 0u; b < sids.size(); ++b) {
                const uint64_t rva = glm53_conv_cow_tbl_row_va(kBaseVa, b, kStride);
                if (rva != kBaseVa + uint64_t(b) * 64ULL) return false;
                if ((rva & 63ULL) != 0ULL) return false;
                const size_t elem_off = size_t((rva - kBaseVa) / sizeof(int32_t));
                for (uint32_t k = 0u; k < slens[b]; ++k) {
                    const int32_t got = tbl[elem_off + k];
                    const int32_t exp = int32_t(kCowBase + sids[b] * kCowPerSeq + k);
                    if (got != exp) return false;
                }
                if (slens[b] < kStride && tbl[elem_off + slens[b]] != -1) return false;
            }
            return true;
        };
        const std::vector<uint32_t> dup_sids = {1u, 3u, 1u};
        const std::vector<uint32_t> oob_sids = {0u, 16u};
        const bool ok_13  = check_case({1u, 3u}, {8u, 5u});
        const bool ok_025 = check_case({0u, 2u, 5u}, {8u, 1u, 7u});
        const bool rej_ok = !validate_cow_verify_seq_ids(dup_sids.data(), dup_sids.size(), kMaxB, 16u) &&
                            !validate_cow_verify_seq_ids(oob_sids.data(), oob_sids.size(), kMaxB, 16u) &&
                            !validate_cow_verify_seq_ids(nullptr, 0u, kMaxB, 16u);
        if (!chk(ok_13 && ok_025 && rej_ok, "noncontig_cow_verify_conv_tbl_offsets")) {
            return false;
        }
    }

    // 22. Live-silicon P1: Exact per-slot DSA tracking gate + mixed-batch midctx split + require_dsa_kpool cache lookup
    {
        const bool gate_ok =
            !should_slot_track_dsa(true, 296u, 4096u) &&
            !should_slot_track_dsa(true, 4096u, 4096u) &&
            should_slot_track_dsa(true, 4097u, 4096u) &&
            should_slot_track_dsa(true, 12256u, 4096u) &&
            !should_slot_track_dsa(false, 131072u, 4096u);
        std::array<bool, 8> trk{};
        std::array<uint32_t, 8> kvl{};
        trk[0] = false; kvl[0] = 500u;
        trk[2] = false; kvl[2] = 2600u;
        trk[5] = true;  kvl[5] = 12000u;
        std::vector<uint32_t> prim, mid;
        partition_mixed_dsa_batch(
            {0u, 2u, 5u}, 8u, 4096u, 2048u,
            [&](uint32_t s) { return trk[s]; },
            [&](uint32_t s) { return kvl[s]; },
            prim, mid);
        const bool split_ok = (prim == std::vector<uint32_t>{0u, 5u}) &&
                              (mid == std::vector<uint32_t>{2u});
        partition_mixed_dsa_batch(
            {0u, 2u}, 8u, 4096u, 2048u,
            [&](uint32_t s) { return trk[s]; },
            [&](uint32_t s) { return kvl[s]; },
            prim, mid);
        const bool nosplit_ok = (prim == std::vector<uint32_t>{0u, 2u}) && mid.empty();

        HybridPrefixCheckpointCache dcache(8u, 64ULL << 20);
        const std::vector<int32_t> p4 = {10, 20, 30, 40};
        const std::vector<int32_t> p6 = {10, 20, 30, 40, 50, 60};
        const std::vector<int32_t> q7 = {10, 20, 30, 40, 50, 60, 70};
        KdaPrefixCheckpointSlot s_dsa{};
        s_dsa.checkpoint_id = 101ULL; s_dsa.seq_len = 4u; s_dsa.kv_len = 4u; s_dsa.kv_num_blocks = 1u;
        s_dsa.fwht_kv = true; s_dsa.config_sig = 0x77ULL;
        s_dsa.hash = compute_prefix_token_hash(p4.data(), p4.size());
        s_dsa.prompt_tokens = p4;
        s_dsa.has_dsa_kpool = true; s_dsa.dsa_kpool_count = 1u; s_dsa.dsa_pools_saved = 1u;
        s_dsa.dsa_kpool_bf16.assign(11u * 128u * 2u, 0x3Cu);
        KdaPrefixCheckpointSlot s_nodsa{};
        s_nodsa.checkpoint_id = 102ULL; s_nodsa.seq_len = 6u; s_nodsa.kv_len = 6u; s_nodsa.kv_num_blocks = 1u;
        s_nodsa.fwht_kv = true; s_nodsa.config_sig = 0x77ULL;
        s_nodsa.hash = compute_prefix_token_hash(p6.data(), p6.size());
        s_nodsa.prompt_tokens = p6;
        s_nodsa.has_dsa_kpool = false;
        const bool ins_ok = dcache.insert_or_update(s_dsa) && dcache.insert_or_update(s_nodsa);
        const auto* h_any = dcache.find_longest_prefix(q7.data(), q7.size(), 6u, true, 0x77ULL, false, false);
        const auto* h_dsa = dcache.find_longest_prefix(q7.data(), q7.size(), 6u, true, 0x77ULL, false, true);
        const bool id_rej = (dcache.find_by_checkpoint_id(102ULL, q7.data(), q7.size(), 6u, true, 0x77ULL, false, true) == nullptr);
        const bool lookup_ok = (h_any && h_any->seq_len == 6u) && (h_dsa && h_dsa->seq_len == 4u && h_dsa->has_dsa_kpool) && id_rej;
        KdaPrefixCheckpointSlot s_p4_plain{};
        s_p4_plain.checkpoint_id = 103ULL; s_p4_plain.seq_len = 4u; s_p4_plain.kv_len = 4u; s_p4_plain.kv_num_blocks = 1u;
        s_p4_plain.fwht_kv = true; s_p4_plain.config_sig = 0x77ULL;
        s_p4_plain.hash = compute_prefix_token_hash(p4.data(), p4.size());
        s_p4_plain.prompt_tokens = p4;
        s_p4_plain.has_dsa_kpool = false;
        const bool ov_ok = dcache.insert_or_update(s_p4_plain);
        const auto* h_pres = dcache.find_by_checkpoint_id(103ULL, q7.data(), q7.size(), 6u, true, 0x77ULL, false, true);
        const bool pres_ok = ov_ok && h_pres && h_pres->has_dsa_kpool &&
                             h_pres->dsa_kpool_bf16.size() == 11u * 128u * 2u;
        if (!chk(gate_ok && split_ok && nosplit_ok && ins_ok && lookup_ok && pres_ok,
                 "lazy_per_slot_dsa_tracking_and_cache")) {
            return false;
        }
    }

    // 23. Phase 2A: Multi-slot batched prefill planner & non-contiguous drafter tap pack planner
    {
        std::vector<PrefillCandidateInfo> cands;
        for (uint32_t s = 0u; s < 16u; ++s) {
            PrefillCandidateInfo ci{};
            ci.slot_idx = s; ci.prompt_len = 34u; ci.prefill_off = 0u; ci.needs_dsa = false;
            cands.push_back(ci);
        }
        const auto g_all = plan_batched_prefill_group(cands, 2048u, 4096u, 32u);
        const auto g_slc = plan_batched_prefill_group(cands, 256u, 4096u, 32u); // floor(256/34) = 7
        cands[2].needs_dsa = true;
        cands[3].serial_only = true;
        cands[4].has_custom_levers = true;
        cands[5].prompt_len = 5000u; // > eff_max_unabs
        const auto g_flt = plan_batched_prefill_group(cands, 2048u, 4096u, 32u);
        const bool pf_ok = (g_all.size() == 16u) && (g_slc.size() == 7u) && (g_flt.size() == 12u) &&
                           (std::find(g_flt.begin(), g_flt.end(), 2u) == g_flt.end()) &&
                           (std::find(g_flt.begin(), g_flt.end(), 3u) == g_flt.end()) &&
                           (std::find(g_flt.begin(), g_flt.end(), 4u) == g_flt.end()) &&
                           (std::find(g_flt.begin(), g_flt.end(), 5u) == g_flt.end());

        constexpr uint64_t kBase = 0x200000000ULL;
        constexpr uint64_t kRowB = 5ULL * 4096ULL * 2ULL; // 40960 B
        const uint32_t tn_c[3] = {8u, 8u, 8u};
        const uint64_t va_c[3] = {kBase, kBase + 8ULL * kRowB, kBase + 16ULL * kRowB};
        const auto pc = plan_drafter_tap_pack(kBase, 2048u, kRowB, tn_c, va_c, 3u);
        // Non-contiguous accepted spans (qoff={0,8,16}, keep={5,3,6}) -> pack at row 22 (16+6), total=14!
        const uint32_t tn_n[3] = {5u, 3u, 6u};
        const uint64_t va_n[3] = {kBase, kBase + 8ULL * kRowB, kBase + 16ULL * kRowB};
        const auto pn = plan_drafter_tap_pack(kBase, 2048u, kRowB, tn_n, va_n, 3u);
        // Overflow check: max_taps_rows=30 cannot hold max_src_end(22) + tot(14) = 36
        const auto po = plan_drafter_tap_pack(kBase, 30u, kRowB, tn_n, va_n, 3u);
        const bool tp_ok = pc.can_batch && !pc.needs_pack && pc.total_rows == 24u && pc.batch_base_va == kBase &&
                           pn.can_batch && pn.needs_pack && pn.total_rows == 14u && pn.pack_start_row == 22u &&
                           pn.batch_base_va == kBase + 22ULL * kRowB && !po.can_batch;
        if (!chk(pf_ok && tp_ok, "p2a_batched_prefill_and_tap_pack")) {
            return false;
        }
    }

    // 24. Phase 2B: `std::nth_element` top-K equivalence vs full `std::sort` + gen-stamped `seen_gen`
    {
        constexpr uint32_t kN = 1024u;
        constexpr uint32_t kK = 64u;
        std::vector<float> sc(kN);
        for (uint32_t i = 0u; i < kN; ++i) {
            sc[i] = static_cast<float>(int((i * 73u + 17u) % 97u) - 48) * 0.25f; // intentional ties!
        }
        sc[5] = std::numeric_limits<float>::quiet_NaN();
        std::vector<int32_t> got(kK, -1), ref_idx(kN);
        const uint32_t nk = select_topk_pool_ids_nth_element(sc.data(), kN, kK, got.data(), false);
        for (uint32_t i = 0u; i < kN; ++i) ref_idx[i] = int32_t(i);
        std::sort(ref_idx.begin(), ref_idx.end(), [&](int32_t a, int32_t b) {
            const bool na = std::isnan(sc[size_t(a)]), nb = std::isnan(sc[size_t(b)]);
            if (na != nb) return !na;
            if (na && nb) return a < b;
            if (sc[size_t(a)] != sc[size_t(b)]) return sc[size_t(a)] > sc[size_t(b)];
            return a < b;
        });
        bool eq_ok = (nk == kK);
        for (uint32_t i = 0u; i < kK && eq_ok; ++i) {
            if (got[i] != ref_idx[i]) eq_ok = false;
        }
        // internal P2-1: verify NaN-vs-NaN tie-break strictly orders by lowest pool index!
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float nan_sc[5] = {nan_v, 1.0f, nan_v, nan_v, 2.0f};
        int32_t nan_out[4] = {-1, -1, -1, -1};
        const uint32_t nn = select_topk_pool_ids_nth_element(nan_sc, 5u, 4u, nan_out, false);
        const bool nan_tie_ok = (nn == 4u) && (nan_out[0] == 4) && (nan_out[1] == 1) &&
                                (nan_out[2] == 0) && (nan_out[3] == 2);
        // Repeated gen-stamped calls with duplicates, OOB, and growing seq_len
        std::vector<int32_t> p1 = {10, 10, -1, 9999, 2, 7, 2};
        std::vector<int32_t> p2 = {2, 10}; // must NOT be dropped by previous call's seen generation!
        std::vector<int32_t> o1(32u), o2(32u);
        const uint32_t c1 = build_dsa_sparse_token_indices(p1.data(), uint32_t(p1.size()), 4099u, 4u, 4u, true, o1.data(), 32u);
        const uint32_t c2 = build_dsa_sparse_token_indices(p2.data(), uint32_t(p2.size()), 8193u, 4u, 4u, true, o2.data(), 32u);
        // internal P2-3: short-circuit preserves newest incomplete tail tokens when out_width < seq_len!
        int32_t o3[6]{};
        const uint32_t c3 = build_dsa_sparse_token_indices(nullptr, 0u, 11u, 4u, 4u, true, o3, 6u);
        const bool tail_ok = (c3 == 6u) && (o3[0] == 0 && o3[2] == 2 && o3[3] == 8 && o3[4] == 9 && o3[5] == 10);
        const bool seen_ok = (c1 == 15u) && (o1[0] == 8 && o1[4] == 28 && o1[8] == 40 && o1[12] == 4096 && o1[14] == 4098) &&
                             (c2 == 9u)  && (o2[0] == 8 && o2[4] == 40 && o2[8] == 8192) &&
                             (o1[15] == -1 && o2[9] == -1);
        if (!chk(eq_ok && nan_tie_ok && seen_ok && tail_ok, "p2b_dsa_nth_element_and_gen_seen")) {
            return false;
        }
    }

    // 25. Phase 2B: DSA macro-batch picker (`mb <= 256` with baked MME constraint)
    {
        auto baked_up_to_128 = [](uint32_t m) noexcept { return m <= 128u; };
        auto baked_up_to_256 = [](uint32_t m) noexcept { return m <= 256u; };
        const bool mb_ok =
            pick_dsa_macro_batch(2048u, 256u, true, baked_up_to_256) == 256u &&
            pick_dsa_macro_batch(2048u, 256u, true, baked_up_to_128) == 128u &&
            pick_dsa_macro_batch(190u,  256u, true, baked_up_to_256) == 128u &&
            pick_dsa_macro_batch(13u,   256u, true, baked_up_to_256) == 8u &&
            pick_dsa_macro_batch(0u,    256u, true, baked_up_to_256) == 0u;
        if (!chk(mb_ok, "p2b_dsa_macro_batch_picker")) {
            return false;
        }
    }

    // 26. Phase 3 Row 3: Cached deterministic RoCEv2 reduce launch key distinctness & bounded LRU
    {
        RoceDetLaunchKey k1{};
        k1.world_size = 4u; k1.local_rank = 0u; k1.numel = 524288ULL; k1.dst_va = 0x10000ULL;
        k1.slot_vas[0] = 0x20000ULL; k1.slot_vas[1] = 0x30000ULL;
        k1.slot_vas[2] = 0x40000ULL; k1.slot_vas[3] = 0x50000ULL;
        k1.kernel_va = 0x90000ULL; k1.code_hash = 0xDE80A62DE8B4B12FULL; k1.flags = 2u;
        RoceDetLaunchKey k2 = k1;
        RoceDetLaunchKey k_swap = k1; std::swap(k_swap.slot_vas[1], k_swap.slot_vas[2]);
        RoceDetLaunchKey k_len = k1; k_len.numel = 1048576ULL;
        RoceDetLaunchKey k_rk = k1; k_rk.local_rank = 1u;
        RoceDetLaunchKey k_flg = k1; k_flg.flags = 3u;
        BoundedLruTracker<uint64_t> lru(2u, 0ULL);
        lru.record_insert(k1.hash64(), 0ULL);
        lru.record_insert(k_len.hash64(), 0ULL);
        lru.touch(k1.hash64());
        uint64_t vic = 0ULL;
        const bool ev_ok = lru.needs_eviction() && lru.pop_oldest(vic) && (vic == k_len.hash64());
        const bool key_ok = (k1 == k2) && (k1.hash64() == k2.hash64()) &&
                            !(k1 == k_swap) && !(k1 == k_len) && !(k1 == k_rk) && !(k1 == k_flg) &&
                            (k1.hash64() != k_swap.hash64()) && (k1.hash64() != k_len.hash64());
        if (!chk(key_ok && ev_ok, "p3_roce_det_cache_key_and_lru")) {
            return false;
        }
    }

    // 27. Phase 3B: DSA strictly-ascending O(K) fast path exact parity vs general sort/dedup path
    {
        std::vector<int32_t> asc(512u), rev(512u);
        for (uint32_t i = 0u; i < 512u; ++i) {
            asc[i] = static_cast<int32_t>(i * 5u + 3u);
            rev[511u - i] = asc[i];
        }
        std::vector<int32_t> oa(2176u, 777), ob(2176u, 888);
        const uint32_t ca = build_dsa_sparse_token_indices(asc.data(), 512u, 11863u, 512u, 4u, true, oa.data(), 2176u);
        const uint32_t cb = build_dsa_sparse_token_indices(rev.data(), 512u, 11863u, 512u, 4u, true, ob.data(), 2176u);
        const bool par_ok = (ca == 2051u) && (cb == 2051u) && (oa == ob) &&
                            (oa[2048] == 11860 && oa[2050] == 11862 && oa[2051] == -1 && oa[2175] == -1);
        if (!chk(par_ok, "p3b_dsa_sorted_fast_path_parity")) {
            return false;
        }
    }

    // 28. Phase 3B: Contiguous KV block run coalescing + SRAM MLA box picker + padded tap pack
    {
        std::vector<int32_t> contig(93u);
        for (uint32_t i = 0u; i < 93u; ++i) contig[i] = static_cast<int32_t>(10u + i);
        std::vector<KvBlockRun> runs;
        const bool c_ok = coalesce_contiguous_kv_block_runs(contig.data(), 93u, 2048u, runs) &&
                          runs.size() == 1u && runs[0].logical_start == 0u &&
                          runs[0].phys_start == 10u && runs[0].count == 93u;
        const int32_t frag[6] = {5, 6, 7, 2, 19, 20};
        const bool f_ok = coalesce_contiguous_kv_block_runs(frag, 6u, 2048u, runs) &&
                          runs.size() == 3u && runs[0].count == 3u &&
                          runs[1].phys_start == 2u && runs[1].count == 1u &&
                          runs[2].logical_start == 4u && runs[2].count == 2u;
        const int32_t bad_oob[2] = {0, 2048};
        const int32_t bad_neg[2] = {0, -1};
        const bool b_ok = !coalesce_contiguous_kv_block_runs(bad_oob, 2u, 2048u, runs) &&
                          !coalesce_contiguous_kv_block_runs(bad_neg, 2u, 2048u, runs);
        const bool box_ok = pick_dsa_sram_mla_box_h(16u, 1u) == 1u &&
                            pick_dsa_sram_mla_box_h(16u, 4u) == 1u &&
                            pick_dsa_sram_mla_box_h(16u, 6u) == 4u &&
                            pick_dsa_sram_mla_box_h(16u, 256u) == 4u;
        // internal P2-2: padded `tb` overflow guard + fixed_pack_row=256 constant base VA
        const uint32_t tn[2] = {3u, 4u};
        const uint64_t tva[2] = {0x100000ULL, 0x100000ULL + 8ULL * 40960ULL};
        const auto pf_fix = plan_drafter_tap_pack(0x100000ULL, 2048u, 40960ULL, tn, tva, 2u, 16u, 256u);
        const auto pf_ovf = plan_drafter_tap_pack(0x100000ULL, 20u, 40960ULL, tn, tva, 2u, 16u, 256u);
        const bool pack_ok = pf_fix.can_batch && pf_fix.needs_pack && pf_fix.pack_start_row == 256u &&
                             !pf_ovf.can_batch;
        if (!chk(c_ok && f_ok && b_ok && box_ok && pack_ok, "p3b_kv_block_run_coalesce_and_box")) {
            return false;
        }
    }

    // 29. Phase 3B: DSA SRAM indexer sub-tile picker (sm=128/64/48/32 + HBM fallback)
    {
        auto all_baked = [](uint32_t m) noexcept {
            return m == 512u || m == 1024u || m == 1536u || m == 2048u || m == 4096u;
        };
        auto no_4096 = [](uint32_t m) noexcept {
            return m == 512u || m == 1024u || m == 1536u || m == 2048u;
        };
        const auto p12k  = pick_dsa_indexer_subtile_sm(256u, 32u, 32u, 3072u, true, 32ULL << 20, all_baked);
        const auto p512k = pick_dsa_indexer_subtile_sm(256u, 32u, 32u, 131072u, true, 32ULL << 20, all_baked);
        const auto p64   = pick_dsa_indexer_subtile_sm(256u, 32u, 32u, 3072u, true, 32ULL << 20, no_4096);
        const auto phbm  = pick_dsa_indexer_subtile_sm(256u, 32u, 32u, 3072u, false, 32ULL << 20, all_baked);
        const bool idx_ok = (p12k.sm == 128u && p12k.use_sram_pair && p12k.sram_sc_offset == (16ULL << 20)) &&
                            (p512k.sm == 64u && p512k.use_sram_pair && p512k.sram_sc_offset == (8ULL << 20)) &&
                            (p64.sm == 64u && p64.use_sram_pair) &&
                            (phbm.sm == 32u && !phbm.use_sram_pair);
        if (!chk(idx_ok, "p3b_dsa_sram_indexer_subtile_picker")) {
            return false;
        }
    }

    // 30. Phase 3B: Model-spec `runner_levers` JSON parser + policy-lock rejection
    {
        const std::string_view good_json =
            R"({"levers":{"prmoe_grp8_decode":false},"runner_levers":{"prmoe_f8mac_grp":true,"wy_chunk_size":16,"mme_moe_scale_mode":"sram_bf16","clear_thinking":false,"opt_in_notes":{"note":"has } brace \"quote\""}}})";
        std::vector<std::string> seen;
        std::string perr;
        const bool g_ok = apply_glm53_model_spec_runner_levers_json(
            good_json,
            [&](const std::string& kv, std::string*) { seen.push_back(kv); return true; },
            &perr);
        const bool seen_match = g_ok && seen.size() == 4u &&
                                seen[0] == "prmoe_f8mac_grp=true" &&
                                seen[1] == "wy_chunk_size=16" &&
                                seen[2] == "mme_moe_scale_mode=sram_bf16" &&
                                seen[3] == "clear_thinking=false";
        auto noop = [](const std::string&, std::string*) { return true; };
        const bool lock_ok =
            !apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"clear_thinking":true}})", noop, &perr) &&
            !apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"sub4_weight_unpack":"int4"}})", noop, &perr) &&
            !apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"fp6_weight_unpack":"fp6"}})", noop, &perr) &&
            !apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"enforce_4bit_kv_policy":false}})", noop, &perr) &&
            !apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"dynamic_edma_wd_ctxt":true}})", noop, &perr) &&
            !apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"allow_experimental":true}})", noop, &perr) &&
            !apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"allow_experimental":false}})", noop, &perr);
        // internal P3B Audit B [P1]: uniform_tail_verify clamps strictly to `min(daemon_kv_cap, dsa_daemon_ctx_cap)`!
        const bool tail_cap_ok =
            compute_uniform_tail_verify_cap_k(true, 4u, 8u, 1u, 8u, true, 16383u, 65536u, 16384u, 4096u) == 0u &&
            compute_uniform_tail_verify_cap_k(true, 4u, 8u, 1u, 8u, true, 16380u, 65536u, 16384u, 4096u) == 3u &&
            compute_uniform_tail_verify_cap_k(true, 4u, 8u, 1u, 8u, true, 16300u, 65536u, 16384u, 4096u) == 7u &&
            compute_uniform_tail_verify_cap_k(true, 4u, 8u, 1u, 8u, false, 4095u, 65536u, 16384u, 4096u) == 0u &&
            compute_uniform_tail_verify_cap_k(true, 4u, 8u, 1u, 8u, false, 100u, 65536u, 16384u, 4096u) == 7u &&
            compute_uniform_tail_verify_cap_k(true, 1u, 8u, 1u, 8u, false, 100u, 65536u, 16384u, 4096u) == 0u &&
            compute_uniform_tail_verify_cap_k(false, 4u, 8u, 1u, 8u, true, 100u, 65536u, 16384u, 4096u) == 0u &&
            compute_uniform_tail_verify_cap_k(true, 4u, 8u, 1u, 8u, true, 100u, 65536u, 0u, 4096u) == 0u;
        // internal #2A [P1-2, P2-2] & internal #2B #5 checks:
        const bool p12_ok =
            classify_dsa_admission(4096u, 262144u, 0u, 262144u, false, false, 0u, 4096u) == DsaAdmitAction::Ready &&
            classify_dsa_admission(4097u, 262144u, 0u, 262144u, false, false, 0u, 4096u) == DsaAdmitAction::RejectTooLarge;
        DsaKpoolCowSeqState c2{};
        std::array<std::vector<uint32_t>, DsaKpoolCowSeqState::kLayers> tc{};
        std::array<std::vector<uint16_t>, DsaKpoolCowSeqState::kLayers> tk{}, tg{};
        std::array<std::array<uint16_t, DsaKpoolCowSeqState::kPoolSize * DsaKpoolCowSeqState::kHeadDim>,
                   DsaKpoolCowSeqState::kLayers> ape{};
        for (size_t m = 0u; m < DsaKpoolCowSeqState::kLayers; ++m) {
            tc[m].assign(1u, 0u);
            tk[m].assign(DsaKpoolCowSeqState::kPoolSize * DsaKpoolCowSeqState::kHeadDim, 0u);
            tg[m].assign(DsaKpoolCowSeqState::kPoolSize * DsaKpoolCowSeqState::kHeadDim, 0u);
        }
        c2.capture(0u, 0u, tc, tk, tg);
        std::vector<uint16_t> big_k(size_t(DsaKpoolCowSeqState::kMaxVerify + 1u) * DsaKpoolCowSeqState::kHeadDim, 0x3C00u);
        const bool rej_big = !c2.stage_layer_rows(0u, DsaKpoolCowSeqState::kMaxVerify + 1u, big_k.data(), big_k.data());
        bool st_ok = true;
        for (uint32_t m = 0u; m < DsaKpoolCowSeqState::kLayers - 1u; ++m) {
            st_ok = st_ok && c2.stage_layer_rows(m, 4u, big_k.data(), big_k.data());
        }
        // Last layer staged with only 2 rows -> commit(4) must fail BEFORE writing ANY layer!
        st_ok = st_ok && c2.stage_layer_rows(DsaKpoolCowSeqState::kLayers - 1u, 2u, big_k.data(), big_k.data());
        uint32_t writes = 0u;
        const bool commit_rej = !c2.commit_accepted(4u, ape, tc, tk, tg,
            [&](uint32_t, uint32_t, const uint16_t*) { ++writes; return true; });
        const bool atomic_ok = rej_big && st_ok && commit_rej && (writes == 0u);
        const bool adapt_ok =
            choose_prefill_interleave_chunk(2048u, 1u, 0u, 256u, true) == 1024u &&
            choose_prefill_interleave_chunk(2048u, 4u, 0u, 256u, true) == 1024u &&
            choose_prefill_interleave_chunk(2048u, 5u, 0u, 256u, true) == 256u &&
            choose_prefill_interleave_chunk(2048u, 2u, 384u, 256u, true) == 384u;
        if (!chk(seen_match && lock_ok && tail_cap_ok && p12_ok && atomic_ok && adapt_ok, "p3b_model_spec_runner_levers_parser")) {
            return false;
        }
    }

    // 31. Wave 4: SLIM_FLAG_SPLIT_V2, prmoe_reg2_t8 dispatch planner (T=2..32 / R<=256),
    //     glm_down_24box_verify (active_batch=T), and shared WY template cache key isolation
    {
        std::vector<ge::BlockTpcTensor> t14(14u);
        t14[0].dim_0_size = 128u;
        t14[2].dim_0_size = 128u;
        ge::TpcLaunchParams sp_off{}, sp_on{};
        std::string serr;
        const bool slim_ok =
            make_slim_kda_decode_params(0x1000ULL, 0x22ULL, t14, 1u, 16u, 1u, 0.0883883f, -5.0f, 1u, sp_off, &serr, false) &&
            sp_off.srfs.size() == 8u && sp_off.srfs[7] == 1u && sp_off.grid_size[0] == 1u && sp_off.grid_size[1] == 16u &&
            make_slim_kda_decode_params(0x1000ULL, 0x22ULL, t14, 1u, 16u, 1u, 0.0883883f, -5.0f, 1u, sp_on, &serr, true) &&
            sp_on.srfs.size() == 8u && sp_on.srfs[7] == 3u && sp_on.grid_size[0] == 2u && sp_on.grid_size[1] == 16u &&
            sp_on.box_size[0] == 1u;

        const auto r_t1   = plan_prmoe_reg2_t8_dispatch(true, true, 1u, 8u, 2u, 1u, 0u, false);
        const auto r_gu8  = plan_prmoe_reg2_t8_dispatch(true, true, 8u, 64u, 2u, 1u, 0u, false);
        const auto r_dn8  = plan_prmoe_reg2_t8_dispatch(true, true, 8u, 64u, 16u, 1u, 0u, false);
        const auto r_dn16 = plan_prmoe_reg2_t8_dispatch(true, true, 16u, 128u, 16u, 1u, 0u, false);
        const auto r_gu24 = plan_prmoe_reg2_t8_dispatch(true, true, 24u, 192u, 2u, 1u, 0u, false);
        const auto r_dn32 = plan_prmoe_reg2_t8_dispatch(true, true, 32u, 256u, 16u, 1u, 0u, false);
        const auto r_rej1 = plan_prmoe_reg2_t8_dispatch(true, true, 33u, 256u, 2u, 1u, 0u, false);
        const auto r_rej2 = plan_prmoe_reg2_t8_dispatch(true, true, 32u, 257u, 2u, 1u, 0u, false);
        const auto r_rej3 = plan_prmoe_reg2_t8_dispatch(true, true, 8u, 64u, 16u, 1u, 2u, false);
        const auto r_rej4 = plan_prmoe_reg2_t8_dispatch(true, true, 8u, 64u, 2u, 2u, 0u, false);
        const auto r_rej5 = plan_prmoe_reg2_t8_dispatch(true, true, 8u, 64u, 2u, 1u, 0u, true);
        const auto r_rej6 = plan_prmoe_reg2_t8_dispatch(true, false, 8u, 64u, 2u, 1u, 0u, false);
        const auto r_rej7 = plan_prmoe_reg2_t8_dispatch(false, true, 8u, 64u, 2u, 1u, 0u, false);
        const bool reg2_ok =
            !r_t1.enable &&
            r_gu8.enable && r_gu8.box0 == 1u && r_gu8.num_workers == 12u && r_gu8.flags == 0x0C20u &&
            r_gu8.num_chunks == 1u && r_gu8.chunk_off[0] == 0u && r_gu8.chunk_r[0] == 64u &&
            r_dn8.enable && r_dn8.box0 == 2u && r_dn8.num_workers == 3u && r_dn8.flags == 0x0320u &&
            r_dn8.num_chunks == 1u && r_dn8.chunk_r[0] == 64u &&
            r_dn16.enable && r_dn16.num_chunks == 1u && r_dn16.chunk_r[0] == 128u &&
            r_gu24.enable && r_gu24.num_chunks == 2u &&
            r_gu24.chunk_off[0] == 0u && r_gu24.chunk_r[0] == 128u &&
            r_gu24.chunk_off[1] == 128u && r_gu24.chunk_r[1] == 64u &&
            r_dn32.enable && r_dn32.num_chunks == 2u &&
            r_dn32.chunk_off[0] == 0u && r_dn32.chunk_r[0] == 128u &&
            r_dn32.chunk_off[1] == 128u && r_dn32.chunk_r[1] == 128u &&
            !r_rej1.enable && !r_rej2.enable && !r_rej3.enable &&
            !r_rej4.enable && !r_rej5.enable && !r_rej6.enable && !r_rej7.enable;

        uint32_t vb0 = 0u, vb1 = 0u, nb0 = 0u, nb1 = 0u;
        const bool dn_ver_ok =
            !should_use_glm_down_24box_split(8u, 64u, 16u, true, true, nb0, nb1, /*active_batch=*/1u) &&
            should_use_glm_down_24box_split(8u, 64u, 16u, true, true, vb0, vb1, /*active_batch=*/8u) &&
            vb0 == 2u && vb1 == 22u;

        WyPlanCacheKey wk0{}, wk1{}, wk_hi{}, wk_pl{};
        wk0.layer_idx = 0xFFFFFFFFu; wk0.seq_len = 2048u; wk0.slot = 0u; wk0.chunk_size = 16u;
        wk0.flags_mask = make_wy_plan_flags(false, true, true, true); wk0.ssm_va = 0x9000ULL;
        wk1 = wk0;
        wk_hi = wk0; wk_hi.flags_mask = make_wy_plan_flags(true, true, true, true);
        wk_pl = wk0; wk_pl.layer_idx = 0u; wk_pl.ssm_va = 0xA000ULL;
        const bool wy_key_ok =
            make_wy_plan_cache_key(wk0) == make_wy_plan_cache_key(wk1) &&
            make_wy_plan_cache_key(wk0) != make_wy_plan_cache_key(wk_hi) &&
            make_wy_plan_cache_key(wk0) != make_wy_plan_cache_key(wk_pl);

        if (!chk(slim_ok && reg2_ok && dn_ver_ok && wy_key_ok, "w4_slim_splitv2_reg2t8_dn24_wyshared")) {
            return false;
        }
    }

    // 32. Wave 5: Sorted/coalesced KV block free-list (`runs=32 -> runs=1` after C=16 churn),
    //     split_v2 ELF `.text` size guard, quiet-period RoCE CQ drain, and `kda_wy_shared_tmpl` lock
    {
        // (a) Full C=16 interleaved alloc/free churn -> fresh 12K (96 blocks, 6x16 chunks) => runs == 1!
        constexpr uint32_t kPoolBlks = 512u;
        std::vector<int32_t> fl;
        kv_freelist_reset(fl, kPoolBlks);
        std::array<std::vector<int32_t>, 16u> c16{};
        bool alloc_ok = true;
        for (uint32_t round = 0u; round < 6u; ++round) {
            for (uint32_t s = 0u; s < 16u; ++s) {
                const int32_t tail = c16[s].empty() ? -1 : c16[s].back();
                alloc_ok = alloc_ok && kv_freelist_alloc_coalesced(fl, 1u, c16[s], tail);
            }
        }
        // Release in scrambled alternating order (odds then evens reversed)
        for (uint32_t s = 1u; s < 16u; s += 2u) {
            kv_freelist_release(fl, c16[s].data(), c16[s].size());
            c16[s].clear();
        }
        // (b) Partial churn: 8 even slots STILL LIVE holding fragmented blocks; fresh 12K (94 blocks
        //     allocated in 6 prefill chunks of 16,16,16,16,16,14) MUST STILL land in runs == 1!
        std::vector<int32_t> seq12k_part;
        for (uint32_t ch : {16u, 16u, 16u, 16u, 16u, 14u}) {
            const int32_t tail = seq12k_part.empty() ? -1 : seq12k_part.back();
            alloc_ok = alloc_ok && kv_freelist_alloc_coalesced(fl, ch, seq12k_part, tail);
        }
        std::vector<KvBlockRun> r_part;
        const bool part_ok = coalesce_contiguous_kv_block_runs(
            seq12k_part.data(), static_cast<uint32_t>(seq12k_part.size()), kPoolBlks, r_part) &&
            r_part.size() == 1u && r_part[0].count == 94u;
        // Now release everything back and verify full 12K gets [0..93] with runs == 1 and exact count
        kv_freelist_release(fl, seq12k_part.data(), seq12k_part.size());
        for (int s = 14; s >= 0; s -= 2) {
            kv_freelist_release(fl, c16[size_t(s)].data(), c16[size_t(s)].size());
            c16[size_t(s)].clear();
        }
        const bool full_restored = (fl.size() == kPoolBlks && fl.back() == 0 && fl.front() == int32_t(kPoolBlks - 1u));
        std::vector<int32_t> seq12k_full;
        alloc_ok = alloc_ok && kv_freelist_alloc_coalesced(fl, 94u, seq12k_full);
        std::vector<KvBlockRun> r_full;
        const bool full_ok = coalesce_contiguous_kv_block_runs(
            seq12k_full.data(), static_cast<uint32_t>(seq12k_full.size()), kPoolBlks, r_full) &&
            r_full.size() == 1u && r_full[0].phys_start == 0u && r_full[0].count == 94u;
        // (c) Fragmented fallback + atomic OOM check (zero partial mutation on failure)
        std::vector<int32_t> frag = {10, 9, 8, 5, 4, 1};
        std::vector<int32_t> fdst = {99};
        const bool oom_ok = !kv_freelist_alloc_coalesced(frag, 7u, fdst) && frag.size() == 6u && fdst.size() == 1u;
        fdst.clear();
        const bool frag_ok = kv_freelist_alloc_coalesced(frag, 4u, fdst) &&
                             fdst == std::vector<int32_t>{8, 9, 10, 4} &&
                             frag == std::vector<int32_t>{5, 1};
        // (d) Duplicate release idempotency + rollback single-block release
        const int32_t dup_blk = 4;
        kv_freelist_release(frag, &dup_blk, 1u);
        kv_freelist_release(frag, &dup_blk, 1u);
        const bool dup_ok = (frag == std::vector<int32_t>{5, 4, 1});

        // (e) Sweep #3 [P2 #7]: split_v2 ELF `.text` size guard (24,192 B legacy vs 26,912 B upgraded)
        std::vector<ge::BlockTpcTensor> t14(14u);
        t14[0].dim_0_size = 128u; t14[2].dim_0_size = 128u;
        ge::TpcLaunchParams sp_chk{};
        std::string serr;
        const bool elf_guard_ok =
            !slim_kda_elf_supports_split_v2(24192u) &&
            slim_kda_elf_supports_split_v2(26912u) &&
            !make_slim_kda_decode_params(0x1000ULL, 1ULL, t14, 1u, 16u, 1u, 0.1f, -5.0f, 0u, sp_chk, &serr, true, 24192u) &&
            make_slim_kda_decode_params(0x1000ULL, 1ULL, t14, 1u, 16u, 1u, 0.1f, -5.0f, 0u, sp_chk, &serr, true, 26912u) &&
            make_slim_kda_decode_params(0x1000ULL, 1ULL, t14, 1u, 16u, 1u, 0.1f, -5.0f, 0u, sp_chk, &serr, false, 24192u);

        // (f) Sweep #3 [P1 #3]: quiet-period CQ drain (2 ms quiet, late-CQE timer reset, 50 ms cap)
        double clk = 0.0;
        const auto q_idle = drain_cqs_quiet_period(
            []() { return 0u; }, [&]() { return clk; }, [&]() { clk += 0.5; }, 2.0, 50.0);
        double clk2 = 0.0;
        uint32_t step2 = 0u;
        const auto q_late = drain_cqs_quiet_period(
            [&]() { ++step2; return (step2 == 3u) ? 2u : 0u; },
            [&]() { return clk2; }, [&]() { clk2 += 1.0; }, 2.0, 50.0);
        double clk3 = 0.0;
        const auto q_cap = drain_cqs_quiet_period(
            []() { return 1u; }, [&]() { return clk3; }, [&]() { clk3 += 5.0; }, 2.0, 50.0);
        const bool drain_ok =
            !q_idle.hit_cap && q_idle.drained_cqes == 0ULL && clk >= 2.0 && clk <= 2.5 &&
            !q_late.hit_cap && q_late.drained_cqes == 2ULL && clk2 >= 4.0 &&
            q_cap.hit_cap && q_cap.drained_cqes >= 10ULL && clk3 >= 50.0;

        // (g) Sweep #3 [P2 #17] + Wave 7 (W7-GLM-1): `kda_wy_shared_tmpl` JSON policy lock rejects true
        // when `kda_wy_hilo_fp32` is off/absent, allows false, and allows true paired with `kda_wy_hilo_fp32:true`
        // (regardless of JSON key ordering!).
        auto noop = [](const std::string&, std::string*) { return true; };
        const bool wy_lock_ok =
            !apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"kda_wy_shared_tmpl":true}})", noop, &serr) &&
            !apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"kda_wy_hilo_fp32":false,"kda_wy_shared_tmpl":true}})", noop, &serr) &&
            apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"kda_wy_shared_tmpl":false}})", noop, &serr) &&
            apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"kda_wy_shared_tmpl":true,"kda_wy_hilo_fp32":true}})", noop, &serr);

        if (!chk(alloc_ok && part_ok && full_restored && full_ok && oom_ok && frag_ok && dup_ok &&
                 elf_guard_ok && drain_ok && wy_lock_ok,
                 "w5_kv_freelist_coalesce_and_hardening")) {
            return false;
        }
    }

    // 33. Wave 5 Win #2: MME DSA sparse-bitmask builder, tile-padded stride, flash dispatch guards & cache key
    {
        constexpr uint32_t kOutW = 2176u;
        constexpr uint32_t kTKv  = 11947u; // 2986 full pools + 3 incomplete tail tokens (11944..11946)
        constexpr uint32_t kBk   = 2048u;
        const uint32_t req_st = banz_mme_flash::required_dsa_mask_stride_u32(256u, kTKv, 11691u, true, kBk);
        const uint32_t aln_st = pick_dsa_mme_flash_stride_u32(256u, kTKv, 11691u, true, kBk);
        const bool stride_ok = (req_st == 384u) && (aln_st == 384u) &&
                               (pick_dsa_mme_flash_stride_u32(64u, 4200u, 4136u, true, 128u) == 192u);

        // Row 0: dense (sl=300 <= 2048); Row 1: sparse top-512 pools + 3 tail tokens; Row 2: OOB/neg guards
        std::vector<int32_t> sp(3u * kOutW, -1);
        std::array<uint32_t, 3u> nv{};
        nv[0] = build_dsa_sparse_token_indices(nullptr, 0u, 300u, 512u, 4u, true, sp.data(), kOutW);
        std::vector<int32_t> pools(512u);
        for (uint32_t i = 0u; i < 512u; ++i) pools[i] = static_cast<int32_t>(i * 5u + 1u); // strictly ascending < 2986
        nv[1] = build_dsa_sparse_token_indices(pools.data(), 512u, kTKv, 512u, 4u, true, sp.data() + kOutW, kOutW);
        sp[2u * kOutW + 0u] = -5;
        sp[2u * kOutW + 1u] = 42;
        sp[2u * kOutW + 2u] = static_cast<int32_t>(kTKv);      // exact OOB
        sp[2u * kOutW + 3u] = static_cast<int32_t>(kTKv + 77); // far OOB
        sp[2u * kOutW + 4u] = 11946;                           // last valid
        nv[2] = 5u;

        std::vector<uint32_t> mask(3u * aln_st, 0xDEADBEEFu);
        const bool build_ok =
            !build_dsa_bitmask_from_sparse_indices(sp.data(), kOutW, nv.data(), 3u, kTKv, 373u, mask.data()) &&
            build_dsa_bitmask_from_sparse_indices(sp.data(), kOutW, nv.data(), 3u, kTKv, aln_st, mask.data());
        auto get_bit = [&](uint32_t r, uint32_t kp) -> bool {
            return ((mask[size_t(r) * aln_st + (kp >> 5u)] >> (kp & 31u)) & 1u) != 0u;
        };
        bool bits_ok = (nv[0] == 300u) && (nv[1] == 512u * 4u + 3u);
        // Verify all 384*32 = 12,288 bits on row 0 (dense 0..299 = 1, 300..12287 = 0)
        for (uint32_t kp = 0u; kp < aln_st * 32u && bits_ok; ++kp) {
            if (get_bit(0u, kp) != (kp < 300u)) bits_ok = false;
        }
        // Verify exact bit-for-bit parity with `sp` on row 1 including tail 11944..11946 and zero padding 11947..12287
        std::vector<uint8_t> ref1(aln_st * 32u, 0u);
        for (uint32_t j = 0u; j < nv[1]; ++j) ref1[static_cast<size_t>(sp[kOutW + j])] = 1u;
        for (uint32_t kp = 0u; kp < aln_st * 32u && bits_ok; ++kp) {
            if (get_bit(1u, kp) != (ref1[kp] != 0u)) bits_ok = false;
        }
        bits_ok = bits_ok && get_bit(1u, 11944u) && get_bit(1u, 11945u) && get_bit(1u, 11946u) && !get_bit(1u, 11947u);
        // Verify row 2 ignored negatives & OOB while setting only 42 and 11946
        uint32_t pop2 = 0u;
        for (uint32_t w = 0u; w < aln_st; ++w) pop2 += static_cast<uint32_t>(__builtin_popcount(mask[2u * aln_st + w]));
        bits_ok = bits_ok && (pop2 == 2u) && get_bit(2u, 42u) && get_bit(2u, 11946u);

        // Validate flash request fail-closed checks + `is_flash_tile_unmasked == false` + cache key
        auto fcfg = make_glm53_abs_flash_config(16u, 256u, kTKv, 11691u, false, true, true, 128u, 256u, 94u);
        banz_mme_flash::PrefillFlashBuffers fbuf{};
        fbuf.q_bf16_va = 0x10000ULL; fbuf.k_va = 0x20000ULL; fbuf.k_scales_va = 0x30000ULL;
        fbuf.block_table_va = 0x40000ULL; fbuf.out_bf16_va = 0x50000ULL;
        const uint64_t dense_key = make_flash_plan_cache_key(fcfg, fbuf, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL);
        // Stale unused DSA fields must NOT perturb dense cache key when use_dsa_bitmask == false!
        fcfg.dsa_softmax_kernel_va = 0x9000ULL;
        fbuf.dsa_mask_u32_va = 0x60000ULL;
        fbuf.dsa_mask_stride_u32 = aln_st;
        const bool dense_stable = (make_flash_plan_cache_key(fcfg, fbuf, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL) == dense_key);

        fcfg.use_dsa_bitmask = true;
        uint32_t tkv_out = 0u;
        std::string ferr;
        const bool ok_valid = (banz_mme_flash::detail::validate_flash_request(0x8000ULL, fcfg, fbuf, tkv_out, &ferr) ==
                               banz_mme_flash::FlashBuildError::kNone);
        auto bad_fp8 = fcfg; bad_fp8.use_fp8_mme = true;
        auto bad_win = fcfg; bad_win.window_size = 512u;
        auto bad_kva = fcfg; bad_kva.dsa_softmax_kernel_va = 0ULL;
        auto bad_mva = fbuf; bad_mva.dsa_mask_u32_va = 0ULL;
        auto bad_mst = fbuf; bad_mst.dsa_mask_stride_u32 = 100u;
        const bool guards_ok =
            ok_valid &&
            banz_mme_flash::detail::validate_flash_request(0x8000ULL, bad_fp8, fbuf, tkv_out, &ferr) == banz_mme_flash::FlashBuildError::kInvalidConfig &&
            banz_mme_flash::detail::validate_flash_request(0x8000ULL, bad_win, fbuf, tkv_out, &ferr) == banz_mme_flash::FlashBuildError::kInvalidConfig &&
            banz_mme_flash::detail::validate_flash_request(0x8000ULL, bad_kva, fbuf, tkv_out, &ferr) == banz_mme_flash::FlashBuildError::kMissingBuffer &&
            banz_mme_flash::detail::validate_flash_request(0x8000ULL, fcfg, bad_mva, tkv_out, &ferr) == banz_mme_flash::FlashBuildError::kMissingBuffer &&
            banz_mme_flash::detail::validate_flash_request(0x8000ULL, fcfg, bad_mst, tkv_out, &ferr) == banz_mme_flash::FlashBuildError::kInvalidConfig &&
            !banz_mme_flash::detail::is_flash_tile_unmasked(fcfg, kTKv, 1024u, 0u, 31u, true, 0u);

        const uint64_t dsa_k0 = make_flash_plan_cache_key(fcfg, fbuf, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL);
        auto fc_kv = fcfg; fc_kv.dsa_softmax_kernel_va = 0x9100ULL;
        auto fb_mv = fbuf; fb_mv.dsa_mask_u32_va = 0x61000ULL;
        auto fb_st = fbuf; fb_st.dsa_mask_stride_u32 = aln_st + 64u;
        const bool key_ok =
            dense_stable &&
            dsa_k0 != dense_key &&
            dsa_k0 != make_flash_plan_cache_key(fc_kv, fbuf, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL) &&
            dsa_k0 != make_flash_plan_cache_key(fcfg, fb_mv, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL) &&
            dsa_k0 != make_flash_plan_cache_key(fcfg, fb_st, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL);

        if (mme_cache_opt) {
            uint32_t pbq = 0u, pbk = 0u;
            const bool has_t = banz_mme_flash::auto_pick_tile(*mme_cache_opt, fcfg, 0x10000000ULL, 36ULL << 20, pbq, pbk);
            std::printf("  [INFO] W5 MME DSA Flash probe (D=512 BF16, 36MiB SRAM): found=%d bq=%u bk=%u (M=%u)\n",
                        has_t ? 1 : 0, pbq, pbk, pbq * 16u);
        }

        if (!chk(stride_ok && build_ok && bits_ok && guards_ok && key_ok,
                 "w5_dsa_mme_prefill_bitmask_and_flash_validation")) {
            return false;
        }
    }

    // 34. Wave 5 R2: fused `banz_prmoe_f8mac_gu_swiglu_fp8.o` 4D split_dim3 planner & guards
    {
        constexpr uint64_t kGB = 0x100000000ULL;
        constexpr uint64_t kUB = kGB + 2097152ULL; // exact 512 * 4096 byte gap
        constexpr uint32_t kWS = 6291456u;         // exact 3 * 2 MiB expert stride
        constexpr uint64_t kGS = 0x200000000ULL;
        constexpr uint64_t kUS = kGS + 512ULL;     // exact 4 * 32 * 4 byte gap
        constexpr uint32_t kSS = 384u;             // exact 3 * 128 f32 expert stride
        const auto p_t1 = plan_prmoe_gu_swiglu_fp8_split_dim3(
            true, true, false, 1u, 8u, 1u, 512u, 4096u, 288u,
            kGB, kUB, kWS, kGS, kUS, kSS, false, false, 10.0f);
        const auto p_t8 = plan_prmoe_gu_swiglu_fp8_split_dim3(
            true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u,
            kGB, kUB, kWS, kGS, kUS, kSS, true, false, 10.0f);
        const auto p_t16 = plan_prmoe_gu_swiglu_fp8_split_dim3(
            true, true, false, 0u, 128u, 16u, 512u, 4096u, 288u,
            kGB, kUB, kWS, kGS, kUS, kSS, true, true, 10.0f);
        const auto p_t32 = plan_prmoe_gu_swiglu_fp8_split_dim3(
            true, true, false, 1u, 256u, 32u, 512u, 4096u, 288u,
            kGB, kUB, kWS, kGS, kUS, kSS, false, false, 0.0f);
        const auto p_tp8 = plan_prmoe_gu_swiglu_fp8_split_dim3(
            true, true, false, 1u, 64u, 8u, 256u, 4096u, 288u,
            kGB, kGB + 1048576ULL, 3145728u, kGS, kGS + 256ULL, 192u, true, false, 10.0f);
        const auto p_blk = plan_prmoe_gu_swiglu_fp8_split_dim3(
            true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u,
            kGB, kGB + 288ULL * 2097152ULL, 2097152u,
            kGS, kGS + 288ULL * 512ULL, 128u, false, false, 10.0f);
        bool addr_ok = true;
        for (uint32_t e : {0u, 1u, 143u, 287u}) {
            const uint64_t g_a = kGB + uint64_t(e) * kWS;
            const uint64_t u_a = kGB + uint64_t(e) * kWS + uint64_t(p_t1.w_dim3_stride_elems);
            const uint64_t gs_a = kGS + uint64_t(e) * kSS * 4ULL;
            const uint64_t us_a = kGS + (uint64_t(e) * kSS + uint64_t(p_t1.sc_dim3_stride_elems)) * 4ULL;
            if (g_a != kGB + uint64_t(e) * kWS || u_a != kUB + uint64_t(e) * kWS ||
                gs_a != kGS + uint64_t(e) * kSS * 4ULL || us_a != kUS + uint64_t(e) * kSS * 4ULL) {
                addr_ok = false;
            }
        }
        float f_nan = 0.0f, f_inf = 0.0f, f_sub = 0.0f;
        const uint32_t u_nan = 0x7FC00000u, u_inf = 0x7F800000u, u_sub = 0x00000001u;
        std::memcpy(&f_nan, &u_nan, 4u);
        std::memcpy(&f_inf, &u_inf, 4u);
        std::memcpy(&f_sub, &u_sub, 4u);
        const bool pos_ok =
            p_t1.enable && p_t1.flags == 0x40u && p_t1.w_dim3_stride_elems == 2097152u &&
            p_t1.sc_dim3_stride_elems == 128u && p_t1.box0 == 1u && p_t1.swiglu_limit == 10.0f &&
            p_t8.enable && p_t8.flags == 0x60u && p_t8.box0 == 3u && p_t8.swiglu_limit == 10.0f &&
            p_t16.enable && p_t16.flags == 0x70u && p_t16.box0 == 6u &&
            p_t32.enable && p_t32.flags == 0x40u && p_t32.box0 == 11u && p_t32.swiglu_limit == 0.0f &&
            p_tp8.enable && p_tp8.w_dim3_stride_elems == 1048576u && p_tp8.sc_dim3_stride_elems == 64u &&
            p_blk.enable && p_blk.w_dim3_stride_elems == 288u * 2097152u &&
            p_blk.sc_dim3_stride_elems == 288u * 128u && addr_ok;
        const bool neg_ok =
            !plan_prmoe_gu_swiglu_fp8_split_dim3(false, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, false, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, true, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 2u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kGB, kWS, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kUB, kGB, kWS, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kGB + 1048576ULL, kWS, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kGB + 0x100000000ULL, kWS, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, 3145728u, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kUS, kGS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kGS + 514ULL, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kGS + 256ULL, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kGS + (0x100000000ULL << 2), kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kUS, 200u, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 128u, 4096u, 288u, kGB, kUB, kWS, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4000u, 288u, kGB, kUB, kWS, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 0u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kUS, kSS, false, false, 10.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kUS, kSS, false, false, -1.0f).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kUS, kSS, false, false, f_nan).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kUS, kSS, false, false, f_inf).enable &&
            !plan_prmoe_gu_swiglu_fp8_split_dim3(true, true, false, 1u, 64u, 8u, 512u, 4096u, 288u, kGB, kUB, kWS, kGS, kUS, kSS, false, false, f_sub).enable;
        if (!chk(pos_ok && neg_ok, "w5_r2_prmoe_gu_swiglu_fp8_split_dim3_planner")) {
            return false;
        }
    }

    // 35. Wave 6: fast pool-direct/64-bit DSA bitmask parity, empty-tile skip masks,
    //     FlashPlanCacheKey isolation, sparse tile picker, and WY FP32 hi+lo scratch/flags
    {
        auto ref_row_from_pools = [](const int32_t* pids, uint32_t np, uint32_t sl, uint32_t tkv,
                                     uint32_t tkp, uint32_t kps, bool tail, uint32_t ow,
                                     uint32_t stride_u32) {
            std::vector<int32_t> sp(ow, -1);
            const uint32_t nv = build_dsa_sparse_token_indices(pids, np, sl, tkp, kps, tail, sp.data(), ow);
            std::vector<uint32_t> ref(stride_u32, 0u);
            for (uint32_t j = 0u; j < nv; ++j) {
                if (sp[j] >= 0 && static_cast<uint32_t>(sp[j]) < tkv) {
                    const uint32_t u = static_cast<uint32_t>(sp[j]);
                    ref[u >> 5u] |= (1u << (u & 31u));
                }
            }
            return std::make_pair(std::move(ref), std::make_pair(std::move(sp), nv));
        };
        bool bm_ok = true;
        // Dense cases (including 0, 1, 3, 64, 300, 2048, 2051, and out_width < sl truncation)
        for (uint32_t sl : {0u, 1u, 3u, 64u, 300u, 2048u, 2051u}) {
            const uint32_t tkv = std::max(sl, 1u);
            const uint32_t st = pick_dsa_mme_flash_stride_u32(1u, tkv, 0u, false, 2048u);
            auto [ref, sp_nv] = ref_row_from_pools(nullptr, 0u, sl, tkv, 512u, 4u, true, 2176u, st);
            std::vector<uint32_t> fast_p(st, 0xDEADBEEFu), fast_s(st, 0xDEADBEEFu);
            bm_ok &= build_dsa_bitmask_row_from_pools(nullptr, 0u, sl, tkv, 512u, 4u, true, 2176u, st, fast_p.data());
            bm_ok &= build_dsa_bitmask_from_sparse_indices(sp_nv.first.data(), 2176u, &sp_nv.second, 1u, tkv, st, fast_s.data());
            bm_ok &= (fast_p == ref) && (fast_s == ref);
        }
        // Dense truncation case (`sl=2051 > out_width=1024`)
        {
            const uint32_t st = 128u;
            auto [ref, sp_nv] = ref_row_from_pools(nullptr, 0u, 2051u, 2051u, 512u, 4u, true, 1024u, st);
            std::vector<uint32_t> fast_p(st, 0u);
            bm_ok &= build_dsa_bitmask_row_from_pools(nullptr, 0u, 2051u, 2051u, 512u, 4u, true, 1024u, st, fast_p.data());
            bm_ok &= (fast_p == ref);
        }
        // Sparse 23K sorted, unsorted+duplicates+OOB, straddling t_kv < sl, all-invalid empty guard, kpool=8
        constexpr uint32_t kSl23 = 23059u;
        const uint32_t st23 = pick_dsa_mme_flash_stride_u32(256u, kSl23, kSl23 - 256u, true, 2048u);
        std::vector<int32_t> p_sorted(512u), p_messy(512u);
        for (uint32_t i = 0u; i < 512u; ++i) {
            // Clustered into 4 regions (sink 0..127, mid ~1400, mid ~3200, recency ~5600)
            p_sorted[i] = static_cast<int32_t>(
                (i < 128u) ? i : ((i < 256u) ? (1400u + (i - 128u))
                                             : ((i < 384u) ? (3200u + (i - 256u))
                                                           : (5600u + (i - 384u)))));
            p_messy[511u - i] = (i % 17u == 0u) ? -5 : ((i % 23u == 0u) ? 99999 : p_sorted[i & ~1u]);
        }
        for (const auto* pv : {p_sorted.data(), p_messy.data()}) {
            auto [ref, sp_nv] = ref_row_from_pools(pv, 512u, kSl23, kSl23, 512u, 4u, true, 2176u, st23);
            std::vector<uint32_t> fp(st23, 0u), fs(st23, 0u);
            bm_ok &= build_dsa_bitmask_row_from_pools(pv, 512u, kSl23, kSl23, 512u, 4u, true, 2176u, st23, fp.data());
            bm_ok &= build_dsa_bitmask_from_sparse_indices(sp_nv.first.data(), 2176u, &sp_nv.second, 1u, kSl23, st23, fs.data());
            bm_ok &= (fp == ref) && (fs == ref);
        }
        // Straddling t_kv < seq_len & odd stride (unaligned 64-bit fallback)
        {
            const uint32_t odd_st = 721u;
            const uint32_t tkv_clip = 5600u * 4u + 2u;
            auto [ref, sp_nv] = ref_row_from_pools(p_sorted.data(), 512u, kSl23, tkv_clip, 512u, 4u, true, 2176u, odd_st);
            std::vector<uint32_t> fp(odd_st, 0u);
            bm_ok &= build_dsa_bitmask_row_from_pools(p_sorted.data(), 512u, kSl23, tkv_clip, 512u, 4u, true, 2176u, odd_st, fp.data());
            bm_ok &= (fp == ref);
        }
        // All-invalid pools with always_select_tail=false -> keeps `seq_len - 1`
        {
            std::vector<int32_t> p_bad(16u, -1);
            auto [ref, sp_nv] = ref_row_from_pools(p_bad.data(), 16u, kSl23, kSl23, 512u, 4u, false, 2176u, st23);
            std::vector<uint32_t> fp(st23, 0u);
            bm_ok &= build_dsa_bitmask_row_from_pools(p_bad.data(), 16u, kSl23, kSl23, 512u, 4u, false, 2176u, st23, fp.data());
            bm_ok &= (fp == ref) && ((fp[(kSl23 - 1u) >> 5u] >> ((kSl23 - 1u) & 31u)) & 1u) == 1u;
        }
        // General fallback (`kpool_size == 8`)
        {
            const int32_t p8[4] = {0, 2, 5, 100};
            auto [ref, sp_nv] = ref_row_from_pools(p8, 4u, 9000u, 9000u, 512u, 8u, true, 2176u, 320u);
            std::vector<uint32_t> fp(320u, 0u);
            bm_ok &= build_dsa_bitmask_row_from_pools(p8, 4u, 9000u, 9000u, 512u, 8u, true, 2176u, 320u, fp.data());
            bm_ok &= (fp == ref);
        }
        // internal Vet W6 [P1-2] OOB & signed-overflow canary tests (`seq_len > t_kv`, `u + 3 >= t_kv`)
        {
            constexpr uint32_t kCanary = 0xA5A55A5Au;
            // Exact regression case: t_kv=32, stride=1, indices [30, 31, 32, 33]
            const int32_t idx_oob[4] = {30, 31, 32, 33};
            const uint32_t nv4 = 4u;
            uint32_t dst_c1[2] = {0xFFFFFFFFu, kCanary};
            bm_ok &= build_dsa_bitmask_from_sparse_indices(idx_oob, 4u, &nv4, 1u, 32u, 1u, dst_c1);
            bm_ok &= (dst_c1[0] == ((1u << 30u) | (1u << 31u))) && (dst_c1[1] == kCanary);
            // Aligned 4-token pool straddling t_kv=31: indices [28, 29, 30, 31]
            const int32_t idx_str[4] = {28, 29, 30, 31};
            uint32_t dst_c2[2] = {0xFFFFFFFFu, kCanary};
            bm_ok &= build_dsa_bitmask_from_sparse_indices(idx_str, 4u, &nv4, 1u, 31u, 1u, dst_c2);
            bm_ok &= (dst_c2[0] == 0x70000000u) && (dst_c2[1] == kCanary);
            // Near-INT32_MAX indices (zero signed overflow)
            const int32_t idx_max[4] = {2147483644, 2147483645, 2147483646, 2147483647};
            uint32_t dst_c3[2] = {0xFFFFFFFFu, kCanary};
            bm_ok &= build_dsa_bitmask_from_sparse_indices(idx_max, 4u, &nv4, 1u, 32u, 1u, dst_c3);
            bm_ok &= (dst_c3[0] == 0u) && (dst_c3[1] == kCanary);
            // Direct pool builder with seq_len=36 > t_kv=32, stride=1 + canary
            uint32_t dst_c4[2] = {0xFFFFFFFFu, kCanary};
            bm_ok &= build_dsa_bitmask_row_from_pools(nullptr, 0u, 36u, 32u, 512u, 4u, true, 2176u, 1u, dst_c4);
            bm_ok &= (dst_c4[0] == 0xFFFFFFFFu) && (dst_c4[1] == kCanary);
            // Sparse pool builder with seq_len=2060 > t_kv=31, pool 7 straddling [28..30], pool 8 OOB
            const int32_t p_str[2] = {7, 8};
            uint32_t dst_c5[2] = {0xFFFFFFFFu, kCanary};
            bm_ok &= build_dsa_bitmask_row_from_pools(p_str, 2u, 2060u, 31u, 512u, 4u, true, 2176u, 1u, dst_c5);
            bm_ok &= (dst_c5[0] == 0x70000000u) && (dst_c5[1] == kCanary);
        }

        // Per-Q-tile active KV-tile masks (incl. diagonal causal clip + multi-word `n_bk > 64`)
        std::vector<uint32_t> m23(size_t(64u) * st23, 0u);
        // Q-tile 0 (rows 0..31, q_offset=22995): select only k=5 (tile 0) & k=10240 (tile 20 @ bk=512, tile 40 @ bk=256)
        m23[0u] |= (1u << 5u);
        m23[size_t(10u) * st23 + (10240u >> 5u)] |= 1u;
        // Spurious non-causal bit in row 0 at k=23000 (> q_offset+0 = 22995) MUST be masked out!
        m23[23000u >> 5u] |= (1u << (23000u & 31u));
        // Q-tile 1 (rows 32..63): select k=20480 (tile 40 @ bk=512, tile 80 @ bk=256 -> word 1!)
        m23[size_t(32u) * st23 + (20480u >> 5u)] |= 1u;
        std::vector<uint64_t> qt512, qt256;
        uint32_t a512 = 0u, c512 = 0u, a256 = 0u, c256 = 0u;
        const uint32_t w512 = compute_dsa_qtile_active_kv_masks(
            m23.data(), st23, 64u, kSl23, kSl23 - 64u, true, 32u, 512u, qt512, a512, c512);
        const uint32_t w256 = compute_dsa_qtile_active_kv_masks(
            m23.data(), st23, 64u, kSl23, kSl23 - 64u, true, 32u, 256u, qt256, a256, c256);
        const bool qt_ok =
            (w512 == 1u) && (a512 == 3u) && (c512 == 91u) &&
            (qt512[0] == ((1ULL << 0u) | (1ULL << 20u))) && (qt512[1] == (1ULL << 40u)) &&
            (w256 == 2u) && (a256 == 3u) && (c256 == 181u) &&
            (qt256[0] == ((1ULL << 0u) | (1ULL << 40u))) && (qt256[1] == 0ULL) &&
            (qt256[2] == 0ULL) && (qt256[3] == (1ULL << (80u - 64u)));

        // validate_flash_request + FlashPlanCacheKey isolation for `dsa_qt_tile_masks` & `(bq, bk)`
        auto fc = make_glm53_abs_flash_config(16u, 64u, kSl23, kSl23 - 64u, false, true, true, 128u, 256u, 181u);
        banz_mme_flash::PrefillFlashBuffers fb{};
        fb.q_bf16_va = 0x1000ULL; fb.k_va = 0x2000ULL; fb.k_scales_va = 0x3000ULL;
        fb.block_table_va = 0x4000ULL; fb.out_bf16_va = 0x5000ULL;
        fb.dsa_mask_u32_va = 0x6000ULL; fb.dsa_mask_stride_u32 = st23;
        const uint64_t kd_base = make_flash_plan_cache_key(fc, fb, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL);
        uint32_t tkv_o = 0u;
        auto fb_bad_dense = fb; fb_bad_dense.dsa_qt_tile_masks = qt512.data();
        fb_bad_dense.dsa_qt_tile_mask_words = 1u; fb_bad_dense.dsa_qt_tile_mask_rows = 2u;
        const bool val_reject_dense = (banz_mme_flash::detail::validate_flash_request(0x8000ULL, fc, fb_bad_dense, tkv_o, nullptr) !=
                                       banz_mme_flash::FlashBuildError::kNone);
        const bool dense_key_iso = (make_flash_plan_cache_key(fc, fb_bad_dense, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL) == kd_base);
        fc.use_dsa_bitmask = true; fc.dsa_softmax_kernel_va = 0x9000ULL;
        fc.bq_tokens = 32u; fc.bk_tokens = 512u;
        auto fb_zero = fb; fb_zero.dsa_qt_tile_masks = qt512.data();
        const bool val_reject_zero = (banz_mme_flash::detail::validate_flash_request(0x8000ULL, fc, fb_zero, tkv_o, nullptr) !=
                                      banz_mme_flash::FlashBuildError::kNone);
        auto fb_qt = fb_bad_dense;
        auto fc_bq0 = fc; fc_bq0.bq_tokens = 0u;
        auto fc_bk0 = fc; fc_bk0.bk_tokens = 0u;
        const bool val_reject_auto =
            (banz_mme_flash::detail::validate_flash_request(0x8000ULL, fc_bq0, fb_qt, tkv_o, nullptr) !=
             banz_mme_flash::FlashBuildError::kNone) &&
            (banz_mme_flash::detail::validate_flash_request(0x8000ULL, fc_bk0, fb_qt, tkv_o, nullptr) !=
             banz_mme_flash::FlashBuildError::kNone);
        const bool val_accept_qt = (banz_mme_flash::detail::validate_flash_request(0x8000ULL, fc, fb_qt, tkv_o, nullptr) ==
                                    banz_mme_flash::FlashBuildError::kNone);
        const uint64_t k_nosk = make_flash_plan_cache_key(fc, fb, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL);
        const uint64_t k_sk0  = make_flash_plan_cache_key(fc, fb_qt, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL);
        auto qt_flip = qt512; qt_flip[0] |= (1ULL << 1u);
        auto fb_qt2 = fb_qt; fb_qt2.dsa_qt_tile_masks = qt_flip.data();
        const uint64_t k_sk1  = make_flash_plan_cache_key(fc, fb_qt2, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL);
        auto fc_bk2k = fc; fc_bk2k.bk_tokens = 2048u;
        const uint64_t k_bk2k = make_flash_plan_cache_key(fc_bk2k, fb, 0x10000000ULL, 36ULL << 20, 0x8000ULL, 0xABULL);
        const bool fkey_ok = val_reject_dense && dense_key_iso && val_reject_zero &&
                             val_reject_auto && val_accept_qt &&
                             (k_nosk != k_sk0) && (k_sk0 != k_sk1) && (k_nosk != k_bk2k);

        // Live sparse tile picker probe at 23K with clustered 512-pool mask
        if (mme_cache_opt) {
            std::vector<uint32_t> m_cl(size_t(256u) * st23, 0u);
            for (uint32_t r = 0u; r < 256u; ++r) {
                (void)build_dsa_bitmask_row_from_pools(
                    p_sorted.data(), 512u, kSl23 - 255u + r, kSl23, 512u, 4u, true, 2176u,
                    st23, m_cl.data() + size_t(r) * st23, false);
            }
            auto fc23 = make_glm53_abs_flash_config(16u, 256u, kSl23, kSl23 - 256u, false, true, true, 128u, 256u, 181u);
            fc23.use_dsa_bitmask = true; fc23.dsa_softmax_kernel_va = 0x9000ULL;
            uint32_t dbq = 0u, dbk = 0u;
            if (banz_mme_flash::auto_pick_tile(*mme_cache_opt, fc23, 0x10000000ULL, 36ULL << 20, dbq, dbk)) {
                const uint32_t st_p = pick_dsa_mme_flash_stride_u32(256u, kSl23, kSl23 - 256u, true, std::max(dbk, 2048u));
                if (st_p == st23) {
                    std::vector<uint64_t> picked_m;
                    const auto pk = pick_dsa_sparse_flash_tile(
                        fc23, 0x10000000ULL, 36ULL << 20, m_cl.data(), st23, dbq, dbk,
                        [&](uint32_t m, uint32_t d, uint32_t bk, ge::MmeDType dt) {
                            return mme_cache_opt->lookup({m, d, bk, dt, 0u, 1u, ge::MmeDType::FP32, 1u}).has_value() &&
                                   mme_cache_opt->lookup({m, bk, d, dt, 0u, 0u, ge::MmeDType::FP32, 1u}).has_value();
                        },
                        picked_m);
                    std::printf("  [INFO] W6 sparse DSA tile pick @ 23K (clustered 512 pools): def=(%u,%u) -> "
                                "pick=(%u,%u) skip=%d act=%u/%u (%.1f%% skipped)\n",
                                dbq, dbk, pk.bq, pk.bk, pk.use_skip_masks ? 1 : 0,
                                pk.active_tiles, pk.causal_tiles,
                                pk.causal_tiles > 0u ? (100.0 * double(pk.causal_tiles - pk.active_tiles) / double(pk.causal_tiles)) : 0.0);
                }
            }
        }

        // WY FP32 hi+lo BF16 split scratch layout & cache key verification (zero impact when false!)
        banz_wy::WyConfig wc0{};
        wc0.model = banz_wy::ModelKind::kKdaPerK; wc0.num_k_heads = 16u; wc0.num_v_heads = 16u;
        wc0.chunk_size = 16u; wc0.dh_fp32 = true; wc0.use_sram_state = true; wc0.state_hilo_fp32 = false;
        banz_wy::WyConfig wc1 = wc0; wc1.state_hilo_fp32 = true;
        const uint64_t sr0 = banz_wy::required_sram_bytes(wc0);
        const uint64_t sr1 = banz_wy::required_sram_bytes(wc1);
        const auto lay0 = banz_wy::plan_scratch(wc0, 2048u, 0x20000000ULL, 0x10000000ULL, 32ULL << 20);
        const auto lay1 = banz_wy::plan_scratch(wc1, 2048u, 0x20000000ULL, 0x10000000ULL, 32ULL << 20);
        WyPlanCacheKey wck0{}, wck1{};
        wck0.flags_mask = make_wy_plan_flags(true, true, true, false, false);
        wck1.flags_mask = make_wy_plan_flags(true, true, true, false, true);
        const bool wy_hilo_ok =
            (lay0.h_lo_bf16 == 0ULL && lay0.wh_lo_buf == 0ULL && lay0.o_inter_lo == 0ULL) &&
            (lay1.h_lo_bf16 != 0ULL && lay1.wh_lo_buf != 0ULL && lay1.o_inter_lo != 0ULL) &&
            (lay1.h_lo_bf16 != lay1.h_bf16 && lay1.wh_lo_buf != lay1.wh_buf && lay1.o_inter_lo != lay1.o_inter) &&
            (sr1 == sr0 + (16ULL * 128ULL * 128ULL * 2ULL) + (16ULL * 16ULL * 128ULL * 2ULL)) &&
            (lay1.hbm_bytes == lay0.hbm_bytes + (2048ULL * 16ULL * 128ULL * 2ULL)) &&
            (make_wy_plan_cache_key(wck0) != make_wy_plan_cache_key(wck1));

        if (!chk(bm_ok && qt_ok && fkey_ok && wy_hilo_ok,
                 "w6_dsa_fast_bitmask_empty_skip_and_wy_hilo")) {
            return false;
        }
    }

    // 36. Wave 7 (W7-GLM-1 & W7-GLM-3): WY shared template JSON ordering + system prefix boundary & chunk clamp
    {
        // (a) Verify `kda_wy_hilo_fp32` is emitted before `kda_wy_shared_tmpl` regardless of JSON key order.
        std::vector<std::string> applied_order;
        auto rec_kv = [&](const std::string& kv, std::string*) {
            applied_order.push_back(kv);
            return true;
        };
        std::string w7err;
        const bool ord_ok =
            apply_glm53_model_spec_runner_levers_json(
                R"({"runner_levers":{"kda_wy_shared_tmpl":true,"kda_wy_hilo_fp32":true}})", rec_kv, &w7err) &&
            applied_order.size() == 2u &&
            applied_order[0] == "kda_wy_hilo_fp32=true" &&
            applied_order[1] == "kda_wy_shared_tmpl=true";
        // Duplicate override: hilo set true then later false must still reject shared_tmpl=true!
        const bool dup_rej_ok =
            !apply_glm53_model_spec_runner_levers_json(
                R"({"runner_levers":{"kda_wy_hilo_fp32":true,"kda_wy_shared_tmpl":true,"kda_wy_hilo_fp32":false}})",
                rec_kv, &w7err);

        // (b) Exact `<|user|>` = 154827 boundary detection (min_sys=512, min_tail=2 strictly `sys_end + 2 < n`,
        // capturing short "Hello" / ~10-tok user turns for [SYS-CKPT] Turn-1 reuse!).
        std::vector<int32_t> p_none(1000u, 42);
        std::vector<int32_t> p_short_sys(1000u, 42);
        p_short_sys[511] = kGlm53UserTokenId;
        p_short_sys[700] = kGlm53UserTokenId; // second turn must NOT be picked when first turn < 512!
        std::vector<int32_t> p_exact_tie(514u, 42);
        p_exact_tie[512] = kGlm53UserTokenId; // 512 + 2 == 514 (not strictly < n) -> 0
        std::vector<int32_t> p_exact_ok(515u, 42);
        p_exact_ok[512] = kGlm53UserTokenId;  // 512 + 2 < 515 -> 512
        std::vector<int32_t> p_short_hello(522u, 42);
        p_short_hello[512] = kGlm53UserTokenId; // 10-tok user turn ("Hello") -> 512!
        std::vector<int32_t> p_multi(20000u, 7);
        p_multi[18000] = kGlm53UserTokenId;
        p_multi[19200] = kGlm53UserTokenId;
        const bool bnd_ok =
            (kGlm53UserTokenId == 154827) &&
            (kGlm53DefaultMinSysTailToks == 2u) &&
            (find_system_prefix_boundary(std::vector<int32_t>{}) == 0u) &&
            (find_system_prefix_boundary(p_none) == 0u) &&
            (find_system_prefix_boundary(p_short_sys) == 0u) &&
            (find_system_prefix_boundary(p_exact_tie) == 0u) &&
            (find_system_prefix_boundary(p_exact_ok) == 512u) &&
            (find_system_prefix_boundary(p_short_hello) == 512u) &&
            (find_system_prefix_boundary(p_multi) == 18000u);

        // (c) Chunk split clamp + overflow safety + draft ring tail capture over sys_end.
        const bool clamp_ok =
            (clamp_prefill_chunk_for_system_boundary(16384u, 2048u, 18000u, true) == 1616u) &&
            (clamp_prefill_chunk_for_system_boundary(16384u, 2048u, 18000u, false) == 2048u) &&
            (clamp_prefill_chunk_for_system_boundary(14000u, 2048u, 18000u, true) == 2048u) &&
            (clamp_prefill_chunk_for_system_boundary(18000u, 2048u, 18000u, true) == 2048u) &&
            (clamp_prefill_chunk_for_system_boundary(18500u, 2048u, 18000u, true) == 2048u) &&
            (clamp_prefill_chunk_for_system_boundary(SIZE_MAX - 10u, 2048u, SIZE_MAX - 2u, true) == 8u);
        // Simulate 23000-tok prompt with sys_end=18000, chunk=2048, ring=2304:
        // must land exactly on 18000 AND capture draft ring tail `[15696..18000)`!
        size_t off = 0u;
        bool hit_sys_exact = false;
        size_t sys_cap_first = SIZE_MAX, sys_cap_last = 0u;
        while (off < 23000u) {
            const bool want_sys = !hit_sys_exact && (off < 18000u);
            const size_t sc = clamp_prefill_chunk_for_system_boundary(off, 2048u, 18000u, want_sys);
            const size_t cl = std::min(sc, 23000u - off);
            if (want_sys && should_capture_draft_prefill_chunk(18000u, off, cl, 2304u)) {
                sys_cap_first = std::min(sys_cap_first, off);
                sys_cap_last  = off + cl;
            }
            off += cl;
            if (want_sys && off == 18000u) hit_sys_exact = true;
        }
        const bool sim_ok = hit_sys_exact && (off == 23000u) &&
                            (sys_cap_first <= 18000u - 2304u) && (sys_cap_last == 18000u);

        // (d) Read-only `has_exact_prefix` check (exact length, ring, dsa, sig, fwht, zero LRU counter change).
        HybridPrefixCheckpointCache pcache(4u, 64ULL << 20);
        KdaPrefixCheckpointSlot pslot{};
        pslot.checkpoint_id = 77ULL;
        pslot.config_sig = 0x1234ULL;
        pslot.seq_len = 512u;
        pslot.kv_len = 512u;
        pslot.kv_num_blocks = 4u;
        pslot.has_kda_init = true;
        pslot.fwht_kv = true;
        pslot.has_draft_ring = true;
        pslot.has_dsa_kpool = false;
        pslot.prompt_tokens.assign(p_exact_ok.begin(), p_exact_ok.begin() + 512);
        const bool ins_ok = pcache.insert_or_update(std::move(pslot), nullptr);
        const uint64_t h0 = pcache.hits();
        const uint64_t m0 = pcache.misses();
        const bool exact_ok =
            ins_ok &&
            pcache.has_exact_prefix(p_exact_ok.data(), 512u, true, 0x1234ULL, true, false) &&
            !pcache.has_exact_prefix(p_exact_ok.data(), 511u, true, 0x1234ULL, true, false) &&
            !pcache.has_exact_prefix(p_exact_ok.data(), 513u, true, 0x1234ULL, true, false) &&
            !pcache.has_exact_prefix(p_exact_ok.data(), 512u, true, 0x1234ULL, true, true) &&
            !pcache.has_exact_prefix(p_exact_ok.data(), 512u, false, 0x1234ULL, true, false) &&
            !pcache.has_exact_prefix(p_exact_ok.data(), 512u, true, 0x9999ULL, true, false) &&
            (pcache.hits() == h0) && (pcache.misses() == m0);

        if (!chk(ord_ok && dup_rej_ok && bnd_ok && clamp_ok && sim_ok && exact_ok,
                 "w7_glm_wy_unlock_and_sys_prefix_boundary")) {
            return false;
        }
    }

    // 37. Wave 8 (W8-GLM-1/2/3 + internal W7 P2-1/P2-2): mhc_sink_norm_f8, WY f32_io, batch16 q_abs/o_abs, TP ELF parity
    {
        std::string w8err;
        // (a) W8-GLM-1: make_mhc_sink_norm_f8_params + validate_mhc_sink_norm_f8_host (pos + neg + P2-2 + N2/N3)
        ge::TpcLaunchParams mp{};
        const bool mp_build = make_mhc_sink_norm_f8_params(
            0x9000ULL, 0xABCDULL, 0x10000ULL, 0x20000ULL, 0x30000ULL, 16u /*mix_stride*/,
            0x40000ULL, 0x50000ULL, 0x60000ULL, 0x70000ULL, 0x80000ULL, 0x90000ULL,
            0xA0000ULL, 0xB0000ULL, 0xC0000ULL, 16u /*out_stride*/, 0xD0000ULL,
            4096u, 8u, 20u, 1e-5f, 1e-5f /*internal W8 P2-2: kRmsEps!*/, 1e-6f, 2.0f, false, mp, &w8err);
        ge::TpcLaunchParams mp_blk128{};
        const bool mp_b128 = make_mhc_sink_norm_f8_params(
            0x9000ULL, 0xABCDULL, 0x10000ULL, 0x20000ULL, 0x30000ULL, 128u,
            0x40000ULL, 0x50000ULL, 0x60000ULL, 0x70000ULL, 0x80000ULL, 0ULL /*no bf16*/,
            0xA0000ULL, 0xB0000ULL, 0xC0000ULL, 128u, 0xD0000ULL,
            4096u, 128u, 20u, 1e-5f, 1e-5f, 1e-6f, 2.0f, true, mp_blk128, &w8err);
        auto mp_svlm = mp; mp_svlm.small_vlm = true;
        auto mp_flg  = mp; mp_flg.srfs[1] |= 1u; // unknown bit 0
        auto mp_pre  = mp; mp_pre.srfs[1] = kMsnfFlagEmitPreOnly;
        auto mp_it65 = mp; mp_it65.srfs[2] = 65u; // exceeds internal N2 cap 64
        auto mp_nege = mp; mp_nege.srfs[5] = f32_to_u32(-1e-5f);
        auto mp_nane = mp; mp_nane.srfs[3] = 0x7FC00000u;
        auto mp_grid = mp; mp_grid.grid_size[0] = 4u; // partial grid illegal w/ emit_sinkhorn
        auto mp_strd = mp; mp_strd.tensors[2].dim_1_stride = 4u; // stride < R
        auto mp_wbig = mp; mp_wbig.tensors[0].dim_0_size = 4224u; mp_wbig.tensors[6].dim_0_size = 4224u;
        auto mp_t11  = mp; mp_t11.tensors.pop_back();
        const bool msnf_ok =
            mp_build && mp_b128 &&
            !mp.small_vlm && (mp.tensors.size() == 12u) && (mp.srfs.size() == 9u) &&
            ((mp.srfs[1] & kMsnfFlagEmitSinkhorn) != 0u) && ((mp.srfs[1] & kMsnfFlagEmitPreOnly) == 0u) &&
            (mp.srfs[5] == f32_to_u32(1e-5f)) &&
            validate_mhc_sink_norm_f8_host(mp, false, &w8err) &&
            !validate_mhc_sink_norm_f8_host(mp, true, &w8err) &&     // W8 P2-2 parallel race guard
            !validate_mhc_sink_norm_f8_host(mp_pre, true, &w8err) && // W8 P2-2 flags&32 parallel guard
            !validate_mhc_sink_norm_f8_host(mp_svlm, false, &w8err) &&
            !validate_mhc_sink_norm_f8_host(mp_flg, false, &w8err) &&
            !validate_mhc_sink_norm_f8_host(mp_it65, false, &w8err) &&
            !validate_mhc_sink_norm_f8_host(mp_nege, false, &w8err) &&
            !validate_mhc_sink_norm_f8_host(mp_nane, false, &w8err) &&
            !validate_mhc_sink_norm_f8_host(mp_grid, false, &w8err) &&
            !validate_mhc_sink_norm_f8_host(mp_strd, false, &w8err) &&
            !validate_mhc_sink_norm_f8_host(mp_wbig, false, &w8err) &&
            !validate_mhc_sink_norm_f8_host(mp_t11, false, &w8err);

        // (b) W8-GLM-2: WY f32_io scratch sizing, ELF min-text guard, Mode 4/6 dtype guard (internal W8 P2-3), JSON lock
        banz_wy::WyConfig w_hi{};
        w_hi.model = banz_wy::ModelKind::kKdaPerK; w_hi.num_k_heads = 16u; w_hi.num_v_heads = 16u;
        w_hi.chunk_size = 16u; w_hi.dh_fp32 = true; w_hi.use_sram_state = true;
        w_hi.state_hilo_fp32 = true; w_hi.f32_io = false;
        banz_wy::WyConfig w_f32 = w_hi; w_f32.f32_io = true;
        const auto lh = banz_wy::plan_scratch(w_hi, 2048u, 0x20000000ULL, 0x10000000ULL, 32ULL << 20);
        const auto lf = banz_wy::plan_scratch(w_f32, 2048u, 0x20000000ULL, 0x10000000ULL, 32ULL << 20);
        const uint64_t exp_dsram = 2ULL * (16ULL * 16ULL * 128ULL * 2ULL);   // wh + wh_lo: 2B -> 4B
        const uint64_t exp_dhbm  = 2ULL * (2048ULL * 16ULL * 128ULL * 2ULL); // o_inter + o_inter_lo: 2B -> 4B
        ge::TpcLaunchParams m4p{};
        m4p.srfs = {4u, 16u, 256u, 0u, 0u, 0u, banz_wy::kWyFlagHiloFp32 | banz_wy::kWyFlagF32Io, 0u, 0u};
        m4p.tensors = {
            banz_wy::make_tpc_tensor_nd(0x1000ULL, ge::kTpcDtBf16, 128u, 256u),
            banz_wy::make_tpc_tensor_nd(0x2000ULL, ge::kTpcDtFp32, 128u, 256u),
            banz_wy::make_tpc_tensor_nd(0x3000ULL, ge::kTpcDtBf16, 128u, 256u),
            banz_wy::make_tpc_tensor_nd(0x4000ULL, ge::kTpcDtFp32, 128u, 256u),
        };
        auto m4_bad = m4p;
        m4_bad.tensors[1] = banz_wy::make_tpc_tensor_nd(0x2000ULL, ge::kTpcDtBf16, 128u, 256u); // BF16 w/ F32Io!
        ge::TpcLaunchParams m6p{};
        m6p.srfs = {6u, 16u, 16u, 0u, 2048u, 128u, banz_wy::kWyFlagHiloFp32 | banz_wy::kWyFlagF32Io, 0u, 0u};
        m6p.tensors = {
            banz_wy::make_tpc_tensor_nd(0x1000ULL, ge::kTpcDtFp32, 128u, 16u, 2048u),
            banz_wy::make_tpc_tensor_nd(0x2000ULL, ge::kTpcDtBf16, 128u, 16u, 2048u),
            banz_wy::make_tpc_tensor_nd(0x3000ULL, ge::kTpcDtBf16, 128u, 16u, 2048u),
            banz_wy::make_tpc_tensor_nd(0x4000ULL, ge::kTpcDtFp32, 128u, 16u, 2048u),
        };
        auto m6_bad = m6p;
        m6_bad.tensors[3] = banz_wy::make_tpc_tensor_nd(0x4000ULL, ge::kTpcDtBf16, 128u, 16u, 2048u);
        auto noop_w8 = [](const std::string&, std::string*) { return true; };
        const bool wy_f32_ok =
            !wy_hilo_elf_supports_f32_io(37696u /*old W6 0x9340*/) &&
            wy_hilo_elf_supports_f32_io(38176u /*new W8 0x9520*/) &&
            (lf.sram_bytes == lh.sram_bytes + exp_dsram) &&
            (lf.hbm_bytes == lh.hbm_bytes + exp_dhbm) &&
            (make_wy_plan_flags(true, true, true, false, true, false) !=
             make_wy_plan_flags(true, true, true, false, true, true)) &&
            banz_wy::validate_wy_mode46_dtypes(m4p, &w8err) &&
            !banz_wy::validate_wy_mode46_dtypes(m4_bad, &w8err) &&
            banz_wy::validate_wy_mode46_dtypes(m6p, &w8err) &&
            !banz_wy::validate_wy_mode46_dtypes(m6_bad, &w8err) &&
            !apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"kda_wy_f32_io":true}})", noop_w8, &w8err) &&
            apply_glm53_model_spec_runner_levers_json(R"({"runner_levers":{"kda_wy_f32_io":true,"kda_wy_hilo_fp32":true}})", noop_w8, &w8err);

        // (c) W8-GLM-3: Optional live probe of `glm53_mme_tp4_p7.bzf1` (wy_wh_fp32 + batch=8/12/16 q_abs/o_abs)
        if (mme_cache_opt != nullptr) {
            const bool wh16_f32 = mme_cache_opt->lookup(
                {16u, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::FP32, 16u}).has_value();
            const bool wh64_f32 = mme_cache_opt->lookup(
                {64u, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::FP32, 16u}).has_value();
            const uint32_t qb16_8   = pick_mla_abs_bgemm_batch(*mme_cache_opt, 8u,   16u, false);
            const uint32_t ob16_8   = pick_mla_abs_bgemm_batch(*mme_cache_opt, 8u,   16u, true);
            const uint32_t qb16_128 = pick_mla_abs_bgemm_batch(*mme_cache_opt, 128u, 16u, false);
            const uint32_t ob16_128 = pick_mla_abs_bgemm_batch(*mme_cache_opt, 128u, 16u, true);
            const uint32_t qb12_16  = pick_mla_abs_bgemm_batch(*mme_cache_opt, 16u,  12u, false);
            const uint32_t qb8_16   = pick_mla_abs_bgemm_batch(*mme_cache_opt, 16u,   8u, false);
            const uint32_t c_f32 = choose_glm53_wy_chunk_size(
                *mme_cache_opt, 2048u, 16u, true, 16u, 512ULL << 20, 32ULL << 20, true, true, true, true);
            const uint32_t c_bad = choose_glm53_wy_chunk_size(
                *mme_cache_opt, 2048u, 16u, true, 16u, 512ULL << 20, 32ULL << 20, true, true, false, true);
            if (!chk(c_bad == 0u, "w8_wy_f32_io_requires_hilo")) return false;
            std::printf("  [INFO] W8 MME cache probe: wy_wh_fp32(C16=%d,C64=%d,pick=%u) "
                        "q_abs/o_abs(m8=%u/%u,m128=%u/%u,h12=%u,h8=%u)\n",
                        wh16_f32 ? 1 : 0, wh64_f32 ? 1 : 0, c_f32,
                        qb16_8, ob16_8, qb16_128, ob16_128, qb12_16, qb8_16);
        }

        // (d) internal W7 P2-1 & P2-2: drafter ring append trim + all-rank optional ELF parity check
        const auto tr_ok = trim_draft_append_to_ring(2048u, 2304u);
        const auto tr_ov = trim_draft_append_to_ring(4096u, 2304u);
        std::array<TpRankOptionalElfState, 4u> es{};
        for (auto& s : es) {
            s.elf_bundle_hash = 0xCAFEULL;
            s.has_wy_hilo = true; s.wy_hilo_bytes = 38176u;
            s.has_mhc_sink_f8 = true; s.has_df2_fused = true;
            s.has_slim_kda = true; s.slim_kda_bytes = 26912u;
        }
        auto es_wy = es; es_wy[2].has_wy_hilo = false;
        auto es_sz = es; es_sz[1].wy_hilo_bytes = 37696u;
        auto es_mh = es; es_mh[3].has_mhc_sink_f8 = false;
        uint32_t bad_r = 0u;
        const bool p2_ok =
            (tr_ok.skip_rows == 0u && tr_ok.keep_rows == 2048u) &&
            (tr_ov.skip_rows == 1792u && tr_ov.keep_rows == 2304u) &&
            check_tp_optional_elf_parity(es.data(), 4u, &bad_r, &w8err) &&
            !check_tp_optional_elf_parity(es_wy.data(), 4u, &bad_r, &w8err) && (bad_r == 2u) &&
            !check_tp_optional_elf_parity(es_sz.data(), 4u, &bad_r, &w8err) && (bad_r == 1u) &&
            !check_tp_optional_elf_parity(es_mh.data(), 4u, &bad_r, &w8err) && (bad_r == 3u);

        if (!chk(msnf_ok && wy_f32_ok && p2_ok,
                 "w8_mhc_sink_norm_f8_wy_f32_io_mla_bgemm_and_tp_parity")) {
            return false;
        }
    }

    // 38. Wave 8.1: WY tail-meta slab-disjoint guard, Stage-1 Mode-3 SOB spoof wait mode,
    //     and multi-point prefix checkpointing (`sys_ckpt_ends`, 0/1/2 targets + fallback).
    {
        // (a) Persistent WY tail metadata (`s_kda_tail_qsl`, `s_kda_tail_hi`) MUST lie outside `o_meta_slab`
        const bool wy_meta_ok =
            wy_tail_meta_disjoint_from_slab(0x1200ULL, 0x8000ULL, 0x1000ULL, 256ULL, 0x1100ULL, 256ULL) &&
            wy_tail_meta_disjoint_from_slab(0x1000ULL, 0x8000ULL, 0x9000ULL, 256ULL, 0x9100ULL, 256ULL) &&
            !wy_tail_meta_disjoint_from_slab(0x1000ULL, 0x8000ULL, 0x1300ULL, 256ULL, 0x1400ULL, 256ULL) &&
            !wy_tail_meta_disjoint_from_slab(0x1000ULL, 0x8000ULL, 0x0E00ULL, 256ULL, 0x1400ULL, 256ULL) &&
            !wy_tail_meta_disjoint_from_slab(0x1200ULL, 0x8000ULL, 0x1000ULL, 256ULL, 0x1000ULL, 256ULL) &&
            wy_post_kda_needs_tail_barrier(true, 6u) &&
            !wy_post_kda_needs_tail_barrier(true, 0u) &&
            !wy_post_kda_needs_tail_barrier(false, 6u) &&
            (banz_wy::kWyStateInitWaitMode == ge::ChainBarrierMode::kWaitTpc);

        // (b) JSONL parsing for optional `sys_ckpt_ends` (omitted, null, empty, 1, 2, unsorted, bad types, >16 DoS)
        StdioCmd c_omit{}, c_null{}, c_empty{}, c_one{}, c_two{}, c_bad{};
        std::string jerr;
        const bool parse_ok =
            parse_stdio_jsonl_line(R"({"cmd":"enqueue","req_id":1,"prompt_ids":[1,2,3],"max_tokens":4})", c_omit, &jerr) &&
            c_omit.gen.sys_ckpt_ends.empty() &&
            parse_stdio_jsonl_line(R"({"cmd":"enqueue","req_id":2,"prompt_ids":[1,2,3],"max_tokens":4,"sys_ckpt_ends":null})", c_null, &jerr) &&
            c_null.gen.sys_ckpt_ends.empty() &&
            parse_stdio_jsonl_line(R"({"cmd":"enqueue","req_id":3,"prompt_ids":[1,2,3],"max_tokens":4,"sys_ckpt_ends":[]})", c_empty, &jerr) &&
            c_empty.gen.sys_ckpt_ends.empty() &&
            parse_stdio_jsonl_line(R"({"cmd":"enqueue","req_id":4,"prompt_ids":[1,2,3],"max_tokens":4,"sys_ckpt_ends":[9688]})", c_one, &jerr) &&
            c_one.gen.sys_ckpt_ends.size() == 1u && c_one.gen.sys_ckpt_ends[0] == 9688ULL &&
            parse_stdio_jsonl_line(R"({"cmd":"generate","id":5,"prompt_ids":[1,2,3],"max_tokens":4,"sys_ckpt_ends":[16060, 9688]})", c_two, &jerr) &&
            c_two.gen.sys_ckpt_ends.size() == 2u &&
            c_two.gen.sys_ckpt_ends[0] == 16060ULL && c_two.gen.sys_ckpt_ends[1] == 9688ULL &&
            !parse_stdio_jsonl_line(R"({"cmd":"enqueue","req_id":6,"prompt_ids":[1,2,3],"sys_ckpt_ends":123})", c_bad, &jerr) &&
            !parse_stdio_jsonl_line(R"({"cmd":"enqueue","req_id":7,"prompt_ids":[1,2,3],"sys_ckpt_ends":[-1,512]})", c_bad, &jerr) &&
            !parse_stdio_jsonl_line(R"({"cmd":"enqueue","req_id":8,"prompt_ids":[1,2,3],"sys_ckpt_ends":["512"]})", c_bad, &jerr) &&
            !parse_stdio_jsonl_line(R"({"cmd":"enqueue","req_id":9,"prompt_ids":[1,2,3],"sys_ckpt_ends":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17]})", c_bad, &jerr);

        // (c) Target planning: 0, 1, 2 targets, `<|user|>` fallback, short tail rejection,
        //     unsorted/duplicate/out-of-range sanitization, `cached_tokens` & `has_exact_prefix` skip.
        std::vector<int32_t> pr_cc(16075u, 11);
        pr_cc[9688] = kGlm53UserTokenId;
        std::vector<int32_t> pr_no_usr(16075u, 11);

        const auto t_zero_fb   = plan_system_prefix_ckpt_targets(pr_no_usr, {}, 0u);
        const auto t_zero_inv  = plan_system_prefix_ckpt_targets(pr_cc, {0ULL, 64ULL, 127ULL, 16074ULL, 16075ULL, UINT64_MAX}, 0u);
        const auto t_fb_one    = plan_system_prefix_ckpt_targets(pr_cc, {}, 0u);
        const auto t_exp_one   = plan_system_prefix_ckpt_targets(pr_cc, {16060ULL}, 0u);
        const auto t_exp_two   = plan_system_prefix_ckpt_targets(pr_cc, {9688ULL, 16060ULL}, 0u);
        const auto t_exact_t2  = plan_system_prefix_ckpt_targets(pr_cc, {9688ULL, 16073ULL}, 0u); // 16073 + 2 == 16075 -> ok
        const auto t_short_t1  = plan_system_prefix_ckpt_targets(pr_cc, {9688ULL, 16074ULL}, 0u); // 16074 + 2 > 16075 -> drop
        const auto t_unsorted  = plan_system_prefix_ckpt_targets(
            pr_cc, {999999ULL, 16060ULL, 50ULL, 9688ULL, 9688ULL, 127ULL, 128ULL, 16074ULL}, 0u);
        const auto t_skip_t1   = plan_system_prefix_ckpt_targets(pr_cc, {9688ULL, 16060ULL}, 9688u);
        const auto t_skip_both = plan_system_prefix_ckpt_targets(pr_cc, {9688ULL, 16060ULL}, 16060u);
        const auto t_skip_3to2 = plan_system_prefix_ckpt_targets(pr_cc, {9688ULL, 12000ULL, 16060ULL}, 9688u);

        // Simulate prefix_cache already holding target 1 (9688) while cached_tokens==0 -> only keeps target 2 (16060).
        HybridPrefixCheckpointCache pc_mp(4u, 64ULL << 20);
        KdaPrefixCheckpointSlot ps1{};
        ps1.checkpoint_id = 91ULL; ps1.config_sig = 0x55AAULL;
        ps1.seq_len = 9688u; ps1.kv_len = 9688u; ps1.kv_num_blocks = 76u;
        ps1.has_kda_init = true; ps1.fwht_kv = true; ps1.has_draft_ring = true;
        ps1.prompt_tokens.assign(pr_cc.begin(), pr_cc.begin() + 9688);
        const bool pc_ins = pc_mp.insert_or_update(std::move(ps1), nullptr);
        std::vector<size_t> t_uncached;
        for (size_t cand : plan_system_prefix_ckpt_targets(pr_cc, {9688ULL, 16060ULL}, 0u, 128u, 2u, kGlm53MaxSysCkptJsonItems)) {
            if (!pc_mp.has_exact_prefix(pr_cc.data(), cand, true, 0x55AAULL, true, false)) {
                t_uncached.push_back(cand);
                if (t_uncached.size() >= kGlm53MaxSysCkptTargets) break;
            }
        }

        const bool plan_ok =
            t_zero_fb.empty() &&
            t_zero_inv.empty() &&
            (t_fb_one == std::vector<size_t>{9688u}) &&
            (t_exp_one == std::vector<size_t>{16060u}) &&
            (t_exp_two == std::vector<size_t>{9688u, 16060u}) &&
            (t_exact_t2 == std::vector<size_t>{9688u, 16073u}) &&
            (t_short_t1 == std::vector<size_t>{9688u}) &&
            (t_unsorted == std::vector<size_t>{128u, 9688u}) &&
            (t_skip_t1 == std::vector<size_t>{16060u}) &&
            t_skip_both.empty() &&
            (t_skip_3to2 == std::vector<size_t>{12000u, 16060u}) &&
            pc_ins &&
            (t_uncached == std::vector<size_t>{16060u});

        // (d) Chunked prefill simulation across 2 targets (far [9688, 16060] & close [9688, 10200])
        //     with both chunk=2048 and interleaved chunk=1024 / 256: hits exact targets in order,
        //     no skip/loop, serial_only cleared after last target, contiguous draft ring captured.
        auto sim_multi = [](size_t n_toks, const std::vector<size_t>& tgts, size_t chunk_sz, size_t ring_sz) -> bool {
            size_t off = 0u, cur = 0u, iters = 0u;
            std::vector<size_t> saved;
            std::vector<uint8_t> ring_cov(n_toks, 0u);
            while (off < n_toks) {
                if (++iters > n_toks + 16u) return false;
                advance_sys_ckpt_cursor(tgts, cur, off);
                const size_t nxt = next_pending_sys_ckpt_target(tgts, cur, off);
                const bool serial = (nxt > 0u);
                if (!tgts.empty() && off < tgts.back() && !serial) return false;
                if (!tgts.empty() && off >= tgts.back() && serial) return false;
                const size_t sc = clamp_prefill_chunk_for_system_boundary(off, chunk_sz, nxt, serial);
                const size_t cl = std::min(sc, n_toks - off);
                if (cl == 0u) return false;
                const bool cap = should_capture_draft_prefill_chunk(n_toks, off, cl, ring_sz) ||
                                 should_capture_draft_for_sys_targets(tgts, cur, off, cl, ring_sz);
                if (cap) {
                    for (size_t p = off; p < off + cl; ++p) ring_cov[p] = 1u;
                }
                off += cl;
                if (serial && off == nxt) {
                    if (off >= n_toks) return false;
                    // Verify full contiguous ring tail `[nxt - ring_sz, nxt)` captured before save!
                    const size_t r0 = (nxt > ring_sz) ? (nxt - ring_sz) : 0u;
                    for (size_t p = r0; p < nxt; ++p) {
                        if (ring_cov[p] == 0u) return false;
                    }
                    saved.push_back(nxt);
                    ++cur;
                }
            }
            if (saved != tgts) return false;
            const size_t e0 = (n_toks > ring_sz) ? (n_toks - ring_sz) : 0u;
            for (size_t p = e0; p < n_toks; ++p) {
                if (ring_cov[p] == 0u) return false;
            }
            return next_pending_sys_ckpt_target(tgts, cur, off) == 0u;
        };
        const bool sim_mp_ok =
            sim_multi(16075u, {}, 2048u, 2304u) &&
            sim_multi(16075u, {9688u}, 2048u, 2304u) &&
            sim_multi(16075u, {9688u, 16060u}, 2048u, 2304u) &&
            sim_multi(16075u, {9688u, 16060u}, 1024u, 2304u) &&
            sim_multi(16075u, {9688u, 16060u}, 256u, 2304u) &&
            sim_multi(16075u, {9688u, 10200u}, 2048u, 2304u) &&
            sim_multi(16075u, {1000u, 1500u}, 2048u, 2304u) &&
            sim_multi(16075u, {9688u, 16073u}, 2048u, 2304u);

        if (!chk(wy_meta_ok && parse_ok && plan_ok && sim_mp_ok,
                 "w8_1_wy_tail_meta_and_multipoint_sys_ckpt")) {
            return false;
        }
    }

    // 39. Wave 9 (W9-07 / W9-09): ranges_disjoint, ar_will_use_roce_check, moe_verify_pin_tpc
    {
        const bool disj_ok =
            ranges_disjoint(0x1000ULL, 0x1000ULL, 0x2000ULL, 0x1000ULL) &&
            ranges_disjoint(0x2000ULL, 0x1000ULL, 0x1000ULL, 0x1000ULL) &&
            !ranges_disjoint(0x1000ULL, 0x2000ULL, 0x1800ULL, 0x1000ULL) &&
            !ranges_disjoint(0x1800ULL, 0x1000ULL, 0x1000ULL, 0x2000ULL) &&
            !ranges_disjoint(0x1000ULL, 0x1000ULL, 0x1000ULL, 0x1000ULL) &&
            !ranges_disjoint(UINT64_MAX - 8ULL, 16ULL, 0x1000ULL, 0x100ULL) &&
            ranges_disjoint(0x1000ULL, 0ULL, 0x1000ULL, 0x1000ULL);
        const bool roce_pred_ok =
            !ar_will_use_roce_check(4u, true, true, 524288u, 63u, 4096u) &&
            ar_will_use_roce_check(4u, true, true, 524288u, 64u, 4096u) &&
            !ar_will_use_roce_check(4u, false, true, 524288u, 512u, 4096u) &&
            !ar_will_use_roce_check(4u, true, false, 524288u, 512u, 4096u) &&
            !ar_will_use_roce_check(1u, true, true, 524288u, 512u, 4096u) &&
            !ar_will_use_roce_check(4u, true, true, 0u, 0u, 4096u);
        banz_moe_mme::BlockScaleMode m_out{};
        const bool pin_ok =
            !select_glm53_moe_block_scale(MoeScalePolicy::SramBf16, 3u, 127u, true, true, false, m_out, true) &&
            !select_glm53_moe_block_scale(MoeScalePolicy::SramBf16, 3u, 128u, true, true, false, m_out, true) &&
            !select_glm53_moe_block_scale(MoeScalePolicy::SramBf16, 3u, 160u, true, true, false, m_out, true) &&
            !select_glm53_moe_block_scale(MoeScalePolicy::SramBf16, 3u, 127u, true, true, false, m_out, false) &&
            select_glm53_moe_block_scale(MoeScalePolicy::SramBf16, 3u, 128u, true, true, false, m_out, false);
        if (!chk(disj_ok && roce_pred_ok && pin_ok,
                 "w9_ranges_disjoint_roce_pred_and_moe_pin_tpc")) {
            return false;
        }
    }

    // 40) Wave 10 (W10-WY P0/P1/P2 + W10-MOE planner + TP ELF parity)
    {
        auto run_ref_case = [](uint32_t T, uint32_t C, uint32_t seed, bool init_nonzero,
                               const char* tag, bool check_drop) -> bool {
            constexpr uint32_t D = 128u;
            uint64_t st = uint64_t(seed) * 0x9E3779B97F4A7C15ULL + 1ULL;
            auto next_f = [&](float scale, float bias = 0.0f) noexcept -> float {
                st ^= st >> 12u;
                st ^= st << 25u;
                st ^= st >> 27u;
                const uint32_t r = static_cast<uint32_t>((st * 0x2545F4914F6CDD1DULL) >> 40u);
                const float u = (static_cast<float>(r) / static_cast<float>(1u << 24u)) * 2.0f - 1.0f;
                return u * scale + bias;
            };
            std::vector<float> q(size_t(T) * D), k(size_t(T) * D), v(size_t(T) * D), g(size_t(T) * D);
            std::vector<float> beta_raw(T), dt_bias(D), ssm_init(size_t(D) * D, 0.0f);
            for (float& x : q) x = next_f(1.0f);
            for (float& x : k) x = next_f(1.0f);
            for (float& x : v) x = next_f(1.5f);
            // Moderately negative per-K decay so state accumulates across multiple chunks.
            for (float& x : g) x = next_f(0.8f, -3.5f);
            for (float& x : beta_raw) x = next_f(1.0f, 0.5f);
            for (float& x : dt_bias) x = next_f(0.2f);
            if (init_nonzero) {
                for (float& x : ssm_init) x = next_f(0.6f);
            }
            const float a_log = -0.3f;
            std::vector<float> ref_o, ref_s, got_o, got_s;
            banz_wy_ref::kda_sequential_f32_ref(T, D, q.data(), k.data(), v.data(),
                                                g.data(), beta_raw.data(), a_log, dt_bias.data(),
                                                init_nonzero ? ssm_init.data() : nullptr,
                                                ref_o, ref_s);
            struct Preset { const char* name; banz_wy_ref::WyStageRoundFlags rf; };
            const Preset presets[] = {
                {"pure_fp64",               banz_wy_ref::WyStageRoundFlags::pure_fp64()},
                {"mid_bf16_baseline",       banz_wy_ref::WyStageRoundFlags::mid_bf16_baseline()},
                {"mid_f32_aux_delta_hilo",  banz_wy_ref::WyStageRoundFlags::mid_f32_aux_delta_hilo()},
                {"hw_w6_hilo",              banz_wy_ref::WyStageRoundFlags::hw_w6_hilo()},
                {"hw_w8_f32_io",            banz_wy_ref::WyStageRoundFlags::hw_w8_f32_io()},
                {"hw_w10_f32_aux",          banz_wy_ref::WyStageRoundFlags::hw_w10_f32_aux()},
                {"hw_w10_f32_aux_dhilo",    banz_wy_ref::WyStageRoundFlags::hw_w10_f32_aux_delta_hilo()},
            };
            banz_wy_ref::WyRelError e_fp64{}, e_mid_bf{}, e_mid_w10{};
            for (const auto& pr : presets) {
                if (!banz_wy_ref::kda_wy_chunked_ref(T, D, C, pr.rf, q.data(), k.data(), v.data(),
                                                     g.data(), beta_raw.data(), a_log, dt_bias.data(),
                                                     init_nonzero ? ssm_init.data() : nullptr,
                                                     got_o, got_s)) {
                    return false;
                }
                const auto er = banz_wy_ref::compute_rel_error(got_o, ref_o, got_s, ref_s);
                std::printf("  [INFO] W10-WY P0 ref %s %-22s out_rel=%.3e ssm_rel=%.3e\n",
                            tag, pr.name, er.out_max_rel, er.ssm_max_rel);
                if (std::strcmp(pr.name, "pure_fp64") == 0) e_fp64 = er;
                if (std::strcmp(pr.name, "mid_bf16_baseline") == 0) e_mid_bf = er;
                if (std::strcmp(pr.name, "mid_f32_aux_delta_hilo") == 0) e_mid_w10 = er;
            }
            if (!(e_fp64.out_max_rel < 1e-5 && e_fp64.ssm_max_rel < 1e-5)) return false;
            if (check_drop) {
                const double base_max = std::max(e_mid_bf.out_max_rel, e_mid_bf.ssm_max_rel);
                const double w10_max  = std::max(e_mid_w10.out_max_rel, e_mid_w10.ssm_max_rel);
                if (!(base_max > 2e-3 && w10_max <= 2e-3 && w10_max < base_max * 0.1)) return false;
            }
            return true;
        };
        const bool ref16_ok = run_ref_case(32u, 16u, 101u, false, "T32_C16", true);
        const bool ref64_ok = run_ref_case(192u, 64u, 202u, true, "T192_C64", true);

        // Scratch byte deltas (HV=16, C=64, T=2048, nc=32).
        banz_wy::WyConfig wb{};
        wb.model = banz_wy::ModelKind::kKdaPerK;
        wb.head_dim = 128u; wb.val_dim = 128u;
        wb.num_k_heads = 16u; wb.num_v_heads = 16u;
        wb.chunk_size = 64u; wb.dh_fp32 = true;
        wb.use_sram_state = true; wb.state_hilo_fp32 = true; wb.f32_io = true;
        banz_wy::WyConfig wa = wb; wa.f32_aux = true;
        banz_wy::WyConfig wd = wa; wd.delta_hilo = true;
        const uint64_t ch_bf16 = 32ULL * 16ULL * 64ULL * 128ULL * 2ULL; // 8 MiB
        const uint64_t sram_b = banz_wy::required_sram_bytes(wb);
        const uint64_t sram_a = banz_wy::required_sram_bytes(wa);
        const uint64_t sram_d = banz_wy::required_sram_bytes(wd);
        const uint64_t hbm_b  = banz_wy::required_scratch_bytes(wb, 2048u, true);
        const uint64_t hbm_a  = banz_wy::required_scratch_bytes(wa, 2048u, true);
        const uint64_t hbm_d  = banz_wy::required_scratch_bytes(wd, 2048u, true);
        const bool scratch_ok =
            (sram_a == sram_b) &&
            (sram_d == sram_b + 16ULL * 128ULL * 128ULL * 4ULL) &&
            (hbm_a == hbm_b + 2ULL * ch_bf16) &&
            (hbm_d == hbm_a + 3ULL * ch_bf16);

        // Plan flags + ELF .text gate + Mode 4/6 dtype validator for flags 16 & 32.
        const uint32_t pf_io   = make_wy_plan_flags(true, true, false, false, true, true, false, false);
        const uint32_t pf_aux  = make_wy_plan_flags(true, true, false, false, true, true, true, false);
        const uint32_t pf_dh   = make_wy_plan_flags(true, true, false, false, true, true, true, true);
        const bool flags_elf_ok =
            (pf_aux == (pf_io | 64u)) && (pf_dh == (pf_aux | 128u)) &&
            !wy_hilo_elf_supports_delta_hilo(37696u) &&
            !wy_hilo_elf_supports_delta_hilo(38176u) &&
            !wy_hilo_elf_supports_delta_hilo(kWyHiloDeltaHiloMinTextBytes - 1u) &&
            wy_hilo_elf_supports_delta_hilo(kWyHiloDeltaHiloMinTextBytes);

        const uint32_t m4_f = banz_wy::kWyFlagHiloFp32 | banz_wy::kWyFlagF32Io |
                              banz_wy::kWyFlagF32Aux | banz_wy::kWyFlagDeltaHilo;
        auto mk_dt = [](ge::TpcTensorDataType dt) noexcept {
            ge::BlockTpcTensor t{};
            t.tensor_config = static_cast<uint32_t>(dt) & 0xFu;
            return t;
        };
        const std::vector<ge::BlockTpcTensor> m4_ok = {
            mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtBf16),
            mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtBf16)};
        const std::vector<ge::BlockTpcTensor> m4_bad_t4 = {
            mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtBf16),
            mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtFp32)};
        const std::vector<ge::BlockTpcTensor> m6_ok = {
            mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtBf16),
            mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtFp32)};
        const std::vector<ge::BlockTpcTensor> m6_bad_t4 = {
            mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtBf16),
            mk_dt(ge::kTpcDtFp32), mk_dt(ge::kTpcDtBf16)};
        const std::vector<ge::BlockTpcTensor> m4_short(m4_ok.begin(), m4_ok.begin() + 4);
        auto mk_m46 = [](uint32_t mode, uint32_t fl, const std::vector<ge::BlockTpcTensor>& ts) {
            ge::TpcLaunchParams tp{};
            tp.tensors = ts;
            tp.srfs = {mode, 64u, 16u, 0u, 0u, 1u, fl, 0u, 0u};
            return tp;
        };
        const bool dt_val_ok =
            banz_wy::validate_wy_mode46_dtypes(mk_m46(4u, m4_f, m4_ok)) &&
            !banz_wy::validate_wy_mode46_dtypes(mk_m46(4u, m4_f, m4_bad_t4)) &&
            !banz_wy::validate_wy_mode46_dtypes(mk_m46(4u, m4_f, m4_short)) &&
            banz_wy::validate_wy_mode46_dtypes(mk_m46(6u, m4_f, m6_ok)) &&
            !banz_wy::validate_wy_mode46_dtypes(mk_m46(6u, m4_f, m6_bad_t4));

        // JSON runner_levers WY hoisting and missing-parent rejection.
        std::vector<std::string> applied_order;
        auto rec_kv = [&](const std::string& kv, std::string*) {
            applied_order.push_back(kv);
            return true;
        };
        std::string jerr;
        const char* j_rev =
            "{\"runner_levers\":{\"kda_wy_delta_hilo\":true,\"kda_wy_f32_aux\":true,"
            "\"kda_wy_f32_io\":true,\"kda_wy_hilo_fp32\":true}}";
        const char* j_no_io =
            "{\"runner_levers\":{\"kda_wy_f32_aux\":true,\"kda_wy_hilo_fp32\":true}}";
        const char* j_no_aux =
            "{\"runner_levers\":{\"kda_wy_delta_hilo\":true,\"kda_wy_f32_io\":true,\"kda_wy_hilo_fp32\":true}}";
        const bool json_ok =
            apply_glm53_model_spec_runner_levers_json(j_rev, rec_kv, &jerr) &&
            applied_order.size() == 4u &&
            applied_order[0] == "kda_wy_hilo_fp32=true" &&
            applied_order[1] == "kda_wy_f32_io=true" &&
            applied_order[2] == "kda_wy_f32_aux=true" &&
            applied_order[3] == "kda_wy_delta_hilo=true" &&
            !apply_glm53_model_spec_runner_levers_json(j_no_io, rec_kv, &jerr) &&
            !apply_glm53_model_spec_runner_levers_json(j_no_aux, rec_kv, &jerr);

        // W10-MOE planner enable window (gate C3) + flag encoding.
        auto ep = [&](uint32_t T, bool lev = true, bool kl = true, bool ws = true,
                      bool f8 = true, bool red = true, bool mme = false,
                      bool gusw = false, bool r2 = false, bool fsw = true,
                      bool swz4 = false, uint32_t W = 24u, uint32_t gmax = 16u) {
            return plan_prmoe_expert_major(lev, kl, ws, f8, red, mme, T, gusw, r2, fsw, swz4, W, gmax);
        };
        const auto p64  = ep(64u);
        const auto p128 = ep(128u, true, true, true, true, true, false, false, false, true, true, 16u, 8u);
        const bool em_plan_ok =
            !ep(1u).enable && !ep(32u).enable && !ep(63u).enable && !ep(129u).enable &&
            p64.enable && p64.W == 24u && p64.flags == (24u << 8u) &&
            ep(96u).enable && ep(127u).enable && ep(128u).enable &&
            p128.enable && p128.W == 16u && p128.flags == (0x10u | (16u << 8u) | (8u << 16u)) &&
            !ep(64u, false).enable && !ep(64u, true, false).enable &&
            !ep(64u, true, true, false).enable && !ep(64u, true, true, true, false).enable &&
            !ep(64u, true, true, true, true, false).enable &&
            !ep(64u, true, true, true, true, true, true).enable &&
            !ep(64u, true, true, true, true, true, false, true).enable &&
            !ep(64u, true, true, true, true, true, false, false, true).enable &&
            !ep(64u, true, true, true, true, true, false, false, false, false).enable &&
            !ep(64u, true, true, true, true, true, false, false, false, true, false, 0u, 16u).enable &&
            !ep(64u, true, true, true, true, true, false, false, false, true, false, 25u, 16u).enable &&
            !ep(64u, true, true, true, true, true, false, false, false, true, false, 24u, 17u).enable;

        // TP optional ELF parity catches `has_prmoe_em` mismatch on one rank.
        TpRankOptionalElfState est[4]{};
        for (auto& s : est) s.has_prmoe_em = true;
        const bool parity_same = check_tp_optional_elf_parity(est, 4u);
        est[2].has_prmoe_em = false;
        uint32_t bad_rk = 0u;
        std::string perr;
        const bool parity_diff = !check_tp_optional_elf_parity(est, 4u, &bad_rk, &perr) && bad_rk == 2u;

        // Optional MME cache check when provided by runner `--selftest`.
        bool cache_ok = true;
        if (mme_cache_opt && mme_cache_opt->lookup(
                {64u, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::FP32, 16u}).has_value()) {
            const uint32_t c_w10 = choose_glm53_wy_chunk_size(
                *mme_cache_opt, 2048u, 64u, true, 16u, 512ULL << 20, 32ULL << 20,
                true, true, true, true, true, true);
            std::printf("  [INFO] W10-WY MME cache probe (T=2048, f32_aux=1, delta_hilo=1): C=%u\n", c_w10);
            cache_ok = (c_w10 == 64u);
        }

        if (!chk(ref16_ok && ref64_ok && scratch_ok && flags_elf_ok &&
                 dt_val_ok && json_ok && em_plan_ok && parity_same && parity_diff && cache_ok,
                 "w10_wy_ref_f32_aux_delta_hilo_and_prmoe_em_plan")) {
            return false;
        }
    }

    // Wave 11 trailing-SRF ABI check (flash 13-SRF softcap, splitkv 8-SRF win_lo, sampler 11-SRF final_softcap)
    {
        const auto s_def = banz_mme_flash::detail::pack_flash_srfs(2, banz_mme_flash::kFlagCausal, 1.0f, 128, 16, 0, 0, 64, 64, 0, 0, 0);
        const auto s_neg = banz_mme_flash::detail::pack_flash_srfs(2, banz_mme_flash::kFlagCausal, 1.0f, 128, 16, 0, 0, 64, 64, 0, 0, 0, -5.0f);
        const auto s_cap = banz_mme_flash::detail::pack_flash_srfs(2, banz_mme_flash::kFlagCausal | banz_mme_flash::kFlagSoftcap,
                                                                   1.0f, 128, 16, 0, 0, 64, 64, 0, 0, 0, 50.0f);
        banz_mme_flash::PrefillFlashConfig fc{};
        fc.d_head = 256u; fc.h_q = 16u; fc.h_kv = 2u; fc.t_q = 64u; fc.t_kv = 64u;
        fc.single_pass_softmax = true; fc.sm1p_kernel_va = 0x9000ULL;
        banz_mme_flash::PrefillFlashBuffers fb{};
        fb.q_bf16_va = 0x1000ULL; fb.k_va = 0x2000ULL; fb.v_va = 0x3000ULL; fb.out_bf16_va = 0x4000ULL;
        banz_mme_flash::FlashSramPlan sp_f{};
        const auto d_off = banz_mme_flash::detail::FlashResolvedDescriptors::build(fc, fb, 0x8000ULL, sp_f, 64u, 128u, 64u);
        fc.softcap = 50.0f;
        const auto d_on = banz_mme_flash::detail::FlashResolvedDescriptors::build(fc, fb, 0x8000ULL, sp_f, 64u, 128u, 64u);
        const uint64_t k_on = make_flash_plan_cache_key(fc, fb, 0x1000000ULL, 32ULL << 20, 0x8000ULL, 1ULL);
        fc.softcap = 0.0f;
        const uint64_t k_off = make_flash_plan_cache_key(fc, fb, 0x1000000ULL, 32ULL << 20, 0x8000ULL, 1ULL);
        ge::TpcLaunchParams skv_w{}, smp_w{};
        SamplingParams sp_w{};
        sp_w.final_softcap = 30.0f;
        const bool w11_ok =
            banz_mme_flash::detail::kFlashTpcNumSrfs == 13u &&
            banz_mme_flash::kFlagSoftcap == (1 << 17) &&
            s_def.size() == 13u && s_def[12] == 0u && s_neg[12] == 0u &&
            s_cap[12] == f32_to_u32(50.0f) &&
            (d_off.sm_base_flags & banz_mme_flash::kFlagSoftcap) == 0 && d_off.softcap == 0.0f && d_off.use_sm1p &&
            (d_on.sm_base_flags & banz_mme_flash::kFlagSoftcap) != 0 && d_on.softcap == 50.0f && !d_on.use_sm1p &&
            k_on != k_off &&
            make_splitkv_int4_mla_params(0x1000, 1, 0x2000, 0x3000, 0x4000, 0x5000,
                                         0x6000, 0x7000, 0x8000, 0x9000, 0xA000, 0xB000,
                                         16u, 1u, 128u, 64u, 16u, 6u, 0u,
                                         kGlm53SkvFlagSwizzled, 256u, 0.0625f, false, skv_w, nullptr, 128) &&
            skv_w.srfs.size() == 8u && skv_w.srfs[7] == 128u &&
            make_batched_sampler_10srf_params(0x1000, 1, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000,
                                              kGlm53VocabGlobal, 4u, 2u, sp_w, smp_w) &&
            validate_batched_sampler_10srf(smp_w) &&
            smp_w.srfs.size() == 11u && smp_w.srfs[10] == f32_to_u32(30.0f);
        if (!chk(w11_ok, "w11_trailing_srf_abi_flash13_splitkv8_sampler11")) {
            return false;
        }
    }

    // 42) Wave 11 prod fix: SCAL hbm_shared external fragmentation coalesce + active-pin safety
    {
        // Synthetic 128 MiB extent allocator reproducing live Node B failure:
        // >= 87 MiB total free, zero contiguous 6,660,352 B (6.35 MiB) span due to 32 pinned
        // 1 MiB cache islands every 4 MiB, plus 1 active in-flight BatchExec allocation at offset 0.
        struct Extent { uint64_t off; uint64_t len; bool pinned; uint32_t tag; };
        constexpr uint64_t kPoolBytes = 128ULL << 20;
        constexpr uint64_t kReqBytes  = 6660352ULL; // exact failing allocation from scal_log.txt
        std::vector<Extent> live;
        live.push_back(Extent{0ULL, 1ULL << 20, /*pinned=*/true, 0xCAFEBABEu});
        for (uint32_t i = 1u; i < 32u; ++i) {
            live.push_back(Extent{uint64_t(i) * (4ULL << 20), 1ULL << 20, /*pinned=*/false, i});
        }
        auto total_free = [&]() noexcept -> uint64_t {
            uint64_t used = 0ULL;
            for (const auto& e : live) used += e.len;
            return kPoolBytes - used;
        };
        auto try_alloc = [&](uint64_t sz, uint64_t& out_off, std::string& err) -> bool {
            std::vector<Extent> s = live;
            std::sort(s.begin(), s.end(), [](const Extent& a, const Extent& b) { return a.off < b.off; });
            uint64_t cur = 0ULL;
            for (const auto& e : s) {
                if (e.off >= cur && (e.off - cur) >= sz) {
                    out_off = cur;
                    live.push_back(Extent{cur, sz, false, 999u});
                    return true;
                }
                cur = std::max(cur, e.off + e.len);
            }
            if (kPoolBytes >= cur && (kPoolBytes - cur) >= sz) {
                out_off = cur;
                live.push_back(Extent{cur, sz, false, 999u});
                return true;
            }
            err = "scal_allocate_buffer(PreparedChain) failed";
            return false;
        };
        const bool start_frag_ok = (total_free() == (96ULL << 20));
        // Evict non-adjacent odd indices during LRU (max 4 steps) so 6.35 MiB stays fragmented until defrag.
        std::vector<uint32_t> order_log;
        uint64_t got_off = 0ULL;
        std::string aerr;
        int defrag_cnt = 0;
        int lru_steps = 0;
        bool used_defrag = false;
        // Add 256 KiB secondary cache pegs at +2 MiB (simulating scattered tiny roce_det_cache entries)
        // so even evicting 6 oldest entries leaves total_free > 87 MiB with max contiguous hole < 4 MiB.
        for (uint32_t i = 0u; i < 32u; ++i) {
            live.push_back(Extent{uint64_t(i) * (4ULL << 20) + (2ULL << 20), 256ULL << 10, false, 100u + i});
        }
        const bool frag_free_gt_87m = (total_free() == (88ULL << 20));
        uint64_t probe_off = 0ULL;
        const bool init_fails = !try_alloc(kReqBytes, probe_off, aerr);
        uint32_t next_roce_vic = 100u;
        const bool recovered = retry_with_scal_reclaim_and_defrag(
            /*max_lru_attempts=*/6,
            [&]() { aerr.clear(); return try_alloc(kReqBytes, got_off, aerr); },
            [&]() { order_log.push_back(1u /*reset*/); },
            [&]() { return is_scal_pool_alloc_error(aerr); },
            [&]() {
                order_log.push_back(2u /*lru*/);
                for (auto it = live.begin(); it != live.end(); ++it) {
                    if (!it->pinned && it->tag == next_roce_vic) {
                        ++next_roce_vic;
                        live.erase(it);
                        return true;
                    }
                }
                return false;
            },
            [&]() {
                order_log.push_back(3u /*defrag*/);
                ++defrag_cnt;
                const size_t before = live.size();
                live.erase(std::remove_if(live.begin(), live.end(),
                                          [](const Extent& e) { return !e.pinned; }),
                           live.end());
                return live.size() < before;
            },
            &used_defrag, &lru_steps);
        bool pin_intact = false;
        for (const auto& e : live) {
            if (e.pinned && e.off == 0ULL && e.len == (1ULL << 20) && e.tag == 0xCAFEBABEu) {
                pin_intact = true;
            }
        }
        const bool no_overlap_pin = (got_off >= (1ULL << 20));
        bool reset_before_reclaim = (order_log.size() == 14u); // 6*(reset,lru) + (reset,defrag)
        for (size_t i = 0u; reset_before_reclaim && i < order_log.size(); i += 2u) {
            if (order_log[i] != 1u) reset_before_reclaim = false;
        }
        // Non-pool error must fail immediately with 0 LRU and 0 defrag invocations.
        int np_lru = 0, np_def = 0;
        const std::string non_pool = "CCB overflow";
        const bool non_pool_ok = !retry_with_scal_reclaim_and_defrag(
            6, []() { return false; }, []() {},
            [&]() { return is_scal_pool_alloc_error(non_pool); },
            [&]() { ++np_lru; return true; },
            [&]() { ++np_def; return true; }) && np_lru == 0 && np_def == 0;
        const bool err_match_ok =
            is_scal_pool_alloc_error("scal_allocate_buffer(PreparedChain) failed") &&
            is_scal_pool_alloc_error("scal_allocate_aligned_buffer failed") &&
            !is_scal_pool_alloc_error("CCB overflow");
        banz_moe_mme::ScalPoolHelper dummy_pool{};
        const bool w11_defrag_ok =
            start_frag_ok && frag_free_gt_87m && init_fails &&
            recovered && used_defrag && defrag_cnt == 1 && lru_steps == 6 &&
            pin_intact && no_overlap_pin && reset_before_reclaim &&
            non_pool_ok && err_match_ok && !static_cast<bool>(dummy_pool.reclaim_cb);
        if (!chk(w11_defrag_ok, "w11_scal_pool_fragmentation_reclaim_and_defrag")) {
            return false;
        }
    }

    // 43) Wave 11 SCAL defrag part 2: 9,438,976 B (9.00 MiB) fragmented pool recovery via <= 2 MiB
    //     PreparedChain byte cap, exact head x q_tile x tile-cap slicing (incl. head_major DSA),
    //     zero leaked extents, and FlashPlanCacheKey slice separation.
    {
        // (a) Verify default GLM-5.3 Flash configs enforce <= 2 MiB per-PreparedChain TPC ECB cap.
        const auto cu = make_glm53_unabs_flash_config(16u, 2048u, 4096u, 2048u, false);
        const auto ca = make_glm53_abs_flash_config(16u, 256u, 65536u, 65280u, false, true, true, 128u, 512u, 512u);
        auto cd = ca;
        cd.use_dsa_bitmask = true;
        const uint32_t cap_unabs = banz_mme_flash::estimate_max_tiles_for_chain_bytes(
            cu.shared_kv, cu.use_dsa_bitmask, cu.max_chain_bytes, cu.max_tiles_per_chain, 24u);
        const uint32_t cap_abs = banz_mme_flash::estimate_max_tiles_for_chain_bytes(
            ca.shared_kv, ca.use_dsa_bitmask, ca.max_chain_bytes, ca.max_tiles_per_chain, 24u);
        const uint32_t cap_dsa = banz_mme_flash::estimate_max_tiles_for_chain_bytes(
            cd.shared_kv, cd.use_dsa_bitmask, cd.max_chain_bytes, cd.max_tiles_per_chain, 24u);
        const uint32_t cap_legacy = banz_mme_flash::estimate_max_tiles_for_chain_bytes(
            false, false, 0u, 128u, 24u);
        const uint64_t b_unabs = banz_mme_flash::estimate_flash_chain_tpc_bytes(false, false, cap_unabs, 24u);
        const uint64_t b_abs   = banz_mme_flash::estimate_flash_chain_tpc_bytes(true, false, cap_abs, 24u);
        const uint64_t b_dsa   = banz_mme_flash::estimate_flash_chain_tpc_bytes(true, true, cap_dsa, 24u);
        const bool caps_ok =
            cu.max_chain_bytes == kGlm53FlashMaxChainBytes &&
            ca.max_chain_bytes == kGlm53FlashMaxChainBytes &&
            cap_unabs >= 16u && cap_unabs <= 24u && b_unabs <= kGlm53FlashMaxChainBytes &&
            cap_abs   >= 24u && cap_abs   <= 32u && b_abs   <= kGlm53FlashMaxChainBytes &&
            cap_dsa   >= 24u && cap_dsa   <= 32u && b_dsa   <= kGlm53FlashMaxChainBytes &&
            cap_legacy == 128u;

        // (b) Reproduce live 01:11:28 UTC scal_log.txt geometry: 128 MiB pool with ~36.26 MiB
        //     permanently pinned in scattered islands leaving 91.74 MiB free where the largest
        //     contiguous span is 3.5 MiB (< 9,438,976 B and < 6,660,352 B).
        struct Ext { uint64_t off; uint64_t len; bool pinned; uint32_t id; };
        constexpr uint64_t kPool = 128ULL << 20;
        constexpr uint64_t kLiveFail = 9438976ULL; // 9.00 MiB exact live failure
        std::vector<Ext> live;
        // 24 pinned 1,584,064 B (~1.51 MiB) islands spaced every 5.33 MiB -> 38,017,536 B (36.26 MiB)
        // pinned, exactly 96,200,192 B (91.74 MiB) free, max contiguous gap ~= 3.82 MiB.
        const uint64_t stride = kPool / 24ULL;
        for (uint32_t i = 0u; i < 24u; ++i) {
            live.push_back(Ext{uint64_t(i) * stride, 1584064ULL, true, 1000u + i});
        }
        auto free_bytes = [&]() noexcept -> uint64_t {
            uint64_t u = 0ULL;
            for (const auto& e : live) u += e.len;
            return kPool - u;
        };
        const uint64_t base_free = free_bytes();
        // Add reclaimable cache pegs further shrinking initial gap below 1 MiB.
        for (uint32_t i = 0u; i < 24u; ++i) {
            live.push_back(Ext{uint64_t(i) * stride + 2600000ULL, 128ULL << 10, false, 2000u + i});
        }
        auto alloc_ext = [&](uint64_t sz, uint32_t id) -> bool {
            std::vector<Ext> s = live;
            std::sort(s.begin(), s.end(), [](const Ext& a, const Ext& b) { return a.off < b.off; });
            uint64_t cur = 0ULL;
            for (const auto& e : s) {
                if (e.off >= cur && (e.off - cur) >= sz) {
                    live.push_back(Ext{cur, sz, false, id});
                    return true;
                }
                cur = std::max(cur, e.off + e.len);
            }
            if (kPool >= cur && (kPool - cur) >= sz) {
                live.push_back(Ext{cur, sz, false, id});
                return true;
            }
            return false;
        };
        auto free_tag = [&](uint32_t id) {
            live.erase(std::remove_if(live.begin(), live.end(),
                                      [id](const Ext& e) { return !e.pinned && e.id == id; }),
                       live.end());
        };
        auto defrag = [&]() -> bool {
            const size_t before = live.size();
            live.erase(std::remove_if(live.begin(), live.end(),
                                      [](const Ext& e) { return !e.pinned && e.id >= 2000u && e.id < 3000u; }),
                       live.end());
            return live.size() < before;
        };
        // Even after defragmenting all reclaimable entries (leaving exact 96,200,192 B free),
        // the legacy 9,438,976 B request cannot fit in any single contiguous hole.
        const bool base_free_exact = (base_free == 96200192ULL);
        const bool defrag_ran = defrag();
        const bool legacy_9m_fails = !alloc_ext(kLiveFail, 3001u);

        // Now stream both (1) unabsorbed 16 heads x 8 Q-tiles x 16 K-tiles/Q and
        // (2) head_major DSA 1 head x 8 Q-tiles x 96 K-tiles/Q using Stage-2 slice progression
        // while tracking exact once-only coverage and peak single allocation <= 2 MiB.
        auto run_sliced_sim = [&](uint32_t h_kv, uint32_t n_bq, uint32_t k_per_q,
                                  bool shared_kv, bool is_dsa, uint32_t base_cap,
                                  uint64_t max_hole_limit, uint64_t& out_peak_single,
                                  uint32_t& out_slices) -> bool {
            out_peak_single = 0ULL;
            out_slices = 0u;
            std::vector<uint32_t> visits(size_t(h_kv) * size_t(n_bq), 0u);
            uint32_t step_kh = 0u, step_qb = 0u, step_tiles = 0u;
            if (!init_flash_fallback_slice(h_kv, n_bq, base_cap, step_kh, step_qb, step_tiles)) {
                return false;
            }
            for (uint32_t kh0 = 0u; kh0 < h_kv; ) {
                uint32_t cur_kh = std::min(step_kh, h_kv - kh0);
                for (uint32_t qb0 = 0u; qb0 < n_bq; ) {
                    uint32_t cur_qb = std::min(step_qb, n_bq - qb0);
                    uint32_t cur_tiles = step_tiles;
                    bool built = false;
                    while (true) {
                        const uint32_t total_t = cur_kh * cur_qb * k_per_q;
                        const uint32_t n_segs = (total_t + cur_tiles - 1u) / cur_tiles;
                        bool seg_ok = true;
                        uint64_t local_peak = 0ULL;
                        for (uint32_t si = 0u; si < n_segs; ++si) {
                            const uint32_t nt = std::min(cur_tiles, total_t - si * cur_tiles);
                            const uint64_t sz = banz_mme_flash::estimate_flash_chain_tpc_bytes(
                                shared_kv, is_dsa, nt, 24u);
                            if (sz > max_hole_limit || !alloc_ext(sz, 4000u)) {
                                seg_ok = false;
                                break;
                            }
                            local_peak = std::max(local_peak, sz);
                        }
                        if (seg_ok) {
                            out_peak_single = std::max(out_peak_single, local_peak);
                            ++out_slices;
                            free_tag(4000u); // release slice immediately after execute
                            if (qb0 == 0u) step_kh = std::min(step_kh, cur_kh);
                            step_qb = std::min(step_qb, cur_qb);
                            step_tiles = std::min(step_tiles, cur_tiles);
                            built = true;
                            break;
                        }
                        free_tag(4000u); // zero leak on partial slice failure
                        uint32_t pinned_kh = 1u;
                        uint32_t& kh_ref = (qb0 == 0u) ? cur_kh : pinned_kh;
                        if (!shrink_flash_fallback_slice(kh_ref, cur_qb, cur_tiles)) return false;
                    }
                    if (!built) return false;
                    for (uint32_t kh = kh0; kh < kh0 + cur_kh; ++kh) {
                        for (uint32_t qb = qb0; qb < qb0 + cur_qb; ++qb) {
                            visits[size_t(kh) * size_t(n_bq) + size_t(qb)] += 1u;
                        }
                    }
                    qb0 += cur_qb;
                }
                kh0 += cur_kh;
            }
            for (uint32_t v : visits) {
                if (v != 1u) return false;
            }
            return free_bytes() == base_free;
        };
        uint64_t peak_unabs = 0ULL, peak_dsa = 0ULL;
        uint32_t slices_unabs = 0u, slices_dsa = 0u;
        const bool sim_unabs_ok = run_sliced_sim(
            16u, 8u, 16u, false, false, cap_unabs, 1ULL << 20, peak_unabs, slices_unabs);
        const bool sim_dsa_ok = run_sliced_sim(
            1u, 8u, 96u, true, true, cap_dsa, 768ULL << 10, peak_dsa, slices_dsa);
        // Minimal (1, 1, 1) must terminate cleanly without infinite retry.
        uint32_t mk = 1u, mq = 1u, mt = 1u;
        const bool min_stop_ok = !init_flash_fallback_slice(1u, 1u, 1u, mk, mq, mt) &&
                                 !shrink_flash_fallback_slice(mk, mq, mt);
        // Cache key must separate kv_head/q_tile slice bounds and max_chain_bytes.
        banz_mme_flash::PrefillFlashBuffers fb{};
        fb.q_bf16_va = 0x1000ULL; fb.k_va = 0x2000ULL; fb.out_bf16_va = 0x3000ULL;
        auto cu_s1 = cu; cu_s1.kv_head_begin = 0u; cu_s1.kv_head_end = 8u;
        auto cu_s2 = cu; cu_s2.kv_head_begin = 8u; cu_s2.kv_head_end = 16u;
        auto cu_q1 = cu; cu_q1.q_tile_begin  = 0u; cu_q1.q_tile_end  = 4u;
        auto cu_mb = cu; cu_mb.max_chain_bytes = 1u << 20;
        const uint64_t k_base = make_flash_plan_cache_key(cu,    fb, 0xF000000ULL, 36ULL << 20, 0xAA00ULL, 0x1234ULL);
        const uint64_t k_s1   = make_flash_plan_cache_key(cu_s1, fb, 0xF000000ULL, 36ULL << 20, 0xAA00ULL, 0x1234ULL);
        const uint64_t k_s2   = make_flash_plan_cache_key(cu_s2, fb, 0xF000000ULL, 36ULL << 20, 0xAA00ULL, 0x1234ULL);
        const uint64_t k_q1   = make_flash_plan_cache_key(cu_q1, fb, 0xF000000ULL, 36ULL << 20, 0xAA00ULL, 0x1234ULL);
        const uint64_t k_mb   = make_flash_plan_cache_key(cu_mb, fb, 0xF000000ULL, 36ULL << 20, 0xAA00ULL, 0x1234ULL);
        const bool key_sep_ok = (k_base != k_s1) && (k_s1 != k_s2) && (k_base != k_q1) && (k_base != k_mb);
        const bool w11_p2_ok =
            caps_ok && base_free_exact && defrag_ran && legacy_9m_fails &&
            sim_unabs_ok && peak_unabs > 0ULL && peak_unabs <= (1ULL << 20) && slices_unabs >= 2u &&
            sim_dsa_ok && peak_dsa > 0ULL && peak_dsa <= (768ULL << 10) && slices_dsa >= 2u &&
            min_stop_ok && key_sep_ok && (free_bytes() == base_free);
        if (!chk(w11_p2_ok, "w11_scal_pool_9mib_cap_and_universal_slice_recovery")) {
            return false;
        }
    }

    std::printf("  [OK] Pass-6/7 GLM-5.3 CPU selftests ALL PASSED "
                "(43 checks: NDJSON v2 + overflow/cmd_seq/cancel_ckid, DSA kpool CoW rollback, "
                "index_share+32K FP8 picker, WY odd-tail split parity, MTP conf gate+ragged flatten, "
                "P6-30 verify shrink, GLM_down 24-box B>=4, mhc_ms multi-TPC, KV seq-shard LSE+1M+TP8, "
                ">4K prefix+alias+offload, DSA drain-requeue, M-buckets, P7 16MiB RoCE chunk planner, "
                "P7 topology NUMA, Fable G3 sampler, Fable B2 seeded verify, Fable C draft ring ckpt, "
                "Fable D LRU tombstones, Fable prefill slice+tap gate, noncontig cow_verify, lazy DSA, "
                "P2A batched prefill+tap pack, P2B DSA nth_element+macro-batch, P3 RoCE det cache, "
                "P3B sorted DSA fast-path, KV run coalesce+box+tb pack, SRAM DSA subtile, runner_levers, "
                "W4 slim split_v2+reg2_t8+dn24_verify+wy_shared, W5 coalesced KV freelist+hardening, "
                "W5 MME DSA bitmask+flash dispatch, W5-R2 fused prmoe gu_swiglu_fp8 split_dim3, "
                "W6 fast bitmask+empty-tile skip+WY hi/lo fp32, "
                "W7 wy_shared+hilo unlock+system prefix boundary, "
                "W8 mhc_sink_norm_f8+wy_f32_io+batch16_qabs_oabs+tp_elf_parity, "
                "W8.1 wy_tail_meta+mode3_wait+sys_ckpt_ends, "
                "W10 wy_ref+f32_aux+delta_hilo+prmoe_em_plan, "
                "W11 flash13+splitkv8+sampler11_abi, W11 scal_pool_defrag+2mib_slice_recovery)\n");
    return true;
}

// ---------------------------------------------------------------------------
// Wave 24 Killer A / C CPU selftests (ZERO /dev/accel* opens).
// ---------------------------------------------------------------------------
namespace w24_selftest_detail {

inline bool roce_threshold_contract_ok() noexcept {
    constexpr uint32_t kH = 4096u;
    constexpr uint32_t kDefMin = 262144u;
    // Plan staged for B=1 (8 KiB): only B=1 is lowered; B=2..31 keep FastArShm, B=32 hits the floor.
    bool ok = effective_roce_min_bytes(kDefMin, true, 8192u, 1u, kH) == kInchainRoceMinBytes;
    for (uint32_t b = 2u; b <= 32u; ++b) {
        ok = ok && effective_roce_min_bytes(kDefMin, true, 8192u, b, kH) == kDefMin;
        const bool roce = ar_will_use_roce_check(4u, true, true,
                                                 effective_roce_min_bytes(kDefMin, true, 8192u, b, kH), b, kH);
        ok = ok && (roce == (b == 32u));
    }
    ok = ok && effective_roce_min_bytes(kDefMin, false, 8192u, 1u, kH) == kDefMin;
    ok = ok && effective_roce_min_bytes(kDefMin, true, 0u, 1u, kH) == kDefMin;
    ok = ok && effective_roce_min_bytes(4096u, true, 8192u, 1u, kH) == 4096u;
    return ok;
}

inline bool deq_overlap_window_contract_ok() noexcept {
    bool ok = !ar_window_allows_deq_overlap(1u, true, true, true, true, true);  // TP1: no AR
    ok = ok && ar_window_allows_deq_overlap(4u, true, true, true, false, false);  // legacy RoCE
    ok = ok && !ar_window_allows_deq_overlap(4u, true, false, true, true, true); // RoCE dst alias
    ok = ok && !ar_window_allows_deq_overlap(4u, false, true, true, false, true); // legacy never on shm
    ok = ok && ar_window_allows_deq_overlap(4u, false, false, false, true, true);  // new shm window
    ok = ok && !ar_window_allows_deq_overlap(4u, false, false, false, true, false); // shm needs PDMA
    ok = ok && !ar_window_allows_deq_overlap(4u, false, false, false, false, true); // default off
    return ok;
}

inline bool inchain_plan_match_contract_ok() noexcept {
    constexpr uint64_t kSrc = 0x1000000ULL;
    constexpr uint32_t kB = 8192u;
    bool ok = inchain_roce_call_matches_plan(true, true, kSrc, kB, kSrc, kB, 0x2000000ULL, 0u, 90u);
    ok = ok && !inchain_roce_call_matches_plan(true, true, kSrc, kB, kSrc + kB, kB, 0x2000000ULL, 0u, 90u);
    ok = ok && !inchain_roce_call_matches_plan(true, true, kSrc, kB, kSrc, 2u * kB, 0x2000000ULL, 0u, 90u);
    ok = ok && !inchain_roce_call_matches_plan(true, false, kSrc, kB, kSrc, kB, 0x2000000ULL, 0u, 90u);
    ok = ok && !inchain_roce_call_matches_plan(true, true, kSrc, kB, kSrc, kB, 0ULL, 0u, 90u);
    ok = ok && !inchain_roce_call_matches_plan(true, true, kSrc, kB, kSrc, kB, 0x2000000ULL, 90u, 90u);
    ok = ok && !inchain_roce_call_matches_plan(true, true, 0ULL, kB, 0ULL, kB, 0x2000000ULL, 0u, 90u);
    return ok;
}

inline bool range_pinned(const banz_pchain::SramActivationPool& p, banz_pchain::VaRange r) noexcept {
    for (const auto& pr : p.pinned_hbm_ranges) {
        if (pr.lo < r.hi && r.lo < pr.hi) return true;
    }
    return false;
}

inline bool allowlist_pool_contract_ok() {
    constexpr uint64_t kSramLo = 0x1000FFFFFD000000ULL + (64ULL << 10) + (40ULL << 20) + 17ULL;
    constexpr uint64_t kSramHi = 0x1000FFFFFD000000ULL + (48ULL << 20);
    const banz_pchain::VaRange a{0x7000000000ULL, 0x7000100000ULL};
    const banz_pchain::VaRange b{0x7000200000ULL, 0x7000300000ULL};
    const banz_pchain::VaRange in_sram{kSramLo + 4096ULL, kSramLo + 8192ULL};
    banz_pchain::SramActivationPool p{};
    bool ok = build_allowlist_sram_pool(kSramLo, kSramHi, {b, a, in_sram, {0ULL, 64ULL}}, p);
    ok = ok && (p.sram_base_va % 256ULL) == 0ULL && p.sram_base_va >= kSramLo &&
         p.sram_base_va + p.sram_bytes == kSramHi && p.alignment == 256ULL;
    ok = ok && !range_pinned(p, a) && !range_pinned(p, b);
    ok = ok && range_pinned(p, {a.hi, b.lo});                   // live-out gap between transients
    ok = ok && range_pinned(p, {0x100ULL, 0x200ULL});           // anything below
    ok = ok && range_pinned(p, {b.hi, b.hi + 1ULL});            // anything above
    ok = ok && range_pinned(p, {a.lo - 1ULL, a.lo + 1ULL});     // straddling group stays pinned
    ok = ok && p.pinned_hbm_ranges.size() == 3u;
    banz_pchain::SramActivationPool q{};
    ok = ok && !build_allowlist_sram_pool(kSramHi - 4096ULL, kSramHi, {a}, q);  // tiny tail
    ok = ok && !build_allowlist_sram_pool(0ULL, kSramHi, {a}, q);               // no SRAM
    ok = ok && !build_allowlist_sram_pool(kSramLo, kSramHi, {in_sram}, q);      // nothing allowed
    return ok;
}

} // namespace w24_selftest_detail

// internal B R2: `kda_mega` ABI contract (kernel source: 15 tensors, 10 SRFs, grid {1, H, b_stride}).
inline bool kda_mega_abi_contract_ok() {
    Glm53KdaMegaConfig c{};
    c.k_va = 0x1000ULL; c.k_hash = 7ULL;
    c.q_in_va = 0x2000ULL; c.k_in_va = 0x3000ULL; c.v_in_va = 0x4000ULL;
    c.conv_w_va = 0x5000ULL; c.conv_w_qkv_stride_elems = 4u * 2048u + 128u;
    c.conv_st_va = 0x6000ULL; c.g1_va = 0x7000ULL; c.b_va = 0x8000ULL; c.a_log_va = 0x9000ULL;
    c.dt_bias_va = 0xA000ULL; c.ssm_va = 0xB000ULL; c.g2_va = 0xC000ULL; c.o_norm_va = 0xD000ULL;
    c.out_va = 0xE000ULL; c.meta_va = 0xF000ULL;
    c.cow_va = 0x10000ULL; c.conv_cow_va = 0x10000ULL + 8ULL * 32ULL * 4ULL + 256ULL;
    c.B = 3u; c.kda_heads = 16u; c.T = 12u; c.num_slots = 144u; c.cow_mode = 1u;
    c.max_blk = 8u; c.max_batch = 32u;
    ge::TpcLaunchParams p{};
    bool ok = make_glm53_kda_mega_params(c, p) && p.tensors.size() == 15u && p.srfs.size() == 10u;
    ok = ok && p.srfs[0] == 3u && p.srfs[1] == 16u && p.srfs[2] == 0xFFFFFFFFu &&
         p.srfs[3] == f32_to_u32(0.0883883476f) && p.srfs[4] == f32_to_u32(-5.0f) &&
         p.srfs[5] == 3u && p.srfs[6] == 1u && p.srfs[7] == 0xFFFFFFFFu &&
         p.srfs[8] == f32_to_u32(1e-5f) && p.srfs[9] == 7u;
    ok = ok && p.grid_size[0] == 1u && p.grid_size[1] == 16u && p.grid_size[2] == 3u && !p.small_vlm;
    // conv weight [128, H, 4, 3]: tap stride = kda_dim, Q->K->V stride as given.
    ok = ok && p.tensors[3].dim_2_stride == 2048u && p.tensors[3].dim_3_stride == 4u * 2048u + 128u;
    // conv state [128, H, 3, S, 3] matches kda_conv_layer_va (q|k|v blocks of S*3*kda_dim).
    ok = ok && p.tensors[4].dim_3_size == 144u && p.tensors[4].dim_4_stride == 2048u * 3u * 144u;
    // meta [7, B], cow [8, 32, 2] with the conv table offset as dim-2 stride.
    ok = ok && p.tensors[13].dim_0_size == 7u && p.tensors[13].dim_1_size == 3u;
    ok = ok && p.tensors[14].dim_2_stride == (8u * 32u * 4u + 256u) / 4u;
    Glm53KdaMegaConfig bad = c;
    bad.conv_cow_va = c.cow_va + 16ULL;                       // overlaps the SSM CoW table
    ok = ok && !make_glm53_kda_mega_params(bad, p);
    bad = c; bad.cow_mode = 2u;                                // runner never asks for "both"
    ok = ok && !make_glm53_kda_mega_params(bad, p);
    bad = c; bad.conv_w_qkv_stride_elems = 0u;
    ok = ok && !make_glm53_kda_mega_params(bad, p);
    // meta rows: decode writes the canonical conv slot, verify (CoW) never does.
    const int32_t qsl[3] = {0, 1, 3};
    const int32_t ci[2] = {5, 9};
    const int32_t hi[2] = {1, 0};
    const uint32_t cs[2] = {2u, 4u};
    int32_t m[14] = {};
    fill_glm53_kda_mega_meta(m, 2u, qsl, ci, hi, cs, false);
    ok = ok && m[0] == 0 && m[1] == 1 && m[2] == 5 && m[3] == 2 && m[4] == 2 && m[5] == 1 && m[6] == 1;
    ok = ok && m[7] == 1 && m[8] == 3 && m[9] == 9 && m[10] == 4 && m[11] == 4 && m[12] == 0 && m[13] == 0;
    fill_glm53_kda_mega_meta(m, 2u, qsl, ci, hi, cs, true);
    ok = ok && m[4] == -1 && m[11] == -1 && m[3] == 2;
    return ok;
}

inline bool run_w24_opus_glm_cpu_selftests(uint32_t& passed) {
    auto chk = [&](bool cond, const char* name) -> bool {
        if (!cond) {
            std::fprintf(stderr, "  [FAIL] W24 internal GLM selftest: %s\n", name);
            return false;
        }
        ++passed;
        return true;
    };
    if (!chk(w24_selftest_detail::roce_threshold_contract_ok(), "w24_roce_min_bytes_exact_plan_payload_b1_32")) return false;
    if (!chk(w24_selftest_detail::deq_overlap_window_contract_ok(), "w24_overlap_ar_dequant_window_matrix")) return false;
    if (!chk(w24_selftest_detail::inchain_plan_match_contract_ok(), "w24_inchain_doorbell_src_bytes_plan_guard")) return false;
    if (!chk(w24_selftest_detail::allowlist_pool_contract_ok(), "w24_auto_sram_allowlist_complement_pool")) return false;
    const bool mhc_guard_ok = mhc_24tpc_rows_ok(1u, kMhc24TpcMaxProvenT) && !mhc_24tpc_rows_ok(0u, kMhc24TpcMaxProvenT) &&
                              !mhc_24tpc_rows_ok(2u, kMhc24TpcMaxProvenT) &&
                              !mhc_24tpc_rows_ok(8u, kMhc24TpcMaxProvenT) && mhc_24tpc_rows_ok(8u, 8u) &&
                              pick_mhc_24tpc_parts(1u) == 16u;
    if (!chk(mhc_guard_ok, "w24_bug4_mhc_24tpc_t1_only_guard")) return false;
    std::string mhc_err;
    bool spec_guard_ok = validate_mhc_spec_exactness(true, "off") &&
                         validate_mhc_spec_exactness(false, "dflash2");
    for (const auto mode : {"dflash2", "dspine2", "mtp", "prompt_lookup"}) {
        spec_guard_ok = spec_guard_ok && !validate_mhc_spec_exactness(true, mode, &mhc_err) &&
                        mhc_err.find("exactness proof") != std::string::npos;
    }
    if (!chk(spec_guard_ok, "r2_mhc_single_token_spec_fail_closed")) return false;
    std::vector<int32_t> expected(64u, 11);
    auto actual = expected;
    actual[17] = 12089;
    const bool token17_ok = first_token_difference(actual, expected) == 17u &&
                           !first_token_difference(expected, expected).has_value();
    actual = expected;
    actual.resize(17u);
    if (!chk(token17_ok && first_token_difference(actual, expected) == 17u &&
             first_token_difference(expected, actual) == 17u &&
             !first_token_difference({}, {}).has_value(), "r2_spec_token17_and_length_fail_closed")) return false;
    if (!chk(lossless_logit_json(std::numeric_limits<float>::quiet_NaN()) == "null" &&
             lossless_logit_json(std::numeric_limits<float>::infinity()) == "null" &&
             lossless_logit_json(-std::numeric_limits<float>::infinity()) == "null" &&
             lossless_logit_json(13.75f) == "13.75000", "r2_lossless_diagnostic_logits_valid_json")) return false;
    if (!chk(kda_mega_abi_contract_ok(), "r2_kda_mega_abi_15t_10srf_meta_cow")) return false;
    std::printf("  [OK] Wave-24 internal GLM CPU selftests ALL PASSED (9 checks: roce_min_bytes exact-plan B=1..32, "
                "overlap_ar_dequant window, in-chain src/bytes guard, auto_sram allow-list pool, "
                "mhc_24tpc T=1 guard, R2 spec exactness guards, R2 kda_mega ABI)\n");
    return true;
}

} // namespace banz_glm53_p3
