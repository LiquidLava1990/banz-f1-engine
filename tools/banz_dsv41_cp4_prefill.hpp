// SPDX-License-Identifier: Apache-2.0
#pragma once
// 4-Way Context-Parallel (CP4) Prefill Engine for DeepSeek V4.1 1214 (`tools/banz_dsv41_cp4_prefill.hpp`).
//
// Controlled by:
//   - BANZ_DSV41_CP4_PREFILL      : Opt-in master toggle (default "0"; "1" enables CP4 prefill on TP4).
//   - BANZ_DSV41_CP4_MIN_TOKENS   : Minimum contiguous uncached single-slot prefill tokens to trigger CP4
//                                   (default 4096, valid range [256 .. 131072]).
//   - BANZ_DSV41_CP4_SLICE_ROWS   : Per-rank attention/FFN slice height R (default 512; allowed 128/256/512/1024).
//
// Architecture overview:
//   1. Startup FP8 Unsharded Weight Bank (`Cp4WeightBank`, 3.32 GiB HBM/rank < 3.5 GiB):
//      Each rank already holds its local shard in `DenseFp8Cache` (FP8_143 + FP32 c_scale) and already holds
//      replicated unsharded `dsv4_shared_up` / `dsv4_shared_down`. `Cp4WeightBank` allocates ONE contiguous
//      HBM arena for ONLY the 3 remote peer shards of the TP-sharded attention projections (`mla_q_b_proj`,
//      `attn_o_a_proj`, `attn_o_b_proj`, `idx_wq_b`) plus contiguous `attn_sink[64]` and `idx_weights_proj`,
//      zero-copy aliasing `sh == my_rank` to the local `DenseFp8Cache` VAs. Fails closed cleanly to TP4 if
//      `world_size != 4` or free HBM is below `total_needed + safety_margin`.
//   2. Exact Shard Partitioning & Remainder Handoff (`plan_cp4_prefill`):
//      Splits a contiguous single-slot prompt into an optional 1-token odd-start prefix (ensuring even
//      `start_pos` for ratio-2 KV compression), one or more balanced 4-rank rounds of `4 * Tp` tokens
//      (`Tp` exact multiple of 64, <= 4096), and any trailing remainder `< 256` tokens handed cleanly to the
//      standard TP4 prefill path. Exact prompt lengths (e.g. 8,103 -> 7,936 + 167; 8,236 -> 8,192 + 44) run
//      with 100% token-for-token parity.
//   3. 4-Way Context-Parallel 40-Layer Execution (`Cp4PrefillEngine::run_prefill_4rank`):
//      - KV-Source & Window-Tail Seam (< 40 MiB total across 40 layers at 8K):
//        On KV-source layers (L2/L8/L14 ratio=2, L20 ratio=1), AllGathers compressed KV (512 BF16/row) and
//        indexer keys (128 BF16/row) across all 4 ranks and scatter-writes ALL `4 * Tp / ratio` rows directly
//        into EVERY rank's standard TP4 KV pool (`r.views.kv`) and indexer pool (`r.views.indexer`) plus
//        broadcasts rank 3's final ratio-2 compressor tail (`r.views.tails`). On all 40 layers, AllGathers
//        the trailing window rows so rank r gets rank r-1's 128-token causal prefix and EVERY rank writes the
//        exact trailing window ring slots into `r.views.kv[li].cache_va` at `pos % ring`.
//        GUARANTEE: When CP4 returns, EVERY rank's KV pool, window ring, indexer pool, and compressor tails
//        are 100% bit-identical to TP4 prefill so TP4 decode, MTP, and prefix caching resume immediately.
//      - Attention (100% rank-local over Tp tokens, ALL 64 heads, ZERO `mixer_allreduce`):
//        Runs `hc_pre_attn -> qkv_a -> q_b(64H) -> causal 64H BF16 MME FlashAttention -> o_a(64H) -> o_b(64H)
//        -> mhc_post_attn` locally on each rank's Tp tokens (respecting `BANZ_DSV41_MME_ATTN_FP8=0`).
//      - MoE + Shared Expert (1x Global EP4 MoE pass, 4x weight reuse, ZERO Shared-Expert AllReduce):
//        AllGathers `(x_fp8, row_scale, topk_ids, topk_w)` across all 4 ranks overlapped with local unsharded
//        shared-expert compute, executes each rank's 96 local routed experts ONCE over all `4 * Tp` global
//        tokens via `CompactMoE` Tight-M, then runs canonical rank-order `(((r0+r1)+r2)+r3)` BF16
//        `ReduceScatter(4*Tp -> Tp)` overlapped with remaining shared-expert slices and applies `mhc_post_ffn`.
//      - Final Logits & Trailing MTP Hidden Taps:
//        Captures trailing MTP hidden taps (L37..L39) and broadcasts ONLY the final prompt token's hidden
//        state from rank 3 to all 4 ranks for vocab-sharded `lm_head`.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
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

namespace banz::dsv41 {

// ============================================================================
// 1. Constants, Model Dimensions & Environment Controls
// ============================================================================

inline constexpr uint32_t kCp4WorldSize           = 4u;
inline constexpr uint32_t kCp4DefaultMinTokens    = 4096u;
inline constexpr uint32_t kCp4MinAllowedTokens    = 256u;
inline constexpr uint32_t kCp4MaxAllowedTokens    = 131072u;
inline constexpr uint32_t kCp4DefaultSliceRows    = 512u;
inline constexpr uint32_t kCp4MaxTpPerRank        = 4096u; // Up to 16,384 tokens per CP4 round
inline constexpr uint32_t kCp4DefaultMaxTp        = 2048u; // Default 8K round workspace (4 x 2048)
inline constexpr uint32_t kCp4ShardAlignTokens    = 64u;   // Per-rank Tp granularity (even -> clean ratio-2 pairs)
inline constexpr uint32_t kCp4RoundAlignTokens    = kCp4WorldSize * kCp4ShardAlignTokens; // 256 global tokens
inline constexpr uint32_t kCp4MmePadAlignTokens   = 128u;  // MME tile alignment when padding tail slice
inline constexpr uint32_t kCp4DefaultWinTailRows  = 176u;  // Covers 128-tok sliding window + 176-row MTP ring
inline constexpr uint64_t kCp4DefaultHbmSafetyB   = 1536ULL * 1024ULL * 1024ULL; // 1.50 GiB safety headroom
inline constexpr uint64_t kCp4MaxWeightBankTarget = 3584ULL * 1024ULL * 1024ULL; // 3.50 GiB weight bank target
inline constexpr uint64_t kCp4PageAlignBytes      = 4096ULL;

inline constexpr uint64_t cp4_align_up(uint64_t v, uint64_t align) noexcept {
    return (align == 0ULL) ? v : ((v + align - 1ULL) & ~(align - 1ULL));
}

inline constexpr uint32_t cp4_align_up_u32(uint32_t v, uint32_t align) noexcept {
    return (align == 0u) ? v : (((v + align - 1u) / align) * align);
}

inline constexpr uint32_t cp4_ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : ((a + b - 1u) / b);
}

// Opt-in toggle: `BANZ_DSV41_CP4_PREFILL=1` (default OFF = 0).
inline bool cp4_prefill_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_CP4_PREFILL");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// `BANZ_DSV41_CP4_TRACE_LAYER=<li>`: the one layer whose attention sub-steps print `[CP4_TRACE]` lines on every
// rank (unset, empty or malformed: none). Tracing never changes what the layer launches.
inline int32_t cp4_trace_layer_parse(const char* v) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return -1;
    char*               endp   = nullptr;
    const unsigned long parsed = std::strtoul(v, &endp, 10);
    if (endp == v || *endp != '\0' || parsed > 4096ul) return -1;
    return static_cast<int32_t>(parsed);
}

inline int32_t cp4_trace_layer() noexcept {
    return cp4_trace_layer_parse(std::getenv("BANZ_DSV41_CP4_TRACE_LAYER"));
}

// `BANZ_DSV41_CP4_TRACE_SPLIT=1`: the traced layer also runs each indexer sub-step as its own synchronous
// chain, so the last `[CP4_TRACE]` line of a rank names the launch it was in (default 0: one chain a shard).
inline bool cp4_trace_split_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_CP4_TRACE_SPLIT");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// `BANZ_DSV41_CP4_OVERLAP_UNPACK` (default 1; 0 restores the serial order): the MXFP4 unpack of routed expert
// e + 1 runs while the MME multiplies expert e, on the SRAM slot expert e is not reading.
inline bool cp4_overlap_unpack_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_CP4_OVERLAP_UNPACK");
    return v == nullptr || v[0] != '0';
}

// Minimum contiguous uncached single-slot tokens before CP4 engages (`BANZ_DSV41_CP4_MIN_TOKENS`, default 4096).
inline uint32_t cp4_min_tokens() noexcept {
    const char* v = std::getenv("BANZ_DSV41_CP4_MIN_TOKENS");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return kCp4DefaultMinTokens;
    char* endp = nullptr;
    const unsigned long parsed = std::strtoul(v, &endp, 10);
    if (endp == v || *endp != '\0') return kCp4DefaultMinTokens;
    if (parsed < kCp4MinAllowedTokens) return kCp4MinAllowedTokens;
    if (parsed > kCp4MaxAllowedTokens) return kCp4MaxAllowedTokens;
    return static_cast<uint32_t>(parsed);
}

// Per-rank attention/FFN slice height R (`BANZ_DSV41_CP4_SLICE_ROWS`, default 512; allowed 128/256/512/1024).
inline uint32_t cp4_slice_rows() noexcept {
    const char* v = std::getenv("BANZ_DSV41_CP4_SLICE_ROWS");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return kCp4DefaultSliceRows;
    char* endp = nullptr;
    const unsigned long parsed = std::strtoul(v, &endp, 10);
    if (endp == v || *endp != '\0') return kCp4DefaultSliceRows;
    if (parsed == 128ul || parsed == 256ul || parsed == 512ul || parsed == 1024ul) {
        return static_cast<uint32_t>(parsed);
    }
    return kCp4DefaultSliceRows;
}

// Per-rank maximum macro-chunk height Tp (`BANZ_DSV41_CP4_MAX_TP`, default 2048 -> 4 x 2048 = 8192 tokens/round).
inline uint32_t cp4_max_tp_per_rank() noexcept {
    const char* v = std::getenv("BANZ_DSV41_CP4_MAX_TP");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return kCp4DefaultMaxTp;
    char* endp = nullptr;
    const unsigned long parsed = std::strtoul(v, &endp, 10);
    if (endp == v || *endp != '\0') return kCp4DefaultMaxTp;
    const uint32_t clamped = static_cast<uint32_t>(std::clamp<unsigned long>(
        parsed, kCp4ShardAlignTokens, kCp4MaxTpPerRank));
    return (clamped / kCp4ShardAlignTokens) * kCp4ShardAlignTokens;
}

// Load-balanced zig-zag causal interval assignment (`BANZ_DSV41_CP4_ZIGZAG`, default 0; "1" assigns rank r
// to balanced early/late halves {chunk r, chunk (7 - r)} so all 4 ranks share identical average causal depth).
inline bool cp4_zigzag_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_CP4_ZIGZAG");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Tight 512-slot indexer rounding above 2048 slots (`BANZ_DSV41_CP4_TIGHT_IDX_SLOTS`, default 0; "1" avoids
// power-of-2 blowup on rank 2 at 3072 -> 4096 and 6144 -> 8192 while staying on the 128-slot kernel grid).
inline bool cp4_tight_idx_slots_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_CP4_TIGHT_IDX_SLOTS");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Computes the largest safe per-rank Tp (multiple of 64) that fits the requested cap, largest row bucket,
// and window-ring headroom without wrapping the trailing `sliding_window` causal prefix.
// With `max_bucket >= 2048` and `window_ring_rows >= 2176`, returns full `2048` (4 x 2048 = 8192 macro-chunk).
inline constexpr uint32_t resolve_cp4_max_tp_per_rank(uint32_t requested_max_tp,
                                                      uint32_t max_bucket,
                                                      uint32_t window_ring_rows,
                                                      uint32_t sliding_window = 128u) noexcept {
    if (window_ring_rows <= sliding_window) return 0u;
    const uint32_t ring_room = window_ring_rows - sliding_window;
    const uint32_t cap = std::min<uint32_t>(
        std::min<uint32_t>(requested_max_tp, kCp4MaxTpPerRank),
        std::min<uint32_t>(max_bucket, ring_room));
    const uint32_t aligned = (cap / kCp4ShardAlignTokens) * kCp4ShardAlignTokens;
    return (aligned >= kCp4ShardAlignTokens) ? aligned : 0u;
}

struct Cp4Config {
    bool     enabled                   = false;
    uint32_t min_tokens                = kCp4DefaultMinTokens;
    uint32_t slice_rows                = kCp4DefaultSliceRows;
    uint32_t max_tp_per_rank           = kCp4DefaultMaxTp;
    uint32_t win_tail_rows             = kCp4DefaultWinTailRows;
    uint64_t hbm_safety_margin_bytes   = kCp4DefaultHbmSafetyB;
    bool     shared_weights_replicated = true; // True in banz-f1 TP4 packs (0 B extra shared-expert gather)
    bool     attn_oa_fp8               = true; // Gather attn_o_a_proj in FP8_143 (keeps Cp4WeightBank <= 3.32 GiB)
    bool     zigzag_causal             = false; // Balanced {chunk r, chunk 7-r} causal assignment
    bool     tight_idx_slots           = false; // 512-slot rounding above 2048 in plan_cp4_index_scores

    static Cp4Config from_env() noexcept {
        Cp4Config c{};
        c.enabled         = cp4_prefill_on();
        c.min_tokens      = cp4_min_tokens();
        c.slice_rows      = cp4_slice_rows();
        c.max_tp_per_rank = cp4_max_tp_per_rank();
        c.zigzag_causal   = cp4_zigzag_on();
        c.tight_idx_slots = cp4_tight_idx_slots_on();
        return c;
    }
};

// DeepSeek V4.1 1214 model topology & dimensions (authoritative defaults; customizable for unit tests).
struct Cp4ModelDims {
    uint32_t num_layers           = 40u;
    uint32_t hidden_size          = 5120u;
    uint32_t hc_mult              = 4u;
    uint32_t num_heads            = 64u;
    uint32_t head_dim             = 512u;
    uint32_t q_lora_rank          = 1280u;
    uint32_t kv_lora_rank         = 512u;
    uint32_t o_groups             = 8u;
    uint32_t o_lora_rank          = 1024u;
    uint32_t shared_inter         = 2304u;
    uint32_t moe_inter            = 2304u;
    uint32_t num_routed_experts   = 384u;
    uint32_t top_k                = 6u;
    uint32_t sliding_window       = 128u;
    uint32_t sparse_topk          = 512u;
    uint32_t idx_num_heads        = 32u;
    uint32_t idx_head_dim         = 128u;
    uint32_t kv_block_tokens      = 128u;
    uint32_t compressor_tail_ring = 36u;
    uint32_t vocab_size           = 129280u;

    std::vector<uint32_t> kv_source_layers    = {2u, 8u, 14u, 20u};
    std::vector<uint32_t> kv_source_ratios    = {2u, 2u, 2u, 1u};
    std::vector<uint32_t> index_source_layers = {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u};
    std::vector<uint32_t> engram_layers       = {1u, 14u};
    std::array<uint32_t, 3> mtp_tap_layers    = {37u, 38u, 39u};

    uint32_t local_heads(uint32_t world = kCp4WorldSize) const noexcept {
        return (world > 0u) ? (num_heads / world) : num_heads;
    }
    uint32_t local_o_groups(uint32_t world = kCp4WorldSize) const noexcept {
        return (world > 0u) ? (o_groups / world) : o_groups;
    }
    uint32_t local_idx_heads(uint32_t world = kCp4WorldSize) const noexcept {
        return (world > 0u) ? (idx_num_heads / world) : idx_num_heads;
    }
    uint32_t local_experts(uint32_t world = kCp4WorldSize) const noexcept {
        return (world > 0u) ? (num_routed_experts / world) : num_routed_experts;
    }
    uint32_t o_group_in_dim() const noexcept {
        return (o_groups > 0u) ? ((num_heads / o_groups) * head_dim) : (num_heads * head_dim);
    }

    bool is_kv_source(uint32_t layer_idx) const noexcept {
        return std::find(kv_source_layers.begin(), kv_source_layers.end(), layer_idx) != kv_source_layers.end();
    }
    bool is_index_source(uint32_t layer_idx) const noexcept {
        return std::find(index_source_layers.begin(), index_source_layers.end(), layer_idx) != index_source_layers.end();
    }
    bool is_engram_layer(uint32_t layer_idx) const noexcept {
        return std::find(engram_layers.begin(), engram_layers.end(), layer_idx) != engram_layers.end();
    }
    bool is_mtp_tap_layer(uint32_t layer_idx) const noexcept {
        return layer_idx == mtp_tap_layers[0] || layer_idx == mtp_tap_layers[1] || layer_idx == mtp_tap_layers[2];
    }
    int32_t kv_source_of(uint32_t layer_idx) const noexcept {
        int32_t src = -1;
        for (uint32_t s : kv_source_layers) {
            if (s <= layer_idx) src = static_cast<int32_t>(s);
        }
        return src;
    }
    uint32_t compress_ratio(uint32_t layer_idx) const noexcept {
        const int32_t pool = kv_pool_index(layer_idx);
        if (pool < 0) return 0u;
        const size_t idx = static_cast<size_t>(pool);
        if (idx < kv_source_ratios.size()) return kv_source_ratios[idx];
        return (kv_source_layers[idx] < 20u) ? 2u : 1u;
    }
    int32_t kv_pool_index(uint32_t layer_idx) const noexcept {
        const int32_t src = kv_source_of(layer_idx);
        if (src < 0) return -1;
        for (size_t i = 0u; i < kv_source_layers.size(); ++i) {
            if (static_cast<int32_t>(kv_source_layers[i]) == src) return static_cast<int32_t>(i);
        }
        return -1;
    }
};

// ============================================================================
// 2. Numeric Helpers (IEEE-754 BF16 RNE, Gaudi 2 FP8_143 Bias-7, Canonical Sum)
// ============================================================================

namespace cp4_detail {

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16u) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16u);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Gaudi 2 FP8_143 (1 sign, 4 exponent bias=7, 3 mantissa, max finite = 240.0f).
inline uint8_t f32_to_fp8_143(float x) noexcept {
    if (std::isnan(x)) return 0x7Fu;
    const uint8_t sign = (std::signbit(x) ? 0x80u : 0x00u);
    const float ax = std::fabs(x);
    if (ax == 0.0f) return sign;
    constexpr float kMaxFp8 = 240.0f;
    if (ax >= kMaxFp8) return static_cast<uint8_t>(sign | 0x77u); // exp=14 (7), mant=7 -> 1.875 * 128 = 240

    // Subnormal range: exp_code == 0 -> value = mant * 2^-9 (step = 1/512, max = 7/512)
    constexpr float kMinNormal = 1.0f / 64.0f; // 2^(1-7) = 2^-6
    if (ax < kMinNormal) {
        const float scaled = ax * 512.0f;
        const uint32_t q = static_cast<uint32_t>(std::nearbyint(scaled));
        if (q == 0u) return sign;
        if (q >= 8u) return static_cast<uint8_t>(sign | 0x08u); // smallest normal
        return static_cast<uint8_t>(sign | (q & 0x7u));
    }

    int exp2_val = 0;
    const float frac = std::frexp(ax, &exp2_val); // ax = frac * 2^exp2_val, frac in [0.5, 1.0)
    int unb = exp2_val - 1;                       // ax = (2*frac) * 2^unb, 2*frac in [1.0, 2.0)
    int biased = unb + 7;
    if (biased <= 0) return sign;
    if (biased >= 15) return static_cast<uint8_t>(sign | 0x77u);
    const float mant_f = (frac * 2.0f - 1.0f) * 8.0f;
    uint32_t mant = static_cast<uint32_t>(std::nearbyint(mant_f));
    if (mant >= 8u) {
        mant = 0u;
        ++biased;
        if (biased >= 15) return static_cast<uint8_t>(sign | 0x77u);
    }
    if (biased == 14 && mant == 7u) return static_cast<uint8_t>(sign | 0x77u);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(biased) << 3u) | (mant & 0x7u));
}

inline float fp8_143_to_f32(uint8_t v) noexcept {
    const bool neg = (v & 0x80u) != 0u;
    const uint32_t exp = (v >> 3u) & 0x0Fu;
    const uint32_t mant = v & 0x07u;
    float mag = 0.0f;
    if (exp == 0u) {
        mag = static_cast<float>(mant) * (1.0f / 512.0f);
    } else if (exp == 15u) {
        return neg ? -240.0f : 240.0f;
    } else {
        const float sig = 1.0f + static_cast<float>(mant) * 0.125f;
        mag = std::ldexp(sig, static_cast<int>(exp) - 7);
    }
    return neg ? -mag : mag;
}

// Tight power-of-two per-row FP8_143 quantization matching `banz_dsv4_bf16_to_f8_row.o`.
inline void quantize_row_bf16_to_fp8_pot(const uint16_t* src_bf16,
                                         uint32_t k_dim,
                                         uint8_t* dst_fp8,
                                         float& out_scale) noexcept {
    float amax = 0.0f;
    for (uint32_t k = 0u; k < k_dim; ++k) {
        const float v = std::fabs(bf16_to_f32(src_bf16[k]));
        if (v > amax) amax = v;
    }
    if (amax == 0.0f) {
        out_scale = 1.0f;
        std::memset(dst_fp8, 0, k_dim);
        return;
    }
    // Tight power-of-two scale >= amax / 240.0f so quantized values stay <= 240.0f.
    const float raw_scale = amax / 240.0f;
    int e = 0;
    const float f = std::frexp(raw_scale, &e);
    const int pot_exp = (f > 0.5f) ? e : (e - 1);
    const float scale = std::ldexp(1.0f, pot_exp);
    const float inv_scale = std::ldexp(1.0f, -pot_exp);
    out_scale = scale;
    for (uint32_t k = 0u; k < k_dim; ++k) {
        dst_fp8[k] = f32_to_fp8_143(bf16_to_f32(src_bf16[k]) * inv_scale);
    }
}

// Canonical rank-order 4-way BF16 sum `(((r0 + r1) + r2) + r3)` in FP32 with BF16 RNE output.
inline uint16_t canonical_sum4_bf16(uint16_t r0, uint16_t r1, uint16_t r2, uint16_t r3) noexcept {
    const float s01  = bf16_to_f32(r0) + bf16_to_f32(r1);
    const float s012 = s01 + bf16_to_f32(r2);
    const float s    = s012 + bf16_to_f32(r3);
    return f32_to_bf16_rne(s);
}

inline float clamped_swiglu(float gate, float up, float limit = 10.0f) noexcept {
    const float g = std::clamp(gate, -limit, limit);
    const float u = std::clamp(up, -limit, limit);
    const float sig = 1.0f / (1.0f + std::exp(-g));
    return (g * sig) * u;
}

} // namespace cp4_detail

// ============================================================================
// 3. Eligibility & Exact Shard Partitioning (`plan_cp4_prefill`)
// ============================================================================

// Lightweight view of one request row matching `banz_dsv41_session.hpp::BatchRow`.
struct Cp4TokenRow {
    uint32_t slot_id       = 0u;
    int32_t  position      = 0;
    int32_t  token         = 0;
    bool     want_logits   = false;
    bool     want_greedy   = false;
    bool     want_topk     = false;
    bool     want_tap      = true;
    int32_t  rope_position = -1;
    uint32_t tree_meta     = 0u;
};

struct Cp4SliceSpan {
    uint32_t local_offset = 0u; // Offset within rank's [0 .. tp_per_rank)
    uint32_t real_rows    = 0u; // Real tokens in this slice (exact multiple of 64)
    uint32_t padded_rows  = 0u; // MME-aligned slice height (multiple of 64/128)
};

enum class Cp4ShardLayout : uint8_t {
    kContiguous = 0u, // Rank r owns one contiguous span [r * Tp .. (r + 1) * Tp)
    kZigZag     = 1u, // Rank r owns two balanced halves {chunk r, chunk (7 - r)} of size Tp / 2
};

struct Cp4TokenInterval {
    uint32_t batch_offset = 0u; // Offset in input BatchRow array
    uint32_t start_pos    = 0u; // Global sequence start position (always even)
    uint32_t count        = 0u; // Token count (exact multiple of 64)
    uint32_t chunk_id     = 0u; // Contiguous: r in [0..3]; ZigZag: c in [0..7]
};

struct Cp4RoundSpan {
    uint32_t                  batch_start_idx        = 0u; // Index in input BatchRow array
    uint32_t                  start_pos              = 0u; // Always even (ratio-2 compressor alignment)
    uint32_t                  round_tokens           = 0u; // Exact 4 * tp_per_rank
    uint32_t                  tp_per_rank            = 0u; // Exact multiple of 64, <= max_tp_per_rank
    uint32_t                  tp_padded              = 0u; // Padded to multiple of 128 for MME alignment
    uint32_t                  slice_rows             = kCp4DefaultSliceRows;
    Cp4ShardLayout            layout                 = Cp4ShardLayout::kContiguous;
    bool                      compute_logits_on_last = false;
    bool                      capture_mtp_taps       = false;
    std::vector<Cp4SliceSpan> slices;

    bool is_zigzag() const noexcept {
        return layout == Cp4ShardLayout::kZigZag && tp_per_rank >= 2u * kCp4ShardAlignTokens &&
               (tp_per_rank % (2u * kCp4ShardAlignTokens)) == 0u;
    }
    uint32_t interval_count() const noexcept {
        return is_zigzag() ? 2u : 1u;
    }
    Cp4TokenInterval rank_interval(uint32_t rank, uint32_t half_idx = 0u) const noexcept {
        if (!is_zigzag()) {
            return Cp4TokenInterval{
                batch_start_idx + rank * tp_per_rank,
                start_pos + rank * tp_per_rank,
                tp_per_rank,
                rank,
            };
        }
        const uint32_t half_tp  = tp_per_rank / 2u;
        const uint32_t chunk_id = (half_idx == 0u) ? rank : ((2u * kCp4WorldSize - 1u) - rank);
        return Cp4TokenInterval{
            batch_start_idx + chunk_id * half_tp,
            start_pos + chunk_id * half_tp,
            half_tp,
            chunk_id,
        };
    }
    uint32_t rank_start_pos(uint32_t rank) const noexcept {
        return rank_interval(rank, 0u).start_pos;
    }
    uint32_t rank_batch_offset(uint32_t rank) const noexcept {
        return rank_interval(rank, 0u).batch_offset;
    }
    // Exclusive upper bound on global sequence positions owned by `rank`.
    uint32_t rank_max_pos_excl(uint32_t rank) const noexcept {
        const Cp4TokenInterval last_iv = rank_interval(rank, interval_count() - 1u);
        return last_iv.start_pos + last_iv.count;
    }
    // Maps a rank-local token index `j in [0 .. tp_per_rank)` to its exact global sequence position.
    uint32_t local_to_global_pos(uint32_t rank, uint32_t local_idx) const noexcept {
        if (!is_zigzag()) return start_pos + rank * tp_per_rank + local_idx;
        const uint32_t half_tp = tp_per_rank / 2u;
        const uint32_t half_i  = (local_idx < half_tp) ? 0u : 1u;
        const uint32_t off     = (half_i == 0u) ? local_idx : (local_idx - half_tp);
        return rank_interval(rank, half_i).start_pos + off;
    }
    // Maps a rank-local token index `j in [0 .. tp_per_rank)` to its exact input `BatchRow` index.
    uint32_t local_to_batch_idx(uint32_t rank, uint32_t local_idx) const noexcept {
        if (!is_zigzag()) return batch_start_idx + rank * tp_per_rank + local_idx;
        const uint32_t half_tp = tp_per_rank / 2u;
        const uint32_t half_i  = (local_idx < half_tp) ? 0u : 1u;
        const uint32_t off     = (half_i == 0u) ? local_idx : (local_idx - half_tp);
        return rank_interval(rank, half_i).batch_offset + off;
    }
    // Rank owning the chronologically final token of the round (and final window ring / ratio-2 tail state).
    uint32_t last_token_owner_rank() const noexcept {
        return is_zigzag() ? 0u : (kCp4WorldSize - 1u);
    }
    uint32_t tail_owner_rank() const noexcept {
        return last_token_owner_rank();
    }
    // Rank owning chronological chunk `chunk_id` (0..3 contiguous, 0..7 zig-zag) and which half (0 or 1) it sits in.
    uint32_t chunk_owner_rank(uint32_t chunk_id) const noexcept {
        if (!is_zigzag()) return chunk_id;
        return (chunk_id < kCp4WorldSize) ? chunk_id : ((2u * kCp4WorldSize - 1u) - chunk_id);
    }
    uint32_t chunk_local_half(uint32_t chunk_id) const noexcept {
        return (is_zigzag() && chunk_id >= kCp4WorldSize) ? 1u : 0u;
    }
    // Exact average causal key length `(pos + 1)` across all tokens owned by `rank` (1.00x balanced under ZigZag).
    double rank_avg_causal_len(uint32_t rank) const noexcept {
        if (tp_per_rank == 0u) return 0.0;
        double sum = 0.0;
        const uint32_t n_iv = interval_count();
        for (uint32_t h = 0u; h < n_iv; ++h) {
            const Cp4TokenInterval iv = rank_interval(rank, h);
            const double first_len = static_cast<double>(iv.start_pos) + 1.0;
            const double last_len  = static_cast<double>(iv.start_pos + iv.count);
            sum += 0.5 * (first_len + last_len) * static_cast<double>(iv.count);
        }
        return sum / static_cast<double>(tp_per_rank);
    }
};

struct Cp4SplitPlan {
    bool                      eligible               = false;
    std::string               decline_reason;
    uint32_t                  slot_id                = 0u;
    uint32_t                  total_input_tokens     = 0u;
    uint32_t                  leading_tp4_start_idx  = 0u;
    uint32_t                  leading_tp4_count      = 0u; // 0 or 1 (odd start_pos alignment peel)
    uint32_t                  total_cp4_tokens       = 0u;
    uint32_t                  trailing_tp4_start_idx = 0u;
    uint32_t                  trailing_tp4_count     = 0u; // Strictly < 256 tokens
    std::vector<Cp4RoundSpan> rounds;
};

// Plans CP4 eligibility, balanced 4-rank sharding, multi-round chunking, and < 256-token TP4 tail handoff.
// Guarantees: `leading_tp4_count + total_cp4_tokens + trailing_tp4_count == n_rows` with zero gaps/overlaps.
inline Cp4SplitPlan plan_cp4_prefill(const Cp4Config& cfg,
                                     uint32_t world_size,
                                     const Cp4TokenRow* rows,
                                     size_t n_rows,
                                     bool mtp_enabled = false,
                                     uint32_t max_context_positions = 1048576u) {
    Cp4SplitPlan plan{};
    plan.total_input_tokens = static_cast<uint32_t>(n_rows);

    if (!cfg.enabled) {
        plan.decline_reason = "BANZ_DSV41_CP4_PREFILL is disabled";
        return plan;
    }
    if (world_size != kCp4WorldSize) {
        plan.decline_reason = "CP4 requires world_size == 4 (got " + std::to_string(world_size) + ")";
        return plan;
    }
    if (rows == nullptr || n_rows == 0u) {
        plan.decline_reason = "empty request";
        return plan;
    }
    const uint32_t min_toks = std::max<uint32_t>(cfg.min_tokens, kCp4RoundAlignTokens);
    if (n_rows < min_toks) {
        plan.decline_reason = "token count " + std::to_string(n_rows) + " < BANZ_DSV41_CP4_MIN_TOKENS=" +
                              std::to_string(min_toks);
        return plan;
    }
    if (rows[0].position < 0) {
        plan.decline_reason = "negative start position";
        return plan;
    }

    const uint32_t slot_id   = rows[0].slot_id;
    const int32_t  start_pos = rows[0].position;
    if (static_cast<uint64_t>(start_pos) + n_rows > max_context_positions) {
        plan.decline_reason = "sequence exceeds configured KV room";
        return plan;
    }

    // Validate single-slot contiguous sequence with no custom RoPE/tree metadata and logits only on last token.
    for (size_t i = 0u; i < n_rows; ++i) {
        const Cp4TokenRow& r = rows[i];
        if (r.slot_id != slot_id) {
            plan.decline_reason = "multi-slot batch (slot " + std::to_string(slot_id) + " vs " +
                                  std::to_string(r.slot_id) + ")";
            return plan;
        }
        if (r.position != start_pos + static_cast<int32_t>(i)) {
            plan.decline_reason = "non-contiguous positions at row " + std::to_string(i);
            return plan;
        }
        if (r.rope_position >= 0 && r.rope_position != r.position) {
            plan.decline_reason = "custom rope_position not supported in CP4";
            return plan;
        }
        if (r.tree_meta != 0u) {
            plan.decline_reason = "branched tree_meta verify batch not eligible for CP4";
            return plan;
        }
        if (i + 1u < n_rows && (r.want_logits || r.want_greedy || r.want_topk)) {
            plan.decline_reason = "intermediate row " + std::to_string(i) + " requests logits";
            return plan;
        }
    }

    // Peel 1 leading token if `start_pos` is odd so every CP4 round begins on an even ratio-2 boundary.
    const uint32_t lead_cnt = (static_cast<uint32_t>(start_pos) & 1u) != 0u ? 1u : 0u;
    const uint32_t avail    = static_cast<uint32_t>(n_rows) - lead_cnt;
    const uint32_t n_cp4    = (avail / kCp4RoundAlignTokens) * kCp4RoundAlignTokens;
    if (n_cp4 < (min_toks / kCp4RoundAlignTokens) * kCp4RoundAlignTokens || n_cp4 == 0u) {
        plan.decline_reason = "aligned CP4 token count " + std::to_string(n_cp4) + " below threshold";
        return plan;
    }

    const uint32_t tail_cnt = avail - n_cp4; // Strictly in [0 .. 255]
    const uint32_t max_tp   = std::clamp<uint32_t>(
        (cfg.max_tp_per_rank / kCp4ShardAlignTokens) * kCp4ShardAlignTokens,
        kCp4ShardAlignTokens, kCp4MaxTpPerRank);
    const uint32_t max_round_toks = kCp4WorldSize * max_tp;
    const uint32_t slice_r = (cfg.slice_rows == 128u || cfg.slice_rows == 256u ||
                              cfg.slice_rows == 512u || cfg.slice_rows == 1024u)
                                 ? cfg.slice_rows
                                 : kCp4DefaultSliceRows;

    plan.eligible               = true;
    plan.slot_id                = slot_id;
    plan.leading_tp4_start_idx  = 0u;
    plan.leading_tp4_count      = lead_cnt;
    plan.total_cp4_tokens       = n_cp4;
    plan.trailing_tp4_start_idx = lead_cnt + n_cp4;
    plan.trailing_tp4_count     = tail_cnt;

    const bool final_wants_logits =
        rows[n_rows - 1u].want_logits || rows[n_rows - 1u].want_greedy || rows[n_rows - 1u].want_topk;

    uint32_t rem = n_cp4;
    uint32_t cur_idx = lead_cnt;
    uint32_t cur_pos = static_cast<uint32_t>(start_pos) + lead_cnt;
    while (rem > 0u) {
        const uint32_t rtoks = std::min<uint32_t>(rem, max_round_toks);
        const uint32_t tp    = rtoks / kCp4WorldSize; // Exact multiple of 64
        const uint32_t tp_pad = cp4_align_up_u32(tp, kCp4MmePadAlignTokens);
        const bool is_last_round = (rem == rtoks);

        Cp4RoundSpan rs{};
        rs.batch_start_idx        = cur_idx;
        rs.start_pos              = cur_pos;
        rs.round_tokens           = rtoks;
        rs.tp_per_rank            = tp;
        rs.tp_padded              = tp_pad;
        rs.slice_rows             = slice_r;
        rs.layout                 = (cfg.zigzag_causal && tp >= 2u * std::max<uint32_t>(kCp4ShardAlignTokens, 128u) &&
                                     (tp % (2u * kCp4ShardAlignTokens)) == 0u)
                                        ? Cp4ShardLayout::kZigZag
                                        : Cp4ShardLayout::kContiguous;
        rs.compute_logits_on_last = is_last_round && (tail_cnt == 0u) && final_wants_logits;
        rs.capture_mtp_taps       = is_last_round && mtp_enabled && (tail_cnt < cfg.win_tail_rows);

        for (uint32_t off = 0u; off < tp; off += slice_r) {
            const uint32_t real_r = std::min<uint32_t>(slice_r, tp - off);
            const uint32_t pad_r  = cp4_align_up_u32(real_r, kCp4ShardAlignTokens);
            rs.slices.push_back(Cp4SliceSpan{off, real_r, pad_r});
        }
        plan.rounds.push_back(std::move(rs));
        cur_idx += rtoks;
        cur_pos += rtoks;
        rem     -= rtoks;
    }
    return plan;
}

// ============================================================================
// 4. HBM Footprint Estimator, Collective Wire Budget & Startup FP8 Weight Bank
// ============================================================================

struct Cp4HbmBudgetReport {
    bool     fits                         = false;
    uint64_t qb_peer_bytes                = 0ULL;
    uint64_t wo_a_peer_bytes              = 0ULL;
    uint64_t wo_b_peer_bytes              = 0ULL;
    uint64_t idx_wq_b_peer_bytes          = 0ULL;
    uint64_t idx_wproj_all_bytes          = 0ULL;
    uint64_t shared_up_peer_bytes         = 0ULL;
    uint64_t shared_down_peer_bytes       = 0ULL;
    uint64_t attn_sink_all_bytes          = 0ULL;
    uint64_t scale_peer_bytes             = 0ULL;
    uint64_t total_weight_bank_bytes      = 0ULL;
    uint64_t total_activation_bytes       = 0ULL;
    uint64_t total_cp4_hbm_bytes          = 0ULL;
    uint64_t free_hbm_bytes               = 0ULL;
    uint64_t safety_margin_bytes          = 0ULL;
    uint64_t kv_seam_wire_bytes_per_rank  = 0ULL; // Total KV + window-tail RDMA bytes sent per rank over 40 layers
    std::string reason;
};

struct Cp4LocalLayerWeights {
    // Local rank's already-quantized FP8_143 weight & FP32 c_scale VAs (from DenseFp8Cache).
    uint64_t qb_f8_va           = 0ULL; // [local_heads * head_dim, q_lora_rank] FP8
    uint64_t qb_scale_va        = 0ULL; // [local_heads * head_dim] FP32
    uint64_t wo_a_f8_va         = 0ULL; // [local_o_groups, o_lora_rank, o_group_in] FP8 (or BF16 if !attn_oa_fp8)
    uint64_t wo_a_scale_va      = 0ULL; // [local_o_groups, o_lora_rank] FP32
    uint64_t wo_b_f8_va         = 0ULL; // [hidden_size, local_o_groups * o_lora_rank] FP8
    uint64_t wo_b_scale_va      = 0ULL; // [hidden_size] FP32
    uint64_t attn_sink_va       = 0ULL; // [local_heads] FP32
    uint64_t shared_up_f8_va    = 0ULL; // [2 * shared_inter, hidden_size] FP8 (replicated in banz-f1)
    uint64_t shared_up_scale_va = 0ULL; // [2 * shared_inter] FP32
    uint64_t shared_dn_f8_va    = 0ULL; // [hidden_size, shared_inter] FP8 (replicated in banz-f1)
    uint64_t shared_dn_scale_va = 0ULL; // [hidden_size] FP32
    // Populated only on index-source layers (L2, L8, L14, L20, L24, L28, L32, L36):
    uint64_t idx_wq_b_f8_va     = 0ULL; // [local_idx_heads * idx_head_dim, q_lora_rank] FP8
    uint64_t idx_wq_b_scale_va  = 0ULL; // [local_idx_heads * idx_head_dim] FP32
    uint64_t idx_wproj_bf16_va  = 0ULL; // [local_idx_heads, hidden_size] BF16
};

struct Cp4LayerWeightView {
    std::array<uint64_t, kCp4WorldSize> qb_f8{};
    std::array<uint64_t, kCp4WorldSize> qb_scale{};
    std::array<uint64_t, kCp4WorldSize> wo_a_f8{};
    std::array<uint64_t, kCp4WorldSize> wo_a_scale{};
    std::array<uint64_t, kCp4WorldSize> wo_b_f8{};
    std::array<uint64_t, kCp4WorldSize> wo_b_scale{};
    std::array<uint64_t, kCp4WorldSize> shared_up_f8{};
    std::array<uint64_t, kCp4WorldSize> shared_up_scale{};
    std::array<uint64_t, kCp4WorldSize> shared_dn_f8{};
    std::array<uint64_t, kCp4WorldSize> shared_dn_scale{};
    std::array<uint64_t, kCp4WorldSize> idx_wq_b_f8{};
    std::array<uint64_t, kCp4WorldSize> idx_wq_b_scale{};
    uint64_t                            idx_wproj_all_bf16 = 0ULL; // Contiguous [idx_num_heads, hidden_size] BF16
    uint64_t                            attn_sink_all_f32  = 0ULL; // Contiguous [num_heads] FP32
};

// Reusable 4-rank host thread synchronization & unanimous consensus mesh (keyed by session Config*).
class Cp4MeshSync {
public:
    explicit Cp4MeshSync(uint32_t world = kCp4WorldSize, uint64_t timeout_ms = 20000ULL) noexcept
        : world_(world), timeout_ms_(timeout_ms) {}

    uint32_t world_size() const noexcept { return world_; }

    void set_timeout_ms(uint64_t timeout_ms) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        timeout_ms_ = (timeout_ms > 0ULL) ? timeout_ms : 1ULL;
    }

    bool is_aborted() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return aborted_;
    }

    // Unanimous 4-rank barrier: returns true iff every rank passed `local_ok == true`.
    bool barrier_all_ok(uint32_t rank, bool local_ok, std::string* err = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        if (rank >= world_) {
            aborted_ = true;
            cv_.notify_all();
            if (err != nullptr && err->empty()) *err = "Cp4MeshSync: invalid rank";
            return false;
        }
        if (aborted_) {
            if (err != nullptr && err->empty()) *err = "Cp4MeshSync: aborted by peer rank";
            return false;
        }
        const uint64_t gen = gen_;
        if (!local_ok) phase_ok_ = false;
        if (++arrived_ == world_) {
            last_ok_ = phase_ok_;
            arrived_ = 0u;
            phase_ok_ = true;
            ++gen_;
            cv_.notify_all();
        } else {
            const auto dur = std::chrono::milliseconds(timeout_ms_);
            if (!cv_.wait_for(lk, dur, [&]() { return gen_ != gen || aborted_; })) {
                aborted_ = true;
                cv_.notify_all();
                if (err != nullptr && err->empty()) {
                    *err = "Cp4MeshSync: barrier_all_ok timeout (" + std::to_string(timeout_ms_) + " ms)";
                }
                return false;
            }
            if (aborted_ && gen_ == gen) {
                if (err != nullptr && err->empty()) *err = "Cp4MeshSync: aborted while waiting in barrier";
                return false;
            }
        }
        if (!last_ok_ && err != nullptr && err->empty()) {
            *err = "Cp4MeshSync: peer rank declined or failed consensus";
        }
        return last_ok_;
    }

    // Checked 64-bit value exchange across all `world_` ranks: returns false on abort or timeout so callers
    // never dereference zeroed peer VAs into a local copy or RDMA write.
    bool exchange_u64_checked(uint32_t rank,
                              uint64_t val,
                              std::array<uint64_t, kCp4WorldSize>& out,
                              std::string* err = nullptr) {
        out.fill(0ULL);
        std::unique_lock<std::mutex> lk(mu_);
        if (rank >= world_ || rank >= kCp4WorldSize) {
            aborted_ = true;
            cv_.notify_all();
            if (err != nullptr && err->empty()) *err = "Cp4MeshSync::exchange_u64_checked: invalid rank";
            return false;
        }
        if (aborted_) {
            if (err != nullptr && err->empty()) *err = "Cp4MeshSync::exchange_u64_checked: aborted by peer rank";
            return false;
        }
        const uint64_t gen = ex_gen_;
        ex_vals_[rank] = val;
        if (++ex_arrived_ == world_) {
            ex_snapshot_ = ex_vals_;
            ex_arrived_  = 0u;
            ++ex_gen_;
            cv_.notify_all();
        } else {
            const auto dur = std::chrono::milliseconds(timeout_ms_);
            if (!cv_.wait_for(lk, dur, [&]() { return ex_gen_ != gen || aborted_; })) {
                aborted_ = true;
                cv_.notify_all();
                std::fprintf(stderr, "[CP4_ERR] rank=%u Cp4MeshSync::exchange_u64 timeout (%llu ms)\n",
                             rank, static_cast<unsigned long long>(timeout_ms_));
                std::fflush(stderr);
                if (err != nullptr && err->empty()) {
                    *err = "Cp4MeshSync::exchange_u64 timeout (" + std::to_string(timeout_ms_) + " ms)";
                }
                return false;
            }
            if (aborted_ && ex_gen_ == gen) {
                if (err != nullptr && err->empty()) *err = "Cp4MeshSync::exchange_u64 aborted while waiting";
                return false;
            }
        }
        out = ex_snapshot_;
        return true;
    }

    // Exchanges one 64-bit value (e.g. device VA) across all `world_` ranks synchronously.
    std::array<uint64_t, kCp4WorldSize> exchange_u64(uint32_t rank, uint64_t val) {
        std::array<uint64_t, kCp4WorldSize> snap{};
        (void)exchange_u64_checked(rank, val, snap, nullptr);
        return snap;
    }

    void abort() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        aborted_ = true;
        cv_.notify_all();
    }

    void reset_abort() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        aborted_    = false;
        arrived_    = 0u;
        ex_arrived_ = 0u;
        phase_ok_   = true;
        last_ok_    = true;
        ex_vals_.fill(0ULL);
        ex_snapshot_.fill(0ULL);
    }

    // 4-rank coordinated rendezvous that clears any prior aborted state before a new CP4 prefill call.
    bool sync_clear_abort(uint32_t rank, std::string* err = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        if (rank >= world_) {
            if (err != nullptr && err->empty()) *err = "Cp4MeshSync::sync_clear_abort: invalid rank";
            return false;
        }
        const uint64_t cgen = clear_gen_;
        if (++clear_arrived_ == world_) {
            aborted_       = false;
            arrived_       = 0u;
            ex_arrived_    = 0u;
            phase_ok_      = true;
            last_ok_       = true;
            ex_vals_.fill(0ULL);
            ex_snapshot_.fill(0ULL);
            clear_arrived_ = 0u;
            ++clear_gen_;
            cv_.notify_all();
            return true;
        }
        const auto dur = std::chrono::milliseconds(timeout_ms_);
        if (!cv_.wait_for(lk, dur, [&]() { return clear_gen_ != cgen; })) {
            clear_arrived_ = 0u;
            ++clear_gen_;
            aborted_ = true;
            cv_.notify_all();
            if (err != nullptr && err->empty()) {
                *err = "Cp4MeshSync::sync_clear_abort timeout (" + std::to_string(timeout_ms_) + " ms)";
            }
            return false;
        }
        return !aborted_;
    }

    // Checked broadcast of one 64-bit value from `root` to all ranks synchronously.
    bool broadcast_u64_checked(uint32_t rank, uint32_t root, uint64_t val, uint64_t& out, std::string* err = nullptr) {
        out = 0ULL;
        std::array<uint64_t, kCp4WorldSize> all{};
        if (!exchange_u64_checked(rank, val, all, err)) return false;
        if (root >= world_ || root >= kCp4WorldSize) {
            if (err != nullptr && err->empty()) *err = "Cp4MeshSync::broadcast_u64_checked: invalid root";
            return false;
        }
        out = all[root];
        return true;
    }

    // Broadcasts one 64-bit value from `root` to all ranks synchronously.
    uint64_t broadcast_u64(uint32_t rank, uint32_t root, uint64_t val) {
        uint64_t out = 0ULL;
        (void)broadcast_u64_checked(rank, root, val, out, nullptr);
        return out;
    }

private:
    uint32_t                            world_      = kCp4WorldSize;
    uint64_t                            timeout_ms_ = 20000ULL;
    mutable std::mutex                  mu_;
    std::condition_variable             cv_;
    uint32_t                            arrived_    = 0u;
    uint64_t                            gen_        = 0ULL;
    bool                                phase_ok_   = true;
    bool                                last_ok_    = true;
    uint32_t                            ex_arrived_    = 0u;
    uint64_t                            ex_gen_        = 0ULL;
    uint32_t                            clear_arrived_ = 0u;
    uint64_t                            clear_gen_     = 0ULL;
    bool                                aborted_       = false;
    std::array<uint64_t, kCp4WorldSize> ex_vals_{};
    std::array<uint64_t, kCp4WorldSize> ex_snapshot_{};
};

// Abstract device collective operations (implemented over `RoceOrShmCollective` on Gaudi 2 or CPU sim in tests).
struct Cp4CollectiveOps {
    // Peer-to-peer gather: writes rank r's `send_bytes` from `local_src_va` into `dst_va_for_peer[r]` (for r != my_rank)
    // and copies local slice if `dst_va_for_peer[my_rank] != 0 && dst_va_for_peer[my_rank] != local_src_va`.
    std::function<bool(uint32_t my_rank,
                       uint64_t local_src_va,
                       const std::array<uint64_t, kCp4WorldSize>& dst_vas,
                       uint64_t bytes_per_rank,
                       std::string* err)>
        allgather_to_slots;

    // Contiguous AllGather: writes [r0 | r1 | r2 | r3] into `dst_va` (`4 * bytes_per_rank`).
    std::function<bool(uint32_t my_rank,
                       uint64_t local_src_va,
                       uint64_t dst_va,
                       uint64_t bytes_per_rank,
                       std::string* err)>
        allgather_contiguous;

    // Canonical rank-order BF16 ReduceScatter: reduces `local_src_va` (`4 * elems_per_rank` BF16) across
    // ranks 0..3 using exact left-to-right `(((r0 + r1) + r2) + r3)` FP32 sum -> BF16 RNE into `local_dst_va`
    // (`elems_per_rank` BF16 corresponding to `my_rank`'s shard `[my_rank * elems_per_rank .. +elems_per_rank)`).
    std::function<bool(uint32_t my_rank,
                       uint64_t local_src_va,
                       uint64_t local_dst_va,
                       size_t elems_per_rank,
                       std::string* err)>
        reduce_scatter_bf16;

    // Broadcast `bytes` from `root_rank`'s `src_va` into every rank's `dst_va`.
    std::function<bool(uint32_t my_rank,
                       uint32_t root_rank,
                       uint64_t src_va,
                       uint64_t dst_va,
                       uint64_t bytes,
                       std::string* err)>
        broadcast_bytes;
};

struct Cp4HbmAllocator {
    std::function<uint64_t(uint64_t bytes, std::string* err)> alloc;
    std::function<void(uint64_t va)>                          free;
};

// Startup FP8 Unsharded Weight Bank (`< 3.5 GiB` HBM/rank on DeepSeek V4.1 1214 TP4).
struct Cp4WeightBank {
    bool                            ready            = false;
    uint32_t                        rank             = 0u;
    uint32_t                        world            = 0u;
    uint64_t                        slab_va          = 0ULL;
    uint64_t                        slab_bytes       = 0ULL;
    Cp4HbmBudgetReport              budget{};
    std::vector<Cp4LayerWeightView> layers;

    static Cp4HbmBudgetReport estimate_hbm_footprint(const Cp4ModelDims& d,
                                                     const Cp4Config& cfg,
                                                     uint32_t world_size,
                                                     uint64_t free_hbm_bytes) noexcept {
        Cp4HbmBudgetReport rep{};
        rep.free_hbm_bytes      = free_hbm_bytes;
        rep.safety_margin_bytes = cfg.hbm_safety_margin_bytes;
        if (world_size != kCp4WorldSize) {
            rep.fits   = false;
            rep.reason = "CP4 requires world_size == 4";
            return rep;
        }
        const uint64_t nl         = d.num_layers;
        uint64_t       n_idx_src  = 0ULL;
        for (uint32_t li : d.index_source_layers) {
            if (li < d.num_layers) ++n_idx_src;
        }
        const uint64_t n_peers    = kCp4WorldSize - 1u; // 3 remote peer shards (local shard zero-copy aliased!)
        const uint64_t qb_n_loc   = uint64_t(d.local_heads(world_size)) * d.head_dim;       // 8192
        const uint64_t woa_g_loc  = uint64_t(d.local_o_groups(world_size));                 // 2
        const uint64_t woa_in     = uint64_t(d.o_group_in_dim());                           // 4096
        const uint64_t wob_k_loc  = woa_g_loc * d.o_lora_rank;                              // 2048
        const uint64_t idxb_n_loc = uint64_t(d.local_idx_heads(world_size)) * d.idx_head_dim; // 1024

        const uint64_t qb_w_sh    = qb_n_loc * d.q_lora_rank;                               // 10.00 MiB
        const uint64_t qb_s_sh    = qb_n_loc * sizeof(float);                               // 32 KiB
        const uint64_t woa_elem_b = cfg.attn_oa_fp8 ? 1ULL : 2ULL;
        const uint64_t woa_w_sh   = woa_g_loc * d.o_lora_rank * woa_in * woa_elem_b;        // 8.00 MiB (FP8)
        const uint64_t woa_s_sh   = cfg.attn_oa_fp8 ? (woa_g_loc * d.o_lora_rank * sizeof(float)) : 0ULL;
        const uint64_t wob_w_sh   = uint64_t(d.hidden_size) * wob_k_loc;                    // 10.00 MiB
        const uint64_t wob_s_sh   = uint64_t(d.hidden_size) * sizeof(float);                // 20 KiB
        const uint64_t sink_all   = uint64_t(d.num_heads) * sizeof(float);                  // 256 B
        const uint64_t idxb_w_sh  = idxb_n_loc * d.q_lora_rank;                             // 1.25 MiB
        const uint64_t idxb_s_sh  = idxb_n_loc * sizeof(float);                             // 4 KiB
        const uint64_t idxwp_all  = uint64_t(d.idx_num_heads) * d.hidden_size * 2ULL;       // 320 KiB

        uint64_t sh_up_w_sh = 0ULL, sh_up_s_sh = 0ULL, sh_dn_w_sh = 0ULL, sh_dn_s_sh = 0ULL;
        if (!cfg.shared_weights_replicated) {
            const uint64_t sh_i_loc = d.shared_inter / world_size;
            sh_up_w_sh = (2ULL * sh_i_loc) * d.hidden_size;
            sh_up_s_sh = (2ULL * sh_i_loc) * sizeof(float);
            sh_dn_w_sh = uint64_t(d.hidden_size) * sh_i_loc;
            sh_dn_s_sh = uint64_t(d.hidden_size) * sizeof(float);
        }

        rep.qb_peer_bytes          = nl * cp4_align_up(n_peers * qb_w_sh, kCp4PageAlignBytes);
        rep.wo_a_peer_bytes        = nl * cp4_align_up(n_peers * woa_w_sh, kCp4PageAlignBytes);
        rep.wo_b_peer_bytes        = nl * cp4_align_up(n_peers * wob_w_sh, kCp4PageAlignBytes);
        rep.idx_wq_b_peer_bytes    = n_idx_src * cp4_align_up(n_peers * idxb_w_sh, kCp4PageAlignBytes);
        rep.idx_wproj_all_bytes    = n_idx_src * cp4_align_up(idxwp_all, kCp4PageAlignBytes);
        rep.attn_sink_all_bytes    = nl * cp4_align_up(sink_all, kCp4PageAlignBytes);
        rep.shared_up_peer_bytes   = nl * (sh_up_w_sh > 0ULL ? cp4_align_up(n_peers * sh_up_w_sh, kCp4PageAlignBytes) : 0ULL);
        rep.shared_down_peer_bytes = nl * (sh_dn_w_sh > 0ULL ? cp4_align_up(n_peers * sh_dn_w_sh, kCp4PageAlignBytes) : 0ULL);

        const uint64_t per_layer_scales =
            cp4_align_up(n_peers * qb_s_sh, kCp4PageAlignBytes) +
            (woa_s_sh > 0ULL ? cp4_align_up(n_peers * woa_s_sh, kCp4PageAlignBytes) : 0ULL) +
            cp4_align_up(n_peers * wob_s_sh, kCp4PageAlignBytes) +
            (sh_up_s_sh > 0ULL ? cp4_align_up(n_peers * sh_up_s_sh, kCp4PageAlignBytes) : 0ULL) +
            (sh_dn_s_sh > 0ULL ? cp4_align_up(n_peers * sh_dn_s_sh, kCp4PageAlignBytes) : 0ULL);
        rep.scale_peer_bytes =
            nl * per_layer_scales + n_idx_src * cp4_align_up(n_peers * idxb_s_sh, kCp4PageAlignBytes);

        rep.total_weight_bank_bytes =
            rep.qb_peer_bytes + rep.wo_a_peer_bytes + rep.wo_b_peer_bytes +
            rep.idx_wq_b_peer_bytes + rep.idx_wproj_all_bytes + rep.attn_sink_all_bytes +
            rep.shared_up_peer_bytes + rep.shared_down_peer_bytes + rep.scale_peer_bytes;

        // Activation & 4*Tp global MoE collective buffers (sized for max_tp_per_rank, default 2048 -> 8K round).
        const uint64_t tp_max = std::clamp<uint64_t>(cfg.max_tp_per_rank, kCp4ShardAlignTokens, kCp4MaxTpPerRank);
        const uint64_t n_all  = kCp4WorldSize * tp_max;
        const uint64_t r_sl   = cfg.slice_rows;
        const uint64_t w_tail = std::max<uint64_t>(cfg.win_tail_rows, d.sliding_window);
        uint64_t act = 0ULL;
        act += cp4_align_up(tp_max * d.hc_mult * d.hidden_size * 2ULL, kCp4PageAlignBytes);       // x_res BF16
        act += cp4_align_up(r_sl * d.num_heads * d.head_dim * 2ULL, kCp4PageAlignBytes);          // q_all BF16
        act += cp4_align_up(r_sl * d.num_heads * d.head_dim * 2ULL, kCp4PageAlignBytes);          // o_all BF16
        act += cp4_align_up(tp_max * d.hidden_size * 2ULL, kCp4PageAlignBytes);                   // se_out BF16
        act += cp4_align_up(kCp4WorldSize * w_tail * d.kv_lora_rank * 2ULL, kCp4PageAlignBytes);  // win_recv BF16
        act += cp4_align_up(tp_max * d.kv_lora_rank * 2ULL, kCp4PageAlignBytes);                  // comp_send BF16
        act += cp4_align_up(tp_max * d.idx_head_dim * 2ULL, kCp4PageAlignBytes);                  // idxk_send BF16
        act += cp4_align_up(n_all * d.hidden_size * 1ULL, kCp4PageAlignBytes);                    // moe_x_fp8_all
        act += cp4_align_up(n_all * sizeof(float), kCp4PageAlignBytes);                           // moe_xs_all
        act += cp4_align_up(n_all * d.top_k * sizeof(int32_t), kCp4PageAlignBytes);               // moe_topk_idx_all
        act += cp4_align_up(n_all * d.top_k * sizeof(float), kCp4PageAlignBytes);                 // moe_topk_w_all
        act += cp4_align_up(std::max<uint64_t>(n_all * d.hidden_size * sizeof(float),
                                               kCp4WorldSize * 16384ULL * tp_max * sizeof(uint16_t)),
                            kCp4PageAlignBytes);                                                  // moe_acc_f32_all / idx score pool
        act += cp4_align_up(n_all * d.hidden_size * 2ULL, kCp4PageAlignBytes);                    // moe_send_bf16_all
        act += cp4_align_up(tp_max * d.hidden_size * 2ULL, kCp4PageAlignBytes);                   // moe_recv_bf16_local
        rep.total_activation_bytes = act;
        rep.total_cp4_hbm_bytes    = rep.total_weight_bank_bytes + rep.total_activation_bytes;

        // Estimate total KV-source + window-tail RDMA bytes transmitted per rank across all layers for one round.
        uint64_t seam_tx = 0ULL;
        for (uint32_t li = 0u; li < d.num_layers; ++li) {
            seam_tx += n_peers * w_tail * d.kv_lora_rank * 2ULL;
            if (d.is_kv_source(li)) {
                const uint32_t ratio = std::max<uint32_t>(1u, d.compress_ratio(li));
                const uint64_t comp_rows = tp_max / ratio;
                seam_tx += n_peers * comp_rows * d.kv_lora_rank * 2ULL;
                seam_tx += n_peers * comp_rows * d.idx_head_dim * 2ULL;
                if (ratio == 2u) {
                    // Broadcast of compressor tail state (kv_state + score_state) from rank 3.
                    seam_tx += 2ULL * d.compressor_tail_ring * d.kv_lora_rank * sizeof(float);
                }
            }
        }
        rep.kv_seam_wire_bytes_per_rank = seam_tx;

        const uint64_t need_with_margin = rep.total_cp4_hbm_bytes + rep.safety_margin_bytes;
        if (free_hbm_bytes < need_with_margin) {
            rep.fits   = false;
            rep.reason = "insufficient free HBM for CP4 (need " +
                         std::to_string(rep.total_cp4_hbm_bytes / (1024ULL * 1024ULL)) + " MiB + " +
                         std::to_string(rep.safety_margin_bytes / (1024ULL * 1024ULL)) + " MiB margin, free " +
                         std::to_string(free_hbm_bytes / (1024ULL * 1024ULL)) + " MiB)";
            return rep;
        }
        rep.fits = true;
        return rep;
    }

    void clear(const Cp4HbmAllocator* alloc = nullptr) noexcept {
        if (slab_va != 0ULL && alloc != nullptr && alloc->free) {
            alloc->free(slab_va);
        }
        slab_va    = 0ULL;
        slab_bytes = 0ULL;
        ready      = false;
        layers.clear();
    }

    // Startup 4-rank AllGather of FP8 attention weights (+ optional sharded shared expert) into one contiguous slab.
    // Zero-copy aliases `sh == rank` directly to local `DenseFp8Cache` VAs, keeping HBM <= 3.32 GiB/rank.
    // Participates in unanimous 4-rank consensus so any HBM or RDMA failure fails closed cleanly on ALL 4 ranks.
    bool init_allgather(const Cp4ModelDims& d,
                        const Cp4Config& cfg,
                        uint32_t my_rank,
                        uint32_t world_size,
                        uint64_t free_hbm_bytes,
                        const std::vector<Cp4LocalLayerWeights>& local_layers,
                        const Cp4HbmAllocator& alloc,
                        const Cp4CollectiveOps& coll,
                        Cp4MeshSync& mesh,
                        std::string* err = nullptr) {
        clear(&alloc);
        rank  = my_rank;
        world = world_size;

        budget = estimate_hbm_footprint(d, cfg, world_size, free_hbm_bytes);
        bool local_ok = cfg.enabled && budget.fits && (my_rank < kCp4WorldSize) &&
                        (local_layers.size() == d.num_layers) && static_cast<bool>(alloc.alloc) &&
                        static_cast<bool>(coll.allgather_to_slots) && static_cast<bool>(coll.allgather_contiguous);
        if (!local_ok && err != nullptr && err->empty()) {
            *err = budget.reason.empty() ? "Cp4WeightBank: invalid init arguments or CP4 disabled" : budget.reason;
        }

        // Phase 1 consensus: every rank must have sufficient HBM headroom before allocating.
        if (!mesh.barrier_all_ok(my_rank, local_ok, err)) {
            return false;
        }

        std::string aerr;
        slab_va = alloc.alloc(budget.total_weight_bank_bytes, &aerr);
        const bool alloc_ok = (slab_va != 0ULL);
        if (!alloc_ok && err != nullptr && err->empty()) {
            *err = "Cp4WeightBank HBM alloc failed: " + aerr;
        }
        if (!mesh.barrier_all_ok(my_rank, alloc_ok, err)) {
            clear(&alloc);
            return false;
        }
        slab_bytes = budget.total_weight_bank_bytes;
        layers.resize(d.num_layers);

        const uint64_t qb_n_loc   = uint64_t(d.local_heads(world_size)) * d.head_dim;
        const uint64_t woa_g_loc  = uint64_t(d.local_o_groups(world_size));
        const uint64_t woa_in     = uint64_t(d.o_group_in_dim());
        const uint64_t wob_k_loc  = woa_g_loc * d.o_lora_rank;
        const uint64_t idxb_n_loc = uint64_t(d.local_idx_heads(world_size)) * d.idx_head_dim;
        const uint64_t woa_elem_b = cfg.attn_oa_fp8 ? 1ULL : 2ULL;

        const uint64_t qb_w_sh   = qb_n_loc * d.q_lora_rank;
        const uint64_t qb_s_sh   = qb_n_loc * sizeof(float);
        const uint64_t woa_w_sh  = woa_g_loc * d.o_lora_rank * woa_in * woa_elem_b;
        const uint64_t woa_s_sh  = cfg.attn_oa_fp8 ? (woa_g_loc * d.o_lora_rank * sizeof(float)) : 0ULL;
        const uint64_t wob_w_sh  = uint64_t(d.hidden_size) * wob_k_loc;
        const uint64_t wob_s_sh  = uint64_t(d.hidden_size) * sizeof(float);
        const uint64_t sink_sh   = uint64_t(d.local_heads(world_size)) * sizeof(float);
        const uint64_t idxb_w_sh = idxb_n_loc * d.q_lora_rank;
        const uint64_t idxb_s_sh = idxb_n_loc * sizeof(float);
        const uint64_t idxwp_sh  = uint64_t(d.local_idx_heads(world_size)) * d.hidden_size * 2ULL;

        uint64_t off           = 0ULL;
        bool     slab_overflow = false;
        auto take = [&](uint64_t sz) noexcept -> uint64_t {
            if (sz == 0ULL) return 0ULL;
            const uint64_t aligned_sz = cp4_align_up(sz, kCp4PageAlignBytes);
            if (off + aligned_sz > slab_bytes) {
                slab_overflow = true;
                return 0ULL;
            }
            const uint64_t base = slab_va + off;
            off += aligned_sz;
            return base;
        };

        auto gather_peer_slots = [&](uint64_t local_src,
                                     uint64_t shard_bytes,
                                     std::array<uint64_t, kCp4WorldSize>& out_slots) -> bool {
            if (shard_bytes == 0ULL || local_src == 0ULL) {
                out_slots.fill(0ULL);
                return true;
            }
            const uint64_t peer_base = take((kCp4WorldSize - 1u) * shard_bytes);
            if (peer_base == 0ULL) return false;
            std::array<uint64_t, kCp4WorldSize> dst_vas{};
            uint32_t peer_idx = 0u;
            for (uint32_t sh = 0u; sh < kCp4WorldSize; ++sh) {
                if (sh == my_rank) {
                    out_slots[sh] = local_src; // Zero-copy alias local DenseFp8Cache VA!
                    dst_vas[sh]   = 0ULL;      // Skip self-copy
                } else {
                    const uint64_t slot_va = peer_base + uint64_t(peer_idx++) * shard_bytes;
                    out_slots[sh] = slot_va;
                    dst_vas[sh]   = slot_va;
                }
            }
            return coll.allgather_to_slots(my_rank, local_src, dst_vas, shard_bytes, err);
        };

        bool gather_ok = true;
        for (uint32_t li = 0u; li < d.num_layers && gather_ok; ++li) {
            const Cp4LocalLayerWeights& lw = local_layers[li];
            Cp4LayerWeightView&         cw = layers[li];

            gather_ok = gather_ok && gather_peer_slots(lw.qb_f8_va, qb_w_sh, cw.qb_f8);
            gather_ok = gather_ok && gather_peer_slots(lw.qb_scale_va, qb_s_sh, cw.qb_scale);
            gather_ok = gather_ok && gather_peer_slots(lw.wo_a_f8_va, woa_w_sh, cw.wo_a_f8);
            if (woa_s_sh > 0ULL) {
                gather_ok = gather_ok && gather_peer_slots(lw.wo_a_scale_va, woa_s_sh, cw.wo_a_scale);
            }
            gather_ok = gather_ok && gather_peer_slots(lw.wo_b_f8_va, wob_w_sh, cw.wo_b_f8);
            gather_ok = gather_ok && gather_peer_slots(lw.wo_b_scale_va, wob_s_sh, cw.wo_b_scale);

            if (cfg.shared_weights_replicated) {
                cw.shared_up_f8.fill(lw.shared_up_f8_va);
                cw.shared_up_scale.fill(lw.shared_up_scale_va);
                cw.shared_dn_f8.fill(lw.shared_dn_f8_va);
                cw.shared_dn_scale.fill(lw.shared_dn_scale_va);
            } else {
                const uint64_t sh_i_loc = d.shared_inter / world_size;
                gather_ok = gather_ok && gather_peer_slots(lw.shared_up_f8_va, (2ULL * sh_i_loc) * d.hidden_size, cw.shared_up_f8);
                gather_ok = gather_ok && gather_peer_slots(lw.shared_up_scale_va, (2ULL * sh_i_loc) * sizeof(float), cw.shared_up_scale);
                gather_ok = gather_ok && gather_peer_slots(lw.shared_dn_f8_va, uint64_t(d.hidden_size) * sh_i_loc, cw.shared_dn_f8);
                gather_ok = gather_ok && gather_peer_slots(lw.shared_dn_scale_va, uint64_t(d.hidden_size) * sizeof(float), cw.shared_dn_scale);
            }

            cw.attn_sink_all_f32 = take(kCp4WorldSize * sink_sh);
            if (cw.attn_sink_all_f32 == 0ULL) {
                gather_ok = false;
            } else if (lw.attn_sink_va != 0ULL) {
                gather_ok = gather_ok && coll.allgather_contiguous(my_rank, lw.attn_sink_va, cw.attn_sink_all_f32, sink_sh, err);
            }

            if (d.is_index_source(li)) {
                gather_ok = gather_ok && gather_peer_slots(lw.idx_wq_b_f8_va, idxb_w_sh, cw.idx_wq_b_f8);
                gather_ok = gather_ok && gather_peer_slots(lw.idx_wq_b_scale_va, idxb_s_sh, cw.idx_wq_b_scale);
                cw.idx_wproj_all_bf16 = take(kCp4WorldSize * idxwp_sh);
                if (cw.idx_wproj_all_bf16 == 0ULL) {
                    gather_ok = false;
                } else if (lw.idx_wproj_bf16_va != 0ULL) {
                    gather_ok = gather_ok && coll.allgather_contiguous(my_rank, lw.idx_wproj_bf16_va, cw.idx_wproj_all_bf16, idxwp_sh, err);
                }
            }
        }

        if (slab_overflow) {
            gather_ok = false;
            if (err != nullptr && err->empty()) *err = "Cp4WeightBank: internal slab sizing overflow";
        }
        if (!mesh.barrier_all_ok(my_rank, gather_ok, err)) {
            clear(&alloc);
            return false;
        }
        ready = true;
        return true;
    }
};

// ============================================================================
// 5. Standard TP4 KV Pool & Index Key Pool Scatter-Write Address Contract
// ============================================================================

// Exact descriptor of one layer's TP4 KV & Indexer views (populated directly from `r.views` and `r.pool`).
struct Cp4LayerKvTarget {
    int32_t              layer               = -1;
    int32_t              kv_source           = -1;
    uint32_t             kv_row              = 512u;
    uint32_t             window              = 128u;
    uint32_t             ring                = 128u;
    uint32_t             ratio               = 0u;   // >0 only on KV-source layers (L2/L8/L14=2, L20=1)
    uint32_t             read_ratio          = 0u;
    uint32_t             pool_rows_per_slot  = 0u;   // Per-slot row stride `r.pool.rows` (NEVER `slots * r.pool.rows`)
    uint32_t             kv_block_tokens     = 128u; // ge::kDsv41KvBlockTokens
    uint64_t             pool_va             = 0ULL; // r.views.kv[i].pool_va (slot 0 base)
    uint64_t             cache_va            = 0ULL; // r.views.kv[i].cache_va (slot 0 window ring)
    std::vector<int32_t> write_block_table;          // r.pool.write[i] (slot 0 physical block IDs)
    // Indexer key pool (populated on KV-source layers and inherited by L24/L28/L32/L36 via `idx_key_source`):
    uint32_t             idx_head_dim        = 128u;
    uint32_t             idx_blocks_per_slot = 0u;
    uint64_t             idx_keys_va         = 0ULL; // r.views.indexer[k].keys_va (slot 0 base)
    // Compressor tails (populated on ratio-2 KV-source layers):
    uint32_t             tail_ring           = 0u;
    uint64_t             kv_state_va         = 0ULL;
    uint64_t             score_state_va      = 0ULL;
    // Multi-slot bounds & inherited index key metadata (0 / -1 preserve backwards compatibility):
    uint32_t             max_slots           = 0u;   // >0 enforces `slot_id < max_slots` fail-closed
    int32_t              idx_key_source      = -1;   // KV-source layer owning this layer's index key pool
    uint32_t             idx_ratio           = 0u;   // Index key ratio (>0 on all 8 index-source layers; 0 falls back to `ratio`)

    // Normalizes `DenseKvVa::pool_rows` (which `dw::page_slots` scales by `slots`) into per-slot rows.
    static constexpr uint32_t per_slot_pool_rows(uint32_t view_pool_rows, uint32_t view_slots) noexcept {
        return (view_slots > 1u) ? (view_pool_rows / view_slots) : view_pool_rows;
    }

    bool slot_valid(uint32_t slot_id) const noexcept {
        return (max_slots == 0u) || (slot_id < max_slots);
    }

    uint32_t effective_idx_ratio() const noexcept {
        return (idx_ratio > 0u) ? idx_ratio : ratio;
    }

    // Total index key rows allocated per chat slot (covers both KV-source layers and L24/L28/L32/L36 readers).
    uint32_t index_key_rows_per_slot() const noexcept {
        const uint32_t r = effective_idx_ratio();
        if (r == 0u || idx_keys_va == 0ULL || idx_blocks_per_slot == 0u || kv_block_tokens == 0u ||
            (kv_block_tokens % r) != 0u) {
            return 0u;
        }
        return idx_blocks_per_slot * (kv_block_tokens / r);
    }

    // Base VA of `slot_id`'s KV pool slice (used by direct-chain attention for multi-slot offset binding).
    uint64_t slot_pool_base_va(uint32_t slot_id) const noexcept {
        if (pool_va == 0ULL || kv_row == 0u || !slot_valid(slot_id)) return 0ULL;
        if (slot_id > 0u && pool_rows_per_slot == 0u) return 0ULL;
        return pool_va + uint64_t(slot_id) * uint64_t(pool_rows_per_slot) * uint64_t(kv_row) * 2ULL;
    }

    // Exact HBM byte VA of window ring row for `(slot_id, pos)` matching `dsv41_views.cpp::ring_view`.
    uint64_t window_ring_row_va(uint32_t slot_id, uint32_t pos) const noexcept {
        if (cache_va == 0ULL || ring == 0u || kv_row == 0u || !slot_valid(slot_id)) return 0ULL;
        if (slot_id > 0u && pool_rows_per_slot == 0u) return 0ULL;
        const uint64_t slot_off = uint64_t(slot_id) * uint64_t(pool_rows_per_slot) * uint64_t(kv_row) * 2ULL;
        const uint64_t row_off  = uint64_t(pos % ring) * uint64_t(kv_row) * 2ULL;
        return cache_va + slot_off + row_off;
    }

    // Exact HBM byte VA of compressed KV row `ci = pos / ratio` matching `dsv41_views.cpp::kv_write_views`.
    uint64_t compressed_kv_row_va(uint32_t slot_id, uint32_t comp_idx) const noexcept {
        if (pool_va == 0ULL || ratio == 0u || kv_block_tokens == 0u || (kv_block_tokens % ratio) != 0u ||
            kv_row == 0u || write_block_table.empty() || !slot_valid(slot_id)) {
            return 0ULL;
        }
        const uint32_t block_rows = kv_block_tokens / ratio;
        if (block_rows == 0u) return 0ULL;
        if (slot_id > 0u && (pool_rows_per_slot == 0u || (pool_rows_per_slot % block_rows) != 0u)) {
            return 0ULL;
        }
        const uint32_t lb     = comp_idx / block_rows;
        const uint32_t in_blk = comp_idx % block_rows;
        if (lb >= write_block_table.size() || write_block_table[lb] < 0) return 0ULL;
        const uint64_t phys_blk =
            static_cast<uint64_t>(write_block_table[lb]) +
            uint64_t(slot_id) * (uint64_t(pool_rows_per_slot) / uint64_t(block_rows));
        return pool_va + (phys_blk * uint64_t(block_rows) + uint64_t(in_blk)) * uint64_t(kv_row) * 2ULL;
    }

    // Exact HBM byte VA of indexer key row `ci = pos / ratio` matching `dsv41_views.cpp::key_views`.
    // Bounds-checked against `slot_rows` so `slot_id` can never overflow into `slot_id + 1`.
    uint64_t index_key_row_va(uint32_t slot_id, uint32_t comp_idx) const noexcept {
        const uint32_t r = effective_idx_ratio();
        if (r == 0u || idx_keys_va == 0ULL || idx_blocks_per_slot == 0u || kv_block_tokens == 0u ||
            (kv_block_tokens % r) != 0u || idx_head_dim == 0u || !slot_valid(slot_id)) {
            return 0ULL;
        }
        const uint32_t block_rows = kv_block_tokens / r;
        const uint64_t slot_rows  = uint64_t(idx_blocks_per_slot) * uint64_t(block_rows);
        if (uint64_t(comp_idx) >= slot_rows) return 0ULL;
        return idx_keys_va + (uint64_t(slot_id) * slot_rows + uint64_t(comp_idx)) * uint64_t(idx_head_dim) * 2ULL;
    }

    // Exact HBM byte VA of compressor tail state slice for `slot_id`.
    uint64_t kv_state_slot_va(uint32_t slot_id) const noexcept {
        if (kv_state_va == 0ULL || kv_row == 0u || !slot_valid(slot_id)) return 0ULL;
        if (slot_id > 0u && tail_ring == 0u) return 0ULL;
        return kv_state_va + uint64_t(slot_id) * uint64_t(tail_ring) * uint64_t(kv_row) * sizeof(float);
    }
    uint64_t score_state_slot_va(uint32_t slot_id) const noexcept {
        if (score_state_va == 0ULL || kv_row == 0u || !slot_valid(slot_id)) return 0ULL;
        if (slot_id > 0u && tail_ring == 0u) return 0ULL;
        return score_state_va + uint64_t(slot_id) * uint64_t(tail_ring) * uint64_t(kv_row) * sizeof(float);
    }
};

// ---- Rank-local indexer scores of one index-source layer (session step 7b) ----

// What a rank's indexer score launch reads from the bucket plan and the scratch pool.
struct Cp4IndexScoreInputs {
    uint32_t pos_beg               = 0u;    // First position of this rank's rows
    uint32_t tp_per_rank           = 0u;    // Real rows of this rank
    uint32_t bucket_rows           = 0u;    // Launch rows R of the bucket plan
    uint32_t ratio                 = 1u;    // Compress ratio of the layer's keys
    bool     use_cand              = false; // The layer scores the candidate blocks of the candidate source
    uint32_t cand_blocks           = 0u;    // Candidate blocks a row (MC)
    uint32_t full_slots            = 0u;    // Score slots S the bucket plan compiled (its reach, on the 128 grid)
    uint64_t pool_base_va          = 0ULL;  // Scratch pool the 4 head-shard score planes sit in
    uint64_t pool_cap_bytes        = 0ULL;
    uint32_t key_rows_per_slot     = 0u;    // Index key rows one chat slot holds (0: not checked)
    uint32_t tpc_cores             = 24u;
    bool     tight_512_slots       = false; // When true, rounds >2048 slots to 512-slot multiples (matches TP4)
    uint32_t max_pos_excl_override = 0u;    // Optional explicit exclusive max pos (used for zig-zag ranks)
};

// The launch geometry of the 4 head-shard score planes `[s_act, R]` BF16 and of `banz_dsv41_idx_score_bf16`.
struct Cp4IndexScorePlan {
    bool                                ok          = false;
    std::string                         why;
    uint32_t                            max_comp    = 0u; // Compressed rows the rank's last position reaches
    uint32_t                            need_slots  = 0u; // Score slots that reach needs
    uint32_t                            s_act       = 0u; // Slots launched: rounded up on the 128-slot kernel grid
    uint64_t                            shard_bytes = 0ULL;
    std::array<uint64_t, kCp4WorldSize> slot_va{};
    uint32_t                            grid0 = 0u, grid1 = 0u, box0 = 0u, box1 = 0u;
};

// Plans one rank's score launch and refuses it when the kernel would skip rows or the planes would not fit:
// the kernel writes nothing for a row whose reach passes the launched slots, and a later select would then
// read stale scores, so a reach past the bucket's compiled slots is an error here, never a silent clamp.
inline Cp4IndexScorePlan plan_cp4_index_scores(const Cp4IndexScoreInputs& in) {
    Cp4IndexScorePlan p{};
    auto fail = [&p](std::string why) {
        p.why = std::move(why);
        return p;
    };
    if (in.tp_per_rank == 0u || in.bucket_rows < in.tp_per_rank || in.ratio == 0u || in.tpc_cores == 0u) {
        return fail("cp4 idx: empty rank rows, a bucket smaller than them, or ratio 0");
    }
    if (in.full_slots == 0u || (in.full_slots % 128u) != 0u) {
        return fail("cp4 idx: the bucket's score slots are not a positive multiple of 128");
    }
    if (in.max_pos_excl_override == 0u &&
        in.tp_per_rank > (std::numeric_limits<uint32_t>::max() - in.pos_beg)) {
        return fail("cp4 idx: rank position range overflows uint32");
    }
    const uint32_t max_pos = (in.max_pos_excl_override > 0u) ? in.max_pos_excl_override : (in.pos_beg + in.tp_per_rank);
    if (max_pos < in.pos_beg) {
        return fail("cp4 idx: max_pos_excl_override precedes pos_beg");
    }
    p.max_comp            = cp4_ceil_div_u32(max_pos, in.ratio);
    const uint32_t blocks = cp4_ceil_div_u32(p.max_comp, 8u);
    p.need_slots          = in.use_cand ? (8u * std::min(blocks, in.cand_blocks)) : p.max_comp;
    if (p.need_slots > in.full_slots) {
        return fail("cp4 idx: positions up to " + std::to_string(max_pos) + " need " + std::to_string(p.need_slots) +
                    " score slots, the bucket plan compiled " + std::to_string(in.full_slots));
    }
    if (in.key_rows_per_slot != 0u && p.max_comp > in.key_rows_per_slot) {
        return fail("cp4 idx: " + std::to_string(p.max_comp) + " compressed rows pass the index key pool's " +
                    std::to_string(in.key_rows_per_slot) + " rows a slot");
    }
    if (in.tight_512_slots && p.need_slots > 2048u) {
        p.s_act = std::min<uint32_t>(cp4_align_up_u32(p.need_slots, 512u), in.full_slots);
    } else {
        p.s_act = 128u;
        while (p.s_act < p.need_slots && p.s_act < in.full_slots &&
               p.s_act <= (std::numeric_limits<uint32_t>::max() >> 1u)) {
            p.s_act <<= 1u;
        }
        p.s_act = std::min(p.s_act, in.full_slots);
    }
    if (p.s_act < p.need_slots || (p.s_act % 128u) != 0u) {
        return fail("cp4 idx: rounded s_act failed 128-slot alignment or coverage invariant");
    }
    p.shard_bytes = uint64_t(p.s_act) * in.bucket_rows * sizeof(uint16_t);
    if (in.pool_base_va == 0ULL || uint64_t(kCp4WorldSize) * p.shard_bytes > in.pool_cap_bytes) {
        return fail("cp4 idx: 4 score planes of " + std::to_string(p.shard_bytes) + " B exceed the scratch pool");
    }
    for (uint32_t s = 0u; s < kCp4WorldSize; ++s) p.slot_va[s] = in.pool_base_va + uint64_t(s) * p.shard_bytes;
    // Index space {S / 128, R}: rows split across the TPC cores, any spare cores across the 128 slot tiles.
    const uint32_t tiles     = p.s_act / 128u;
    const uint32_t row_cores = std::min(in.bucket_rows, in.tpc_cores);
    const uint32_t tile_div  = std::max(1u, in.tpc_cores / row_cores);
    p.grid0 = tiles;
    p.grid1 = in.bucket_rows;
    p.box0  = std::max(1u, cp4_ceil_div_u32(tiles, tile_div));
    p.box1  = std::max(1u, cp4_ceil_div_u32(in.bucket_rows, row_cores));
    p.ok    = true;
    return p;
}

// ---- Routed expert unpack against the MME (session `cp4_run_global_moe_ep4`) ----

// Barrier of a chain op, in the chain compiler's terms (`ge::ChainBarrierMode`, same values).
enum class Cp4Wait : uint8_t {
    kNone = 0u,
    kTpc  = 1u, // Every TPC op signaled before the op's barrier group
    kMme  = 2u, // Every MME op signaled before the op's barrier group
};

// How expert g's unpack is ordered: `same_group` makes it a sibling of the MME group right ahead of it, so it
// waits on that group's entry snapshot (the MME ops before the group) and not on the group itself.
struct Cp4UnpackBarrier {
    Cp4Wait wait       = Cp4Wait::kTpc;
    bool    same_group = false;
};

// An unpack may run under the MME only when the expert ahead of it reads another SRAM slot.
inline constexpr bool cp4_unpack_overlaps(bool overlap_on, uint32_t sram_slots) noexcept {
    return overlap_on && sram_slots >= 2u;
}

// Emits one projection phase over `n` routed experts, expert g's weights unpacked to SRAM slot g % slots:
//   serial     : U(0) M(0) U(1) M(1) ...            U(g) waits every MME before it (the TPCs idle under the MME).
//   overlapped : U(0) M(0)a U(1) M(0)b M(1)a U(2) ...  U(g + 1) is a sibling of M(g)'s first group: it waits the
//                MME ops ahead of that group, M(0) .. M(g - 1), so the slot it rewrites (last read by M(g - 1) or
//                earlier) is free, and M(g + 1) waits every TPC op ahead of it, U(g + 1) included.
// `mme_head(g)` emits expert g's first MME barrier group, `mme_tail(g)` its remaining ones.
template <typename Unpack, typename MmeHead, typename MmeTail>
inline void cp4_emit_expert_phase(uint32_t n, bool overlapped, Unpack&& unpack, MmeHead&& mme_head,
                                  MmeTail&& mme_tail) {
    for (uint32_t g = 0u; g < n; ++g) {
        if (g == 0u) {
            unpack(g, Cp4UnpackBarrier{Cp4Wait::kTpc, false});
        } else if (!overlapped) {
            unpack(g, Cp4UnpackBarrier{Cp4Wait::kMme, false});
        }
        mme_head(g);
        if (overlapped && g + 1u < n) unpack(g + 1u, Cp4UnpackBarrier{Cp4Wait::kMme, true});
        mme_tail(g);
    }
}

// ============================================================================
// 6. 4-Way Context-Parallel Prefill Engine & Session Hook Contract
// ============================================================================

enum class Cp4RunStatus : uint8_t {
    kHandled     = 0u, // CP4 (+ any <256 remainder via TP4 callback) completed successfully
    kFallbackTp4 = 1u, // Ineligible or CP4 bank not ready; caller runs normal TP4 with zero side effects
    kError       = 2u, // Fatal runtime error during CP4 execution (err populated)
};

struct Cp4StepStats {
    uint64_t rounds_executed        = 0ULL;
    uint64_t cp4_tokens_processed   = 0ULL;
    uint64_t tp4_lead_tokens        = 0ULL;
    uint64_t tp4_tail_tokens        = 0ULL;
    uint64_t collective_ag_calls    = 0ULL;
    uint64_t collective_rs_calls    = 0ULL;
    uint64_t collective_bcast_calls = 0ULL;
    double   total_ms               = 0.0;
    double   kv_seam_ms             = 0.0;
    double   attn64_ms              = 0.0;
    double   moe_allgather_ms       = 0.0;
    double   moe_compute_ms         = 0.0;
    double   moe_reducescatter_ms   = 0.0;
    double   lm_head_ms             = 0.0;
};

// Device-level layer execution hooks invoked by `Cp4PrefillEngine::run_prefill_4rank`.
// Concrete Gaudi 2 bindings wire these onto `DenseFp8Cache`, `MmeAttnCache` (BF16), `CompactMoeCache`,
// and `RoceOrShmCollective` / `Dsv41KsobAllReduce`; CPU tests wire them onto exact reference math.
struct Cp4LayerOps {
    // Embed rank-local `tp_per_rank` tokens at `[rank_start_pos .. rank_start_pos + tp_per_rank)` into `x_res_va`.
    std::function<bool(uint32_t rank, const int32_t* local_tokens, uint32_t tp_per_rank, uint32_t rank_start_pos,
                       uint64_t x_res_va, std::string* err)>
        run_embed;

    // Optional Engram host prefetch & gate fuse for Engram layers (L1, L14).
    std::function<bool(uint32_t rank, uint32_t layer_idx, uint32_t slot_id, uint32_t rank_start_pos,
                       uint32_t tp_per_rank, uint64_t x_res_va, std::string* err)>
        run_engram;

    // KV-source pre-pass (L2/L8/L14 ratio=2, L20 ratio=1): computes rank-local compressed KV into `comp_send_va`
    // (`tp/ratio x kv_dim` BF16), indexer keys into `idxk_send_va` (`tp/ratio x idx_dim` BF16), and updates
    // local compressor tail state.
    std::function<bool(uint32_t rank, uint32_t layer_idx, uint32_t slot_id, const Cp4RoundSpan& round,
                       uint64_t x_res_va, uint64_t comp_send_va, uint64_t idxk_send_va,
                       const Cp4LayerKvTarget& kv_target, std::string* err)>
        run_kv_source_local;

    // Scatter-write ALL `4 * tp / ratio` gathered compressed KV rows & indexer keys directly into this rank's
    // standard TP4 `r.views.kv` pool and `r.views.indexer` pool (exact block-table mapping for TP4 decode parity!).
    std::function<bool(uint32_t rank, uint32_t layer_idx, uint32_t slot_id, const Cp4RoundSpan& round,
                       uint64_t gathered_comp_va, uint64_t gathered_idxk_va,
                       const Cp4LayerKvTarget& kv_target, std::string* err)>
        scatter_kv_to_tp4_pool;

    // Compute rank-local trailing window rows (`win_tail_rows` BF16) into `win_send_va` for seam AllGather.
    std::function<bool(uint32_t rank, uint32_t layer_idx, const Cp4RoundSpan& round,
                       uint64_t x_res_va, uint64_t win_send_va, std::string* err)>
        compute_window_tail;

    // Scatter owner rank 3's final trailing window rows into this rank's standard TP4 `kv_target.cache_va` ring.
    std::function<bool(uint32_t rank, uint32_t layer_idx, uint32_t slot_id, const Cp4RoundSpan& round,
                       uint64_t win_recv_all_va, const Cp4LayerKvTarget& kv_target, std::string* err)>
        scatter_window_ring;

    // 100% rank-local 64-head causal attention (ZERO mixer_allreduce!):
    //   `hc_pre_attn -> qkv_a -> q_b(4 shards, 64H) -> causal 64H BF16 MME FlashAttention over [0..pos]
    //    -> attn_o_a(4 shards) -> attn_o_b(4 shards) -> mhc_post_attn` updating `x_res_va` in-place.
    // Receives `win_recv_all_va` so rank > 0 reads rank-1's last 128 window tokens seamlessly.
    std::function<bool(uint32_t rank, uint32_t layer_idx, uint32_t slot_id, const Cp4RoundSpan& round,
                       const Cp4LayerWeightView& weights, const Cp4LayerKvTarget& kv_target,
                       uint64_t win_recv_all_va, uint64_t x_res_va, std::string* err)>
        run_attn_64h_local;

    // FFN prep + routing on rank-local Tp tokens:
    //   `hc_pre_ffn -> quantize(x_fp8, row_scale) + moe_route(topk_ids, topk_w)`.
    std::function<bool(uint32_t rank, uint32_t layer_idx, const Cp4RoundSpan& round,
                       uint64_t x_res_va, uint64_t local_x_fp8_va, uint64_t local_xs_va,
                       uint64_t local_topk_ids_va, uint64_t local_topk_w_va, std::string* err)>
        run_ffn_prep_and_route;

    // Local unsharded shared expert (`dsv4_shared_up -> swiglu -> dsv4_shared_down`) over local slices
    // `[slice_beg .. slice_end)` — overlapped with RoCE AllGather (first half) & ReduceScatter (second half)!
    std::function<bool(uint32_t rank, uint32_t layer_idx, const Cp4RoundSpan& round,
                       uint32_t slice_beg, uint32_t slice_end, const Cp4LayerWeightView& weights,
                       uint64_t local_x_fp8_va, uint64_t local_xs_va, uint64_t se_out_va, std::string* err)>
        run_shared_expert_slices;

    // 1x Global EP4 Routed MoE pass: executes this rank's 96 local routed experts ONCE over ALL `4 * Tp`
    // global tokens using `CompactMoE` Tight-M (`M=256/512`), writing partial BF16 output to `moe_all_bf16_va`.
    std::function<bool(uint32_t rank, uint32_t layer_idx, const Cp4RoundSpan& round,
                       uint64_t all_x_fp8_va, uint64_t all_xs_va,
                       uint64_t all_topk_ids_va, uint64_t all_topk_w_va,
                       uint64_t moe_all_bf16_va, std::string* err)>
        run_global_moe_local_experts;

    // Combine reduced `moe_local_bf16_va` + `se_out_va` and apply `mhc_post_ffn` into `x_res_va`.
    std::function<bool(uint32_t rank, uint32_t layer_idx, const Cp4RoundSpan& round,
                       uint64_t moe_local_bf16_va, uint64_t se_out_va, uint64_t x_res_va, std::string* err)>
        run_ffn_combine_post;

    // Optional capture of trailing MTP hidden taps (L37, L38, L39) on rank 3.
    std::function<bool(uint32_t rank, uint32_t layer_idx, const Cp4RoundSpan& round,
                       uint64_t x_res_va, std::string* err)>
        capture_mtp_tap;

    // Optional final-token LM head on all 4 ranks after rank 3 broadcasts the last token's hidden state.
    std::function<bool(uint32_t rank, const Cp4RoundSpan& round,
                       uint64_t last_token_x_va, std::string* err)>
        run_final_lm_head;
};

// Reusable per-rank CP4 activation & global-MoE HBM workspace.
struct Cp4Workspace {
    uint64_t slab_va          = 0ULL;
    uint64_t slab_bytes       = 0ULL;
    uint32_t max_tp_per_rank  = 0u;
    uint64_t x_res_va         = 0ULL;
    uint64_t se_out_va        = 0ULL;
    uint64_t win_send_va      = 0ULL;
    uint64_t win_recv_all_va  = 0ULL;
    uint64_t comp_send_va     = 0ULL;
    uint64_t comp_all_va      = 0ULL;
    uint64_t idxk_send_va     = 0ULL;
    uint64_t idxk_all_va      = 0ULL;
    uint64_t local_x_fp8_va   = 0ULL;
    uint64_t local_xs_va      = 0ULL;
    uint64_t local_topk_id_va = 0ULL;
    uint64_t local_topk_w_va  = 0ULL;
    uint64_t all_x_fp8_va     = 0ULL;
    uint64_t all_xs_va        = 0ULL;
    uint64_t all_topk_id_va   = 0ULL;
    uint64_t all_topk_w_va    = 0ULL;
    uint64_t moe_acc_f32_va    = 0ULL;
    uint64_t moe_acc_f32_bytes = 0ULL;
    uint64_t moe_all_bf16_va  = 0ULL;
    uint64_t moe_loc_bf16_va  = 0ULL;
    uint64_t last_tok_x_va    = 0ULL;

    bool init(const Cp4ModelDims& d,
              const Cp4Config& cfg,
              const Cp4HbmAllocator& alloc,
              std::string* err = nullptr) {
        clear(&alloc);
        max_tp_per_rank = std::clamp<uint32_t>(cfg.max_tp_per_rank, kCp4ShardAlignTokens, kCp4MaxTpPerRank);
        const uint64_t tp     = max_tp_per_rank;
        const uint64_t n_all  = kCp4WorldSize * tp;
        const uint64_t w_tail = std::max<uint64_t>(cfg.win_tail_rows, d.sliding_window);

        auto sz_of = [](uint64_t n) noexcept { return cp4_align_up(std::max<uint64_t>(n, 4096ULL), kCp4PageAlignBytes); };
        const uint64_t s_xres   = sz_of(tp * d.hc_mult * d.hidden_size * 2ULL);
        const uint64_t s_se     = sz_of(tp * d.hidden_size * 2ULL);
        const uint64_t s_wsend  = sz_of(w_tail * d.kv_lora_rank * 2ULL);
        const uint64_t s_wrecv  = sz_of(kCp4WorldSize * w_tail * d.kv_lora_rank * 2ULL);
        const uint64_t s_csend  = sz_of(tp * d.kv_lora_rank * 2ULL);
        const uint64_t s_call   = sz_of(n_all * d.kv_lora_rank * 2ULL);
        const uint64_t s_isend  = sz_of(tp * d.idx_head_dim * 2ULL);
        const uint64_t s_iall   = sz_of(n_all * d.idx_head_dim * 2ULL);
        const uint64_t s_lxf8   = sz_of(tp * d.hidden_size * 1ULL);
        const uint64_t s_lxs    = sz_of(tp * sizeof(float));
        const uint64_t s_ltid   = sz_of(tp * d.top_k * sizeof(int32_t));
        const uint64_t s_ltw    = sz_of(tp * d.top_k * sizeof(float));
        const uint64_t s_axf8   = sz_of(n_all * d.hidden_size * 1ULL);
        const uint64_t s_axs    = sz_of(n_all * sizeof(float));
        const uint64_t s_atid   = sz_of(n_all * d.top_k * sizeof(int32_t));
        const uint64_t s_atw    = sz_of(n_all * d.top_k * sizeof(float));
        // Reused during step 7b for 4 head-shard indexer score planes `[s_act, max_tp]` BF16 (up to s_act=16384 at L28+).
        const uint64_t s_macc   = sz_of(std::max<uint64_t>(n_all * d.hidden_size * sizeof(float),
                                                           kCp4WorldSize * 16384ULL * tp * sizeof(uint16_t)));
        const uint64_t s_mall   = sz_of(n_all * d.hidden_size * 2ULL);
        const uint64_t s_mloc   = sz_of(tp * d.hidden_size * 2ULL);
        const uint64_t s_lastx  = sz_of(uint64_t(d.hc_mult) * d.hidden_size * 2ULL);

        const uint64_t total = s_xres + s_se + s_wsend + s_wrecv + s_csend + s_call + s_isend + s_iall +
                               s_lxf8 + s_lxs + s_ltid + s_ltw + s_axf8 + s_axs + s_atid + s_atw +
                               s_macc + s_mall + s_mloc + s_lastx;
        slab_va = alloc.alloc(total, err);
        if (slab_va == 0ULL) return false;
        slab_bytes = total;

        uint64_t cur = slab_va;
        auto take = [&](uint64_t sz) noexcept -> uint64_t {
            const uint64_t a = cur;
            cur += sz;
            return a;
        };
        x_res_va         = take(s_xres);
        se_out_va        = take(s_se);
        win_send_va      = take(s_wsend);
        win_recv_all_va  = take(s_wrecv);
        comp_send_va     = take(s_csend);
        comp_all_va      = take(s_call);
        idxk_send_va     = take(s_isend);
        idxk_all_va      = take(s_iall);
        local_x_fp8_va   = take(s_lxf8);
        local_xs_va      = take(s_lxs);
        local_topk_id_va = take(s_ltid);
        local_topk_w_va  = take(s_ltw);
        all_x_fp8_va     = take(s_axf8);
        all_xs_va        = take(s_axs);
        all_topk_id_va   = take(s_atid);
        all_topk_w_va    = take(s_atw);
        moe_acc_f32_va    = take(s_macc);
        moe_acc_f32_bytes = s_macc;
        moe_all_bf16_va  = take(s_mall);
        moe_loc_bf16_va  = take(s_mloc);
        last_tok_x_va    = take(s_lastx);
        return true;
    }

    void clear(const Cp4HbmAllocator* alloc = nullptr) noexcept {
        if (slab_va != 0ULL && alloc != nullptr && alloc->free) {
            alloc->free(slab_va);
        }
        *this = Cp4Workspace{};
    }
};

// Main 4-Way Context-Parallel Prefill Engine.
// Each rank holds one `Cp4PrefillEngine` instance sharing a `Cp4MeshSync` across the 4 rank threads.
class Cp4PrefillEngine {
public:
    Cp4PrefillEngine() = default;

    bool is_ready() const noexcept { return initialized_ && weight_bank_.ready && workspace_.slab_va != 0ULL; }
    const Cp4Config& config() const noexcept { return cfg_; }
    const Cp4ModelDims& dims() const noexcept { return dims_; }
    const Cp4WeightBank& weight_bank() const noexcept { return weight_bank_; }
    const Cp4Workspace& workspace() const noexcept { return workspace_; }
    const Cp4StepStats& stats() const noexcept { return stats_; }

    bool init(const Cp4ModelDims& dims,
              const Cp4Config& cfg,
              uint32_t my_rank,
              uint32_t world_size,
              uint64_t free_hbm_bytes,
              const std::vector<Cp4LocalLayerWeights>& local_layers,
              const Cp4HbmAllocator& alloc,
              const Cp4CollectiveOps& coll,
              Cp4MeshSync& mesh,
              std::string* err = nullptr) {
        shutdown(&alloc);
        dims_  = dims;
        cfg_   = cfg;
        rank_  = my_rank;
        world_ = world_size;

        if (!weight_bank_.init_allgather(dims_, cfg_, my_rank, world_size, free_hbm_bytes,
                                         local_layers, alloc, coll, mesh, err)) {
            return false;
        }
        const bool ws_ok = workspace_.init(dims_, cfg_, alloc, err);
        if (!mesh.barrier_all_ok(my_rank, ws_ok, err)) {
            shutdown(&alloc);
            return false;
        }
        mesh_        = &mesh;
        initialized_ = true;
        return true;
    }

    void shutdown(const Cp4HbmAllocator* alloc = nullptr) noexcept {
        workspace_.clear(alloc);
        weight_bank_.clear(alloc);
        mesh_        = nullptr;
        initialized_ = false;
    }

    // Executes one 4-rank CP4 prefill round (`4 * round.tp_per_rank` tokens) across all `dims_.num_layers` layers.
    bool run_prefill_4rank(uint32_t slot_id,
                           const Cp4TokenRow* all_rows,
                           const Cp4RoundSpan& round,
                           const std::vector<Cp4LayerKvTarget>& kv_targets,
                           const Cp4LayerOps& ops,
                           const Cp4CollectiveOps& coll,
                           std::string* err = nullptr) {
        if (!is_ready()) {
            if (err != nullptr) *err = "Cp4PrefillEngine::run_prefill_4rank: engine not initialized";
            return false;
        }
        if (kv_targets.size() != dims_.num_layers || round.tp_per_rank == 0u ||
            round.tp_per_rank > workspace_.max_tp_per_rank) {
            if (err != nullptr) *err = "Cp4PrefillEngine::run_prefill_4rank: invalid round geometry or kv_targets";
            return false;
        }

        using Clock = std::chrono::steady_clock;
        auto add_ms = [](double& acc, Clock::time_point t0) {
            acc += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        };
        const auto t_round0 = Clock::now();

        const uint32_t tp          = round.tp_per_rank;
        const uint32_t my_pos_beg  = round.rank_start_pos(rank_);
        const uint32_t tail_owner  = round.tail_owner_rank();
        const uint32_t last_owner  = round.last_token_owner_rank();
        const uint32_t w_tail      = std::min<uint32_t>(tp, std::max<uint32_t>(cfg_.win_tail_rows, dims_.sliding_window));
        const uint32_t n_slices    = static_cast<uint32_t>(round.slices.size());
        const uint32_t se_ag_split = (n_slices * 3u) / 8u;

        // 1. Local embedding lookup for this rank's `tp` tokens.
        // Abort the shared mesh immediately on any rank failure so peers waiting in a collective wake
        // in microseconds instead of stalling until barrier/watchdog timeout.
        auto fail_stage = [&](int li, const char* stage) -> bool {
            if (mesh_ != nullptr) mesh_->abort();
            std::fprintf(stderr, "[CP4_ERR] rank=%u li=%d stage=%s err=%s\n",
                         rank_, li, stage, (err != nullptr && !err->empty()) ? err->c_str() : "(empty)");
            std::fflush(stderr);
            return false;
        };
        if (rank_ == 0u) {
            std::fprintf(stderr, "[PROF_CP4] start round_tokens=%u tp=%u slices=%u pos_beg=%u layout=%s\n",
                         round.round_tokens, tp, n_slices, my_pos_beg, round.is_zigzag() ? "zigzag" : "contiguous");
            std::fflush(stderr);
        }
        // The traced layer (`BANZ_DSV41_CP4_TRACE_LAYER`) names each stage a rank enters, so a stalled round
        // shows the stage every rank was in.
        const int32_t trace_li = cp4_trace_layer();
        auto trace_stage = [this, trace_li](uint32_t li, const char* stage) {
            if (static_cast<int32_t>(li) != trace_li) return;
            std::fprintf(stderr, "[CP4_TRACE] r=%u li=%u enter=%s\n", rank_, li, stage);
            std::fflush(stderr);
        };
        std::vector<int32_t> local_toks(tp);
        for (uint32_t i = 0u; i < tp; ++i) {
            local_toks[i] = all_rows[round.local_to_batch_idx(rank_, i)].token;
        }
        if (!ops.run_embed(rank_, local_toks.data(), tp, my_pos_beg, workspace_.x_res_va, err)) {
            return fail_stage(-1, "run_embed");
        }

        // 2. 40-layer Context-Parallel Backbone Loop.
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            const Cp4LayerWeightView& cw = weight_bank_.layers[li];
            const Cp4LayerKvTarget&   kv = kv_targets[li];

            // 2a. Optional Engram layer (L1, L14).
            if (dims_.is_engram_layer(li) && ops.run_engram) {
                if (!ops.run_engram(rank_, li, slot_id, my_pos_beg, tp, workspace_.x_res_va, err)) {
                    return fail_stage(static_cast<int>(li), "run_engram");
                }
            }

            // 2b. KV-Source & Window-Tail Seam Exchange (< 40 MiB total across 40 layers).
            {
                const auto t_seam0 = Clock::now();
                if (dims_.is_kv_source(li)) {
                    const uint32_t ratio = std::max<uint32_t>(1u, dims_.compress_ratio(li));
                    const uint64_t comp_rows_rank = tp / ratio;
                    if (!ops.run_kv_source_local(rank_, li, slot_id, round, workspace_.x_res_va,
                                                 workspace_.comp_send_va, workspace_.idxk_send_va, kv, err)) {
                        return fail_stage(static_cast<int>(li), "run_kv_source_local");
                    }
                    if (!coll.allgather_contiguous(rank_, workspace_.comp_send_va, workspace_.comp_all_va,
                                                   comp_rows_rank * dims_.kv_lora_rank * 2ULL, err)) {
                        return fail_stage(static_cast<int>(li), "ag_comp");
                    }
                    ++stats_.collective_ag_calls;
                    if (!coll.allgather_contiguous(rank_, workspace_.idxk_send_va, workspace_.idxk_all_va,
                                                   comp_rows_rank * dims_.idx_head_dim * 2ULL, err)) {
                        return fail_stage(static_cast<int>(li), "ag_idxk");
                    }
                    ++stats_.collective_ag_calls;
                    // Broadcast tail owner rank's final ratio-2 compressor tail state so all 4 ranks stay bit-identical.
                    if (ratio == 2u && kv.kv_state_va != 0ULL && kv.score_state_va != 0ULL && kv.tail_ring > 0u) {
                        const uint64_t st_bytes = uint64_t(kv.tail_ring) * dims_.kv_lora_rank * sizeof(float);
                        const uint64_t ks_va    = kv.kv_state_slot_va(slot_id);
                        const uint64_t ss_va    = kv.score_state_slot_va(slot_id);
                        if (ks_va == 0ULL || ss_va == 0ULL) {
                            if (err != nullptr && err->empty()) {
                                *err = "cp4 bcast_tail: invalid multi-slot tail state VA for slot_id=" +
                                       std::to_string(slot_id);
                            }
                            return fail_stage(static_cast<int>(li), "bcast_tail");
                        }
                        if (!coll.broadcast_bytes(rank_, tail_owner, ks_va, ks_va, st_bytes, err) ||
                            !coll.broadcast_bytes(rank_, tail_owner, ss_va, ss_va, st_bytes, err)) {
                            return fail_stage(static_cast<int>(li), "bcast_tail");
                        }
                        stats_.collective_bcast_calls += 2ULL;
                    }
                    // Scatter-write ALL 4*tp/ratio rows directly into this rank's standard TP4 KV & index pools!
                    if (!ops.scatter_kv_to_tp4_pool(rank_, li, slot_id, round,
                                                    workspace_.comp_all_va, workspace_.idxk_all_va, kv, err)) {
                        return fail_stage(static_cast<int>(li), "scatter_kv");
                    }
                }

                // Exchange trailing window rows (rank r-1 -> rank r causal prefix; ring write runs AFTER attn64
                // so rank 0 can read prior cached prefix window slots `[start_pos - window .. start_pos)` untouched!).
                if (!ops.compute_window_tail(rank_, li, round, workspace_.x_res_va, workspace_.win_send_va, err)) {
                    return fail_stage(static_cast<int>(li), "compute_window_tail");
                }
                if (!coll.allgather_contiguous(rank_, workspace_.win_send_va, workspace_.win_recv_all_va,
                                               uint64_t(w_tail) * dims_.kv_lora_rank * 2ULL, err)) {
                    return fail_stage(static_cast<int>(li), "ag_win_tail");
                }
                ++stats_.collective_ag_calls;
                add_ms(stats_.kv_seam_ms, t_seam0);
            }

            // 2c. Optional MTP hidden tap capture before attention/FFN on L37..L39 (rank 3 owns trailing window).
            if (round.capture_mtp_taps && dims_.is_mtp_tap_layer(li) && ops.capture_mtp_tap) {
                if (!ops.capture_mtp_tap(rank_, li, round, workspace_.x_res_va, err)) {
                    return fail_stage(static_cast<int>(li), "capture_mtp_tap");
                }
            }

            // 2d. 100% Rank-Local 64-Head Causal Attention (ZERO mixer_allreduce!), followed by persistent
            //     window-ring store from rank 3's gathered tail so TP4 decode/tail resumes bit-identically.
            {
                trace_stage(li, "attn64");
                const auto t_attn0 = Clock::now();
                if (!ops.run_attn_64h_local(rank_, li, slot_id, round, cw, kv,
                                            workspace_.win_recv_all_va, workspace_.x_res_va, err)) {
                    return fail_stage(static_cast<int>(li), "run_attn_64h_local");
                }
                trace_stage(li, "scatter_win");
                if (!ops.scatter_window_ring(rank_, li, slot_id, round, workspace_.win_recv_all_va, kv, err)) {
                    return fail_stage(static_cast<int>(li), "scatter_window_ring");
                }
                add_ms(stats_.attn64_ms, t_attn0);
            }

            // 2e. FFN Prep + Routing + Global MoE AllGather (overlapped with first shared-expert slices!).
            {
                trace_stage(li, "ffn_ag");
                const auto t_ag0 = Clock::now();
                if (!ops.run_ffn_prep_and_route(rank_, li, round, workspace_.x_res_va,
                                                workspace_.local_x_fp8_va, workspace_.local_xs_va,
                                                workspace_.local_topk_id_va, workspace_.local_topk_w_va, err)) {
                    return fail_stage(static_cast<int>(li), "run_ffn_prep_and_route");
                }
                if (!coll.allgather_contiguous(rank_, workspace_.local_x_fp8_va, workspace_.all_x_fp8_va,
                                               uint64_t(tp) * dims_.hidden_size * 1ULL, err) ||
                    !coll.allgather_contiguous(rank_, workspace_.local_xs_va, workspace_.all_xs_va,
                                               uint64_t(tp) * sizeof(float), err) ||
                    !coll.allgather_contiguous(rank_, workspace_.local_topk_id_va, workspace_.all_topk_id_va,
                                               uint64_t(tp) * dims_.top_k * sizeof(int32_t), err) ||
                    !coll.allgather_contiguous(rank_, workspace_.local_topk_w_va, workspace_.all_topk_w_va,
                                               uint64_t(tp) * dims_.top_k * sizeof(float), err)) {
                    return fail_stage(static_cast<int>(li), "ag_moe");
                }
                stats_.collective_ag_calls += 4ULL;
                if (se_ag_split > 0u) {
                    if (!ops.run_shared_expert_slices(rank_, li, round, 0u, se_ag_split, cw,
                                                      workspace_.local_x_fp8_va, workspace_.local_xs_va,
                                                      workspace_.se_out_va, err)) {
                        return fail_stage(static_cast<int>(li), "run_se_0");
                    }
                }
                add_ms(stats_.moe_allgather_ms, t_ag0);
            }

            // 2f. 1x Global EP4 MoE Pass (96 local routed experts ONCE over all 4*Tp global tokens!).
            {
                trace_stage(li, "global_moe");
                const auto t_moe0 = Clock::now();
                if (!ops.run_global_moe_local_experts(rank_, li, round,
                                                      workspace_.all_x_fp8_va, workspace_.all_xs_va,
                                                      workspace_.all_topk_id_va, workspace_.all_topk_w_va,
                                                      workspace_.moe_all_bf16_va, err)) {
                    return fail_stage(static_cast<int>(li), "run_global_moe");
                }
                add_ms(stats_.moe_compute_ms, t_moe0);
            }

            // 2g. Canonical Rank-Order ReduceScatter (4*Tp -> Tp) + Remaining Shared-Expert Slices + Post-FFN HC.
            {
                trace_stage(li, "rs_post");
                const auto t_rs0 = Clock::now();
                if (!coll.reduce_scatter_bf16(rank_, workspace_.moe_all_bf16_va, workspace_.moe_loc_bf16_va,
                                              size_t(tp) * dims_.hidden_size, err)) {
                    return fail_stage(static_cast<int>(li), "reduce_scatter");
                }
                ++stats_.collective_rs_calls;
                if (se_ag_split < n_slices) {
                    if (!ops.run_shared_expert_slices(rank_, li, round, se_ag_split, n_slices, cw,
                                                      workspace_.local_x_fp8_va, workspace_.local_xs_va,
                                                      workspace_.se_out_va, err)) {
                        return fail_stage(static_cast<int>(li), "run_se_1");
                    }
                }
                if (!ops.run_ffn_combine_post(rank_, li, round, workspace_.moe_loc_bf16_va,
                                              workspace_.se_out_va, workspace_.x_res_va, err)) {
                    return fail_stage(static_cast<int>(li), "run_ffn_combine_post");
                }
                add_ms(stats_.moe_reducescatter_ms, t_rs0);
            }
            if (rank_ == 0u) {
                const double el = std::chrono::duration<double, std::milli>(Clock::now() - t_round0).count();
                std::fprintf(stderr, "[PROF_CP4] li=%u el=%.1f ms (seam=%.1f attn=%.1f ag=%.1f moe=%.1f rs=%.1f)\n",
                             li, el, stats_.kv_seam_ms, stats_.attn64_ms, stats_.moe_allgather_ms,
                             stats_.moe_compute_ms, stats_.moe_reducescatter_ms);
                std::fflush(stderr);
            }
        }

        // 3. Final-Token LM Head (broadcast ONLY last prompt token's hidden state from last-token owner -> all 4 ranks!).
        if (round.compute_logits_on_last && ops.run_final_lm_head) {
            const auto t_lm0 = Clock::now();
            const uint64_t tok_bytes = uint64_t(dims_.hc_mult) * dims_.hidden_size * 2ULL;
            const uint64_t src_last  = workspace_.x_res_va + uint64_t(tp - 1u) * tok_bytes;
            if (!coll.broadcast_bytes(rank_, last_owner, src_last, workspace_.last_tok_x_va, tok_bytes, err)) {
                return fail_stage(static_cast<int>(dims_.num_layers), "bcast_last_tok");
            }
            ++stats_.collective_bcast_calls;
            if (!ops.run_final_lm_head(rank_, round, workspace_.last_tok_x_va, err)) {
                return fail_stage(static_cast<int>(dims_.num_layers), "run_final_lm_head");
            }
            add_ms(stats_.lm_head_ms, t_lm0);
        }

        ++stats_.rounds_executed;
        stats_.cp4_tokens_processed += round.round_tokens;
        add_ms(stats_.total_ms, t_round0);
        return true;
    }

    // Minimal top-level integration hook for `banz_dsv41_session.hpp::step_batched(...)`:
    //   - Returns `kFallbackTp4` with zero side effects if ineligible or CP4 bank not ready.
    //   - Otherwise executes optional 1-token odd lead via `run_tp4_subrange`, all CP4 rounds via
    //     `run_prefill_4rank`, and any trailing `< 256` tokens via `run_tp4_subrange`.
    using Tp4SubrangeFn = std::function<bool(uint32_t start_idx, uint32_t count, std::string* err)>;

    Cp4RunStatus try_run(const Cp4TokenRow* rows,
                         size_t n_rows,
                         bool mtp_enabled,
                         uint32_t max_context_positions,
                         const std::vector<Cp4LayerKvTarget>& kv_targets,
                         const Cp4LayerOps& ops,
                         const Cp4CollectiveOps& coll,
                         const Tp4SubrangeFn& run_tp4_subrange,
                         std::string* err = nullptr) {
        if (!is_ready()) return Cp4RunStatus::kFallbackTp4;

        const Cp4SplitPlan plan = plan_cp4_prefill(cfg_, world_, rows, n_rows, mtp_enabled, max_context_positions);
        if (!plan.eligible) return Cp4RunStatus::kFallbackTp4;

        if (plan.leading_tp4_count > 0u) {
            if (!run_tp4_subrange || !run_tp4_subrange(plan.leading_tp4_start_idx, plan.leading_tp4_count, err)) {
                return Cp4RunStatus::kError;
            }
            stats_.tp4_lead_tokens += plan.leading_tp4_count;
        }
        for (const Cp4RoundSpan& round : plan.rounds) {
            if (!run_prefill_4rank(plan.slot_id, rows, round, kv_targets, ops, coll, err)) {
                return Cp4RunStatus::kError;
            }
        }
        if (plan.trailing_tp4_count > 0u) {
            if (!run_tp4_subrange || !run_tp4_subrange(plan.trailing_tp4_start_idx, plan.trailing_tp4_count, err)) {
                return Cp4RunStatus::kError;
            }
            stats_.tp4_tail_tokens += plan.trailing_tp4_count;
        }
        return Cp4RunStatus::kHandled;
    }

private:
    bool          initialized_ = false;
    uint32_t      rank_        = 0u;
    uint32_t      world_       = 0u;
    Cp4MeshSync*  mesh_        = nullptr;
    Cp4ModelDims  dims_{};
    Cp4Config     cfg_{};
    Cp4WeightBank weight_bank_{};
    Cp4Workspace  workspace_{};
    Cp4StepStats  stats_{};
};

// ============================================================================
// 7. Generic RoCEv2 Collective Adapter Template (Zero Header Coupling!)
// ============================================================================
// Binds `Cp4CollectiveOps` directly onto `banz::RoceOrShmCollective` (`rdma_write_striped`) +
// device-side copy/reduce lambdas when instantiated from `banz_dsv41_session.hpp`.

template <typename RoceCollectiveT>
inline Cp4CollectiveOps make_roce_cp4_collectives(
    RoceCollectiveT& roce,
    Cp4MeshSync& mesh,
    std::function<bool(uint32_t rank, uint64_t dst_va, uint64_t src_va, uint64_t bytes, std::string* err)> local_copy_fn,
    std::function<bool(uint32_t rank,
                       const std::array<uint64_t, kCp4WorldSize>& slot_vas,
                       uint64_t dst_va,
                       size_t elems,
                       std::string* err)> canonical_reduce4_bf16_fn,
    double timeout_ms = 5000.0) {
    Cp4CollectiveOps ops{};

    // 6-phase disjoint unidirectional pairing for 4-rank full-mesh RoCE.
    // `rdma_write_striped(src, dst)` polls BOTH `roce_cards_[src]` and `roce_cards_[dst]`
    // and shares per-peer NIC CQs for bidirectional pairs. Scheduling two disjoint
    // unidirectional pairs per phase gives 2x parallel 6-link RoCE bandwidth with ZERO
    // concurrent card/CQ access and ZERO CQE phase/tag stealing across ranks.
    struct Cp4Pair { uint32_t src; uint32_t dst; };
    static constexpr std::array<std::array<Cp4Pair, 2>, 6> kDisjointPhases = {{
        {{ {0u, 1u}, {2u, 3u} }},
        {{ {1u, 0u}, {3u, 2u} }},
        {{ {0u, 2u}, {1u, 3u} }},
        {{ {2u, 0u}, {3u, 1u} }},
        {{ {0u, 3u}, {1u, 2u} }},
        {{ {3u, 0u}, {2u, 1u} }},
    }};

    auto chunked_rdma_write = [&roce, timeout_ms](uint32_t src_rank, uint32_t dst_rank,
                                                  uint64_t src_va, uint64_t dst_va,
                                                  uint64_t bytes, std::string* err) -> bool {
        constexpr uint64_t kMaxWrite = 256ULL * 1024ULL * 1024ULL;
        for (uint64_t off = 0ULL; off < bytes; off += kMaxWrite) {
            const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(kMaxWrite, bytes - off));
            if (!roce.rdma_write_striped(src_rank, dst_rank, src_va + off, dst_va + off,
                                         chunk, /*reduction_cfg=*/0u, timeout_ms, err)) {
                return false;
            }
        }
        return true;
    };

    ops.allgather_to_slots = [&mesh, local_copy_fn, chunked_rdma_write](
                                 uint32_t my_rank,
                                 uint64_t local_src_va,
                                 const std::array<uint64_t, kCp4WorldSize>& dst_vas,
                                 uint64_t bytes_per_rank,
                                 std::string* err) -> bool {
        if (bytes_per_rank == 0ULL) return true;
        // Exchange each rank's destination slot VA for every sender via `mesh` (checked against abort/timeout).
        std::array<std::array<uint64_t, kCp4WorldSize>, kCp4WorldSize> peer_dst{};
        for (uint32_t src = 0u; src < kCp4WorldSize; ++src) {
            if (!mesh.exchange_u64_checked(my_rank, dst_vas[src], peer_dst[src], err)) return false;
        }
        bool ok = true;
        // Local self-copy first (purely local, no RoCE).
        if (peer_dst[my_rank][my_rank] != 0ULL && peer_dst[my_rank][my_rank] != local_src_va && local_copy_fn) {
            ok = local_copy_fn(my_rank, peer_dst[my_rank][my_rank], local_src_va, bytes_per_rank, err);
        }
        if (!mesh.barrier_all_ok(my_rank, ok, err)) return false;
        // 6 disjoint unidirectional RoCE phases (2 non-overlapping pairs in parallel per phase).
        for (const auto& phase : kDisjointPhases) {
            for (const auto& p : phase) {
                if (my_rank == p.src && ok) {
                    const uint64_t remote_va = peer_dst[my_rank][p.dst];
                    if (remote_va != 0ULL) {
                        ok = chunked_rdma_write(my_rank, p.dst, local_src_va, remote_va, bytes_per_rank, err);
                    }
                }
            }
            if (!mesh.barrier_all_ok(my_rank, ok, err)) return false;
        }
        return true;
    };

    ops.allgather_contiguous = [&mesh, local_copy_fn, chunked_rdma_write](
                                   uint32_t my_rank,
                                   uint64_t local_src_va,
                                   uint64_t dst_va,
                                   uint64_t bytes_per_rank,
                                   std::string* err) -> bool {
        if (bytes_per_rank == 0ULL) return true;
        std::array<uint64_t, kCp4WorldSize> all_dst_bases{};
        if (!mesh.exchange_u64_checked(my_rank, dst_va, all_dst_bases, err)) return false;
        bool ok = (all_dst_bases[my_rank] != 0ULL);
        if (!ok && err != nullptr && err->empty()) {
            *err = "cp4 allgather_contiguous: null destination VA";
        }
        const uint64_t slice_off = uint64_t(my_rank) * bytes_per_rank;
        if (ok) {
            const uint64_t self_va = all_dst_bases[my_rank] + slice_off;
            if (self_va != local_src_va && local_copy_fn) {
                ok = local_copy_fn(my_rank, self_va, local_src_va, bytes_per_rank, err);
            }
        }
        if (!mesh.barrier_all_ok(my_rank, ok, err)) return false;
        for (const auto& phase : kDisjointPhases) {
            for (const auto& p : phase) {
                if (my_rank == p.src && ok) {
                    const uint64_t peer_base = all_dst_bases[p.dst];
                    if (peer_base == 0ULL) {
                        ok = false;
                        if (err != nullptr && err->empty()) *err = "cp4 allgather_contiguous: null peer base VA";
                    } else {
                        ok = chunked_rdma_write(my_rank, p.dst, local_src_va, peer_base + slice_off,
                                                bytes_per_rank, err);
                    }
                }
            }
            if (!mesh.barrier_all_ok(my_rank, ok, err)) return false;
        }
        return true;
    };

    ops.reduce_scatter_bf16 = [&roce, &mesh, canonical_reduce4_bf16_fn, timeout_ms](
                                  uint32_t my_rank,
                                  uint64_t local_src_va,
                                  uint64_t local_dst_va,
                                  size_t elems_per_rank,
                                  std::string* err) -> bool {
        if (elems_per_rank == 0u) return true;
        if (roce.rx_slot_bytes() < 2u || local_src_va == 0ULL || local_dst_va == 0ULL) {
            if (err != nullptr && err->empty()) *err = "cp4 reduce_scatter_bf16: invalid rx_slot_bytes or VA";
            mesh.abort();
            return false;
        }
        const size_t rx_cap_elems = roce.rx_slot_bytes() / 2u;
        bool ok = true;
        for (size_t off = 0u; off < elems_per_rank && ok; off += rx_cap_elems) {
            const size_t   chunk_elems = std::min<size_t>(rx_cap_elems, elems_per_rank - off);
            const uint32_t chunk_bytes = static_cast<uint32_t>(chunk_elems * 2u);
            for (const auto& phase : kDisjointPhases) {
                for (const auto& p : phase) {
                    if (my_rank == p.src && ok) {
                        const uint64_t src_va = local_src_va + (uint64_t(p.dst) * elems_per_rank + off) * 2ULL;
                        const uint64_t rx_va  = roce.roce_peer_rx_va(p.dst, my_rank);
                        if (rx_va == 0ULL) {
                            ok = false;
                            if (err != nullptr && err->empty()) *err = "cp4 reduce_scatter_bf16: null peer rx VA";
                        } else {
                            ok = roce.rdma_write_striped(my_rank, p.dst, src_va, rx_va, chunk_bytes, 0u,
                                                         timeout_ms, err);
                        }
                    }
                }
                if (!mesh.barrier_all_ok(my_rank, ok, err)) return false;
            }

            std::array<uint64_t, kCp4WorldSize> slot_vas{};
            for (uint32_t r = 0u; r < kCp4WorldSize; ++r) {
                slot_vas[r] = (r == my_rank)
                                  ? (local_src_va + (uint64_t(my_rank) * elems_per_rank + off) * 2ULL)
                                  : roce.roce_peer_rx_va(my_rank, r);
            }
            ok = canonical_reduce4_bf16_fn(my_rank, slot_vas, local_dst_va + uint64_t(off) * 2ULL, chunk_elems, err);
            if (!mesh.barrier_all_ok(my_rank, ok, err)) return false;
        }
        return true;
    };

    ops.broadcast_bytes = [&roce, &mesh, local_copy_fn, timeout_ms](
                              uint32_t my_rank,
                              uint32_t root_rank,
                              uint64_t src_va,
                              uint64_t dst_va,
                              uint64_t bytes,
                              std::string* err) -> bool {
        if (bytes == 0ULL) return true;
        std::array<uint64_t, kCp4WorldSize> all_dsts{};
        if (!mesh.exchange_u64_checked(my_rank, dst_va, all_dsts, err)) return false;
        bool ok = (root_rank < kCp4WorldSize);
        if (ok && my_rank == root_rank) {
            for (uint32_t dst_rank = 0u; dst_rank < kCp4WorldSize && ok; ++dst_rank) {
                if (all_dsts[dst_rank] == 0ULL) {
                    ok = false;
                    if (err != nullptr && err->empty()) *err = "cp4 broadcast_bytes: null destination VA";
                    break;
                }
                if (dst_rank == my_rank) {
                    if (dst_va != src_va && local_copy_fn) {
                        ok = local_copy_fn(my_rank, dst_va, src_va, bytes, err);
                    }
                } else {
                    constexpr uint64_t kMaxWrite = 256ULL * 1024ULL * 1024ULL;
                    for (uint64_t off = 0ULL; off < bytes && ok; off += kMaxWrite) {
                        const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(kMaxWrite, bytes - off));
                        ok = roce.rdma_write_striped(my_rank, dst_rank, src_va + off, all_dsts[dst_rank] + off,
                                                     chunk, 0u, timeout_ms, err);
                    }
                }
            }
        }
        return mesh.barrier_all_ok(my_rank, ok, err);
    };

    return ops;
}

} // namespace banz::dsv41
