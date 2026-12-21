// SPDX-License-Identifier: Apache-2.0
#pragma once
// Native 1-Layer Unbroken-Chain Direct-SCAL MTP Drafter for DeepSeek V4.1 1214
// (`tools/banz_dsv41_direct_mtp.hpp`).
//
// Controls (opt-in; default OFF so existing serving & parity paths are untouched):
//   - BANZ_DSV41_DIRECT_MTP          : Master opt-in ("0" default, "1" enables direct MTP drafter).
//   - BANZ_DSV41_DIRECT_MTP_MAX_ROWS : Max padded row bucket eligible for direct MTP drafting
//                                      (default 24; clamped to [1 .. 24]).
//
// Supported row buckets: {1, 2, 4, 5, 6, 8, 16, 24} (bounded by BANZ_DSV41_DIRECT_MTP_MAX_ROWS).
//
// Scope: this engine drafts ONE layer autoregressively from a token embedding plus one hidden tap
// (`embed || tap -> eh_proj -> MLA -> shared expert -> lm_head -> argmax`) with identity mHC mixes. That is
// not the DSpark draft graph of `banz/dsv41_mtp_graph.hpp` (3 stages `mtp.0..2`, each a full mHC block with
// learned Sinkhorn mixes and a routed MoE, `main_proj` over the L37..L39 taps, a bidirectional 5-row draft
// block, Markov + confidence heads). `init_multi_bucket` therefore declines any `num_mtp_layers != 1`, and a
// session that loaded the DSpark drafter keeps drafting through its own plan.
//
// Architecture:
//   1. Pre-Compiled 1-Layer Unbroken Micro-Chains per Row Bucket (`DirectMtpEngine`):
//      - `attn_chain` (20 ops: 13 TPC + 7 MME, 0 host breaks, explicit 24-SOB slots):
//          embedding_lookup_bf16 -> enorm || hnorm (strided 2*H concat in SRAM) ->
//          bf16_to_f8_row (M3) -> eh_proj (FP8 MME) -> bf16_to_f8_row (M1) ->
//          hc_fused_fp8 (M1) -> qkv_a (FP8 MME) -> attn_glue (M0) -> q_b (FP8 MME) ->
//          attn_glue (M1) -> mla_qk (BF16 MME) -> dq_pcie_send (M1 SRAM Softmax) ->
//          mla_pv (BF16 MME) -> mla_pv_oq -> o_a (FP8 MME) -> bf16_to_f8_row (M1) ->
//          bf16_to_f8_row (M3) -> o_b (FP8 MME) -> dq_pcie_send (M0 Direct-PCIe/HBM store).
//      - TP4 AllReduce between Attention and FFN:
//          * `rows <= 8`  : Zero-D2H / Zero-H2D Direct-PCIe `DirectPcieFastArHandle` canonical BF16 sum.
//          * `rows >= 16` : 900G `RoceKsobCollective` callback (`DirectMtpRoceArFn`).
//      - `ffn_lm_chain` (9 ops: 6 TPC + 3 MME, 0 host breaks, explicit 24-SOB slots; or split into
//        `ffn_moe_chain` + AR + `lm_head_chain` when `use_routed_moe == true`):
//          hc_fused_fp8 (M2 post-attn residual + FFN norm + FP8) -> shared_up (FP8 MME) ->
//          shared_mid_f8 -> shared_down (FP8 MME) -> dq_pcie_send (M0 + residual add -> draft_out_tap) ->
//          mtp_final_norm -> vocab-sharded lm_head (BF16->FP32 SRAM logits) ->
//          banz_dsv4_argmax_part_f32 (Direct-PCIe host store) -> argmax_finish_i32.
//   2. Multi-Step Autoregressive Draft (`draft_k_steps`, K = 1..5):
//      - Patches `token_ids_va`, `tap_src_va`, `win_kv_va`, `kv_pos_va`, `win_mask_va`, `kv_pos` SRF,
//        `seq_len` SRF, `draft_out_tap_va`, and `draft_out_argmax` / `draft_out_tok_va` in-place inside
//        PCIe-mapped Host-ECB in < 0.3 us/step (zero chain rebuilds, zero StepExecutor overhead).
//      - Lock-free 4-rank host argmax merge over PCIe-mapped shard partials feeds step k's drafted
//        token and hidden tap straight into step k + 1.
//   3. Proven Silicon Invariants Enforced by Construction:
//      - Strictly <= 47 MiB SRAM layout (256B-aligned, zero overlaps across all 8 buckets; ~8.6 MiB at R=24).
//      - MME attention QK and PV strictly BF16 (BANZ_DSV41_MME_ATTN_FP8=0); FP8 MLA templates fail closed.
//      - Fail-closed decline (`return false`, empty `err`) when disabled, unsupported bucket,
//        `world != 4`, missing weight/ELF VA, or unsupported topology.

#include "banz_dsv41_direct_decode.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::dsv41::direct_mtp {

// ============================================================================
// 1. Constants, Env Controls & 1-Layer MTP Dimensions
// ============================================================================

inline constexpr std::string_view kEnvDirectMtp        = "BANZ_DSV41_DIRECT_MTP";
inline constexpr std::string_view kEnvDirectMtpMaxRows = "BANZ_DSV41_DIRECT_MTP_MAX_ROWS";

inline constexpr uint32_t kDirectMtpWorldSize          = 4u;
inline constexpr uint32_t kDirectMtpNumLayers          = 1u;
inline constexpr uint32_t kDirectMtpMinRows            = 1u;
inline constexpr uint32_t kDirectMtpDefaultMaxRows     = 24u;
inline constexpr uint32_t kDirectMtpMaxRowsCap         = 24u;
inline constexpr uint32_t kDirectMtpFastArMaxRows      = 8u;
inline constexpr uint32_t kDirectMtpMaxDraftSteps      = 5u;
inline constexpr uint32_t kDirectMtpArgmaxParts        = 4u;
inline constexpr uint32_t kDirectMtpDefaultTpcCores    = 24u;
inline constexpr uint32_t kDirectMtpAttnChainOps       = 20u; // 13 TPC + 7 MME
inline constexpr uint32_t kDirectMtpAttnTpcOps         = 13u;
inline constexpr uint32_t kDirectMtpAttnMmeOps         = 7u;
inline constexpr uint32_t kDirectMtpFfnLmChainOps      = 9u;  // 6 TPC + 3 MME
inline constexpr uint32_t kDirectMtpFfnLmTpcOps        = 6u;
inline constexpr uint32_t kDirectMtpFfnLmMmeOps        = 3u;
inline constexpr uint32_t kDirectMtpFfnMoeChainOps     = 8u;  // 5 TPC + 3 MME
inline constexpr uint32_t kDirectMtpLmOnlyChainOps     = 5u;  // 4 TPC + 1 MME
inline constexpr uint64_t kDirectMtpSramAlignBytes     = 256ULL;
inline constexpr uint64_t kDirectMtpSramReservedBottom = 256ULL * 1024ULL;
inline constexpr uint64_t kDirectMtpMaxSramBytes       = 47ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDirectMtpG2TotalSramBytes   = 50329600ULL;
inline constexpr uint32_t kDirectMtpInvalidOffset      = 0xFFFFFFFFu;

inline constexpr std::array<uint32_t, 8> kDirectMtpSupportedBuckets = {
    1u, 2u, 4u, 5u, 6u, 8u, 16u, 24u
};

// Real verified Gaudi 2 TPC kernel ELF symbols (matching `kernels/src/` & `tpc_elfs/`).
struct DirectMtpKernelNames {
    static constexpr const char* kEmbeddingLookupBf16 = "embedding_lookup_bf16";
    static constexpr const char* kHcNormQ32Bf16       = "banz_dsv4_hc_norm_q32_bf16";
    static constexpr const char* kHcFusedFp8          = "banz_dsv4_dec_hc_fused_fp8";
    static constexpr const char* kAttnGlueBf16        = "banz_dsv4_dec_attn_glue_bf16";
    static constexpr const char* kDqPcieSendBf16      = "banz_dsv4_dec_dq_pcie_send_bf16";
    static constexpr const char* kSoftmaxSramBf16     = kDqPcieSendBf16; // Mode 1
    static constexpr const char* kMlaPvOqBf16         = "banz_dsv4_dec_mla_pv_oq_bf16";
    static constexpr const char* kBf16ToF8Row         = "banz_dsv4_bf16_to_f8_row";
    static constexpr const char* kSharedMidF8         = "banz_dsv4_shared_mid_f8";
    static constexpr const char* kRouterF32           = "banz_dsv4_router_f32";
    static constexpr const char* kRouteRmwI32         = "banz_dsv4_dec_route_rmw_i32";
    static constexpr const char* kArgmaxPartF32       = "banz_dsv4_argmax_part_f32";
    static constexpr const char* kArgmaxFinishI32     = "argmax_finish_i32";
};

// Opt-in toggle: `BANZ_DSV41_DIRECT_MTP=1` (default OFF = 0).
inline bool direct_mtp_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DIRECT_MTP");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Maximum row bucket handled by direct MTP (`BANZ_DSV41_DIRECT_MTP_MAX_ROWS`, default 24, clamped [1 .. 24]).
inline uint32_t direct_mtp_max_rows() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DIRECT_MTP_MAX_ROWS");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') {
        return kDirectMtpDefaultMaxRows;
    }
    char* endp = nullptr;
    const unsigned long parsed = std::strtoul(v, &endp, 10);
    if (endp == v || *endp != '\0') return kDirectMtpDefaultMaxRows;
    if (parsed < kDirectMtpMinRows) return kDirectMtpMinRows;
    if (parsed > kDirectMtpMaxRowsCap) return kDirectMtpMaxRowsCap;
    return static_cast<uint32_t>(parsed);
}

inline constexpr bool is_direct_mtp_bucket(uint32_t rows,
                                           uint32_t max_rows = kDirectMtpDefaultMaxRows) noexcept {
    if (rows == 0u || rows > max_rows) return false;
    for (uint32_t b : kDirectMtpSupportedBuckets) {
        if (b == rows) return true;
    }
    return false;
}

inline constexpr uint32_t select_direct_mtp_bucket(uint32_t needed_rows,
                                                   uint32_t max_rows = kDirectMtpDefaultMaxRows) noexcept {
    if (needed_rows == 0u || needed_rows > max_rows) return 0u;
    for (uint32_t b : kDirectMtpSupportedBuckets) {
        if (b >= needed_rows && b <= max_rows) return b;
    }
    return 0u;
}

inline constexpr bool direct_mtp_uses_fast_ar(uint32_t rows) noexcept {
    return rows > 0u && rows <= kDirectMtpFastArMaxRows;
}

struct DirectMtpConfig {
    bool     enabled            = false;
    uint32_t max_rows           = kDirectMtpDefaultMaxRows;
    bool     use_routed_moe     = false; // false => 2 unbroken chains (attn + ffn_lm), true => 3 chains w/ routed MoE
    bool     use_host_ecb       = true;  // In-place Host-ECB patching (< 0.3 us/step)
    uint32_t argmax_parts       = kDirectMtpArgmaxParts;
    double   chain_timeout_ms   = 5000.0;
    uint64_t fast_ar_spin_limit = 500000000ULL;

    static DirectMtpConfig from_env() noexcept {
        DirectMtpConfig c{};
        c.enabled  = direct_mtp_on();
        c.max_rows = direct_mtp_max_rows();
        return c;
    }
};

// DeepSeek V4.1 1214 1-layer MTP drafter topology & dimensions (TP4).
struct DirectMtpDims {
    uint32_t num_mtp_layers     = kDirectMtpNumLayers;
    uint32_t world_size         = kDirectMtpWorldSize;
    uint32_t hidden_size        = 5120u;
    uint32_t vocab_size         = 129280u;
    uint32_t hc_mult            = 4u;
    uint32_t num_local_heads    = 16u;
    uint32_t head_dim           = 512u;
    uint32_t q_lora_rank        = 1280u;
    uint32_t kv_lora_rank       = 512u;
    uint32_t qa_kv_dim          = 1792u; // q_lora_rank + kv_lora_rank
    uint32_t qb_dim             = 8192u; // num_local_heads * head_dim
    uint32_t idx_q_dim          = 1024u;
    uint32_t o_local_groups     = 2u;
    uint32_t o_group_in         = 4096u; // 8 heads * 512
    uint32_t o_lora_rank        = 1024u;
    uint32_t wob_in             = 2048u; // o_local_groups * o_lora_rank
    uint32_t shared_inter       = 2304u;
    uint32_t num_routed_experts = 384u;
    uint32_t topk               = 6u;
    uint32_t rope_dim           = 64u;
    uint32_t kv_ring            = 128u;
    uint32_t kv_slots           = 1u;
    uint32_t window_buf_cap     = 256u;
    uint32_t max_rope_seq       = 131072u;
    float    rms_norm_eps       = 1.0e-20f;
    float    hc_rms_eps         = 1.0e-20f;
    float    softmax_scale      = 0.044194173824159216f; // 1 / sqrt(512)
    float    swiglu_limit       = 10.0f;
    float    gate_temp          = 1.0f;
    float    route_scale        = 1.5f;
    float    embed_scale        = 1.0f;

    constexpr uint32_t vocab_local() const noexcept {
        return (world_size == 0u) ? 0u : dd_ceil_div(vocab_size, world_size);
    }

    constexpr bool supported_topology() const noexcept {
        return num_mtp_layers == kDirectMtpNumLayers &&
               world_size == kDirectMtpWorldSize &&
               hidden_size > 0u && (hidden_size % 128u) == 0u && hidden_size <= 8192u &&
               vocab_size > 0u && vocab_local() > 0u &&
               hc_mult > 0u && hc_mult <= 4u &&
               num_local_heads >= 4u && (num_local_heads % 4u) == 0u &&
               head_dim == 512u &&
               q_lora_rank > 0u && kv_lora_rank > 0u &&
               qa_kv_dim == q_lora_rank + kv_lora_rank &&
               qb_dim == num_local_heads * head_dim &&
               o_local_groups == 2u && o_group_in > 0u &&
               wob_in == o_local_groups * o_lora_rank &&
               shared_inter > 0u && (shared_inter % 128u) == 0u &&
               window_buf_cap >= 128u && kv_ring > 0u && kv_slots > 0u;
    }
};

// ============================================================================
// 2. Strictly Validated <= 47 MiB Gaudi 2 SRAM Layout (`DirectMtpSramLayout`)
// ============================================================================
// All buffers are 256B-aligned and strictly non-overlapping across all 8 buckets
// `{1, 2, 4, 5, 6, 8, 16, 24}` (~0.45 MiB at R=1, ~8.55 MiB at R=24 << 47 MiB cap).

struct DirectMtpSramLayout {
    uint64_t base           = 0ULL;
    uint64_t total_bytes    = 0ULL;
    uint32_t rows           = 0u;
    uint32_t hidden_size    = 0u;

    // eh_proj prologue (embed || hidden_tap -> [2*H, R] contiguous, strided writes at +0 and +H*2)
    uint64_t embed_bf16     = 0ULL; // [H, R] BF16
    uint64_t eh_concat_bf16 = 0ULL; // [2*H, R] BF16 (embed at +0, tap at +H*2, stride 2*H)
    uint64_t eh_fp8         = 0ULL; // [2*H, R] FP8_143
    uint64_t eh_scale       = 0ULL; // [R] FP32
    uint64_t eh_raw         = 0ULL; // [H, R] BF16

    // 1-layer MLA attention scratch
    uint64_t x_norm         = 0ULL; // [H, R] BF16
    uint64_t x_fp8          = 0ULL; // [H, R] FP8_143
    uint64_t x_scale        = 0ULL; // [R, 64] FP32
    uint64_t qa_kv_raw      = 0ULL; // [1792, R] BF16
    uint64_t qr_fp8         = 0ULL; // [1280, R] FP8_143
    uint64_t qr_s           = 0ULL; // [R] FP32
    uint64_t q_raw          = 0ULL; // [8192 + 1024, R] BF16
    uint64_t q_all          = 0ULL; // [512, 16*R] BF16
    uint64_t idx_q          = 0ULL; // [1024, R] BF16
    uint64_t comp_lat_bf16  = 0ULL; // [512, R] BF16 (dummy sink for attn_glue M0 T12)
    uint64_t mla_s          = 0ULL; // [256, 16*R] BF16
    uint64_t mla_p          = 0ULL; // [256, 16*R] BF16
    uint64_t mla_pv         = 0ULL; // [512, 16*R] FP32
    uint64_t mla_inv_l      = 0ULL; // [16*R] FP32
    uint64_t o_g_fp8[2]     = {0ULL, 0ULL}; // [4096, 2, R] FP8_143 contiguous
    uint64_t o_row_scale    = 0ULL;         // [align_up_64(R), 2] FP32
    uint64_t woa_raw[2]     = {0ULL, 0ULL}; // [2048, R] BF16 contiguous
    uint64_t wob_fp8        = 0ULL; // [2048, R] FP8_143
    uint64_t wob_s          = 0ULL; // [R] FP32
    uint64_t attn_raw       = 0ULL; // [H, R] BF16

    // 1-layer FFN / Shared-Expert / Router scratch
    uint64_t ffn_x_norm     = 0ULL; // [H, R] BF16
    uint64_t ffn_x_fp8      = 0ULL; // [H, R] FP8_143
    uint64_t ffn_x_scale    = 0ULL; // [R, 64] FP32
    uint64_t router_logits  = 0ULL; // [384, R] FP32
    uint64_t se_gu_raw      = 0ULL; // [2*shared_inter, R] BF16
    uint64_t se_hq          = 0ULL; // [shared_inter, R] FP8_143
    uint64_t se_hs          = 0ULL; // [R] FP32
    uint64_t se_out_raw     = 0ULL; // [H, R] BF16
    uint64_t ffn_out_bf16   = 0ULL; // [H, R] BF16

    // Final norm + vocab-sharded lm_head (FP32 logits directly in SRAM) + argmax scratch
    uint64_t lm_in_bf16     = 0ULL; // [H, R] BF16
    uint64_t logits_f32     = 0ULL; // [vocab_local, R] FP32 (2.96 MiB at R=24)
    uint64_t argmax_maxima  = 0ULL; // [1, parts, R] FP32
    uint64_t argmax_indices = 0ULL; // [1, parts, R] I32
    uint64_t argmax_nan_idx = 0ULL; // [1, parts, R] I32

    std::vector<SramRegion> regions;

    uint64_t eh_embed_slice() const noexcept { return eh_concat_bf16; }
    uint64_t eh_tap_slice() const noexcept {
        return eh_concat_bf16 + static_cast<uint64_t>(hidden_size) * 2ULL;
    }

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t rows,
                      const DirectMtpDims& d,
                      DirectMtpSramLayout& out,
                      uint32_t argmax_parts = kDirectMtpArgmaxParts,
                      std::string* err = nullptr) {
        if (rows == 0u || !d.supported_topology()) {
            if (err != nullptr) *err = "DirectMtpSramLayout invalid rows or topology";
            return false;
        }
        if (sram_total_bytes <= kDirectMtpSramReservedBottom) {
            if (err != nullptr) *err = "DirectMtpSramLayout SRAM window too small for bottom guard";
            return false;
        }
        const uint64_t usable_base = sram_base + kDirectMtpSramReservedBottom;
        const uint64_t budget      = std::min<uint64_t>(
            sram_total_bytes - kDirectMtpSramReservedBottom, kDirectMtpMaxSramBytes);
        SramArenaBuilder ab(usable_base, budget);

        const uint64_t R  = static_cast<uint64_t>(rows);
        const uint64_t H  = static_cast<uint64_t>(d.hidden_size);
        const uint64_t qR = R * static_cast<uint64_t>(d.num_local_heads);
        const uint64_t P  = static_cast<uint64_t>(std::max(1u, argmax_parts));
        const uint64_t Vl = static_cast<uint64_t>(d.vocab_local());

        DirectMtpSramLayout s{};
        s.base           = ab.base();
        s.rows           = rows;
        s.hidden_size    = d.hidden_size;

        s.embed_bf16     = ab.alloc("mtp_embed_bf16", R * H * 2ULL);
        s.eh_concat_bf16 = ab.alloc("mtp_eh_concat_bf16", R * (2ULL * H) * 2ULL);
        s.eh_fp8         = ab.alloc("mtp_eh_fp8", R * (2ULL * H) * 1ULL);
        s.eh_scale       = ab.alloc("mtp_eh_scale", R * 4ULL);
        s.eh_raw         = ab.alloc("mtp_eh_raw", R * H * 2ULL);

        s.x_norm         = ab.alloc("mtp_x_norm", R * H * 2ULL);
        s.x_fp8          = ab.alloc("mtp_x_fp8", R * H * 1ULL);
        s.x_scale        = ab.alloc("mtp_x_scale", R * 64ULL * 4ULL);
        s.qa_kv_raw      = ab.alloc("mtp_qa_kv_raw", R * d.qa_kv_dim * 2ULL);
        s.qr_fp8         = ab.alloc("mtp_qr_fp8", R * d.q_lora_rank * 1ULL);
        s.qr_s           = ab.alloc("mtp_qr_s", R * 4ULL);
        s.q_raw          = ab.alloc("mtp_q_raw", R * (d.qb_dim + d.idx_q_dim) * 2ULL);
        s.q_all          = ab.alloc("mtp_q_all", qR * d.head_dim * 2ULL);
        s.idx_q          = ab.alloc("mtp_idx_q", R * d.idx_q_dim * 2ULL);
        s.comp_lat_bf16  = ab.alloc("mtp_comp_lat_bf16", R * d.kv_lora_rank * 2ULL);
        s.mla_s          = ab.alloc("mtp_mla_s", qR * d.window_buf_cap * 2ULL);
        s.mla_p          = ab.alloc("mtp_mla_p", qR * d.window_buf_cap * 2ULL);
        s.mla_pv         = ab.alloc("mtp_mla_pv", qR * d.head_dim * 4ULL);
        s.mla_inv_l      = ab.alloc("mtp_mla_inv_l", qR * 4ULL);
        s.o_g_fp8[0]     = ab.alloc("mtp_o_g_fp8_all", R * d.o_group_in * d.o_local_groups * 1ULL);
        s.o_g_fp8[1]     = s.o_g_fp8[0] + R * d.o_group_in * 1ULL;
        s.o_row_scale    = ab.alloc("mtp_o_row_scale",
                                    static_cast<uint64_t>(dd_align_up_64(rows)) * d.o_local_groups * 4ULL);
        s.woa_raw[0]     = ab.alloc("mtp_woa_raw_all", R * d.wob_in * 2ULL);
        s.woa_raw[1]     = s.woa_raw[0] + R * d.o_lora_rank * 2ULL;
        s.wob_fp8        = ab.alloc("mtp_wob_fp8", R * d.wob_in * 1ULL);
        s.wob_s          = ab.alloc("mtp_wob_s", R * 4ULL);
        s.attn_raw       = ab.alloc("mtp_attn_raw", R * H * 2ULL);

        s.ffn_x_norm     = ab.alloc("mtp_ffn_x_norm", R * H * 2ULL);
        s.ffn_x_fp8      = ab.alloc("mtp_ffn_x_fp8", R * H * 1ULL);
        s.ffn_x_scale    = ab.alloc("mtp_ffn_x_scale", R * 64ULL * 4ULL);
        s.router_logits  = ab.alloc("mtp_router_logits", R * d.num_routed_experts * 4ULL);
        s.se_gu_raw      = ab.alloc("mtp_se_gu_raw", R * (2ULL * d.shared_inter) * 2ULL);
        s.se_hq          = ab.alloc("mtp_se_hq", R * d.shared_inter * 1ULL);
        s.se_hs          = ab.alloc("mtp_se_hs", R * 4ULL);
        s.se_out_raw     = ab.alloc("mtp_se_out_raw", R * H * 2ULL);
        s.ffn_out_bf16   = ab.alloc("mtp_ffn_out_bf16", R * H * 2ULL);

        s.lm_in_bf16     = ab.alloc("mtp_lm_in_bf16", R * H * 2ULL);
        s.logits_f32     = ab.alloc("mtp_logits_f32", R * Vl * 4ULL);
        s.argmax_maxima  = ab.alloc("mtp_argmax_maxima", R * P * 4ULL);
        s.argmax_indices = ab.alloc("mtp_argmax_indices", R * P * 4ULL);
        s.argmax_nan_idx = ab.alloc("mtp_argmax_nan_idx", R * P * 4ULL);

        if (!ab.validate(err)) return false;
        if (ab.used_bytes() > kDirectMtpMaxSramBytes) {
            if (err != nullptr) *err = "DirectMtpSramLayout exceeded 47 MiB cap";
            return false;
        }
        // Verify strided tap slice inside eh_concat_bf16 stays 256B-aligned for zero cacheline conflict.
        if ((s.eh_tap_slice() & (kDirectMtpSramAlignBytes - 1ULL)) != 0ULL) {
            if (err != nullptr) *err = "DirectMtpSramLayout eh_tap_slice is not 256B-aligned";
            return false;
        }
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        out           = std::move(s);
        return true;
    }
};

// ============================================================================
// 3. Direct-PCIe Multi-Step Token, Position & 4-Rank Argmax Merge Arena
// ============================================================================
// Resides in PCIe-mapped host RAM so neither `token_id`, `kv_pos`, nor vocab-sharded
// argmax partials ever incur a PDMA H2D/D2H copy across autoregressive steps K = 1..5.

struct alignas(256) DirectMtpArgmaxArena {
    static constexpr uint32_t kMaxSteps = kDirectMtpMaxDraftSteps;
    static constexpr uint32_t kMaxRows  = kDirectMtpMaxRowsCap;
    static constexpr uint32_t kMaxParts = kDirectMtpArgmaxParts;
    static constexpr size_t   kPartSlotElems = static_cast<size_t>(kMaxRows) * kMaxParts;

    struct alignas(64) PaddedSeq {
        std::atomic<uint64_t> v{0ULL};
    };

    alignas(64) PaddedSeq ready_seq[kDirectMtpWorldSize];
    alignas(64) PaddedSeq done_seq[kDirectMtpWorldSize];
    alignas(64) std::atomic<bool> aborted{false};

    // Per-rank, per-step PCIe-mapped input token_ids & kv_pos (256B-aligned per slot; zero cross-rank race).
    alignas(256) int32_t token_slots[kDirectMtpWorldSize][kMaxSteps][64];
    alignas(256) int32_t kv_pos_slots[kDirectMtpWorldSize][kMaxSteps][64];

    // Per-rank, per-step vocab-sharded argmax outputs written directly by `banz_dsv4_argmax_part_f32`.
    alignas(256) float   argmax_maxima[kDirectMtpWorldSize][kMaxSteps][kPartSlotElems];
    alignas(256) int32_t argmax_indices[kDirectMtpWorldSize][kMaxSteps][kPartSlotElems];
    alignas(256) int32_t argmax_nan_idx[kDirectMtpWorldSize][kMaxSteps][kPartSlotElems];
    alignas(256) int32_t local_tok[kDirectMtpWorldSize][kMaxSteps][64];

    // Global merged draft tokens written by rank 0 and read by all 4 ranks after done barrier.
    alignas(256) int32_t global_tok[kMaxSteps][64];

    void reset_sync() noexcept {
        for (uint32_t r = 0u; r < kDirectMtpWorldSize; ++r) {
            ready_seq[r].v.store(0ULL, std::memory_order_relaxed);
            done_seq[r].v.store(0ULL, std::memory_order_relaxed);
        }
        aborted.store(false, std::memory_order_relaxed);
    }
};

struct DirectMtpArgmaxHandle {
    uint32_t               rank        = 0u;
    uint32_t               world       = kDirectMtpWorldSize;
    uint32_t               parts       = kDirectMtpArgmaxParts;
    DirectMtpArgmaxArena*  arena       = nullptr;
    uint64_t               arena_dev_va = 0ULL;
    uint64_t               seq         = 0ULL;

    bool valid() const noexcept {
        return arena != nullptr && arena_dev_va != 0ULL &&
               world == kDirectMtpWorldSize && rank < kDirectMtpWorldSize &&
               parts >= 1u && parts <= DirectMtpArgmaxArena::kMaxParts;
    }

    static DirectMtpArgmaxHandle bind(DirectMtpArgmaxArena& arena_ref,
                                      uint32_t rank_id,
                                      uint64_t dev_va,
                                      uint32_t num_parts = kDirectMtpArgmaxParts) noexcept {
        DirectMtpArgmaxHandle h{};
        h.rank         = rank_id;
        h.world        = kDirectMtpWorldSize;
        h.parts        = num_parts;
        h.arena        = &arena_ref;
        h.arena_dev_va = dev_va;
        return h;
    }

    uint64_t offset_va(const void* field_ptr) const noexcept {
        if (!valid() || field_ptr == nullptr) return 0ULL;
        const auto base_u = reinterpret_cast<uintptr_t>(arena);
        const auto ptr_u  = reinterpret_cast<uintptr_t>(field_ptr);
        return arena_dev_va + static_cast<uint64_t>(ptr_u - base_u);
    }

    uint64_t token_slot_va(uint32_t step) const noexcept {
        return (step < DirectMtpArgmaxArena::kMaxSteps) ? offset_va(arena->token_slots[rank][step]) : 0ULL;
    }
    uint64_t kv_pos_slot_va(uint32_t step) const noexcept {
        return (step < DirectMtpArgmaxArena::kMaxSteps) ? offset_va(arena->kv_pos_slots[rank][step]) : 0ULL;
    }
    uint64_t maxima_slot_va(uint32_t step) const noexcept {
        return (step < DirectMtpArgmaxArena::kMaxSteps) ? offset_va(arena->argmax_maxima[rank][step]) : 0ULL;
    }
    uint64_t indices_slot_va(uint32_t step) const noexcept {
        return (step < DirectMtpArgmaxArena::kMaxSteps) ? offset_va(arena->argmax_indices[rank][step]) : 0ULL;
    }
    uint64_t nan_slot_va(uint32_t step) const noexcept {
        return (step < DirectMtpArgmaxArena::kMaxSteps) ? offset_va(arena->argmax_nan_idx[rank][step]) : 0ULL;
    }
    uint64_t local_tok_slot_va(uint32_t step) const noexcept {
        return (step < DirectMtpArgmaxArena::kMaxSteps) ? offset_va(arena->local_tok[rank][step]) : 0ULL;
    }

    // Lock-free 4-rank cross-shard argmax reduction matching `argmax_finish_i32.c` semantics:
    // highest finite logit wins, lowest global vocab id breaks ties, lowest NaN id wins if any NaN.
    bool merge_global_argmax(uint32_t step,
                             uint32_t rows,
                             int32_t* out_tokens,
                             uint64_t spin_limit = 500000000ULL,
                             std::string* err = nullptr) noexcept {
        if (!valid() || step >= DirectMtpArgmaxArena::kMaxSteps ||
            rows == 0u || rows > DirectMtpArgmaxArena::kMaxRows || out_tokens == nullptr) {
            if (err != nullptr) *err = "DirectMtpArgmaxHandle invalid arguments";
            return false;
        }
        const uint64_t s = ++seq;
        arena->ready_seq[rank].v.store(s, std::memory_order_release);
        for (uint32_t r = 0u; r < kDirectMtpWorldSize; ++r) {
            uint64_t spins = 0u;
            while (arena->ready_seq[r].v.load(std::memory_order_acquire) < s) {
                if (arena->aborted.load(std::memory_order_acquire) || ++spins > spin_limit) {
                    arena->aborted.store(true, std::memory_order_release);
                    if (err != nullptr) *err = "DirectMtpArgmax ready barrier timed out or aborted";
                    return false;
                }
                direct_cpu_relax();
            }
        }
        if (rank == 0u) {
            for (uint32_t row = 0u; row < rows; ++row) {
                float   best_val  = -std::numeric_limits<float>::infinity();
                int32_t best_id   = std::numeric_limits<int32_t>::max();
                int32_t first_nan = std::numeric_limits<int32_t>::max();
                for (uint32_t r = 0u; r < kDirectMtpWorldSize; ++r) {
                    const float*   mx = arena->argmax_maxima[r][step];
                    const int32_t* ix = arena->argmax_indices[r][step];
                    const int32_t* nn = arena->argmax_nan_idx[r][step];
                    for (uint32_t p = 0u; p < parts; ++p) {
                        const size_t  idx = static_cast<size_t>(row) * parts + p;
                        const float   val = mx[idx];
                        const int32_t cid = ix[idx];
                        const int32_t nid = nn[idx];
                        if (val > best_val || (val == best_val && cid < best_id)) {
                            best_val = val;
                            best_id  = cid;
                        }
                        if (nid < first_nan) first_nan = nid;
                    }
                }
                arena->global_tok[step][row] =
                    (first_nan == std::numeric_limits<int32_t>::max()) ? best_id : first_nan;
            }
        }
        arena->done_seq[rank].v.store(s, std::memory_order_release);
        for (uint32_t r = 0u; r < kDirectMtpWorldSize; ++r) {
            uint64_t spins = 0u;
            while (arena->done_seq[r].v.load(std::memory_order_acquire) < s) {
                if (arena->aborted.load(std::memory_order_acquire) || ++spins > spin_limit) {
                    arena->aborted.store(true, std::memory_order_release);
                    if (err != nullptr) *err = "DirectMtpArgmax done barrier timed out or aborted";
                    return false;
                }
                direct_cpu_relax();
            }
        }
        std::memcpy(out_tokens, arena->global_tok[step], static_cast<size_t>(rows) * sizeof(int32_t));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return true;
    }
};

// ============================================================================
// 4. Dedicated MTP Host-ECB VA & SRF Binary Patcher (< 0.3 us/step)
// ============================================================================

enum class MtpEcbPatchTag : uint16_t {
    kNone            = 0u,
    kTokenIdsAddr    = 1u,  // embedding_lookup_bf16 T1 (token_ids [R])
    kTapSrcAddr      = 2u,  // hnorm T0 (backbone hidden tap or previous draft_out_tap)
    kWinKvAddr       = 3u,  // attn_glue M0 T7 + mla_qk/mla_pv MME B (preserves delta_b!)
    kKvPosAddr       = 4u,  // attn_glue M0 T8/T9 + mla_pv_oq T4 (kv_pos [R])
    kWinMaskAddr     = 5u,  // dq_pcie_send M1 T2 (causal window mask for seq_len)
    kDraftOutTapAddr = 6u,  // ffn_lm dq_pcie_send M0 T4 + mtp_final_norm T0 (draft_out_slot tap)
    kDraftOutMaxAddr = 7u,  // argmax_part T1 + argmax_finish T0 (PCIe maxima slot)
    kDraftOutIdxAddr = 8u,  // argmax_part T2 + argmax_finish T1 (PCIe indices slot)
    kDraftOutNanAddr = 9u,  // argmax_part T3 + argmax_finish T2 (PCIe nan_idx slot)
    kDraftOutTokAddr = 10u, // argmax_finish T3 (PCIe local_tok slot)
    kKvPosSrf        = 11u, // attn_chain dq_pcie_send M0 SRF4 (step kv_pos tag)
    kSeqLenSrf       = 12u, // ffn_lm_chain dq_pcie_send M0 SRF4 (step seq_len tag)
    kTokenIdSrf      = 13u, // optional scalar token_id SRF tag
    kDraftOutSlotSrf = 14u, // optional scalar draft_out_slot SRF tag
    kCount           = 15u,
};

inline constexpr uint64_t kMtpEcbSentinelVaBase   = 0x0000D57A00000000ULL;
inline constexpr uint64_t kMtpEcbSentinelVaStride = 0x0000000010000000ULL; // 256 MiB spacing
inline constexpr uint64_t kMtpEcbSentinelMaxDelta = 0x0000000004000000ULL; // 64 MiB MME addend window
inline constexpr uint32_t kMtpEcbSentinelSrfBase  = 0x5E720000u;

inline constexpr uint64_t make_mtp_sentinel_va(MtpEcbPatchTag tag) noexcept {
    return kMtpEcbSentinelVaBase + static_cast<uint64_t>(tag) * kMtpEcbSentinelVaStride;
}

inline constexpr uint32_t make_mtp_sentinel_srf(MtpEcbPatchTag tag) noexcept {
    return kMtpEcbSentinelSrfBase + static_cast<uint32_t>(tag);
}

struct MtpEcbPatchSite {
    MtpEcbPatchTag tag       = MtpEcbPatchTag::kNone;
    uint32_t       offset_lo = kDirectMtpInvalidOffset;
    uint32_t       offset_hi = kDirectMtpInvalidOffset;
    int64_t        addend    = 0LL; // Preserves MME per-engine delta_a/b/c
    bool           is_srf    = false;
};

struct MtpEcbPatchValues {
    static constexpr size_t kN = static_cast<size_t>(MtpEcbPatchTag::kCount);
    std::array<uint64_t, kN> va{};
    std::array<uint32_t, kN> srf{};
    std::array<bool, kN>     has{};

    void set_va(MtpEcbPatchTag tag, uint64_t v) noexcept {
        const size_t idx = static_cast<size_t>(tag);
        if (idx < kN) {
            va[idx]  = v;
            has[idx] = true;
        }
    }
    void set_srf(MtpEcbPatchTag tag, uint32_t v) noexcept {
        const size_t idx = static_cast<size_t>(tag);
        if (idx < kN) {
            srf[idx] = v;
            has[idx] = true;
        }
    }
};

struct MtpEcbPatchTable {
    std::vector<MtpEcbPatchSite> tpc_sites;
    std::vector<MtpEcbPatchSite> mme_sites;

    size_t total_sites() const noexcept { return tpc_sites.size() + mme_sites.size(); }

    static bool apply_to_image(uint8_t* img,
                               size_t img_bytes,
                               const std::vector<MtpEcbPatchSite>& sites,
                               const MtpEcbPatchValues& vals,
                               size_t* patched_count = nullptr) noexcept {
        size_t cnt = 0u;
        for (const MtpEcbPatchSite& site : sites) {
            const size_t tidx = static_cast<size_t>(site.tag);
            if (tidx >= MtpEcbPatchValues::kN || !vals.has[tidx]) continue;
            if (site.is_srf) {
                if (site.offset_lo == kDirectMtpInvalidOffset ||
                    static_cast<size_t>(site.offset_lo) + 4u > img_bytes) {
                    return false;
                }
                const uint32_t w = vals.srf[tidx];
                std::memcpy(img + site.offset_lo, &w, sizeof(w));
                ++cnt;
            } else {
                if (site.offset_lo == kDirectMtpInvalidOffset ||
                    site.offset_hi == kDirectMtpInvalidOffset ||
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
               const MtpEcbPatchValues& vals,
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

namespace detail_mtp_ecb {

inline bool match_va_sentinel(uint64_t observed, MtpEcbPatchTag& out_tag, int64_t& out_addend) noexcept {
    for (uint16_t t = 1u; t < static_cast<uint16_t>(MtpEcbPatchTag::kCount); ++t) {
        const auto     tag  = static_cast<MtpEcbPatchTag>(t);
        const uint64_t sent = make_mtp_sentinel_va(tag);
        const int64_t  diff = static_cast<int64_t>(observed) - static_cast<int64_t>(sent);
        if (diff >= -static_cast<int64_t>(kMtpEcbSentinelMaxDelta) &&
            diff <= static_cast<int64_t>(kMtpEcbSentinelMaxDelta)) {
            out_tag    = tag;
            out_addend = diff;
            return true;
        }
    }
    return false;
}

inline bool match_srf_sentinel(uint32_t observed, MtpEcbPatchTag& out_tag) noexcept {
    for (uint16_t t = 1u; t < static_cast<uint16_t>(MtpEcbPatchTag::kCount); ++t) {
        const auto tag = static_cast<MtpEcbPatchTag>(t);
        if (observed == make_mtp_sentinel_srf(tag)) {
            out_tag = tag;
            return true;
        }
    }
    return false;
}

inline bool scan_qman_payload_block(const uint8_t* img,
                                    size_t img_size,
                                    uint32_t base_off,
                                    uint32_t payload_bytes,
                                    bool is_mme,
                                    std::vector<MtpEcbPatchSite>& out_sites,
                                    std::string* err = nullptr) {
    if (static_cast<size_t>(base_off) + static_cast<size_t>(payload_bytes) > img_size) {
        if (err != nullptr) *err = "MTP QMAN payload block extends beyond ECB image";
        return false;
    }
    uint16_t pending_lo_reg = 0u;
    uint32_t pending_lo_off = kDirectMtpInvalidOffset;
    uint32_t pending_lo_val = 0u;

    uint32_t pos = 0u;
    while (pos + 8u <= payload_bytes) {
        const uint32_t abs_pos = base_off + pos;
        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        std::memcpy(&w0, img + abs_pos, 4u);
        std::memcpy(&w1, img + abs_pos + 4u, 4u);
        const uint32_t opcode = (w1 >> 24u) & 0x1Fu;

        if (opcode == ::ge::kQmanWreg32) {
            const uint16_t reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            if (!is_mme && detail_ecb::is_tpc_srf_reg(reg)) {
                MtpEcbPatchTag tag = MtpEcbPatchTag::kNone;
                if (match_srf_sentinel(w0, tag)) {
                    out_sites.push_back(MtpEcbPatchSite{tag, abs_pos, kDirectMtpInvalidOffset, 0LL, true});
                }
            } else if ((!is_mme && detail_ecb::is_tpc_tensor_lo_reg(reg)) ||
                       (is_mme && detail_ecb::is_mme_base_lo_reg(reg))) {
                pending_lo_reg = reg;
                pending_lo_off = abs_pos;
                pending_lo_val = w0;
            } else if (pending_lo_off != kDirectMtpInvalidOffset &&
                       reg == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                const uint64_t va = static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(w0) << 32u);
                MtpEcbPatchTag tag = MtpEcbPatchTag::kNone;
                int64_t addend     = 0LL;
                if (match_va_sentinel(va, tag, addend)) {
                    out_sites.push_back(MtpEcbPatchSite{tag, pending_lo_off, abs_pos, addend, false});
                }
                pending_lo_off = kDirectMtpInvalidOffset;
            } else {
                pending_lo_off = kDirectMtpInvalidOffset;
            }
            pos += 8u;
        } else if (opcode == ::ge::kQmanWregBulk) {
            const uint32_t size64    = w0 & 0xFFFFu;
            const uint16_t start_reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            const uint32_t pkt_bytes = 8u + size64 * 8u;
            if (pos + pkt_bytes > payload_bytes) {
                if (err != nullptr) *err = "MTP WREG_BULK packet overflows QMAN payload block";
                return false;
            }
            const uint32_t data_abs = abs_pos + 8u;
            const uint32_t num_dw   = size64 * 2u;

            if (pending_lo_off != kDirectMtpInvalidOffset && num_dw >= 1u &&
                start_reg == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                uint32_t hi = 0u;
                std::memcpy(&hi, img + data_abs, 4u);
                const uint64_t va = static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(hi) << 32u);
                MtpEcbPatchTag tag = MtpEcbPatchTag::kNone;
                int64_t addend     = 0LL;
                if (match_va_sentinel(va, tag, addend)) {
                    out_sites.push_back(MtpEcbPatchSite{tag, pending_lo_off, data_abs, addend, false});
                }
            }
            pending_lo_off = kDirectMtpInvalidOffset;

            for (uint32_t d = 0u; d < num_dw; ++d) {
                const uint16_t reg = static_cast<uint16_t>(start_reg + d * 4u);
                const uint32_t off = data_abs + d * 4u;
                if (!is_mme && detail_ecb::is_tpc_srf_reg(reg)) {
                    uint32_t sval = 0u;
                    std::memcpy(&sval, img + off, 4u);
                    MtpEcbPatchTag tag = MtpEcbPatchTag::kNone;
                    if (match_srf_sentinel(sval, tag)) {
                        out_sites.push_back(MtpEcbPatchSite{tag, off, kDirectMtpInvalidOffset, 0LL, true});
                    }
                } else if (d + 1u < num_dw &&
                           ((!is_mme && detail_ecb::is_tpc_tensor_lo_reg(reg)) ||
                            (is_mme && detail_ecb::is_mme_base_lo_reg(reg)))) {
                    uint32_t lo = 0u;
                    uint32_t hi = 0u;
                    std::memcpy(&lo, img + off, 4u);
                    std::memcpy(&hi, img + off + 4u, 4u);
                    const uint64_t va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
                    MtpEcbPatchTag tag = MtpEcbPatchTag::kNone;
                    int64_t addend     = 0LL;
                    if (match_va_sentinel(va, tag, addend)) {
                        out_sites.push_back(MtpEcbPatchSite{tag, off, off + 4u, addend, false});
                    }
                }
            }
            pos += pkt_bytes;
        } else if (opcode == ::ge::kQmanMsgLong) {
            pending_lo_off = kDirectMtpInvalidOffset;
            if (pos + 16u > payload_bytes) break;
            pos += 16u;
        } else if (opcode == ::ge::kQmanMsgShort || opcode == ::ge::kQmanFence || opcode == ::ge::kQmanNop) {
            pending_lo_off = kDirectMtpInvalidOffset;
            pos += 8u;
        } else {
            break;
        }
    }
    return true;
}

inline bool scan_mtp_ecb_image_for_patches(const std::vector<uint8_t>& img,
                                           uint16_t stat_chunks,
                                           uint16_t eng_off_chunks,
                                           uint32_t num_engines,
                                           bool single_static,
                                           bool is_mme,
                                           std::vector<MtpEcbPatchSite>& out_sites,
                                           std::string* err = nullptr) {
    out_sites.clear();
    if (img.empty()) return true;
    const uint32_t stat_base = static_cast<uint32_t>(stat_chunks) * ::ge::kEcbChunkBytes;
    if (stat_base >= img.size()) {
        if (err != nullptr) *err = "MTP Static ECB base exceeds image size";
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
            if (err != nullptr) *err = "Malformed EngCmdListSize header in MTP Static ECB";
            return false;
        }

        uint32_t p = list_off + 4u;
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

} // namespace detail_mtp_ecb

struct PatchedMtpHostEcbChain {
    std::vector<uint8_t> tpc_cpu_copy;
    std::vector<uint8_t> mme_cpu_copy;
    uint8_t*             tpc_host_ptr = nullptr;
    uint8_t*             mme_host_ptr = nullptr;
    ::ge::PreparedChain  prepared{};
    MtpEcbPatchTable     patches{};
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
    size_t tpc_bytes() const noexcept { return prepared.tpc_image_bytes; }
    size_t mme_bytes() const noexcept { return prepared.mme_image_bytes; }

    bool patch(const MtpEcbPatchValues& vals, size_t* patched_count = nullptr) noexcept {
        if (!valid) return false;
        return patches.apply(tpc_mutable_ptr(), tpc_bytes(), mme_mutable_ptr(), mme_bytes(), vals, patched_count);
    }
};

// ============================================================================
// 5. Runtime Bindings: Kernels, MME Templates, 1-Layer Weights & Workspace
// ============================================================================

struct DirectMtpKernelBank {
    DirectDecodeKernelEntry embedding_lookup_bf16{};
    DirectDecodeKernelEntry hc_norm_q32_bf16{};
    DirectDecodeKernelEntry hc_fused_fp8{};
    DirectDecodeKernelEntry attn_glue_bf16{};
    DirectDecodeKernelEntry dq_pcie_send_bf16{};
    DirectDecodeKernelEntry mla_pv_oq_bf16{};
    DirectDecodeKernelEntry bf16_to_f8_row{};
    DirectDecodeKernelEntry shared_mid_f8{};
    DirectDecodeKernelEntry argmax_part_f32{};
    DirectDecodeKernelEntry argmax_finish_i32{};
    // Optional routed-MoE kernels (required only when DirectMtpConfig::use_routed_moe == true)
    DirectDecodeKernelEntry router_f32{};
    DirectDecodeKernelEntry route_rmw_i32{};

    bool core_complete(bool need_routed_moe = false) const noexcept {
        const bool base_ok =
            embedding_lookup_bf16.valid() &&
            hc_norm_q32_bf16.valid() &&
            hc_fused_fp8.valid() &&
            attn_glue_bf16.valid() &&
            dq_pcie_send_bf16.valid() &&
            mla_pv_oq_bf16.valid() &&
            bf16_to_f8_row.valid() &&
            shared_mid_f8.valid() &&
            argmax_part_f32.valid() &&
            argmax_finish_i32.valid();
        if (!base_ok) return false;
        if (need_routed_moe) {
            return router_f32.valid() && route_rmw_i32.valid();
        }
        return true;
    }
};

struct DirectMtpMmeBank {
    ::ge::MmeDescriptorTemplate eh_proj{};          // [R, 2*H] x [H, 2*H]^T FP8_143
    ::ge::MmeDescriptorTemplate qkv_a{};            // [R, H] x [1792, H]^T FP8_143
    ::ge::MmeDescriptorTemplate q_b{};              // [R, 1280] x [8192, 1280]^T FP8_143
    ::ge::MmeDescriptorTemplate mla_qk_w256_bf16{}; // [16*R, 512] x [256, 512]^T STRICTLY BF16
    ::ge::MmeDescriptorTemplate mla_pv_w256_bf16{}; // [16*R, 256] x [512, 256]^T STRICTLY BF16
    ::ge::MmeDescriptorTemplate o_a{};              // [R, 4096] x [1024, 4096]^T FP8_143
    ::ge::MmeDescriptorTemplate o_b{};              // [R, 2048] x [H, 2048]^T FP8_143
    ::ge::MmeDescriptorTemplate shared_up{};        // [R, H] x [4608, H]^T FP8_143
    ::ge::MmeDescriptorTemplate shared_down{};      // [R, 2304] x [H, 2304]^T FP8_143
    ::ge::MmeDescriptorTemplate lm_head_bf16{};     // [R, H] x [vocab_local, H]^T BF16 -> FP32
    // Optional router MME for routed-MoE mode
    ::ge::MmeDescriptorTemplate router_bf16{};      // [R, H] x [384, H]^T BF16

    static bool tmpl_ready(const ::ge::MmeDescriptorTemplate& t) noexcept {
        return t.key.m > 0u && t.key.k > 0u && t.key.n > 0u;
    }

    // Proven silicon invariant: MME attention QK and PV MUST be BF16 (BANZ_DSV41_MME_ATTN_FP8=0).
    bool mla_bf16_invariant_ok() const noexcept {
        return tmpl_ready(mla_qk_w256_bf16) &&
               tmpl_ready(mla_pv_w256_bf16) &&
               mla_qk_w256_bf16.key.dtype == ::ge::MmeDType::BF16 &&
               mla_pv_w256_bf16.key.dtype == ::ge::MmeDType::BF16;
    }

    bool ready(bool need_routed_moe = false) const noexcept {
        const bool ok =
            tmpl_ready(eh_proj) &&
            tmpl_ready(qkv_a) &&
            tmpl_ready(q_b) &&
            mla_bf16_invariant_ok() &&
            tmpl_ready(o_a) &&
            tmpl_ready(o_b) &&
            tmpl_ready(shared_up) &&
            tmpl_ready(shared_down) &&
            tmpl_ready(lm_head_bf16) &&
            lm_head_bf16.key.dtype == ::ge::MmeDType::BF16 &&
            lm_head_bf16.key.out_dtype == ::ge::MmeDType::FP32;
        if (!ok) return false;
        if (need_routed_moe) return tmpl_ready(router_bf16);
        return true;
    }
};

struct DirectMtpLayerWeights {
    // Prologue: embed + eh_proj
    uint64_t embed_table_va   = 0ULL; // BF16 [H, V]
    uint64_t enorm_va         = 0ULL; // BF16 [H]
    uint64_t hnorm_va         = 0ULL; // BF16 [H]
    uint64_t eh_proj_w_va     = 0ULL; // FP8_143 [H, 2*H]
    uint64_t eh_proj_s_va     = 0ULL; // FP32 [H]

    // 1-layer MLA attention
    uint64_t attn_norm_va     = 0ULL; // BF16 [H]
    uint64_t q_norm_va        = 0ULL; // BF16 [1280]
    uint64_t kv_norm_va       = 0ULL; // BF16 [512]
    uint64_t attn_sink_va     = 0ULL; // FP32 [16]
    uint64_t qkv_a_w_va       = 0ULL; // FP8_143 [1792, H]
    uint64_t qkv_a_s_va       = 0ULL; // FP32 [1792]
    uint64_t q_b_w_va         = 0ULL; // FP8_143 [8192, 1280]
    uint64_t q_b_s_va         = 0ULL; // FP32 [8192]
    uint64_t o_a_w_va         = 0ULL; // FP8_143 [1024, 4096]
    uint64_t o_a_s_va         = 0ULL; // FP32 [2048]
    uint64_t o_b_w_va         = 0ULL; // FP8_143 [H, 2048]
    uint64_t o_b_s_va         = 0ULL; // FP32 [H]

    // 1-layer FFN / Shared expert (+ optional router)
    uint64_t ffn_norm_va      = 0ULL; // BF16 [H]
    uint64_t shared_up_w_va   = 0ULL; // FP8_143 [4608, H]
    uint64_t shared_up_s_va   = 0ULL; // FP32 [4608]
    uint64_t shared_down_w_va = 0ULL; // FP8_143 [H, 2304]
    uint64_t shared_down_s_va = 0ULL; // FP32 [H]
    uint64_t gate_weight_va   = 0ULL; // Optional BF16 [384, H]
    uint64_t gate_bias_va     = 0ULL; // Optional FP32 [384]

    // Epilogue: final RMSNorm + vocab-sharded lm_head
    uint64_t final_norm_va    = 0ULL; // BF16 [H]
    uint64_t lm_head_w_va     = 0ULL; // BF16 [vocab_local, H]

    // KV ring metadata
    uint32_t kv_ring             = 128u;
    uint32_t kv_slots            = 1u;
    uint32_t kv_slot_elem_stride = 0u;

    bool valid(bool need_routed_moe = false) const noexcept {
        const bool base_ok =
            embed_table_va != 0ULL && enorm_va != 0ULL && hnorm_va != 0ULL &&
            eh_proj_w_va != 0ULL && eh_proj_s_va != 0ULL &&
            attn_norm_va != 0ULL && q_norm_va != 0ULL && kv_norm_va != 0ULL && attn_sink_va != 0ULL &&
            qkv_a_w_va != 0ULL && qkv_a_s_va != 0ULL &&
            q_b_w_va != 0ULL && q_b_s_va != 0ULL &&
            o_a_w_va != 0ULL && o_a_s_va != 0ULL &&
            o_b_w_va != 0ULL && o_b_s_va != 0ULL &&
            ffn_norm_va != 0ULL &&
            shared_up_w_va != 0ULL && shared_up_s_va != 0ULL &&
            shared_down_w_va != 0ULL && shared_down_s_va != 0ULL &&
            final_norm_va != 0ULL && lm_head_w_va != 0ULL;
        if (!base_ok) return false;
        if (need_routed_moe) {
            return gate_weight_va != 0ULL && gate_bias_va != 0ULL;
        }
        return true;
    }
};

struct DirectMtpWorkspaceVas {
    uint64_t x_res_va          = 0ULL; // [H, 4, R_max] BF16 (copy 0 holds active MTP residual)
    uint64_t pre_mix_va        = 0ULL; // [R_max, 4] FP32 (identity copy 0 = 1.0f)
    uint64_t one_post_va       = 0ULL; // [R_max, 4] FP32 (1.0f broadcast post scale)
    uint64_t id_comb_va        = 0ULL; // [R_max, 16] FP32 (identity 4x4)
    uint64_t hc_ms_va          = 0ULL; // [R_max] FP32 scratch
    uint64_t row_slots_va      = 0ULL; // [R_max] I32 chat slot indices
    uint64_t rope_base_tab_va  = 0ULL; // [128, max_rope_seq] FP32 RoPE cos/sin table
    uint64_t win_mask_base_va  = 0ULL; // Pre-built causal window masks indexed by seq_len
    uint64_t win_mask_stride   = 0ULL; // Byte stride between consecutive seq_len masks (0 => single mask)
    uint64_t sig_scratch_va    = 0ULL; // [1] I32 optional PCIe/HBM step signature target
    uint64_t comm_tx_hbm_va    = 0ULL; // [R_max, H] BF16 RoCEv2 send buffer (rows >= 16)
    uint64_t comm_rx_hbm_va    = 0ULL; // [R_max, H] BF16 RoCEv2 recv buffer (rows >= 16)
    // Multi-step draft hidden-tap ring (slot k holds step k's FFN output -> step k+1's tap_src_va).
    std::array<uint64_t, kDirectMtpMaxDraftSteps> draft_tap_slots_va{};
    // Optional routed-MoE scratch buffers
    uint64_t topk_idx_va       = 0ULL;
    uint64_t topk_w_va         = 0ULL;
    uint64_t rmw_meta_va       = 0ULL;
    uint64_t rmw_w_va          = 0ULL;
    uint64_t dev_route_meta_va = 0ULL;
    uint64_t host_n_used_va    = 0ULL;

    bool valid(bool need_routed_moe = false) const noexcept {
        const bool base_ok =
            x_res_va != 0ULL && pre_mix_va != 0ULL && one_post_va != 0ULL &&
            id_comb_va != 0ULL && hc_ms_va != 0ULL && row_slots_va != 0ULL &&
            rope_base_tab_va != 0ULL && win_mask_base_va != 0ULL && sig_scratch_va != 0ULL;
        if (!base_ok) return false;
        for (uint64_t va : draft_tap_slots_va) {
            if (va == 0ULL) return false;
        }
        if (need_routed_moe) {
            return topk_idx_va != 0ULL && topk_w_va != 0ULL &&
                   rmw_meta_va != 0ULL && rmw_w_va != 0ULL &&
                   dev_route_meta_va != 0ULL && host_n_used_va != 0ULL;
        }
        return true;
    }

    uint64_t mask_va_for_seq_len(uint32_t seq_len) const noexcept {
        if (win_mask_stride == 0ULL || seq_len == 0u) return win_mask_base_va;
        const uint32_t idx = std::min<uint32_t>(seq_len, 256u) - 1u;
        return win_mask_base_va + static_cast<uint64_t>(idx) * win_mask_stride;
    }
};

using DirectMtpRoceArFn = std::function<bool(uint64_t tx_va, uint64_t rx_va, size_t bytes, std::string* err)>;

struct DirectMtpDraftRequest {
    uint32_t             rows                 = 0u; // Active bucket in {1, 2, 4, 5, 6, 8, 16, 24}
    uint32_t             num_steps            = 1u; // Autoregressive draft depth K in [1 .. 5]
    uint32_t             initial_seq_len      = 1u; // Context length at step 0 (advances +1/step)
    uint64_t             initial_tap_va       = 0ULL; // Backbone hidden tap VA for step 0
    uint64_t             win_kv_va            = 0ULL; // Active chat slot MTP window KV ring VA
    std::vector<int32_t> initial_tokens;            // [rows] anchor token IDs for step 0
    std::vector<int32_t> initial_kv_pos;            // [rows] KV positions for step 0 (advance +1/step)
    bool                 unsupported_topology = false; // e.g. tree branching / engram active -> fail closed
};

struct DirectMtpDraftResult {
    uint32_t                                        steps_executed     = 0u;
    uint32_t                                        host_breaks        = 0u; // Strictly 0 inside chains
    uint32_t                                        chains_launched    = 0u;
    uint32_t                                        tpc_ops_executed   = 0u;
    uint32_t                                        mme_ops_executed   = 0u;
    uint32_t                                        fast_ar_calls      = 0u;
    uint32_t                                        roce_ar_calls      = 0u;
    size_t                                          patch_sites_total  = 0u;
    double                                          patch_us_total     = 0.0;
    double                                          patch_us_per_step  = 0.0;
    std::array<std::vector<int32_t>, kDirectMtpMaxDraftSteps> draft_tokens{};
    std::array<uint64_t, kDirectMtpMaxDraftSteps>             draft_tap_vas{};
};

// ============================================================================
// 6. Unbroken 1-Layer Direct-SCAL Chain Builders (Explicit 24-SOB Slots)
// ============================================================================

namespace detail_mtp_dag {

// Builds ONE unbroken Attention micro-chain (`attn_chain`, 20 ops: 13 TPC + 7 MME, 0 host breaks).
// Covers: embed + enorm || hnorm (strided 2*H SRAM concat) -> eh_proj -> 1-layer MLA attention
// (strictly BF16 QK & PV) -> Direct-PCIe Fast-AR send (rows <= 8) or HBM send (rows >= 16).
inline std::vector<::ge::ChainOpSpec> build_mtp_attn_chain_ops(uint32_t rows,
                                                               const DirectMtpDims& d,
                                                               const DirectMtpSramLayout& S,
                                                               const DirectMtpKernelBank& kb,
                                                               const DirectMtpMmeBank& mb,
                                                               const DirectMtpLayerWeights& w,
                                                               const DirectMtpWorkspaceVas& ws,
                                                               uint64_t comm_tx_va) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(kDirectMtpAttnChainOps);

    const uint32_t q_rows      = rows * d.num_local_heads;
    const uint32_t kv_ring     = (w.kv_ring > 0u) ? w.kv_ring : d.kv_ring;
    const uint32_t kv_slots    = std::max(1u, w.kv_slots);
    const uint32_t rs_stride   = dd_align_up_64(rows);

    const uint64_t tok_sent    = make_mtp_sentinel_va(MtpEcbPatchTag::kTokenIdsAddr);
    const uint64_t tap_sent    = make_mtp_sentinel_va(MtpEcbPatchTag::kTapSrcAddr);
    const uint64_t win_kv_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kWinKvAddr);
    const uint64_t kv_pos_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kKvPosAddr);
    const uint64_t mask_sent   = make_mtp_sentinel_va(MtpEcbPatchTag::kWinMaskAddr);
    const uint32_t pos_srf     = make_mtp_sentinel_srf(MtpEcbPatchTag::kKvPosSrf);

    // Explicit 24-SOB slot plan: TPC 0..11 (< 16), MME 0..6 (< 8).
    constexpr int32_t kT0_Embed    = 0;
    constexpr int32_t kT1_Enorm    = 1;
    constexpr int32_t kT2_Hnorm    = 2;
    constexpr int32_t kT3_EhQuant  = 3;
    constexpr int32_t kT4_EhResc   = 4;
    constexpr int32_t kT5_AttnNorm = 5;
    constexpr int32_t kT6_GlueM0   = 6;
    constexpr int32_t kT7_GlueM1   = 7;
    constexpr int32_t kT8_Softmax  = 8;
    constexpr int32_t kT9_PvOq     = 9;
    constexpr int32_t kT10_WoaResc = 10;
    constexpr int32_t kT11_WobQ    = 11;

    constexpr int32_t kM0_EhProj   = 0;
    constexpr int32_t kM1_QkvA     = 1;
    constexpr int32_t kM2_QB       = 2;
    constexpr int32_t kM3_MlaQk    = 3;
    constexpr int32_t kM4_MlaPv    = 4;
    constexpr int32_t kM5_OA       = 5;
    constexpr int32_t kM6_OB       = 6;

    // Op 0 (TPC): `embedding_lookup_bf16` (3T, 4 SRF) -> S.embed_bf16 [H, R]
    {
        const uint32_t n_parts = (rows <= 6u) ? 4u : ((rows <= 12u) ? 2u : 1u);
        const uint32_t items   = rows * n_parts;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(w.embed_table_va, ::ge::kTpcDtBf16, d.hidden_size, d.vocab_size),
            dd_make_tpc_tensor_1d(tok_sent, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(S.embed_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
        };
        std::vector<uint32_t> srfs = {rows, n_parts, 1u /*clamp_oob*/, dd_f32_bits(d.embed_scale)};
        ops.push_back(detail_dag::make_tpc_op(kb.embedding_lookup_bf16, std::move(t), std::move(srfs),
                                              items, dd_active_tpcs(items), 0u, kT0_Embed));
    }

    // Op 1 (TPC): `banz_dsv4_hc_norm_q32_bf16` (5T, 2 SRF): enorm(embed) -> strided S.eh_concat[0..H-1, R]
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.embed_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(w.enorm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_2d_strided(S.eh_embed_slice(), ::ge::kTpcDtBf16,
                                          d.hidden_size, rows, 2u * d.hidden_size),
            dd_make_tpc_tensor_2d(S.embed_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows), // unused (flags=2)
        };
        std::vector<uint32_t> srfs = {dd_f32_bits(d.rms_norm_eps), 2u /*write BF16 out only*/};
        ops.push_back(detail_dag::make_tpc_op(kb.hc_norm_q32_bf16, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows), detail_dag::tpc_sob_bit(kT0_Embed), kT1_Enorm));
    }

    // Op 2 (TPC, pipelined in parallel with Embed+Enorm!): `banz_dsv4_hc_norm_q32_bf16` (5T, 2 SRF)
    // hnorm(tap_src_va) -> strided S.eh_concat[H..2H-1, R] (zero separate concat kernel!)
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(tap_sent, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(w.hnorm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_2d_strided(S.eh_tap_slice(), ::ge::kTpcDtBf16,
                                          d.hidden_size, rows, 2u * d.hidden_size),
            dd_make_tpc_tensor_2d(S.embed_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows), // unused (flags=2)
        };
        std::vector<uint32_t> srfs = {dd_f32_bits(d.rms_norm_eps), 2u /*write BF16 out only*/};
        ops.push_back(detail_dag::make_tpc_op(kb.hc_norm_q32_bf16, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows), 0u, kT2_Hnorm));
    }

    // Op 3 (TPC): `banz_dsv4_bf16_to_f8_row` Mode 3 (4T, 3 SRF) -> Q32 + FP8_143 of eh_concat [2*H, R]
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.eh_concat_bf16, ::ge::kTpcDtBf16, 2u * d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.eh_fp8, ::ge::kTpcDtFp8_143, 2u * d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.eh_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.eh_proj_s_va, ::ge::kTpcDtFp32, d.hidden_size),
        };
        std::vector<uint32_t> srfs = {3u /*mode=3 Q32+FP8*/, rows, 2u * d.hidden_size};
        ops.push_back(detail_dag::make_tpc_op(kb.bf16_to_f8_row, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT1_Enorm) | detail_dag::tpc_sob_bit(kT2_Hnorm),
                                              kT3_EhQuant));
    }

    // Op 4 (MME): `eh_proj` FP8_143 [R, 2*H] x [H, 2*H]^T -> S.eh_raw [H, R]
    ops.push_back(detail_dag::make_mme_op(&mb.eh_proj, S.eh_fp8, w.eh_proj_w_va, S.eh_raw,
                                          detail_dag::tpc_sob_bit(kT3_EhQuant), kM0_EhProj));

    // Op 5 (TPC): `banz_dsv4_bf16_to_f8_row` Mode 1 (4T, 3 SRF) -> rescale S.eh_raw into ws.x_res_va (copy 0)
    {
        const uint32_t col_chunks = dd_ceil_div(d.hidden_size, 128u);
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.eh_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d_strided(ws.x_res_va, ::ge::kTpcDtBf16,
                                          d.hidden_size, rows, d.hidden_size * d.hc_mult),
            dd_make_tpc_tensor_1d(S.eh_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.eh_proj_s_va, ::ge::kTpcDtFp32, d.hidden_size),
        };
        std::vector<uint32_t> srfs = {1u /*mode=1 BF16 rescale*/, rows, d.hidden_size};
        const uint32_t box0 = std::max(1u, dd_ceil_div(col_chunks, kDirectMtpDefaultTpcCores));
        ops.push_back(detail_dag::make_tpc_op_3d(kb.bf16_to_f8_row, std::move(t), std::move(srfs),
                                                col_chunks, rows, 1u, box0, 1u, 1u,
                                                detail_dag::mme_sob_bit(kM0_EhProj), kT4_EhResc));
    }

    // Op 6 (TPC): `banz_dsv4_dec_hc_fused_fp8` Mode 1 (10T, 5 SRF) -> Attn RMSNorm + FP8_143
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
            dd_make_tpc_tensor_2d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.one_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.id_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(w.attn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.x_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
        };
        std::vector<uint32_t> srfs = {
            1u /*mode=1 pre+norm+fp8*/,
            2u /*HCF_FLAG_WRITE_NORM*/ | 16u /*HCF_FLAG_SKIP_MS*/,
            dd_f32_bits(d.hc_rms_eps),
            dd_f32_bits(d.rms_norm_eps),
            rows,
        };
        ops.push_back(detail_dag::make_tpc_op(kb.hc_fused_fp8, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT4_EhResc), kT5_AttnNorm));
    }

    // Op 7 (MME): `qkv_a` FP8_143 -> S.qa_kv_raw
    ops.push_back(detail_dag::make_mme_op(&mb.qkv_a, S.x_fp8, w.qkv_a_w_va, S.qa_kv_raw,
                                          detail_dag::tpc_sob_bit(kT5_AttnNorm), kM1_QkvA));

    // Op 8 (TPC): `banz_dsv4_dec_attn_glue_bf16` Mode 0 (13T, 4 SRF) -> q/kv norm + RoPE + KV ring scatter
    {
        const bool split_qkv = (rows <= 12u);
        const uint32_t items = split_qkv ? (2u * rows) : rows;
        const uint32_t flg   = 1u /*q_q32_fq*/ | (split_qkv ? 4u : 0u);
        ::ge::BlockTpcTensor win_t =
            dd_make_tpc_tensor_4d(win_kv_sent, ::ge::kTpcDtBf16, d.kv_lora_rank, kv_ring, 1u, kv_slots);
        if (w.kv_slot_elem_stride > 0u) win_t.dim_3_stride = w.kv_slot_elem_stride;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.qa_kv_raw, ::ge::kTpcDtBf16, d.qa_kv_dim, rows),
            dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.qkv_a_s_va, ::ge::kTpcDtFp32, d.qa_kv_dim),
            dd_make_tpc_tensor_1d(w.q_norm_va, ::ge::kTpcDtBf16, d.q_lora_rank),
            dd_make_tpc_tensor_1d(w.kv_norm_va, ::ge::kTpcDtBf16, d.kv_lora_rank),
            dd_make_tpc_tensor_2d(S.qr_fp8, ::ge::kTpcDtFp8_143, d.q_lora_rank, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            win_t,
            dd_make_tpc_tensor_1d(kv_pos_sent, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(kv_pos_sent, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(ws.row_slots_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(ws.rope_base_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
            dd_make_tpc_tensor_2d(S.comp_lat_bf16, ::ge::kTpcDtBf16, d.kv_lora_rank, rows),
        };
        std::vector<uint32_t> srfs = {0u /*mode=0*/, dd_f32_bits(d.rms_norm_eps), d.rope_dim, flg};
        ops.push_back(detail_dag::make_tpc_op(kb.attn_glue_bf16, std::move(t), std::move(srfs),
                                              items, dd_active_tpcs(items),
                                              detail_dag::mme_sob_bit(kM1_QkvA), kT6_GlueM0));
    }

    // Op 9 (MME): `q_b` FP8_143 -> S.q_raw
    ops.push_back(detail_dag::make_mme_op(&mb.q_b, S.qr_fp8, w.q_b_w_va, S.q_raw,
                                          detail_dag::tpc_sob_bit(kT6_GlueM0), kM2_QB));

    // Op 10 (TPC): `banz_dsv4_dec_attn_glue_bf16` Mode 1 (13T, 4 SRF) -> q_b dq + Q RoPE -> S.q_all
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.q_raw, ::ge::kTpcDtBf16, d.qb_dim, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.q_b_s_va, ::ge::kTpcDtFp32, d.qb_dim),
            dd_make_tpc_tensor_1d(kv_pos_sent, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(ws.rope_base_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
            dd_make_tpc_tensor_2d(S.q_all, ::ge::kTpcDtBf16, d.head_dim, q_rows),
            dd_make_tpc_tensor_2d(S.idx_q, ::ge::kTpcDtBf16, d.idx_q_dim, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
        };
        std::vector<uint32_t> srfs = {1u /*mode=1*/, dd_f32_bits(d.rms_norm_eps), d.rope_dim, 0u};
        ops.push_back(detail_dag::make_tpc_op(kb.attn_glue_bf16, std::move(t), std::move(srfs),
                                              q_rows, dd_active_tpcs(q_rows),
                                              detail_dag::mme_sob_bit(kM2_QB), kT7_GlueM1));
    }

    // Op 11 (MME): `mla_qk` STRICTLY BF16 (BANZ_DSV41_MME_ATTN_FP8=0) -> S.mla_s
    ops.push_back(detail_dag::make_mme_op(&mb.mla_qk_w256_bf16, S.q_all, win_kv_sent, S.mla_s,
                                          detail_dag::tpc_sob_bit(kT7_GlueM1), kM3_MlaQk));

    // Op 12 (TPC): `banz_dsv4_dec_dq_pcie_send_bf16` Mode 1 (8T, 5 SRF) -> 4-head SRAM MLA Softmax + inv_l
    {
        const uint32_t n_groups = d.num_local_heads / 4u;
        const uint32_t items    = rows * n_groups;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.mla_s, ::ge::kTpcDtBf16, d.window_buf_cap, q_rows),
            dd_make_tpc_tensor_2d(S.mla_s, ::ge::kTpcDtBf16, d.window_buf_cap, q_rows), // unused (WIN_ONLY)
            dd_make_tpc_tensor_2d(mask_sent, ::ge::kTpcDtBf16, d.window_buf_cap, rows),
            dd_make_tpc_tensor_2d(mask_sent, ::ge::kTpcDtBf16, d.window_buf_cap, rows), // unused (WIN_ONLY)
            dd_make_tpc_tensor_1d(w.attn_sink_va, ::ge::kTpcDtFp32, d.num_local_heads),
            dd_make_tpc_tensor_2d(S.mla_p, ::ge::kTpcDtBf16, d.window_buf_cap, q_rows),
            dd_make_tpc_tensor_2d(S.mla_p, ::ge::kTpcDtBf16, d.window_buf_cap, q_rows), // unused (WIN_ONLY)
            dd_make_tpc_tensor_1d(S.mla_inv_l, ::ge::kTpcDtFp32, q_rows),
        };
        std::vector<uint32_t> srfs = {
            1u /*mode=1 softmax*/,
            1u /*SM_FLAG_WIN_ONLY*/,
            dd_f32_bits(d.softmax_scale),
            d.num_local_heads,
            n_groups,
        };
        ops.push_back(detail_dag::make_tpc_op(kb.dq_pcie_send_bf16, std::move(t), std::move(srfs),
                                              items, dd_active_tpcs(items),
                                              detail_dag::mme_sob_bit(kM3_MlaQk), kT8_Softmax));
    }

    // Op 13 (MME): `mla_pv` STRICTLY BF16 (BANZ_DSV41_MME_ATTN_FP8=0) -> S.mla_pv
    ops.push_back(detail_dag::make_mme_op(&mb.mla_pv_w256_bf16, S.mla_p, win_kv_sent, S.mla_pv,
                                          detail_dag::tpc_sob_bit(kT8_Softmax), kM4_MlaPv));

    // Op 14 (TPC): `banz_dsv4_dec_mla_pv_oq_bf16` (9T, 2 SRF) -> PV * inv_l + inv RoPE + O-group FP8
    {
        const uint32_t items = rows * d.o_local_groups;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.mla_pv, ::ge::kTpcDtFp32, d.head_dim, q_rows),
            dd_make_tpc_tensor_2d(S.mla_pv, ::ge::kTpcDtFp32, d.head_dim, q_rows), // unread (single-tile)
            dd_make_tpc_tensor_1d(S.mla_inv_l, ::ge::kTpcDtFp32, q_rows),
            dd_make_tpc_tensor_1d(S.mla_inv_l, ::ge::kTpcDtFp32, q_rows),
            dd_make_tpc_tensor_1d(kv_pos_sent, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(ws.rope_base_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
            dd_make_tpc_tensor_3d(S.o_g_fp8[0], ::ge::kTpcDtFp8_143, d.o_group_in, d.o_local_groups, rows),
            dd_make_tpc_tensor_2d_strided(S.o_row_scale, ::ge::kTpcDtFp32, rows, d.o_local_groups, rs_stride),
            dd_make_tpc_tensor_2d(S.o_g_fp8[1], ::ge::kTpcDtFp8_143, d.o_group_in, rows),
        };
        std::vector<uint32_t> srfs = {4u /*Q32 fake-quant before FP8*/, d.rope_dim};
        ops.push_back(detail_dag::make_tpc_op(kb.mla_pv_oq_bf16, std::move(t), std::move(srfs),
                                              items, dd_active_tpcs(items),
                                              detail_dag::mme_sob_bit(kM4_MlaPv), kT9_PvOq));
    }

    // Op 15 (MME): `o_a` FP8_143 -> S.woa_raw
    ops.push_back(detail_dag::make_mme_op(&mb.o_a, S.o_g_fp8[0], w.o_a_w_va, S.woa_raw[0],
                                          detail_dag::tpc_sob_bit(kT9_PvOq), kM5_OA));

    // Op 16 (TPC): `banz_dsv4_bf16_to_f8_row` Mode 1 (4T, 3 SRF) -> rescale S.woa_raw in-place
    {
        const uint32_t col_chunks = dd_ceil_div(d.wob_in, 128u);
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.woa_raw[0], ::ge::kTpcDtBf16, d.wob_in, rows),
            dd_make_tpc_tensor_2d(S.woa_raw[0], ::ge::kTpcDtBf16, d.wob_in, rows),
            dd_make_tpc_tensor_1d(S.o_row_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.o_a_s_va, ::ge::kTpcDtFp32, d.wob_in),
        };
        std::vector<uint32_t> srfs = {1u /*mode=1*/, rows, d.wob_in};
        const uint32_t box0 = std::max(1u, dd_ceil_div(col_chunks, kDirectMtpDefaultTpcCores));
        ops.push_back(detail_dag::make_tpc_op_3d(kb.bf16_to_f8_row, std::move(t), std::move(srfs),
                                                col_chunks, rows, 1u, box0, 1u, 1u,
                                                detail_dag::mme_sob_bit(kM5_OA), kT10_WoaResc));
    }

    // Op 17 (TPC): `banz_dsv4_bf16_to_f8_row` Mode 3 (4T, 3 SRF) -> Q32 + FP8_143 for o_b
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.woa_raw[0], ::ge::kTpcDtBf16, d.wob_in, rows),
            dd_make_tpc_tensor_2d(S.wob_fp8, ::ge::kTpcDtFp8_143, d.wob_in, rows),
            dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.o_b_s_va, ::ge::kTpcDtFp32, d.hidden_size),
        };
        std::vector<uint32_t> srfs = {3u /*mode=3*/, rows, d.wob_in};
        ops.push_back(detail_dag::make_tpc_op(kb.bf16_to_f8_row, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT10_WoaResc), kT11_WobQ));
    }

    // Op 18 (MME): `o_b` FP8_143 -> S.attn_raw
    ops.push_back(detail_dag::make_mme_op(&mb.o_b, S.wob_fp8, w.o_b_w_va, S.attn_raw,
                                          detail_dag::tpc_sob_bit(kT11_WobQ), kM6_OB));

    // Op 19 (TPC, terminal): `banz_dsv4_dec_dq_pcie_send_bf16` Mode 0 (8T, 5 SRF)
    // Dequants `o_b` directly into PCIe-mapped `fast_ar_send_va` (rows <= 8) or HBM `comm_tx_hbm_va`.
    {
        const uint32_t n_parts = (rows <= 6u) ? 4u : ((rows <= 12u) ? 2u : 1u);
        const uint32_t items   = rows * n_parts;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.attn_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.o_b_s_va, ::ge::kTpcDtFp32, d.hidden_size),
            dd_make_tpc_tensor_2d(S.attn_raw, ::ge::kTpcDtBf16, d.hidden_size, rows), // unused
            dd_make_tpc_tensor_2d(comm_tx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
        };
        std::vector<uint32_t> srfs = {
            0u /*mode=0*/,
            8u /*DQ_FLAG_WRITE_SIG*/,
            dd_f32_bits(1.0f),
            n_parts,
            pos_srf /*patched per step with kv_pos*/,
        };
        ops.push_back(detail_dag::make_tpc_op(kb.dq_pcie_send_bf16, std::move(t), std::move(srfs),
                                              items, dd_active_tpcs(items),
                                              detail_dag::mme_sob_bit(kM6_OB), -1));
    }

    return ops;
}

// Builds ONE unbroken FFN + Final-Norm + Vocab-Sharded LM-Head + Argmax chain (`ffn_lm_chain`,
// 9 ops: 6 TPC + 3 MME, 0 host breaks, explicit 24-SOB slots).
// Reads `comm_rx_va` directly from `fast_ar_recv_va` (rows <= 8, ZERO H2D!) or `comm_rx_hbm_va`.
inline std::vector<::ge::ChainOpSpec> build_mtp_ffn_lm_chain_ops(uint32_t rows,
                                                                 uint32_t rank,
                                                                 uint32_t argmax_parts,
                                                                 const DirectMtpDims& d,
                                                                 const DirectMtpSramLayout& S,
                                                                 const DirectMtpKernelBank& kb,
                                                                 const DirectMtpMmeBank& mb,
                                                                 const DirectMtpLayerWeights& w,
                                                                 const DirectMtpWorkspaceVas& ws,
                                                                 uint64_t comm_rx_va) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(kDirectMtpFfnLmChainOps);

    const uint32_t parts        = std::max(1u, argmax_parts);
    const uint32_t vocab_local  = d.vocab_local();
    const uint32_t vocab_offset = rank * vocab_local;

    const uint64_t out_tap_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kDraftOutTapAddr);
    const uint64_t out_max_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kDraftOutMaxAddr);
    const uint64_t out_idx_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kDraftOutIdxAddr);
    const uint64_t out_nan_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kDraftOutNanAddr);
    const uint64_t out_tok_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kDraftOutTokAddr);
    const uint32_t seq_srf      = make_mtp_sentinel_srf(MtpEcbPatchTag::kSeqLenSrf);

    constexpr int32_t kT0_FfnNorm    = 0;
    constexpr int32_t kT1_SharedMid  = 1;
    constexpr int32_t kT2_FfnResAdd  = 2;
    constexpr int32_t kT3_FinalNorm  = 3;
    constexpr int32_t kT4_ArgmaxPart = 4;

    constexpr int32_t kM0_SharedUp   = 0;
    constexpr int32_t kM1_SharedDown = 1;
    constexpr int32_t kM2_LmHead     = 2;

    // Op 0 (TPC): `banz_dsv4_dec_hc_fused_fp8` Mode 2 + POST_BCAST (10T, 5 SRF)
    // Updates `ws.x_res_va` in-place with `comm_rx_va` (Fast-AR recv), runs FFN RMSNorm + FP8_143.
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
            dd_make_tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.one_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.id_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(w.ffn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.ffn_x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.ffn_x_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.ffn_x_scale, ::ge::kTpcDtFp32, rows),
        };
        std::vector<uint32_t> srfs = {
            2u /*mode=2 post+pre+norm+fp8*/,
            2u /*WRITE_NORM*/ | 16u /*SKIP_MS*/ | 32u /*POST_BCAST*/,
            dd_f32_bits(d.hc_rms_eps),
            dd_f32_bits(d.rms_norm_eps),
            rows,
        };
        ops.push_back(detail_dag::make_tpc_op(kb.hc_fused_fp8, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows), 0u, kT0_FfnNorm));
    }

    // Op 1 (MME): `shared_up` FP8_143 -> S.se_gu_raw
    ops.push_back(detail_dag::make_mme_op(&mb.shared_up, S.ffn_x_fp8, w.shared_up_w_va, S.se_gu_raw,
                                          detail_dag::tpc_sob_bit(kT0_FfnNorm), kM0_SharedUp));

    // Op 2 (TPC): `banz_dsv4_shared_mid_f8` (5T, 4 SRF) -> rescale + SwiGLU + Q32 + FP8_143
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.se_gu_raw, ::ge::kTpcDtBf16, 2u * d.shared_inter, rows),
            dd_make_tpc_tensor_1d(S.ffn_x_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.shared_up_s_va, ::ge::kTpcDtFp32, 2u * d.shared_inter),
            dd_make_tpc_tensor_2d(S.se_hq, ::ge::kTpcDtFp8_143, d.shared_inter, rows),
            dd_make_tpc_tensor_1d(S.se_hs, ::ge::kTpcDtFp32, rows),
        };
        std::vector<uint32_t> srfs = {dd_f32_bits(d.swiglu_limit), rows, d.shared_inter, 0u};
        ops.push_back(detail_dag::make_tpc_op(kb.shared_mid_f8, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::mme_sob_bit(kM0_SharedUp), kT1_SharedMid));
    }

    // Op 3 (MME): `shared_down` FP8_143 -> S.se_out_raw
    ops.push_back(detail_dag::make_mme_op(&mb.shared_down, S.se_hq, w.shared_down_w_va, S.se_out_raw,
                                          detail_dag::tpc_sob_bit(kT1_SharedMid), kM1_SharedDown));

    // Op 4 (TPC): `banz_dsv4_dec_dq_pcie_send_bf16` Mode 0 + ADD_BF16 (8T, 5 SRF)
    // Dequants `shared_down` + adds post-attn residual `ws.x_res_va` (copy 0) -> writes directly
    // to patched `draft_out_tap_va` (`kDraftOutTapAddr`), ready as step k+1's `tap_src_va`!
    {
        const uint32_t n_parts = (rows <= 6u) ? 4u : ((rows <= 12u) ? 2u : 1u);
        const uint32_t items   = rows * n_parts;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.se_out_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.se_hs, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.shared_down_s_va, ::ge::kTpcDtFp32, d.hidden_size),
            dd_make_tpc_tensor_2d_strided(ws.x_res_va, ::ge::kTpcDtBf16,
                                          d.hidden_size, rows, d.hidden_size * d.hc_mult),
            dd_make_tpc_tensor_2d(out_tap_sent, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
        };
        std::vector<uint32_t> srfs = {
            0u /*mode=0*/,
            2u /*DQ_FLAG_ADD_BF16*/ | 8u /*DQ_FLAG_WRITE_SIG*/,
            dd_f32_bits(1.0f),
            n_parts,
            seq_srf /*patched per step with seq_len*/,
        };
        ops.push_back(detail_dag::make_tpc_op(kb.dq_pcie_send_bf16, std::move(t), std::move(srfs),
                                              items, dd_active_tpcs(items),
                                              detail_dag::mme_sob_bit(kM1_SharedDown), kT2_FfnResAdd));
    }

    // Op 5 (TPC): `banz_dsv4_hc_norm_q32_bf16` (5T, 2 SRF): `mtp_final_norm` -> S.lm_in_bf16
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(out_tap_sent, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(w.final_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_2d(S.lm_in_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.ffn_out_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows), // unused (flags=2)
        };
        std::vector<uint32_t> srfs = {dd_f32_bits(d.rms_norm_eps), 2u /*write BF16 out*/};
        ops.push_back(detail_dag::make_tpc_op(kb.hc_norm_q32_bf16, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT2_FfnResAdd), kT3_FinalNorm));
    }

    // Op 6 (MME): vocab-sharded `lm_head` BF16 -> FP32 logits directly in SRAM (`S.logits_f32`)
    ops.push_back(detail_dag::make_mme_op(&mb.lm_head_bf16, S.lm_in_bf16, w.lm_head_w_va, S.logits_f32,
                                          detail_dag::tpc_sob_bit(kT3_FinalNorm), kM2_LmHead));

    // Op 7 (TPC): `banz_dsv4_argmax_part_f32` (4T, 3 SRF)
    // Writes per-part (maxima, indices, nan_idx) directly into patched PCIe host argmax slots!
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.logits_f32, ::ge::kTpcDtFp32, vocab_local, rows),
            dd_make_tpc_tensor_3d(out_max_sent, ::ge::kTpcDtFp32, 1u, parts, rows),
            dd_make_tpc_tensor_3d(out_idx_sent, ::ge::kTpcDtInt32, 1u, parts, rows),
            dd_make_tpc_tensor_3d(out_nan_sent, ::ge::kTpcDtInt32, 1u, parts, rows),
        };
        std::vector<uint32_t> srfs = {parts, 0u /*part_offset*/, vocab_offset};
        const uint32_t box0 = std::max(1u, dd_ceil_div(parts, kDirectMtpDefaultTpcCores));
        ops.push_back(detail_dag::make_tpc_op_3d(kb.argmax_part_f32, std::move(t), std::move(srfs),
                                                parts, rows, 1u, box0, 1u, 1u,
                                                detail_dag::mme_sob_bit(kM2_LmHead), kT4_ArgmaxPart));
    }

    // Op 8 (TPC, terminal): `argmax_finish_i32` (4T, 1 SRF) -> local shard winner into `out_tok_sent`
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(out_max_sent, ::ge::kTpcDtFp32, 1u, parts, rows),
            dd_make_tpc_tensor_3d(out_idx_sent, ::ge::kTpcDtInt32, 1u, parts, rows),
            dd_make_tpc_tensor_3d(out_nan_sent, ::ge::kTpcDtInt32, 1u, parts, rows),
            dd_make_tpc_tensor_1d(out_tok_sent, ::ge::kTpcDtInt32, rows),
        };
        std::vector<uint32_t> srfs = {parts};
        ops.push_back(detail_dag::make_tpc_op(kb.argmax_finish_i32, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT4_ArgmaxPart), -1));
    }

    return ops;
}

// Optional routed-MoE split: `ffn_moe_chain` (8 ops: 5 TPC + 3 MME) -> Fast-AR/RoCE -> `lm_head_chain` (5 ops).
inline std::vector<::ge::ChainOpSpec> build_mtp_ffn_moe_chain_ops(uint32_t rows,
                                                                  uint32_t rank,
                                                                  const DirectMtpDims& d,
                                                                  const DirectMtpSramLayout& S,
                                                                  const DirectMtpKernelBank& kb,
                                                                  const DirectMtpMmeBank& mb,
                                                                  const DirectMtpLayerWeights& w,
                                                                  const DirectMtpWorkspaceVas& ws,
                                                                  uint64_t comm_rx_va,
                                                                  uint64_t comm_tx_va) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(kDirectMtpFfnMoeChainOps);

    const uint32_t seq_srf        = make_mtp_sentinel_srf(MtpEcbPatchTag::kSeqLenSrf);
    const uint32_t local_experts  = d.num_routed_experts / d.world_size;
    const uint32_t expert_start   = rank * local_experts;

    constexpr int32_t kT0_FfnNorm   = 0;
    constexpr int32_t kT1_SharedMid = 1;
    constexpr int32_t kT2_Router    = 2;
    constexpr int32_t kM0_SharedUp  = 0;
    constexpr int32_t kM1_Router    = 1;
    constexpr int32_t kM2_SharedDn  = 2;

    // Op 0 (TPC): hc_fused Mode 2 post-attn residual + FFN norm + FP8
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
            dd_make_tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.one_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.id_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(w.ffn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.ffn_x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.ffn_x_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.ffn_x_scale, ::ge::kTpcDtFp32, rows),
        };
        std::vector<uint32_t> srfs = {2u, 2u | 16u | 32u, dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.rms_norm_eps), rows};
        ops.push_back(detail_dag::make_tpc_op(kb.hc_fused_fp8, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows), 0u, kT0_FfnNorm));
    }
    // Op 1 (MME): shared_up
    ops.push_back(detail_dag::make_mme_op(&mb.shared_up, S.ffn_x_fp8, w.shared_up_w_va, S.se_gu_raw,
                                          detail_dag::tpc_sob_bit(kT0_FfnNorm), kM0_SharedUp));
    // Op 2 (MME): router BF16 (pipelined in parallel with shared_up)
    ops.push_back(detail_dag::make_mme_op(&mb.router_bf16, S.ffn_x_norm, w.gate_weight_va, S.router_logits,
                                          detail_dag::tpc_sob_bit(kT0_FfnNorm), kM1_Router));
    // Op 3 (TPC): shared_mid_f8
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.se_gu_raw, ::ge::kTpcDtBf16, 2u * d.shared_inter, rows),
            dd_make_tpc_tensor_1d(S.ffn_x_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.shared_up_s_va, ::ge::kTpcDtFp32, 2u * d.shared_inter),
            dd_make_tpc_tensor_2d(S.se_hq, ::ge::kTpcDtFp8_143, d.shared_inter, rows),
            dd_make_tpc_tensor_1d(S.se_hs, ::ge::kTpcDtFp32, rows),
        };
        std::vector<uint32_t> srfs = {dd_f32_bits(d.swiglu_limit), rows, d.shared_inter, 0u};
        ops.push_back(detail_dag::make_tpc_op(kb.shared_mid_f8, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::mme_sob_bit(kM0_SharedUp), kT1_SharedMid));
    }
    // Op 4 (TPC): router_f32 (6T, 5 SRF)
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.router_logits, ::ge::kTpcDtFp32, d.num_routed_experts, rows),
            dd_make_tpc_tensor_1d(w.gate_bias_va, ::ge::kTpcDtFp32, d.num_routed_experts),
            dd_make_tpc_tensor_1d(w.gate_bias_va, ::ge::kTpcDtFp32, d.num_routed_experts),
            dd_make_tpc_tensor_1d(ws.row_slots_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(ws.topk_idx_va, ::ge::kTpcDtInt32, d.topk, rows),
            dd_make_tpc_tensor_2d(ws.topk_w_va, ::ge::kTpcDtFp32, d.topk, rows),
        };
        std::vector<uint32_t> srfs = {d.topk, dd_f32_bits(d.gate_temp), dd_f32_bits(d.route_scale), 0u, 0u};
        ops.push_back(detail_dag::make_tpc_op(kb.router_f32, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::mme_sob_bit(kM1_Router), kT2_Router));
    }
    // Op 5 (MME): shared_down
    ops.push_back(detail_dag::make_mme_op(&mb.shared_down, S.se_hq, w.shared_down_w_va, S.se_out_raw,
                                          detail_dag::tpc_sob_bit(kT1_SharedMid), kM2_SharedDn));
    // Op 6 (TPC): dec_route_rmw_i32 (8T, 6 SRF)
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(ws.topk_idx_va, ::ge::kTpcDtInt32, d.topk, rows),
            dd_make_tpc_tensor_2d(ws.topk_w_va, ::ge::kTpcDtFp32, d.topk, rows),
            dd_make_tpc_tensor_2d(ws.rmw_meta_va, ::ge::kTpcDtInt32, 16u, local_experts),
            dd_make_tpc_tensor_2d(ws.rmw_w_va, ::ge::kTpcDtFp32, 16u, local_experts),
            dd_make_tpc_tensor_1d(ws.host_n_used_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.dev_route_meta_va, ::ge::kTpcDtInt32, local_experts),
            dd_make_tpc_tensor_2d(ws.rmw_meta_va, ::ge::kTpcDtInt32, 16u, local_experts),
            dd_make_tpc_tensor_2d(ws.rmw_w_va, ::ge::kTpcDtFp32, 16u, local_experts),
        };
        std::vector<uint32_t> srfs = {rows, d.topk, expert_start, local_experts, 8u, 0u};
        ops.push_back(detail_dag::make_tpc_op(kb.route_rmw_i32, std::move(t), std::move(srfs),
                                              1u, 1u, detail_dag::tpc_sob_bit(kT2_Router), -1, true));
    }
    // Op 7 (TPC, terminal): dq_pcie_send Mode 0 -> comm_tx_va
    {
        const uint32_t n_parts = (rows <= 6u) ? 4u : ((rows <= 12u) ? 2u : 1u);
        const uint32_t items   = rows * n_parts;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.se_out_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.se_hs, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.shared_down_s_va, ::ge::kTpcDtFp32, d.hidden_size),
            dd_make_tpc_tensor_2d(S.se_out_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(comm_tx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
        };
        std::vector<uint32_t> srfs = {0u, 8u, dd_f32_bits(1.0f), n_parts, seq_srf};
        ops.push_back(detail_dag::make_tpc_op(kb.dq_pcie_send_bf16, std::move(t), std::move(srfs),
                                              items, dd_active_tpcs(items),
                                              detail_dag::mme_sob_bit(kM2_SharedDn), -1));
    }
    return ops;
}

inline std::vector<::ge::ChainOpSpec> build_mtp_lm_head_chain_ops(uint32_t rows,
                                                                  uint32_t rank,
                                                                  uint32_t argmax_parts,
                                                                  const DirectMtpDims& d,
                                                                  const DirectMtpSramLayout& S,
                                                                  const DirectMtpKernelBank& kb,
                                                                  const DirectMtpMmeBank& mb,
                                                                  const DirectMtpLayerWeights& w,
                                                                  const DirectMtpWorkspaceVas& ws,
                                                                  uint64_t comm_rx_va) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(kDirectMtpLmOnlyChainOps);

    const uint32_t parts        = std::max(1u, argmax_parts);
    const uint32_t vocab_local  = d.vocab_local();
    const uint32_t vocab_offset = rank * vocab_local;

    const uint64_t out_tap_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kDraftOutTapAddr);
    const uint64_t out_max_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kDraftOutMaxAddr);
    const uint64_t out_idx_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kDraftOutIdxAddr);
    const uint64_t out_nan_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kDraftOutNanAddr);
    const uint64_t out_tok_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kDraftOutTokAddr);

    constexpr int32_t kT0_PostRes    = 0;
    constexpr int32_t kT1_FinalNorm  = 1;
    constexpr int32_t kT2_ArgmaxPart = 2;
    constexpr int32_t kM0_LmHead     = 0;

    // Op 0 (TPC): post-FFN residual add -> patched draft_out_tap_va
    {
        const uint32_t n_parts = (rows <= 6u) ? 4u : ((rows <= 12u) ? 2u : 1u);
        const uint32_t items   = rows * n_parts;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(ws.one_post_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(ws.one_post_va, ::ge::kTpcDtFp32, d.hidden_size),
            dd_make_tpc_tensor_2d_strided(ws.x_res_va, ::ge::kTpcDtBf16,
                                          d.hidden_size, rows, d.hidden_size * d.hc_mult),
            dd_make_tpc_tensor_2d(out_tap_sent, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
        };
        std::vector<uint32_t> srfs = {0u, 2u /*ADD_BF16*/, dd_f32_bits(1.0f), n_parts, 0u};
        ops.push_back(detail_dag::make_tpc_op(kb.dq_pcie_send_bf16, std::move(t), std::move(srfs),
                                              items, dd_active_tpcs(items), 0u, kT0_PostRes));
    }
    // Op 1 (TPC): mtp_final_norm
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(out_tap_sent, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(w.final_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_2d(S.lm_in_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.ffn_out_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
        };
        std::vector<uint32_t> srfs = {dd_f32_bits(d.rms_norm_eps), 2u};
        ops.push_back(detail_dag::make_tpc_op(kb.hc_norm_q32_bf16, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT0_PostRes), kT1_FinalNorm));
    }
    // Op 2 (MME): vocab-sharded lm_head BF16 -> FP32 logits in SRAM
    ops.push_back(detail_dag::make_mme_op(&mb.lm_head_bf16, S.lm_in_bf16, w.lm_head_w_va, S.logits_f32,
                                          detail_dag::tpc_sob_bit(kT1_FinalNorm), kM0_LmHead));
    // Op 3 (TPC): banz_dsv4_argmax_part_f32
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.logits_f32, ::ge::kTpcDtFp32, vocab_local, rows),
            dd_make_tpc_tensor_3d(out_max_sent, ::ge::kTpcDtFp32, 1u, parts, rows),
            dd_make_tpc_tensor_3d(out_idx_sent, ::ge::kTpcDtInt32, 1u, parts, rows),
            dd_make_tpc_tensor_3d(out_nan_sent, ::ge::kTpcDtInt32, 1u, parts, rows),
        };
        std::vector<uint32_t> srfs = {parts, 0u, vocab_offset};
        const uint32_t box0 = std::max(1u, dd_ceil_div(parts, kDirectMtpDefaultTpcCores));
        ops.push_back(detail_dag::make_tpc_op_3d(kb.argmax_part_f32, std::move(t), std::move(srfs),
                                                parts, rows, 1u, box0, 1u, 1u,
                                                detail_dag::mme_sob_bit(kM0_LmHead), kT2_ArgmaxPart));
    }
    // Op 4 (TPC, terminal): argmax_finish_i32
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(out_max_sent, ::ge::kTpcDtFp32, 1u, parts, rows),
            dd_make_tpc_tensor_3d(out_idx_sent, ::ge::kTpcDtInt32, 1u, parts, rows),
            dd_make_tpc_tensor_3d(out_nan_sent, ::ge::kTpcDtInt32, 1u, parts, rows),
            dd_make_tpc_tensor_1d(out_tok_sent, ::ge::kTpcDtInt32, rows),
        };
        std::vector<uint32_t> srfs = {parts};
        ops.push_back(detail_dag::make_tpc_op(kb.argmax_finish_i32, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT2_ArgmaxPart), -1));
    }
    return ops;
}

} // namespace detail_mtp_dag

// ============================================================================
// 7. Unbroken-Chain Direct-SCAL MTP Drafter Engine (`DirectMtpEngine`)
// ============================================================================

struct DirectMtpBucketState {
    uint32_t               rows = 0u;
    DirectMtpSramLayout    sram{};
    PatchedMtpHostEcbChain attn_chain{};
    PatchedMtpHostEcbChain ffn_lm_chain{};
    PatchedMtpHostEcbChain ffn_moe_chain{};
    PatchedMtpHostEcbChain lm_head_chain{};
    bool                   uses_fast_ar   = false;
    bool                   use_routed_moe = false;
    bool                   ready          = false;
};

class DirectMtpEngine {
public:
    DirectMtpEngine() = default;
    ~DirectMtpEngine() { clear(); }

    DirectMtpEngine(const DirectMtpEngine&)            = delete;
    DirectMtpEngine& operator=(const DirectMtpEngine&) = delete;

    // Single-MME-bank convenience initializer.
    bool init(const DirectMtpConfig& cfg,
              const DirectMtpDims& dims,
              const DirectDecodeBackend& backend,
              const DirectMtpKernelBank& kernels,
              const DirectMtpMmeBank& mme_bank,
              const DirectMtpLayerWeights& weights,
              const DirectMtpWorkspaceVas& ws,
              const DirectPcieFastArHandle& fast_ar,
              const DirectMtpArgmaxHandle& argmax_handle,
              DirectMtpRoceArFn roce_ar_fn,
              const std::vector<uint32_t>& buckets_to_prepare,
              uint32_t rank = 0u,
              std::string* err = nullptr) {
        std::unordered_map<uint32_t, DirectMtpMmeBank> per_bucket;
        for (uint32_t rows : buckets_to_prepare) {
            per_bucket.emplace(rows, mme_bank);
        }
        return init_multi_bucket(cfg, dims, backend, kernels, per_bucket, weights, ws,
                                 fast_ar, argmax_handle, std::move(roce_ar_fn),
                                 buckets_to_prepare, rank, err);
    }

    // Fail-closed multi-bucket initializer: cleanly declines (`return false`, empty `err`) when
    // disabled, `world != 4`, missing weight/ELF VA, FP8 MLA template, unsupported bucket, or
    // unsupported topology.
    bool init_multi_bucket(const DirectMtpConfig& cfg,
                           const DirectMtpDims& dims,
                           const DirectDecodeBackend& backend,
                           const DirectMtpKernelBank& kernels,
                           const std::unordered_map<uint32_t, DirectMtpMmeBank>& mme_banks,
                           const DirectMtpLayerWeights& weights,
                           const DirectMtpWorkspaceVas& ws,
                           const DirectPcieFastArHandle& fast_ar,
                           const DirectMtpArgmaxHandle& argmax_handle,
                           DirectMtpRoceArFn roce_ar_fn,
                           const std::vector<uint32_t>& buckets_to_prepare,
                           uint32_t rank = 0u,
                           std::string* err = nullptr) {
        clear();
        if (err != nullptr) err->clear();

        cfg_           = cfg;
        dims_          = dims;
        backend_       = backend;
        kernels_       = kernels;
        mme_banks_     = mme_banks;
        weights_       = weights;
        ws_            = ws;
        fast_ar_       = fast_ar;
        argmax_handle_ = argmax_handle;
        roce_ar_       = std::move(roce_ar_fn);
        rank_          = (fast_ar_.valid() && rank == 0u) ? fast_ar_.rank : rank;

        if (!cfg_.enabled) {
            return decline("BANZ_DSV41_DIRECT_MTP is disabled", err);
        }
        if (dims_.world_size != kDirectMtpWorldSize) {
            return decline("DirectMtpEngine requires world_size == 4", err);
        }
        if (dims_.num_mtp_layers != kDirectMtpNumLayers) {
            return decline("DirectMtpEngine drafts a 1-layer embed + eh_proj graph; the loaded draft graph has " +
                               std::to_string(dims_.num_mtp_layers) + " stages",
                           err);
        }
        if (!dims_.supported_topology()) {
            return decline("DirectMtpEngine unsupported 1-layer MTP topology", err);
        }
        if (rank_ >= kDirectMtpWorldSize) {
            return decline("DirectMtpEngine rank out of range [0..3]", err);
        }
        if (!kernels_.core_complete(cfg_.use_routed_moe)) {
            return decline("DirectMtpEngine missing required MTP TPC kernel ELF VA", err);
        }
        if (!weights_.valid(cfg_.use_routed_moe)) {
            return decline("DirectMtpEngine missing required 1-layer MTP weight VA", err);
        }
        if (!ws_.valid(cfg_.use_routed_moe)) {
            return decline("DirectMtpEngine missing required workspace VA", err);
        }
        if (!argmax_handle_.valid() || argmax_handle_.rank != rank_) {
            return decline("DirectMtpEngine missing valid DirectMtpArgmaxHandle", err);
        }
        if (!backend_.compile_fn || !backend_.launch_async_fn || !backend_.wait_chain_fn) {
            return decline("DirectMtpEngine backend callbacks incomplete", err);
        }
        if (buckets_to_prepare.empty()) {
            return decline("DirectMtpEngine no buckets requested", err);
        }

        // Validate every requested bucket before allocating Host-ECB memory.
        std::vector<uint32_t> valid_buckets;
        valid_buckets.reserve(buckets_to_prepare.size());
        for (uint32_t rows : buckets_to_prepare) {
            if (!is_direct_mtp_bucket(rows, cfg_.max_rows)) {
                return decline("DirectMtpEngine unsupported row bucket " + std::to_string(rows), err);
            }
            const auto mit = mme_banks_.find(rows);
            if (mit == mme_banks_.end() || !mit->second.ready(cfg_.use_routed_moe)) {
                return decline("DirectMtpEngine missing MME templates or violated BF16 MLA invariant for bucket " +
                                   std::to_string(rows),
                               err);
            }
            if (direct_mtp_uses_fast_ar(rows) && !fast_ar_.valid()) {
                return decline("DirectMtpEngine rows <= 8 requires valid DirectPcieFastArHandle", err);
            }
            if (!direct_mtp_uses_fast_ar(rows) &&
                (!roce_ar_ || ws_.comm_tx_hbm_va == 0ULL || ws_.comm_rx_hbm_va == 0ULL)) {
                return decline("DirectMtpEngine rows >= 16 requires valid RoCE callback + HBM comm buffers", err);
            }
            valid_buckets.push_back(rows);
        }

        // 8 MiB Host-ECB arena comfortably holds all 8 buckets x 2-3 chains.
        constexpr size_t kMtpHostEcbArenaBytes = 8u * 1024u * 1024u;
        std::string arena_err;
        const bool arena_ok = backend_.use_scal_host_ecb
                                  ? host_ecb_.init_scal(backend_.owner_scal, kMtpHostEcbArenaBytes, &arena_err)
                                  : host_ecb_.init_cpu(kMtpHostEcbArenaBytes);
        if (!arena_ok) {
            return decline("DirectMtpEngine Host-ECB init failed: " + arena_err, err);
        }

        for (uint32_t rows : valid_buckets) {
            std::string berr;
            if (!prepare_bucket(rows, mme_banks_.at(rows), &berr)) {
                clear();
                return decline(berr, err);
            }
        }

        initialized_ = !buckets_.empty();
        if (!initialized_) {
            return decline("DirectMtpEngine prepared zero buckets", err);
        }
        return true;
    }

    void clear() noexcept {
        buckets_.clear();
        host_ecb_.reset();
        initialized_ = false;
        last_decline_reason_.clear();
    }

    bool ready() const noexcept { return initialized_; }
    uint32_t rank() const noexcept { return rank_; }
    const DirectMtpConfig& config() const noexcept { return cfg_; }
    const DirectMtpDims& dims() const noexcept { return dims_; }
    const std::string& last_decline_reason() const noexcept { return last_decline_reason_; }

    bool has_bucket(uint32_t rows) const noexcept {
        const auto it = buckets_.find(rows);
        return it != buckets_.end() && it->second.ready;
    }

    const DirectMtpBucketState* bucket_state(uint32_t rows) const noexcept {
        const auto it = buckets_.find(rows);
        return (it != buckets_.end() && it->second.ready) ? &it->second : nullptr;
    }

    // Multi-step autoregressive draft (`K = 1..5`).
    // Cleanly declines (`return false`, empty `err`) when disabled, uninitialized, unsupported
    // bucket, invalid K, unsupported topology, or missing step inputs.
    // Returns `false` with non-empty `err` only on a genuine runtime/hardware launch or AR failure.
    bool try_draft_k_steps(const DirectMtpDraftRequest& req,
                           DirectMtpDraftResult& out,
                           std::string* err = nullptr) {
        out = DirectMtpDraftResult{};
        if (err != nullptr) err->clear();

        if (!initialized_ || !cfg_.enabled) {
            return decline("DirectMtpEngine not enabled or not initialized", err);
        }
        if (req.unsupported_topology) {
            return decline("DirectMtpEngine declined unsupported runtime topology", err);
        }
        if (req.num_steps == 0u || req.num_steps > kDirectMtpMaxDraftSteps) {
            return decline("DirectMtpEngine num_steps out of range [1..5]", err);
        }
        if (!is_direct_mtp_bucket(req.rows, cfg_.max_rows)) {
            return decline("DirectMtpEngine unsupported bucket " + std::to_string(req.rows), err);
        }
        auto bit = buckets_.find(req.rows);
        if (bit == buckets_.end() || !bit->second.ready) {
            return decline("DirectMtpEngine bucket not prepared", err);
        }
        if (req.initial_tap_va == 0ULL || req.win_kv_va == 0ULL || req.initial_seq_len == 0u ||
            req.initial_tokens.size() != req.rows || req.initial_kv_pos.size() != req.rows) {
            return decline("DirectMtpEngine invalid step request inputs", err);
        }

        DirectMtpBucketState& bs = bit->second;
        const size_t ar_elems    = static_cast<size_t>(req.rows) * dims_.hidden_size;
        const size_t ar_bytes    = ar_elems * sizeof(uint16_t);

        std::vector<int32_t> cur_tokens = req.initial_tokens;
        std::vector<int32_t> cur_kv_pos = req.initial_kv_pos;
        uint64_t             cur_tap_va = req.initial_tap_va;

        for (uint32_t step = 0u; step < req.num_steps; ++step) {
            const uint32_t cur_seq_len = req.initial_seq_len + step;

            // Populate this rank's PCIe-mapped host token & kv_pos slots directly (zero H2D PDMA, zero cross-rank race).
            for (uint32_t r = 0u; r < req.rows; ++r) {
                argmax_handle_.arena->token_slots[rank_][step][r]  = cur_tokens[r];
                argmax_handle_.arena->kv_pos_slots[rank_][step][r] = cur_kv_pos[r];
            }
            std::atomic_thread_fence(std::memory_order_release);

            // Build per-step Host-ECB patch table (< 0.3 us/step in-place binary patch).
            MtpEcbPatchValues pv{};
            pv.set_va(MtpEcbPatchTag::kTokenIdsAddr, argmax_handle_.token_slot_va(step));
            pv.set_va(MtpEcbPatchTag::kTapSrcAddr, cur_tap_va);
            pv.set_va(MtpEcbPatchTag::kWinKvAddr, req.win_kv_va);
            pv.set_va(MtpEcbPatchTag::kKvPosAddr, argmax_handle_.kv_pos_slot_va(step));
            pv.set_va(MtpEcbPatchTag::kWinMaskAddr, ws_.mask_va_for_seq_len(cur_seq_len));
            pv.set_va(MtpEcbPatchTag::kDraftOutTapAddr, ws_.draft_tap_slots_va[step]);
            pv.set_va(MtpEcbPatchTag::kDraftOutMaxAddr, argmax_handle_.maxima_slot_va(step));
            pv.set_va(MtpEcbPatchTag::kDraftOutIdxAddr, argmax_handle_.indices_slot_va(step));
            pv.set_va(MtpEcbPatchTag::kDraftOutNanAddr, argmax_handle_.nan_slot_va(step));
            pv.set_va(MtpEcbPatchTag::kDraftOutTokAddr, argmax_handle_.local_tok_slot_va(step));
            pv.set_srf(MtpEcbPatchTag::kKvPosSrf, static_cast<uint32_t>(cur_kv_pos[0]));
            pv.set_srf(MtpEcbPatchTag::kSeqLenSrf, cur_seq_len);

            const auto t_patch_beg = std::chrono::steady_clock::now();
            size_t step_sites = 0u;
            if (!bs.attn_chain.patch(pv, &step_sites)) {
                if (err != nullptr) *err = "DirectMtpEngine attn_chain Host-ECB patch failed";
                return false;
            }
            if (!bs.use_routed_moe) {
                if (!bs.ffn_lm_chain.patch(pv, &step_sites)) {
                    if (err != nullptr) *err = "DirectMtpEngine ffn_lm_chain Host-ECB patch failed";
                    return false;
                }
            } else {
                if (!bs.ffn_moe_chain.patch(pv, &step_sites) || !bs.lm_head_chain.patch(pv, &step_sites)) {
                    if (err != nullptr) *err = "DirectMtpEngine routed-MoE/lm_head Host-ECB patch failed";
                    return false;
                }
            }
            const auto t_patch_end = std::chrono::steady_clock::now();
            out.patch_us_total += std::chrono::duration<double, std::micro>(t_patch_end - t_patch_beg).count();
            out.patch_sites_total += step_sites;

            // 1) Launch unbroken 1-layer Attention micro-chain (0 host breaks inside chain).
            if (!backend_.launch_async_fn(bs.attn_chain.prepared, err) ||
                !backend_.wait_chain_fn(cfg_.chain_timeout_ms, err)) {
                return false;
            }
            ++out.chains_launched;
            out.tpc_ops_executed += bs.attn_chain.tpc_op_count;
            out.mme_ops_executed += bs.attn_chain.mme_op_count;

            // 2) TP4 AllReduce of Attention output (Direct-PCIe Fast-AR for R <= 8, RoCEv2 for R >= 16).
            if (bs.uses_fast_ar) {
                if (!fast_ar_.allreduce_bf16(ar_elems, cfg_.fast_ar_spin_limit, err)) return false;
                ++out.fast_ar_calls;
            } else {
                if (!roce_ar_(ws_.comm_tx_hbm_va, ws_.comm_rx_hbm_va, ar_bytes, err)) return false;
                ++out.roce_ar_calls;
            }

            // 3) Launch unbroken FFN + Final-Norm + Vocab-Sharded LM-Head + Argmax micro-chain.
            if (!bs.use_routed_moe) {
                if (!backend_.launch_async_fn(bs.ffn_lm_chain.prepared, err) ||
                    !backend_.wait_chain_fn(cfg_.chain_timeout_ms, err)) {
                    return false;
                }
                ++out.chains_launched;
                out.tpc_ops_executed += bs.ffn_lm_chain.tpc_op_count;
                out.mme_ops_executed += bs.ffn_lm_chain.mme_op_count;
            } else {
                if (!backend_.launch_async_fn(bs.ffn_moe_chain.prepared, err) ||
                    !backend_.wait_chain_fn(cfg_.chain_timeout_ms, err)) {
                    return false;
                }
                ++out.chains_launched;
                out.tpc_ops_executed += bs.ffn_moe_chain.tpc_op_count;
                out.mme_ops_executed += bs.ffn_moe_chain.mme_op_count;

                if (bs.uses_fast_ar) {
                    if (!fast_ar_.allreduce_bf16(ar_elems, cfg_.fast_ar_spin_limit, err)) return false;
                    ++out.fast_ar_calls;
                } else {
                    if (!roce_ar_(ws_.comm_tx_hbm_va, ws_.comm_rx_hbm_va, ar_bytes, err)) return false;
                    ++out.roce_ar_calls;
                }

                if (!backend_.launch_async_fn(bs.lm_head_chain.prepared, err) ||
                    !backend_.wait_chain_fn(cfg_.chain_timeout_ms, err)) {
                    return false;
                }
                ++out.chains_launched;
                out.tpc_ops_executed += bs.lm_head_chain.tpc_op_count;
                out.mme_ops_executed += bs.lm_head_chain.mme_op_count;
            }

            // 4) Lock-free 4-rank cross-shard global argmax merge -> next step's drafted tokens.
            out.draft_tokens[step].assign(req.rows, 0);
            if (!argmax_handle_.merge_global_argmax(step, req.rows, out.draft_tokens[step].data(),
                                                    cfg_.fast_ar_spin_limit, err)) {
                return false;
            }
            out.draft_tap_vas[step] = ws_.draft_tap_slots_va[step];

            // Advance autoregressive state for step k + 1 without rebuilding any chains.
            cur_tokens = out.draft_tokens[step];
            for (uint32_t r = 0u; r < req.rows; ++r) cur_kv_pos[r] += 1;
            cur_tap_va = ws_.draft_tap_slots_va[step];
            ++out.steps_executed;
        }

        out.host_breaks       = 0u;
        out.patch_us_per_step = (out.steps_executed > 0u) ? (out.patch_us_total / out.steps_executed) : 0.0;
        return true;
    }

    // Convenience alias matching `draft_k_steps` naming.
    bool draft_k_steps(const DirectMtpDraftRequest& req,
                       DirectMtpDraftResult& out,
                       std::string* err = nullptr) {
        return try_draft_k_steps(req, out, err);
    }

private:
    bool decline(std::string reason, std::string* err) {
        last_decline_reason_ = std::move(reason);
        if (err != nullptr) err->clear();
        return false;
    }

    bool compile_and_register_chain(const std::vector<::ge::ChainOpSpec>& ops,
                                    PatchedMtpHostEcbChain& out,
                                    std::string* err) {
        ::ge::ChainBuildOptions build_opts{};
        build_opts.enable_qman_compaction       = true;
        build_opts.enable_qman_delta_compaction = false; // Keep explicit tensor/MME base packets for O(1) Host-ECB patching

        ::ge::CompiledChainImages compiled{};
        if (!backend_.compile_fn(ops, build_opts, compiled, err)) return false;

        MtpEcbPatchTable pt{};
        if (!detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
                compiled.tpc_img, compiled.tpc_stat_chunks, compiled.tpc_eng_off_chunks,
                backend_.num_tpc, compiled.tpc_single_static, false, pt.tpc_sites, err)) {
            return false;
        }
        if (!detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
                compiled.mme_img, compiled.mme_stat_chunks, compiled.mme_eng_off_chunks,
                backend_.num_mme, compiled.mme_single_static, true, pt.mme_sites, err)) {
            return false;
        }

        PatchedMtpHostEcbChain ch{};
        ch.patches       = std::move(pt);
        ch.op_count      = static_cast<uint32_t>(ops.size());
        ch.tpc_op_count  = compiled.tpc_op_count;
        ch.mme_op_count  = compiled.mme_op_count;
        ch.barrier_count = 0u;
        for (const auto& op : ops) {
            if (op.wait_sob_mask != 0u) ++ch.barrier_count;
        }

        ch.prepared.owner_scal         = backend_.owner_scal;
        ch.prepared.owner_instance_id  = backend_.owner_instance_id;
        ch.prepared.kernel_epoch       = backend_.kernel_epoch;
        ch.prepared.op_count           = ch.op_count;
        ch.prepared.tpc_op_count       = ch.tpc_op_count;
        ch.prepared.mme_op_count       = ch.mme_op_count;
        ch.prepared.tpc_stat_chunks    = compiled.tpc_stat_chunks;
        ch.prepared.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
        ch.prepared.tpc_single_static  = compiled.tpc_single_static;
        ch.prepared.mme_stat_chunks    = compiled.mme_stat_chunks;
        ch.prepared.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
        ch.prepared.mme_single_static  = compiled.mme_single_static;

        if (!compiled.tpc_img.empty()) {
            const HostEcbSlice sl = host_ecb_.alloc(compiled.tpc_img.size());
            if (!sl.valid()) {
                if (err != nullptr) *err = "DirectMtpEngine Host-ECB arena exhausted (TPC)";
                return false;
            }
            std::memcpy(sl.host_ptr, compiled.tpc_img.data(), compiled.tpc_img.size());
            ch.tpc_host_ptr               = sl.host_ptr;
            ch.prepared.tpc_exec_dev_va   = sl.dev_va;
            ch.prepared.tpc_dyn_core_addr = sl.core_addr;
            ch.prepared.tpc_image_bytes   = static_cast<uint32_t>(compiled.tpc_img.size());
        }
        if (!compiled.mme_img.empty()) {
            const HostEcbSlice sl = host_ecb_.alloc(compiled.mme_img.size());
            if (!sl.valid()) {
                if (err != nullptr) *err = "DirectMtpEngine Host-ECB arena exhausted (MME)";
                return false;
            }
            std::memcpy(sl.host_ptr, compiled.mme_img.data(), compiled.mme_img.size());
            ch.mme_host_ptr               = sl.host_ptr;
            ch.prepared.mme_exec_dev_va   = sl.dev_va;
            ch.prepared.mme_dyn_core_addr = sl.core_addr;
            ch.prepared.mme_image_bytes   = static_cast<uint32_t>(compiled.mme_img.size());
        }

        ch.valid = ch.prepared.valid();
        out      = std::move(ch);
        return out.valid;
    }

    bool prepare_bucket(uint32_t rows, const DirectMtpMmeBank& mb, std::string* err) {
        if (!mb.mla_bf16_invariant_ok()) {
            if (err != nullptr) *err = "DirectMtpEngine BF16 MLA invariant violated (BANZ_DSV41_MME_ATTN_FP8=0)";
            return false;
        }

        DirectMtpBucketState bs{};
        bs.rows           = rows;
        bs.uses_fast_ar   = direct_mtp_uses_fast_ar(rows);
        bs.use_routed_moe = cfg_.use_routed_moe;

        if (!DirectMtpSramLayout::build(backend_.sram_base, backend_.sram_bytes, rows, dims_,
                                        bs.sram, cfg_.argmax_parts, err)) {
            return false;
        }

        const uint64_t comm_tx = bs.uses_fast_ar ? fast_ar_.send_dev_va : ws_.comm_tx_hbm_va;
        const uint64_t comm_rx = bs.uses_fast_ar ? fast_ar_.recv_dev_va : ws_.comm_rx_hbm_va;

        const auto attn_ops = detail_mtp_dag::build_mtp_attn_chain_ops(
            rows, dims_, bs.sram, kernels_, mb, weights_, ws_, comm_tx);
        if (!compile_and_register_chain(attn_ops, bs.attn_chain, err)) return false;

        if (!bs.use_routed_moe) {
            const auto ffn_lm_ops = detail_mtp_dag::build_mtp_ffn_lm_chain_ops(
                rows, rank_, cfg_.argmax_parts, dims_, bs.sram, kernels_, mb, weights_, ws_, comm_rx);
            if (!compile_and_register_chain(ffn_lm_ops, bs.ffn_lm_chain, err)) return false;
        } else {
            const auto ffn_moe_ops = detail_mtp_dag::build_mtp_ffn_moe_chain_ops(
                rows, rank_, dims_, bs.sram, kernels_, mb, weights_, ws_, comm_rx, comm_tx);
            if (!compile_and_register_chain(ffn_moe_ops, bs.ffn_moe_chain, err)) return false;

            const auto lm_ops = detail_mtp_dag::build_mtp_lm_head_chain_ops(
                rows, rank_, cfg_.argmax_parts, dims_, bs.sram, kernels_, mb, weights_, ws_, comm_rx);
            if (!compile_and_register_chain(lm_ops, bs.lm_head_chain, err)) return false;
        }

        bs.ready = true;
        buckets_.emplace(rows, std::move(bs));
        return true;
    }

    DirectMtpConfig                                      cfg_{};
    DirectMtpDims                                        dims_{};
    DirectDecodeBackend                                  backend_{};
    DirectMtpKernelBank                                  kernels_{};
    std::unordered_map<uint32_t, DirectMtpMmeBank>       mme_banks_{};
    DirectMtpLayerWeights                                weights_{};
    DirectMtpWorkspaceVas                                ws_{};
    DirectPcieFastArHandle                               fast_ar_{};
    DirectMtpArgmaxHandle                                argmax_handle_{};
    DirectMtpRoceArFn                                    roce_ar_{};
    HostEcbArena                                         host_ecb_{};
    std::unordered_map<uint32_t, DirectMtpBucketState>   buckets_{};
    uint32_t                                             rank_ = 0u;
    bool                                                 initialized_ = false;
    std::string                                          last_decline_reason_;
};

} // namespace banz::dsv41::direct_mtp
