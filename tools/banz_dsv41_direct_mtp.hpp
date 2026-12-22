// SPDX-License-Identifier: Apache-2.0
#pragma once
// Native Unbroken-Chain Direct-SCAL MTP Drafter for DeepSeek V4.1 1214
// (`tools/banz_dsv41_direct_mtp.hpp`).
//
// Supports BOTH:
//   - Legacy 1-Layer Autoregressive DirectMTP (`num_mtp_layers == 1`, buckets `{1, 2, 4, 5, 6, 8, 16, 24}`).
//   - Native 3-Stage DSpark MTP Drafter (`num_mtp_layers == 3`, `kDirectMtpMaxLayers = 3u`):
//       * `MtpCommit` (`prepare_dspark_commit_bucket` + `execute_dspark_commit`):
//         1 unbroken Host-ECB chain (`tap_act_quant -> main_proj [15360->5120] -> main_norm ->
//         3x [qkv_a + kv_norm/RoPE/FQ + kv_win_write]`), buckets `{1, 4, 8, 16, 32, 64, 128}`,
//         Host-ECB patched per call (`tap_src_va`, `kv_pos`, `row_slots`, stage KV rings), zero host drains.
//       * `MtpDraft` (`prepare_dspark_draft_bucket` + `execute_dspark_draft`):
//         3 full stages (`mtp.0 -> mtp.1 -> mtp.2` with learned mHC Sinkhorn mixes, bidirectional `128+5`
//         BF16 MLA attention, shared + routed `E=128, topk=3` MoE) + `mtp_final_norm -> lm_head_shortlist ->
//         24-TPC on-device `topk64`, buckets `{5, 10, 15, 20, 30, 40}`, supporting `roce_ksob` `no_host_wait`
//         (`elide_ar_drain = true`) and compact per-shard top-64 HBM output (`rows * 64 * 8 B` = `2.5 KiB`
//         for 5 rows vs `5.2 MiB` full logits).
//
// Controls (opt-in; default OFF so existing serving & parity paths are untouched):
//   - BANZ_DSV41_DIRECT_MTP          : Master opt-in ("0" default, "1" enables direct MTP drafter).
//   - BANZ_DSV41_DIRECT_MTP_MAX_ROWS : Max padded row bucket eligible for 1-layer direct MTP drafting
//                                      (default 24; clamped to [1 .. 24]).
//   - BANZ_DSV41_DIRECT_MTP_AR_DRAIN : "1" restores host drain ahead of RoCE AllReduce (default "0":
//                                      `elide_ar_drain = true` when collective orders after chains).
//
// Proven Silicon Invariants Enforced by Construction:
//   - Strictly <= 47 MiB SRAM layout (256B-aligned, zero overlaps across all commit & draft buckets).
//   - MME attention QK and PV strictly BF16 (BANZ_DSV41_MME_ATTN_FP8=0); FP8 MLA templates fail closed.
//   - Fail-closed decline (`return false`, empty `err`) when disabled, unsupported bucket,
//     `world != 4`, missing weight/ELF VA, or unsupported topology.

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
// 1. Constants, Env Controls & 1-Layer / 3-Stage DSpark MTP Dimensions
// ============================================================================

inline constexpr std::string_view kEnvDirectMtp        = "BANZ_DSV41_DIRECT_MTP";
inline constexpr std::string_view kEnvDirectMtpMaxRows = "BANZ_DSV41_DIRECT_MTP_MAX_ROWS";
inline constexpr std::string_view kEnvDirectMtpArDrain = "BANZ_DSV41_DIRECT_MTP_AR_DRAIN";

inline constexpr uint32_t kDirectMtpWorldSize          = 4u;
inline constexpr uint32_t kDirectMtpNumLayers          = 1u;
inline constexpr uint32_t kDirectMtpMaxLayers          = 3u;
inline constexpr uint32_t kDirectMtpDSparkStages       = 3u;
inline constexpr uint32_t kDirectMtpDSparkTapCount     = 3u;
inline constexpr uint32_t kDirectMtpDSparkConcatHidden = 15360u;
inline constexpr uint32_t kDirectMtpDSparkExperts      = 128u;
inline constexpr uint32_t kDirectMtpDSparkLocalExperts = 32u;
inline constexpr uint32_t kDirectMtpDSparkTopK         = 3u;
inline constexpr uint32_t kDirectMtpDSparkWindow       = 128u;
inline constexpr uint32_t kDirectMtpDSparkRingSize     = 160u;
inline constexpr uint32_t kDirectMtpDSparkBlockSize    = 5u;
inline constexpr int32_t  kDirectMtpDSparkNoiseTokenId = 128799;
inline constexpr uint32_t kDirectMtpDSparkMarkovRank   = 256u;
inline constexpr uint32_t kDirectMtpDSparkTopk64       = 64u;
inline constexpr uint32_t kDirectMtpDSparkTopkPairBytes = 8u; // {int32_t id, float logit}
inline constexpr uint32_t kDirectMtpDSparkTopkWireBytes = 6u; // 2B BF16 + 4B I32 on-device
inline constexpr uint32_t kDirectMtpDSparkDefaultMaxDraftRows  = 40u;
inline constexpr uint32_t kDirectMtpDSparkDefaultMaxCommitRows = 128u;
inline constexpr uint32_t kDirectMtpDSparkCommitChainOps       = 14u; // 10 TPC + 4 MME
inline constexpr uint32_t kDirectMtpDSparkCommitTpcOps         = 10u;
inline constexpr uint32_t kDirectMtpDSparkCommitMmeOps         = 4u;
inline constexpr uint32_t kDirectMtpDSparkRmwCap               = 8u;
inline constexpr uint32_t kDirectMtpDSparkMaxExactK            = 16u;
inline constexpr uint32_t kDirectMtpDSparkPingPongKSram        = 16u;
inline constexpr uint32_t kDirectMtpDSparkRouteSlots           = 64u;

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

inline constexpr std::array<uint32_t, 7> kDirectMtpDSparkCommitBuckets = {
    1u, 4u, 8u, 16u, 32u, 64u, 128u
};

inline constexpr std::array<uint32_t, 6> kDirectMtpDSparkDraftBuckets = {
    5u, 10u, 15u, 20u, 30u, 40u
};

// Real verified Gaudi 2 TPC kernel ELF symbols (matching `kernels/src/` & `tpc_kernels/`).
struct DirectMtpKernelNames {
    static constexpr const char* kEmbeddingLookupBf16 = "embedding_lookup_bf16";
    static constexpr const char* kHcNormQ32Bf16       = "banz_dsv4_hc_norm_q32_bf16";
    static constexpr const char* kHcFusedFp8          = "banz_dsv4_dec_hc_fused_fp8";
    static constexpr const char* kHcSinkhornF32       = "mhc_sinkhorn_f32";
    static constexpr const char* kAttnGlueBf16        = "banz_dsv4_dec_attn_glue_bf16";
    static constexpr const char* kKvWriteBf16         = "banz_dsv41_kv_write_bf16";
    static constexpr const char* kDqPcieSendBf16      = "banz_dsv4_dec_dq_pcie_send_bf16";
    static constexpr const char* kSoftmaxSramBf16     = kDqPcieSendBf16; // Mode 1
    static constexpr const char* kMlaPvOqBf16         = "banz_dsv4_dec_mla_pv_oq_bf16";
    static constexpr const char* kKvPrepFusedBf16     = "banz_dsv4_kv_prep_fused_bf16";
    static constexpr const char* kBf16ToF8Row         = "banz_dsv4_bf16_to_f8_row";
    static constexpr const char* kSharedMidF8         = "banz_dsv4_shared_mid_f8";
    static constexpr const char* kRouterF32           = "banz_dsv4_router_f32";
    static constexpr const char* kRouteRmwI32         = "banz_dsv4_dec_route_rmw_i32";
    static constexpr const char* kRmw2OpF8            = "banz_dsv4_dec_rmw_2op_f8";
    static constexpr const char* kArgmaxPartF32       = "banz_dsv4_argmax_part_f32";
    static constexpr const char* kArgmaxFinishI32     = "argmax_finish_i32";
    static constexpr const char* kTopk64Bf16          = "banz_topk64_bf16";
    static constexpr const char* kTopk64FastBf16      = "banz_topk64_fast_bf16";
    static constexpr const char* kTopk64FastF32       = "banz_topk64_fast_f32";
};

// Matches `session.hpp::swz_weights_on()` polarity strictly ("1" == ON, unset/"0" == OFF).
inline bool direct_mtp_swz_weights_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_SWZ_WEIGHTS");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Opt-in toggle: `BANZ_DSV41_DIRECT_MTP=1` (default OFF = 0).
inline bool direct_mtp_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DIRECT_MTP");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Opt-out toggle (`BANZ_DSV41_DIRECT_MTP_AR_DRAIN=1`): force host drain before RoCE AllReduce.
inline bool direct_mtp_ar_drain_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DIRECT_MTP_AR_DRAIN");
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

inline constexpr bool is_dspark_commit_bucket(uint32_t rows,
                                              uint32_t max_rows = kDirectMtpDSparkDefaultMaxCommitRows) noexcept {
    if (rows == 0u || rows > max_rows) return false;
    for (uint32_t b : kDirectMtpDSparkCommitBuckets) {
        if (b == rows) return true;
    }
    return false;
}

inline constexpr uint32_t select_dspark_commit_bucket(uint32_t needed_rows,
                                                      uint32_t max_rows = kDirectMtpDSparkDefaultMaxCommitRows) noexcept {
    if (needed_rows == 0u || needed_rows > max_rows) return 0u;
    for (uint32_t b : kDirectMtpDSparkCommitBuckets) {
        if (b >= needed_rows && b <= max_rows) return b;
    }
    return 0u;
}

inline constexpr bool is_dspark_draft_bucket(uint32_t rows,
                                             uint32_t max_rows = kDirectMtpDSparkDefaultMaxDraftRows) noexcept {
    if (rows == 0u || rows > max_rows) return false;
    for (uint32_t b : kDirectMtpDSparkDraftBuckets) {
        if (b == rows) return true;
    }
    return false;
}

inline constexpr uint32_t select_dspark_draft_bucket(uint32_t needed_rows,
                                                     uint32_t max_rows = kDirectMtpDSparkDefaultMaxDraftRows) noexcept {
    if (needed_rows == 0u || needed_rows > max_rows) return 0u;
    for (uint32_t b : kDirectMtpDSparkDraftBuckets) {
        if (b >= needed_rows && b <= max_rows) return b;
    }
    return 0u;
}

inline constexpr size_t dspark_topk64_d2h_bytes(uint32_t rows) noexcept {
    return static_cast<size_t>(rows) * kDirectMtpDSparkTopk64 * kDirectMtpDSparkTopkPairBytes;
}

inline constexpr size_t dspark_topk64_wire_bytes(uint32_t rows) noexcept {
    return static_cast<size_t>(rows) * kDirectMtpDSparkTopk64 * kDirectMtpDSparkTopkWireBytes;
}

inline constexpr bool direct_mtp_uses_fast_ar(uint32_t rows) noexcept {
    return rows > 0u && rows <= kDirectMtpFastArMaxRows;
}

// Plans 24-TPC 128-aligned chunk split for `banz_topk64_fast_bf16` over `[vocab_local, rows]`.
inline void dspark_plan_topk64_chunks(uint32_t vocab_local,
                                      uint32_t rows,
                                      uint32_t& out_chunks,
                                      uint32_t& out_chunk_size,
                                      uint32_t num_tpcs = kDirectMtpDefaultTpcCores) noexcept {
    constexpr uint32_t kAlign = 128u;
    const uint32_t r          = std::max(1u, rows);
    const uint32_t tpcs       = std::max(1u, num_tpcs);
    if (vocab_local == 0u) {
        out_chunks     = 1u;
        out_chunk_size = kAlign;
        return;
    }
    uint32_t chunks = std::max(1u, tpcs / r);
    const uint32_t max_useful = std::max(1u, dd_ceil_div(vocab_local, kAlign));
    chunks = std::min(chunks, max_useful);
    const uint32_t raw_cs = dd_ceil_div(vocab_local, chunks);
    const uint32_t aligned_cs = std::max(kAlign, dd_ceil_div(raw_cs, kAlign) * kAlign);
    out_chunks     = std::max(1u, dd_ceil_div(vocab_local, aligned_cs));
    out_chunk_size = aligned_cs;
}

// Optional zero-drain on-card MoE backend selector for 3-stage DSpark DirectMTP.
enum class DirectMtpMoeBackend : uint8_t {
    kRmw2Op      = 0u, // Default RMW 2-op SWZ-0x100 FP4 MoE
    kInlineVmoe  = 1u, // Inline on-card MtpVmoe (0 host route drains)
    kEp4PingPong = 2u, // Device-QMAN Dual-Bank SRAM Ping-Pong (K_sram=16, 0 host route drains)
};

struct DirectMtpConfig {
    bool     enabled                  = false;
    uint32_t max_rows                 = kDirectMtpDefaultMaxRows;
    bool     use_routed_moe           = false; // 1-layer mode: false => 2 chains, true => 3 chains w/ routed MoE
    bool     use_host_ecb             = true;  // In-place Host-ECB patching (< 0.3 us/step)
    uint32_t argmax_parts             = kDirectMtpArgmaxParts;
    double   chain_timeout_ms         = 5000.0;
    uint64_t fast_ar_spin_limit       = 500000000ULL;
    // 3-Stage DSpark controls
    uint32_t dspark_max_draft_rows    = kDirectMtpDSparkDefaultMaxDraftRows;
    uint32_t dspark_max_commit_rows   = kDirectMtpDSparkDefaultMaxCommitRows;
    bool     drain_before_roce_ar     = false; // false => elide_ar_drain=true w/ roce_ksob no_host_wait
    bool     dspark_prefer_fast_ar    = false; // true => prefer Direct-PCIe Fast-AR over RoCE for rows <= 8
    bool     dspark_use_topk64        = true;  // On-device top-64 shortlist into small HBM buffer (FP32 preferred)
    bool     dspark_use_inline_hc     = true;  // Inline mHC Sinkhorn per stage (mtp.0..2)
    bool     dspark_use_routed_moe    = true;  // Real DSpark E=128 topk=3 routed MoE
    bool     dspark_shared_rank0_only = true;  // Default ON: skip redundant shared expert on ranks 1..3
    bool     swz_weights_verified     = false; // Fail-closed SWZ-0x100 contract: MUST be true for rmw_2op_f8
    uint32_t dspark_rmw_max_exact_k   = kDirectMtpDSparkMaxExactK;
    uint32_t dspark_pingpong_k_sram   = kDirectMtpDSparkPingPongKSram;
    DirectMtpMoeBackend dspark_moe_backend = DirectMtpMoeBackend::kRmw2Op;

    static DirectMtpConfig from_env() noexcept {
        DirectMtpConfig c{};
        c.enabled              = direct_mtp_on();
        c.max_rows             = direct_mtp_max_rows();
        c.drain_before_roce_ar = direct_mtp_ar_drain_on();
        c.swz_weights_verified = direct_mtp_swz_weights_on();
        return c;
    }
};

// DeepSeek V4.1 1214 MTP drafter topology & dimensions (1-layer legacy or 3-stage DSpark TP4).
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
    uint32_t moe_inter          = 2304u;
    uint32_t num_routed_experts = 384u;  // 128 for 3-stage DSpark (32 local/rank)
    uint32_t topk               = 6u;    // 3 for 3-stage DSpark
    uint32_t rope_dim           = 64u;
    uint32_t kv_ring            = 128u;  // 160 for 3-stage DSpark (>= 128 + 5)
    uint32_t kv_slots           = 1u;
    uint32_t window_buf_cap     = 256u;
    uint32_t max_rope_seq       = 131072u;
    // 3-Stage DSpark extensions
    uint32_t tap_count          = kDirectMtpDSparkTapCount;
    uint32_t concat_hidden      = kDirectMtpDSparkConcatHidden;
    uint32_t sliding_window     = kDirectMtpDSparkWindow;
    uint32_t draft_block_size   = kDirectMtpDSparkBlockSize;
    uint32_t markov_rank        = kDirectMtpDSparkMarkovRank;
    int32_t  noise_token_id     = kDirectMtpDSparkNoiseTokenId;
    float    rms_norm_eps       = 1.0e-20f;
    float    hc_rms_eps         = 1.0e-20f;
    float    hc_pre_eps         = 1.0e-6f;
    float    hc_sinkhorn_eps    = 1.0e-6f;
    float    hc_post_mult       = 2.0f;
    uint32_t hc_sinkhorn_iters  = 20u;
    float    softmax_scale      = 0.044194173824159216f; // 1 / sqrt(512)
    float    swiglu_limit       = 10.0f;
    float    gate_temp          = 1.0f;
    float    route_scale        = 1.5f;
    float    embed_scale        = 1.0f;

    static constexpr DirectMtpDims make_dspark_defaults() noexcept {
        DirectMtpDims d{};
        d.num_mtp_layers     = kDirectMtpDSparkStages;
        d.world_size         = kDirectMtpWorldSize;
        d.hidden_size        = 5120u;
        d.vocab_size         = 129280u;
        d.hc_mult            = 4u;
        d.num_local_heads    = 16u;
        d.head_dim           = 512u;
        d.q_lora_rank        = 1280u;
        d.kv_lora_rank       = 512u;
        d.qa_kv_dim          = 1792u;
        d.qb_dim             = 8192u;
        d.o_local_groups     = 2u;
        d.o_group_in         = 4096u;
        d.o_lora_rank        = 1024u;
        d.wob_in             = 2048u;
        d.shared_inter       = 2304u;
        d.moe_inter          = 2304u;
        d.num_routed_experts = kDirectMtpDSparkExperts;
        d.topk               = kDirectMtpDSparkTopK;
        d.kv_ring            = kDirectMtpDSparkRingSize;
        d.kv_slots           = 24u;
        d.window_buf_cap     = 256u;
        d.tap_count          = kDirectMtpDSparkTapCount;
        d.concat_hidden      = kDirectMtpDSparkConcatHidden;
        d.sliding_window     = kDirectMtpDSparkWindow;
        d.draft_block_size   = kDirectMtpDSparkBlockSize;
        d.markov_rank        = kDirectMtpDSparkMarkovRank;
        d.noise_token_id     = kDirectMtpDSparkNoiseTokenId;
        return d;
    }

    constexpr uint32_t vocab_local() const noexcept {
        return (world_size == 0u) ? 0u : dd_ceil_div(vocab_size, world_size);
    }

    constexpr uint32_t local_routed_experts() const noexcept {
        return (world_size == 0u) ? 0u : (num_routed_experts / world_size);
    }

    constexpr bool common_dims_valid() const noexcept {
        return world_size == kDirectMtpWorldSize &&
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

    constexpr bool supported_1layer_topology() const noexcept {
        return num_mtp_layers == kDirectMtpNumLayers && common_dims_valid();
    }

    constexpr bool supported_dspark_topology() const noexcept {
        return num_mtp_layers == kDirectMtpDSparkStages &&
               common_dims_valid() &&
               hc_mult == 4u &&
               tap_count == kDirectMtpDSparkTapCount &&
               concat_hidden == hidden_size * tap_count &&
               moe_inter > 0u && (moe_inter % 128u) == 0u &&
               num_routed_experts > 0u && (num_routed_experts % world_size) == 0u &&
               local_routed_experts() <= 128u &&
               topk > 0u && topk <= num_routed_experts &&
               sliding_window > 0u && draft_block_size > 0u &&
               kv_ring >= sliding_window + draft_block_size &&
               window_buf_cap >= kv_ring &&
               markov_rank > 0u;
    }

    constexpr bool supported_topology() const noexcept {
        return supported_1layer_topology() || supported_dspark_topology();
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
    kNone                = 0u,
    kTokenIdsAddr        = 1u,  // embedding_lookup_bf16 T1 (token_ids [R])
    kTapSrcAddr          = 2u,  // hnorm T0 (1-layer) or MtpCommit tap_act_quant T0 ([15360, R])
    kWinKvAddr           = 3u,  // 1-layer attn_glue M0 T7 + mla_qk/mla_pv MME B (preserves delta_b!)
    kKvPosAddr           = 4u,  // attn_glue M0/M1 + kv_write + mla_pv_oq + route_rmw (positions [R])
    kWinMaskAddr         = 5u,  // dq_pcie_send M1 T2 (window/bidirectional 128+5 mask)
    kDraftOutTapAddr     = 6u,  // 1-layer ffn_lm dq_pcie_send M0 T4 + mtp_final_norm T0
    kDraftOutMaxAddr     = 7u,  // 1-layer argmax_part T1 + argmax_finish T0
    kDraftOutIdxAddr     = 8u,  // 1-layer argmax_part T2 + argmax_finish T1
    kDraftOutNanAddr     = 9u,  // 1-layer argmax_part T3 + argmax_finish T2
    kDraftOutTokAddr     = 10u, // 1-layer argmax_finish T3
    kKvPosSrf            = 11u, // attn_chain dq_pcie_send M0 SRF4 (step kv_pos tag)
    kSeqLenSrf           = 12u, // ffn_lm_chain dq_pcie_send M0 SRF4 (step seq_len tag)
    kTokenIdSrf          = 13u, // optional scalar token_id SRF tag
    kDraftOutSlotSrf     = 14u, // optional scalar draft_out_slot SRF tag
    // 3-Stage DSpark patch tags
    kRowSlotsAddr        = 15u, // row_slots [R] I32 for kv_write_bf16 & attn_glue M0
    kStage0WinKvAddr     = 16u, // mtp.0 KV ring VA (preserves MME delta_b)
    kStage1WinKvAddr     = 17u, // mtp.1 KV ring VA (preserves MME delta_b)
    kStage2WinKvAddr     = 18u, // mtp.2 KV ring VA (preserves MME delta_b)
    kTopk64ValsAddr      = 19u, // per-shard top-64 BF16 logits HBM output [64, R]
    kTopk64IdsAddr       = 20u, // per-shard top-64 global I32 token IDs HBM output [64, R]
    kDSparkLogitsAddr    = 21u, // optional full FP32 logits HBM output [vocab_local, R]
    kFp4Pk13Addr         = 22u, // stage routed MoE w13 packed FP4 VA
    kFp4St13Addr         = 23u, // stage routed MoE w13 UE8M0 scales VA
    kFp4Cc13Addr         = 24u, // stage routed MoE w13 c_code VA
    kFp4Cs13Addr         = 25u, // stage routed MoE w13 c_scale VA
    kFp4Pk2Addr          = 26u, // stage routed MoE w2 packed FP4 VA
    kFp4St2Addr          = 27u, // stage routed MoE w2 UE8M0 scales VA
    kFp4Cc2Addr          = 28u, // stage routed MoE w2 c_code VA
    kFp4Cs2Addr          = 29u, // stage routed MoE w2 c_scale VA
    kSharedDownScaleAddr = 30u, // stage shared_down per-channel scale VA
    kCommTxAddr          = 31u, // stage RMW-MoE Mode 2 epilogue destination VA
    kRmwMetaAddr         = 32u, // stage RMW-MoE chunked meta table VA (supports offset chunks!)
    kRmwWeightAddr       = 33u, // stage RMW-MoE chunked weight table VA (supports offset chunks!)
    kPerExpertFp4        = 34u, // per-expert .bnzw w1/w3/w2 packed FP4 & UE8M0 scale VAs (slot + kind)
    kCount               = 35u,
};

inline constexpr MtpEcbPatchTag dspark_stage_kv_tag(uint32_t stage) noexcept {
    switch (stage) {
    case 0u: return MtpEcbPatchTag::kStage0WinKvAddr;
    case 1u: return MtpEcbPatchTag::kStage1WinKvAddr;
    case 2u: return MtpEcbPatchTag::kStage2WinKvAddr;
    default: return MtpEcbPatchTag::kNone;
    }
}

inline constexpr uint64_t kMtpEcbSentinelVaBase          = 0x0000D57A00000000ULL;
inline constexpr uint64_t kMtpEcbSentinelVaStride        = 0x0000000010000000ULL; // 256 MiB spacing
inline constexpr uint64_t kMtpEcbSentinelMaxDelta        = 0x0000000004000000ULL; // 64 MiB MME addend window
inline constexpr uint64_t kMtpEcbPerExpertSentinelBase   = 0x0000D57C00000000ULL; // Disjoint per-expert VA range
inline constexpr uint64_t kMtpEcbPerExpertSentinelStride = 0x0000000001000000ULL; // 16 MiB spacing
inline constexpr uint64_t kMtpEcbPerExpertMaxDelta       = 0x0000000000400000ULL; // 4 MiB addend window
inline constexpr uint32_t kMtpEcbSentinelSrfBase         = 0x5E720000u;

inline constexpr uint64_t make_mtp_sentinel_va(MtpEcbPatchTag tag) noexcept {
    return kMtpEcbSentinelVaBase + static_cast<uint64_t>(tag) * kMtpEcbSentinelVaStride;
}

inline constexpr uint64_t make_mtp_per_expert_sentinel_va(uint32_t rel_slot, PerExpertFp4Kind kind) noexcept {
    return kMtpEcbPerExpertSentinelBase +
           (static_cast<uint64_t>(rel_slot) * static_cast<uint64_t>(PerExpertFp4Kind::kCount) +
            static_cast<uint64_t>(kind)) *
               kMtpEcbPerExpertSentinelStride;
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
    uint8_t        exp_slot  = 0u;  // Relative tile slot [0..kDirectMtpDSparkMaxExactK-1] for kPerExpertFp4
    uint8_t        exp_kind  = 0u;  // PerExpertFp4Kind for kPerExpertFp4
};

struct MtpEcbPatchValues {
    static constexpr size_t kN     = static_cast<size_t>(MtpEcbPatchTag::kCount);
    static constexpr size_t kKinds = static_cast<size_t>(PerExpertFp4Kind::kCount);
    std::array<uint64_t, kN>                       va{};
    std::array<uint32_t, kN>                       srf{};
    std::array<bool, kN>                           has{};
    std::array<const uint64_t*, kKinds>            per_expert_vas{};
    uint32_t                                       per_expert_count = 0u;
    std::array<int32_t, kDirectMtpDSparkMaxExactK> slot_eids{};
    uint32_t                                       num_slot_eids = 0u;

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
    void set_per_expert_tables(const uint64_t* w1_pk, const uint64_t* w1_st,
                               const uint64_t* w3_pk, const uint64_t* w3_st,
                               const uint64_t* w2_pk, const uint64_t* w2_st,
                               uint32_t n_local) noexcept {
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW1Pk)] = w1_pk;
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW1St)] = w1_st;
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW3Pk)] = w3_pk;
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW3St)] = w3_st;
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW2Pk)] = w2_pk;
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW2St)] = w2_st;
        per_expert_count = n_local;
        has[static_cast<size_t>(MtpEcbPatchTag::kPerExpertFp4)] =
            (w1_pk != nullptr && w1_st != nullptr && w3_pk != nullptr &&
             w3_st != nullptr && w2_pk != nullptr && w2_st != nullptr && n_local > 0u);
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
                uint64_t base_va = vals.va[tidx];
                if (site.tag == MtpEcbPatchTag::kPerExpertFp4) {
                    if (site.exp_slot >= vals.num_slot_eids ||
                        site.exp_kind >= MtpEcbPatchValues::kKinds ||
                        vals.per_expert_vas[site.exp_kind] == nullptr) {
                        return false;
                    }
                    const int32_t eid = vals.slot_eids[site.exp_slot];
                    if (eid < 0 || static_cast<uint32_t>(eid) >= vals.per_expert_count) {
                        return false;
                    }
                    base_va = vals.per_expert_vas[site.exp_kind][static_cast<uint32_t>(eid)];
                    if (base_va == 0ULL) return false;
                }
                const uint64_t eff = static_cast<uint64_t>(static_cast<int64_t>(base_va) + site.addend);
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

inline bool match_va_sentinel_ex(uint64_t observed,
                                 MtpEcbPatchTag& out_tag,
                                 int64_t& out_addend,
                                 uint8_t& out_slot,
                                 uint8_t& out_kind) noexcept {
    out_slot = 0u;
    out_kind = 0u;
    for (uint16_t t = 1u; t < static_cast<uint16_t>(MtpEcbPatchTag::kPerExpertFp4); ++t) {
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
    constexpr uint32_t kTotalPerExp =
        kDirectMtpDSparkMaxExactK * static_cast<uint32_t>(PerExpertFp4Kind::kCount);
    const int64_t rel = static_cast<int64_t>(observed) - static_cast<int64_t>(kMtpEcbPerExpertSentinelBase);
    if (rel >= -static_cast<int64_t>(kMtpEcbPerExpertMaxDelta)) {
        const uint64_t shifted = static_cast<uint64_t>(rel + static_cast<int64_t>(kMtpEcbPerExpertMaxDelta));
        const uint64_t idx     = shifted / kMtpEcbPerExpertSentinelStride;
        if (idx < kTotalPerExp) {
            const uint64_t sent = kMtpEcbPerExpertSentinelBase + idx * kMtpEcbPerExpertSentinelStride;
            const int64_t  diff = static_cast<int64_t>(observed) - static_cast<int64_t>(sent);
            if (diff >= -static_cast<int64_t>(kMtpEcbPerExpertMaxDelta) &&
                diff <= static_cast<int64_t>(kMtpEcbPerExpertMaxDelta)) {
                out_tag    = MtpEcbPatchTag::kPerExpertFp4;
                out_addend = diff;
                out_slot   = static_cast<uint8_t>(idx / static_cast<uint64_t>(PerExpertFp4Kind::kCount));
                out_kind   = static_cast<uint8_t>(idx % static_cast<uint64_t>(PerExpertFp4Kind::kCount));
                return true;
            }
        }
    }
    return false;
}

inline bool match_va_sentinel(uint64_t observed, MtpEcbPatchTag& out_tag, int64_t& out_addend) noexcept {
    uint8_t sl = 0u, kd = 0u;
    return match_va_sentinel_ex(observed, out_tag, out_addend, sl, kd);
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
                uint8_t eslot = 0u, ekind = 0u;
                if (match_va_sentinel_ex(va, tag, addend, eslot, ekind)) {
                    out_sites.push_back(MtpEcbPatchSite{tag, pending_lo_off, abs_pos, addend, false, eslot, ekind});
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
                uint8_t eslot = 0u, ekind = 0u;
                if (match_va_sentinel_ex(va, tag, addend, eslot, ekind)) {
                    out_sites.push_back(MtpEcbPatchSite{tag, pending_lo_off, data_abs, addend, false, eslot, ekind});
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
                        out_sites.push_back(MtpEcbPatchSite{tag, off, kDirectMtpInvalidOffset, 0LL, true, 0u, 0u});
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
                    uint8_t eslot = 0u, ekind = 0u;
                    if (match_va_sentinel_ex(va, tag, addend, eslot, ekind)) {
                        out_sites.push_back(MtpEcbPatchSite{tag, off, off + 4u, addend, false, eslot, ekind});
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
    DirectDecodeKernelEntry kv_prep_fused_bf16{}; // banz_dsv4_kv_prep_fused_bf16 (Mode 1 BF16 o_a inv-RoPE + Q32)
    DirectDecodeKernelEntry bf16_to_f8_row{};
    DirectDecodeKernelEntry shared_mid_f8{};
    DirectDecodeKernelEntry argmax_part_f32{};
    DirectDecodeKernelEntry argmax_finish_i32{};
    // Optional routed-MoE kernels (required when routed MoE is enabled)
    DirectDecodeKernelEntry router_f32{};
    DirectDecodeKernelEntry route_rmw_i32{};
    // 3-Stage DSpark kernels
    DirectDecodeKernelEntry hc_sinkhorn_f32{}; // mhc_sinkhorn_f32 (7T, 5 SRF)
    DirectDecodeKernelEntry kv_write_bf16{};   // banz_dsv41_kv_write_bf16 (5T, 2 SRF)
    DirectDecodeKernelEntry rmw_2op_f8{};      // banz_dsv4_dec_rmw_2op_f8 (15T, 7 SRF)
    DirectDecodeKernelEntry topk64_bf16{};     // banz_topk64_fast_bf16 / banz_topk64_bf16 (4T, 7 SRF, BF16 fallback)
    DirectDecodeKernelEntry topk64_f32{};      // banz_topk64_fast_f32 (4T, 7 SRF, exact FP32 preferred)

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

    bool dspark_commit_complete() const noexcept {
        return bf16_to_f8_row.valid() &&
               hc_norm_q32_bf16.valid() &&
               attn_glue_bf16.valid() &&
               kv_write_bf16.valid();
    }

    bool dspark_draft_complete(bool need_routed_moe = true,
                               bool need_inline_hc = true,
                               bool use_topk64 = true,
                               bool need_oa_fp8 = true,
                               bool need_oa_bf16 = false,
                               bool need_rmw_kernel = true) const noexcept {
        const bool base_ok =
            embedding_lookup_bf16.valid() &&
            hc_norm_q32_bf16.valid() &&
            hc_fused_fp8.valid() &&
            attn_glue_bf16.valid() &&
            dq_pcie_send_bf16.valid() &&
            (!need_oa_fp8 || mla_pv_oq_bf16.valid()) &&
            (!need_oa_bf16 || kv_prep_fused_bf16.valid()) &&
            bf16_to_f8_row.valid() &&
            shared_mid_f8.valid();
        if (!base_ok) return false;
        if (need_inline_hc && !hc_sinkhorn_f32.valid()) return false;
        if (need_routed_moe && need_rmw_kernel &&
            (!router_f32.valid() || !route_rmw_i32.valid() || !rmw_2op_f8.valid())) {
            return false;
        }
        if (use_topk64 && !topk64_f32.valid() && !topk64_bf16.valid()) return false;
        return true;
    }
};

struct DirectMtpMmeBank {
    ::ge::MmeDescriptorTemplate eh_proj{};                // 1-layer: [R, 2*H] x [H, 2*H]^T FP8_143
    ::ge::MmeDescriptorTemplate qkv_a{};                  // [R, H] x [1792, H]^T FP8_143
    ::ge::MmeDescriptorTemplate q_b{};                    // [R, 1280] x [8192, 1280]^T FP8_143
    ::ge::MmeDescriptorTemplate mla_qk_w256_bf16{};       // [16*R, 512] x [W, 512]^T STRICTLY BF16 in (W=160 or 256)
    ::ge::MmeDescriptorTemplate mla_qk_w256_f32{};        // Preferred: [16*R, 512] x [W, 512]^T BF16 -> FP32 scores
    ::ge::MmeDescriptorTemplate mla_pv_w256_bf16{};       // [16*R, W] x [512, W]^T STRICTLY BF16 -> FP32
    ::ge::MmeDescriptorTemplate o_a{};                    // [R, 4096] x [1024, 4096]^T FP8_143
    ::ge::MmeDescriptorTemplate o_b{};                    // [R, 2048] x [H, 2048]^T FP8_143
    ::ge::MmeDescriptorTemplate shared_up{};              // [R, H] x [4608, H]^T FP8_143
    ::ge::MmeDescriptorTemplate shared_down{};            // [R, 2304] x [H, 2304]^T FP8_143
    ::ge::MmeDescriptorTemplate lm_head_bf16{};           // [R, H] x [vocab_local, H]^T BF16 -> FP32
    // Optional router MME for routed-MoE mode
    ::ge::MmeDescriptorTemplate router_bf16{};            // [R, H] x [E, H]^T BF16 -> FP32
    // 3-Stage DSpark templates
    ::ge::MmeDescriptorTemplate main_proj{};              // Commit: [R, 15360] x [5120, 15360]^T FP8_143 -> BF16
    ::ge::MmeDescriptorTemplate hc_proj_bf16{};           // Draft mHC: [24, 20480] x [R, 20480]^T BF16 -> FP32
    ::ge::MmeDescriptorTemplate o_a_bf16{};               // Optional BF16 o_a 2-group BGEMM
    ::ge::MmeDescriptorTemplate moe_w13_cap8{};           // Routed MoE: [8, H] x [2*I, H]^T FP8_143 -> BF16
    ::ge::MmeDescriptorTemplate moe_w2_cap8{};            // Routed MoE: [8, I] x [H, I]^T FP8_143 -> BF16
    ::ge::MmeDescriptorTemplate lm_head_shortlist_bf16{}; // BF16 fallback: [R, H] x [vocab_local, H]^T BF16 -> BF16
    ::ge::MmeDescriptorTemplate lm_head_shortlist_f32{};  // Gold FP32 preferred: [R, H] x [vocab_local, H]^T BF16 -> FP32

    static bool tmpl_ready(const ::ge::MmeDescriptorTemplate& t) noexcept {
        return t.key.m > 0u && t.key.k > 0u && t.key.n > 0u;
    }

    bool has_mla_qk_f32() const noexcept {
        return tmpl_ready(mla_qk_w256_f32) &&
               mla_qk_w256_f32.key.dtype == ::ge::MmeDType::BF16 &&
               mla_qk_w256_f32.key.out_dtype == ::ge::MmeDType::FP32;
    }

    const ::ge::MmeDescriptorTemplate& active_mla_qk() const noexcept {
        return has_mla_qk_f32() ? mla_qk_w256_f32 : mla_qk_w256_bf16;
    }

    bool active_mla_qk_is_f32() const noexcept {
        const auto& qk = active_mla_qk();
        return tmpl_ready(qk) && qk.key.out_dtype == ::ge::MmeDType::FP32;
    }

    uint32_t active_mla_win_width() const noexcept {
        const auto& qk = active_mla_qk();
        return tmpl_ready(qk) ? qk.key.n : 0u;
    }

    bool has_shortlist_f32() const noexcept {
        return tmpl_ready(lm_head_shortlist_f32) &&
               lm_head_shortlist_f32.key.dtype == ::ge::MmeDType::BF16 &&
               lm_head_shortlist_f32.key.out_dtype == ::ge::MmeDType::FP32;
    }

    bool has_shortlist_bf16() const noexcept {
        return tmpl_ready(lm_head_shortlist_bf16) &&
               lm_head_shortlist_bf16.key.dtype == ::ge::MmeDType::BF16 &&
               lm_head_shortlist_bf16.key.out_dtype == ::ge::MmeDType::BF16;
    }

    // Proven silicon invariant: MME attention QK and PV MUST be BF16 inputs (BANZ_DSV41_MME_ATTN_FP8=0),
    // and QK N width must match PV K width (160 or 256).
    bool mla_bf16_invariant_ok() const noexcept {
        if (tmpl_ready(mla_qk_w256_f32) && mla_qk_w256_f32.key.dtype != ::ge::MmeDType::BF16) return false;
        if (tmpl_ready(mla_qk_w256_bf16) && mla_qk_w256_bf16.key.dtype != ::ge::MmeDType::BF16) return false;
        const auto& qk = active_mla_qk();
        return tmpl_ready(qk) &&
               tmpl_ready(mla_pv_w256_bf16) &&
               qk.key.dtype == ::ge::MmeDType::BF16 &&
               mla_pv_w256_bf16.key.dtype == ::ge::MmeDType::BF16 &&
               qk.key.n == mla_pv_w256_bf16.key.k;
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

    bool dspark_commit_ready() const noexcept {
        return tmpl_ready(main_proj) && tmpl_ready(qkv_a);
    }

    bool dspark_draft_ready(bool need_routed_moe = true,
                            bool need_inline_hc = true,
                            bool use_topk64 = true,
                            bool need_rmw_mme = true) const noexcept {
        const bool ok =
            tmpl_ready(qkv_a) &&
            tmpl_ready(q_b) &&
            mla_bf16_invariant_ok() &&
            (tmpl_ready(o_a) || tmpl_ready(o_a_bf16)) &&
            tmpl_ready(o_b) &&
            tmpl_ready(shared_up) &&
            tmpl_ready(shared_down);
        if (!ok) return false;
        if (need_inline_hc && !tmpl_ready(hc_proj_bf16)) return false;
        if (need_routed_moe && need_rmw_mme &&
            (!tmpl_ready(router_bf16) || !tmpl_ready(moe_w13_cap8) || !tmpl_ready(moe_w2_cap8))) {
            return false;
        }
        if (use_topk64) {
            return has_shortlist_f32() || has_shortlist_bf16();
        }
        return tmpl_ready(lm_head_bf16) &&
               lm_head_bf16.key.dtype == ::ge::MmeDType::BF16 &&
               lm_head_bf16.key.out_dtype == ::ge::MmeDType::FP32;
    }
};

struct DirectMtpLayerWeights {
    // 1-layer prologue: embed + eh_proj (unused per-stage in 3-stage DSpark)
    uint64_t embed_table_va   = 0ULL; // BF16 [H, V]
    uint64_t enorm_va         = 0ULL; // BF16 [H]
    uint64_t hnorm_va         = 0ULL; // BF16 [H]
    uint64_t eh_proj_w_va     = 0ULL; // FP8_143 [H, 2*H]
    uint64_t eh_proj_s_va     = 0ULL; // FP32 [H]

    // Per-stage mHC Sinkhorn weights (3-stage DSpark)
    uint64_t hc_attn_fn_va    = 0ULL; // BF16 [24, 20480]
    uint64_t hc_attn_scale_va = 0ULL; // FP32 [3]
    uint64_t hc_attn_base_va  = 0ULL; // FP32 [24]
    uint64_t hc_ffn_fn_va     = 0ULL; // BF16 [24, 20480]
    uint64_t hc_ffn_scale_va  = 0ULL; // FP32 [3]
    uint64_t hc_ffn_base_va   = 0ULL; // FP32 [24]

    // Stage MLA attention
    uint64_t attn_norm_va     = 0ULL; // BF16 [H]
    uint64_t q_norm_va        = 0ULL; // BF16 [1280]
    uint64_t kv_norm_va       = 0ULL; // BF16 [512]
    uint64_t attn_sink_va     = 0ULL; // FP32 [16]
    uint64_t qkv_a_w_va       = 0ULL; // FP8_143 [1792, H]
    uint64_t qkv_a_s_va       = 0ULL; // FP32 [1792]
    uint64_t q_b_w_va         = 0ULL; // FP8_143 [8192, 1280]
    uint64_t q_b_s_va         = 0ULL; // FP32 [8192]
    uint64_t o_a_w_va         = 0ULL; // FP8_143 or BF16 [1024, 4096]
    uint64_t o_a_s_va         = 0ULL; // FP32 [2048] (required when o_a_is_fp8 == true)
    bool     o_a_is_fp8       = true; // false => BF16 attn.wo_a.weight
    uint64_t o_b_w_va         = 0ULL; // FP8_143 [H, 2048]
    uint64_t o_b_s_va         = 0ULL; // FP32 [H]

    // Stage FFN / Shared expert + Routed MoE (`E=128, topk=3`, 32 local experts/rank for DSpark)
    uint64_t ffn_norm_va      = 0ULL; // BF16 [H]
    uint64_t shared_up_w_va   = 0ULL; // FP8_143 [4608, H]
    uint64_t shared_up_s_va   = 0ULL; // FP32 [4608]
    uint64_t shared_down_w_va = 0ULL; // FP8_143 [H, 2304]
    uint64_t shared_down_s_va = 0ULL; // FP32 [H]
    uint64_t gate_weight_va   = 0ULL; // BF16 [E, H]
    uint64_t gate_bias_va     = 0ULL; // FP32 [E]
    uint64_t gate_bias_vl_va  = 0ULL; // Optional FP32 [E] (aliases gate_bias_va when 0)

    // Stage EP4 local routed MXFP4 SWZ-0x100 weights (32 local experts for DSpark E=128)
    uint32_t expert_start_idx   = 0u;
    uint32_t local_n_experts    = kDirectMtpDSparkLocalExperts;
    bool     fp4_contiguous_w13 = true;
    uint32_t fp4_w13_stride     = 0u;
    uint32_t fp4_s13_stride     = 0u;
    uint32_t fp4_w2_stride      = 0u;
    uint32_t fp4_s2_stride      = 0u;
    uint64_t fp4_pk13_va        = 0ULL;
    uint64_t fp4_st13_va        = 0ULL;
    uint64_t fp4_cc13_va        = 0ULL;
    uint64_t fp4_cs13_va        = 0ULL;
    uint64_t fp4_pk2_va         = 0ULL;
    uint64_t fp4_st2_va         = 0ULL;
    uint64_t fp4_cc2_va         = 0ULL;
    uint64_t fp4_cs2_va         = 0ULL;
    std::array<uint64_t, 128> w1_pk_va{};
    std::array<uint64_t, 128> w1_st_va{};
    std::array<uint64_t, 128> w3_pk_va{};
    std::array<uint64_t, 128> w3_st_va{};
    std::array<uint64_t, 128> w2_pk_va{};
    std::array<uint64_t, 128> w2_st_va{};

    // 1-layer epilogue: final RMSNorm + vocab-sharded lm_head
    uint64_t final_norm_va    = 0ULL; // BF16 [H]
    uint64_t lm_head_w_va     = 0ULL; // BF16 [vocab_local, H]

    // Per-stage KV ring base & metadata
    uint64_t win_kv_base_va      = 0ULL; // Base VA of `[512, kv_ring, 1, kv_slots]` KV ring
    uint32_t kv_ring             = 128u;
    uint32_t kv_slots            = 1u;
    uint32_t kv_slot_elem_stride = 0u;
    bool     kv_ring_tail_zeroed = false; // Must be true when mla_qk reads padded tail rows [kv_ring..W-1]

    uint32_t kv_slot_rows(uint32_t kv_lora_rank) const noexcept {
        if (kv_slot_elem_stride > 0u && kv_lora_rank > 0u) {
            return kv_slot_elem_stride / kv_lora_rank;
        }
        return kv_ring;
    }

    // Fail-closed KV ring OOB guard: prevents `mla_qk`/`mla_pv` from reading unallocated/adjacent-slot
    // rows past `kv_ring` (which causes `0.0 * NaN = NaN` in attention).
    bool kv_ring_safe_for_width(uint32_t mla_win_width, uint32_t kv_lora_rank) const noexcept {
        if (mla_win_width == 0u || kv_ring == 0u) return false;
        if (mla_win_width < kv_ring) return false;
        if (mla_win_width == kv_ring) return true; // Exact w160 fit: zero tail rows read!
        return kv_slot_rows(kv_lora_rank) >= mla_win_width && kv_ring_tail_zeroed;
    }

    bool valid(bool need_routed_moe = false) const noexcept {
        const bool base_ok =
            embed_table_va != 0ULL && enorm_va != 0ULL && hnorm_va != 0ULL &&
            eh_proj_w_va != 0ULL && eh_proj_s_va != 0ULL &&
            attn_norm_va != 0ULL && q_norm_va != 0ULL && kv_norm_va != 0ULL && attn_sink_va != 0ULL &&
            qkv_a_w_va != 0ULL && qkv_a_s_va != 0ULL &&
            q_b_w_va != 0ULL && q_b_s_va != 0ULL &&
            o_a_w_va != 0ULL && (!o_a_is_fp8 || o_a_s_va != 0ULL) &&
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

    bool valid_dspark_commit_stage() const noexcept {
        return qkv_a_w_va != 0ULL && qkv_a_s_va != 0ULL &&
               q_norm_va != 0ULL && kv_norm_va != 0ULL &&
               win_kv_base_va != 0ULL && kv_ring > 0u && kv_slots > 0u;
    }

    bool valid_dspark_draft_stage(bool need_routed_moe = true,
                                  bool need_inline_hc = true) const noexcept {
        const bool base_ok =
            attn_norm_va != 0ULL && q_norm_va != 0ULL && kv_norm_va != 0ULL && attn_sink_va != 0ULL &&
            qkv_a_w_va != 0ULL && qkv_a_s_va != 0ULL &&
            q_b_w_va != 0ULL && q_b_s_va != 0ULL &&
            o_a_w_va != 0ULL && (!o_a_is_fp8 || o_a_s_va != 0ULL) &&
            o_b_w_va != 0ULL && o_b_s_va != 0ULL &&
            ffn_norm_va != 0ULL &&
            shared_up_w_va != 0ULL && shared_up_s_va != 0ULL &&
            shared_down_w_va != 0ULL && shared_down_s_va != 0ULL &&
            win_kv_base_va != 0ULL && kv_ring > 0u && kv_slots > 0u;
        if (!base_ok) return false;
        if (need_inline_hc) {
            if (hc_attn_fn_va == 0ULL || hc_attn_scale_va == 0ULL || hc_attn_base_va == 0ULL ||
                hc_ffn_fn_va == 0ULL || hc_ffn_scale_va == 0ULL || hc_ffn_base_va == 0ULL) {
                return false;
            }
        }
        if (need_routed_moe) {
            if (gate_weight_va == 0ULL || gate_bias_va == 0ULL ||
                fp4_cc13_va == 0ULL || fp4_cs13_va == 0ULL ||
                fp4_cc2_va == 0ULL || fp4_cs2_va == 0ULL) {
                return false;
            }
            if (fp4_contiguous_w13) {
                return fp4_pk13_va != 0ULL && fp4_st13_va != 0ULL &&
                       fp4_pk2_va != 0ULL && fp4_st2_va != 0ULL;
            }
            if (local_n_experts == 0u || local_n_experts > w1_pk_va.size()) return false;
            for (uint32_t l = 0u; l < local_n_experts; ++l) {
                if (w1_pk_va[l] == 0ULL || w1_st_va[l] == 0ULL || w3_pk_va[l] == 0ULL ||
                    w3_st_va[l] == 0ULL || w2_pk_va[l] == 0ULL || w2_st_va[l] == 0ULL) {
                    return false;
                }
            }
        }
        return true;
    }
};

// Complete 3-stage DSpark weight bundle (`mtp.0.main_proj`, `mtp.0.main_norm`, `mtp.0..2`,
// `mtp.2.norm`, `lm_head`, and optional confidence + low-rank Markov heads).
struct DirectMtpDSparkWeights {
    uint64_t embed_table_va       = 0ULL; // BF16 [H, V]
    // Stage-0 backbone tap projection & norm (`MtpCommit`)
    uint64_t main_proj_w_va       = 0ULL; // FP8_143 [5120, 15360]
    uint64_t main_proj_s_va       = 0ULL; // FP32 [5120] per-channel scale
    uint64_t main_norm_va         = 0ULL; // BF16 [5120]
    // 3 DSpark transformer stages (`mtp.0`, `mtp.1`, `mtp.2`)
    std::array<DirectMtpLayerWeights, kDirectMtpDSparkStages> stages{};
    // Epilogue heads (`mtp.2.norm`, vocab-sharded `lm_head`, optional Markov + confidence heads)
    uint64_t mtp_final_norm_va    = 0ULL; // BF16 [5120]
    uint64_t lm_head_w_va         = 0ULL; // BF16 [vocab_local, 5120]
    uint64_t confidence_head_w_va = 0ULL; // Optional BF16 [1, 5120 + 256]
    uint64_t markov_embed_w_va    = 0ULL; // Optional BF16 [V, 256]
    uint64_t markov_head_w_va     = 0ULL; // Optional BF16 [V, 256]

    bool valid_for_commit() const noexcept {
        if (main_proj_w_va == 0ULL || main_proj_s_va == 0ULL || main_norm_va == 0ULL) return false;
        for (const DirectMtpLayerWeights& st : stages) {
            if (!st.valid_dspark_commit_stage()) return false;
        }
        return true;
    }

    bool valid_for_draft(bool need_routed_moe = true, bool need_inline_hc = true) const noexcept {
        if (embed_table_va == 0ULL || mtp_final_norm_va == 0ULL || lm_head_w_va == 0ULL) return false;
        for (const DirectMtpLayerWeights& st : stages) {
            if (!st.valid_dspark_draft_stage(need_routed_moe, need_inline_hc)) return false;
        }
        return true;
    }

    bool valid(bool need_routed_moe = true, bool need_inline_hc = true) const noexcept {
        return valid_for_commit() && valid_for_draft(need_routed_moe, need_inline_hc);
    }
};

// Packed per-shard top-64 candidate pair (8 B/cand -> 2,560 B = 2.5 KiB for 5 draft rows).
struct DirectMtpTopkPair {
    int32_t id    = -1;
    float   logit = -std::numeric_limits<float>::infinity();
};
static_assert(sizeof(DirectMtpTopkPair) == kDirectMtpDSparkTopkPairBytes,
              "DirectMtpTopkPair must be exactly 8 bytes");

inline void dspark_unpack_topk64_bf16(const uint16_t* vals_bf16,
                                      const int32_t* ids_i32,
                                      uint32_t rows,
                                      std::vector<DirectMtpTopkPair>& out_pairs,
                                      uint32_t top_k = kDirectMtpDSparkTopk64) {
    const size_t total = static_cast<size_t>(rows) * top_k;
    out_pairs.resize(total);
    for (size_t i = 0u; i < total; ++i) {
        out_pairs[i].id    = ids_i32[i];
        out_pairs[i].logit = direct_bf16_to_f32(vals_bf16[i]);
    }
}

inline void dspark_unpack_topk64_f32(const float* vals_f32,
                                     const int32_t* ids_i32,
                                     uint32_t rows,
                                     std::vector<DirectMtpTopkPair>& out_pairs,
                                     uint32_t top_k = kDirectMtpDSparkTopk64) {
    const size_t total = static_cast<size_t>(rows) * top_k;
    out_pairs.resize(total);
    for (size_t i = 0u; i < total; ++i) {
        out_pairs[i].id    = ids_i32[i];
        out_pairs[i].logit = vals_f32[i];
    }
}

// Optional zero-host-drain on-card MoE stage hook for inline `MtpVmoe` or `EP4 Ping-Pong`
// (`K_sram = 16`, 0 host route drains across all 3 DSpark stages).
struct DirectMtpZeroDrainMoeHook {
    DirectMtpMoeBackend backend = DirectMtpMoeBackend::kRmw2Op;
    uint32_t            k_sram  = kDirectMtpDSparkPingPongKSram;
    // Mode A: compiles full on-device FFN+MoE stage ops directly into `stage_ffn_chains[s]`.
    std::function<bool(uint32_t stage, uint32_t rows, uint32_t rank,
                       uint64_t comm_rx_va, uint64_t comm_tx_va, bool with_shared,
                       std::vector<::ge::ChainOpSpec>& out_ops, std::string* err)>
        build_stage_ffn_moe_ops_fn{};
    // Mode B: launches pre-compiled on-device MoE stage on compute0 immediately after `stage_ffn_chains[s]`
    // with zero host drain.
    std::function<bool(uint32_t stage, uint32_t rows, uint64_t comm_rx_va, uint64_t comm_tx_va,
                       uint32_t& out_chains, uint32_t& out_tpc_ops, uint32_t& out_mme_ops,
                       std::string* err)>
        launch_stage_moe_fn{};

    bool valid() const noexcept {
        return backend != DirectMtpMoeBackend::kRmw2Op &&
               (static_cast<bool>(build_stage_ffn_moe_ops_fn) || static_cast<bool>(launch_stage_moe_fn));
    }
    bool replaces_ffn_chain() const noexcept {
        return backend != DirectMtpMoeBackend::kRmw2Op && static_cast<bool>(build_stage_ffn_moe_ops_fn);
    }
};

using DirectMtpD2hFn = std::function<bool(uint64_t src_va, void* dst, size_t bytes, std::string* err)>;

// Persistent HBM & optional PCIe workspace buffers for 3-stage DSpark `MtpCommit` + `MtpDraft`.
struct DirectMtpDSparkWorkspaceVas {
    // 4-stream mHC residual & Sinkhorn state
    uint64_t x_res_va               = 0ULL; // BF16 [H, 4, R_max]
    uint64_t hc_raw_mixes_va        = 0ULL; // FP32 [R_max, 24]
    uint64_t hc_ms_va               = 0ULL; // FP32 [R_max]
    uint64_t pre_mix_va             = 0ULL; // FP32 [R_max, 4] (identity copy 0 = 1.0f on stage-0 entry)
    uint64_t attn_hc_pre_va         = 0ULL; // FP32 [R_max, 4]
    uint64_t attn_hc_post_va        = 0ULL; // FP32 [R_max, 4]
    uint64_t attn_hc_comb_va        = 0ULL; // FP32 [R_max, 16]
    uint64_t ffn_hc_post_va         = 0ULL; // FP32 [R_max, 4]
    uint64_t ffn_hc_comb_va         = 0ULL; // FP32 [R_max, 16]
    uint64_t zero_post_va           = 0ULL; // FP32 [R_max, 4] (zeroed for stage-0 identity post + ms)

    // Step control, RoPE, bidirectional 128+5 mask & commit tap defaults (all Host-ECB patchable per call)
    uint64_t token_ids_va           = 0ULL; // I32 [R_max]
    uint64_t positions_va           = 0ULL; // I32 [R_max]
    uint64_t row_slots_va           = 0ULL; // I32 [R_max]
    uint64_t is_image_va            = 0ULL; // Optional I32 [R_max] (aliases positions_va when 0)
    uint64_t rope_base_tab_va       = 0ULL; // FP32 [128, max_rope_seq]
    uint64_t win_mask_va            = 0ULL; // BF16 [window_buf_cap, R_max] bidirectional 128+5 mask
    uint64_t tap_hbm_va             = 0ULL; // BF16 [15360, R_commit_max] default commit tap source
    uint64_t sig_scratch_va         = 0ULL; // I32 [1] optional signature target
    uint64_t ones_f32_va            = 0ULL; // FP32 [head_dim=512] all 1.0f for BF16 o_a PV*inv_l finalize

    // Routed MoE (`E=128, topk=3`, 32 local experts) + Shared Expert HBM staging
    uint64_t ffn_x_fp8_va           = 0ULL; // FP8_143 [H, R_max]
    uint64_t ffn_x_scale_va         = 0ULL; // FP32 [R_max]
    uint64_t se_out_hbm_va          = 0ULL; // BF16 [H, R_max]
    uint64_t se_hs_hbm_va           = 0ULL; // FP32 [R_max]
    uint64_t topk_idx_va            = 0ULL; // I32 [3, R_max]
    uint64_t topk_w_va              = 0ULL; // FP32 [3, R_max]
    uint64_t rmw_meta_cap8_va       = 0ULL; // I32 [9, 64]
    uint64_t rmw_w_cap8_va          = 0ULL; // FP32 [8, 64]
    uint64_t dev_route_meta_va      = 0ULL; // I32 [3]
    uint64_t comm_acc_f32_va        = 0ULL; // FP32 [H, R_max]
    volatile uint32_t*      host_n_used_ptr        = nullptr; // Optional zero-drain PCIe mailbox
    uint64_t                host_n_used_dev_va     = 0ULL;
    const volatile int32_t* host_rmw_meta_cap8_ptr = nullptr;

    // TP4 AllReduce HBM communication buffers (900G `roce_ksob` `no_host_wait`)
    uint64_t comm_tx_hbm_va         = 0ULL; // BF16 [H, R_max]
    uint64_t comm_rx_hbm_va         = 0ULL; // BF16 [H, R_max]

    // Compact per-shard top-64 shortlist HBM buffers (`rows * 64 * 8 B` = 2.5 KiB at R=5)
    uint64_t topk64_vals_hbm_va     = 0ULL; // BF16 [64, R_max]
    uint64_t topk64_ids_hbm_va      = 0ULL; // I32  [64, R_max]
    uint64_t topk64_dummy_id_va     = 0ULL; // I32  [1] dummy input for Mode 0
    uint64_t logits_hbm_va          = 0ULL; // Optional full FP32 logits fallback [vocab_local, R_max]

    bool valid_for_commit() const noexcept {
        return pre_mix_va != 0ULL && positions_va != 0ULL &&
               row_slots_va != 0ULL && rope_base_tab_va != 0ULL;
    }

    bool valid_for_draft(bool need_routed_moe = true,
                         bool need_inline_hc = true,
                         bool use_topk64 = true,
                         bool need_oa_bf16 = false) const noexcept {
        const bool base_ok =
            x_res_va != 0ULL && pre_mix_va != 0ULL &&
            attn_hc_pre_va != 0ULL && attn_hc_post_va != 0ULL && attn_hc_comb_va != 0ULL &&
            ffn_hc_post_va != 0ULL && ffn_hc_comb_va != 0ULL &&
            token_ids_va != 0ULL && positions_va != 0ULL && row_slots_va != 0ULL &&
            rope_base_tab_va != 0ULL && win_mask_va != 0ULL && sig_scratch_va != 0ULL &&
            (!need_oa_bf16 || ones_f32_va != 0ULL) &&
            ffn_x_fp8_va != 0ULL && ffn_x_scale_va != 0ULL &&
            se_out_hbm_va != 0ULL && se_hs_hbm_va != 0ULL;
        if (!base_ok) return false;
        if (need_inline_hc &&
            (hc_raw_mixes_va == 0ULL || hc_ms_va == 0ULL || zero_post_va == 0ULL)) {
            return false;
        }
        if (need_routed_moe &&
            (topk_idx_va == 0ULL || topk_w_va == 0ULL ||
             rmw_meta_cap8_va == 0ULL || rmw_w_cap8_va == 0ULL ||
             dev_route_meta_va == 0ULL || comm_acc_f32_va == 0ULL)) {
            return false;
        }
        if (use_topk64) {
            return topk64_vals_hbm_va != 0ULL && topk64_ids_hbm_va != 0ULL &&
                   topk64_dummy_id_va != 0ULL;
        }
        return logits_hbm_va != 0ULL;
    }
};

// Strictly validated <= 47 MiB Gaudi 2 SRAM layout for DSpark `MtpCommit` (~8.2 MiB at R=128).
struct DirectMtpDSparkCommitSramLayout {
    uint64_t base          = 0ULL;
    uint64_t total_bytes   = 0ULL;
    uint32_t rows          = 0u;

    uint64_t tap_fp8       = 0ULL; // FP8_143 [15360, R]
    uint64_t tap_scale     = 0ULL; // FP32    [R]
    uint64_t main_h_raw    = 0ULL; // BF16    [5120, R]
    uint64_t main_h_bf16   = 0ULL; // BF16    [5120, R]
    uint64_t main_q8_bf16  = 0ULL; // BF16    [5120, R]
    uint64_t main_fp8      = 0ULL; // FP8_143 [5120, R]
    uint64_t main_scale    = 0ULL; // FP32    [R]
    std::array<uint64_t, kDirectMtpDSparkStages> qkv_raw{}; // BF16 [1792, R] per stage (pipelined MMEs)
    std::array<uint64_t, kDirectMtpDSparkStages> kv_lin{};  // BF16 [512, R] per stage
    uint64_t qr_fp8_sink   = 0ULL; // FP8_143 [1280, R] dummy Q sink for attn_glue M0
    uint64_t qr_s_sink     = 0ULL; // FP32    [R]       dummy Q scale sink for attn_glue M0
    std::vector<SramRegion> regions;

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t rows,
                      const DirectMtpDims& d,
                      DirectMtpDSparkCommitSramLayout& out,
                      std::string* err = nullptr) {
        if (rows == 0u || !d.supported_dspark_topology()) {
            if (err != nullptr) *err = "DirectMtpDSparkCommitSramLayout invalid rows or topology";
            return false;
        }
        if (sram_total_bytes <= kDirectMtpSramReservedBottom) {
            if (err != nullptr) *err = "DirectMtpDSparkCommitSramLayout SRAM window too small";
            return false;
        }
        const uint64_t usable_base = sram_base + kDirectMtpSramReservedBottom;
        const uint64_t budget      = std::min<uint64_t>(
            sram_total_bytes - kDirectMtpSramReservedBottom, kDirectMtpMaxSramBytes);
        SramArenaBuilder ab(usable_base, budget);
        const uint64_t R  = static_cast<uint64_t>(rows);
        const uint64_t H  = static_cast<uint64_t>(d.hidden_size);
        const uint64_t CH = static_cast<uint64_t>(d.concat_hidden);

        DirectMtpDSparkCommitSramLayout s{};
        s.base         = ab.base();
        s.rows         = rows;
        s.tap_fp8      = ab.alloc("dspark_c_tap_fp8", R * CH * 1ULL);
        s.tap_scale    = ab.alloc("dspark_c_tap_scale", R * 4ULL);
        s.main_h_raw   = ab.alloc("dspark_c_main_h_raw", R * H * 2ULL);
        s.main_h_bf16  = ab.alloc("dspark_c_main_h_bf16", R * H * 2ULL);
        s.main_q8_bf16 = ab.alloc("dspark_c_main_q8_bf16", R * H * 2ULL);
        s.main_fp8     = ab.alloc("dspark_c_main_fp8", R * H * 1ULL);
        s.main_scale   = ab.alloc("dspark_c_main_scale", R * 4ULL);
        static constexpr const char* kQkvNames[3] = {"dspark_c_qkv0", "dspark_c_qkv1", "dspark_c_qkv2"};
        static constexpr const char* kKvNames[3]  = {"dspark_c_kv0", "dspark_c_kv1", "dspark_c_kv2"};
        for (uint32_t st = 0u; st < kDirectMtpDSparkStages; ++st) {
            s.qkv_raw[st] = ab.alloc(kQkvNames[st], R * d.qa_kv_dim * 2ULL);
            s.kv_lin[st]  = ab.alloc(kKvNames[st], R * d.kv_lora_rank * 2ULL);
        }
        s.qr_fp8_sink  = ab.alloc("dspark_c_qr_fp8_sink", R * d.q_lora_rank * 1ULL);
        s.qr_s_sink    = ab.alloc("dspark_c_qr_s_sink", R * 4ULL);

        if (!ab.validate(err)) return false;
        if (ab.used_bytes() > kDirectMtpMaxSramBytes) {
            if (err != nullptr) *err = "DirectMtpDSparkCommitSramLayout exceeded 47 MiB cap";
            return false;
        }
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        out           = std::move(s);
        return true;
    }
};

    // Strictly validated <= 47 MiB Gaudi 2 SRAM layout for 3-stage DSpark `MtpDraft` (~2.4 MiB at R=5,
    // ~15.1 MiB at R=40 with FP32 logits + FP32 MLA scores; plus time-multiplexed 4-slot RMW-MoE SRAM).
struct DirectMtpDSparkDraftSramLayout {
    uint64_t base              = 0ULL;
    uint64_t total_bytes       = 0ULL;
    uint32_t rows              = 0u;
    uint32_t topk64_chunks     = 1u;
    uint32_t topk64_chunk_size = 128u;
    uint32_t mla_win_width     = 256u;
    bool     mla_s_is_f32      = false;
    bool     topk64_is_f32     = false;

    // Shared across stages mtp.0..2 (non-overlapping within each stage)
    uint64_t x_norm            = 0ULL; // BF16    [H, R]
    uint64_t x_fp8             = 0ULL; // FP8_143 [H, R]
    uint64_t x_scale           = 0ULL; // FP32    [R, 64]
    uint64_t qa_kv_raw         = 0ULL; // BF16    [1792, R]
    uint64_t qr_fp8            = 0ULL; // FP8_143 [1280, R]
    uint64_t qr_s              = 0ULL; // FP32    [R]
    uint64_t q_raw             = 0ULL; // BF16    [8192, R]
    uint64_t q_all             = 0ULL; // BF16    [512, 16*R]
    uint64_t comp_lat_bf16     = 0ULL; // BF16    [512, R]
    uint64_t mla_s             = 0ULL; // FP32 or BF16 [mla_win_width, 16*R]
    uint64_t mla_p             = 0ULL; // BF16    [mla_win_width, 16*R]
    uint64_t mla_pv            = 0ULL; // FP32    [512, 16*R]
    uint64_t mla_pv_bf16       = 0ULL; // BF16    [512, 16*R] (normalized PV*inv_l + inv RoPE for BF16 o_a)
    uint64_t mla_inv_l         = 0ULL; // FP32    [16*R]
    uint64_t o_g_fp8[2]        = {0ULL, 0ULL};
    uint64_t o_row_scale       = 0ULL;
    uint64_t woa_raw[2]        = {0ULL, 0ULL};
    uint64_t wob_fp8           = 0ULL;
    uint64_t wob_s             = 0ULL;
    uint64_t attn_raw          = 0ULL;

    // FFN / Router / Shared Expert
    uint64_t ffn_x_norm        = 0ULL; // BF16 [H, R]
    uint64_t router_logits     = 0ULL; // FP32 [E, R]
    uint64_t se_gu_raw         = 0ULL; // BF16 [2*shared_inter, R]
    uint64_t se_hq             = 0ULL; // FP8_143 [shared_inter, R]

    // Epilogue (`mtp_final_norm -> lm_head_shortlist -> topk64`)
    uint64_t lm_in_bf16        = 0ULL; // BF16 [H, R]
    uint64_t logits_bf16       = 0ULL; // BF16 [vocab_local, R] (BF16 fallback; 0 when FP32 active)
    uint64_t logits_f32        = 0ULL; // FP32 [vocab_local, R] (646 KiB at R=5, 5.17 MiB at R=40)
    uint64_t topk64_chunk_vals = 0ULL; // FP32 or BF16 [64, chunks * R]
    uint64_t topk64_chunk_ids  = 0ULL; // I32  [64, chunks * R]

    // Time-multiplexed 4-slot 45 MiB SRAM layout for routed RMW-MoE (<= 47 MiB)
    DirectDecodeRmwSramLayout rmw{};
    std::vector<SramRegion>   regions;

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t rows,
                      const DirectMtpDims& d,
                      bool need_routed_moe,
                      DirectMtpDSparkDraftSramLayout& out,
                      std::string* err = nullptr,
                      bool use_f32_topk64 = false,
                      bool use_f32_mla_qk = false,
                      uint32_t mla_win_width_override = 0u) {
        if (rows == 0u || !d.supported_dspark_topology()) {
            if (err != nullptr) *err = "DirectMtpDSparkDraftSramLayout invalid rows or topology";
            return false;
        }
        if (sram_total_bytes <= kDirectMtpSramReservedBottom) {
            if (err != nullptr) *err = "DirectMtpDSparkDraftSramLayout SRAM window too small";
            return false;
        }
        const uint64_t usable_base = sram_base + kDirectMtpSramReservedBottom;
        const uint64_t budget      = std::min<uint64_t>(
            sram_total_bytes - kDirectMtpSramReservedBottom, kDirectMtpMaxSramBytes);
        SramArenaBuilder ab(usable_base, budget);

        const uint64_t R     = static_cast<uint64_t>(rows);
        const uint64_t H     = static_cast<uint64_t>(d.hidden_size);
        const uint64_t qR    = R * static_cast<uint64_t>(d.num_local_heads);
        const uint64_t Vl    = static_cast<uint64_t>(d.vocab_local());
        const uint32_t win_w = (mla_win_width_override > 0u) ? mla_win_width_override : d.window_buf_cap;

        DirectMtpDSparkDraftSramLayout s{};
        s.base          = ab.base();
        s.rows          = rows;
        s.mla_win_width = win_w;
        s.mla_s_is_f32  = use_f32_mla_qk;
        s.topk64_is_f32 = use_f32_topk64;
        dspark_plan_topk64_chunks(d.vocab_local(), rows, s.topk64_chunks, s.topk64_chunk_size);

        s.x_norm            = ab.alloc("dspark_d_x_norm", R * H * 2ULL);
        s.x_fp8             = ab.alloc("dspark_d_x_fp8", R * H * 1ULL);
        s.x_scale           = ab.alloc("dspark_d_x_scale", R * 64ULL * 4ULL);
        s.qa_kv_raw         = ab.alloc("dspark_d_qa_kv_raw", R * d.qa_kv_dim * 2ULL);
        s.qr_fp8            = ab.alloc("dspark_d_qr_fp8", R * d.q_lora_rank * 1ULL);
        s.qr_s              = ab.alloc("dspark_d_qr_s", R * 4ULL);
        s.q_raw             = ab.alloc("dspark_d_q_raw", R * d.qb_dim * 2ULL);
        s.q_all             = ab.alloc("dspark_d_q_all", qR * d.head_dim * 2ULL);
        s.comp_lat_bf16     = ab.alloc("dspark_d_comp_lat_bf16", R * d.kv_lora_rank * 2ULL);
        s.mla_s             = ab.alloc(use_f32_mla_qk ? "dspark_d_mla_s_f32" : "dspark_d_mla_s",
                                       qR * static_cast<uint64_t>(win_w) * (use_f32_mla_qk ? 4ULL : 2ULL));
        s.mla_p             = ab.alloc("dspark_d_mla_p", qR * static_cast<uint64_t>(win_w) * 2ULL);
        s.mla_pv            = ab.alloc("dspark_d_mla_pv", qR * d.head_dim * 4ULL);
        s.mla_pv_bf16       = ab.alloc("dspark_d_mla_pv_bf16", qR * d.head_dim * 2ULL);
        s.mla_inv_l         = ab.alloc("dspark_d_mla_inv_l", qR * 4ULL);
        s.o_g_fp8[0]        = ab.alloc("dspark_d_o_g_fp8", R * d.o_group_in * d.o_local_groups * 1ULL);
        s.o_g_fp8[1]        = s.o_g_fp8[0] + R * d.o_group_in * 1ULL;
        s.o_row_scale       = ab.alloc("dspark_d_o_row_scale",
                                       static_cast<uint64_t>(dd_align_up_64(rows)) * d.o_local_groups * 4ULL);
        s.woa_raw[0]        = ab.alloc("dspark_d_woa_raw", R * d.wob_in * 2ULL);
        s.woa_raw[1]        = s.woa_raw[0] + R * d.o_lora_rank * 2ULL;
        s.wob_fp8           = ab.alloc("dspark_d_wob_fp8", R * d.wob_in * 1ULL);
        s.wob_s             = ab.alloc("dspark_d_wob_s", R * 4ULL);
        s.attn_raw          = ab.alloc("dspark_d_attn_raw", R * H * 2ULL);
        s.ffn_x_norm        = ab.alloc("dspark_d_ffn_x_norm", R * H * 2ULL);
        s.router_logits     = ab.alloc("dspark_d_router_logits", R * d.num_routed_experts * 4ULL);
        s.se_gu_raw         = ab.alloc("dspark_d_se_gu_raw", R * (2ULL * d.shared_inter) * 2ULL);
        s.se_hq             = ab.alloc("dspark_d_se_hq", R * d.shared_inter * 1ULL);
        s.lm_in_bf16        = ab.alloc("dspark_d_lm_in_bf16", R * H * 2ULL);
        if (use_f32_topk64) {
            s.logits_f32  = ab.alloc("dspark_d_logits_f32", R * Vl * 4ULL);
            s.logits_bf16 = 0ULL;
        } else {
            s.logits_bf16 = ab.alloc("dspark_d_logits_bf16", R * Vl * 2ULL);
            s.logits_f32  = 0ULL;
        }
        const uint64_t ch_r = R * static_cast<uint64_t>(s.topk64_chunks);
        s.topk64_chunk_vals = ab.alloc("dspark_d_topk64_vals",
                                       ch_r * kDirectMtpDSparkTopk64 * (use_f32_topk64 ? 4ULL : 2ULL));
        s.topk64_chunk_ids  = ab.alloc("dspark_d_topk64_ids", ch_r * kDirectMtpDSparkTopk64 * 4ULL);

        if (!ab.validate(err)) return false;
        if (ab.used_bytes() > kDirectMtpMaxSramBytes) {
            if (err != nullptr) *err = "DirectMtpDSparkDraftSramLayout exceeded 47 MiB cap";
            return false;
        }
        if (need_routed_moe) {
            DirectDecodeDims rmw_d{};
            rmw_d.hidden_size        = d.hidden_size;
            rmw_d.moe_inter          = d.moe_inter;
            rmw_d.num_routed_experts = d.num_routed_experts;
            rmw_d.local_experts      = d.local_routed_experts();
            rmw_d.world_size         = d.world_size;
            rmw_d.moe_tp_sharded     = false;
            if (!DirectDecodeRmwSramLayout::build(sram_base, sram_total_bytes, kDirectMtpDSparkRmwCap,
                                                  rmw_d, s.rmw, err)) {
                return false;
            }
        }
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        out           = std::move(s);
        return true;
    }
};

struct DirectMtpDSparkCommitRequest {
    uint32_t                                      rows            = 0u; // Bucket in {1, 4, 8, 16, 32, 64, 128}
    uint32_t                                      active_rows     = 0u; // Active rows in [1 .. rows] (0 -> rows)
    uint64_t                                      tap_src_va      = 0ULL; // [15360, rows] BF16 (0 -> ws.tap_hbm_va)
    uint64_t                                      kv_pos_va       = 0ULL; // [rows] I32 (0 -> ws.positions_va)
    uint64_t                                      row_slots_va    = 0ULL; // [rows] I32 (0 -> ws.row_slots_va)
    std::array<uint64_t, kDirectMtpDSparkStages>  stage_win_kv_va{}; // 0 -> weights.stages[s].win_kv_base_va
    uint32_t                                      commit_slot     = 0u; // Ping-pong Host-ECB slot [0..1] (0 races w/ async commit)
    bool                                          sync_after      = false; // false => zero host drains
};

struct DirectMtpDSparkCommitResult {
    uint32_t bucket_rows      = 0u;
    uint32_t host_drains      = 0u;
    uint32_t chains_launched  = 0u;
    uint32_t tpc_ops_executed = 0u;
    uint32_t mme_ops_executed = 0u;
    size_t   patch_sites      = 0u;
    double   patch_us         = 0.0;
};

struct DirectMtpDSparkDraftRequest {
    uint32_t                                      rows                 = 0u; // Bucket in {5, 10, 15, 20, 30, 40}
    uint32_t                                      active_rows          = 0u; // Active rows in [1 .. rows] (0 -> rows)
    uint64_t                                      token_ids_va         = 0ULL; // [rows] I32 (0 -> ws.token_ids_va)
    uint64_t                                      kv_pos_va            = 0ULL; // [rows] I32 (0 -> ws.positions_va)
    uint64_t                                      row_slots_va         = 0ULL; // [rows] I32 (0 -> ws.row_slots_va)
    uint64_t                                      win_mask_va          = 0ULL; // [256, rows] BF16 (0 -> ws.win_mask_va)
    std::array<uint64_t, kDirectMtpDSparkStages>  stage_win_kv_va{}; // 0 -> weights.stages[s].win_kv_base_va
    uint64_t                                      topk64_vals_dst_va   = 0ULL; // 0 -> ws.topk64_vals_hbm_va
    uint64_t                                      topk64_ids_dst_va    = 0ULL; // 0 -> ws.topk64_ids_hbm_va
    uint64_t                                      logits_dst_va        = 0ULL; // 0 -> ws.logits_hbm_va
    bool                                          readback_topk64      = false; // Optional tiny D2H (rows*64*8 B packed)
    bool                                          unsupported_topology = false; // Fail-closed guard
    DirectMtpD2hFn                                d2h_fn{}; // Optional D2H callback for readback_topk64
};

struct DirectMtpDSparkDraftResult {
    uint32_t                        bucket_rows          = 0u;
    uint32_t                        active_rows          = 0u;
    uint32_t                        stages_executed      = 0u;
    uint32_t                        host_breaks          = 0u;
    uint32_t                        host_drains          = 0u;
    uint32_t                        chains_launched      = 0u;
    uint32_t                        tpc_ops_executed     = 0u;
    uint32_t                        mme_ops_executed     = 0u;
    uint32_t                        fast_ar_calls        = 0u;
    uint32_t                        roce_ar_calls        = 0u;
    uint32_t                        ar_drains_elided     = 0u;
    uint32_t                        routed_experts_total = 0u;
    uint32_t                        zero_drain_moe_stages = 0u;
    bool                            topk64_is_f32        = false;
    bool                            mla_s_is_f32         = false;
    size_t                          patch_sites_total    = 0u;
    double                          patch_us_total       = 0.0;
    uint64_t                        topk64_vals_va       = 0ULL;
    uint64_t                        topk64_ids_va        = 0ULL;
    size_t                          d2h_bytes            = 0u; // Wire D2H bytes (rows*64*6 B) or packed 2.5 KiB @ R=5
    std::vector<DirectMtpTopkPair>  topk64_pairs{};            // [active_rows * 64], 8 B/cand (2.5 KiB @ R=5)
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

// ============================================================================
// 6B. Unbroken 3-Stage DSpark Chain Builders (`MtpCommit` & `MtpDraft`)
// ============================================================================

// Builds ONE unbroken `MtpCommit` Host-ECB chain (14 ops: 10 TPC + 4 MME, 0 host breaks):
//   `tap_act_quant -> main_proj [15360->5120] -> main_norm -> 3x [qkv_a -> kv_norm/RoPE/FQ -> kv_win_write]`
// Host-ECB patched per call: `kTapSrcAddr`, `kKvPosAddr`, `kRowSlotsAddr`, `kStage0/1/2WinKvAddr`.
inline std::vector<::ge::ChainOpSpec> build_dspark_commit_chain_ops(
    uint32_t rows,
    const DirectMtpDims& d,
    const DirectMtpDSparkCommitSramLayout& S,
    const DirectMtpKernelBank& kb,
    const DirectMtpMmeBank& mb,
    const DirectMtpDSparkWeights& w,
    const DirectMtpDSparkWorkspaceVas& ws) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(kDirectMtpDSparkCommitChainOps);

    const uint64_t tap_sent   = make_mtp_sentinel_va(MtpEcbPatchTag::kTapSrcAddr);
    const uint64_t pos_sent   = make_mtp_sentinel_va(MtpEcbPatchTag::kKvPosAddr);
    const uint64_t slots_sent = make_mtp_sentinel_va(MtpEcbPatchTag::kRowSlotsAddr);

    constexpr int32_t kT0_TapQuant  = 0;
    constexpr int32_t kT1_MainResc  = 1;
    constexpr int32_t kT2_MainNorm  = 2;
    constexpr int32_t kT3_MainQuant = 3;
    constexpr int32_t kT4_GlueBase  = 4; // 4, 5, 6

    constexpr int32_t kM0_MainProj  = 0;
    constexpr int32_t kM1_QkvBase   = 1; // 1, 2, 3

    // Op 0 (TPC): fused Q32 UE8M0 fake-quant + dynamic FP8_143 of concatenated L37..39 taps [15360, R]
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(tap_sent, ::ge::kTpcDtBf16, d.concat_hidden, rows),
            dd_make_tpc_tensor_2d(S.tap_fp8, ::ge::kTpcDtFp8_143, d.concat_hidden, rows),
            dd_make_tpc_tensor_1d(S.tap_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.main_proj_s_va, ::ge::kTpcDtFp32, d.hidden_size),
        };
        std::vector<uint32_t> srfs = {3u /*mode=3 Q32+FP8*/, rows, d.concat_hidden};
        ops.push_back(detail_dag::make_tpc_op(kb.bf16_to_f8_row, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows), 0u, kT0_TapQuant));
    }

    // Op 1 (MME): `mtp.0.main_proj` FP8_143 [R, 15360] x [5120, 15360]^T -> S.main_h_raw
    ops.push_back(detail_dag::make_mme_op(&mb.main_proj, S.tap_fp8, w.main_proj_w_va, S.main_h_raw,
                                          detail_dag::tpc_sob_bit(kT0_TapQuant), kM0_MainProj));

    // Op 2 (TPC): post-MME rescale of `main_proj` -> S.main_h_bf16 [5120, R]
    {
        const uint32_t col_chunks = dd_ceil_div(d.hidden_size, 128u);
        const uint32_t box0       = std::max(1u, dd_ceil_div(col_chunks, kDirectMtpDefaultTpcCores));
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.main_h_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.main_h_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.tap_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.main_proj_s_va, ::ge::kTpcDtFp32, d.hidden_size),
        };
        std::vector<uint32_t> srfs = {1u /*mode=1 BF16 rescale*/, rows, d.hidden_size};
        ops.push_back(detail_dag::make_tpc_op_3d(kb.bf16_to_f8_row, std::move(t), std::move(srfs),
                                                col_chunks, rows, 1u, box0, 1u, 1u,
                                                detail_dag::mme_sob_bit(kM0_MainProj), kT1_MainResc));
    }

    // Op 3 (TPC): `mtp.0.main_norm` + per-32 FP8 activation grid -> S.main_q8_bf16
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.main_h_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(w.main_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_2d(S.main_q8_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.main_q8_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
        };
        std::vector<uint32_t> srfs = {dd_f32_bits(d.rms_norm_eps), 4u /*write Q32 BF16 out_q*/};
        ops.push_back(detail_dag::make_tpc_op(kb.hc_norm_q32_bf16, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT1_MainResc), kT2_MainNorm));
    }

    // Op 4 (TPC): per-row FP8_143 quant of `main_q8_bf16` (shared input for all 3 stage `qkv_a` MMEs)
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.main_q8_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.main_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.main_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(w.main_proj_s_va, ::ge::kTpcDtFp32, d.hidden_size),
        };
        std::vector<uint32_t> srfs = {0u /*mode=0 BF16->FP8*/, rows, d.hidden_size};
        ops.push_back(detail_dag::make_tpc_op(kb.bf16_to_f8_row, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT2_MainNorm), kT3_MainQuant));
    }

    // Ops 5..13: 3 stages `mtp.0..2` pipelined `[qkv_a -> kv_norm/RoPE/FQ -> kv_win_write]`
    const uint32_t kv_chunks = dd_ceil_div(d.kv_lora_rank, 128u);
    const uint32_t kv_box0   = std::max(1u, dd_ceil_div(kv_chunks, kDirectMtpDefaultTpcCores));
    for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
        const DirectMtpLayerWeights& st = w.stages[s];
        const uint32_t kv_ring  = (st.kv_ring > 0u) ? st.kv_ring : d.kv_ring;
        const uint32_t kv_slots = std::max(1u, st.kv_slots);
        const uint64_t kv_sent  = make_mtp_sentinel_va(dspark_stage_kv_tag(s));
        const int32_t  m_slot   = kM1_QkvBase + static_cast<int32_t>(s);
        const int32_t  t_glue   = kT4_GlueBase + static_cast<int32_t>(s);

        ops.push_back(detail_dag::make_mme_op(&mb.qkv_a, S.main_fp8, st.qkv_a_w_va, S.qkv_raw[s],
                                              detail_dag::tpc_sob_bit(kT3_MainQuant), m_slot));

        ::ge::BlockTpcTensor win_t =
            dd_make_tpc_tensor_4d(kv_sent, ::ge::kTpcDtBf16, d.kv_lora_rank, kv_ring, 1u, kv_slots);
        if (st.kv_slot_elem_stride > 0u) win_t.dim_3_stride = st.kv_slot_elem_stride;

        // `attn_glue_bf16` Mode 0: qkv_a dq + kv_norm + tail-64 RoPE + block-32 FQ -> linear S.kv_lin[s]
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(S.qkv_raw[s], ::ge::kTpcDtBf16, d.qa_kv_dim, rows),
                dd_make_tpc_tensor_1d(S.main_scale, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(st.qkv_a_s_va, ::ge::kTpcDtFp32, d.qa_kv_dim),
                dd_make_tpc_tensor_1d(st.q_norm_va, ::ge::kTpcDtBf16, d.q_lora_rank),
                dd_make_tpc_tensor_1d(st.kv_norm_va, ::ge::kTpcDtBf16, d.kv_lora_rank),
                dd_make_tpc_tensor_2d(S.qr_fp8_sink, ::ge::kTpcDtFp8_143, d.q_lora_rank, rows),
                dd_make_tpc_tensor_1d(S.qr_s_sink, ::ge::kTpcDtFp32, rows),
                win_t,
                dd_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
                dd_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
                dd_make_tpc_tensor_1d(slots_sent, ::ge::kTpcDtInt32, rows),
                dd_make_tpc_tensor_2d(ws.rope_base_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
                dd_make_tpc_tensor_2d(S.kv_lin[s], ::ge::kTpcDtBf16, d.kv_lora_rank, rows),
            };
            // bit 3 (skip ring scatter inside glue) | bit 4 (emit linear KV to T12 for kv_write_bf16)
            std::vector<uint32_t> srfs = {0u, dd_f32_bits(d.rms_norm_eps), d.rope_dim, 8u | 16u};
            ops.push_back(detail_dag::make_tpc_op(kb.attn_glue_bf16, std::move(t), std::move(srfs),
                                                  rows, dd_active_tpcs(rows),
                                                  detail_dag::mme_sob_bit(static_cast<uint32_t>(m_slot)),
                                                  t_glue));
        }

        // `banz_dsv41_kv_write_bf16` Mode 0: writes S.kv_lin[s] into stage s KV ring (handles pos<0/dedup)
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(S.kv_lin[s], ::ge::kTpcDtBf16, d.kv_lora_rank, rows),
                dd_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
                dd_make_tpc_tensor_1d(slots_sent, ::ge::kTpcDtInt32, rows),
                dd_make_tpc_tensor_1d(slots_sent, ::ge::kTpcDtInt32, rows),
                win_t,
            };
            std::vector<uint32_t> srfs = {0u /*mode=0 window ring*/, 1u /*ratio unused in mode 0*/};
            ops.push_back(detail_dag::make_tpc_op_3d(kb.kv_write_bf16, std::move(t), std::move(srfs),
                                                    kv_chunks, rows, 1u, kv_box0, 1u, 1u,
                                                    detail_dag::tpc_sob_bit(static_cast<uint32_t>(t_glue)),
                                                    -1));
        }
    }

    return ops;
}

// Builds ONE unbroken Attention chain for DSpark stage `stage in {0, 1, 2}`:
//   - Stage 0 prepends 4-stream `embedding_lookup_bf16` into `ws.x_res_va` `[H, 4, R]`.
//   - Runs learned mHC Sinkhorn (`hc_proj_bf16` || `qkv_a`, `mhc_sinkhorn_f32` || `o_b`),
//     strictly BF16 bidirectional `128+5` MLA (`mla_qk_w256_bf16`, `mla_pv_w256_bf16`),
//     `o_a -> o_b -> dq_pcie_send` to `comm_tx_va`.
inline std::vector<::ge::ChainOpSpec> build_dspark_stage_attn_chain_ops(
    uint32_t stage,
    uint32_t rows,
    const DirectMtpDims& d,
    const DirectMtpConfig& cfg,
    const DirectMtpDSparkDraftSramLayout& S,
    const DirectMtpKernelBank& kb,
    const DirectMtpMmeBank& mb,
    const DirectMtpDSparkWeights& w,
    const DirectMtpDSparkWorkspaceVas& ws,
    uint64_t comm_rx_va,
    uint64_t comm_tx_va) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(24u);

    const DirectMtpLayerWeights& lw = w.stages[stage];
    const uint32_t q_rows      = rows * d.num_local_heads;
    const uint32_t kv_ring     = (lw.kv_ring > 0u) ? lw.kv_ring : d.kv_ring;
    const uint32_t kv_slots    = std::max(1u, lw.kv_slots);
    const uint32_t rs_stride   = dd_align_up_64(rows);
    const bool     inline_hc   = cfg.dspark_use_inline_hc &&
                                 DirectMtpMmeBank::tmpl_ready(mb.hc_proj_bf16) &&
                                 lw.hc_attn_fn_va != 0ULL && lw.hc_attn_scale_va != 0ULL &&
                                 lw.hc_attn_base_va != 0ULL;
    const bool     oa_fp8      = lw.o_a_is_fp8 && DirectMtpMmeBank::tmpl_ready(mb.o_a);

    const uint64_t tok_sent    = make_mtp_sentinel_va(MtpEcbPatchTag::kTokenIdsAddr);
    const uint64_t pos_sent    = make_mtp_sentinel_va(MtpEcbPatchTag::kKvPosAddr);
    const uint64_t slots_sent  = make_mtp_sentinel_va(MtpEcbPatchTag::kRowSlotsAddr);
    const uint64_t mask_sent   = make_mtp_sentinel_va(MtpEcbPatchTag::kWinMaskAddr);
    const uint64_t win_kv_sent = make_mtp_sentinel_va(dspark_stage_kv_tag(stage));

    // Explicit 24-SOB slot plan: TPC 0..11 (< 16), MME 0..6 (< 8).
    constexpr int32_t kT0_Emb0     = 0;
    constexpr int32_t kT4_AttnNorm = 4;
    constexpr int32_t kT5_NormQ    = 5;
    constexpr int32_t kT6_GlueM0   = 6;
    constexpr int32_t kT7_GlueM1   = 7;
    constexpr int32_t kT8_Softmax  = 8;
    constexpr int32_t kT9_PvOq     = 9;
    constexpr int32_t kT10_WoaResc = 10;
    constexpr int32_t kT11_WobQ    = 11;

    constexpr int32_t kM0_QkvA     = 0;
    constexpr int32_t kM1_HcProj   = 1;
    constexpr int32_t kM2_QB       = 2;
    constexpr int32_t kM3_MlaQk    = 3;
    constexpr int32_t kM4_MlaPv    = 4;
    constexpr int32_t kM5_OA       = 5;
    constexpr int32_t kM6_OB       = 6;

    uint32_t norm_wait = 0u;
    if (stage == 0u) {
        // Replicate token embeddings into all 4 mHC copies of `ws.x_res_va` [H, 4, R]
        const uint32_t n_parts = (rows <= 6u) ? 4u : ((rows <= 12u) ? 2u : 1u);
        const uint32_t items   = rows * n_parts;
        for (uint32_t c = 0u; c < d.hc_mult; ++c) {
            const uint64_t copy_va = ws.x_res_va + static_cast<uint64_t>(c) * d.hidden_size * 2ULL;
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(w.embed_table_va, ::ge::kTpcDtBf16, d.hidden_size, d.vocab_size),
                dd_make_tpc_tensor_1d(tok_sent, ::ge::kTpcDtInt32, rows),
                dd_make_tpc_tensor_2d_strided(copy_va, ::ge::kTpcDtBf16, d.hidden_size, rows,
                                              d.hidden_size * d.hc_mult),
            };
            std::vector<uint32_t> srfs = {rows, n_parts, 1u /*clamp_oob*/, dd_f32_bits(d.embed_scale)};
            const int32_t slot = kT0_Emb0 + static_cast<int32_t>(c);
            ops.push_back(detail_dag::make_tpc_op(kb.embedding_lookup_bf16, std::move(t), std::move(srfs),
                                                  items, dd_active_tpcs(items), 0u, slot));
            norm_wait |= detail_dag::tpc_sob_bit(static_cast<uint32_t>(slot));
        }
    }

    // mHC pre-attention collapse (+ previous stage post-FFN scatter for stages 1 & 2) + attn_norm
    {
        const bool is_stage0 = (stage == 0u);
        const bool use_id_ms = is_stage0 && (ws.zero_post_va != 0ULL);
        const uint32_t mode  = (!is_stage0 || use_id_ms) ? 2u : 1u;
        const uint32_t flags = 2u /*HCF_FLAG_WRITE_NORM*/ |
                               (use_id_ms ? 32u /*HCF_FLAG_POST_BCAST*/ : 0u) |
                               (inline_hc ? 0u : 16u /*HCF_FLAG_SKIP_MS*/);
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
            dd_make_tpc_tensor_2d(is_stage0 ? ws.x_res_va : comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(is_stage0 ? ws.zero_post_va : ws.ffn_hc_post_va,
                                  ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(lw.attn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.x_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
        };
        std::vector<uint32_t> srfs = {mode, flags, dd_f32_bits(d.hc_rms_eps),
                                      dd_f32_bits(d.rms_norm_eps), rows};
        ops.push_back(detail_dag::make_tpc_op(kb.hc_fused_fp8, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows), norm_wait, kT4_AttnNorm));
    }

    // Per-32 UE8M0 fake-quant + FP8_143 quant of `S.x_norm` -> `S.x_fp8`, `S.x_scale`
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.x_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.qkv_a_s_va, ::ge::kTpcDtFp32, 1u),
        };
        ops.push_back(detail_dag::make_tpc_op(kb.bf16_to_f8_row, std::move(t), {3u, rows, d.hidden_size},
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT4_AttnNorm), kT5_NormQ));
    }

    // `qkv_a` FP8 MME || `hc_proj_bf16` mHC MME
    ops.push_back(detail_dag::make_mme_op(&mb.qkv_a, S.x_fp8, lw.qkv_a_w_va, S.qa_kv_raw,
                                          detail_dag::tpc_sob_bit(kT5_NormQ), kM0_QkvA));
    if (inline_hc) {
        ops.push_back(detail_dag::make_mme_op(&mb.hc_proj_bf16, lw.hc_attn_fn_va, ws.x_res_va,
                                              ws.hc_raw_mixes_va,
                                              detail_dag::tpc_sob_bit(kT4_AttnNorm), kM1_HcProj));
    }

    // `attn_glue_bf16` Mode 0: q/kv norm + RoPE + draft-row KV ring scatter into stage `s` ring
    {
        const bool     split_qkv = (rows <= 12u);
        const uint32_t items     = split_qkv ? (2u * rows) : rows;
        const uint32_t flg       = 1u /*q_q32_fq*/ | (split_qkv ? 4u : 0u);
        ::ge::BlockTpcTensor win_t =
            dd_make_tpc_tensor_4d(win_kv_sent, ::ge::kTpcDtBf16, d.kv_lora_rank, kv_ring, 1u, kv_slots);
        if (lw.kv_slot_elem_stride > 0u) win_t.dim_3_stride = lw.kv_slot_elem_stride;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.qa_kv_raw, ::ge::kTpcDtBf16, d.qa_kv_dim, rows),
            dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.qkv_a_s_va, ::ge::kTpcDtFp32, d.qa_kv_dim),
            dd_make_tpc_tensor_1d(lw.q_norm_va, ::ge::kTpcDtBf16, d.q_lora_rank),
            dd_make_tpc_tensor_1d(lw.kv_norm_va, ::ge::kTpcDtBf16, d.kv_lora_rank),
            dd_make_tpc_tensor_2d(S.qr_fp8, ::ge::kTpcDtFp8_143, d.q_lora_rank, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            win_t,
            dd_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(slots_sent, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(ws.rope_base_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
            dd_make_tpc_tensor_2d(S.comp_lat_bf16, ::ge::kTpcDtBf16, d.kv_lora_rank, rows),
        };
        std::vector<uint32_t> srfs = {0u, dd_f32_bits(d.rms_norm_eps), d.rope_dim, flg};
        ops.push_back(detail_dag::make_tpc_op(kb.attn_glue_bf16, std::move(t), std::move(srfs),
                                              items, dd_active_tpcs(items),
                                              detail_dag::mme_sob_bit(kM0_QkvA), kT6_GlueM0));
    }

    // `q_b` FP8 MME -> `attn_glue_bf16` Mode 1 (Q dequant + tail-64 Q-RoPE -> S.q_all)
    ops.push_back(detail_dag::make_mme_op(&mb.q_b, S.qr_fp8, lw.q_b_w_va, S.q_raw,
                                          detail_dag::tpc_sob_bit(kT6_GlueM0), kM2_QB));
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.q_raw, ::ge::kTpcDtBf16, d.qb_dim, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.q_b_s_va, ::ge::kTpcDtFp32, d.qb_dim),
            dd_make_tpc_tensor_1d(lw.q_norm_va, ::ge::kTpcDtBf16, d.q_lora_rank),
            dd_make_tpc_tensor_1d(lw.kv_norm_va, ::ge::kTpcDtBf16, d.kv_lora_rank),
            dd_make_tpc_tensor_3d(S.q_all, ::ge::kTpcDtBf16, d.head_dim, d.num_local_heads, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_3d(S.q_all, ::ge::kTpcDtBf16, d.head_dim, d.num_local_heads, rows),
            dd_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(slots_sent, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(ws.rope_base_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
            dd_make_tpc_tensor_2d(S.comp_lat_bf16, ::ge::kTpcDtBf16, d.kv_lora_rank, rows),
        };
        std::vector<uint32_t> srfs = {1u, dd_f32_bits(d.rms_norm_eps), d.rope_dim, 0u};
        ops.push_back(detail_dag::make_tpc_op(kb.attn_glue_bf16, std::move(t), std::move(srfs),
                                              q_rows, dd_active_tpcs(q_rows),
                                              detail_dag::mme_sob_bit(kM2_QB), kT7_GlueM1));
    }

    // Bidirectional 128+5 MLA attention (strictly BF16 QK & PV inputs; supports FP32 QK scores and exact w160/w256)
    const ::ge::MmeDescriptorTemplate& qk_tmpl = mb.active_mla_qk();
    const bool     mla_s_f32 = S.mla_s_is_f32 && mb.active_mla_qk_is_f32();
    const uint32_t win_w     = (S.mla_win_width > 0u) ? S.mla_win_width : d.window_buf_cap;
    ops.push_back(detail_dag::make_mme_op(&qk_tmpl, S.q_all, win_kv_sent, S.mla_s,
                                          detail_dag::tpc_sob_bit(kT7_GlueM1), kM3_MlaQk));
    {
        const uint32_t n_groups = d.num_local_heads / 4u;
        const uint32_t items    = rows * n_groups;
        const ::ge::TpcTensorDataType s_dt = mla_s_f32 ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16;
        const uint32_t sm_flags = 1u /*SM_FLAG_WIN_ONLY*/ | (mla_s_f32 ? 4u /*SM_FLAG_S_F32*/ : 0u);
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.mla_s, s_dt, win_w, q_rows),
            dd_make_tpc_tensor_2d(S.mla_s, s_dt, win_w, q_rows),
            dd_make_tpc_tensor_2d(mask_sent, ::ge::kTpcDtBf16, win_w, rows),
            dd_make_tpc_tensor_2d(mask_sent, ::ge::kTpcDtBf16, win_w, rows),
            dd_make_tpc_tensor_1d(lw.attn_sink_va, ::ge::kTpcDtFp32, d.num_local_heads),
            dd_make_tpc_tensor_2d(S.mla_p, ::ge::kTpcDtBf16, win_w, q_rows),
            dd_make_tpc_tensor_2d(S.mla_p, ::ge::kTpcDtBf16, win_w, q_rows),
            dd_make_tpc_tensor_1d(S.mla_inv_l, ::ge::kTpcDtFp32, q_rows),
        };
        std::vector<uint32_t> srfs = {1u, sm_flags, dd_f32_bits(d.softmax_scale),
                                      d.num_local_heads, n_groups};
        ops.push_back(detail_dag::make_tpc_op(kb.dq_pcie_send_bf16, std::move(t), std::move(srfs),
                                              items, dd_active_tpcs(items),
                                              detail_dag::mme_sob_bit(kM3_MlaQk), kT8_Softmax));
    }
    ops.push_back(detail_dag::make_mme_op(&mb.mla_pv_w256_bf16, S.mla_p, win_kv_sent, S.mla_pv,
                                          detail_dag::tpc_sob_bit(kT8_Softmax), kM4_MlaPv));

    // PV * inv_l + inv RoPE + O-group -> `o_a` -> `o_b`
    if (oa_fp8) {
        {
            const uint32_t items = rows * d.o_local_groups;
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(S.mla_pv, ::ge::kTpcDtFp32, d.head_dim, q_rows),
                dd_make_tpc_tensor_2d(S.mla_pv, ::ge::kTpcDtFp32, d.head_dim, q_rows),
                dd_make_tpc_tensor_1d(S.mla_inv_l, ::ge::kTpcDtFp32, q_rows),
                dd_make_tpc_tensor_1d(S.mla_inv_l, ::ge::kTpcDtFp32, q_rows),
                dd_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
                dd_make_tpc_tensor_2d(ws.rope_base_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
                dd_make_tpc_tensor_3d(S.o_g_fp8[0], ::ge::kTpcDtFp8_143, d.o_group_in, d.o_local_groups, rows),
                dd_make_tpc_tensor_2d_strided(S.o_row_scale, ::ge::kTpcDtFp32, rows, d.o_local_groups, rs_stride),
                dd_make_tpc_tensor_2d(S.o_g_fp8[1], ::ge::kTpcDtFp8_143, d.o_group_in, rows),
            };
            ops.push_back(detail_dag::make_tpc_op(kb.mla_pv_oq_bf16, std::move(t), {4u, d.rope_dim},
                                                  items, dd_active_tpcs(items),
                                                  detail_dag::mme_sob_bit(kM4_MlaPv), kT9_PvOq));
        }
        ops.push_back(detail_dag::make_mme_op(&mb.o_a, S.o_g_fp8[0], lw.o_a_w_va, S.woa_raw[0],
                                              detail_dag::tpc_sob_bit(kT9_PvOq), kM5_OA));
        const uint32_t n_chunks = dd_ceil_div(d.o_lora_rank, 128u);
        const uint32_t g_cnt    = d.o_local_groups;
        const uint32_t box0     = std::max(1u, dd_ceil_div(n_chunks, kDirectMtpDefaultTpcCores));
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d_strided(S.woa_raw[0], ::ge::kTpcDtBf16,
                                          d.o_lora_rank, rows, g_cnt * d.o_lora_rank, g_cnt, d.o_lora_rank),
            dd_make_tpc_tensor_3d_strided(S.woa_raw[0], ::ge::kTpcDtBf16,
                                          d.o_lora_rank, rows, g_cnt * d.o_lora_rank, g_cnt, d.o_lora_rank),
            dd_make_tpc_tensor_2d_strided(S.o_row_scale, ::ge::kTpcDtFp32, rows, g_cnt, rs_stride),
            dd_make_tpc_tensor_2d(lw.o_a_s_va, ::ge::kTpcDtFp32, d.o_lora_rank, g_cnt),
        };
        ops.push_back(detail_dag::make_tpc_op_3d(kb.bf16_to_f8_row, std::move(t), {1u, rows, d.o_lora_rank},
                                                n_chunks, rows, g_cnt, box0, 1u, 1u,
                                                detail_dag::mme_sob_bit(kM5_OA), kT10_WoaResc));
    } else {
        // BF16 `attn_o_a_proj`: finalize FP32 `S.mla_pv * S.mla_inv_l` -> BF16 `S.mla_pv_bf16`,
        // then apply in-place tail-64 inverse RoPE + block-32 fake-quant via `kv_prep_fused_bf16` Mode 1
        // (matching `DirectDecodeEngine` bit-for-bit) before running `mb.o_a_bf16`.
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(S.mla_pv, ::ge::kTpcDtFp32, d.head_dim, q_rows),
                dd_make_tpc_tensor_1d(S.mla_inv_l, ::ge::kTpcDtFp32, q_rows),
                dd_make_tpc_tensor_1d(ws.ones_f32_va, ::ge::kTpcDtFp32, d.head_dim),
                dd_make_tpc_tensor_2d(S.mla_pv, ::ge::kTpcDtFp32, d.head_dim, q_rows),
                dd_make_tpc_tensor_2d(S.mla_pv_bf16, ::ge::kTpcDtBf16, d.head_dim, q_rows),
                dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
                dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
                dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            };
            std::vector<uint32_t> srfs = {0u /*mode=0*/, 4u /*DQ_FLAG_RAW_F32*/, dd_f32_bits(1.0f), 1u, 0u};
            ops.push_back(detail_dag::make_tpc_op(kb.dq_pcie_send_bf16, std::move(t), std::move(srfs),
                                                  q_rows, dd_active_tpcs(q_rows),
                                                  detail_dag::mme_sob_bit(kM4_MlaPv), kT9_PvOq));
        }
        {
            const uint32_t g_cnt = d.o_local_groups;
            const uint32_t h_per = std::max(1u, d.num_local_heads / g_cnt);
            const uint32_t pairs = rows * g_cnt;
            uint32_t br = 1u, bg = 1u;
            if (pairs > kDirectMtpDefaultTpcCores) {
                br = dd_ceil_div(rows, std::max(1u, kDirectMtpDefaultTpcCores / g_cnt));
            }
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_4d(S.mla_pv_bf16, ::ge::kTpcDtBf16, d.head_dim, h_per, g_cnt, rows),
                dd_make_tpc_tensor_2d(S.mla_pv_bf16, ::ge::kTpcDtBf16, d.head_dim, 1u),
                dd_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
                dd_make_tpc_tensor_2d(ws.rope_base_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
                dd_make_tpc_tensor_4d(S.mla_pv_bf16, ::ge::kTpcDtBf16, d.head_dim, h_per, g_cnt, rows),
            };
            ops.push_back(detail_dag::make_tpc_op_3d(
                kb.kv_prep_fused_bf16, std::move(t), {1u /*mode=1*/, 0u, 1u /*inverse*/, d.rope_dim},
                h_per, rows, g_cnt, h_per, br, bg,
                detail_dag::tpc_sob_bit(kT9_PvOq), kT10_WoaResc));
        }
        ops.push_back(detail_dag::make_mme_op(&mb.o_a_bf16, S.mla_pv_bf16, lw.o_a_w_va, S.woa_raw[0],
                                              detail_dag::tpc_sob_bit(kT10_WoaResc), kM5_OA));
    }

    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.woa_raw[0], ::ge::kTpcDtBf16, d.wob_in, rows),
            dd_make_tpc_tensor_2d(S.wob_fp8, ::ge::kTpcDtFp8_143, d.wob_in, rows),
            dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.o_b_s_va, ::ge::kTpcDtFp32, 1u),
        };
        const uint32_t wait_obq = oa_fp8 ? detail_dag::tpc_sob_bit(kT10_WoaResc)
                                         : detail_dag::mme_sob_bit(kM5_OA);
        ops.push_back(detail_dag::make_tpc_op(kb.bf16_to_f8_row, std::move(t), {3u, rows, d.wob_in},
                                              rows, dd_active_tpcs(rows), wait_obq, kT11_WobQ));
    }

    ops.push_back(detail_dag::make_mme_op(&mb.o_b, S.wob_fp8, lw.o_b_w_va, S.attn_raw,
                                          detail_dag::tpc_sob_bit(kT11_WobQ), kM6_OB));

    // Overlapped with `o_b` MME: `mhc_sinkhorn_f32` -> `ws.attn_hc_{pre,post,comb}_va`
    if (inline_hc) {
        const uint32_t tiles = dd_ceil_div(rows, 64u);
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(ws.hc_raw_mixes_va, ::ge::kTpcDtFp32, rows, 24u),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.hc_attn_scale_va, ::ge::kTpcDtFp32, 3u),
            dd_make_tpc_tensor_1d(lw.hc_attn_base_va, ::ge::kTpcDtFp32, 24u),
            dd_make_tpc_tensor_2d(ws.attn_hc_pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.attn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.attn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
        };
        std::vector<uint32_t> srfs = {
            dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.hc_pre_eps),
            dd_f32_bits(d.hc_sinkhorn_eps), dd_f32_bits(d.hc_post_mult), d.hc_sinkhorn_iters,
        };
        ops.push_back(detail_dag::make_tpc_op(kb.hc_sinkhorn_f32, std::move(t), std::move(srfs),
                                              tiles, dd_active_tpcs(tiles),
                                              detail_dag::mme_sob_bit(kM1_HcProj), -1));
    }

    // Terminal: dequant `o_b` -> `comm_tx_va` for TP4 Attention AllReduce
    {
        const uint32_t n_parts = (rows <= 8u) ? 4u : 1u;
        const uint32_t items   = rows * n_parts;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.attn_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.o_b_s_va, ::ge::kTpcDtFp32, d.hidden_size),
            dd_make_tpc_tensor_2d(S.attn_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(comm_tx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
        };
        std::vector<uint32_t> srfs = {0u, 0u, dd_f32_bits(1.0f), n_parts, stage};
        ops.push_back(detail_dag::make_tpc_op(kb.dq_pcie_send_bf16, std::move(t), std::move(srfs),
                                              items, dd_active_tpcs(items),
                                              detail_dag::mme_sob_bit(kM6_OB), -1));
    }

    return ops;
}

// Builds ONE unbroken FFN-Prep chain for DSpark stage `stage in {0, 1, 2}`:
//   post-attn mHC scatter -> {hc_proj_bf16 || ffn_norm -> Q32+FP8} ->
//   {router_bf16 -> router_f32 -> route_rmw_i32 (E=128, topk=3, 32 local experts)} ||
//   {shared_up -> shared_mid_f8 -> shared_down} || mhc_sinkhorn_f32.
inline std::vector<::ge::ChainOpSpec> build_dspark_stage_ffn_chain_ops(
    uint32_t stage,
    uint32_t rows,
    uint32_t rank,
    const DirectMtpDims& d,
    const DirectMtpConfig& cfg,
    const DirectMtpDSparkDraftSramLayout& S,
    const DirectMtpKernelBank& kb,
    const DirectMtpMmeBank& mb,
    const DirectMtpDSparkWeights& w,
    const DirectMtpDSparkWorkspaceVas& ws,
    uint64_t comm_rx_va,
    uint64_t comm_tx_va,
    bool with_shared_expert) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(14u);

    const DirectMtpLayerWeights& lw = w.stages[stage];
    const bool inline_hc = cfg.dspark_use_inline_hc &&
                           DirectMtpMmeBank::tmpl_ready(mb.hc_proj_bf16) &&
                           lw.hc_ffn_fn_va != 0ULL && lw.hc_ffn_scale_va != 0ULL &&
                           lw.hc_ffn_base_va != 0ULL;
    const bool routed    = cfg.dspark_use_routed_moe;
    const uint64_t pos_sent   = make_mtp_sentinel_va(MtpEcbPatchTag::kKvPosAddr);
    const uint64_t bias_vl_va = (lw.gate_bias_vl_va != 0ULL) ? lw.gate_bias_vl_va : lw.gate_bias_va;
    const uint64_t is_img_va  = (ws.is_image_va != 0ULL) ? ws.is_image_va : pos_sent;

    constexpr int32_t kT0_PostMs   = 0;
    constexpr int32_t kT1_Norm     = 1;
    constexpr int32_t kT2_NormQ    = 2;
    constexpr int32_t kT3_Swiglu   = 3;
    constexpr int32_t kT4_Topk     = 4;
    constexpr int32_t kT5_Sink     = 5;

    constexpr int32_t kM0_Router   = 0;
    constexpr int32_t kM1_SharedUp = 1;
    constexpr int32_t kM2_HcProj   = 2;
    constexpr int32_t kM3_SharedDn = 3;

    if (inline_hc) {
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
                dd_make_tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(ws.attn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.attn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
                dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_1d(lw.ffn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
                dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_2d(S.ffn_x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
                dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
            };
            ops.push_back(detail_dag::make_tpc_op(
                kb.hc_fused_fp8, std::move(t),
                {0u /*mode=0 post+ms*/, 0u, dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.rms_norm_eps), rows},
                rows, dd_active_tpcs(rows), 0u, kT0_PostMs));
        }
        ops.push_back(detail_dag::make_mme_op(&mb.hc_proj_bf16, lw.hc_ffn_fn_va, ws.x_res_va,
                                              ws.hc_raw_mixes_va,
                                              detail_dag::tpc_sob_bit(kT0_PostMs), kM2_HcProj));
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
                dd_make_tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(ws.attn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.attn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
                dd_make_tpc_tensor_2d(ws.attn_hc_pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_1d(lw.ffn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
                dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_2d(S.ffn_x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
                dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
            };
            ops.push_back(detail_dag::make_tpc_op(
                kb.hc_fused_fp8, std::move(t),
                {1u /*mode=1 pre+norm*/, 2u /*WRITE_NORM*/, dd_f32_bits(d.hc_rms_eps),
                 dd_f32_bits(d.rms_norm_eps), rows},
                rows, dd_active_tpcs(rows), detail_dag::tpc_sob_bit(kT0_PostMs), kT1_Norm));
        }
    } else {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
            dd_make_tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.attn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.attn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            dd_make_tpc_tensor_2d(ws.attn_hc_pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(lw.ffn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.ffn_x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
        };
        ops.push_back(detail_dag::make_tpc_op(
            kb.hc_fused_fp8, std::move(t),
            {2u, 2u | 16u /*WRITE_NORM|SKIP_MS*/, dd_f32_bits(d.hc_rms_eps),
             dd_f32_bits(d.rms_norm_eps), rows},
            rows, dd_active_tpcs(rows), 0u, kT1_Norm));
    }

    // Q32 + FP8_143 quant of `S.ffn_x_norm` -> HBM `ws.ffn_x_fp8_va`, `ws.ffn_x_scale_va`
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.ffn_x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.shared_up_s_va, ::ge::kTpcDtFp32, 1u),
        };
        ops.push_back(detail_dag::make_tpc_op(kb.bf16_to_f8_row, std::move(t), {3u, rows, d.hidden_size},
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT1_Norm), kT2_NormQ));
    }

    if (routed) {
        ops.push_back(detail_dag::make_mme_op(&mb.router_bf16, S.ffn_x_norm, lw.gate_weight_va,
                                              S.router_logits, detail_dag::tpc_sob_bit(kT1_Norm), kM0_Router));
    }

    if (with_shared_expert) {
        ops.push_back(detail_dag::make_mme_op(&mb.shared_up, ws.ffn_x_fp8_va, lw.shared_up_w_va,
                                              S.se_gu_raw, detail_dag::tpc_sob_bit(kT2_NormQ), kM1_SharedUp));
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(S.se_gu_raw, ::ge::kTpcDtBf16, 2u * d.shared_inter, rows),
                dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(lw.shared_up_s_va, ::ge::kTpcDtFp32, 2u * d.shared_inter),
                dd_make_tpc_tensor_2d(S.se_hq, ::ge::kTpcDtFp8_143, d.shared_inter, rows),
                dd_make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
            };
            std::vector<uint32_t> srfs = {dd_f32_bits(d.swiglu_limit), rows, d.shared_inter, 0u};
            ops.push_back(detail_dag::make_tpc_op(kb.shared_mid_f8, std::move(t), std::move(srfs),
                                                  rows, dd_active_tpcs(rows),
                                                  detail_dag::mme_sob_bit(kM1_SharedUp), kT3_Swiglu));
        }
        ops.push_back(detail_dag::make_mme_op(&mb.shared_down, S.se_hq, lw.shared_down_w_va,
                                              ws.se_out_hbm_va,
                                              detail_dag::tpc_sob_bit(kT3_Swiglu), kM3_SharedDn));
    }

    if (routed) {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.router_logits, ::ge::kTpcDtFp32, d.num_routed_experts, rows),
            dd_make_tpc_tensor_1d(lw.gate_bias_va, ::ge::kTpcDtFp32, d.num_routed_experts),
            dd_make_tpc_tensor_1d(bias_vl_va, ::ge::kTpcDtFp32, d.num_routed_experts),
            dd_make_tpc_tensor_1d(is_img_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(ws.topk_idx_va, ::ge::kTpcDtInt32, d.topk, rows),
            dd_make_tpc_tensor_2d(ws.topk_w_va, ::ge::kTpcDtFp32, d.topk, rows),
        };
        const uint32_t use_vl = (lw.gate_bias_vl_va != 0ULL && lw.gate_bias_vl_va != lw.gate_bias_va) ? 1u : 0u;
        std::vector<uint32_t> srfs = {
            d.topk, dd_f32_bits(1.0f / d.gate_temp), dd_f32_bits(d.route_scale), use_vl, 1u /*renorm*/,
        };
        ops.push_back(detail_dag::make_tpc_op(kb.router_f32, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::mme_sob_bit(kM0_Router), kT4_Topk));
    }

    if (inline_hc) {
        const uint32_t tiles = dd_ceil_div(rows, 64u);
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(ws.hc_raw_mixes_va, ::ge::kTpcDtFp32, rows, 24u),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.hc_ffn_scale_va, ::ge::kTpcDtFp32, 3u),
            dd_make_tpc_tensor_1d(lw.hc_ffn_base_va, ::ge::kTpcDtFp32, 24u),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.ffn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
        };
        std::vector<uint32_t> srfs = {
            dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.hc_pre_eps),
            dd_f32_bits(d.hc_sinkhorn_eps), dd_f32_bits(d.hc_post_mult), d.hc_sinkhorn_iters,
        };
        ops.push_back(detail_dag::make_tpc_op(kb.hc_sinkhorn_f32, std::move(t), std::move(srfs),
                                              tiles, dd_active_tpcs(tiles),
                                              detail_dag::mme_sob_bit(kM2_HcProj), kT5_Sink));
    }

    if (routed) {
        // 1-TPC pinned ascending EP4 route sort (`E=128, topk=3`, 32 local experts, strided EP)
        const bool     write_host = (ws.host_n_used_dev_va != 0ULL && ws.host_n_used_ptr != nullptr);
        const uint32_t e_local    = d.local_routed_experts();
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(ws.topk_idx_va, ::ge::kTpcDtInt32, d.topk, rows),
            dd_make_tpc_tensor_2d(ws.topk_w_va, ::ge::kTpcDtFp32, d.topk, rows),
            dd_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
        };
        detail_dag::append_route_tier_tensors(t, ws.rmw_meta_cap8_va, ws.rmw_w_cap8_va,
                                              kDirectMtpDSparkRmwCap, kDirectMtpDSparkRouteSlots);
        t.push_back(dd_make_tpc_tensor_1d(write_host ? ws.host_n_used_dev_va : ws.dev_route_meta_va,
                                          ::ge::kTpcDtInt32, 1u));
        t.push_back(dd_make_tpc_tensor_1d(ws.dev_route_meta_va, ::ge::kTpcDtInt32, 2u));
        const uint32_t route_flags = 1u /*CHECK_POS*/ | 2u /*STRIDED_EP*/ | 4u /*LAYOUT_2D*/ |
                                     (write_host ? 0u : 32u /*SKIP_HOST*/);
        std::vector<uint32_t> srfs = {rows, d.topk, e_local, rank, d.world_size, route_flags};
        ops.push_back(detail_dag::make_tpc_op(kb.route_rmw_i32, std::move(t), std::move(srfs),
                                              1u, 1u, detail_dag::tpc_sob_bit(kT4_Topk), -1, true));
    } else {
        const uint32_t n_parts = (rows <= 8u) ? 4u : 1u;
        const uint32_t items   = rows * n_parts;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(ws.se_out_hbm_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.shared_down_s_va, ::ge::kTpcDtFp32, d.hidden_size),
            dd_make_tpc_tensor_2d(ws.se_out_hbm_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(comm_tx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_1d(ws.sig_scratch_va, ::ge::kTpcDtInt32, 1u),
        };
        const uint32_t wait_m = with_shared_expert ? detail_dag::mme_sob_bit(kM3_SharedDn)
                                                   : detail_dag::tpc_sob_bit(kT2_NormQ);
        ops.push_back(detail_dag::make_tpc_op(kb.dq_pcie_send_bf16, std::move(t),
                                              {0u, 0u, dd_f32_bits(1.0f), n_parts, stage},
                                              items, dd_active_tpcs(items), wait_m, -1));
    }

    return ops;
}

// Builds ONE exact-K 3-OP RMW-MoE chain for DSpark routed MoE (`E=128`, 32 local experts/rank, cap=8).
// Uses Host-ECB sentinels for stage FP4 VAs (`kFp4Pk13Addr..kFp4Cs2Addr`), `kSharedDownScaleAddr`,
// and `kCommTxAddr` so one pre-compiled table serves all 3 DSpark stages with < 0.3 us/stage patch!
inline std::vector<::ge::ChainOpSpec> build_dspark_rmw_moe_chain_ops(
    uint32_t k_exp,
    uint32_t start_slot,
    uint32_t rows,
    bool emit_final_bf16,
    bool add_shared_in_epilogue,
    const DirectMtpDims& d,
    const DirectDecodeRmwSramLayout& S,
    const DirectMtpKernelBank& kb,
    const DirectMtpMmeBank& mb,
    const DirectMtpDSparkWorkspaceVas& ws,
    bool per_expert_va_patch = false) {
    std::vector<::ge::ChainOpSpec> ops;
    const uint32_t H   = d.hidden_size;
    const uint32_t I   = d.moe_inter;
    const uint32_t E   = d.local_routed_experts();
    const uint32_t cap = kDirectMtpDSparkRmwCap;
    const uint32_t tot = kDirectMtpDSparkRouteSlots;
    const uint32_t w13_stride = (H / 2u) * (2u * I);
    const uint32_t s13_stride = (H / 32u) * (2u * I);
    const uint32_t w2_stride  = (I / 2u) * H;
    const uint32_t s2_stride  = (I / 32u) * H;

    const uint64_t pk13_va  = make_mtp_sentinel_va(MtpEcbPatchTag::kFp4Pk13Addr);
    const uint64_t st13_va  = make_mtp_sentinel_va(MtpEcbPatchTag::kFp4St13Addr);
    const uint64_t cc13_va  = make_mtp_sentinel_va(MtpEcbPatchTag::kFp4Cc13Addr);
    const uint64_t cs13_va  = make_mtp_sentinel_va(MtpEcbPatchTag::kFp4Cs13Addr);
    const uint64_t pk2_va   = make_mtp_sentinel_va(MtpEcbPatchTag::kFp4Pk2Addr);
    const uint64_t st2_va   = make_mtp_sentinel_va(MtpEcbPatchTag::kFp4St2Addr);
    const uint64_t cc2_va   = make_mtp_sentinel_va(MtpEcbPatchTag::kFp4Cc2Addr);
    const uint64_t cs2_va   = make_mtp_sentinel_va(MtpEcbPatchTag::kFp4Cs2Addr);
    const uint64_t sh_cs_va = make_mtp_sentinel_va(MtpEcbPatchTag::kSharedDownScaleAddr);
    const uint64_t fin_va   = make_mtp_sentinel_va(MtpEcbPatchTag::kCommTxAddr);
    const uint64_t meta_va  = make_mtp_sentinel_va(MtpEcbPatchTag::kRmwMetaAddr);
    const uint64_t wt_va    = make_mtp_sentinel_va(MtpEcbPatchTag::kRmwWeightAddr);

    auto push_mode2 = [&](int32_t sc_slot, uint32_t sc_b, uint32_t wait_mask) {
        const uint32_t flg = (sc_slot >= 0 ? 4u /*w_in_swiglu*/ : 0u) | 64u /*zero_acc*/ |
                             (add_shared_in_epilogue ? 32u /*sh_rescale*/ : 16u /*skip_shared*/);
        const uint32_t cap_rows = (rows << 16u) | cap;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.rmw_slot[2u], ::ge::kTpcDtUint8, I / 2u, H),
            dd_make_tpc_tensor_2d(S.rmw_slot[2u], ::ge::kTpcDtUint8, I / 32u, H),
            dd_make_tpc_tensor_2d(cc2_va, ::ge::kTpcDtUint8, H, E),
            dd_make_tpc_tensor_2d(S.rmw_slot[2u], ::ge::kTpcDtFp8_143, I, H),
            dd_make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, tot),
            dd_make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, tot),
            dd_make_tpc_tensor_1d(sh_cs_va, ::ge::kTpcDtFp32, H),
            dd_make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
            dd_make_tpc_tensor_2d(ws.se_out_hbm_va, ::ge::kTpcDtBf16, H, rows),
            dd_make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(fin_va, ::ge::kTpcDtBf16, H, rows),
            dd_make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.out_raw[sc_b], ::ge::kTpcDtBf16, H, cap),
            dd_make_tpc_tensor_1d(S.hs_tile[sc_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, rows),
        };
        std::vector<uint32_t> srfs = {2u, static_cast<uint32_t>(-1), static_cast<uint32_t>(sc_slot),
                                      static_cast<uint32_t>(-1), cap_rows, dd_f32_bits(d.swiglu_limit), flg};
        ops.push_back(detail_dag::make_tpc_op(kb.rmw_2op_f8, std::move(t), std::move(srfs),
                                              kDirectMtpDefaultTpcCores, kDirectMtpDefaultTpcCores,
                                              wait_mask, -1));
    };

    if (k_exp == 0u) {
        if (emit_final_bf16) push_mode2(-1, 0u, 0u);
        return ops;
    }

    ops.reserve(static_cast<size_t>(k_exp) * (per_expert_va_patch ? 5u : 4u) + 2u);
    uint32_t next_tpc_sob = 0u;
    uint32_t next_mme_sob = 0u;
    auto alloc_tpc_sob = [&]() noexcept -> int32_t { return static_cast<int32_t>((next_tpc_sob++) & 15u); };
    auto alloc_mme_sob = [&]() noexcept -> int32_t { return static_cast<int32_t>((next_mme_sob++) & 7u); };

    auto push_mode0 = [&](int32_t sc_slot, uint32_t sc_b, int32_t exp_slot, uint32_t g_b,
                          uint32_t wait_mask, int32_t sig_slot) {
        const uint32_t flg = ((exp_slot >= 0) ? 1u /*do_gather*/ : 0u) | 4u /*w_in_swiglu*/;
        const uint64_t p_va = (exp_slot >= 0) ? pk13_va : S.rmw_slot[0];
        const uint64_t s_va = (exp_slot >= 0) ? st13_va : S.rmw_slot[0];
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d_strided(p_va, ::ge::kTpcDtUint8, H / 2u, 2u * I, H / 2u, E, w13_stride),
            dd_make_tpc_tensor_3d_strided(s_va, ::ge::kTpcDtUint8, H / 32u, 2u * I, H / 32u, E, s13_stride),
            dd_make_tpc_tensor_2d(cc13_va, ::ge::kTpcDtUint8, 2u * I, E),
            dd_make_tpc_tensor_2d(S.rmw_slot[0], ::ge::kTpcDtFp8_143, H, 2u * I),
            dd_make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, tot),
            dd_make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, tot),
            dd_make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * I, E),
            dd_make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
            dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, rows),
            dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.x_tile[g_b], ::ge::kTpcDtFp8_143, H, cap),
            dd_make_tpc_tensor_1d(S.xs_tile[g_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(S.out_raw[sc_b], ::ge::kTpcDtBf16, H, cap),
            dd_make_tpc_tensor_1d(S.hs_tile[sc_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, rows),
        };
        std::vector<uint32_t> srfs = {0u, static_cast<uint32_t>(-1), static_cast<uint32_t>(sc_slot),
                                      static_cast<uint32_t>(exp_slot), cap, dd_f32_bits(d.swiglu_limit), flg};
        ops.push_back(detail_dag::make_tpc_op(kb.rmw_2op_f8, std::move(t), std::move(srfs),
                                              kDirectMtpDefaultTpcCores, kDirectMtpDefaultTpcCores,
                                              wait_mask, sig_slot));
    };

    // Mode 0 (per-expert `.bnzw` VA patching): splits `w1 -> rmw_slot[0]` (with gather) + `w3 -> rmw_slot[1]`
    // so non-contiguous `.bnzw` expert weights unpack directly into contiguous `rmw_slot[0..1]` for one fused MME.
    auto push_mode0_split_bnzw = [&](uint32_t rel_slot, int32_t exp_slot, uint32_t g_b,
                                     uint32_t wait_mask, int32_t sig_w1, int32_t sig_w3) {
        const uint64_t w1_pk = make_mtp_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW1Pk);
        const uint64_t w1_st = make_mtp_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW1St);
        const uint64_t w3_pk = make_mtp_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW3Pk);
        const uint64_t w3_st = make_mtp_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW3St);
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(w1_pk, ::ge::kTpcDtUint8, H / 2u, I),
                dd_make_tpc_tensor_2d(w1_st, ::ge::kTpcDtUint8, H / 32u, I),
                dd_make_tpc_tensor_2d_strided(cc13_va, ::ge::kTpcDtUint8, I, E, 2u * I),
                dd_make_tpc_tensor_2d(S.rmw_slot[0], ::ge::kTpcDtFp8_143, H, I),
                dd_make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, tot),
                dd_make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, tot),
                dd_make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * I, E),
                dd_make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
                dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, rows),
                dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_2d(S.x_tile[g_b], ::ge::kTpcDtFp8_143, H, cap),
                dd_make_tpc_tensor_1d(S.xs_tile[g_b], ::ge::kTpcDtFp32, cap),
                dd_make_tpc_tensor_2d(S.out_raw[0], ::ge::kTpcDtBf16, H, cap),
                dd_make_tpc_tensor_1d(S.hs_tile[0], ::ge::kTpcDtFp32, cap),
                dd_make_tpc_tensor_2d(ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, rows),
            };
            ops.push_back(detail_dag::make_tpc_op(
                kb.rmw_2op_f8, std::move(t),
                {0u, static_cast<uint32_t>(-1), static_cast<uint32_t>(-1), static_cast<uint32_t>(exp_slot),
                 cap, dd_f32_bits(d.swiglu_limit), 1u /*do_gather*/ | 4u /*w_in_swiglu*/},
                kDirectMtpDefaultTpcCores, kDirectMtpDefaultTpcCores, wait_mask, sig_w1));
        }
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(w3_pk, ::ge::kTpcDtUint8, H / 2u, I),
                dd_make_tpc_tensor_2d(w3_st, ::ge::kTpcDtUint8, H / 32u, I),
                dd_make_tpc_tensor_2d_strided(cc13_va + I, ::ge::kTpcDtUint8, I, E, 2u * I),
                dd_make_tpc_tensor_2d(S.rmw_slot[1], ::ge::kTpcDtFp8_143, H, I),
                dd_make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, tot),
                dd_make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, tot),
                dd_make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * I, E),
                dd_make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
                dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, rows),
                dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_2d(S.x_tile[g_b], ::ge::kTpcDtFp8_143, H, cap),
                dd_make_tpc_tensor_1d(S.xs_tile[g_b], ::ge::kTpcDtFp32, cap),
                dd_make_tpc_tensor_2d(S.out_raw[0], ::ge::kTpcDtBf16, H, cap),
                dd_make_tpc_tensor_1d(S.hs_tile[0], ::ge::kTpcDtFp32, cap),
                dd_make_tpc_tensor_2d(ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, rows),
            };
            ops.push_back(detail_dag::make_tpc_op(
                kb.rmw_2op_f8, std::move(t),
                {0u, static_cast<uint32_t>(-1), static_cast<uint32_t>(-1), static_cast<uint32_t>(exp_slot),
                 cap, dd_f32_bits(d.swiglu_limit), 4u /*w_in_swiglu, no duplicate gather*/},
                kDirectMtpDefaultTpcCores, kDirectMtpDefaultTpcCores,
                detail_dag::tpc_sob_bit(static_cast<uint32_t>(sig_w1)), sig_w3));
        }
    };

    auto push_mode1 = [&](uint32_t rel_slot, int32_t sw_slot, uint32_t sw_b, int32_t sc_slot, uint32_t sc_b,
                          int32_t exp_slot, uint32_t wait_mask, int32_t sig_slot) {
        const uint32_t flg = 4u /*w_in_swiglu*/ | 8u /*apply_q32*/;
        const ::ge::BlockTpcTensor w2_pk_t =
            per_expert_va_patch
                ? dd_make_tpc_tensor_2d(make_mtp_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW2Pk),
                                        ::ge::kTpcDtUint8, I / 2u, H)
                : dd_make_tpc_tensor_3d_strided(pk2_va, ::ge::kTpcDtUint8, I / 2u, H, I / 2u, E, w2_stride);
        const ::ge::BlockTpcTensor w2_st_t =
            per_expert_va_patch
                ? dd_make_tpc_tensor_2d(make_mtp_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW2St),
                                        ::ge::kTpcDtUint8, I / 32u, H)
                : dd_make_tpc_tensor_3d_strided(st2_va, ::ge::kTpcDtUint8, I / 32u, H, I / 32u, E, s2_stride);
        std::vector<::ge::BlockTpcTensor> t = {
            w2_pk_t,
            w2_st_t,
            dd_make_tpc_tensor_2d(cc2_va, ::ge::kTpcDtUint8, H, E),
            dd_make_tpc_tensor_2d(S.rmw_slot[2u + sw_b], ::ge::kTpcDtFp8_143, I, H),
            dd_make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, tot),
            dd_make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, tot),
            dd_make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * I, E),
            dd_make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
            dd_make_tpc_tensor_2d(S.gu_raw[sw_b], ::ge::kTpcDtBf16, 2u * I, cap),
            dd_make_tpc_tensor_1d(S.xs_tile[sw_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(S.hq_tile[sw_b], ::ge::kTpcDtFp8_143, I, cap),
            dd_make_tpc_tensor_1d(S.hs_tile[sw_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(S.out_raw[sc_b], ::ge::kTpcDtBf16, H, cap),
            dd_make_tpc_tensor_1d(S.hs_tile[sc_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, rows),
        };
        std::vector<uint32_t> srfs = {1u, static_cast<uint32_t>(sw_slot), static_cast<uint32_t>(sc_slot),
                                      static_cast<uint32_t>(exp_slot), cap, dd_f32_bits(d.swiglu_limit), flg};
        ops.push_back(detail_dag::make_tpc_op(kb.rmw_2op_f8, std::move(t), std::move(srfs),
                                              kDirectMtpDefaultTpcCores, kDirectMtpDefaultTpcCores,
                                              wait_mask, sig_slot));
    };

    int32_t m_w13     = alloc_mme_sob();
    int32_t m_w2_prev = -1;
    if (per_expert_va_patch) {
        const int32_t t_w1 = alloc_tpc_sob();
        const int32_t t_w3 = alloc_tpc_sob();
        push_mode0_split_bnzw(0u, static_cast<int32_t>(start_slot), 0u, 0u, t_w1, t_w3);
        ops.push_back(detail_dag::make_mme_op(
            &mb.moe_w13_cap8, S.x_tile[0], S.rmw_slot[0], S.gu_raw[0],
            detail_dag::tpc_sob_bit(static_cast<uint32_t>(t_w1)) |
                detail_dag::tpc_sob_bit(static_cast<uint32_t>(t_w3)),
            m_w13));
    } else {
        const int32_t t_w13_0 = alloc_tpc_sob();
        push_mode0(-1, 0u, static_cast<int32_t>(start_slot), 0u, 0u, t_w13_0);
        ops.push_back(detail_dag::make_mme_op(&mb.moe_w13_cap8, S.x_tile[0], S.rmw_slot[0], S.gu_raw[0],
                                              detail_dag::tpc_sob_bit(static_cast<uint32_t>(t_w13_0)), m_w13));
    }

    int32_t m_last_w2 = -1;
    for (uint32_t k = 0u; k < k_exp; ++k) {
        const uint32_t b   = k & 1u;
        const uint32_t bn  = b ^ 1u;
        const bool     hn  = (k + 1u < k_exp);
        const int32_t  t1  = alloc_tpc_sob();
        const int32_t  mw2 = alloc_mme_sob();
        const uint32_t wm1 = detail_dag::mme_sob_bit(static_cast<uint32_t>(m_w13)) |
                             ((m_w2_prev >= 0) ? detail_dag::mme_sob_bit(static_cast<uint32_t>(m_w2_prev)) : 0u);
        push_mode1(k, static_cast<int32_t>(start_slot + k), b,
                   (k >= 1u) ? static_cast<int32_t>(start_slot + k - 1u) : -1, bn,
                   static_cast<int32_t>(start_slot + k), wm1, t1);
        ops.push_back(detail_dag::make_mme_op(&mb.moe_w2_cap8, S.hq_tile[b], S.rmw_slot[2u + b],
                                              S.out_raw[b],
                                              detail_dag::tpc_sob_bit(static_cast<uint32_t>(t1)), mw2));
        if (hn) {
            const int32_t m_next = alloc_mme_sob();
            if (per_expert_va_patch) {
                const int32_t t_w1 = alloc_tpc_sob();
                const int32_t t_w3 = alloc_tpc_sob();
                push_mode0_split_bnzw(k + 1u, static_cast<int32_t>(start_slot + k + 1u), bn,
                                      detail_dag::tpc_sob_bit(static_cast<uint32_t>(t1)), t_w1, t_w3);
                ops.push_back(detail_dag::make_mme_op(
                    &mb.moe_w13_cap8, S.x_tile[bn], S.rmw_slot[0], S.gu_raw[bn],
                    detail_dag::tpc_sob_bit(static_cast<uint32_t>(t_w1)) |
                        detail_dag::tpc_sob_bit(static_cast<uint32_t>(t_w3)),
                    m_next));
            } else {
                const int32_t t_next = alloc_tpc_sob();
                push_mode0(-1, 0u, static_cast<int32_t>(start_slot + k + 1u), bn,
                           detail_dag::tpc_sob_bit(static_cast<uint32_t>(t1)), t_next);
                ops.push_back(detail_dag::make_mme_op(&mb.moe_w13_cap8, S.x_tile[bn], S.rmw_slot[0],
                                                      S.gu_raw[bn],
                                                      detail_dag::tpc_sob_bit(static_cast<uint32_t>(t_next)),
                                                      m_next));
            }
            m_w2_prev = mw2;
            m_w13     = m_next;
        } else {
            m_last_w2 = mw2;
        }
    }

    const uint32_t wait_fin = (m_last_w2 >= 0) ? detail_dag::mme_sob_bit(static_cast<uint32_t>(m_last_w2)) : 0u;
    const uint32_t bl       = (k_exp - 1u) & 1u;
    if (emit_final_bf16) {
        push_mode2(static_cast<int32_t>(start_slot + k_exp - 1u), bl, wait_fin);
    } else {
        push_mode0(static_cast<int32_t>(start_slot + k_exp - 1u), bl, -1, 0u, wait_fin, -1);
    }
    return ops;
}

// Builds ONE unbroken Epilogue chain after Stage 2 FFN AllReduce:
//   stage-2 post-FFN mHC scatter -> `mtp_final_norm` -> `lm_head_shortlist` ->
//   24-TPC on-device `topk64` (writes compact per-shard top-64 into HBM: `rows * 64 * 8 B` packed).
inline std::vector<::ge::ChainOpSpec> build_dspark_epilogue_chain_ops(
    uint32_t rows,
    uint32_t rank,
    const DirectMtpDims& d,
    const DirectMtpConfig& cfg,
    const DirectMtpDSparkDraftSramLayout& S,
    const DirectMtpKernelBank& kb,
    const DirectMtpMmeBank& mb,
    const DirectMtpDSparkWeights& w,
    const DirectMtpDSparkWorkspaceVas& ws,
    uint64_t comm_rx_va) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(6u);

    const uint32_t vocab_local  = d.vocab_local();
    const uint32_t vocab_offset = rank * vocab_local;
    const uint64_t vals_sent    = make_mtp_sentinel_va(MtpEcbPatchTag::kTopk64ValsAddr);
    const uint64_t ids_sent     = make_mtp_sentinel_va(MtpEcbPatchTag::kTopk64IdsAddr);
    const uint64_t logits_sent  = make_mtp_sentinel_va(MtpEcbPatchTag::kDSparkLogitsAddr);

    constexpr int32_t kT0_PostFfn    = 0;
    constexpr int32_t kT1_FinalNorm  = 1;
    constexpr int32_t kT2_TopkScan   = 2;
    constexpr int32_t kM0_LmHead     = 0;

    // Op 0 (TPC): Stage-2 post-FFN residual scatter into `ws.x_res_va`
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
            dd_make_tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.ffn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(w.mtp_final_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.lm_in_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.x_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
        };
        ops.push_back(detail_dag::make_tpc_op(
            kb.hc_fused_fp8, std::move(t),
            {0u /*mode=0 post only*/, 16u /*HCF_FLAG_SKIP_MS*/, dd_f32_bits(d.hc_rms_eps),
             dd_f32_bits(d.rms_norm_eps), rows},
            rows, dd_active_tpcs(rows), 0u, kT0_PostFfn));
    }

    // Op 1 (TPC): `mtp_final_norm` (collapse `ws.x_res_va` w/ stage-2 `ws.pre_mix_va` + RMSNorm)
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(w.mtp_final_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_2d(S.lm_in_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.lm_in_bf16, ::ge::kTpcDtBf16, d.hidden_size, rows),
        };
        std::vector<uint32_t> srfs = {dd_f32_bits(d.rms_norm_eps), 3u /*hc_pre | write BF16 out*/};
        ops.push_back(detail_dag::make_tpc_op(kb.hc_norm_q32_bf16, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT0_PostFfn), kT1_FinalNorm));
    }

    if (!cfg.dspark_use_topk64) {
        // Fallback: full FP32 vocab-sharded logits directly to HBM `logits_sent`
        ops.push_back(detail_dag::make_mme_op(&mb.lm_head_bf16, S.lm_in_bf16, w.lm_head_w_va,
                                              logits_sent, detail_dag::tpc_sob_bit(kT1_FinalNorm), -1));
        return ops;
    }

    const bool use_f32_topk = S.topk64_is_f32 && mb.has_shortlist_f32() && kb.topk64_f32.valid();
    const ::ge::MmeDescriptorTemplate& lm_tmpl =
        use_f32_topk ? mb.lm_head_shortlist_f32 : mb.lm_head_shortlist_bf16;
    const DirectDecodeKernelEntry& topk_kern =
        use_f32_topk ? kb.topk64_f32 : kb.topk64_bf16;
    const uint64_t logits_sram_va = use_f32_topk ? S.logits_f32 : S.logits_bf16;
    const ::ge::TpcTensorDataType val_dt = use_f32_topk ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16;

    // Op 2 (MME): vocab-sharded `lm_head_shortlist` (gold FP32 preferred -> BF16 fallback) directly in SRAM
    ops.push_back(detail_dag::make_mme_op(&lm_tmpl, S.lm_in_bf16, w.lm_head_w_va,
                                          logits_sram_va, detail_dag::tpc_sob_bit(kT1_FinalNorm), kM0_LmHead));

    const uint32_t chunks     = std::max(1u, S.topk64_chunks);
    const uint32_t chunk_size = S.topk64_chunk_size;
    const uint32_t top_k      = kDirectMtpDSparkTopk64;
    const uint32_t total_ch_r = chunks * rows;

    // Op 3 (TPC): `banz_topk64_fast_f32` (preferred) or `banz_topk64_fast_bf16` Mode 0 (CHUNK_SCAN)
    {
        const bool     single_pass = (chunks == 1u);
        const uint64_t scan_vals   = single_pass ? vals_sent : S.topk64_chunk_vals;
        const uint64_t scan_ids    = single_pass ? ids_sent : S.topk64_chunk_ids;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(logits_sram_va, val_dt, vocab_local, rows),
            dd_make_tpc_tensor_1d(ws.topk64_dummy_id_va, ::ge::kTpcDtInt32, 1u),
            dd_make_tpc_tensor_2d(scan_vals, val_dt, top_k, total_ch_r),
            dd_make_tpc_tensor_2d(scan_ids, ::ge::kTpcDtInt32, top_k, total_ch_r),
        };
        std::vector<uint32_t> srfs = {0u /*mode=0 SCAN*/, vocab_local, rows, chunks, chunk_size,
                                      top_k, vocab_offset};
        const uint32_t box0 = std::max(1u, dd_ceil_div(chunks, kDirectMtpDefaultTpcCores));
        ops.push_back(detail_dag::make_tpc_op_3d(topk_kern, std::move(t), std::move(srfs),
                                                chunks, rows, 1u, box0, 1u, 1u,
                                                detail_dag::mme_sob_bit(kM0_LmHead),
                                                single_pass ? -1 : kT2_TopkScan));
    }

    // Op 4 (TPC, when chunks > 1): `banz_topk64_fast_f32` / `bf16` Mode 1 (MERGE) -> compact HBM top-64!
    if (chunks > 1u) {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.topk64_chunk_vals, val_dt, top_k, total_ch_r),
            dd_make_tpc_tensor_2d(S.topk64_chunk_ids, ::ge::kTpcDtInt32, top_k, total_ch_r),
            dd_make_tpc_tensor_2d(vals_sent, val_dt, top_k, rows),
            dd_make_tpc_tensor_2d(ids_sent, ::ge::kTpcDtInt32, top_k, rows),
        };
        std::vector<uint32_t> srfs = {1u /*mode=1 MERGE*/, vocab_local, rows, chunks, chunk_size,
                                      top_k, vocab_offset};
        ops.push_back(detail_dag::make_tpc_op(topk_kern, std::move(t), std::move(srfs),
                                              rows, dd_active_tpcs(rows),
                                              detail_dag::tpc_sob_bit(kT2_TopkScan), -1));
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

struct DirectMtpDSparkCommitBucketState {
    uint32_t                                 rows = 0u;
    DirectMtpDSparkCommitSramLayout          sram{};
    std::array<PatchedMtpHostEcbChain, 2>    commit_chains{}; // Double-buffered for race-free async ping-pong commit
    bool                                     ready = false;
};

struct DirectMtpDSparkDraftBucketState {
    uint32_t                                                    rows = 0u;
    DirectMtpDSparkDraftSramLayout                              sram{};
    std::array<PatchedMtpHostEcbChain, kDirectMtpDSparkStages>  stage_attn_chains{};
    std::array<PatchedMtpHostEcbChain, kDirectMtpDSparkStages>  stage_ffn_chains{};
    std::vector<PatchedMtpHostEcbChain>                         rmw_moe_fin_chains{}; // [0..max_k]
    std::vector<PatchedMtpHostEcbChain>                         rmw_moe_mid_ring{};   // race-free mid chunk copies
    PatchedMtpHostEcbChain                                      epilogue_chain{};
    uint32_t                                                    rmw_max_exact_k    = 0u;
    bool                                                        uses_fast_ar       = false;
    bool                                                        use_routed_moe     = false;
    bool                                                        use_per_expert_fp4 = false;
    bool                                                        use_zero_drain_moe = false;
    bool                                                        use_topk64         = true;
    bool                                                        topk64_is_f32      = false;
    bool                                                        mla_s_is_f32       = false;
    bool                                                        with_shared_expert = true;
    bool                                                        ready              = false;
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

    void set_zero_drain_moe_hook(DirectMtpZeroDrainMoeHook hook) noexcept {
        zero_drain_moe_hook_ = std::move(hook);
    }

    const DirectMtpZeroDrainMoeHook& zero_drain_moe_hook() const noexcept {
        return zero_drain_moe_hook_;
    }

    void clear() noexcept {
        buckets_.clear();
        dspark_commit_buckets_.clear();
        dspark_draft_buckets_.clear();
        host_ecb_.reset();
        initialized_ = false;
        is_dspark_   = false;
        last_decline_reason_.clear();
    }

    bool ready() const noexcept { return initialized_; }
    bool is_dspark() const noexcept { return initialized_ && is_dspark_; }
    uint32_t rank() const noexcept { return rank_; }
    const DirectMtpConfig& config() const noexcept { return cfg_; }
    const DirectMtpDims& dims() const noexcept { return dims_; }
    const DirectMtpDSparkWeights& dspark_weights() const noexcept { return dspark_weights_; }
    const DirectMtpDSparkWorkspaceVas& dspark_workspace() const noexcept { return dspark_ws_; }
    const std::string& last_decline_reason() const noexcept { return last_decline_reason_; }

    bool has_bucket(uint32_t rows) const noexcept {
        const auto it = buckets_.find(rows);
        return it != buckets_.end() && it->second.ready;
    }

    const DirectMtpBucketState* bucket_state(uint32_t rows) const noexcept {
        const auto it = buckets_.find(rows);
        return (it != buckets_.end() && it->second.ready) ? &it->second : nullptr;
    }

    bool has_dspark_commit_bucket(uint32_t rows) const noexcept {
        const auto it = dspark_commit_buckets_.find(rows);
        return it != dspark_commit_buckets_.end() && it->second.ready;
    }

    const DirectMtpDSparkCommitBucketState* dspark_commit_bucket_state(uint32_t rows) const noexcept {
        const auto it = dspark_commit_buckets_.find(rows);
        return (it != dspark_commit_buckets_.end() && it->second.ready) ? &it->second : nullptr;
    }

    bool has_dspark_draft_bucket(uint32_t rows) const noexcept {
        const auto it = dspark_draft_buckets_.find(rows);
        return it != dspark_draft_buckets_.end() && it->second.ready;
    }

    uint32_t dspark_draft_mla_win_width(uint32_t rows) const noexcept {
        const auto it = dspark_draft_buckets_.find(rows);
        if (it == dspark_draft_buckets_.end() || !it->second.ready) return dims_.window_buf_cap;
        return (it->second.sram.mla_win_width > 0u) ? it->second.sram.mla_win_width : dims_.window_buf_cap;
    }

    // Synchronizes staged chain `kernel_epoch` after unrelated accelerator ELFs load during boot prewarm.
    void sync_kernel_epoch(uint64_t epoch) noexcept {
        if (epoch == 0ULL || epoch == backend_.kernel_epoch) return;
        backend_.kernel_epoch = epoch;
        auto bump = [epoch](PatchedMtpHostEcbChain& ch) noexcept {
            if (ch.valid) ch.prepared.kernel_epoch = epoch;
        };
        for (auto& kv : buckets_) {
            bump(kv.second.attn_chain);
            bump(kv.second.ffn_lm_chain);
            bump(kv.second.ffn_moe_chain);
            bump(kv.second.lm_head_chain);
        }
        for (auto& kv : dspark_commit_buckets_) {
            for (auto& ch : kv.second.commit_chains) bump(ch);
        }
        for (auto& kv : dspark_draft_buckets_) {
            for (auto& ch : kv.second.stage_attn_chains) bump(ch);
            for (auto& ch : kv.second.stage_ffn_chains) bump(ch);
            for (auto& ch : kv.second.rmw_moe_fin_chains) bump(ch);
            for (auto& ch : kv.second.rmw_moe_mid_ring) bump(ch);
            bump(kv.second.epilogue_chain);
        }
    }

    const DirectMtpDSparkDraftBucketState* dspark_draft_bucket_state(uint32_t rows) const noexcept {
        const auto it = dspark_draft_buckets_.find(rows);
        return (it != dspark_draft_buckets_.end() && it->second.ready) ? &it->second : nullptr;
    }

    // ------------------------------------------------------------------------
    // 3-Stage DSpark Initializer & Unbroken-Chain Commit / Draft API
    // ------------------------------------------------------------------------

    bool init_dspark(const DirectMtpConfig& cfg,
                     const DirectMtpDims& dims,
                     const DirectDecodeBackend& backend,
                     const DirectMtpKernelBank& kernels,
                     const DirectMtpMmeBank& commit_mme_bank,
                     const DirectMtpMmeBank& draft_mme_bank,
                     const DirectMtpDSparkWeights& weights,
                     const DirectMtpDSparkWorkspaceVas& ws,
                     const DirectPcieFastArHandle& fast_ar,
                     DirectMtpRoceArFn roce_ar_fn,
                     const std::vector<uint32_t>& commit_buckets,
                     const std::vector<uint32_t>& draft_buckets,
                     uint32_t rank = 0u,
                     DirectMtpD2hFn d2h_fn = {},
                     std::string* err = nullptr) {
        std::unordered_map<uint32_t, DirectMtpMmeBank> cm, dm;
        for (uint32_t r : commit_buckets) cm.emplace(r, commit_mme_bank);
        for (uint32_t r : draft_buckets) dm.emplace(r, draft_mme_bank);
        return init_dspark_multi_bucket(cfg, dims, backend, kernels, cm, dm, weights, ws, fast_ar,
                                        std::move(roce_ar_fn), commit_buckets, draft_buckets, rank,
                                        std::move(d2h_fn), err);
    }

    bool init_dspark_multi_bucket(const DirectMtpConfig& cfg,
                                  const DirectMtpDims& dims,
                                  const DirectDecodeBackend& backend,
                                  const DirectMtpKernelBank& kernels,
                                  const std::unordered_map<uint32_t, DirectMtpMmeBank>& commit_mme_banks,
                                  const std::unordered_map<uint32_t, DirectMtpMmeBank>& draft_mme_banks,
                                  const DirectMtpDSparkWeights& weights,
                                  const DirectMtpDSparkWorkspaceVas& ws,
                                  const DirectPcieFastArHandle& fast_ar,
                                  DirectMtpRoceArFn roce_ar_fn,
                                  const std::vector<uint32_t>& commit_buckets,
                                  const std::vector<uint32_t>& draft_buckets,
                                  uint32_t rank = 0u,
                                  DirectMtpD2hFn d2h_fn = {},
                                  std::string* err = nullptr) {
        clear();
        if (err != nullptr) err->clear();

        cfg_            = cfg;
        dims_           = dims;
        backend_        = backend;
        kernels_        = kernels;
        dspark_weights_ = weights;
        dspark_ws_      = ws;
        fast_ar_        = fast_ar;
        roce_ar_        = std::move(roce_ar_fn);
        d2h_fn_         = std::move(d2h_fn);
        rank_           = (fast_ar_.valid() && rank == 0u) ? fast_ar_.rank : rank;

        if (!cfg_.enabled) {
            return decline("BANZ_DSV41_DIRECT_MTP is disabled", err);
        }
        if (dims_.world_size != kDirectMtpWorldSize) {
            return decline("DirectMtpEngine DSpark requires world_size == 4", err);
        }
        if (dims_.num_mtp_layers != kDirectMtpDSparkStages) {
            return decline("DirectMtpEngine DSpark requires num_mtp_layers == 3 (got " +
                               std::to_string(dims_.num_mtp_layers) + ")",
                           err);
        }
        if (!dims_.supported_dspark_topology()) {
            return decline("DirectMtpEngine unsupported 3-stage DSpark topology", err);
        }
        if (rank_ >= kDirectMtpWorldSize) {
            return decline("DirectMtpEngine rank out of range [0..3]", err);
        }
        if (!backend_.compile_fn || !backend_.launch_async_fn || !backend_.wait_chain_fn) {
            return decline("DirectMtpEngine backend callbacks incomplete", err);
        }
        if (commit_buckets.empty() && draft_buckets.empty()) {
            return decline("DirectMtpEngine DSpark requires at least one commit or draft bucket", err);
        }

        const bool want_commit = !commit_buckets.empty();
        const bool want_draft  = !draft_buckets.empty();
        if (want_commit) {
            if (!kernels_.dspark_commit_complete()) {
                return decline("DirectMtpEngine DSpark missing commit TPC kernel ELF VA", err);
            }
            if (!dspark_weights_.valid_for_commit()) {
                return decline("DirectMtpEngine DSpark missing commit weight VA", err);
            }
            if (!dspark_ws_.valid_for_commit()) {
                return decline("DirectMtpEngine DSpark missing commit workspace VA", err);
            }
        }
        const bool any_oa_fp8 = std::any_of(
            dspark_weights_.stages.begin(), dspark_weights_.stages.end(),
            [](const DirectMtpLayerWeights& lw) { return lw.o_a_is_fp8; });
        const bool any_oa_bf16 = std::any_of(
            dspark_weights_.stages.begin(), dspark_weights_.stages.end(),
            [](const DirectMtpLayerWeights& lw) { return !lw.o_a_is_fp8; });
        const bool need_per_expert_fp4 = std::any_of(
            dspark_weights_.stages.begin(), dspark_weights_.stages.end(),
            [](const DirectMtpLayerWeights& lw) { return !lw.fp4_contiguous_w13; });

        const bool use_zero_drain_moe =
            cfg_.dspark_use_routed_moe && zero_drain_moe_hook_.valid();
        const bool need_rmw_path =
            cfg_.dspark_use_routed_moe && !use_zero_drain_moe;
        const bool need_swz_contract =
            cfg_.dspark_use_routed_moe &&
            (need_rmw_path || zero_drain_moe_hook_.backend == DirectMtpMoeBackend::kEp4PingPong);

        if (want_draft) {
            // Bug 1 fail-closed SWZ-0x100 contract: NEVER allow linear MXFP4 weights into SWZ-0x100 kernels!
            if (need_swz_contract && !cfg_.swz_weights_verified) {
                return decline("DirectMtpEngine DSpark routed MoE requires swz_weights_verified == true "
                               "(BANZ_DSV41_SWZ_WEIGHTS=1; refusing linear MXFP4 into SWZ-0x100 rmw_2op_f8)",
                               err);
            }
            if (!kernels_.dspark_draft_complete(cfg_.dspark_use_routed_moe, cfg_.dspark_use_inline_hc,
                                                cfg_.dspark_use_topk64, any_oa_fp8, any_oa_bf16,
                                                need_rmw_path)) {
                return decline("DirectMtpEngine DSpark missing draft TPC kernel ELF VA", err);
            }
            if (!dspark_weights_.valid_for_draft(cfg_.dspark_use_routed_moe, cfg_.dspark_use_inline_hc)) {
                return decline("DirectMtpEngine DSpark missing 3-stage draft weight VA", err);
            }
            if (!dspark_ws_.valid_for_draft(need_rmw_path, cfg_.dspark_use_inline_hc,
                                            cfg_.dspark_use_topk64, any_oa_bf16)) {
                return decline("DirectMtpEngine DSpark missing draft workspace VA", err);
            }
            if (need_rmw_path) {
                if (need_per_expert_fp4 && dspark_ws_.host_rmw_meta_cap8_ptr == nullptr) {
                    return decline("DirectMtpEngine DSpark non-contiguous FP4 requires host_rmw_meta_cap8_ptr", err);
                }
                if (!backend_.read_route_meta_fn && dspark_ws_.host_n_used_ptr == nullptr) {
                    return decline("DirectMtpEngine DSpark routed MoE requires read_route_meta_fn or host_n_used_ptr",
                                   err);
                }
            }
        }

        // Pre-validate every requested bucket & MME template before allocating Host-ECB arena.
        for (uint32_t rows : commit_buckets) {
            if (!is_dspark_commit_bucket(rows, cfg_.dspark_max_commit_rows)) {
                return decline("DirectMtpEngine unsupported DSpark commit bucket " + std::to_string(rows), err);
            }
            const auto it = commit_mme_banks.find(rows);
            if (it == commit_mme_banks.end() || !it->second.dspark_commit_ready()) {
                return decline("DirectMtpEngine missing DSpark commit MME templates for bucket " +
                                   std::to_string(rows),
                               err);
            }
        }
        for (uint32_t rows : draft_buckets) {
            if (!is_dspark_draft_bucket(rows, cfg_.dspark_max_draft_rows)) {
                return decline("DirectMtpEngine unsupported DSpark draft bucket " + std::to_string(rows), err);
            }
            const auto it = draft_mme_banks.find(rows);
            if (it == draft_mme_banks.end() ||
                !it->second.dspark_draft_ready(cfg_.dspark_use_routed_moe, cfg_.dspark_use_inline_hc,
                                               cfg_.dspark_use_topk64, need_rmw_path) ||
                (any_oa_fp8 && !DirectMtpMmeBank::tmpl_ready(it->second.o_a)) ||
                (any_oa_bf16 && !DirectMtpMmeBank::tmpl_ready(it->second.o_a_bf16))) {
                return decline("DirectMtpEngine missing DSpark draft MME templates or violated BF16 MLA invariant for bucket " +
                                   std::to_string(rows),
                               err);
            }
            if (cfg_.dspark_use_topk64) {
                const bool f32_pair  = kernels_.topk64_f32.valid() && it->second.has_shortlist_f32();
                const bool bf16_pair = kernels_.topk64_bf16.valid() && it->second.has_shortlist_bf16();
                if (!f32_pair && !bf16_pair) {
                    return decline("DirectMtpEngine DSpark topk64 requires matching (topk64_f32 + lm_head_shortlist_f32) "
                                   "or BF16 fallback pair for bucket " +
                                       std::to_string(rows),
                                   err);
                }
            }
            // Bug 3 fail-closed KV ring OOB guard: refuse w256 over unpadded kv_ring=160!
            const uint32_t mla_win_w = it->second.active_mla_win_width();
            for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
                if (!dspark_weights_.stages[s].kv_ring_safe_for_width(mla_win_w, dims_.kv_lora_rank)) {
                    return decline("DirectMtpEngine DSpark stage " + std::to_string(s) +
                                       " KV ring OOB guard: mla_qk width=" + std::to_string(mla_win_w) +
                                       " exceeds kv_ring=" + std::to_string(dspark_weights_.stages[s].kv_ring) +
                                       " without zero-padded per-slot stride",
                                   err);
                }
            }
            const bool use_fast_ar = dspark_should_use_fast_ar(rows);
            if (use_fast_ar && !fast_ar_.valid()) {
                return decline("DirectMtpEngine DSpark bucket " + std::to_string(rows) +
                                   " requires valid Fast-AR or RoCE callback",
                               err);
            }
            if (!use_fast_ar &&
                (!roce_ar_ || dspark_ws_.comm_tx_hbm_va == 0ULL || dspark_ws_.comm_rx_hbm_va == 0ULL)) {
                return decline("DirectMtpEngine DSpark bucket " + std::to_string(rows) +
                                   " requires valid RoCE callback + HBM comm buffers",
                               err);
            }
        }

        // 32 MiB Host-ECB arena holds all 7 commit buckets + all 6 draft buckets + per-expert exact-K RMW chains & ring.
        constexpr size_t kDSparkHostEcbArenaBytes = 32u * 1024u * 1024u;
        std::string arena_err;
        const bool arena_ok = backend_.use_scal_host_ecb
                                  ? host_ecb_.init_scal(backend_.owner_scal, kDSparkHostEcbArenaBytes, &arena_err)
                                  : host_ecb_.init_cpu(kDSparkHostEcbArenaBytes);
        if (!arena_ok) {
            return decline("DirectMtpEngine DSpark Host-ECB init failed: " + arena_err, err);
        }

        is_dspark_ = true;
        for (uint32_t rows : commit_buckets) {
            std::string berr;
            if (!prepare_dspark_commit_bucket(rows, commit_mme_banks.at(rows), &berr)) {
                clear();
                return decline(berr, err);
            }
        }
        for (uint32_t rows : draft_buckets) {
            std::string berr;
            if (!prepare_dspark_draft_bucket(rows, draft_mme_banks.at(rows), &berr)) {
                clear();
                return decline(berr, err);
            }
        }

        initialized_ = !dspark_commit_buckets_.empty() || !dspark_draft_buckets_.empty();
        if (!initialized_) {
            clear();
            return decline("DirectMtpEngine DSpark prepared zero buckets", err);
        }
        return true;
    }

    // Prepares ONE unbroken Host-ECB chain for DSpark `MtpCommit` (`rows in {1,4,8,16,32,64,128}`).
    bool prepare_dspark_commit_bucket(uint32_t rows, const DirectMtpMmeBank& mb, std::string* err = nullptr) {
        if (!is_dspark_ || !dims_.supported_dspark_topology()) {
            if (err != nullptr) *err = "prepare_dspark_commit_bucket requires 3-stage DSpark mode";
            return false;
        }
        if (!is_dspark_commit_bucket(rows, cfg_.dspark_max_commit_rows)) {
            if (err != nullptr) *err = "Unsupported DSpark commit bucket " + std::to_string(rows);
            return false;
        }
        if (!mb.dspark_commit_ready() || !kernels_.dspark_commit_complete() ||
            !dspark_weights_.valid_for_commit() || !dspark_ws_.valid_for_commit()) {
            if (err != nullptr) *err = "Incomplete DSpark commit templates, kernels, weights, or workspace";
            return false;
        }

        DirectMtpDSparkCommitBucketState bs{};
        bs.rows = rows;
        if (!DirectMtpDSparkCommitSramLayout::build(backend_.sram_base, backend_.sram_bytes, rows, dims_,
                                                    bs.sram, err)) {
            return false;
        }
        const auto ops = detail_mtp_dag::build_dspark_commit_chain_ops(
            rows, dims_, bs.sram, kernels_, mb, dspark_weights_, dspark_ws_);
        for (uint32_t slot = 0u; slot < 2u; ++slot) {
            if (!compile_and_register_chain(ops, bs.commit_chains[slot], err)) return false;
        }

        bs.ready = true;
        dspark_commit_buckets_[rows] = std::move(bs);
        return true;
    }

    // Executes ONE unbroken `MtpCommit` chain via in-place Host-ECB patching (zero host drains by default).
    bool execute_dspark_commit(const DirectMtpDSparkCommitRequest& req,
                               DirectMtpDSparkCommitResult& out,
                               std::string* err = nullptr) {
        out = DirectMtpDSparkCommitResult{};
        if (err != nullptr) err->clear();
        if (!is_dspark() || !cfg_.enabled) {
            return decline("DirectMtpEngine DSpark not enabled or not initialized", err);
        }
        const auto it = dspark_commit_buckets_.find(req.rows);
        if (it == dspark_commit_buckets_.end() || !it->second.ready) {
            return decline("DirectMtpEngine DSpark commit bucket not prepared: " + std::to_string(req.rows), err);
        }
        const uint32_t active = (req.active_rows == 0u) ? req.rows : req.active_rows;
        if (active == 0u || active > req.rows) {
            return decline("DirectMtpEngine DSpark commit active_rows out of range", err);
        }
        const uint64_t tap_va   = (req.tap_src_va != 0ULL) ? req.tap_src_va : dspark_ws_.tap_hbm_va;
        const uint64_t pos_va   = (req.kv_pos_va != 0ULL) ? req.kv_pos_va : dspark_ws_.positions_va;
        const uint64_t slots_va = (req.row_slots_va != 0ULL) ? req.row_slots_va : dspark_ws_.row_slots_va;
        if (tap_va == 0ULL || pos_va == 0ULL || slots_va == 0ULL) {
            return decline("DirectMtpEngine DSpark commit missing tap/pos/row_slots VA", err);
        }

        MtpEcbPatchValues pv{};
        pv.set_va(MtpEcbPatchTag::kTapSrcAddr, tap_va);
        pv.set_va(MtpEcbPatchTag::kKvPosAddr, pos_va);
        pv.set_va(MtpEcbPatchTag::kRowSlotsAddr, slots_va);
        for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
            const uint64_t kv_va = (req.stage_win_kv_va[s] != 0ULL)
                                       ? req.stage_win_kv_va[s]
                                       : dspark_weights_.stages[s].win_kv_base_va;
            if (kv_va == 0ULL) {
                return decline("DirectMtpEngine DSpark commit missing stage KV ring VA", err);
            }
            pv.set_va(dspark_stage_kv_tag(s), kv_va);
        }

        DirectMtpDSparkCommitBucketState& bs = it->second;
        PatchedMtpHostEcbChain& ch           = bs.commit_chains[req.commit_slot & 1u];
        const auto t0 = std::chrono::steady_clock::now();
        size_t patched = 0u;
        if (!ch.patch(pv, &patched)) {
            if (err != nullptr) *err = "DirectMtpEngine DSpark commit Host-ECB patch failed";
            return false;
        }
        const auto t1 = std::chrono::steady_clock::now();

        if (!backend_.launch_async_fn(ch.prepared, err)) return false;
        uint32_t drains = 0u;
        if (req.sync_after) {
            if (!backend_.wait_chain_fn(cfg_.chain_timeout_ms, err)) return false;
            drains = 1u;
        }

        out.bucket_rows      = req.rows;
        out.host_drains      = drains;
        out.chains_launched  = 1u;
        out.tpc_ops_executed = ch.tpc_op_count;
        out.mme_ops_executed = ch.mme_op_count;
        out.patch_sites      = patched;
        out.patch_us         = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return true;
    }

    // Prepares ONE 3-stage DSpark `MtpDraft` bucket (`rows in {5, 10, 15, 20, 30, 40}`).
    bool prepare_dspark_draft_bucket(uint32_t rows, const DirectMtpMmeBank& mb, std::string* err = nullptr) {
        if (!is_dspark_ || !dims_.supported_dspark_topology()) {
            if (err != nullptr) *err = "prepare_dspark_draft_bucket requires 3-stage DSpark mode";
            return false;
        }
        if (!is_dspark_draft_bucket(rows, cfg_.dspark_max_draft_rows)) {
            if (err != nullptr) *err = "Unsupported DSpark draft bucket " + std::to_string(rows);
            return false;
        }
        if (!mb.mla_bf16_invariant_ok()) {
            if (err != nullptr) *err = "DirectMtpEngine DSpark BF16 MLA invariant violated";
            return false;
        }
        const bool any_oa_fp8 = std::any_of(
            dspark_weights_.stages.begin(), dspark_weights_.stages.end(),
            [](const DirectMtpLayerWeights& lw) { return lw.o_a_is_fp8; });
        const bool any_oa_bf16 = std::any_of(
            dspark_weights_.stages.begin(), dspark_weights_.stages.end(),
            [](const DirectMtpLayerWeights& lw) { return !lw.o_a_is_fp8; });
        const bool need_per_expert_fp4 = std::any_of(
            dspark_weights_.stages.begin(), dspark_weights_.stages.end(),
            [](const DirectMtpLayerWeights& lw) { return !lw.fp4_contiguous_w13; });

        const bool use_zero_drain_moe =
            cfg_.dspark_use_routed_moe && zero_drain_moe_hook_.valid();
        const bool need_rmw_path =
            cfg_.dspark_use_routed_moe && !use_zero_drain_moe;
        const bool need_swz_contract =
            cfg_.dspark_use_routed_moe &&
            (need_rmw_path || zero_drain_moe_hook_.backend == DirectMtpMoeBackend::kEp4PingPong);
        if (need_swz_contract && !cfg_.swz_weights_verified) {
            if (err != nullptr) *err = "DirectMtpEngine DSpark routed MoE requires swz_weights_verified == true";
            return false;
        }
        const uint32_t mla_win_w = mb.active_mla_win_width();
        for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
            if (!dspark_weights_.stages[s].kv_ring_safe_for_width(mla_win_w, dims_.kv_lora_rank)) {
                if (err != nullptr) *err = "DirectMtpEngine DSpark KV ring OOB guard failed";
                return false;
            }
        }

        const bool use_f32_topk64 =
            cfg_.dspark_use_topk64 && kernels_.topk64_f32.valid() && mb.has_shortlist_f32();
        const bool use_f32_mla_qk = mb.active_mla_qk_is_f32();
        if (cfg_.dspark_use_topk64 && !use_f32_topk64 &&
            !(kernels_.topk64_bf16.valid() && mb.has_shortlist_bf16())) {
            if (err != nullptr) *err = "Incomplete DSpark topk64 FP32 or BF16 kernel/template pair";
            return false;
        }

        if (!mb.dspark_draft_ready(cfg_.dspark_use_routed_moe, cfg_.dspark_use_inline_hc,
                                   cfg_.dspark_use_topk64, need_rmw_path) ||
            (any_oa_fp8 && !DirectMtpMmeBank::tmpl_ready(mb.o_a)) ||
            (any_oa_bf16 && !DirectMtpMmeBank::tmpl_ready(mb.o_a_bf16)) ||
            !kernels_.dspark_draft_complete(cfg_.dspark_use_routed_moe, cfg_.dspark_use_inline_hc,
                                            cfg_.dspark_use_topk64, any_oa_fp8, any_oa_bf16,
                                            need_rmw_path) ||
            !dspark_weights_.valid_for_draft(cfg_.dspark_use_routed_moe, cfg_.dspark_use_inline_hc) ||
            !dspark_ws_.valid_for_draft(need_rmw_path, cfg_.dspark_use_inline_hc,
                                        cfg_.dspark_use_topk64, any_oa_bf16) ||
            (need_rmw_path && need_per_expert_fp4 && dspark_ws_.host_rmw_meta_cap8_ptr == nullptr)) {
            if (err != nullptr) *err = "Incomplete DSpark draft templates, kernels, weights, or workspace";
            return false;
        }

        DirectMtpDSparkDraftBucketState bs{};
        bs.rows               = rows;
        bs.uses_fast_ar       = dspark_should_use_fast_ar(rows);
        bs.use_routed_moe     = cfg_.dspark_use_routed_moe;
        bs.use_per_expert_fp4 = need_rmw_path && need_per_expert_fp4;
        bs.use_zero_drain_moe = use_zero_drain_moe;
        bs.use_topk64         = cfg_.dspark_use_topk64;
        bs.topk64_is_f32      = use_f32_topk64;
        bs.mla_s_is_f32       = use_f32_mla_qk;

        if (!DirectMtpDSparkDraftSramLayout::build(backend_.sram_base, backend_.sram_bytes, rows, dims_,
                                                   need_rmw_path, bs.sram, err, use_f32_topk64,
                                                   use_f32_mla_qk, mla_win_w)) {
            return false;
        }

        const uint64_t comm_tx = bs.uses_fast_ar ? fast_ar_.send_dev_va : dspark_ws_.comm_tx_hbm_va;
        const uint64_t comm_rx = bs.uses_fast_ar ? fast_ar_.recv_dev_va : dspark_ws_.comm_rx_hbm_va;
        if (comm_tx == 0ULL || comm_rx == 0ULL) {
            if (err != nullptr) *err = "DirectMtpEngine DSpark null comm_tx/comm_rx VA";
            return false;
        }
        const bool with_shared = !(cfg_.dspark_shared_rank0_only && rank_ != 0u);
        bs.with_shared_expert  = with_shared;

        for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
            const auto attn_ops = detail_mtp_dag::build_dspark_stage_attn_chain_ops(
                s, rows, dims_, cfg_, bs.sram, kernels_, mb, dspark_weights_, dspark_ws_, comm_rx, comm_tx);
            if (!compile_and_register_chain(attn_ops, bs.stage_attn_chains[s], err)) return false;

            std::vector<::ge::ChainOpSpec> ffn_ops;
            if (bs.use_zero_drain_moe && zero_drain_moe_hook_.replaces_ffn_chain()) {
                if (!zero_drain_moe_hook_.build_stage_ffn_moe_ops_fn(
                        s, rows, rank_, comm_rx, comm_tx, with_shared, ffn_ops, err)) {
                    return false;
                }
            } else {
                ffn_ops = detail_mtp_dag::build_dspark_stage_ffn_chain_ops(
                    s, rows, rank_, dims_, cfg_, bs.sram, kernels_, mb, dspark_weights_, dspark_ws_,
                    comm_rx, comm_tx, with_shared);
            }
            if (!compile_and_register_chain(ffn_ops, bs.stage_ffn_chains[s], err)) return false;
        }

        if (need_rmw_path) {
            const uint32_t max_k = std::clamp(cfg_.dspark_rmw_max_exact_k, 1u, kDirectMtpDSparkMaxExactK);
            bs.rmw_max_exact_k   = max_k;
            bs.rmw_moe_fin_chains.resize(max_k + 1u);
            for (uint32_t k = 0u; k <= max_k; ++k) {
                const auto rmw_ops = detail_mtp_dag::build_dspark_rmw_moe_chain_ops(
                    k, 0u, rows, /*emit_final_bf16=*/true, /*add_shared=*/(rank_ == 0u),
                    dims_, bs.sram.rmw, kernels_, mb, dspark_ws_, bs.use_per_expert_fp4);
                if (!compile_and_register_chain(rmw_ops, bs.rmw_moe_fin_chains[k], err)) return false;
            }
            const uint32_t max_mid_chunks = std::max(1u, (kDirectMtpDSparkRouteSlots - 1u) / max_k);
            const auto mid_ops = detail_mtp_dag::build_dspark_rmw_moe_chain_ops(
                max_k, 0u, rows, /*emit_final_bf16=*/false, /*add_shared=*/false,
                dims_, bs.sram.rmw, kernels_, mb, dspark_ws_, bs.use_per_expert_fp4);
            bs.rmw_moe_mid_ring.resize(max_mid_chunks);
            for (uint32_t copy = 0u; copy < max_mid_chunks; ++copy) {
                if (!compile_and_register_chain(mid_ops, bs.rmw_moe_mid_ring[copy], err)) return false;
            }
        }

        const auto epi_ops = detail_mtp_dag::build_dspark_epilogue_chain_ops(
            rows, rank_, dims_, cfg_, bs.sram, kernels_, mb, dspark_weights_, dspark_ws_, comm_rx);
        if (!compile_and_register_chain(epi_ops, bs.epilogue_chain, err)) return false;

        bs.ready = true;
        dspark_draft_buckets_[rows] = std::move(bs);
        return true;
    }

    // Executes the 3-stage DSpark `MtpDraft` sequence (`mtp.0 -> mtp.1 -> mtp.2 -> final_norm ->
    // lm_head_shortlist -> topk64`) with `roce_ksob` `no_host_wait` (`elide_ar_drain = true`) and
    // optional compact D2H of only `active_rows * 64` top-k candidates (`2.5 KiB` packed @ R=5).
    bool execute_dspark_draft(const DirectMtpDSparkDraftRequest& req,
                              DirectMtpDSparkDraftResult& out,
                              std::string* err = nullptr) {
        out = DirectMtpDSparkDraftResult{};
        if (err != nullptr) err->clear();
        if (!is_dspark() || !cfg_.enabled) {
            return decline("DirectMtpEngine DSpark not enabled or not initialized", err);
        }
        if (req.unsupported_topology) {
            return decline("DirectMtpEngine DSpark declined unsupported runtime topology", err);
        }
        const auto it = dspark_draft_buckets_.find(req.rows);
        if (it == dspark_draft_buckets_.end() || !it->second.ready) {
            return decline("DirectMtpEngine DSpark draft bucket not prepared: " + std::to_string(req.rows), err);
        }
        const uint32_t active = (req.active_rows == 0u) ? req.rows : req.active_rows;
        if (active == 0u || active > req.rows) {
            return decline("DirectMtpEngine DSpark draft active_rows out of range", err);
        }

        const uint64_t tok_va    = (req.token_ids_va != 0ULL) ? req.token_ids_va : dspark_ws_.token_ids_va;
        const uint64_t pos_va    = (req.kv_pos_va != 0ULL) ? req.kv_pos_va : dspark_ws_.positions_va;
        const uint64_t slots_va  = (req.row_slots_va != 0ULL) ? req.row_slots_va : dspark_ws_.row_slots_va;
        const uint64_t mask_va   = (req.win_mask_va != 0ULL) ? req.win_mask_va : dspark_ws_.win_mask_va;
        const uint64_t tvals_va  = (req.topk64_vals_dst_va != 0ULL) ? req.topk64_vals_dst_va
                                                                    : dspark_ws_.topk64_vals_hbm_va;
        const uint64_t tids_va   = (req.topk64_ids_dst_va != 0ULL) ? req.topk64_ids_dst_va
                                                                   : dspark_ws_.topk64_ids_hbm_va;
        const uint64_t logits_va = (req.logits_dst_va != 0ULL) ? req.logits_dst_va : dspark_ws_.logits_hbm_va;

        DirectMtpDSparkDraftBucketState& bs = it->second;
        if (tok_va == 0ULL || pos_va == 0ULL || slots_va == 0ULL || mask_va == 0ULL) {
            return decline("DirectMtpEngine DSpark draft missing control/mask VA", err);
        }
        if (bs.use_topk64 && (tvals_va == 0ULL || tids_va == 0ULL)) {
            return decline("DirectMtpEngine DSpark draft missing topk64 HBM output VA", err);
        }
        if (!bs.use_topk64 && logits_va == 0ULL) {
            return decline("DirectMtpEngine DSpark draft missing logits HBM output VA", err);
        }

        MtpEcbPatchValues pv{};
        pv.set_va(MtpEcbPatchTag::kTokenIdsAddr, tok_va);
        pv.set_va(MtpEcbPatchTag::kKvPosAddr, pos_va);
        pv.set_va(MtpEcbPatchTag::kRowSlotsAddr, slots_va);
        pv.set_va(MtpEcbPatchTag::kWinMaskAddr, mask_va);
        if (bs.use_topk64) {
            pv.set_va(MtpEcbPatchTag::kTopk64ValsAddr, tvals_va);
            pv.set_va(MtpEcbPatchTag::kTopk64IdsAddr, tids_va);
        } else {
            pv.set_va(MtpEcbPatchTag::kDSparkLogitsAddr, logits_va);
        }
        for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
            const uint64_t kv_va = (req.stage_win_kv_va[s] != 0ULL)
                                       ? req.stage_win_kv_va[s]
                                       : dspark_weights_.stages[s].win_kv_base_va;
            if (kv_va == 0ULL) {
                return decline("DirectMtpEngine DSpark draft missing stage KV ring VA", err);
            }
            pv.set_va(dspark_stage_kv_tag(s), kv_va);
        }

        const auto t_patch0 = std::chrono::steady_clock::now();
        size_t total_sites  = 0u;
        for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
            if (!bs.stage_attn_chains[s].patch(pv, &total_sites) ||
                !bs.stage_ffn_chains[s].patch(pv, &total_sites)) {
                if (err != nullptr) *err = "DirectMtpEngine DSpark stage Host-ECB patch failed";
                return false;
            }
        }
        if (!bs.epilogue_chain.patch(pv, &total_sites)) {
            if (err != nullptr) *err = "DirectMtpEngine DSpark epilogue Host-ECB patch failed";
            return false;
        }
        out.patch_us_total    = std::chrono::duration<double, std::micro>(
                                    std::chrono::steady_clock::now() - t_patch0).count();
        out.patch_sites_total = total_sites;

        const bool   elide_ar_drain = !bs.uses_fast_ar && backend_.collective_orders_after_chains &&
                                      !cfg_.drain_before_roce_ar;
        const size_t ar_elems       = static_cast<size_t>(req.rows) * dims_.hidden_size;
        const uint64_t comm_tx_va   = bs.uses_fast_ar ? fast_ar_.send_dev_va : dspark_ws_.comm_tx_hbm_va;
        bool chain_pending          = false;

        auto drain = [&]() -> bool {
            if (!chain_pending) return true;
            if (!backend_.wait_chain_fn(cfg_.chain_timeout_ms, err)) return false;
            chain_pending = false;
            ++out.host_drains;
            return true;
        };
        auto launch = [&](const PatchedMtpHostEcbChain& ch) -> bool {
            if (!backend_.launch_async_fn(ch.prepared, err)) return false;
            chain_pending = true;
            ++out.chains_launched;
            out.tpc_ops_executed += ch.tpc_op_count;
            out.mme_ops_executed += ch.mme_op_count;
            return true;
        };
        auto run_ar = [&]() -> bool {
            if (bs.uses_fast_ar || !elide_ar_drain) {
                if (!drain()) return false;
            } else if (chain_pending) {
                ++out.ar_drains_elided;
                chain_pending = false; // Collective fences behind in-flight chain
            }
            if (bs.uses_fast_ar) {
                if (!fast_ar_.allreduce_bf16(ar_elems, cfg_.fast_ar_spin_limit, err)) return false;
                ++out.fast_ar_calls;
            } else {
                if (!roce_ar_(dspark_ws_.comm_tx_hbm_va, dspark_ws_.comm_rx_hbm_va,
                              ar_elems * sizeof(uint16_t), err)) {
                    return false;
                }
                ++out.roce_ar_calls;
            }
            return true;
        };

        for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
            if (!launch(bs.stage_attn_chains[s])) return false;
            if (!run_ar()) return false;

            if (bs.use_routed_moe && !bs.use_zero_drain_moe && dspark_ws_.host_n_used_ptr != nullptr) {
                *dspark_ws_.host_n_used_ptr = kDirectDecodePendingNUsed;
                std::atomic_thread_fence(std::memory_order_release);
            }
            if (!launch(bs.stage_ffn_chains[s])) return false;

            if (bs.use_routed_moe) {
                if (bs.use_zero_drain_moe) {
                    if (zero_drain_moe_hook_.launch_stage_moe_fn) {
                        uint32_t m_ch = 0u, m_tpc = 0u, m_mme = 0u;
                        const uint64_t comm_rx_va =
                            bs.uses_fast_ar ? fast_ar_.recv_dev_va : dspark_ws_.comm_rx_hbm_va;
                        if (!zero_drain_moe_hook_.launch_stage_moe_fn(
                                s, req.rows, comm_rx_va, comm_tx_va, m_ch, m_tpc, m_mme, err)) {
                            return false;
                        }
                        out.chains_launched  += m_ch;
                        out.tpc_ops_executed += m_tpc;
                        out.mme_ops_executed += m_mme;
                        chain_pending = true;
                    }
                    ++out.zero_drain_moe_stages;
                } else {
                    uint32_t k_used = 0u;
                    if (!dspark_read_route_count(bs.use_per_expert_fp4, chain_pending, out.host_drains, k_used, err)) {
                        return false;
                    }
                    out.routed_experts_total += k_used;
                    if (!dspark_dispatch_rmw_stage(s, bs, k_used, comm_tx_va, launch, drain,
                                                   out.patch_sites_total, out.patch_us_total, err)) {
                        return false;
                    }
                }
            }
            if (!run_ar()) return false;
            ++out.stages_executed;
        }

        if (!launch(bs.epilogue_chain)) return false;
        if (!drain()) return false;

        out.bucket_rows    = req.rows;
        out.active_rows    = active;
        out.host_breaks    = 0u;
        out.topk64_is_f32  = bs.topk64_is_f32;
        out.mla_s_is_f32   = bs.mla_s_is_f32;
        out.topk64_vals_va = tvals_va;
        out.topk64_ids_va  = tids_va;

        if (req.readback_topk64 && bs.use_topk64) {
            const DirectMtpD2hFn& d2h = req.d2h_fn ? req.d2h_fn : d2h_fn_;
            if (!d2h) {
                if (err != nullptr) *err = "DirectMtpEngine DSpark readback_topk64 requires d2h_fn";
                return false;
            }
            const size_t n_cands    = static_cast<size_t>(active) * kDirectMtpDSparkTopk64;
            const size_t ids_bytes  = n_cands * sizeof(int32_t);
            const size_t vals_bytes = n_cands * (bs.topk64_is_f32 ? sizeof(float) : sizeof(uint16_t));
            const bool   one_span   = (tids_va >= tvals_va + vals_bytes) &&
                                      ((tids_va - tvals_va) + ids_bytes <= 65536ULL);
            if (one_span) {
                const size_t span_bytes = static_cast<size_t>((tids_va - tvals_va) + ids_bytes);
                std::vector<uint8_t> span_buf(span_bytes);
                if (!d2h(tvals_va, span_buf.data(), span_bytes, err)) {
                    return false;
                }
                const auto* ids_ptr = reinterpret_cast<const int32_t*>(span_buf.data() + (tids_va - tvals_va));
                if (bs.topk64_is_f32) {
                    dspark_unpack_topk64_f32(reinterpret_cast<const float*>(span_buf.data()),
                                             ids_ptr, active, out.topk64_pairs);
                } else {
                    dspark_unpack_topk64_bf16(reinterpret_cast<const uint16_t*>(span_buf.data()),
                                              ids_ptr, active, out.topk64_pairs);
                }
                out.d2h_bytes = span_bytes;
            } else {
                std::vector<int32_t> ids_buf(n_cands);
                if (bs.topk64_is_f32) {
                    std::vector<float> vals_buf(n_cands);
                    if (!d2h(tvals_va, vals_buf.data(), vals_bytes, err) ||
                        !d2h(tids_va, ids_buf.data(), ids_bytes, err)) {
                        return false;
                    }
                    dspark_unpack_topk64_f32(vals_buf.data(), ids_buf.data(), active, out.topk64_pairs);
                } else {
                    std::vector<uint16_t> vals_buf(n_cands);
                    if (!d2h(tvals_va, vals_buf.data(), vals_bytes, err) ||
                        !d2h(tids_va, ids_buf.data(), ids_bytes, err)) {
                        return false;
                    }
                    dspark_unpack_topk64_bf16(vals_buf.data(), ids_buf.data(), active, out.topk64_pairs);
                }
                out.d2h_bytes = vals_bytes + ids_bytes;
            }
        }
        return true;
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

    bool dspark_should_use_fast_ar(uint32_t rows) const noexcept {
        if (!direct_mtp_uses_fast_ar(rows)) return false;
        if (cfg_.dspark_prefer_fast_ar && fast_ar_.valid()) return true;
        // Prefer RoCEv2 kSob `no_host_wait` when available (elides host drain & enables 1-chain unbroken execution);
        // otherwise fall back to Direct-PCIe Fast-AR for rows <= 8.
        const bool roce_ksob_ready = static_cast<bool>(roce_ar_) &&
                                     backend_.collective_orders_after_chains &&
                                     !cfg_.drain_before_roce_ar &&
                                     dspark_ws_.comm_tx_hbm_va != 0ULL &&
                                     dspark_ws_.comm_rx_hbm_va != 0ULL;
        if (roce_ksob_ready) return false;
        return fast_ar_.valid();
    }

    bool dspark_read_route_count(bool need_host_eids,
                                 bool& chain_pending,
                                 uint32_t& host_drains,
                                 uint32_t& out_k_used,
                                 std::string* err) {
        out_k_used = 0u;
        // Prefer zero-drain PCIe mailbox fast polling whenever `host_n_used_ptr` is available and
        // per-expert host EIDs do not require a PDMA readback (avoids `wait_chain_fn` drain!).
        if (dspark_ws_.host_n_used_ptr != nullptr && !need_host_eids) {
            uint64_t spins = 0ULL;
            uint32_t val   = kDirectDecodePendingNUsed;
            while (val == kDirectDecodePendingNUsed) {
                val = *dspark_ws_.host_n_used_ptr;
                if (val != kDirectDecodePendingNUsed) break;
                if (++spins > cfg_.fast_ar_spin_limit) {
                    if (err != nullptr) *err = "DirectMtpEngine DSpark host_n_used spin timeout";
                    return false;
                }
                direct_cpu_relax();
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (static_cast<int32_t>(val) < 0) {
                if (err != nullptr) *err = "DirectMtpEngine DSpark route_rmw_i32 reported negative count";
                return false;
            }
            out_k_used = std::min(val, kDirectMtpDSparkRouteSlots);
            return true;
        }
        if (chain_pending) {
            if (!backend_.wait_chain_fn(cfg_.chain_timeout_ms, err)) return false;
            chain_pending = false;
            ++host_drains;
        }
        DirectDecodeBackend::RouteReadRequest rq{};
        rq.two_tier       = false;
        rq.need_host_eids = need_host_eids;
        rq.sets           = 1u;
        DirectDecodeBackend::RoutePublish pub{};
        if (!backend_.read_route_meta_fn(rq, pub, err)) return false;
        if (static_cast<int32_t>(pub.n_cap8) < 0) {
            if (err != nullptr) *err = "DirectMtpEngine DSpark route_rmw_i32 refused launch";
            return false;
        }
        out_k_used = std::min(pub.n_cap8, kDirectMtpDSparkRouteSlots);
        return true;
    }

    bool dspark_load_chunk_eids(uint32_t stage,
                                uint32_t offset,
                                uint32_t chunk,
                                MtpEcbPatchValues& rpv,
                                std::string* err) const {
        const DirectMtpLayerWeights& lw = dspark_weights_.stages[stage];
        if (dspark_ws_.host_rmw_meta_cap8_ptr == nullptr) {
            if (err != nullptr) *err = "DirectMtpEngine DSpark missing host_rmw_meta_cap8_ptr for per-expert FP4";
            return false;
        }
        if (chunk > kDirectMtpDSparkMaxExactK) {
            if (err != nullptr) *err = "DirectMtpEngine DSpark chunk exceeds kDirectMtpDSparkMaxExactK";
            return false;
        }
        rpv.set_per_expert_tables(lw.w1_pk_va.data(), lw.w1_st_va.data(),
                                  lw.w3_pk_va.data(), lw.w3_st_va.data(),
                                  lw.w2_pk_va.data(), lw.w2_st_va.data(),
                                  lw.local_n_experts);
        rpv.num_slot_eids = chunk;
        constexpr size_t kRowStrideInts = static_cast<size_t>(kDirectMtpDSparkRmwCap + 1u);
        for (uint32_t i = 0u; i < chunk; ++i) {
            const uint32_t raw = *reinterpret_cast<const volatile uint32_t*>(
                dspark_ws_.host_rmw_meta_cap8_ptr + static_cast<size_t>(offset + i) * kRowStrideInts);
            const int32_t eid = static_cast<int32_t>(raw);
            if (eid < 0 || static_cast<uint32_t>(eid) >= lw.local_n_experts) {
                if (err != nullptr) {
                    *err = "DirectMtpEngine DSpark invalid routed local_eid=" + std::to_string(eid) +
                           " at stage=" + std::to_string(stage) + " slot=" + std::to_string(offset + i);
                }
                return false;
            }
            rpv.slot_eids[i] = eid;
        }
        return true;
    }

    template <typename LaunchFn, typename DrainFn>
    bool dspark_dispatch_rmw_stage(uint32_t stage,
                                   DirectMtpDSparkDraftBucketState& bs,
                                   uint32_t k_used,
                                   uint64_t comm_tx_va,
                                   LaunchFn& launch,
                                   DrainFn& drain,
                                   size_t& total_sites,
                                   double& total_patch_us,
                                   std::string* err) {
        const DirectMtpLayerWeights& lw = dspark_weights_.stages[stage];
        MtpEcbPatchValues rpv{};
        if (!bs.use_per_expert_fp4) {
            rpv.set_va(MtpEcbPatchTag::kFp4Pk13Addr, lw.fp4_pk13_va);
            rpv.set_va(MtpEcbPatchTag::kFp4St13Addr, lw.fp4_st13_va);
            rpv.set_va(MtpEcbPatchTag::kFp4Pk2Addr, lw.fp4_pk2_va);
            rpv.set_va(MtpEcbPatchTag::kFp4St2Addr, lw.fp4_st2_va);
        }
        rpv.set_va(MtpEcbPatchTag::kFp4Cc13Addr, lw.fp4_cc13_va);
        rpv.set_va(MtpEcbPatchTag::kFp4Cs13Addr, lw.fp4_cs13_va);
        rpv.set_va(MtpEcbPatchTag::kFp4Cc2Addr, lw.fp4_cc2_va);
        rpv.set_va(MtpEcbPatchTag::kFp4Cs2Addr, lw.fp4_cs2_va);
        rpv.set_va(MtpEcbPatchTag::kSharedDownScaleAddr, lw.shared_down_s_va);
        rpv.set_va(MtpEcbPatchTag::kCommTxAddr, comm_tx_va);
        rpv.set_va(MtpEcbPatchTag::kRmwMetaAddr, dspark_ws_.rmw_meta_cap8_va);
        rpv.set_va(MtpEcbPatchTag::kRmwWeightAddr, dspark_ws_.rmw_w_cap8_va);

        const uint32_t max_k = std::max(1u, bs.rmw_max_exact_k);
        if (k_used == 0u) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!bs.rmw_moe_fin_chains[0].patch(rpv, &total_sites)) {
                if (err != nullptr) *err = "DirectMtpEngine DSpark RMW k=0 Host-ECB patch failed";
                return false;
            }
            total_patch_us += std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t0).count();
            return launch(bs.rmw_moe_fin_chains[0]);
        }

        constexpr uint64_t kMetaSlotBytes = static_cast<uint64_t>(kDirectMtpDSparkRmwCap + 1u) * 4ULL;
        constexpr uint64_t kWtSlotBytes   = static_cast<uint64_t>(kDirectMtpDSparkRmwCap) * 4ULL;
        uint32_t offset    = 0u;
        uint32_t rem       = k_used;
        uint32_t mid_index = 0u;
        while (rem > max_k) {
            if (mid_index >= bs.rmw_moe_mid_ring.size()) {
                if (!drain()) return false;
                mid_index = 0u;
            }
            rpv.set_va(MtpEcbPatchTag::kRmwMetaAddr, dspark_ws_.rmw_meta_cap8_va + offset * kMetaSlotBytes);
            rpv.set_va(MtpEcbPatchTag::kRmwWeightAddr, dspark_ws_.rmw_w_cap8_va + offset * kWtSlotBytes);
            if (bs.use_per_expert_fp4 && !dspark_load_chunk_eids(stage, offset, max_k, rpv, err)) {
                return false;
            }
            auto& mid_ch = bs.rmw_moe_mid_ring[mid_index++];
            const auto t0 = std::chrono::steady_clock::now();
            if (!mid_ch.patch(rpv, &total_sites)) {
                if (err != nullptr) *err = "DirectMtpEngine DSpark RMW mid Host-ECB patch failed";
                return false;
            }
            total_patch_us += std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t0).count();
            if (!launch(mid_ch)) return false;
            offset += max_k;
            rem -= max_k;
        }
        rpv.set_va(MtpEcbPatchTag::kRmwMetaAddr, dspark_ws_.rmw_meta_cap8_va + offset * kMetaSlotBytes);
        rpv.set_va(MtpEcbPatchTag::kRmwWeightAddr, dspark_ws_.rmw_w_cap8_va + offset * kWtSlotBytes);
        if (bs.use_per_expert_fp4 && !dspark_load_chunk_eids(stage, offset, rem, rpv, err)) {
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!bs.rmw_moe_fin_chains[rem].patch(rpv, &total_sites)) {
            if (err != nullptr) *err = "DirectMtpEngine DSpark RMW fin Host-ECB patch failed";
            return false;
        }
        total_patch_us += std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0).count();
        return launch(bs.rmw_moe_fin_chains[rem]);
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

    DirectMtpConfig                                                  cfg_{};
    DirectMtpDims                                                    dims_{};
    DirectDecodeBackend                                              backend_{};
    DirectMtpKernelBank                                              kernels_{};
    std::unordered_map<uint32_t, DirectMtpMmeBank>                   mme_banks_{};
    DirectMtpLayerWeights                                            weights_{};
    DirectMtpWorkspaceVas                                            ws_{};
    DirectMtpDSparkWeights                                           dspark_weights_{};
    DirectMtpDSparkWorkspaceVas                                      dspark_ws_{};
    DirectPcieFastArHandle                                           fast_ar_{};
    DirectMtpArgmaxHandle                                            argmax_handle_{};
    DirectMtpRoceArFn                                                roce_ar_{};
    DirectMtpD2hFn                                                   d2h_fn_{};
    DirectMtpZeroDrainMoeHook                                        zero_drain_moe_hook_{};
    HostEcbArena                                                     host_ecb_{};
    std::unordered_map<uint32_t, DirectMtpBucketState>               buckets_{};
    std::unordered_map<uint32_t, DirectMtpDSparkCommitBucketState>   dspark_commit_buckets_{};
    std::unordered_map<uint32_t, DirectMtpDSparkDraftBucketState>    dspark_draft_buckets_{};
    uint32_t                                                         rank_        = 0u;
    bool                                                             initialized_ = false;
    bool                                                             is_dspark_   = false;
    std::string                                                      last_decline_reason_;
};

} // namespace banz::dsv41::direct_mtp
