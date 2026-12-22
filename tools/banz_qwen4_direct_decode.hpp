// SPDX-License-Identifier: Apache-2.0
#pragma once
// Native Unbroken-Chain Direct-SCAL Decode Engine for Qwen4-35B-A3B (Single-Card DP3, TP=1)
// (`tools/banz_qwen4_direct_decode.hpp`).
//
// Controls (opt-in; default OFF so existing serving & parity paths remain untouched):
//   - BANZ_QWEN4_DIRECT_DECODE          : Master opt-in ("0" default, "1" enables direct decode).
//   - BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS : Max decode row bucket eligible for direct decode
//                                         (default 32; clamped to [1 .. 32]).
//
// MME buckets: {1, 2, 4, 5, 6, 8, 16, 24, 32}. Stateful kernels use only the live prefix.
//
// Architecture (100% Real Qwen4-35B-A3B Hybrid GDN + SparseGQA + mHC + PLE + MoE):
//   1. ZERO Host Syncs Per Step (`host_breaks == 0` across all 40 layers + final LM head!):
//      - Because Qwen4-35B-A3B runs single-card DP3 (zero RoCE / zero cross-card collectives),
//        the entire forward pass — Embedding + 4-stream mHC repeat/norm + all 40 hybrid layers
//        (30 Gated DeltaNet recurrent layers + 10 SparseGQA full-attention layers + Layer-1 PLE
//        dilated conv1d/gate + 40 SwiGLU MoE FFNs + 80 HyperConnection blocks) + final HC pre-mix
//        + LM Head (`2048 -> 248320`) — compiles into ONE unbroken Hardware-SOB `PreparedChain`
//        with explicit 24-SOB dependencies (`kChainOpExplicitSobSlots`) and ZERO host breaks.
//   2. Pre-Compiled PCIe-Mapped Host-ECB Patched In-Place (`< 15 us` CPU prep for all 40 layers):
//      - Dynamic per-step inputs (`token_ids_va`, `ple_emb_va`, `positions_va`, `seq_lens_va`,
//        `slot_ids_va`, `gdn_cache_idx_va`, `gdn_has_init_va`, `logits_dst_va`, per-layer GDN
//        conv1d ping-pong VAs, and scalar SRFs `kv_pos`, `seq_len`, `ring_offset`, `ple_has_init`,
//        `gdn_conv_init`, `qsa_k_sparse`) are stamped with layer-aware sentinels during one-time
//        bucket init and patched in-place directly inside PCIe-mapped `host_shared` memory with
//        zero chain recompilation and zero PDMA ECB staging copies.
//   3. The live arena starts above persistent SRAM and streams expert weights from HBM.
//   4. Verification uses exact sequence-major blocks, with separate token and state strides.
//      Unsupported requests decline before submission. Execution errors must never be replayed.

#include "banz/decode_contract.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace banz::qwen4 {

// ============================================================================
// 1. Constants, Env Controls & Real Qwen4-35B-A3B Topology
// ============================================================================

inline constexpr uint32_t kQwen4DirectNumLayers         = 40u;
inline constexpr uint32_t kQwen4DirectNumGdnLayers      = 30u;
inline constexpr uint32_t kQwen4DirectNumQsaLayers      = 10u;
inline constexpr uint32_t kQwen4DirectPleLayerIdx       = 1u;
inline constexpr uint32_t kQwen4DirectMinRows           = 1u;
inline constexpr uint32_t kQwen4DirectDefaultMaxRows    = 32u;
inline constexpr uint32_t kQwen4DirectMaxRowsCap        = 32u;
inline constexpr uint32_t kQwen4DirectDefaultTpcCores   = 24u;
inline constexpr uint64_t kQwen4DirectSramAlignBytes    = 256ULL;
inline constexpr uint64_t kQwen4DirectSramReservedBot   = 256ULL * 1024ULL;        // 256 KiB SCAL guard
inline constexpr uint64_t kQwen4DirectMaxSramBytes      = 47ULL * 1024ULL * 1024ULL; // 47 MiB strict cap
inline constexpr uint64_t kQwen4DirectG2TotalSramBytes  = 50329600ULL;             // Live Gaudi 2 usable SRAM
inline constexpr uint32_t kQwen4DirectInvalidOffset     = 0xFFFFFFFFu;
inline constexpr uint16_t kQwen4DirectGlobalPatchLayer  = 0x3Fu;                   // 63 = global/non-layer tag

inline constexpr std::array<uint32_t, 10> kQwen4DirectSupportedBuckets = {
    1u, 2u, 4u, 5u, 6u, 8u, 12u, 16u, 24u, 32u
};

// Required & optional Qwen4-35B-A3B decode TPC kernel ELF symbol names.
struct Qwen4DirectKernelNames {
    static constexpr const char* kEmbeddingLookup  = "embedding_lookup_bf16";
    static constexpr const char* kHcOps            = "qwen4_hc_ops_bf16";
    static constexpr const char* kMegaPostF8       = "banz_qwen4_mega_post_f8_bf16";
    static constexpr const char* kGdnMega24Tpc     = "banz_qwen4_gdn_mega_24tpc_bf16";
    static constexpr const char* kMegaNormRopeF8   = "banz_megafused_norm_rope_f8";
    static constexpr const char* kKvQuantIdx       = "banz_int4_kv_quant_idx_bf16";
    static constexpr const char* kSplitKvInt4      = "banz_qwen4_splitkv_int4_bf16";
    static constexpr const char* kSigmoidMul       = "sigmoid_mul_bf16";
    static constexpr const char* kPleGate          = "qwen4_ple_gate_bf16";
    static constexpr const char* kPleConv1dD3      = "qwen4_ple_conv1d_d3_bf16";
    static constexpr const char* kRouterTopkFast   = "banz_moe_router_topk_fast_bf16";
    static constexpr const char* kSlimSwigluF8     = "banz_decode_slim_swiglu_f8";
    static constexpr const char* kPrmoeGuSwigluF8  = "banz_prmoe_f8mac_gu_swiglu_fp8";
    static constexpr const char* kPrmoeF8MacFast   = "banz_prmoe_f8mac_fast";
    // Optional fast-path kernels:
    static constexpr const char* kHcPreMixT1Fp8    = "banz_qwen4_hc_pre_mix_t1_fp8";
    static constexpr const char* kQsaSparseIdx     = "banz_qwen4_qsa_sparse_idx_bf16";
    // Opt-in 1-SCAL-doorbell fused verify+accept+PLE-commit+DF2-draft kernels:
    static constexpr const char* kSpecAcceptI32     = "banz_qwen4_spec_accept_i32";
    static constexpr const char* kPleCommitBf16     = "banz_qwen4_ple_commit_bf16";
    // Q1 Dense-FP8 + Q2 Op-Diet (Rows 1-5) + Q3 MoE kernels:
    static constexpr const char* kMoeMmeOps         = "banz_moe_mme_ops_bf16";
    static constexpr const char* kHcSiluF8          = "banz_qwen4_hc_silu_f8_bf16";
    static constexpr const char* kHcGmeanF8Sc       = "banz_qwen4_hc_gmean_f8sc_bf16";
    static constexpr const char* kSwigluF8QuantFull = "banz_swiglu_f8quant_bf16";
    static constexpr const char* kEmbedRep4Norm     = "banz_qwen4_embed_rep4_norm_bf16";
    static constexpr const char* kQsaPrepKv         = "banz_qwen4_qsa_prep_kv_bf16";
    static constexpr const char* kSplitKvInt4Gated  = "banz_qwen4_splitkv_int4_gated_bf16";
    static constexpr const char* kMoePrep           = "banz_qwen4_moe_prep_bf16";
    static constexpr const char* kPleFuse           = "banz_qwen4_ple_fuse_bf16";
    static constexpr const char* kPrmoeReg2T8       = "banz_prmoe_f8mac_reg2_t8";
};

// Shared ABI constants for `banz_qwen4_spec_accept_i32.o` (versioned INT32 control/result blocks).
inline constexpr uint32_t kQwen4FusedSpecAbiVersion   = 2u;
inline constexpr uint32_t kQwen4FusedSpecMaxBlk       = 8u;
inline constexpr uint32_t kQwen4FusedSpecMaxBlkV2     = 16u;
inline constexpr uint32_t kQwen4FusedSpecCtrlWords    = 28u;
inline constexpr uint32_t kQwen4FusedSpecCtrlWordsV2  = 44u;
inline constexpr uint32_t kQwen4FusedSpecOutWords     = 16u;
inline constexpr uint32_t kQwen4FusedSpecCowOutWords  = 4u;

inline constexpr bool is_qwen4_fused_spec_blk(uint32_t blk) noexcept {
    return blk == 8u || blk == 12u || blk == 16u;
}
inline constexpr uint32_t kQwen4FusedSpecFlagEos     = 1u << 0u;
inline constexpr uint32_t kQwen4FusedSpecFlagBudget  = 1u << 1u;
inline constexpr int32_t  kQwen4FusedSpecStopNone    = 0;
inline constexpr int32_t  kQwen4FusedSpecStopEos     = 1;
inline constexpr int32_t  kQwen4FusedSpecStopBudget  = 2;
inline constexpr int32_t  kQwen4FusedSpecStopInvalid = 3;

inline constexpr uint64_t q4_align_up(uint64_t v, uint64_t align) noexcept {
    return (align == 0ULL) ? v : ((v + align - 1ULL) & ~(align - 1ULL));
}

inline constexpr uint32_t q4_ceil_div(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : ((a + b - 1u) / b);
}

inline uint32_t q4_f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// Opt-in toggle: `BANZ_QWEN4_DIRECT_DECODE=1` (default OFF = "0").
inline bool qwen4_direct_decode_on() noexcept {
    const char* v = std::getenv("BANZ_QWEN4_DIRECT_DECODE");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Max decode row bucket (`BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS`, default 32; clamped to [1..32]).
inline uint32_t qwen4_direct_decode_max_rows() noexcept {
    const char* v = std::getenv("BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') {
        return kQwen4DirectDefaultMaxRows;
    }
    char* endp = nullptr;
    const unsigned long parsed = std::strtoul(v, &endp, 10);
    if (endp == v || *endp != '\0') return kQwen4DirectDefaultMaxRows;
    if (parsed < kQwen4DirectMinRows) return kQwen4DirectMinRows;
    if (parsed > kQwen4DirectMaxRowsCap) return kQwen4DirectMaxRowsCap;
    return static_cast<uint32_t>(parsed);
}

inline constexpr bool is_qwen4_direct_bucket(uint32_t rows,
                                             uint32_t max_rows = kQwen4DirectDefaultMaxRows) noexcept {
    if (rows == 0u || rows > max_rows) return false;
    for (uint32_t b : kQwen4DirectSupportedBuckets) {
        if (b == rows) return true;
    }
    return false;
}

// The bridge coalesces input lines. Keep short tails on the per-slot path
// until packed continuation state has been validated against serial prefill.
inline bool serial_prefill_tail(bool enabled, size_t length, size_t offset, size_t limit) {
    return enabled && offset < length && length - offset <= std::clamp<size_t>(limit, 8, 1024);
}

struct Qwen4DirectConfig {
    bool     enabled                 = false;
    uint32_t max_rows                = kQwen4DirectDefaultMaxRows;
    bool     use_hc_pre_mix_t1_fp8   = true;  // R=1 24-TPC FP8 HC pre-mix when weights+kernel present
    bool     use_qsa_sparse_idx      = false; // Optional in-chain 4-mode QSA sparse indexer for long ctx
    bool     use_fused_qsa_qkv       = true;  // Use contiguous [9216, 2048] Q+K+V MME when present
    bool     int4_kv_swizzled        = true;  // Pre-swizzled split-halves symmetric g256 INT4 KV
    bool     use_host_ecb            = true;  // Patch PCIe-mapped Host-ECB in place (< 15 us)
    double   chain_timeout_ms        = 5000.0;
    bool use_hc_pre_mix_t8 = false;  // Different reduction order changed greedy output in the card 4 trial.
    bool dedup_moe = true;
    bool async_d2 = true;
    bool p3_grp_moe = false;         // Opt-in Phase 3 SLM-grouped MoE C2 kernels (`BANZ_QWEN4_P3_GRP_MOE=1`)
    uint32_t p3_grp_moe_max_grp = 4u; // 4 (`grp_c2_fp8`) or 2 (`grp2_c2_fp8`) via `BANZ_QWEN4_P3_GRP_MOE_MAX_GRP`
    bool p3_gdn_tile4_cow = false;   // Opt-in Phase 3 Tile4 GDN with CoW+SPLIT_HV (`BANZ_QWEN4_P3_GDN_TILE4_COW=1`)
    bool fused_spec = false;         // Opt-in 1-doorbell fused verify+accept+commit+5L-DF2 (`BANZ_QWEN4_DD_FUSED_SPEC=1`)
    // Q1 All-FP8 Dense MME path (set from runner when `dense_fp8_loaded && levers.dense_fp8_mme`):
    bool dense_fp8_mme         = false;
    bool dense_fp8_per_channel = false;
    // Q2 Op-Diet Rows 1..5 (master `BANZ_QWEN4_DD_OP_DIET=1|0x1f|0x7f|0xff`, or per-row flags):
    bool op_diet_row1      = false; // bit0: Fused embed + repeat4 + Layer-0 norm (-2 ops)
    bool op_diet_row2      = false; // bit1: Fused QSA Q/K norm+RoPE + KV INT4 scatter + folded SplitKV gate (-40 ops)
    bool op_diet_row3      = false; // bit2: Fused MLP router top-8 + shared SwiGLU [+ mixed FP8 quant] (-80 / -40 ops)
    bool op_diet_row4      = false; // bit3: Packed 512-col DF2 context K/V projection (-5 ops)
    bool op_diet_row5      = false; // bit4: Joined PLE K/V + dual input norms + fuse_add+L1 norm (-3 ops)
    // Wave-2A Op-Diet + GDN upgrades (bits 5..7 of `BANZ_QWEN4_DD_OP_DIET` or dedicated env vars):
    bool op_diet_df2_w2    = false; // bit5: DF2 draft packed QKV (-10 MME) + 2D split top-k (-20 TPC) + L4 fused norm+f8 (-1 TPC)
    bool op_diet_short_qsa = false; // bit6: Short-ctx (kv<=1024) 1-pass gated QSA skipping Mode-1 LSE (-10 TPC ops)
    bool op_diet_hc_tap    = false; // bit7: Fused tap dual-store in hc_mean_tap (-5 TPC ops)
    bool gdn_tile4_w2      = true;  // Hoisted tile_k/tile_q K<=8 GDN megakernel (`BANZ_QWEN4_DD_GDN_W2=0|1`, default 1)
    bool gdn_split_v2      = false; // Opt-in 64-block SPLIT_V2 GDN + hc_pre_fused normsig (`BANZ_QWEN4_DD_GDN_SPLIT_V2=1`)
    // Q3 Balanced TPC MoE Down (`reg2_t8`) + MME B2B EB=0 elision with exact VA footprints:
    bool reg2_down     = false; // `BANZ_QWEN4_DD_REG2_DOWN=1` (0-ULP register-only 2-token reuse down)
    bool mme_b2b_no_eb = false; // `BANZ_QWEN4_DD_MME_B2B_NO_EB=1` (multi-predecessor WAR-checked EB=0)
    // Wave-2B/3 Rescaled-FP8 MME MoE (`kWaveMmeOp9`) inside DirectDecode unbroken chain (`BANZ_QWEN4_DD_OP9_MOE=1`):
    bool     op9_moe            = false;
    uint32_t op9_moe_min_rows   = 16u;  // `BANZ_QWEN4_DD_OP9_MIN_ROWS` (default 16; override 8/12 for A/B)
    bool     op9_fused_epilogue = true; // `BANZ_QWEN4_DD_OP9_FUSED_EPI` (Wave-3: -79 TPC ops via op9_epilogue)
    // Wave-4 Half-Tile Deduped Routed MoE (`BANZ_QWEN4_DD_MOE_HALFTILE_DEDUP=1`, default 0):
    bool     moe_halftile_dedup = false;

    static Qwen4DirectConfig from_env() noexcept {
        Qwen4DirectConfig c{};
        c.enabled  = qwen4_direct_decode_on();
        c.max_rows = qwen4_direct_decode_max_rows();
        const auto flag = [](const char* value, bool fallback) {
            if (!value || !value[0]) return fallback;
            if (std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 ||
                std::strcmp(value, "false") == 0) return false;
            if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0 ||
                std::strcmp(value, "true") == 0) return true;
            return fallback;
        };
        c.use_hc_pre_mix_t8 = flag(std::getenv("BANZ_QWEN4_DD_PREMIX_T8"), false);
        c.dedup_moe = flag(std::getenv("BANZ_QWEN4_DD_DEDUP_MOE"), true);
        c.async_d2 = flag(std::getenv("BANZ_QWEN4_DD_ASYNC_D2"), true);
        c.p3_grp_moe = flag(std::getenv("BANZ_QWEN4_P3_GRP_MOE"), false);
        if (const char* mg = std::getenv("BANZ_QWEN4_P3_GRP_MOE_MAX_GRP"); mg && mg[0] == '2' && mg[1] == '\0') {
            c.p3_grp_moe_max_grp = 2u;
        }
        c.p3_gdn_tile4_cow = flag(std::getenv("BANZ_QWEN4_P3_GDN_TILE4_COW"), false);
        c.fused_spec = flag(std::getenv("BANZ_QWEN4_DD_FUSED_SPEC"), false);
        // Support decimal (`1`, `31`, `255`), hex (`0x1f`, `0x7f`, `0xff`), or `all`!
        // `1` enables Wave-1 rows 1..5 (`0x1f`); `2` or `all` enables Wave-1 + Wave-2A (`0xff`).
        uint32_t diet_mask = 0u;
        if (const char* dv = std::getenv("BANZ_QWEN4_DD_OP_DIET"); dv && dv[0]) {
            if (std::strcmp(dv, "all") == 0 || std::strcmp(dv, "2") == 0) {
                diet_mask = 0xFFu;
            } else if (std::strcmp(dv, "1") == 0 || std::strcmp(dv, "on") == 0 || std::strcmp(dv, "true") == 0) {
                diet_mask = 0x1Fu;
            } else {
                char* endp = nullptr;
                const unsigned long parsed = std::strtoul(dv, &endp, 0);
                if (endp && endp != dv) diet_mask = static_cast<uint32_t>(parsed);
            }
        }
        c.op_diet_row1      = flag(std::getenv("BANZ_QWEN4_DD_ROW1"),      (diet_mask & 0x01u) != 0u);
        c.op_diet_row2      = flag(std::getenv("BANZ_QWEN4_DD_ROW2"),      (diet_mask & 0x02u) != 0u);
        c.op_diet_row3      = flag(std::getenv("BANZ_QWEN4_DD_ROW3"),      (diet_mask & 0x04u) != 0u);
        c.op_diet_row4      = flag(std::getenv("BANZ_QWEN4_DD_ROW4"),      (diet_mask & 0x08u) != 0u);
        c.op_diet_row5      = flag(std::getenv("BANZ_QWEN4_DD_ROW5"),      (diet_mask & 0x10u) != 0u);
        c.op_diet_df2_w2    = flag(std::getenv("BANZ_QWEN4_DD_DF2_W2"),    (diet_mask & 0x20u) != 0u);
        c.op_diet_short_qsa = flag(std::getenv("BANZ_QWEN4_DD_SHORT_QSA"), (diet_mask & 0x40u) != 0u);
        c.op_diet_hc_tap    = flag(std::getenv("BANZ_QWEN4_DD_HC_TAP"),    (diet_mask & 0x80u) != 0u);
        c.gdn_tile4_w2      = flag(std::getenv("BANZ_QWEN4_DD_GDN_W2"),    true);
        c.gdn_split_v2      = flag(std::getenv("BANZ_QWEN4_DD_GDN_SPLIT_V2"), false);
        c.reg2_down     = flag(std::getenv("BANZ_QWEN4_DD_REG2_DOWN"), false);
        c.mme_b2b_no_eb = flag(std::getenv("BANZ_QWEN4_DD_MME_B2B_NO_EB"), false);
        c.op9_moe       = flag(std::getenv("BANZ_QWEN4_DD_OP9_MOE"), false);
        c.op9_fused_epilogue = flag(std::getenv("BANZ_QWEN4_DD_OP9_FUSED_EPI"), true);
        c.moe_halftile_dedup = flag(std::getenv("BANZ_QWEN4_DD_MOE_HALFTILE_DEDUP"), false);
        if (const char* mr = std::getenv("BANZ_QWEN4_DD_OP9_MIN_ROWS"); mr && mr[0] >= '0' && mr[0] <= '9') {
            char* ep = nullptr;
            const unsigned long parsed = std::strtoul(mr, &ep, 10);
            if (ep != mr && *ep == '\0' && parsed >= 1ul && parsed <= kQwen4DirectMaxRowsCap) {
                c.op9_moe_min_rows = static_cast<uint32_t>(parsed);
            }
        }
        return c;
    }
};

// Authoritative Qwen4-35B-A3B dimensions (single-card DP3 TP=1, matching `models/qwen4_35b_a3b.json`).
struct Qwen4DirectDims {
    uint32_t num_layers           = kQwen4DirectNumLayers;
    uint32_t hidden_size          = 2048u;
    uint32_t hc_mult              = 4u;
    uint32_t hidden4              = 8192u;   // hc_mult * hidden_size
    uint32_t hc_lowrank           = 256u;
    uint32_t vocab_size           = 248320u;
    uint32_t max_seq              = 524288u;
    uint32_t max_batch            = kQwen4DirectMaxRowsCap;

    // Recurrent Gated DeltaNet (GDN) dimensions (30 layers)
    uint32_t gdn_qk_heads         = 16u;
    uint32_t gdn_v_heads          = 32u;
    uint32_t gdn_head_dim         = 128u;
    uint32_t gdn_val_head_dim     = 128u;
    uint32_t gdn_conv_kernel      = 4u;
    uint32_t gdn_qkv_dim          = 8192u;   // 16*128 + 16*128 + 32*128
    uint32_t gdn_qkvz_dim         = 12288u;  // qkv_dim + 32*128
    uint32_t gdn_ab_dim           = 64u;     // 2 * 32
    uint32_t gdn_out_dim          = 4096u;   // 32 * 128
    uint32_t gdn_ssm_total_slots  = 0u;      // 0 -> max_batch (override with gdn_total_ssm_slots() when CoW active)
    uint32_t cow_stride = 0u;
    uint32_t conv_cow_slots = 0u;
    uint32_t gdn_conv_total_slots = 0u;      // 0 -> max_batch (override with conv pool slots when O(1) CoW active)

    // Sparse GQA (QSA) full-attention dimensions (10 layers)
    uint32_t qsa_q_heads          = 16u;
    uint32_t qsa_kv_heads         = 2u;
    uint32_t qsa_head_dim         = 256u;
    uint32_t qsa_rotary_dim       = 64u;
    uint32_t qsa_qg_dim           = 8192u;   // 16 * 256 * 2 (interleaved [Q_h, gate_h])
    uint32_t qsa_q_dim            = 4096u;   // 16 * 256
    uint32_t qsa_kv_dim           = 512u;    // 2 * 256
    uint32_t qsa_idx_heads        = 4u;
    uint32_t qsa_idx_kv_heads     = 1u;
    uint32_t qsa_idx_head_dim     = 128u;
    uint32_t qsa_idx_qk_dim       = 640u;    // (4 + 1) * 128
    uint32_t qsa_idx_kpool        = 4u;
    uint32_t qsa_idx_topk         = 2048u;
    uint32_t qsa_idx_tail_pools   = 16u;
    uint32_t qsa_idx_work_rows    = 0u;      // 0 -> max_batch (override with idx_arena.max_work_rows for verify)

    // Layer-1 PLE / Engram dimensions
    uint32_t ple_layer_idx        = kQwen4DirectPleLayerIdx;
    uint32_t ple_conv_kernel      = 4u;
    uint32_t ple_conv_slots       = 9u;      // d=3 dilated causal conv1d ring

    // MoE FFN dimensions (all 40 layers)
    uint32_t moe_num_experts      = 256u;
    uint32_t moe_topk             = 8u;
    uint32_t moe_inter            = 512u;
    uint32_t shared_inter         = 512u;

    // Scalar numerical constants
    float    rms_norm_eps         = 1.0e-6f;
    float    gemma_w_off          = 1.0f;    // Qwen4 GemmaRMSNorm (gamma + 1.0f)
    float    hc_silu_scale        = 0.25f;
    float    hc_mean_scale        = 0.25f;
    float    hc_inj_scale         = 0.25f;
    float    qsa_softmax_scale    = 0.0625f; // 1 / sqrt(256)
    float    gdn_q_scale          = 0.08838834764831845f; // 1 / sqrt(128)
    float    swiglu_limit         = 0.0f;    // Unclamped SwiGLU on Qwen4
    float    routed_scale         = 1.0f;

    constexpr uint64_t moe_w13_expert_bytes() const noexcept {
        return static_cast<uint64_t>(2u * moe_inter) * static_cast<uint64_t>(hidden_size); // 2.0 MiB
    }
    constexpr uint64_t moe_w2_expert_bytes() const noexcept {
        return static_cast<uint64_t>(hidden_size) * static_cast<uint64_t>(moe_inter);      // 1.0 MiB
    }
    constexpr uint64_t gdn_state_slot_bytes() const noexcept {
        return static_cast<uint64_t>(gdn_head_dim) * static_cast<uint64_t>(gdn_val_head_dim) *
               static_cast<uint64_t>(gdn_v_heads) * sizeof(float);                         // 2.0 MiB
    }
};

// Qwen4-35B-A3B exact hybrid layer schedule (`models/qwen4_35b_a3b.json`).
struct Qwen4Topology {
    static constexpr bool is_qsa_layer(uint32_t layer) noexcept {
        return (layer & 3u) == 3u; // {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
    }
    static constexpr bool is_gdn_layer(uint32_t layer) noexcept {
        return !is_qsa_layer(layer); // 30 recurrent GDN layers
    }
    static constexpr uint32_t qsa_layer_index(uint32_t layer) noexcept {
        return layer >> 2u; // 0..9
    }
    static constexpr uint32_t gdn_layer_index(uint32_t layer) noexcept {
        return layer - (layer >> 2u); // 0..29
    }
    static constexpr bool is_ple_layer(uint32_t layer) noexcept {
        return layer == kQwen4DirectPleLayerIdx; // Layer 1
    }
    static constexpr bool can_fuse_next_norm(uint32_t layer) noexcept {
        // At layer 0, Layer-1 PLE modifies `h` before Layer-1 `attn_hc.hc_norm`.
        return (layer + 1u) != kQwen4DirectPleLayerIdx;
    }
    // Optimal 24-TPC split count for `banz_qwen4_splitkv_int4_bf16` (`H_kv = 2`).
    static constexpr uint32_t choose_splitkv_splits(uint32_t rows) noexcept {
        if (rows <= 1u) return 12u; // 2 * 12 * 1 = 24 TPCs
        if (rows <= 2u) return 6u;  // 2 * 6 * 2  = 24 TPCs
        return rows <= 8u ? 3u : 1u;
    }
};

// ============================================================================
// 2. Header-Only Gaudi 2 TPC Tensor Helpers (Zero Link Dependencies)
// ============================================================================

inline ::ge::BlockTpcTensor q4_make_tpc_tensor_1d(uint64_t dev_va,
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

inline ::ge::BlockTpcTensor q4_make_tpc_tensor_2d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = q4_make_tpc_tensor_1d(dev_va, dt, dim0_size, bypass_l0);
    const uint32_t d1      = std::max(1u, dim1_size);
    const uint32_t last_d  = (d1 > 1u) ? 1u : 0u;
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_1_size           = d1;
    t.dim_1_stride         = t.dim_0_size;
    return t;
}

inline ::ge::BlockTpcTensor q4_make_tpc_tensor_2d_strided(uint64_t dev_va,
                                                          ::ge::TpcTensorDataType dt,
                                                          uint32_t dim0_size,
                                                          uint32_t dim1_size,
                                                          uint32_t dim1_stride,
                                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = q4_make_tpc_tensor_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    t.dim_1_stride         = std::max(t.dim_0_size, dim1_stride);
    return t;
}

inline ::ge::BlockTpcTensor q4_make_tpc_tensor_3d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  uint32_t dim2_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = q4_make_tpc_tensor_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    const uint32_t d2      = std::max(1u, dim2_size);
    constexpr uint32_t last_d = 2u;
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_2_size           = d2;
    t.dim_2_stride         = t.dim_0_size * t.dim_1_size;
    return t;
}

inline ::ge::BlockTpcTensor q4_make_tpc_tensor_3d_strided(uint64_t dev_va,
                                                          ::ge::TpcTensorDataType dt,
                                                          uint32_t dim0_size,
                                                          uint32_t dim1_size,
                                                          uint32_t dim2_size,
                                                          uint32_t dim1_stride,
                                                          uint32_t dim2_stride,
                                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = q4_make_tpc_tensor_3d(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    t.dim_1_stride         = std::max(t.dim_0_size, dim1_stride);
    t.dim_2_stride         = std::max(t.dim_1_stride * t.dim_1_size, dim2_stride);
    return t;
}

inline ::ge::BlockTpcTensor q4_make_tpc_tensor_4d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  uint32_t dim2_size,
                                                  uint32_t dim3_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = q4_make_tpc_tensor_3d(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    const uint32_t d3      = std::max(1u, dim3_size);
    constexpr uint32_t last_d = 3u;
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_3_size           = d3;
    t.dim_3_stride         = t.dim_0_size * t.dim_1_size * t.dim_2_size;
    return t;
}

inline uint32_t q4_active_tpcs(uint32_t items, uint32_t max_tpcs = kQwen4DirectDefaultTpcCores) noexcept {
    return std::max(1u, std::min(items, max_tpcs));
}

// ============================================================================
// 3. Strictly Validated <= 47 MiB Gaudi 2 SRAM Residency Layout
// ============================================================================

struct SramRegion {
    const char* name  = "";
    uint64_t    addr  = 0ULL;
    uint64_t    bytes = 0ULL;
};

class SramArenaBuilder {
public:
    SramArenaBuilder(uint64_t usable_base, uint64_t budget_bytes) noexcept
        : base_(q4_align_up(usable_base, kQwen4DirectSramAlignBytes)),
          cursor_(base_),
          limit_(base_ + budget_bytes) {}

    uint64_t alloc(const char* name, uint64_t raw_bytes, uint64_t align = kQwen4DirectSramAlignBytes) {
        const uint64_t a     = std::max<uint64_t>(align, kQwen4DirectSramAlignBytes);
        const uint64_t start = q4_align_up(cursor_, a);
        const uint64_t sz    = q4_align_up(std::max<uint64_t>(raw_bytes, 1ULL), kQwen4DirectSramAlignBytes);
        if (start < base_ || start + sz > limit_) {
            overflow_      = true;
            overflow_name_ = name;
            return 0ULL;
        }
        regions_.push_back(SramRegion{name, start, sz});
        cursor_ = start + sz;
        return start;
    }

    bool     overflow() const noexcept { return overflow_; }
    uint64_t base() const noexcept { return base_; }
    uint64_t used_bytes() const noexcept { return cursor_ - base_; }
    uint64_t limit_bytes() const noexcept { return limit_ - base_; }
    const std::vector<SramRegion>& regions() const noexcept { return regions_; }

    bool validate(std::string* err = nullptr) const {
        if (overflow_) {
            if (err != nullptr) {
                *err = std::string("Qwen4 SRAM arena overflow allocating ") + overflow_name_;
            }
            return false;
        }
        if (used_bytes() > limit_bytes() || used_bytes() > kQwen4DirectMaxSramBytes) {
            if (err != nullptr) *err = "Qwen4 SRAM arena exceeds 47 MiB budget";
            return false;
        }
        for (size_t i = 0u; i < regions_.size(); ++i) {
            const SramRegion& a = regions_[i];
            if (a.bytes == 0ULL || (a.addr & (kQwen4DirectSramAlignBytes - 1ULL)) != 0ULL) {
                if (err != nullptr) *err = std::string("Unaligned or empty SRAM region: ") + a.name;
                return false;
            }
            if (a.addr < base_ || a.addr + a.bytes > limit_) {
                if (err != nullptr) *err = std::string("Out-of-bounds SRAM region: ") + a.name;
                return false;
            }
            for (size_t j = i + 1u; j < regions_.size(); ++j) {
                const SramRegion& b = regions_[j];
                if (a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes) {
                    if (err != nullptr) {
                        *err = std::string("Overlapping SRAM regions: ") + a.name + " vs " + b.name;
                    }
                    return false;
                }
            }
        }
        return true;
    }

private:
    uint64_t                base_          = 0ULL;
    uint64_t                cursor_        = 0ULL;
    uint64_t                limit_         = 0ULL;
    bool                    overflow_      = false;
    const char*             overflow_name_ = "";
    std::vector<SramRegion> regions_;
};

// Complete pairwise non-overlapping Qwen4-35B-A3B SRAM residency layout for decode bucket R:
//   - Core 4-stream mHC residual + norm + FP8 + HC scratch (~0.18 MiB @ R=1, ~2.15 MiB @ R=32)
//   - GDN recurrent scratch + double-buffered active state tiles (~4.14 MiB @ R=1, ~6.50 MiB @ R=32)
//   - QSA SparseGQA attention + Split-KV + sparse indexer tiles (~0.25 MiB @ R=1, ~1.96 MiB @ R=32)
//   - Layer-1 PLE dilated conv1d/gate scratch (~0.10 MiB @ R=1, ~2.63 MiB @ R=32)
//   - MoE activations + double-buffered 4-expert weight staging banks (24.0 MiB + ~1.56 MiB @ R=32)
//   - Grand total: ~28.8 MiB @ R=1, ~38.8 MiB @ R=32 (strictly <= 47.0 MiB across ALL buckets!).
struct Qwen4DirectSramLayout {
    static constexpr uint32_t kMoeBankExperts = 4u; // 4 experts/bank: w13=8 MiB x2, w2=4 MiB x2

    uint64_t base          = 0ULL;
    uint64_t total_bytes   = 0ULL;
    uint32_t rows          = 0u;
    uint32_t qsa_splits    = 1u;

    // 4-stream mHC residual & norm activations
    uint64_t h_res          = 0ULL; // [4*H, R] BF16
    uint64_t h_norm         = 0ULL; // [4*H, R] BF16
    uint64_t h_norm_f8      = 0ULL; // [4*H, R] FP8_143 (Q1 dense FP8 w_down input)
    uint64_t h_norm_sc      = 0ULL; // [R]      FP32
    uint64_t hc_dn          = 0ULL; // [256, R] BF16
    uint64_t hc_dn_f8       = 0ULL; // [256, R] FP8_143
    uint64_t hc_dn_sc       = 0ULL; // [R]      FP32
    uint64_t hc_up          = 0ULL; // [4*H, R] BF16
    uint64_t hc_inj         = 0ULL; // [4, R]   BF16
    uint64_t hc_part_dn     = 0ULL; // [256, 24] FP32 (R=1 24-TPC FP8 HC pre-mix)
    uint64_t hc_part_inj    = 0ULL; // [4, 24]   FP32
    uint64_t mixed          = 0ULL; // [H, R]   BF16
    uint64_t mixed_f8       = 0ULL; // [H, R]   FP8_143
    uint64_t mixed_sc       = 0ULL; // [R]      FP32
    uint64_t sub_out        = 0ULL; // [H, R]   BF16
    uint64_t mega_ss_part   = 0ULL; // [32, R]  FP32
    uint64_t mega_amax_part = 0ULL; // [32, R]  FP32

    // GDN recurrent scratch + double-buffered active state tiles
    uint64_t gdn_qkvz       = 0ULL; // [12288, R] BF16
    uint64_t gdn_ab         = 0ULL; // [64, R]    BF16
    uint64_t gdn_out        = 0ULL; // [4096, R]  BF16
    uint64_t gdn_out_f8     = 0ULL; // [4096, R]  FP8_143 (Q1 dense FP8 gdn_out / qsa_o input)
    uint64_t gdn_out_sc     = 0ULL; // [R]        FP32
    uint64_t gdn_conv_ping  = 0ULL; // [8192, 3, R] BF16
    uint64_t gdn_state_tile[2] = {0ULL, 0ULL}; // 2 x [128, 128, 32] FP32 (2 x 2.0 MiB)

    // QSA / GQA full-attention scratch
    uint64_t qsa_qg         = 0ULL; // [8192, R] BF16 (interleaved Q + sigmoid gate)
    uint64_t qsa_q          = 0ULL; // [4096, R] BF16 (normed + RoPE Q)
    uint64_t qsa_k          = 0ULL; // [512, R]  BF16
    uint64_t qsa_v          = 0ULL; // [512, R]  BF16
    uint64_t qsa_attn_out   = 0ULL; // [4096, R] BF16
    uint64_t qsa_out_part   = 0ULL; // [256, S, 16, R] FP32
    uint64_t qsa_m_part     = 0ULL; // [S, 16, R] FP32
    uint64_t qsa_l_part     = 0ULL; // [S, 16, R] FP32
    uint64_t qsa_idx_qk     = 0ULL; // [640, R]  BF16
    uint64_t qsa_idx_q_norm = 0ULL; // [128, 4, R] BF16
    uint64_t qsa_idx_table  = 0ULL; // [2048, R] INT32

    // Layer-1 PLE scratch
    uint64_t ple_k          = 0ULL; // [8192, R] BF16
    uint64_t ple_v          = 0ULL; // [2048, R] BF16
    uint64_t ple_qn         = 0ULL; // [8192, R] BF16
    uint64_t ple_gv         = 0ULL; // [8192, R] BF16
    uint64_t ple_gvn        = 0ULL; // [8192, R] BF16
    uint64_t ple_conv       = 0ULL; // [8192, R] BF16

    // MoE FFN activation scratch + double-buffered weight staging tiles
    uint64_t router_logits  = 0ULL; // [256, R] BF16
    uint64_t topk_ids       = 0ULL; // [8, R]   INT32
    uint64_t topk_weights   = 0ULL; // [8, R]   FP32
    uint64_t expert_hist    = 0ULL; // [256]    INT32
    uint64_t sh_gu_out      = 0ULL; // [1024, R] BF16
    uint64_t sh_act_bf16    = 0ULL; // [512, R]  BF16 (feeds BF16 mb.sh_down MME)
    uint64_t sh_act_f8      = 0ULL; // [512, R]  FP8_143 (Q1 dense FP8 sh_down input)
    uint64_t sh_act_sc      = 0ULL; // [R]       FP32
    uint64_t sh_out         = 0ULL; // [2048, R] BF16
    uint64_t routed_mid_f8[2] = {0ULL, 0ULL}; // 2 x [512, 8*R] FP8_143
    uint64_t routed_mid_sc[2] = {0ULL, 0ULL}; // 2 x [8*R]      FP32
    uint64_t routed_mid_f32   = 0ULL;         // [512, 8*R]     FP32 (Wave-4 half-tile dedup GU -> Down)
    uint64_t routed_mid_hmax  = 0ULL;         // [2, 8*R]       FP32 (Wave-4 per-half-tile absmax)
    uint64_t routed_dn_out  = 0ULL; // [2048, 8*R] BF16 (per-route down output)
    uint64_t moe_w13_bank[2] = {0ULL, 0ULL}; // 2 x (4 * 2 MiB = 8 MiB) FP8_143
    uint64_t moe_w2_bank[2]  = {0ULL, 0ULL}; // 2 x (4 * 1 MiB = 4 MiB) FP8_143

    std::vector<SramRegion> regions;

    bool validate(std::string* err = nullptr) const {
        if (rows == 0u || total_bytes == 0ULL || total_bytes > kQwen4DirectMaxSramBytes) {
            if (err != nullptr) *err = "Qwen4DirectSramLayout empty or exceeds 47 MiB cap";
            return false;
        }
        if ((base & (kQwen4DirectSramAlignBytes - 1ULL)) != 0ULL) {
            if (err != nullptr) *err = "Qwen4DirectSramLayout base is not 256B-aligned";
            return false;
        }
        for (size_t i = 0u; i < regions.size(); ++i) {
            const SramRegion& a = regions[i];
            if (a.bytes == 0ULL || (a.addr & (kQwen4DirectSramAlignBytes - 1ULL)) != 0ULL) {
                if (err != nullptr) *err = std::string("Unaligned/empty region: ") + a.name;
                return false;
            }
            if (a.addr < base || a.addr + a.bytes > base + total_bytes) {
                if (err != nullptr) *err = std::string("Region out of bounds: ") + a.name;
                return false;
            }
            for (size_t j = i + 1u; j < regions.size(); ++j) {
                const SramRegion& b = regions[j];
                if (a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes) {
                    if (err != nullptr) {
                        *err = std::string("Overlapping regions: ") + a.name + " vs " + b.name;
                    }
                    return false;
                }
            }
        }
        return true;
    }

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t rows,
                      const Qwen4DirectDims& d,
                      Qwen4DirectSramLayout& out,
                      std::string* err = nullptr,
                      uint64_t first_free = 0ULL,
                      bool reserve_staging = true) {
        if (rows == 0u || rows > kQwen4DirectMaxRowsCap) {
            if (err != nullptr) *err = "Qwen4DirectSramLayout invalid row bucket";
            return false;
        }
        if (sram_total_bytes <= kQwen4DirectSramReservedBot) {
            if (err != nullptr) *err = "SRAM window too small for bottom guard";
            return false;
        }
        const uint64_t offset = std::max<uint64_t>(kQwen4DirectSramReservedBot,
            first_free > sram_base ? first_free - sram_base : 0ULL);
        if (offset >= sram_total_bytes || (offset & (kQwen4DirectSramAlignBytes - 1u))) {
            if (err) *err = "Invalid scratch start after persistent SRAM allocations";
            return false;
        }
        const uint64_t usable_base = sram_base + offset;
        const uint64_t budget = std::min<uint64_t>(sram_total_bytes - offset, kQwen4DirectMaxSramBytes);
        SramArenaBuilder ab(usable_base, budget);

        const uint64_t R     = static_cast<uint64_t>(rows);
        const uint64_t S     = static_cast<uint64_t>(Qwen4Topology::choose_splitkv_splits(rows));
        const uint64_t routes = R * static_cast<uint64_t>(d.moe_topk);

        Qwen4DirectSramLayout s{};
        s.base       = ab.base();
        s.rows       = rows;
        s.qsa_splits = static_cast<uint32_t>(S);

        // 1. Core 4-stream mHC residual & norm activations
        s.h_res          = ab.alloc("h_res", R * d.hidden4 * 2ULL);
        s.h_norm         = ab.alloc("h_norm", R * d.hidden4 * 2ULL);
        s.h_norm_f8      = ab.alloc("h_norm_f8", R * d.hidden4 * 1ULL);
        s.h_norm_sc      = ab.alloc("h_norm_sc", R * 4ULL);
        s.hc_dn          = ab.alloc("hc_dn", R * (d.hc_lowrank + d.hc_mult) * 2ULL);
        s.hc_dn_f8       = ab.alloc("hc_dn_f8", R * d.hc_lowrank * 1ULL);
        s.hc_dn_sc       = ab.alloc("hc_dn_sc", R * 4ULL);
        s.hc_up          = ab.alloc("hc_up", R * d.hidden4 * 2ULL);
        s.hc_inj         = ab.alloc("hc_inj", R * d.hc_mult * 2ULL);
        s.hc_part_dn     = ab.alloc("hc_part_dn", static_cast<uint64_t>(d.hc_lowrank) * 24ULL * 4ULL);
        s.hc_part_inj    = ab.alloc("hc_part_inj", static_cast<uint64_t>(d.hc_mult) * 24ULL * 4ULL);
        s.mixed          = ab.alloc("mixed", R * d.hidden_size * 2ULL);
        s.mixed_f8       = ab.alloc("mixed_f8", R * d.hidden_size * 1ULL);
        s.mixed_sc       = ab.alloc("mixed_sc", R * 4ULL);
        s.sub_out        = ab.alloc("sub_out", R * d.hidden_size * 2ULL);
        s.mega_ss_part   = ab.alloc("mega_ss_part", R * 32ULL * 4ULL);
        s.mega_amax_part = ab.alloc("mega_amax_part", R * 32ULL * 4ULL);

        // 2. GDN recurrent scratch + double-buffered active state tiles
        s.gdn_qkvz          = ab.alloc("gdn_qkvz", R * (d.gdn_qkvz_dim + d.gdn_ab_dim) * 2ULL);
        s.gdn_ab            = ab.alloc("gdn_ab", R * d.gdn_ab_dim * 2ULL);
        s.gdn_out           = ab.alloc("gdn_out", R * d.gdn_out_dim * 2ULL);
        s.gdn_out_f8        = ab.alloc("gdn_out_f8", R * d.gdn_out_dim * 1ULL);
        s.gdn_out_sc        = ab.alloc("gdn_out_sc", R * 4ULL);
        if (reserve_staging) {
            s.gdn_conv_ping     = ab.alloc("gdn_conv_ping", R * d.gdn_qkv_dim * 3ULL * 2ULL);
            s.gdn_state_tile[0] = ab.alloc("gdn_state_tile_0", d.gdn_state_slot_bytes());
            s.gdn_state_tile[1] = ab.alloc("gdn_state_tile_1", d.gdn_state_slot_bytes());
        }

        // 3. QSA / GQA full-attention scratch
        s.qsa_qg         = ab.alloc("qsa_qg", R * d.qsa_qg_dim * 2ULL);
        s.qsa_q          = ab.alloc("qsa_q", R * d.qsa_q_dim * 2ULL);
        s.qsa_k          = ab.alloc("qsa_k", R * d.qsa_kv_dim * 2ULL);
        s.qsa_v          = ab.alloc("qsa_v", R * d.qsa_kv_dim * 2ULL);
        s.qsa_attn_out   = ab.alloc("qsa_attn_out", R * d.qsa_q_dim * 2ULL);
        s.qsa_out_part   = ab.alloc("qsa_out_part", R * d.qsa_q_heads * S * d.qsa_head_dim * 4ULL);
        s.qsa_m_part     = ab.alloc("qsa_m_part", R * d.qsa_q_heads * S * 4ULL);
        s.qsa_l_part     = ab.alloc("qsa_l_part", R * d.qsa_q_heads * S * 4ULL);
        s.qsa_idx_qk     = ab.alloc("qsa_idx_qk", R * d.qsa_idx_qk_dim * 2ULL);
        s.qsa_idx_q_norm = ab.alloc("qsa_idx_q_norm", R * d.qsa_idx_heads * d.qsa_idx_head_dim * 2ULL);
        s.qsa_idx_table  = ab.alloc("qsa_idx_table", R * d.qsa_idx_topk * 4ULL);

        // 4. Layer-1 PLE scratch
        s.ple_k    = ab.alloc("ple_k", R * d.hidden4 * 2ULL);
        s.ple_v    = ab.alloc("ple_v", R * d.hidden_size * 2ULL);
        s.ple_qn   = ab.alloc("ple_qn", R * d.hidden4 * 2ULL);
        s.ple_gv   = ab.alloc("ple_gv", R * d.hidden4 * 2ULL);
        s.ple_gvn  = ab.alloc("ple_gvn", R * d.hidden4 * 2ULL);
        s.ple_conv = ab.alloc("ple_conv", R * d.hidden4 * 2ULL);

        // 5. MoE activation scratch + double-buffered weight staging banks
        s.router_logits    = ab.alloc("router_logits", R * d.moe_num_experts * 2ULL);
        s.topk_ids         = ab.alloc("topk_ids", routes * 4ULL);
        s.topk_weights     = ab.alloc("topk_weights", routes * 4ULL);
        s.expert_hist      = ab.alloc("expert_hist", static_cast<uint64_t>(d.moe_num_experts) * 4ULL);
        s.sh_gu_out        = ab.alloc("sh_gu_out", R * (2ULL * d.shared_inter) * 2ULL);
        s.sh_act_bf16      = ab.alloc("sh_act_bf16", R * d.shared_inter * 2ULL);
        s.sh_act_f8        = ab.alloc("sh_act_f8", R * d.shared_inter * 1ULL);
        s.sh_act_sc        = ab.alloc("sh_act_sc", R * 4ULL);
        s.sh_out           = ab.alloc("sh_out", R * d.hidden_size * 2ULL);
        s.routed_mid_f8[0] = ab.alloc("routed_mid_f8_0", routes * d.moe_inter * 1ULL);
        s.routed_mid_f8[1] = ab.alloc("routed_mid_f8_1", routes * d.moe_inter * 1ULL);
        s.routed_mid_sc[0] = ab.alloc("routed_mid_sc_0", routes * 4ULL);
        s.routed_mid_sc[1] = ab.alloc("routed_mid_sc_1", routes * 4ULL);
        s.routed_mid_f32   = ab.alloc("routed_mid_f32",  routes * d.moe_inter * 4ULL);
        s.routed_mid_hmax  = ab.alloc("routed_mid_hmax", routes * std::max<uint64_t>(1ULL, d.moe_inter / 256u) * 4ULL);
        s.routed_dn_out    = ab.alloc("routed_dn_out", routes * d.hidden_size * 2ULL);

        // Linear experts read HBM directly. Only staged weights need these banks.
        if (reserve_staging) {
            const uint64_t w13_bank_bytes = static_cast<uint64_t>(kMoeBankExperts) * d.moe_w13_expert_bytes();
            const uint64_t w2_bank_bytes  = static_cast<uint64_t>(kMoeBankExperts) * d.moe_w2_expert_bytes();
            s.moe_w13_bank[0]  = ab.alloc("moe_w13_bank_0", w13_bank_bytes);
            s.moe_w13_bank[1]  = ab.alloc("moe_w13_bank_1", w13_bank_bytes);
            s.moe_w2_bank[0]   = ab.alloc("moe_w2_bank_0", w2_bank_bytes);
            s.moe_w2_bank[1]   = ab.alloc("moe_w2_bank_1", w2_bank_bytes);
        }

        if (!ab.validate(err)) return false;
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        if (!s.validate(err)) return false;
        out = std::move(s);
        return true;
    }
};

// ============================================================================
// 4. Lightweight Layer-Aware Host-ECB VA & SRF Binary Patcher (< 15 us / 40L)
// ============================================================================

enum class Qwen4PatchTag : uint16_t {
    kNone            = 0u,
    // Global per-step dynamic VA tags
    kTokenIdsAddr    = 1u,
    kPleEmbAddr      = 2u,
    kPositionsAddr   = 3u,
    kSeqLensAddr     = 4u,
    kSlotIdsAddr     = 5u,
    kGdnCacheIdxAddr = 6u,
    kGdnHasInitAddr  = 7u,
    kLogitsDstAddr   = 8u,
    // Per-layer dynamic VA tags (layer_idx in [0..39])
    kGdnConvInAddr   = 9u,
    kGdnConvOutAddr  = 10u,
    kQsaKCacheAddr   = 11u,
    kQsaKScaleAddr   = 12u,
    kQsaVCacheAddr   = 13u,
    kQsaVScaleAddr   = 14u,
    // Scalar SRF dynamic per-step tags
    kKvPosSrf        = 15u,
    kSeqLenSrf       = 16u,
    kRingOffsetSrf   = 17u,
    kPleHasInitSrf   = 18u,
    kGdnConvInitSrf  = 19u,
    kQsaKSparseSrf   = 20u,
    kPleStateAddr    = 21u,
    kConvTableAddr   = 22u,
    kQsaIdxKRingAddr = 23u,
    kQsaIdxKPoolAddr = 24u,
    kCount           = 25u,
};

inline constexpr uint64_t kQ4EcbSentinelVaBase   = 0x0000A40000000000ULL;
inline constexpr uint64_t kQ4EcbSentinelMaxDelta = 0x0000000004000000ULL; // +/- 64 MiB MME addend window
inline constexpr uint32_t kQ4EcbSentinelSrfBase  = 0x5A400000u;

inline constexpr uint64_t make_q4_sentinel_va(Qwen4PatchTag tag,
                                              uint16_t layer_idx = kQwen4DirectGlobalPatchLayer) noexcept {
    return kQ4EcbSentinelVaBase |
           (static_cast<uint64_t>(static_cast<uint16_t>(tag) & 0x1Fu) << 36u) |
           (static_cast<uint64_t>(layer_idx & 0x3Fu) << 28u);
}

inline constexpr uint32_t make_q4_sentinel_srf(Qwen4PatchTag tag,
                                               uint16_t layer_idx = kQwen4DirectGlobalPatchLayer) noexcept {
    return kQ4EcbSentinelSrfBase |
           (static_cast<uint32_t>(static_cast<uint16_t>(tag) & 0xFFu) << 8u) |
           static_cast<uint32_t>(layer_idx & 0xFFu);
}

struct Qwen4PatchSite {
    Qwen4PatchTag tag       = Qwen4PatchTag::kNone;
    uint16_t      layer_idx = kQwen4DirectGlobalPatchLayer;
    uint32_t      offset_lo = kQwen4DirectInvalidOffset;
    uint32_t      offset_hi = kQwen4DirectInvalidOffset;
    int64_t       addend    = 0LL; // Preserves per-engine MME delta_a/b/c
    bool          is_srf    = false;
};

struct Qwen4PatchValues {
    static constexpr size_t kN      = static_cast<size_t>(Qwen4PatchTag::kCount);
    static constexpr size_t kLayers = kQwen4DirectNumLayers;

    std::array<uint64_t, kN> global_va{};
    std::array<uint32_t, kN> global_srf{};
    std::array<bool, kN>     has_global{};

    // Compact per-layer override tables for ping-pong GDN conv1d & per-layer KV cache slots.
    std::array<uint64_t, kLayers> gdn_conv_in{};
    std::array<uint64_t, kLayers> gdn_conv_out{};
    std::array<uint64_t, kLayers> qsa_k_cache{};
    std::array<uint64_t, kLayers> qsa_k_scale{};
    std::array<uint64_t, kLayers> qsa_v_cache{};
    std::array<uint64_t, kLayers> qsa_v_scale{};
    std::array<uint64_t, kLayers> qsa_idx_k_ring{};
    std::array<uint64_t, kLayers> qsa_idx_k_pool{};
    bool has_gdn_conv_in  = false;
    bool has_gdn_conv_out = false;
    bool has_qsa_kv       = false;
    bool has_qsa_idx_kv   = false;

    bool operator==(const Qwen4PatchValues&) const = default;

    void set_va(Qwen4PatchTag tag, uint64_t v) noexcept {
        const size_t idx = static_cast<size_t>(tag);
        if (idx < kN) {
            global_va[idx]  = v;
            has_global[idx] = true;
        }
    }
    void set_srf(Qwen4PatchTag tag, uint32_t v) noexcept {
        const size_t idx = static_cast<size_t>(tag);
        if (idx < kN) {
            global_srf[idx] = v;
            has_global[idx] = true;
        }
    }
    void set_gdn_conv(uint32_t layer, uint64_t in_va, uint64_t out_va) noexcept {
        if (layer < kLayers) {
            gdn_conv_in[layer]  = in_va;
            gdn_conv_out[layer] = out_va;
            has_gdn_conv_in     = true;
            has_gdn_conv_out    = true;
        }
    }
    void set_qsa_kv(uint32_t layer, uint64_t k_va, uint64_t ks_va, uint64_t v_va, uint64_t vs_va) noexcept {
        if (layer < kLayers) {
            qsa_k_cache[layer] = k_va;
            qsa_k_scale[layer] = ks_va;
            qsa_v_cache[layer] = v_va;
            qsa_v_scale[layer] = vs_va;
            has_qsa_kv         = true;
        }
    }
    void set_qsa_idx_kv(uint32_t layer, uint64_t ring_va, uint64_t pool_va) noexcept {
        if (layer < kLayers) {
            qsa_idx_k_ring[layer] = ring_va;
            qsa_idx_k_pool[layer] = pool_va;
            has_qsa_idx_kv        = true;
        }
    }

    bool resolve_va(Qwen4PatchTag tag, uint16_t layer_idx, uint64_t& out_va) const noexcept {
        if (layer_idx < kLayers) {
            switch (tag) {
                case Qwen4PatchTag::kGdnConvInAddr:
                    if (has_gdn_conv_in && gdn_conv_in[layer_idx] != 0ULL) {
                        out_va = gdn_conv_in[layer_idx];
                        return true;
                    }
                    return false;
                case Qwen4PatchTag::kGdnConvOutAddr:
                    if (has_gdn_conv_out && gdn_conv_out[layer_idx] != 0ULL) {
                        out_va = gdn_conv_out[layer_idx];
                        return true;
                    }
                    return false;
                case Qwen4PatchTag::kQsaKCacheAddr:
                    if (has_qsa_kv && qsa_k_cache[layer_idx] != 0ULL) {
                        out_va = qsa_k_cache[layer_idx];
                        return true;
                    }
                    return false;
                case Qwen4PatchTag::kQsaKScaleAddr:
                    if (has_qsa_kv && qsa_k_scale[layer_idx] != 0ULL) {
                        out_va = qsa_k_scale[layer_idx];
                        return true;
                    }
                    return false;
                case Qwen4PatchTag::kQsaVCacheAddr:
                    if (has_qsa_kv && qsa_v_cache[layer_idx] != 0ULL) {
                        out_va = qsa_v_cache[layer_idx];
                        return true;
                    }
                    return false;
                case Qwen4PatchTag::kQsaVScaleAddr:
                    if (has_qsa_kv && qsa_v_scale[layer_idx] != 0ULL) {
                        out_va = qsa_v_scale[layer_idx];
                        return true;
                    }
                    return false;
                case Qwen4PatchTag::kQsaIdxKRingAddr:
                    if (has_qsa_idx_kv && qsa_idx_k_ring[layer_idx] != 0ULL) {
                        out_va = qsa_idx_k_ring[layer_idx];
                        return true;
                    }
                    return false;
                case Qwen4PatchTag::kQsaIdxKPoolAddr:
                    if (has_qsa_idx_kv && qsa_idx_k_pool[layer_idx] != 0ULL) {
                        out_va = qsa_idx_k_pool[layer_idx];
                        return true;
                    }
                    return false;
                default:
                    break;
            }
        }
        const size_t idx = static_cast<size_t>(tag);
        if (idx < kN && has_global[idx]) {
            out_va = global_va[idx];
            return true;
        }
        return false;
    }

    bool resolve_srf(Qwen4PatchTag tag, uint32_t& out_srf) const noexcept {
        const size_t idx = static_cast<size_t>(tag);
        if (idx < kN && has_global[idx]) {
            out_srf = global_srf[idx];
            return true;
        }
        return false;
    }
};

struct Qwen4PatchTable {
    std::vector<Qwen4PatchSite> tpc_sites;
    std::vector<Qwen4PatchSite> mme_sites;

    size_t total_sites() const noexcept { return tpc_sites.size() + mme_sites.size(); }

    static bool apply_to_image(uint8_t* img,
                               size_t img_bytes,
                               const std::vector<Qwen4PatchSite>& sites,
                               const Qwen4PatchValues& vals,
                               size_t* patched_count = nullptr,
                               const Qwen4PatchValues* prev = nullptr) noexcept {
        size_t cnt = 0u;
        for (const Qwen4PatchSite& site : sites) {
            if (site.is_srf) {
                uint32_t w = 0u;
                if (!vals.resolve_srf(site.tag, w)) continue;
                if (prev != nullptr) {
                    uint32_t pw = 0u;
                    if (prev->resolve_srf(site.tag, pw) && pw == w) continue;
                }
                if (site.offset_lo == kQwen4DirectInvalidOffset ||
                    static_cast<size_t>(site.offset_lo) + 4u > img_bytes) {
                    return false;
                }
                std::memcpy(img + site.offset_lo, &w, sizeof(w));
                ++cnt;
            } else {
                uint64_t base_va = 0ULL;
                if (!vals.resolve_va(site.tag, site.layer_idx, base_va)) continue;
                if (prev != nullptr) {
                    uint64_t pva = 0ULL;
                    if (prev->resolve_va(site.tag, site.layer_idx, pva) && pva == base_va) continue;
                }
                if (site.offset_lo == kQwen4DirectInvalidOffset ||
                    site.offset_hi == kQwen4DirectInvalidOffset ||
                    static_cast<size_t>(site.offset_lo) + 4u > img_bytes ||
                    static_cast<size_t>(site.offset_hi) + 4u > img_bytes) {
                    return false;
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
               const Qwen4PatchValues& vals,
               size_t* patched_count = nullptr,
               const Qwen4PatchValues* prev = nullptr) const noexcept {
        size_t local_cnt = 0u;
        if (tpc_img != nullptr && !tpc_sites.empty()) {
            if (!apply_to_image(tpc_img, tpc_bytes, tpc_sites, vals, &local_cnt, prev)) return false;
        }
        if (mme_img != nullptr && !mme_sites.empty()) {
            if (!apply_to_image(mme_img, mme_bytes, mme_sites, vals, &local_cnt, prev)) return false;
        }
        if (patched_count != nullptr) *patched_count += local_cnt;
        if (local_cnt > 0u) {
            std::atomic_thread_fence(std::memory_order_release);
        }
        return true;
    }
};

namespace detail_ecb {

inline constexpr uint16_t kRegTpcSrf0   = static_cast<uint16_t>(::ge::kRegTpcNonTensorBase + 60u); // 0xBB20
inline constexpr uint16_t kRegTpcSrfEnd = static_cast<uint16_t>(kRegTpcSrf0 + 32u * 4u);           // 0xBBA0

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

inline bool match_va_sentinel(uint64_t observed,
                              Qwen4PatchTag& out_tag,
                              uint16_t& out_layer,
                              int64_t& out_addend) noexcept {
    // Quick prefix reject: sentinel upper 16 bits are 0x0000A4xx.
    if ((observed >> 41u) != (kQ4EcbSentinelVaBase >> 41u)) return false;
    // Round to nearest 256 MiB slot to recover (tag, layer) even with negative MME delta!
    const uint64_t rounded = (observed + 0x08000000ULL) & ~0x0FFFFFFFULL;
    if ((rounded & 0xFFFFFE0000000000ULL) != kQ4EcbSentinelVaBase) return false;
    const uint16_t raw_tag   = static_cast<uint16_t>((rounded >> 36u) & 0x1Fu);
    const uint16_t raw_layer = static_cast<uint16_t>((rounded >> 28u) & 0x3Fu);
    if (raw_tag == 0u || raw_tag >= static_cast<uint16_t>(Qwen4PatchTag::kCount)) return false;
    if (raw_layer >= kQwen4DirectNumLayers && raw_layer != kQwen4DirectGlobalPatchLayer) return false;
    const auto     tag  = static_cast<Qwen4PatchTag>(raw_tag);
    const uint64_t sent = make_q4_sentinel_va(tag, raw_layer);
    const int64_t  diff = static_cast<int64_t>(observed) - static_cast<int64_t>(sent);
    if (diff < -static_cast<int64_t>(kQ4EcbSentinelMaxDelta) ||
        diff > static_cast<int64_t>(kQ4EcbSentinelMaxDelta)) {
        return false;
    }
    out_tag    = tag;
    out_layer  = raw_layer;
    out_addend = diff;
    return true;
}

inline bool match_srf_sentinel(uint32_t observed,
                               Qwen4PatchTag& out_tag,
                               uint16_t& out_layer) noexcept {
    if ((observed & 0xFFFF0000u) != kQ4EcbSentinelSrfBase) return false;
    const uint16_t raw_tag   = static_cast<uint16_t>((observed >> 8u) & 0xFFu);
    const uint16_t raw_layer = static_cast<uint16_t>(observed & 0xFFu);
    if (raw_tag == 0u || raw_tag >= static_cast<uint16_t>(Qwen4PatchTag::kCount)) return false;
    if (raw_layer >= kQwen4DirectNumLayers && raw_layer != kQwen4DirectGlobalPatchLayer) return false;
    out_tag   = static_cast<Qwen4PatchTag>(raw_tag);
    out_layer = raw_layer;
    return true;
}

inline bool scan_qman_payload_block(const uint8_t* img,
                                    size_t img_size,
                                    uint32_t base_off,
                                    uint32_t payload_bytes,
                                    bool is_mme,
                                    std::vector<Qwen4PatchSite>& out_sites,
                                    std::string* err = nullptr) {
    if (static_cast<size_t>(base_off) + static_cast<size_t>(payload_bytes) > img_size) {
        if (err != nullptr) *err = "QMAN payload block extends beyond ECB image";
        return false;
    }
    uint16_t pending_lo_reg = 0u;
    uint32_t pending_lo_off = kQwen4DirectInvalidOffset;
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
            if (!is_mme && is_tpc_srf_reg(reg)) {
                Qwen4PatchTag tag = Qwen4PatchTag::kNone;
                uint16_t layer    = kQwen4DirectGlobalPatchLayer;
                if (match_srf_sentinel(w0, tag, layer)) {
                    out_sites.push_back(
                        Qwen4PatchSite{tag, layer, abs_pos, kQwen4DirectInvalidOffset, 0LL, true});
                }
            } else if ((!is_mme && is_tpc_tensor_lo_reg(reg)) || (is_mme && is_mme_base_lo_reg(reg))) {
                pending_lo_reg = reg;
                pending_lo_off = abs_pos;
                pending_lo_val = w0;
            } else if (pending_lo_off != kQwen4DirectInvalidOffset &&
                       reg == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                const uint64_t va = static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(w0) << 32u);
                Qwen4PatchTag tag = Qwen4PatchTag::kNone;
                uint16_t layer    = kQwen4DirectGlobalPatchLayer;
                int64_t addend    = 0LL;
                if (match_va_sentinel(va, tag, layer, addend)) {
                    out_sites.push_back(Qwen4PatchSite{tag, layer, pending_lo_off, abs_pos, addend, false});
                }
                pending_lo_off = kQwen4DirectInvalidOffset;
            } else {
                pending_lo_off = kQwen4DirectInvalidOffset;
            }
            pos += 8u;
        } else if (opcode == ::ge::kQmanWregBulk) {
            const uint32_t size64    = w0 & 0xFFFFu;
            const uint16_t start_reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            const uint32_t pkt_bytes = 8u + size64 * 8u;
            if (pos + pkt_bytes > payload_bytes) {
                if (err != nullptr) *err = "WREG_BULK packet overflows QMAN payload block";
                return false;
            }
            const uint32_t data_abs = abs_pos + 8u;
            const uint32_t num_dw   = size64 * 2u;

            if (pending_lo_off != kQwen4DirectInvalidOffset && num_dw >= 1u &&
                start_reg == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                uint32_t hi = 0u;
                std::memcpy(&hi, img + data_abs, 4u);
                const uint64_t va = static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(hi) << 32u);
                Qwen4PatchTag tag = Qwen4PatchTag::kNone;
                uint16_t layer    = kQwen4DirectGlobalPatchLayer;
                int64_t addend    = 0LL;
                if (match_va_sentinel(va, tag, layer, addend)) {
                    out_sites.push_back(Qwen4PatchSite{tag, layer, pending_lo_off, data_abs, addend, false});
                }
            }
            pending_lo_off = kQwen4DirectInvalidOffset;

            for (uint32_t d = 0u; d < num_dw; ++d) {
                const uint16_t reg = static_cast<uint16_t>(start_reg + d * 4u);
                const uint32_t off = data_abs + d * 4u;
                if (!is_mme && is_tpc_srf_reg(reg)) {
                    uint32_t sval = 0u;
                    std::memcpy(&sval, img + off, 4u);
                    Qwen4PatchTag tag = Qwen4PatchTag::kNone;
                    uint16_t layer    = kQwen4DirectGlobalPatchLayer;
                    if (match_srf_sentinel(sval, tag, layer)) {
                        out_sites.push_back(
                            Qwen4PatchSite{tag, layer, off, kQwen4DirectInvalidOffset, 0LL, true});
                    }
                } else if (d + 1u < num_dw &&
                           ((!is_mme && is_tpc_tensor_lo_reg(reg)) || (is_mme && is_mme_base_lo_reg(reg)))) {
                    uint32_t lo = 0u;
                    uint32_t hi = 0u;
                    std::memcpy(&lo, img + off, 4u);
                    std::memcpy(&hi, img + off + 4u, 4u);
                    const uint64_t va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
                    Qwen4PatchTag tag = Qwen4PatchTag::kNone;
                    uint16_t layer    = kQwen4DirectGlobalPatchLayer;
                    int64_t addend    = 0LL;
                    if (match_va_sentinel(va, tag, layer, addend)) {
                        out_sites.push_back(Qwen4PatchSite{tag, layer, off, off + 4u, addend, false});
                    }
                }
            }
            pos += pkt_bytes;
        } else if (opcode == ::ge::kQmanMsgLong) {
            pending_lo_off = kQwen4DirectInvalidOffset;
            if (pos + 16u > payload_bytes) break;
            pos += 16u;
        } else if (opcode == ::ge::kQmanMsgShort || opcode == ::ge::kQmanFence || opcode == ::ge::kQmanNop) {
            pending_lo_off = kQwen4DirectInvalidOffset;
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
                                       std::vector<Qwen4PatchSite>& out_sites,
                                       std::string* err = nullptr) {
    out_sites.clear();
    if (img.empty()) return true;
    const uint32_t stat_base = static_cast<uint32_t>(stat_chunks) * ::ge::kEcbChunkBytes;
    if (stat_base >= img.size()) {
        if (err != nullptr) *err = "Static ECB base exceeds image size";
        return false;
    }

    // Fast deduplication of identical (addr_offset, size) QMAN blocks across engines.
    std::unordered_map<uint64_t, bool> seen_spans;
    const uint32_t n_lists = std::max(1u, num_engines);
    (void)single_static;

    for (uint32_t e = 0u; e < n_lists; ++e) {
        const uint32_t list_off = stat_base + e * static_cast<uint32_t>(eng_off_chunks) * ::ge::kEcbChunkBytes;
        if (list_off + sizeof(::ge::EngCmdListSize) > img.size()) continue;

        ::ge::EngCmdListSize hdr{};
        std::memcpy(&hdr, img.data() + list_off, sizeof(hdr));
        if (hdr.cmd_type != ::ge::kEcbListSize || hdr.list_size < 4u ||
            static_cast<size_t>(list_off) + hdr.list_size > img.size()) {
            if (err != nullptr) *err = "Malformed EngCmdListSize header in Static ECB";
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
                const uint64_t span_key = (static_cast<uint64_t>(sd.addr_offset) << 16u) |
                                          static_cast<uint64_t>(sd.size);
                if (sd.size >= 8u && seen_spans.emplace(span_key, true).second) {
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

// Standalone header-only Gaudi 2 Static+Dynamic ECB builder for offline CPU tests.
inline bool build_synthetic_chain_ecb(const std::vector<::ge::ChainOpSpec>& ops,
                                      ::ge::CompiledChainImages& out,
                                      std::string* err = nullptr) {
    out = ::ge::CompiledChainImages{};
    std::vector<uint8_t> tpc_payload;
    std::vector<uint8_t> mme_payload;
    struct SynthEcbItem {
        uint32_t off     = 0u;
        uint32_t sz      = 0u;
        bool     is_op9  = false;
        uint32_t ctrl_ca = 0u;
    };
    std::vector<SynthEcbItem> tpc_descs;
    std::vector<SynthEcbItem> mme_descs;
    tpc_payload.reserve(ops.size() * 1024u);
    mme_payload.reserve(ops.size() * 768u);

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
                if (err != nullptr) *err = "Synthetic TPC descriptor exceeds 8191 B";
                return false;
            }
            tpc_descs.push_back(SynthEcbItem{start, sz, false, 0u});
        } else if (op.engine_group == ::ge::kScalGroupMme && op.kind == ::ge::ChainOpKind::kWaveMmeOp9) {
            ++out.mme_op_count;
            ++out.wave_op9_count;
            if (op.wave_op9 == nullptr) {
                if (err != nullptr) *err = "Synthetic kWaveMmeOp9 missing wave_op9 spec";
                return false;
            }
            const uint32_t tpc_wait = op.wait_sob_mask & 0xFFFFu;
            uint32_t tpc_bits = 0u;
            uint32_t tmp_m = tpc_wait;
            while (tmp_m != 0u) {
                tpc_bits += (tmp_m & 1u);
                tmp_m >>= 1u;
            }
            if (tpc_bits > 1u) {
                if (err != nullptr) *err = "Synthetic kWaveMmeOp9 exceeds 1 pending TPC SOB slot";
                return false;
            }
            if (op.wave_op9->patch_ctrl_sob) {
                if (!op.wave_op9->patch_ctrl_sob(0u, 100u, 1u, tpc_bits != 0u)) {
                    if (err != nullptr) *err = "Synthetic kWaveMmeOp9 patch_ctrl_sob failed";
                    return false;
                }
            }
            const uint32_t ctrl_ca = op.wave_op9->ctrl_core_addr
                                         ? op.wave_op9->ctrl_core_addr
                                         : op.wave_op9->eng_ctrl_core_addrs[0];
            mme_descs.push_back(SynthEcbItem{0u, 0u, true, ctrl_ca});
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
            mme_descs.push_back(SynthEcbItem{start, sz, false, 0u});
        }
    }

    auto assemble = [](const std::vector<uint8_t>& payload,
                       const std::vector<SynthEcbItem>& descs,
                       std::vector<uint8_t>& img,
                       uint16_t& stat_chunks) {
        if (descs.empty()) return;
        stat_chunks = 1u;
        uint32_t raw_stat_bytes = 4u;
        for (const auto& it : descs) {
            raw_stat_bytes += it.is_op9 ? 8u : static_cast<uint32_t>(sizeof(::ge::EngCmdStaticDescV2));
        }
        const uint32_t stat_bytes     = static_cast<uint32_t>(q4_align_up(raw_stat_bytes, ::ge::kEcbChunkBytes));
        const uint32_t payload_base   = ::ge::kEcbChunkBytes + stat_bytes;
        const uint32_t total_bytes    = static_cast<uint32_t>(
            q4_align_up(payload_base + static_cast<uint32_t>(payload.size()), ::ge::kEcbChunkBytes));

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
        for (const auto& it : descs) {
            if (it.is_op9) {
                const uint32_t dw[2] = {static_cast<uint32_t>(::ge::kEcbCmdBanzMoeExec), it.ctrl_ca};
                std::memcpy(img.data() + cur, dw, sizeof(dw));
                cur += 8u;
            } else {
                ::ge::EngCmdStaticDescV2 sd{};
                sd.cmd_type    = ::ge::kEcbStaticDescV2;
                sd.cpu_index   = ::ge::kCpuIndexAll;
                sd.size        = static_cast<uint16_t>(it.sz);
                sd.addr_index  = 0u;
                sd.addr_offset = payload_base + it.off;
                std::memcpy(img.data() + cur, &sd, sizeof(sd));
                cur += sizeof(sd);
            }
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

// Persistent Host-ECB chain image living in PCIe-mapped host RAM (`host_shared`).
struct PatchedHostEcbChain {
    uint8_t*            tpc_host_ptr  = nullptr;
    uint8_t*            mme_host_ptr  = nullptr;
    ::ge::PreparedChain prepared{};
    Qwen4PatchTable     patches{};
    uint32_t            op_count      = 0u;
    uint32_t            tpc_op_count  = 0u;
    uint32_t            mme_op_count  = 0u;
    uint32_t            wave_op9_count = 0u;
    uint32_t            barrier_count = 0u;
    uint32_t            verify_op_count        = 0u;
    uint32_t            accept_commit_op_count = 0u;
    uint32_t            draft_op_count         = 0u;
    bool                fused_spec             = false;
    bool                valid         = false;
    Qwen4PatchValues    last_applied{};
    bool                has_last_applied = false;

    size_t tpc_bytes() const noexcept { return prepared.tpc_image_bytes; }
    size_t mme_bytes() const noexcept { return prepared.mme_image_bytes; }

    bool patch(const Qwen4PatchValues& vals, size_t* patched_count = nullptr) noexcept {
        if (!valid) return false;
        if (has_last_applied && last_applied == vals) return true;
        const Qwen4PatchValues* prev = has_last_applied ? &last_applied : nullptr;
        if (!patches.apply(tpc_host_ptr, tpc_bytes(), mme_host_ptr, mme_bytes(), vals, patched_count, prev)) {
            return false;
        }
        last_applied     = vals;
        has_last_applied = true;
        return true;
    }
};

struct HostEcbSlice {
    uint8_t* host_ptr  = nullptr;
    uint64_t dev_va    = 0ULL;
    uint32_t core_addr = 0u;
    uint32_t bytes     = 0u;
    bool     valid() const noexcept { return host_ptr != nullptr && dev_va != 0ULL && bytes > 0u; }
};

class HostEcbArena {
public:
    HostEcbArena() = default;
    ~HostEcbArena() { reset(); }

    HostEcbArena(const HostEcbArena&)            = delete;
    HostEcbArena& operator=(const HostEcbArena&) = delete;

    bool init_cpu(size_t initial_bytes,
                  uint64_t synth_dev_va = 0x00007F0000000000ULL,
                  uint32_t synth_core_addr = 0x41000000u,
                  size_t max_bytes = 512u * 1024u * 1024u) {
        reset();
        use_scal_        = false;
        slab_bytes_      = std::max<size_t>(4u * 1024u * 1024u,
                                            static_cast<size_t>(q4_align_up(initial_bytes, 4096ULL)));
        max_bytes_       = std::max<size_t>(slab_bytes_, max_bytes);
        next_synth_dev_  = synth_dev_va;
        next_synth_core_ = synth_core_addr;
        return add_slab(slab_bytes_, nullptr);
    }

    bool init_scal(void* scal_handle, size_t initial_bytes, std::string* err = nullptr,
                   size_t max_bytes = 512u * 1024u * 1024u) {
        reset();
#if defined(__linux__)
        if (scal_handle == nullptr) {
            if (err != nullptr) *err = "HostEcbArena::init_scal called with null scal_handle";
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
            if (err != nullptr) *err = "HostEcbArena: libscal.so not loaded";
            return false;
        }
        auto fn_pool  = reinterpret_cast<GetPoolFn>(::dlsym(dl, "scal_get_pool_handle_by_name"));
        auto fn_alloc = reinterpret_cast<AllocBufFn>(::dlsym(dl, "scal_allocate_buffer"));
        auto fn_free  = reinterpret_cast<FreeBufFn>(::dlsym(dl, "scal_free_buffer"));
        auto fn_info  = reinterpret_cast<BufInfoFn>(::dlsym(dl, "scal_buffer_get_info"));
        if (!fn_pool || !fn_alloc || !fn_free || !fn_info) {
            if (err != nullptr) *err = "HostEcbArena: missing SCAL pool/buffer symbols";
            return false;
        }
        void* pool = nullptr;
        if (fn_pool(scal_handle, "host_shared", &pool) != 0 || pool == nullptr) {
            if (err != nullptr) *err = "HostEcbArena: host_shared pool lookup failed";
            return false;
        }
        use_scal_      = true;
        scal_pool_     = pool;
        scal_alloc_fn_ = reinterpret_cast<void*>(fn_alloc);
        scal_free_fn_  = reinterpret_cast<void*>(fn_free);
        scal_info_fn_  = reinterpret_cast<void*>(fn_info);
        slab_bytes_    = std::max<size_t>(4u * 1024u * 1024u,
                                          static_cast<size_t>(q4_align_up(initial_bytes, 4096ULL)));
        max_bytes_     = std::max<size_t>(slab_bytes_, max_bytes);
        return add_slab(slab_bytes_, err);
#else
        (void)scal_handle;
        (void)initial_bytes;
        (void)max_bytes;
        if (err != nullptr) *err = "HostEcbArena::init_scal is Linux-only";
        return false;
#endif
    }

    HostEcbSlice alloc(size_t bytes) noexcept {
        if (bytes == 0u || slabs_.empty()) return {};
        const size_t aligned = static_cast<size_t>(q4_align_up(bytes, ::ge::kEcbChunkBytes));
        for (auto& sl : slabs_) {
            if (sl.cursor + aligned <= sl.cap) {
                HostEcbSlice s{};
                s.host_ptr  = sl.host_base + sl.cursor;
                s.dev_va    = sl.dev_base + sl.cursor;
                s.core_addr = sl.core_base + static_cast<uint32_t>(sl.cursor);
                s.bytes     = static_cast<uint32_t>(aligned);
                sl.cursor += aligned;
                total_used_ += aligned;
                return s;
            }
        }
        const size_t next_sz = std::max<size_t>(slab_bytes_, static_cast<size_t>(q4_align_up(aligned, 4096ULL)));
        if (!add_slab(next_sz, nullptr)) return {};
        Slab& cur = slabs_.back();
        if (cur.cursor + aligned > cur.cap) return {};
        HostEcbSlice s{};
        s.host_ptr  = cur.host_base + cur.cursor;
        s.dev_va    = cur.dev_base + cur.cursor;
        s.core_addr = cur.core_base + static_cast<uint32_t>(cur.cursor);
        s.bytes     = static_cast<uint32_t>(aligned);
        cur.cursor += aligned;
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
        const size_t sz = static_cast<size_t>(q4_align_up(bytes, 4096ULL));
        if (sz == 0u || total_cap_ + sz > max_bytes_) {
            if (err != nullptr) *err = "HostEcbArena: max capacity exceeded";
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
                if (err != nullptr) *err = "HostEcbArena: host_shared slab allocation failed";
                return false;
            }
            ScalBufInfo info{};
            if (fn_info(buf, &info) != 0 || info.host_address == nullptr || info.device_address == 0ULL) {
                fn_free(buf);
                if (err != nullptr) *err = "HostEcbArena: scal_buffer_get_info failed";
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
// 5. Runtime Bindings: Kernels, Weights, MME Templates & Step Request/Stats
// ============================================================================

struct Qwen4KernelEntry {
    uint64_t hbm_va    = 0ULL;
    uint64_t code_hash = 0ULL;
    bool     small_vlm = false;
    bool     valid() const noexcept { return hbm_va != 0ULL; }
};

struct Qwen4KernelBank {
    Qwen4KernelEntry embedding_lookup;
    Qwen4KernelEntry hc_ops;
    Qwen4KernelEntry mega_post_f8;
    Qwen4KernelEntry gdn_mega_24tpc;
    Qwen4KernelEntry megafused_norm_rope_f8;
    Qwen4KernelEntry kv_quant_idx;
    Qwen4KernelEntry splitkv_int4;
    Qwen4KernelEntry sigmoid_mul;
    Qwen4KernelEntry ple_gate;
    Qwen4KernelEntry ple_conv1d_d3;
    Qwen4KernelEntry router_topk_fast;
    Qwen4KernelEntry slim_swiglu_f8;
    Qwen4KernelEntry swiglu_bf16;        // BF16 SwiGLU (`banz_swiglu_bf16.o`) for BF16 sh_down MME
    Qwen4KernelEntry prmoe_gu_swiglu_fp8;
    Qwen4KernelEntry prmoe_f8mac_fast;
    // Optional fast-path kernels
    Qwen4KernelEntry hc_pre_mix_t1_fp8;
    Qwen4KernelEntry hc_pre_mix_t8, paired_down, dedup_t8;
    Qwen4KernelEntry hc_post_norm, moe_epilogue, hc_act, hc_mean;
    Qwen4KernelEntry qsa_sparse_idx;
    // Opt-in Phase 3 TPC kernels
    Qwen4KernelEntry prmoe_gu_grp_c2;   // banz_prmoe_f8mac_gu_swiglu_grp_c2_fp8.o (MAX_GRP=4, flags=0x1820, grid {24,1,1})
    Qwen4KernelEntry prmoe_gu_grp2_c2;  // banz_prmoe_f8mac_gu_swiglu_grp2_c2_fp8.o (MAX_GRP=2, flags=0x1820, grid {24,1,1})
    Qwen4KernelEntry prmoe_dn_grp_c2;   // banz_prmoe_f8mac_grp_c2.o (SLM-sorted grouped down R<=256, flags=0x320, grid {8,3,1})
    Qwen4KernelEntry gdn_tile4_cow;     // banz_gdn_tile4_cow.o (Tile4 GDN with CoW + SPLIT_HV)
    // Opt-in 1-SCAL-doorbell fused verify+accept+commit+5L-DF2 kernels
    Qwen4KernelEntry spec_accept_i32;   // banz_qwen4_spec_accept_i32.o (1-TPC greedy accept + CoW + DF2 meta)
    Qwen4KernelEntry ple_commit_bf16;   // banz_qwen4_ple_commit_bf16.o (device-acc PLE 9-row state commit)
    // Q1 Dense-FP8 + Q2 Op-Diet (Rows 1-5) + Q3 MoE kernels
    Qwen4KernelEntry moe_mme_ops;         // banz_moe_mme_ops_bf16.o (Mode 2 dense FP8 post-scale)
    Qwen4KernelEntry hc_silu_f8;          // banz_qwen4_hc_silu_f8_bf16.o (w_down scale + silu + FP8 quant)
    Qwen4KernelEntry hc_gmean_f8sc;       // banz_qwen4_hc_gmean_f8sc_bf16.o (w_up scale + gmean + optional tap)
    Qwen4KernelEntry swiglu_f8quant_full; // banz_swiglu_f8quant_bf16.o (supports width > 4096, e.g. h_norm=8192)
    Qwen4KernelEntry embed_rep4_norm;     // banz_qwen4_embed_rep4_norm_bf16.o (Row 1, -2 ops)
    Qwen4KernelEntry qsa_prep_kv;         // banz_qwen4_qsa_prep_kv_bf16.o (Row 2a, -30 ops)
    Qwen4KernelEntry splitkv_int4_gated;  // banz_qwen4_splitkv_int4_gated_bf16.o (Row 2b, -10 ops)
    Qwen4KernelEntry moe_prep;            // banz_qwen4_moe_prep_bf16.o (Row 3, -80 / -40 ops)
    Qwen4KernelEntry ple_fuse;            // banz_qwen4_ple_fuse_bf16.o (Row 5b+5c, -2 ops)
    Qwen4KernelEntry reg2_t8;             // banz_prmoe_f8mac_reg2_t8.o (Q3 0-ULP register-only 2-token reuse down)
    // Wave-2A TPC kernels
    Qwen4KernelEntry hc_mean_tap;         // banz_qwen4_hc_mean_tap_bf16.o (fused hc_mean + tap dual-store, -5 ops)
    Qwen4KernelEntry gdn_tile4_cow_w2;    // banz_qwen4_gdn_tile4_cow_w2.o (hoisted tile_k/tile_q K<=8 GDN)
    Qwen4KernelEntry hc_pre_fused;        // qwen4_hc_pre_fused_bf16.o (mode=1 GDN norm+sig for SPLIT_V2)
    // Wave-4 Half-Tile Deduped MoE TPC kernels
    Qwen4KernelEntry prmoe_gu_htdedup;    // banz_qwen4_prmoe_gu_htdedup_f32.o (1 MiB half-tile deduped GU)
    Qwen4KernelEntry prmoe_dn_htdedup;    // banz_qwen4_prmoe_dn_htdedup_bf16.o (256 KiB paired 512-col deduped Down + VLM quant)

    bool core_complete(bool has_head_norm = false) const noexcept {
        return embedding_lookup.valid() && hc_ops.valid() && mega_post_f8.valid() &&
               gdn_mega_24tpc.valid() && (has_head_norm || megafused_norm_rope_f8.valid()) && kv_quant_idx.valid() &&
               splitkv_int4.valid() && sigmoid_mul.valid() && ple_gate.valid() &&
               ple_conv1d_d3.valid() && router_topk_fast.valid() && slim_swiglu_f8.valid() &&
               prmoe_gu_swiglu_fp8.valid() && prmoe_f8mac_fast.valid();
    }
};

struct Qwen4MmeBank {
    // HyperConnection BF16 MME templates
    ::ge::MmeDescriptorTemplate hc_w_down{};     // [R, 8192] x [8192, 256]
    ::ge::MmeDescriptorTemplate hc_w_up{};       // [R, 256]  x [256, 8192]
    ::ge::MmeDescriptorTemplate hc_w_inj{};      // [R, 8192] x [8192, 4]

    // Layer-1 PLE BF16 MME templates
    ::ge::MmeDescriptorTemplate ple_key{};       // [R, 2048] x [2048, 8192]
    ::ge::MmeDescriptorTemplate ple_val{};       // [R, 2048] x [2048, 2048]

    // Recurrent GDN MME templates
    ::ge::MmeDescriptorTemplate gdn_qkvz{};      // [R, 2048] x [2048, 12288]
    ::ge::MmeDescriptorTemplate gdn_ab{};        // [R, 2048] x [2048, 64]
    ::ge::MmeDescriptorTemplate gdn_out{};       // [R, 4096] x [4096, 2048]

    // Sparse GQA (QSA) MME templates (strictly BF16)
    ::ge::MmeDescriptorTemplate qsa_q{};         // [R, 2048] x [2048, 8192]
    ::ge::MmeDescriptorTemplate qsa_kv{};        // [R, 2048] x [2048, 512]
    ::ge::MmeDescriptorTemplate qsa_o{};         // [R, 4096] x [4096, 2048]
    ::ge::MmeDescriptorTemplate qsa_qkv_fused{}; // Optional [R, 2048] x [2048, 9216]
    ::ge::MmeDescriptorTemplate qsa_idx_qk{};    // Optional [R, 2048] x [2048, 640]

    // MoE Router + Shared Expert MME templates
    ::ge::MmeDescriptorTemplate router{};        // [R, 2048] x [2048, 256]
    ::ge::MmeDescriptorTemplate sh_gate_up{};    // [R, 2048] x [2048, 1024]
    ::ge::MmeDescriptorTemplate sh_down{};       // [R, 512]  x [512, 2048]

    ::ge::MmeDescriptorTemplate gdn_qkvz_ab{}, router_shared{}, hc_down_inj{}, tap_projection{};
    ::ge::MmeDescriptorTemplate ple_kv{}; // Row 5a joined BF16 PLE K+V [R, 2048] x [2048, 10240]

    // Q1 All-FP8 Dense MME templates (`FP8_143` inputs -> BF16 outputs + per-N-block-128 post-scale)
    ::ge::MmeDescriptorTemplate hc_w_down_f8{};   // [R, 8192] x [8192, 256]
    ::ge::MmeDescriptorTemplate hc_w_up_f8{};     // [R, 256]  x [256, 8192]
    ::ge::MmeDescriptorTemplate ple_key_f8{};     // [R, 2048] x [2048, 8192]
    ::ge::MmeDescriptorTemplate ple_val_f8{};     // [R, 2048] x [2048, 2048]
    ::ge::MmeDescriptorTemplate ple_kv_f8{};      // [R, 2048] x [2048, 10240]
    ::ge::MmeDescriptorTemplate gdn_qkvz_f8{};    // [R, 2048] x [2048, 12288]
    ::ge::MmeDescriptorTemplate gdn_out_f8{};     // [R, 4096] x [4096, 2048]
    ::ge::MmeDescriptorTemplate qsa_q_f8{};       // [R, 2048] x [2048, 8192]
    ::ge::MmeDescriptorTemplate qsa_kv_f8{};      // [R, 2048] x [2048, 512]
    ::ge::MmeDescriptorTemplate qsa_qkv_f8{};     // [R, 2048] x [2048, 9216]
    ::ge::MmeDescriptorTemplate qsa_o_f8{};       // [R, 4096] x [4096, 2048]
    ::ge::MmeDescriptorTemplate sh_gate_up_f8{};  // [R, 2048] x [2048, 1024]
    ::ge::MmeDescriptorTemplate sh_down_f8{};     // [R, 512]  x [512, 2048]

    // Final LM Head MME templates
    ::ge::MmeDescriptorTemplate lm_head{};       // BF16    [R, 2048] x [2048, 248320]
    ::ge::MmeDescriptorTemplate lm_head_f8{};    // Optional FP8_143 [R, 2048] x [2048, 248320]

    static bool tmpl_ready(const ::ge::MmeDescriptorTemplate& t) noexcept {
        return t.key.m > 0u && t.key.k > 0u && t.key.n > 0u &&
               (!t.descs.empty() || t.dwords[0] != 0u || t.dwords[10] != 0u);
    }

    bool dense_fp8_ready() const noexcept {
        const bool ple_ok = tmpl_ready(ple_kv_f8) || (tmpl_ready(ple_key_f8) && tmpl_ready(ple_val_f8));
        const bool qsa_ok = tmpl_ready(qsa_qkv_f8) || (tmpl_ready(qsa_q_f8) && tmpl_ready(qsa_kv_f8));
        return tmpl_ready(hc_w_down_f8) && tmpl_ready(hc_w_up_f8) && ple_ok &&
               tmpl_ready(gdn_qkvz_f8) && tmpl_ready(gdn_out_f8) &&
               qsa_ok && tmpl_ready(qsa_o_f8) &&
               tmpl_ready(sh_gate_up_f8) && tmpl_ready(sh_down_f8);
    }

    bool core_ready(bool dense_fp8 = false) const noexcept {
        const bool lm_ok = tmpl_ready(lm_head) || (dense_fp8 && tmpl_ready(lm_head_f8));
        const bool bf16_always = tmpl_ready(hc_w_inj) && tmpl_ready(gdn_ab) &&
                                 tmpl_ready(router) && lm_ok;
        if (dense_fp8) return bf16_always && dense_fp8_ready();
        return bf16_always && tmpl_ready(lm_head) &&
               tmpl_ready(hc_w_down) && tmpl_ready(hc_w_up) &&
               tmpl_ready(ple_key) && tmpl_ready(ple_val) &&
               tmpl_ready(gdn_qkvz) && tmpl_ready(gdn_out) &&
               tmpl_ready(qsa_q) && tmpl_ready(qsa_kv) && tmpl_ready(qsa_o) &&
               tmpl_ready(sh_gate_up) && tmpl_ready(sh_down);
    }
};

struct Qwen4HcWeights {
    uint64_t hc_norm       = 0ULL; // BF16 [8192]
    uint64_t w_down        = 0ULL; // BF16 [256, 8192]
    uint64_t w_up          = 0ULL; // BF16 [8192, 256]
    uint64_t w_inj         = 0ULL; // BF16 [4, 8192]
    // Optional R=1 24-TPC FP8 pre-mix weights
    uint64_t w_down_f8     = 0ULL; // U8   [256, 8192]
    uint64_t w_down_f8_sc  = 0ULL; // FP32 [2, 1]
    uint64_t w_up_f8_i4    = 0ULL; // U8   [256, 256, 32]
    uint64_t w_up_f8_sc    = 0ULL; // FP32 [64, 1]
    uint64_t w_inj_kfast   = 0ULL; // BF16 [8192, 4]

    uint64_t w_up_t = 0;
    // Q1 Dense-FP8 1D per-N-block-128 / per-channel F32 scale VAs
    uint64_t w_down_sc = 0ULL;
    uint64_t w_up_sc   = 0ULL;

    bool valid(bool need_inj = true) const noexcept {
        return hc_norm != 0ULL && w_down != 0ULL && w_up != 0ULL && (!need_inj || w_inj != 0ULL);
    }
    bool has_t1_fp8(bool need_inj = true) const noexcept {
        return w_down_f8 != 0ULL && w_down_f8_sc != 0ULL &&
               w_up_f8_i4 != 0ULL && w_up_f8_sc != 0ULL &&
               (!need_inj || w_inj_kfast != 0ULL);
    }
};

struct Qwen4PleWeights {
    uint64_t key_proj   = 0ULL; // BF16 or FP8 [8192, 2048]
    uint64_t value_proj = 0ULL; // BF16 or FP8 [2048, 2048]
    uint64_t kv_fused   = 0ULL; // Optional contiguous [10240, 2048] (Row 5a / Q1)
    uint64_t key_sc     = 0ULL; // Q1 Dense-FP8 F32 scale
    uint64_t val_sc     = 0ULL; // Q1 Dense-FP8 F32 scale
    uint64_t kv_sc      = 0ULL; // Q1 Dense-FP8 fused F32 scale
    uint64_t norm_key   = 0ULL; // BF16 [8192]
    uint64_t norm_query = 0ULL; // BF16 [8192]
    uint64_t norm_conv  = 0ULL; // BF16 [8192]
    uint64_t conv_t     = 0ULL; // BF16 [8192, 4]

    bool valid() const noexcept {
        return key_proj != 0ULL && value_proj != 0ULL && norm_key != 0ULL &&
               norm_query != 0ULL && norm_conv != 0ULL && conv_t != 0ULL;
    }
};

struct Qwen4LayerWeights {
    uint64_t conv_cow_va = 0;
    Qwen4HcWeights attn_hc{};
    Qwen4HcWeights mlp_hc{};
    bool           is_qsa = false;

    // Recurrent GDN weights + persistent per-layer state bases (30 layers)
    uint64_t gdn_qkvz_ab_va       = 0ULL;
    uint64_t gdn_qkvz_va          = 0ULL; // BF16 [12288, 2048]
    uint64_t gdn_ab_va            = 0ULL; // BF16 [64, 2048]
    uint64_t gdn_conv_w_va        = 0ULL; // BF16 [8192, 4]
    uint64_t gdn_a_log_va         = 0ULL; // FP32 [32]
    uint64_t gdn_dt_bias_va       = 0ULL; // FP32 [32]
    uint64_t gdn_norm_va          = 0ULL; // BF16 [128] (plain weight, w_off = 0.0f)
    uint64_t gdn_out_va           = 0ULL; // BF16 [2048, 4096]
    uint64_t gdn_conv_state_a_va  = 0ULL; // BF16 [8192, 3, max_batch] ping-pong bank A
    uint64_t gdn_conv_state_b_va  = 0ULL; // BF16 [8192, 3, max_batch] ping-pong bank B (may alias A)
    uint64_t gdn_ssm_state_va     = 0ULL; // FP32 [128, 128, 32, max_slots]

    // Sparse GQA (QSA) weights + persistent INT4 KV cache bases (10 layers)
    uint64_t qsa_q_va             = 0ULL; // BF16 [8192, 2048]
    uint64_t qsa_k_va             = 0ULL; // BF16 [512, 2048]
    uint64_t qsa_v_va             = 0ULL; // BF16 [512, 2048]
    uint64_t qsa_qkv_fused_va     = 0ULL; // Optional BF16 [9216, 2048]
    uint64_t qsa_q_norm_va        = 0ULL; // BF16 [256] (+1 Gemma)
    uint64_t qsa_k_norm_va        = 0ULL; // BF16 [256] (+1 Gemma)
    uint64_t qsa_o_va             = 0ULL; // BF16 [2048, 4096]
    uint64_t qsa_k_int4_va        = 0ULL; // U8   [256, max_seq * max_batch]
    uint64_t qsa_k_scale_va       = 0ULL; // FP32 [2, max_seq * max_batch]
    uint64_t qsa_v_int4_va        = 0ULL; // U8   [256, max_seq * max_batch]
    uint64_t qsa_v_scale_va       = 0ULL; // FP32 [2, max_seq * max_batch]
    // Optional on-device QSA sparse indexer weights + pools
    uint64_t qsa_idx_qk_proj_va   = 0ULL; // BF16 [640, 2048]
    uint64_t qsa_idx_q_ln_va      = 0ULL; // BF16 [128]
    uint64_t qsa_idx_k_ln_va      = 0ULL; // BF16 [128]
    uint64_t qsa_idx_k_ring_va    = 0ULL; // BF16 [128, 4, max_batch]
    uint64_t qsa_idx_k_pool_va    = 0ULL; // BF16 [128, max_pools, max_batch]

    // MoE FFN weights (all 40 layers)
    uint64_t router_w_va          = 0ULL; // BF16 [256, 2048]
    uint64_t sh_gate_up_va        = 0ULL; // BF16 [1024, 2048]
    uint64_t sh_down_va           = 0ULL; // BF16 [2048, 512]
    uint64_t sh_expert_gate_va    = 0ULL; // BF16 [2048, 1]
    uint64_t w_gate_up_f8_va      = 0ULL; // U8   [1024, 2048, 256] native FP8_143
    uint64_t s_gate_up_f32_va     = 0ULL; // FP32 [8, 16, 256]
    uint64_t w_down_f8_va         = 0ULL; // U8   [2048, 512, 256]  native FP8_143
    uint64_t s_down_f32_va        = 0ULL; // FP32 [16, 4, 256]
    // Q1 Dense-FP8 1D F32 scale VAs for dense projections in allfp8 packs
    uint64_t gdn_qkvz_sc          = 0ULL;
    uint64_t gdn_out_sc           = 0ULL;
    uint64_t qsa_q_sc             = 0ULL;
    uint64_t qsa_k_sc             = 0ULL;
    uint64_t qsa_v_sc             = 0ULL;
    uint64_t qsa_qkv_sc           = 0ULL;
    uint64_t qsa_o_sc             = 0ULL;
    uint64_t sh_gate_up_sc        = 0ULL;
    uint64_t sh_down_sc           = 0ULL;

    bool valid(uint32_t layer_id) const noexcept {
        if (!attn_hc.valid(true) || !mlp_hc.valid(true)) return false;
        if (is_qsa != Qwen4Topology::is_qsa_layer(layer_id)) return false;
        if (is_qsa) {
            if (qsa_q_va == 0ULL || qsa_k_va == 0ULL || qsa_v_va == 0ULL ||
                qsa_q_norm_va == 0ULL || qsa_k_norm_va == 0ULL || qsa_o_va == 0ULL ||
                qsa_k_int4_va == 0ULL || qsa_k_scale_va == 0ULL ||
                qsa_v_int4_va == 0ULL || qsa_v_scale_va == 0ULL) {
                return false;
            }
        } else {
            if (gdn_qkvz_va == 0ULL || gdn_ab_va == 0ULL || gdn_conv_w_va == 0ULL ||
                gdn_a_log_va == 0ULL || gdn_dt_bias_va == 0ULL || gdn_norm_va == 0ULL ||
                gdn_out_va == 0ULL || gdn_conv_state_a_va == 0ULL || gdn_ssm_state_va == 0ULL) {
                return false;
            }
        }
        return router_w_va != 0ULL && sh_gate_up_va != 0ULL && sh_down_va != 0ULL &&
               sh_expert_gate_va != 0ULL && w_gate_up_f8_va != 0ULL && s_gate_up_f32_va != 0ULL &&
               w_down_f8_va != 0ULL && s_down_f32_va != 0ULL;
    }
};

// Shared explicit 24-SOB allocator (16 TPC + 8 MME slots) spanning verify, accept, commit, and draft.
struct Qwen4SobTracker {
    uint32_t next_tpc = 0u;
    uint32_t next_mme = 0u;

    int32_t alloc_tpc() noexcept { return static_cast<int32_t>((next_tpc++) & 15u); }
    int32_t alloc_mme() noexcept { return static_cast<int32_t>((next_mme++) & 7u); }

    static constexpr uint32_t tpc_bit(int32_t slot) noexcept {
        return (slot >= 0) ? (1u << (static_cast<uint32_t>(slot) & 15u)) : 0u;
    }
    static constexpr uint32_t mme_bit(int32_t slot) noexcept {
        return (slot >= 0) ? (1u << (16u + (static_cast<uint32_t>(slot) & 7u))) : 0u;
    }
};

struct Qwen4ChainSectionCounts {
    uint32_t verify_ops        = 0u;
    uint32_t accept_commit_ops = 0u;
    uint32_t draft_ops         = 0u;
};

// Wave-2B/3 per-bucket `kWaveMmeOp9` Rescaled-FP8 MME MoE session injected by the runner.
// Keeps all WaveOp9OwnedArena/spec ownership cleanly encapsulated inside `Qwen4DirectBucketState`.
struct Qwen4DirectOp9EpilogueInfo {
    uint64_t sh_gate_w_va   = 0ULL;
    uint64_t next_gamma_va  = 0ULL;
    uint32_t wait_sh_done   = 0u;
    uint32_t wait_mlp_inj   = 0u;
    bool     fuse_next_norm = true;
    bool     combined_inj   = false;
};

struct Qwen4DirectOp9Session {
    bool is_dedup       = true;
    bool fused_epilogue = false; // Wave-3: `emit_layer` fuses dn_scale_scatter + sh_gate + hc_post + norm (-79 ops)
    std::function<uint64_t(uint32_t /*layer_idx*/)> layer_topk_ids_va;
    std::function<uint32_t(uint32_t /*layer_idx*/,
                           std::vector<::ge::ChainOpSpec>& /*ops*/,
                           Qwen4SobTracker& /*sob*/,
                           uint32_t /*wait_routed_in*/,
                           const Qwen4DirectSramLayout& /*S*/,
                           const Qwen4DirectOp9EpilogueInfo& /*epi*/)> emit_layer;
    std::function<bool(std::string* /*err*/)> upload_after_compile;
    std::shared_ptr<void> owner;

    bool valid() const noexcept { return static_cast<bool>(emit_layer); }
};

struct Qwen4WorkspaceVas {
    uint64_t ple_save_va = 0;
    uint64_t tap_va = 0;
    uint64_t tap_weight = 0, tap_projected = 0, tap_normalized = 0;
    struct ContextLayer {
        uint64_t key       = 0ULL;
        uint64_t value     = 0ULL;
        uint64_t key_out   = 0ULL;
        uint64_t value_out = 0ULL;
        uint64_t kv_packed = 0ULL; // Row 4 optional contiguous [512, 2048] BF16 [K; V]
        uint64_t kv_out    = 0ULL; // Row 4 optional [512, R] BF16 output slab
    };
    std::array<ContextLayer, 5> context{};
    std::function<::ge::TpcLaunchParams(uint32_t)> context_norm;
    std::function<std::vector<::ge::TpcLaunchParams>(uint32_t, uint32_t, bool)> context_store;
    std::function<std::vector<::ge::TpcLaunchParams>(uint32_t, uint32_t, bool, bool)> context_store_ex;
    std::function<std::vector<::ge::TpcLaunchParams>(uint32_t, uint32_t, bool /*packed_kv*/)> context_store_per_slot;
    uint64_t conv_table_va = 0;
    uint64_t ssm_table_va = 0;
    std::function<::ge::TpcLaunchParams(uint32_t)> greedy_sampler;
    std::function<::ge::TpcLaunchParams(uint32_t)> lm_head_fp8_post_scale;
    std::function<::ge::TpcLaunchParams(uint32_t)> sampled_penalties;
    std::function<::ge::TpcLaunchParams(uint32_t)> row_sampler;
    std::function<bool(uint32_t, ::ge::TpcLaunchParams& /*scan*/, ::ge::TpcLaunchParams& /*merge*/)> row_top64;
    std::function<::ge::TpcLaunchParams(uint32_t)> cand_sampler; // row sampler over the 64 candidates
    uint64_t row_cand_ids_va = 0ULL;                             // INT32 [64, rows] merged candidate ids
    std::function<::ge::TpcLaunchParams(uint64_t, uint32_t, uint32_t, uint64_t,
                                       uint64_t, uint32_t, uint32_t, uint64_t)> head_norm;
    // Opt-in 1-SCAL-doorbell fused verify+accept+PLE-commit+5L-DFlash2 draft workspace VAs & emitter:
    uint64_t samp_tok_va           = 0ULL; // INT32 [max_batch] verify sampler output
    uint64_t fused_spec_ctrl_va    = 0ULL; // INT32 [28..44] host-staged accept control block
    uint64_t fused_spec_out_va     = 0ULL; // INT32 [16] compact versioned accept output
    uint64_t fused_spec_cow_out_va = 0ULL; // INT32 [4]  device CoW indirection slot pointers
    uint64_t df2_meta_va           = 0ULL; // INT32 [4, 8] DF2 attention seq_meta
    uint64_t df2_blk_pos_va        = 0ULL; // INT32 [8]  DF2 block positions
    uint64_t df2_blk_ids_va        = 0ULL; // INT32 [8]  DF2 block token IDs
    uint64_t df2_bonus_va          = 0ULL; // INT32 [1]  DF2 anchor token
    uint64_t df2_cur_pos_va        = 0ULL; // INT32 [1]  DF2 anchor position
    uint64_t df2_next_ids_va       = 0ULL; // INT32 [8]  DF2 drafted next block IDs
    std::function<bool(std::vector<::ge::ChainOpSpec>&,
                       Qwen4SobTracker&,
                       uint32_t /*wait_accept_mask*/,
                       uint32_t /*wait_ple_mask*/,
                       uint32_t /*blk_rows*/)> fused_df2_draft_emitter;
    std::function<bool(std::vector<::ge::ChainOpSpec>&,
                       Qwen4SobTracker&,
                       uint32_t /*wait_accept_mask*/,
                       uint32_t /*wait_ple_mask*/,
                       uint32_t /*blk_rows*/,
                       bool /*per_slot_df2_ring*/)> fused_df2_draft_emitter_ex;
    // Wave-2B opt-in `kWaveMmeOp9` Rescaled-FP8 MME MoE session factory (per bucket rows):
    using Op9SessionFactory = std::function<bool(uint32_t /*rows*/,
                                                 Qwen4DirectOp9Session& /*out*/,
                                                 std::string* /*err*/)>;
    Op9SessionFactory create_op9_session;

    // Global model weights outside per-layer array
    uint64_t embed_tokens_va      = 0ULL; // BF16 [2048, 248320]
    uint64_t lm_head_w_va         = 0ULL; // BF16 [248320, 2048]
    uint64_t lm_head_w_f8_va      = 0ULL; // Optional FP8_143 [248320, 2048]
    uint64_t lm_head_x_sc_va      = 0ULL; // Optional FP32 [max_rows] dynamic x_scale dst for host readback
    Qwen4HcWeights  final_hc{};
    Qwen4PleWeights ple_w{};

    // Persistent HBM metadata & state buffers
    uint64_t rope_table_va        = 0ULL; // FP32  [128, max_seq]
    uint64_t ple_conv_state_va    = 0ULL; // BF16  [8192, 9, max_batch]
    uint64_t token_ids_va         = 0ULL; // INT32 [max_batch]
    uint64_t ple_emb_va           = 0ULL; // BF16  [2048, max_batch] (host-prefetched before step)
    uint64_t positions_va         = 0ULL; // INT32 [max_batch]
    uint64_t seq_lens_va          = 0ULL; // INT32 [max_batch]
    uint64_t slot_ids_va          = 0ULL; // INT32 [max_batch]
    uint64_t gdn_query_start_va   = 0ULL; // INT32 [max_batch + 1] constant {0, 1, ..., R}
    uint64_t gdn_cache_idx_va     = 0ULL; // INT32 [max_batch]
    uint64_t gdn_has_init_va      = 0ULL; // INT32 [max_batch]
    uint64_t gdn_cow_dummy_va     = 0ULL; // INT32 [max_batch] (-1 sentinel)
    uint64_t route_tok_const_va   = 0ULL; // INT32 [8 * max_batch] constant {0x8, 1x8, ...}
    uint64_t logits_dst_va        = 0ULL; // BF16  [248320, max_batch]
    uint64_t dummy_va             = 0ULL; // 256B zero scratch for unused optional tensor slots
    uint64_t zero_i32_va          = 0ULL; // INT32 [max_rows] zero vector for moe_mme_ops Mode 2 post-scale
    // Optional on-device QSA sparse indexer work buffers
    uint64_t qsa_idx_scores_va    = 0ULL; // BF16  [max_pools, max_batch]
    uint64_t qsa_idx_gt_bits_va   = 0ULL; // U32   [max_words, max_batch]
    uint64_t qsa_idx_eq_bits_va   = 0ULL; // U32   [max_words, max_batch]
    uint64_t qsa_idx_tau_meta_va  = 0ULL; // INT32 [4, max_batch]

    bool valid() const noexcept {
        return embed_tokens_va != 0ULL && lm_head_w_va != 0ULL &&
               final_hc.valid(/*need_inj=*/false) && ple_w.valid() &&
               rope_table_va != 0ULL && ple_conv_state_va != 0ULL &&
               token_ids_va != 0ULL && ple_emb_va != 0ULL &&
               positions_va != 0ULL && seq_lens_va != 0ULL && slot_ids_va != 0ULL &&
               gdn_query_start_va != 0ULL && gdn_cache_idx_va != 0ULL &&
               gdn_has_init_va != 0ULL && gdn_cow_dummy_va != 0ULL &&
               route_tok_const_va != 0ULL && logits_dst_va != 0ULL && dummy_va != 0ULL;
    }
};

inline constexpr bool read_fp8_scales(bool fp8_head, bool direct) noexcept {
    return fp8_head && !direct;
}

inline constexpr bool verify_needs_sparse_index(bool enabled, uint32_t end, uint32_t budget) noexcept {
    return enabled && end > budget;
}

// A hole cannot be removed without remapping every state tensor. Only trim a suffix.
inline constexpr uint32_t live_prefix_rows(uint32_t rows, uint64_t dummy_mask) noexcept {
    if (!rows || rows > kQwen4DirectMaxRowsCap || (dummy_mask >> rows)) return 0;
    while (rows && (dummy_mask & (1ULL << (rows - 1u)))) --rows;
    return (dummy_mask & ((1ULL << rows) - 1u)) ? 0u : rows;
}

// Dynamic per-step metadata passed into `Qwen4DirectDecodeEngine::try_step(...)`.
struct Qwen4StepRequest {
    uint32_t tokens_per_sequence = 1u;
    uint32_t first_slot = 0u;
    uint32_t conv_slot = ~0u;
    bool unified_conv = false;
    bool capture_taps = false;
    bool ingest_taps = false;
    bool index_only = false;
    bool greedy = false;
    bool fused_spec = false;
    bool short_qsa = false; // Wave-2A: 1-pass gated QSA when R in [4..8], dense, seq_len <= 1024 (-10 TPC ops)
    bool row_sampled = false;       // On-card per-row sampling inside fused speculative chain
    bool sampled_penalties = false; // In-chain per-row penalty masking before row_sampled
    bool row_top64 = false;         // Draw from on-card Top-64 candidates (top_k 1..63)
    bool df2_ring_per_slot = false; // Non-zero DF2 ring slot scatter (batched_dflash2_serve + slot > 0)

    uint32_t conv_index() const noexcept { return conv_slot == ~0u ? first_slot : conv_slot; }

    uint32_t chain_key() const noexcept {
        return bucket_rows | ((tokens_per_sequence - 1u) << 8u) |
               (uint32_t(row_top64) << 14u) |
               (uint32_t(df2_ring_per_slot) << 15u) |
               (uint32_t(unified_conv) << 16u) | (uint32_t(capture_taps) << 17u) |
               (uint32_t(greedy) << 18u) | (uint32_t(index_only) << 19u) |
               ((active_rows && active_rows != bucket_rows ? active_rows : 0u) << 20u) |
               (uint32_t(ingest_taps) << 26u) |
               (uint32_t(is_spec_verify && qsa_k_sparse != 0u) << 27u) |
               (uint32_t(fused_spec) << 28u) |
               (uint32_t(short_qsa) << 29u) |
               (uint32_t(row_sampled) << 30u) |
               (uint32_t(sampled_penalties) << 31u);
    }

    uint32_t bucket_rows            = 0u;
    uint32_t active_rows            = 0u;
    uint32_t kv_pos                 = 0u;
    uint32_t seq_len                = 0u;
    uint32_t ring_offset            = 0u;    // Slot stride / ring offset (0 uses dims_.max_seq)
    uint32_t gdn_conv_parity        = 0u;    // Select the active input bank for in-place updates
    uint32_t qsa_k_sparse           = 0u;    // 0 = dense INT4 split-KV; >0 = sparse topk budget
    bool     has_initial_state      = true;  // True when kv_pos > 0 (loads PLE/GDN conv history)
    // Fail-closed decline flags for unsupported modes (returns false with empty err):
    bool     is_spec_verify         = false;
    bool     has_steering           = false;
    bool     has_dummy_slots        = false;  // Legacy callers cannot describe a safe suffix.
    uint64_t dummy_slot_mask        = 0ULL;
    bool     use_fwht_kv            = false;
    bool     requires_host_sparse   = false;
    // Optional per-step dynamic VA overrides (0 keeps workspace default):
    uint64_t token_ids_va           = 0ULL;
    uint64_t ple_emb_va             = 0ULL;
    uint64_t positions_va           = 0ULL;
    uint64_t seq_lens_va            = 0ULL;
    uint64_t slot_ids_va            = 0ULL;
    uint64_t gdn_cache_idx_va       = 0ULL;
    uint64_t gdn_has_init_va        = 0ULL;
    uint64_t logits_dst_va          = 0ULL;
};

struct Qwen4StepStats {
    uint32_t layers_executed     = 0u;
    uint64_t hidden_va = 0ULL;
    uint64_t topk_ids_va = 0ULL;
    bool first_launch = false;
    uint32_t gdn_layers_executed = 0u;
    uint32_t qsa_layers_executed = 0u;
    uint32_t chains_submitted    = 0u; // Strictly 1 for unbroken 40-layer chain!
    uint32_t host_breaks         = 0u; // Strictly 0 across all 40 layers + LM head!
    uint32_t op_count               = 0u;
    uint32_t tpc_op_count           = 0u;
    uint32_t mme_op_count           = 0u;
    uint32_t wave_op9_count         = 0u;
    uint32_t verify_op_count        = 0u;
    uint32_t accept_commit_op_count = 0u;
    uint32_t draft_op_count         = 0u;
    bool     fused_spec             = false;
    uint64_t total_patches          = 0ULL;
    double   patch_us               = 0.0;
    double   step_us                = 0.0;
};

// ============================================================================
// 6. Unbroken 40-Layer Direct-SCAL Chain Builder (`build_full_decode_chain_ops`)
// ============================================================================

namespace detail_dag {

using SobTracker = Qwen4SobTracker;

inline ::ge::ChainOpSpec make_tpc_op_1d(const Qwen4KernelEntry& k,
                                        std::vector<::ge::BlockTpcTensor> tensors,
                                        std::vector<uint32_t> srfs,
                                        uint32_t grid0,
                                        uint32_t active_tpcs,
                                        uint32_t wait_mask,
                                        int32_t signal_slot) {
    ::ge::ChainOpSpec op{};
    op.engine_group  = ::ge::kScalGroupTpc;
    op.kind          = ::ge::ChainOpKind::kNormal;
    op.wait_before   = ::ge::ChainBarrierMode::kNone;
    op.flags         = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
    }
    op.tpc.kernel_text_hbm_va = k.hbm_va;
    op.tpc.code_hash          = k.code_hash;
    op.tpc.small_vlm          = k.small_vlm;
    op.tpc.tensors            = std::move(tensors);
    op.tpc.srfs               = std::move(srfs);
    op.tpc.grid_size[0]       = std::max(1u, grid0);
    op.tpc.box_size[0]        = std::max(1u, q4_ceil_div(op.tpc.grid_size[0], std::max(1u, active_tpcs)));
    return op;
}

inline ::ge::ChainOpSpec make_tpc_op_nd(const Qwen4KernelEntry& k,
                                        std::vector<::ge::BlockTpcTensor> tensors,
                                        std::vector<uint32_t> srfs,
                                        std::array<uint32_t, 3> grid,
                                        std::array<uint32_t, 3> box,
                                        uint32_t wait_mask,
                                        int32_t signal_slot) {
    ::ge::ChainOpSpec op{};
    op.engine_group  = ::ge::kScalGroupTpc;
    op.kind          = ::ge::ChainOpKind::kNormal;
    op.wait_before   = ::ge::ChainBarrierMode::kNone;
    op.flags         = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
    }
    op.tpc.kernel_text_hbm_va = k.hbm_va;
    op.tpc.code_hash          = k.code_hash;
    op.tpc.small_vlm          = k.small_vlm;
    op.tpc.tensors            = std::move(tensors);
    op.tpc.srfs               = std::move(srfs);
    for (size_t i = 0u; i < 3u; ++i) {
        op.tpc.grid_size[i] = std::max(1u, grid[i]);
        op.tpc.box_size[i]  = std::max(1u, box[i]);
    }
    return op;
}

inline ::ge::ChainOpSpec make_mme_op(const ::ge::MmeDescriptorTemplate* tmpl,
                                     uint64_t addr_a,
                                     uint64_t addr_b,
                                     uint64_t addr_c,
                                     uint32_t wait_mask,
                                     int32_t signal_slot) {
    ::ge::ChainOpSpec op{};
    op.engine_group  = ::ge::kScalGroupMme;
    op.kind          = ::ge::ChainOpKind::kNormal;
    op.wait_before   = ::ge::ChainBarrierMode::kNone;
    op.flags         = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
    }
    op.mme_tmpl   = tmpl;
    op.mme_addr_a = addr_a;
    op.mme_addr_b = addr_b;
    op.mme_addr_c = addr_c;
    // Stamp exact VA-range footprints for multi-predecessor WAR-checked MME B2B EB=0 elision.
    // Fail closed (`mme_b2b_footprint_valid = false`) whenever any address is a dynamic sentinel VA.
    auto is_sentinel = [](uint64_t va) noexcept {
        return (va >> 41u) == (kQ4EcbSentinelVaBase >> 41u);
    };
    if (tmpl != nullptr && tmpl->key.m > 0u && tmpl->key.k > 0u && tmpl->key.n > 0u &&
        addr_a != 0ULL && addr_b != 0ULL && addr_c != 0ULL &&
        !is_sentinel(addr_a) && !is_sentinel(addr_b) && !is_sentinel(addr_c)) {
        const uint64_t in_eb = (tmpl->key.dtype == ::ge::MmeDType::FP8_143 ||
                                tmpl->key.dtype == ::ge::MmeDType::FP8_152) ? 1ULL : 2ULL;
        const uint64_t out_eb = (tmpl->key.out_dtype == ::ge::MmeDType::FP32) ? 4ULL : 2ULL;
        const uint64_t bytes_a = uint64_t(tmpl->key.m) * uint64_t(tmpl->key.k) * in_eb;
        const uint64_t bytes_b = uint64_t(tmpl->key.k) * uint64_t(tmpl->key.n) * in_eb;
        const uint64_t bytes_c = uint64_t(tmpl->key.m) * uint64_t(tmpl->key.n) * out_eb;
        op.mme_b2b_reads[0]       = {addr_a, addr_a + bytes_a};
        op.mme_b2b_reads[1]       = {addr_b, addr_b + bytes_b};
        op.mme_b2b_read_count     = 2u;
        op.mme_b2b_writes[0]      = {addr_c, addr_c + bytes_c};
        op.mme_b2b_write_count    = 1u;
        op.mme_b2b_footprint_valid = true;
    }
    return op;
}

inline int32_t emit_quant_f8(std::vector<::ge::ChainOpSpec>& ops,
                             SobTracker& sob,
                             const Qwen4KernelBank& kb,
                             const Qwen4WorkspaceVas& ws,
                             uint64_t in_bf16_va,
                             uint64_t out_f8_va,
                             uint64_t out_sc_va,
                             uint32_t width,
                             uint32_t rows,
                             uint32_t wait_mask) {
    const Qwen4KernelEntry& qk = (width <= 4096u && kb.slim_swiglu_f8.valid())
                                     ? kb.slim_swiglu_f8
                                     : kb.swiglu_f8quant_full;
    const ::ge::BlockTpcTensor dum = q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtBf16, 128u);
    const int32_t sig = sob.alloc_tpc();
    auto op = make_tpc_op_1d(
        qk,
        {q4_make_tpc_tensor_2d(in_bf16_va, ::ge::kTpcDtBf16, width, rows),
         dum,
         q4_make_tpc_tensor_2d(out_f8_va, ::ge::kTpcDtUint8, width, rows),
         q4_make_tpc_tensor_1d(out_sc_va, ::ge::kTpcDtFp32, rows)},
        {2u /*QuantOnly*/, 0u, 0u, 0u, rows},
        rows, q4_active_tpcs(rows), wait_mask, sig);
    op.tpc.small_vlm = false;
    ops.push_back(std::move(op));
    return sig;
}

inline int32_t emit_dense_post_scale(std::vector<::ge::ChainOpSpec>& ops,
                                     SobTracker& sob,
                                     const Qwen4KernelBank& kb,
                                     const Qwen4WorkspaceVas& ws,
                                     uint64_t out_bf16_va,
                                     uint64_t w_scale_va,
                                     uint64_t x_scale_va,
                                     uint32_t N,
                                     uint32_t rows,
                                     bool per_channel,
                                     uint32_t wait_mask) {
    const uint32_t sc_d0 = per_channel ? N : (N / 128u);
    const uint32_t g0 = N / 128u;
    uint32_t b0 = 1u, b1 = 1u;
    if (g0 * rows > kQwen4DirectDefaultTpcCores) {
        b0 = std::max(1u, q4_ceil_div(g0, kQwen4DirectDefaultTpcCores));
        const uint32_t act0 = std::max(1u, q4_ceil_div(g0, b0));
        b1 = std::max(1u, q4_ceil_div(rows, std::max(1u, kQwen4DirectDefaultTpcCores / act0)));
    }
    const ::ge::BlockTpcTensor dum = q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtBf16, 16u);
    const int32_t sig = sob.alloc_tpc();
    auto op = make_tpc_op_nd(
        kb.moe_mme_ops,
        {q4_make_tpc_tensor_3d(out_bf16_va, ::ge::kTpcDtBf16, N, rows, 1u),
         q4_make_tpc_tensor_3d(w_scale_va, ::ge::kTpcDtFp32, sc_d0, 1u, 1u),
         q4_make_tpc_tensor_1d(ws.zero_i32_va, ::ge::kTpcDtInt32, rows),
         q4_make_tpc_tensor_1d(x_scale_va, ::ge::kTpcDtFp32, rows),
         q4_make_tpc_tensor_2d(out_bf16_va, ::ge::kTpcDtBf16, N, rows),
         dum},
        {2u /*mode=2 post_scale*/, N, rows, 1u /*num_kb=1*/, per_channel ? 2u : 0u, 0u},
        {g0, rows, 1u}, {b0, b1, 1u}, wait_mask, sig);
    op.tpc.small_vlm = false;
    ops.push_back(std::move(op));
    return sig;
}

// Emits a complete Qwen4 HyperConnection Pre-Mix block (`h_norm -> mixed` [+ `hc_inj`]) and
// returns `(mixed_sob_mask, inj_sob_mask)` so consumers overlap immediately with zero extra sync.
inline bool use_tiled_mix(uint32_t rows, const Qwen4DirectConfig& cfg, const Qwen4KernelBank& kb,
                          const Qwen4HcWeights& hc) {
    return !cfg.dense_fp8_mme && rows >= 2 && cfg.use_hc_pre_mix_t8 && kb.hc_pre_mix_t8.valid() && hc.w_up_t;
}

inline bool combined_injection(const Qwen4HcWeights& hc, const Qwen4DirectDims& d,
                               const Qwen4MmeBank& mb, uint32_t rows, bool dense_fp8 = false) {
    return !dense_fp8 && rows >= 2 && hc.w_inj == hc.w_down + 2ULL * d.hidden4 * d.hc_lowrank &&
           Qwen4MmeBank::tmpl_ready(mb.hc_down_inj);
}

inline std::pair<uint32_t, uint32_t> emit_hc_pre_mix(std::vector<::ge::ChainOpSpec>& ops,
                                                     SobTracker& sob,
                                                     uint32_t rows,
                                                     bool compute_inj,
                                                     uint32_t wait_h_norm,
                                                     const Qwen4DirectDims& d,
                                                     const Qwen4DirectConfig& cfg,
                                                     const Qwen4DirectSramLayout& S,
                                                     const Qwen4KernelBank& kb,
                                                     const Qwen4MmeBank& mb,
                                                     const Qwen4HcWeights& hc,
                                                     const Qwen4WorkspaceVas& ws,
                                                     uint64_t tap = 0,
                                                     bool* out_tap_written = nullptr) {
    if (out_tap_written) *out_tap_written = false;
    // Q1 All-FP8 Dense HC Pre-Mix (works cleanly for all R in {1..32}):
    //   1. Quant(h_norm [8192, R] -> h_norm_f8, h_norm_sc) || BF16 MME w_inj (h_norm -> hc_inj)
    //   2. FP8 MME w_down: h_norm_f8 [8192, R] -> hc_dn [256, R]
    //   3. Fused `hc_silu_f8`: post-scale(w_down) + silu_scale + FP8 quant -> hc_dn_f8, hc_dn_sc (1 op!)
    //   4. FP8 MME w_up: hc_dn_f8 [256, R] -> hc_up [8192, R]
    //   5. Fused `hc_gmean_f8sc`: post-scale(w_up) + hc_gated_mean4 [+ tap] -> mixed (1 op!)
    const bool use_df8_hc = cfg.dense_fp8_mme && hc.w_down_sc != 0ULL && hc.w_up_sc != 0ULL &&
                            Qwen4MmeBank::tmpl_ready(mb.hc_w_down_f8) &&
                            Qwen4MmeBank::tmpl_ready(mb.hc_w_up_f8) &&
                            kb.swiglu_f8quant_full.valid() && kb.moe_mme_ops.valid() &&
                            ws.zero_i32_va != 0ULL;
    if (use_df8_hc) {
        uint32_t inj_bit = 0u;
        if (compute_inj) {
            const int32_t m_inj = sob.alloc_mme();
            ops.push_back(make_mme_op(&mb.hc_w_inj, S.h_norm, hc.w_inj, S.hc_inj, wait_h_norm, m_inj));
            inj_bit = SobTracker::mme_bit(m_inj);
        }
        const int32_t t_hnq = emit_quant_f8(ops, sob, kb, ws, S.h_norm, S.h_norm_f8, S.h_norm_sc,
                                            d.hidden4, rows, wait_h_norm);
        const int32_t m_dn = sob.alloc_mme();
        ops.push_back(make_mme_op(&mb.hc_w_down_f8, S.h_norm_f8, hc.w_down, S.hc_dn,
                                  SobTracker::tpc_bit(t_hnq), m_dn));
        uint32_t wait_up_in = 0u;
        if (!cfg.dense_fp8_per_channel && kb.hc_silu_f8.valid()) {
            const int32_t t_hs = sob.alloc_tpc();
            const uint32_t rb = std::max(1u, q4_ceil_div(rows, kQwen4DirectDefaultTpcCores));
            ops.push_back(make_tpc_op_nd(
                kb.hc_silu_f8,
                {q4_make_tpc_tensor_2d(S.hc_dn, ::ge::kTpcDtBf16, d.hc_lowrank, rows),
                 q4_make_tpc_tensor_1d(hc.w_down_sc, ::ge::kTpcDtFp32, d.hc_lowrank / 128u),
                 q4_make_tpc_tensor_1d(S.h_norm_sc, ::ge::kTpcDtFp32, rows),
                 q4_make_tpc_tensor_2d(S.hc_dn_f8, ::ge::kTpcDtUint8, d.hc_lowrank, rows),
                 q4_make_tpc_tensor_1d(S.hc_dn_sc, ::ge::kTpcDtFp32, rows)},
                {d.hc_lowrank, q4_f32_bits(d.hc_silu_scale)},
                {1u, rows, 1u}, {1u, rb, 1u}, SobTracker::mme_bit(m_dn), t_hs));
            wait_up_in = SobTracker::tpc_bit(t_hs);
        } else {
            const int32_t t_dsc = emit_dense_post_scale(ops, sob, kb, ws, S.hc_dn, hc.w_down_sc, S.h_norm_sc,
                                                        d.hc_lowrank, rows, cfg.dense_fp8_per_channel,
                                                        SobTracker::mme_bit(m_dn));
            const int32_t t_silu = sob.alloc_tpc();
            const ::ge::BlockTpcTensor dum = q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtBf16, 128u);
            ops.push_back(make_tpc_op_nd(
                kb.hc_act.valid() ? kb.hc_act : kb.hc_ops,
                {q4_make_tpc_tensor_2d(S.hc_dn, ::ge::kTpcDtBf16, d.hc_lowrank, rows), dum, dum,
                 q4_make_tpc_tensor_2d(S.hc_dn, ::ge::kTpcDtBf16, d.hc_lowrank, rows)},
                {0u, 1u, q4_f32_bits(d.hc_silu_scale)},
                {q4_ceil_div(d.hc_lowrank, 128u), rows, 1u},
                {1u, std::max(1u, q4_ceil_div(rows, 12u)), 1u},
                SobTracker::tpc_bit(t_dsc), t_silu));
            const int32_t t_dq = emit_quant_f8(ops, sob, kb, ws, S.hc_dn, S.hc_dn_f8, S.hc_dn_sc,
                                               d.hc_lowrank, rows, SobTracker::tpc_bit(t_silu));
            wait_up_in = SobTracker::tpc_bit(t_dq);
        }
        const int32_t m_up = sob.alloc_mme();
        ops.push_back(make_mme_op(&mb.hc_w_up_f8, S.hc_dn_f8, hc.w_up, S.hc_up, wait_up_in, m_up));
        if (kb.hc_gmean_f8sc.valid()) {
            const uint32_t gm_flags = (tap ? 1u : 0u) | (cfg.dense_fp8_per_channel ? 2u : 0u);
            const uint32_t sc_d0 = cfg.dense_fp8_per_channel ? d.hidden4 : (d.hidden4 / 128u);
            const int32_t t_gm = sob.alloc_tpc();
            ops.push_back(make_tpc_op_nd(
                kb.hc_gmean_f8sc,
                {q4_make_tpc_tensor_2d(S.hc_up, ::ge::kTpcDtBf16, d.hidden4, rows),
                 q4_make_tpc_tensor_2d(S.h_norm, ::ge::kTpcDtBf16, d.hidden4, rows),
                 q4_make_tpc_tensor_1d(hc.w_up_sc, ::ge::kTpcDtFp32, sc_d0),
                 q4_make_tpc_tensor_1d(S.hc_dn_sc, ::ge::kTpcDtFp32, rows),
                 q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, rows),
                 tap ? q4_make_tpc_tensor_2d_strided(tap, ::ge::kTpcDtBf16, d.hidden_size, rows, 5u * d.hidden_size)
                     : q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtBf16, 16u)},
                {d.hidden_size, gm_flags, q4_f32_bits(d.hc_mean_scale)},
                {d.hidden_size / 128u, rows, 1u},
                {std::max(1u, q4_ceil_div((d.hidden_size / 128u) * rows, kQwen4DirectDefaultTpcCores)), 1u, 1u},
                SobTracker::mme_bit(m_up), t_gm));
            if (out_tap_written && tap != 0ULL) *out_tap_written = true;
            return {SobTracker::tpc_bit(t_gm), inj_bit};
        }
        const int32_t t_usc = emit_dense_post_scale(ops, sob, kb, ws, S.hc_up, hc.w_up_sc, S.hc_dn_sc,
                                                    d.hidden4, rows, cfg.dense_fp8_per_channel,
                                                    SobTracker::mme_bit(m_up));
        const int32_t t_gmean = sob.alloc_tpc();
        const ::ge::BlockTpcTensor dum = q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtBf16, 128u);
        ops.push_back(make_tpc_op_nd(
            kb.hc_mean.valid() ? kb.hc_mean : kb.hc_ops,
            {q4_make_tpc_tensor_2d(S.hc_up, ::ge::kTpcDtBf16, d.hidden4, rows),
             q4_make_tpc_tensor_2d(S.h_norm, ::ge::kTpcDtBf16, d.hidden4, rows),
             dum,
             q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, rows)},
            {1u /*hc_gated_mean4*/, d.hidden_size, q4_f32_bits(d.hc_mean_scale)},
            {d.hidden_size / 128u, rows, 1u},
            {std::max(1u, q4_ceil_div((d.hidden_size / 128u) * rows, kQwen4DirectDefaultTpcCores)), 1u, 1u},
            SobTracker::tpc_bit(t_usc), t_gmean));
        return {SobTracker::tpc_bit(t_gmean), inj_bit};
    }

    // Fast 24-TPC FP8 pre-mix at R=1 when weights & kernel are supplied (saves 3 tiny MME launches/HC).
    if (!cfg.dense_fp8_mme && rows == 1u && cfg.use_hc_pre_mix_t1_fp8 && kb.hc_pre_mix_t1_fp8.valid() &&
        hc.has_t1_fp8(compute_inj)) {
        const uint32_t k_splits = 24u;
        const uint32_t f_m0     = compute_inj ? 4u /*COMPUTE_INJ*/ : 0u;
        const uint32_t f_m1     = 1u /*FROM_PARTIALS*/ | 2u /*WUP_INTERLEAVED4*/ |
                                  (compute_inj ? 4u /*COMPUTE_INJ*/ : 0u);
        auto make_tensors = [&]() {
            return std::vector<::ge::BlockTpcTensor>{
                q4_make_tpc_tensor_2d(S.h_norm, ::ge::kTpcDtBf16, d.hidden4, 1u),
                q4_make_tpc_tensor_2d(hc.w_down_f8, ::ge::kTpcDtUint8, d.hc_lowrank, d.hidden4),
                q4_make_tpc_tensor_2d(hc.w_down_f8_sc, ::ge::kTpcDtFp32, d.hc_lowrank / 128u, 1u),
                q4_make_tpc_tensor_2d(compute_inj ? hc.w_inj_kfast : ws.dummy_va, ::ge::kTpcDtBf16,
                                      d.hidden4, d.hc_mult),
                q4_make_tpc_tensor_3d(hc.w_up_f8_i4, ::ge::kTpcDtUint8, 256u, d.hc_lowrank, d.hidden_size / 64u),
                q4_make_tpc_tensor_2d(hc.w_up_f8_sc, ::ge::kTpcDtFp32, d.hidden4 / 128u, 1u),
                q4_make_tpc_tensor_2d(S.hc_part_dn, ::ge::kTpcDtFp32, d.hc_lowrank, k_splits),
                q4_make_tpc_tensor_2d(S.hc_part_inj, ::ge::kTpcDtFp32, d.hc_mult, k_splits),
                q4_make_tpc_tensor_2d(S.hc_dn, ::ge::kTpcDtBf16, d.hc_lowrank, 1u),
                q4_make_tpc_tensor_2d(S.hc_inj, ::ge::kTpcDtBf16, d.hc_mult, 1u),
                q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, 1u),
                q4_make_tpc_tensor_2d(ws.dummy_va, ::ge::kTpcDtBf16, d.hidden_size, 1u),
            };
        };
        const int32_t t_m0 = sob.alloc_tpc();
        {
            auto op0 = make_tpc_op_1d(
                kb.hc_pre_mix_t1_fp8, make_tensors(),
                {0u, d.hidden_size, d.hc_lowrank, k_splits, f_m0,
                 q4_f32_bits(d.hc_silu_scale), q4_f32_bits(d.hc_mean_scale)},
                k_splits, k_splits, wait_h_norm, t_m0);
            op0.tpc.small_vlm = false;
            ops.push_back(std::move(op0));
        }

        const int32_t t_m1 = sob.alloc_tpc();
        {
            auto op1 = make_tpc_op_nd(
                kb.hc_pre_mix_t1_fp8, make_tensors(),
                {1u, d.hidden_size, d.hc_lowrank, k_splits, f_m1,
                 q4_f32_bits(d.hc_silu_scale), q4_f32_bits(d.hc_mean_scale)},
                {d.hidden_size / 64u, 1u, 1u}, {1u, 1u, 1u}, SobTracker::tpc_bit(t_m0), t_m1);
            op1.tpc.small_vlm = false;
            ops.push_back(std::move(op1));
        }
        const uint32_t b1 = SobTracker::tpc_bit(t_m1);
        return {b1, compute_inj ? b1 : 0u};
    }

    // Standard BF16 MME + TPC HC Pre-Mix (works cleanly for all R in {1..32}):
    //   1. MME w_down: h_norm [8192, R] -> hc_dn [256, R]
    //   2. MME w_inj (in parallel): h_norm [8192, R] -> hc_inj [4, R]
    //   3. TPC silu_scale: hc_dn -> hc_dn (in-place)
    //   4. MME w_up: hc_dn [256, R] -> hc_up [8192, R]
    //   5. TPC hc_gated_mean4: (hc_up, h_norm) -> mixed [2048, R]
    const int32_t m_dn = sob.alloc_mme();
    const bool tiled = use_tiled_mix(rows, cfg, kb, hc);
    const bool combined = compute_inj && combined_injection(hc, d, mb, rows, cfg.dense_fp8_mme);
    ops.push_back(make_mme_op(combined ? &mb.hc_down_inj : &mb.hc_w_down,
                              S.h_norm, hc.w_down, S.hc_dn, wait_h_norm, m_dn));

    uint32_t inj_bit = 0u;
    if (compute_inj && !combined) {
        const int32_t m_inj = sob.alloc_mme();
        ops.push_back(make_mme_op(&mb.hc_w_inj, S.h_norm, hc.w_inj, S.hc_inj, wait_h_norm, m_inj));
        inj_bit = SobTracker::mme_bit(m_inj);
    }

    if (tiled) {
        const int32_t signal = sob.alloc_tpc();
        const uint32_t stride = d.hc_lowrank + (combined ? d.hc_mult : 0u);
        ops.push_back(make_tpc_op_nd(kb.hc_pre_mix_t8,
            {q4_make_tpc_tensor_2d_strided(S.hc_dn, ::ge::kTpcDtBf16, d.hc_lowrank, rows, stride),
             q4_make_tpc_tensor_2d(hc.w_up_t, ::ge::kTpcDtBf16, d.hidden4, d.hc_lowrank),
             q4_make_tpc_tensor_2d(S.h_norm, ::ge::kTpcDtBf16, d.hidden4, rows),
             q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, rows),
             tap ? q4_make_tpc_tensor_2d_strided(tap, ::ge::kTpcDtBf16, d.hidden_size, rows, 5u * d.hidden_size)
                 : q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtBf16, 16u)},
            {d.hidden_size, d.hc_lowrank, rows, tap ? 1u : 0u, q4_f32_bits(d.hc_silu_scale),
             q4_f32_bits(d.hc_mean_scale)}, {d.hidden_size / 128u, rows, 1u}, {1u, std::min(8u, rows), 1u},
            SobTracker::mme_bit(m_dn), signal));
        ops.back().tpc.small_vlm = false;
        if (out_tap_written && tap != 0ULL) *out_tap_written = true;
        return {SobTracker::tpc_bit(signal), inj_bit};
    }

    // Preserve the injection columns while compacting the activated low-rank rows.
    const uint64_t activated = combined ? S.mixed : S.hc_dn;
    const int32_t t_silu = sob.alloc_tpc();
    const ::ge::BlockTpcTensor dum = q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtBf16, 128u);
    ops.push_back(make_tpc_op_nd(
        kb.hc_act.valid() ? kb.hc_act : kb.hc_ops,
        {q4_make_tpc_tensor_2d_strided(S.hc_dn, ::ge::kTpcDtBf16, d.hc_lowrank, rows,
                                       d.hc_lowrank + (combined ? d.hc_mult : 0u)), dum, dum,
         q4_make_tpc_tensor_2d(activated, ::ge::kTpcDtBf16, d.hc_lowrank, rows)},
        {0u /*silu_scale*/, 1u /*split_k=1*/, q4_f32_bits(d.hc_silu_scale)},
        {q4_ceil_div(d.hc_lowrank, 128u), rows, 1u},
        {1u, std::max(1u, q4_ceil_div(rows, 12u)), 1u},
        SobTracker::mme_bit(m_dn), t_silu));

    const int32_t m_up = sob.alloc_mme();
    ops.push_back(make_mme_op(&mb.hc_w_up, activated, hc.w_up, S.hc_up, SobTracker::tpc_bit(t_silu), m_up));

    const bool fuse_tap = (tap != 0ULL) && cfg.op_diet_hc_tap && kb.hc_mean_tap.valid();
    const int32_t t_gmean = sob.alloc_tpc();
    ops.push_back(make_tpc_op_nd(
        fuse_tap ? kb.hc_mean_tap : (kb.hc_mean.valid() ? kb.hc_mean : kb.hc_ops),
        {q4_make_tpc_tensor_2d(S.hc_up, ::ge::kTpcDtBf16, d.hidden4, rows),
         q4_make_tpc_tensor_2d(S.h_norm, ::ge::kTpcDtBf16, d.hidden4, rows),
         fuse_tap ? q4_make_tpc_tensor_2d_strided(tap, ::ge::kTpcDtBf16, d.hidden_size, rows, 5u * d.hidden_size)
                  : dum,
         q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, rows)},
        {fuse_tap ? 9u /*hc_gated_mean4 + write_tap*/ : 1u /*hc_gated_mean4*/,
         d.hidden_size, q4_f32_bits(d.hc_mean_scale)},
        {d.hidden_size / 128u, rows, 1u},
        {std::max(1u, q4_ceil_div((d.hidden_size / 128u) * rows, kQwen4DirectDefaultTpcCores)), 1u, 1u},
        SobTracker::mme_bit(m_up), t_gmean));
    if (fuse_tap && out_tap_written != nullptr) *out_tap_written = true;

    return {SobTracker::tpc_bit(t_gmean), inj_bit};
}

// Emits `banz_qwen4_mega_post_f8_bf16` Mode 0 (+ Mode 1 when `fuse_next_norm == true`):
//   Mode 0: optional gated `sh_add` + 4-stream `hc_post` + partial SS/absmax -> `S.h_res`
//   Mode 1: reduce + 4-stream GemmaRMSNorm -> `S.h_norm`
inline uint32_t emit_mega_post_norm(std::vector<::ge::ChainOpSpec>& ops,
                                    SobTracker& sob,
                                    uint32_t rows,
                                    uint32_t sh_mode,
                                    uint64_t sh_gate_w_va,
                                    uint64_t next_gamma_va,
                                    bool fuse_next_norm,
                                    uint32_t wait_mask,
                                    const Qwen4DirectDims& d,
                                    const Qwen4DirectSramLayout& S,
                                    const Qwen4KernelBank& kb,
                                    const Qwen4WorkspaceVas& ws,
                                    bool combined, bool per_route = false) {
    const auto inj = combined
        ? q4_make_tpc_tensor_2d_strided(S.hc_dn + d.hc_lowrank * 2ULL, ::ge::kTpcDtBf16,
                                        d.hc_mult, rows, d.hc_lowrank + d.hc_mult)
        : q4_make_tpc_tensor_2d(S.hc_inj, ::ge::kTpcDtBf16, d.hc_mult, rows);
    const auto h = q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows);
    const auto norm = q4_make_tpc_tensor_2d(S.h_norm, ::ge::kTpcDtBf16, d.hidden4, rows);
    const auto gamma = q4_make_tpc_tensor_1d(next_gamma_va, ::ge::kTpcDtBf16, d.hidden4);
    const uint32_t box = q4_ceil_div(rows, 6u);
    if (!sh_mode && fuse_next_norm && kb.hc_post_norm.valid()) {
        const auto signal = sob.alloc_tpc();
        ops.push_back(make_tpc_op_nd(kb.hc_post_norm,
            {h, q4_make_tpc_tensor_2d(S.sub_out, ::ge::kTpcDtBf16, d.hidden_size, rows), inj, gamma, h, norm},
            {d.hidden_size, q4_f32_bits(d.hc_inj_scale), q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off)},
            {4u, rows, 1u}, {1u, box, 1u}, wait_mask, signal));
        return SobTracker::tpc_bit(signal);
    }
    if (per_route) {
        const auto signal = sob.alloc_tpc();
        const auto dummy = q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtBf16, 16u);
        ops.push_back(make_tpc_op_nd(kb.moe_epilogue,
            {q4_make_tpc_tensor_3d(S.routed_dn_out, ::ge::kTpcDtBf16, d.hidden_size, d.moe_topk, rows),
             q4_make_tpc_tensor_2d(S.topk_weights, ::ge::kTpcDtFp32, d.moe_topk, rows),
             q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, rows),
             q4_make_tpc_tensor_2d(sh_gate_w_va, ::ge::kTpcDtBf16, d.hidden_size, 1u),
             q4_make_tpc_tensor_2d(S.sh_out, ::ge::kTpcDtBf16, d.hidden_size, rows),
             h, inj, fuse_next_norm ? gamma : dummy, h, fuse_next_norm ? norm : dummy},
            {0u, d.hidden_size, d.moe_topk, uint32_t(fuse_next_norm),
             q4_f32_bits(d.hc_inj_scale), q4_f32_bits(d.rms_norm_eps)},
            {4u, rows, 1u}, {1u, box, 1u}, wait_mask, signal));
        return SobTracker::tpc_bit(signal);
    }
    constexpr uint32_t kNumParts = 24u; // 6 TPCs/stream -> saturates all 24 TPCs at R=1..32
    auto make_tensors = [&]() {
        return std::vector<::ge::BlockTpcTensor>{
            q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows),
            q4_make_tpc_tensor_2d(S.sub_out, ::ge::kTpcDtBf16, d.hidden_size, rows),
            q4_make_tpc_tensor_2d(sh_mode != 0u ? S.sh_out : ws.dummy_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            q4_make_tpc_tensor_2d(sh_mode == 1u ? S.mixed : ws.dummy_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            q4_make_tpc_tensor_2d(sh_mode == 1u ? sh_gate_w_va : ws.dummy_va, ::ge::kTpcDtBf16, d.hidden_size, 1u),
            inj,
            q4_make_tpc_tensor_1d(next_gamma_va, ::ge::kTpcDtBf16, d.hidden4),
            q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows),
            q4_make_tpc_tensor_2d(S.h_norm, ::ge::kTpcDtBf16, d.hidden4, rows),
            q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtUint8, 16u),
            q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtFp32, 16u),
            q4_make_tpc_tensor_2d(S.mega_ss_part, ::ge::kTpcDtFp32, kNumParts, rows),
            q4_make_tpc_tensor_2d(S.mega_amax_part, ::ge::kTpcDtFp32, kNumParts, rows),
        };
    };

    const uint32_t m0_flags = (sh_mode & 3u) | (fuse_next_norm ? 0u : 32u /*SKIP_STATS*/);
    const int32_t  t_m0     = sob.alloc_tpc();
    ops.push_back(make_tpc_op_nd(
        kb.mega_post_f8, make_tensors(),
        {0u /*mode=0*/, d.hidden_size, kNumParts, m0_flags,
         q4_f32_bits(d.hc_inj_scale), q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off)},
        {kNumParts, rows, 1u}, {1u, rows, 1u}, wait_mask, t_m0));

    if (!fuse_next_norm) {
        return SobTracker::tpc_bit(t_m0);
    }

    const uint32_t m1_flags = (sh_mode & 3u) | 4u /*EMIT_BF16*/;
    const int32_t  t_m1     = sob.alloc_tpc();
    ops.push_back(make_tpc_op_nd(
        kb.mega_post_f8, make_tensors(),
        {1u /*mode=1*/, d.hidden_size, kNumParts, m1_flags,
         q4_f32_bits(d.hc_inj_scale), q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off)},
        {kNumParts, rows, 1u}, {1u, rows, 1u}, SobTracker::tpc_bit(t_m0), t_m1));
    return SobTracker::tpc_bit(t_m1);
}

// Builds ONE complete unbroken `ChainOpSpec` DAG spanning ALL 40 Qwen4-35B-A3B layers +
// Layer-1 PLE + Final HC Pre-Mix + LM Head (`host_breaks == 0`!).
inline std::vector<::ge::ChainOpSpec> build_full_decode_chain_ops(uint32_t rows,
                                                                  const Qwen4DirectDims& d,
                                                                  const Qwen4DirectConfig& cfg,
                                                                  const Qwen4DirectSramLayout& S,
                                                                  const Qwen4KernelBank& kb,
                                                                  const Qwen4MmeBank& mb,
                                                                  const std::vector<Qwen4LayerWeights>& layers,
                                                                  const Qwen4WorkspaceVas& ws,
                                                                  const Qwen4StepRequest& plan = {},
                                                                  Qwen4ChainSectionCounts* sec_counts = nullptr,
                                                                  const Qwen4DirectOp9Session* op9_sess = nullptr) {
    const uint32_t tokens = plan.tokens_per_sequence;
    const uint32_t batch = rows / tokens;
    const bool verify = plan.is_spec_verify;
    const uint64_t ple_norm = verify ? ws.ple_save_va : S.ple_gvn;
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(static_cast<size_t>(d.num_layers) * 24u + 32u);
    SobTracker sob{};

    // Dynamic sentinel VAs & SRFs patched in-place per step in PCIe Host-ECB (< 15 us total!).
    const uint64_t tok_ids_sent  = make_q4_sentinel_va(Qwen4PatchTag::kTokenIdsAddr);
    const uint64_t ple_emb_sent  = make_q4_sentinel_va(Qwen4PatchTag::kPleEmbAddr);
    const uint64_t pos_sent      = make_q4_sentinel_va(Qwen4PatchTag::kPositionsAddr);
    const uint64_t sl_sent       = make_q4_sentinel_va(Qwen4PatchTag::kSeqLensAddr);
    const uint64_t slots_sent    = make_q4_sentinel_va(Qwen4PatchTag::kSlotIdsAddr);
    const uint64_t gdn_ci_sent   = make_q4_sentinel_va(Qwen4PatchTag::kGdnCacheIdxAddr);
    const uint64_t gdn_hi_sent   = make_q4_sentinel_va(Qwen4PatchTag::kGdnHasInitAddr);
    const uint64_t logits_sent   = make_q4_sentinel_va(Qwen4PatchTag::kLogitsDstAddr);

    const uint32_t srf_ring_off  = make_q4_sentinel_srf(Qwen4PatchTag::kRingOffsetSrf);
    const uint32_t srf_ple_init  = make_q4_sentinel_srf(Qwen4PatchTag::kPleHasInitSrf);
    const uint64_t ple_state = make_q4_sentinel_va(Qwen4PatchTag::kPleStateAddr);
    const uint32_t srf_k_sparse  = make_q4_sentinel_srf(Qwen4PatchTag::kQsaKSparseSrf);

    const ::ge::BlockTpcTensor dum = q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtBf16, 128u);

    // ---- Prologue: Embedding Lookup -> 4-Stream Repeat -> Layer-0 Grouped RMSNorm ----
    uint32_t wait_layer_ready = 0u;
    if (cfg.op_diet_row1 && kb.embed_rep4_norm.valid()) {
        // Row 1 (-2 ops): Fused embed + 4-stream repeat + Layer-0 grouped GemmaRMSNorm
        const int32_t t_ern = sob.alloc_tpc();
        ops.push_back(make_tpc_op_nd(
            kb.embed_rep4_norm,
            {q4_make_tpc_tensor_2d(ws.embed_tokens_va, ::ge::kTpcDtBf16, d.hidden_size, d.vocab_size),
             q4_make_tpc_tensor_1d(tok_ids_sent, ::ge::kTpcDtInt32, rows),
             q4_make_tpc_tensor_1d(layers[0].attn_hc.hc_norm, ::ge::kTpcDtBf16, d.hidden4),
             q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows),
             q4_make_tpc_tensor_2d(S.h_norm, ::ge::kTpcDtBf16, d.hidden4, rows)},
            {d.hidden_size, rows, q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off)},
            {d.hc_mult, rows, 1u}, {1u, std::max(1u, q4_ceil_div(rows, 6u)), 1u},
            0u, t_ern));
        wait_layer_ready = SobTracker::tpc_bit(t_ern);
    } else {
        const int32_t t_emb = sob.alloc_tpc();
        {
            const uint32_t n_parts = verify ? 2u : 4u;
            const uint32_t g0      = rows * n_parts;
            ops.push_back(make_tpc_op_1d(
                kb.embedding_lookup,
                {q4_make_tpc_tensor_2d(ws.embed_tokens_va, ::ge::kTpcDtBf16, d.hidden_size, d.vocab_size),
                 q4_make_tpc_tensor_1d(tok_ids_sent, ::ge::kTpcDtInt32, rows),
                 q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, rows)},
                {rows, n_parts, 1u /*clamp_oob*/, q4_f32_bits(1.0f)},
                g0, q4_active_tpcs(g0), 0u, t_emb));
        }

        const int32_t t_rep4 = sob.alloc_tpc();
        ops.push_back(make_tpc_op_nd(
            kb.hc_ops,
            {q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, rows), dum, dum,
             q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows)},
            {3u /*repeat4*/, d.hc_mult, q4_f32_bits(1.0f)},
            {d.hidden_size / 128u, rows, 1u},
            {std::max(1u, q4_ceil_div((d.hidden_size / 128u) * rows, kQwen4DirectDefaultTpcCores)), 1u, 1u},
            SobTracker::tpc_bit(t_emb), t_rep4));

        const int32_t t_norm0 = sob.alloc_tpc();
        ops.push_back(make_tpc_op_nd(
            kb.hc_ops,
            {q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows),
             q4_make_tpc_tensor_1d(layers[0].attn_hc.hc_norm, ::ge::kTpcDtBf16, d.hidden4),
             dum,
             q4_make_tpc_tensor_2d(S.h_norm, ::ge::kTpcDtBf16, d.hidden4, rows)},
            {7u /*grouped_rmsnorm_1p*/, d.hidden_size, q4_f32_bits(d.rms_norm_eps)},
            {d.hc_mult, rows, 1u}, {1u, std::max(1u, q4_ceil_div(rows, 6u)), 1u},
            SobTracker::tpc_bit(t_rep4), t_norm0));

        wait_layer_ready = SobTracker::tpc_bit(t_norm0);
    }

    const bool use_df8 = cfg.dense_fp8_mme && kb.moe_mme_ops.valid() &&
                         kb.swiglu_f8quant_full.valid() && ws.zero_i32_va != 0ULL;

    // ---- Main 40-Layer Unbroken Loop (30 GDN + 10 QSA + Layer-1 PLE + 40 MoE) ----
    for (uint32_t li = 0u; li < d.num_layers; ++li) {
        const Qwen4LayerWeights& lw = layers[li];

        // ---- Layer-1 PLE / Engram Injection (before Layer-1 Attention HC Norm) ----
        if (Qwen4Topology::is_ple_layer(li)) {
            const uint32_t ple_kv_dim = d.hidden4 + d.hidden_size; // 10240
            const bool ple_df8_joined = use_df8 && ws.ple_w.kv_fused != 0ULL && ws.ple_w.kv_sc != 0ULL &&
                                        Qwen4MmeBank::tmpl_ready(mb.ple_kv_f8);
            const bool ple_df8_split  = use_df8 && !ple_df8_joined && ws.ple_w.key_sc != 0ULL && ws.ple_w.val_sc != 0ULL &&
                                        Qwen4MmeBank::tmpl_ready(mb.ple_key_f8) && Qwen4MmeBank::tmpl_ready(mb.ple_val_f8);
            const bool ple_bf16_joined = !use_df8 && cfg.op_diet_row5 && ws.ple_w.kv_fused != 0ULL &&
                                         Qwen4MmeBank::tmpl_ready(mb.ple_kv);
            const bool ple_joined = ple_df8_joined || ple_bf16_joined;
            const uint64_t ple_k_src = ple_joined ? S.gdn_qkvz : S.ple_k;
            const uint64_t ple_v_src = ple_joined ? (S.gdn_qkvz + uint64_t(d.hidden4) * 2ULL) : S.ple_v;
            const uint32_t ple_k_stride = ple_joined ? ple_kv_dim : d.hidden4;
            const uint32_t ple_v_stride = ple_joined ? ple_kv_dim : d.hidden_size;
            uint32_t wait_pk = 0u;
            uint32_t wait_pv = 0u;
            if (ple_df8_joined) {
                const int32_t t_pq = emit_quant_f8(ops, sob, kb, ws, ple_emb_sent, S.mixed_f8, S.mixed_sc,
                                                   d.hidden_size, rows, wait_layer_ready);
                const int32_t m_pkv = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.ple_kv_f8, S.mixed_f8, ws.ple_w.kv_fused, S.gdn_qkvz,
                                          SobTracker::tpc_bit(t_pq), m_pkv));
                const int32_t t_psc = emit_dense_post_scale(ops, sob, kb, ws, S.gdn_qkvz, ws.ple_w.kv_sc,
                                                            S.mixed_sc, ple_kv_dim, rows,
                                                            cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_pkv));
                wait_pk = SobTracker::tpc_bit(t_psc);
                wait_pv = wait_pk;
            } else if (ple_df8_split) {
                const int32_t t_pq = emit_quant_f8(ops, sob, kb, ws, ple_emb_sent, S.mixed_f8, S.mixed_sc,
                                                   d.hidden_size, rows, wait_layer_ready);
                const int32_t m_pk = sob.alloc_mme();
                const int32_t m_pv = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.ple_key_f8, S.mixed_f8, ws.ple_w.key_proj, S.ple_k,
                                          SobTracker::tpc_bit(t_pq), m_pk));
                ops.push_back(make_mme_op(&mb.ple_val_f8, S.mixed_f8, ws.ple_w.value_proj, S.ple_v,
                                          SobTracker::tpc_bit(t_pq), m_pv));
                const int32_t t_pks = emit_dense_post_scale(ops, sob, kb, ws, S.ple_k, ws.ple_w.key_sc,
                                                            S.mixed_sc, d.hidden4, rows,
                                                            cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_pk));
                const int32_t t_pvs = emit_dense_post_scale(ops, sob, kb, ws, S.ple_v, ws.ple_w.val_sc,
                                                            S.mixed_sc, d.hidden_size, rows,
                                                            cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_pv));
                wait_pk = SobTracker::tpc_bit(t_pks);
                wait_pv = SobTracker::tpc_bit(t_pvs);
            } else if (ple_bf16_joined) {
                const int32_t m_pkv = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.ple_kv, ple_emb_sent, ws.ple_w.kv_fused, S.gdn_qkvz,
                                          wait_layer_ready, m_pkv));
                wait_pk = SobTracker::mme_bit(m_pkv);
                wait_pv = wait_pk;
            } else {
                const int32_t m_pk = sob.alloc_mme();
                const int32_t m_pv = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.ple_key, ple_emb_sent, ws.ple_w.key_proj, S.ple_k,
                                          wait_layer_ready, m_pk));
                ops.push_back(make_mme_op(&mb.ple_val, ple_emb_sent, ws.ple_w.value_proj, S.ple_v,
                                          wait_layer_ready, m_pv));
                wait_pk = SobTracker::mme_bit(m_pk);
                wait_pv = SobTracker::mme_bit(m_pv);
            }

            uint32_t wait_ple_norms = 0u;
            if (cfg.op_diet_row5 && kb.ple_fuse.valid()) {
                // Row 5b (-1 op): combined norm_key (strided -> contiguous S.ple_k) + norm_query
                const int32_t t_pnkq = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    kb.ple_fuse,
                    {q4_make_tpc_tensor_2d_strided(ple_k_src, ::ge::kTpcDtBf16, d.hidden4, rows, ple_k_stride),
                     q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows),
                     q4_make_tpc_tensor_1d(ws.ple_w.norm_key, ::ge::kTpcDtBf16, d.hidden4),
                     q4_make_tpc_tensor_1d(ws.ple_w.norm_query, ::ge::kTpcDtBf16, d.hidden4),
                     q4_make_tpc_tensor_2d(S.ple_k, ::ge::kTpcDtBf16, d.hidden4, rows),
                     q4_make_tpc_tensor_2d(S.ple_qn, ::ge::kTpcDtBf16, d.hidden4, rows)},
                    {0u /*mode=0 dual_norm_kq*/, d.hidden_size,
                     q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off)},
                    {2u * d.hc_mult, rows, 1u}, {1u, std::max(1u, q4_ceil_div(rows, 3u)), 1u},
                    wait_pk | wait_layer_ready, t_pnkq));
                wait_ple_norms = SobTracker::tpc_bit(t_pnkq);
            } else {
                const int32_t t_pnk = sob.alloc_tpc();
                const int32_t t_pnq = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    kb.hc_ops,
                    {q4_make_tpc_tensor_2d_strided(ple_k_src, ::ge::kTpcDtBf16, d.hidden4, rows, ple_k_stride),
                     q4_make_tpc_tensor_1d(ws.ple_w.norm_key, ::ge::kTpcDtBf16, d.hidden4),
                     dum, q4_make_tpc_tensor_2d(S.ple_k, ::ge::kTpcDtBf16, d.hidden4, rows)},
                    {7u, d.hidden_size, q4_f32_bits(d.rms_norm_eps)},
                    {d.hc_mult, rows, 1u}, {1u, std::max(1u, q4_ceil_div(rows, 6u)), 1u},
                    wait_pk, t_pnk));
                ops.push_back(make_tpc_op_nd(
                    kb.hc_ops,
                    {q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows),
                     q4_make_tpc_tensor_1d(ws.ple_w.norm_query, ::ge::kTpcDtBf16, d.hidden4),
                     dum, q4_make_tpc_tensor_2d(S.ple_qn, ::ge::kTpcDtBf16, d.hidden4, rows)},
                    {7u, d.hidden_size, q4_f32_bits(d.rms_norm_eps)},
                    {d.hc_mult, rows, 1u}, {1u, std::max(1u, q4_ceil_div(rows, 6u)), 1u},
                    wait_layer_ready, t_pnq));
                wait_ple_norms = SobTracker::tpc_bit(t_pnk) | SobTracker::tpc_bit(t_pnq);
            }

            const int32_t t_pgate = sob.alloc_tpc();
            ops.push_back(make_tpc_op_nd(
                kb.ple_gate,
                {q4_make_tpc_tensor_2d(S.ple_k, ::ge::kTpcDtBf16, d.hidden4, rows),
                 q4_make_tpc_tensor_2d(S.ple_qn, ::ge::kTpcDtBf16, d.hidden4, rows),
                 q4_make_tpc_tensor_2d_strided(ple_v_src, ::ge::kTpcDtBf16, d.hidden_size, rows, ple_v_stride),
                 dum,
                 q4_make_tpc_tensor_2d(S.ple_gv, ::ge::kTpcDtBf16, d.hidden4, rows)},
                {0u /*signed_sqrt_gate*/, d.hidden_size,
                 q4_f32_bits(1.0f / std::sqrt(static_cast<float>(d.hidden_size))),
                 q4_f32_bits(d.rms_norm_eps)},
                {d.hc_mult, rows, 1u}, {1u, 1u, 1u},
                wait_ple_norms | wait_pv,
                t_pgate));

            const int32_t t_pnc = sob.alloc_tpc();
            ops.push_back(make_tpc_op_nd(
                kb.hc_ops,
                {q4_make_tpc_tensor_2d(S.ple_gv, ::ge::kTpcDtBf16, d.hidden4, rows),
                 q4_make_tpc_tensor_1d(ws.ple_w.norm_conv, ::ge::kTpcDtBf16, d.hidden4),
                 dum, q4_make_tpc_tensor_2d(ple_norm, ::ge::kTpcDtBf16, d.hidden4, rows)},
                {7u, d.hidden_size, q4_f32_bits(d.rms_norm_eps)},
                {d.hc_mult, rows, 1u}, {1u, std::max(1u, q4_ceil_div(rows, 6u)), 1u},
                SobTracker::tpc_bit(t_pgate), t_pnc));

            const int32_t t_pconv = sob.alloc_tpc();
            ops.push_back(make_tpc_op_nd(
                kb.ple_conv1d_d3,
                {q4_make_tpc_tensor_3d(ple_norm, ::ge::kTpcDtBf16, d.hidden4, tokens, batch),
                 q4_make_tpc_tensor_2d(ws.ple_w.conv_t, ::ge::kTpcDtBf16, d.hidden4, d.ple_conv_kernel),
                 q4_make_tpc_tensor_3d(ple_state, ::ge::kTpcDtBf16, d.hidden4, d.ple_conv_slots, batch),
                 q4_make_tpc_tensor_3d(S.ple_conv, ::ge::kTpcDtBf16, d.hidden4, tokens, batch)},
                ::banz::decode::CausalConv{srf_ple_init, tokens, verify ? -1 : 0}.srfs(),
                {d.hidden4 / 128u, batch, 1u},
                {std::max(1u, q4_ceil_div((d.hidden4 / 128u) * batch, kQwen4DirectDefaultTpcCores)), 1u, 1u},
                SobTracker::tpc_bit(t_pnc), t_pconv));

            if (cfg.op_diet_row5 && kb.ple_fuse.valid()) {
                // Row 5c (-1 op): combined ple_fuse_add + Layer-1 attn_hc.hc_norm
                const int32_t t_pfuse_n = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    kb.ple_fuse,
                    {q4_make_tpc_tensor_2d(S.ple_gv, ::ge::kTpcDtBf16, d.hidden4, rows),
                     q4_make_tpc_tensor_2d(S.ple_conv, ::ge::kTpcDtBf16, d.hidden4, rows),
                     q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows),
                     q4_make_tpc_tensor_1d(lw.attn_hc.hc_norm, ::ge::kTpcDtBf16, d.hidden4),
                     q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows),
                     q4_make_tpc_tensor_2d(S.h_norm, ::ge::kTpcDtBf16, d.hidden4, rows)},
                    {1u /*mode=1 fuse_add_l1_norm*/, d.hidden_size,
                     q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off)},
                    {d.hc_mult, rows, 1u}, {1u, std::max(1u, q4_ceil_div(rows, 6u)), 1u},
                    SobTracker::tpc_bit(t_pconv), t_pfuse_n));
                wait_layer_ready = SobTracker::tpc_bit(t_pfuse_n);
            } else {
                const int32_t t_pfuse = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    kb.ple_gate,
                    {q4_make_tpc_tensor_2d(S.ple_gv, ::ge::kTpcDtBf16, d.hidden4, rows),
                     q4_make_tpc_tensor_2d(S.ple_conv, ::ge::kTpcDtBf16, d.hidden4, rows),
                     q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows),
                     dum,
                     q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows)},
                    {1u /*fuse_add*/, 1u, q4_f32_bits(1.0f), q4_f32_bits(d.rms_norm_eps)},
                    {d.hidden4 / 128u, rows, 1u},
                    {std::max(1u, q4_ceil_div((d.hidden4 / 128u) * rows, kQwen4DirectDefaultTpcCores)), 1u, 1u},
                    SobTracker::tpc_bit(t_pconv), t_pfuse));

                const int32_t t_l1norm = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    kb.hc_ops,
                    {q4_make_tpc_tensor_2d(S.h_res, ::ge::kTpcDtBf16, d.hidden4, rows),
                     q4_make_tpc_tensor_1d(lw.attn_hc.hc_norm, ::ge::kTpcDtBf16, d.hidden4),
                     dum, q4_make_tpc_tensor_2d(S.h_norm, ::ge::kTpcDtBf16, d.hidden4, rows)},
                    {7u, d.hidden_size, q4_f32_bits(d.rms_norm_eps)},
                    {d.hc_mult, rows, 1u}, {1u, std::max(1u, q4_ceil_div(rows, 6u)), 1u},
                    SobTracker::tpc_bit(t_pfuse), t_l1norm));
                wait_layer_ready = SobTracker::tpc_bit(t_l1norm);
            }
        }

        // ---- A. Attention / Token-Mixer HC Pre-Mix ----
        const auto combined = [&](const Qwen4HcWeights& hc) {
            return combined_injection(hc, d, mb, rows, use_df8);
        };
        const uint64_t tap = plan.capture_taps && li >= 20u && li <= 36u && li % 4u == 0u
            ? ws.tap_va + uint64_t((li - 20u) / 4u) * d.hidden_size * 2u : 0;
        bool tap_already_written = false;
        const auto [mixed_ready, wait_attn_inj] = emit_hc_pre_mix(
            ops, sob, rows, /*compute_inj=*/true, wait_layer_ready, d, cfg, S, kb, mb, lw.attn_hc, ws, tap,
            &tap_already_written);

        uint32_t wait_attn_in = mixed_ready;
        if (tap && !tap_already_written) {
            const auto copy = plan.ingest_taps && li == 36 ? sob.alloc_tpc() : -1;
            ops.push_back(make_tpc_op_nd(
                kb.hc_ops,
                {q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, rows), dum, dum,
                 q4_make_tpc_tensor_2d_strided(tap, ::ge::kTpcDtBf16, d.hidden_size, rows, 5u * d.hidden_size)},
                {3u, 1u, q4_f32_bits(1.0f)}, {d.hidden_size / 128u, rows, 1u}, {1u, 1u, 1u},
                mixed_ready, copy));
            if (copy >= 0) wait_attn_in = SobTracker::tpc_bit(copy);
        }
        uint32_t wait_sub_out = 0u;

        // ---- B. Token Mixer: 30 Recurrent GDN Layers vs 10 SparseGQA (QSA) Layers ----
        if (!lw.is_qsa) {
            // GDN: MME qkvz || MME ab -> 24-TPC 5-in-1 GDN Megakernel -> MME gdn_out
            const bool gdn_df8 = use_df8 && lw.gdn_qkvz_sc != 0ULL && lw.gdn_out_sc != 0ULL &&
                                 Qwen4MmeBank::tmpl_ready(mb.gdn_qkvz_f8) &&
                                 Qwen4MmeBank::tmpl_ready(mb.gdn_out_f8);
            const bool packed = !gdn_df8 && lw.gdn_qkvz_ab_va && Qwen4MmeBank::tmpl_ready(mb.gdn_qkvz_ab);
            const uint32_t stride = d.gdn_qkvz_dim + d.gdn_ab_dim;
            uint32_t wait_gdn_in = 0u;
            if (gdn_df8) {
                const int32_t t_mq = emit_quant_f8(ops, sob, kb, ws, S.mixed, S.mixed_f8, S.mixed_sc,
                                                   d.hidden_size, rows, wait_attn_in);
                const int32_t m_ab = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.gdn_ab, S.mixed, lw.gdn_ab_va, S.gdn_ab, wait_attn_in, m_ab));
                const int32_t m_qkvz = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.gdn_qkvz_f8, S.mixed_f8, lw.gdn_qkvz_va, S.gdn_qkvz,
                                          SobTracker::tpc_bit(t_mq), m_qkvz));
                const int32_t t_qsc = emit_dense_post_scale(ops, sob, kb, ws, S.gdn_qkvz, lw.gdn_qkvz_sc,
                                                            S.mixed_sc, d.gdn_qkvz_dim, rows,
                                                            cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_qkvz));
                wait_gdn_in = SobTracker::tpc_bit(t_qsc) | SobTracker::mme_bit(m_ab);
            } else {
                const int32_t m_qkvz = sob.alloc_mme();
                const int32_t m_ab = packed ? -1 : sob.alloc_mme();
                ops.push_back(make_mme_op(packed ? &mb.gdn_qkvz_ab : &mb.gdn_qkvz, S.mixed,
                                          packed ? lw.gdn_qkvz_ab_va : lw.gdn_qkvz_va, S.gdn_qkvz, wait_attn_in, m_qkvz));
                if (!packed)
                    ops.push_back(make_mme_op(&mb.gdn_ab, S.mixed, lw.gdn_ab_va, S.gdn_ab, wait_attn_in, m_ab));
                wait_gdn_in = SobTracker::mme_bit(m_qkvz) | SobTracker::mme_bit(m_ab);
            }

            const uint64_t conv_in_sent  = make_q4_sentinel_va(Qwen4PatchTag::kGdnConvInAddr,
                                                               static_cast<uint16_t>(li));
            const uint32_t ssm_slots = d.gdn_ssm_total_slots ? d.gdn_ssm_total_slots : d.max_batch;
            const uint32_t cow_slots = plan.unified_conv ? d.gdn_conv_total_slots : d.conv_cow_slots;
            const uint64_t cow_va = plan.unified_conv ? lw.gdn_conv_state_a_va : lw.conv_cow_va;
            const bool use_gdn_w2 = cfg.p3_gdn_tile4_cow && cfg.gdn_tile4_w2 &&
                                    kb.gdn_tile4_cow_w2.valid() && verify && rows <= 8u;
            const bool use_split_v2 = cfg.gdn_split_v2 && verify && batch == 1u &&
                                      kb.hc_pre_fused.valid();
            const uint32_t gdn_flags = verify ? (use_split_v2 ? 27u /*SILU|GATING|SPLIT_HV|SPLIT_V2*/ : 15u) : 7u;
            const auto& gdn_kernel = use_gdn_w2
                                         ? kb.gdn_tile4_cow_w2
                                         : ((cfg.p3_gdn_tile4_cow && kb.gdn_tile4_cow.valid())
                                                ? kb.gdn_tile4_cow
                                                : kb.gdn_mega_24tpc);
            const int32_t t_gdn = sob.alloc_tpc();
            ops.push_back(make_tpc_op_nd(
                gdn_kernel,
                {q4_make_tpc_tensor_2d_strided(S.gdn_qkvz, ::ge::kTpcDtBf16, d.gdn_qkvz_dim, rows,
                                                packed ? stride : d.gdn_qkvz_dim),
                 q4_make_tpc_tensor_2d(lw.gdn_conv_w_va, ::ge::kTpcDtBf16, d.gdn_qkv_dim, d.gdn_conv_kernel),
                 q4_make_tpc_tensor_3d(conv_in_sent, ::ge::kTpcDtBf16, d.gdn_qkv_dim, 3u, batch),
                 verify ? q4_make_tpc_tensor_3d(cow_va, ::ge::kTpcDtBf16, d.gdn_qkv_dim, 3u, cow_slots)
                        : q4_make_tpc_tensor_3d(ws.dummy_va, ::ge::kTpcDtBf16, 128u, 3u, 1u),
                 verify ? q4_make_tpc_tensor_2d(make_q4_sentinel_va(Qwen4PatchTag::kConvTableAddr),
                                                 ::ge::kTpcDtInt32, d.cow_stride, batch)
                        : q4_make_tpc_tensor_2d(ws.dummy_va, ::ge::kTpcDtInt32, 1u, 1u),
                 q4_make_tpc_tensor_2d_strided(packed ? S.gdn_qkvz + 2ULL * d.gdn_qkvz_dim : S.gdn_ab,
                                                ::ge::kTpcDtBf16, d.gdn_ab_dim, rows, packed ? stride : d.gdn_ab_dim),
                 q4_make_tpc_tensor_1d(lw.gdn_a_log_va, ::ge::kTpcDtFp32, d.gdn_v_heads),
                 q4_make_tpc_tensor_1d(lw.gdn_dt_bias_va, ::ge::kTpcDtFp32, d.gdn_v_heads),
                 q4_make_tpc_tensor_4d(lw.gdn_ssm_state_va, ::ge::kTpcDtFp32,
                                       d.gdn_head_dim, d.gdn_val_head_dim, d.gdn_v_heads, ssm_slots),
                 verify ? q4_make_tpc_tensor_2d(ws.ssm_table_va, ::ge::kTpcDtInt32, d.cow_stride, batch)
                        : q4_make_tpc_tensor_2d(ws.dummy_va, ::ge::kTpcDtInt32, 1u, 1u),
                 q4_make_tpc_tensor_1d(lw.gdn_norm_va, ::ge::kTpcDtBf16, d.gdn_val_head_dim),
                 q4_make_tpc_tensor_2d(S.gdn_out, ::ge::kTpcDtBf16, d.gdn_out_dim, rows),
                 q4_make_tpc_tensor_1d(ws.gdn_query_start_va, ::ge::kTpcDtInt32, batch + 1u),
                 q4_make_tpc_tensor_1d(gdn_ci_sent, ::ge::kTpcDtInt32, batch),
                 q4_make_tpc_tensor_1d(gdn_hi_sent, ::ge::kTpcDtInt32, batch)},
                ::banz::decode::Recurrent{batch, d.gdn_qk_heads, d.gdn_v_heads, q4_f32_bits(d.gdn_q_scale),
                                          verify ? 1u : 0u, -1, q4_f32_bits(d.rms_norm_eps), 0u, gdn_flags}.srfs(),
                {use_split_v2 ? 2u : 1u, verify ? d.gdn_v_heads : d.gdn_qk_heads, batch}, {1u, 1u, 1u},
                wait_gdn_in, t_gdn));

            uint32_t wait_gdn_out = SobTracker::tpc_bit(t_gdn);
            if (use_split_v2) {
                const uint32_t b1_ns = std::max(1u, q4_ceil_div(d.gdn_v_heads * rows, kQwen4DirectDefaultTpcCores));
                const uint32_t box0  = std::min(d.gdn_v_heads, b1_ns);
                const uint32_t box1  = std::max(1u, q4_ceil_div(b1_ns, box0));
                const int32_t  t_ns  = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    kb.hc_pre_fused,
                    {q4_make_tpc_tensor_2d(S.gdn_out, ::ge::kTpcDtBf16, d.gdn_out_dim, rows),
                     q4_make_tpc_tensor_1d(lw.gdn_norm_va, ::ge::kTpcDtBf16, d.gdn_val_head_dim),
                     q4_make_tpc_tensor_2d_strided(S.gdn_qkvz + 2ULL * d.gdn_qkv_dim, ::ge::kTpcDtBf16,
                                                   d.gdn_out_dim, rows, packed ? stride : d.gdn_qkvz_dim),
                     dum, dum, dum, dum, dum,
                     q4_make_tpc_tensor_2d(S.gdn_out, ::ge::kTpcDtBf16, d.gdn_out_dim, rows),
                     dum},
                    {1u /*mode=1 gdn_norm_sig*/, d.gdn_v_heads, 0u, 0u, q4_f32_bits(0.0f),
                     q4_f32_bits(d.rms_norm_eps)},
                    {d.gdn_v_heads, rows, 1u}, {box0, box1, 1u}, wait_gdn_out, t_ns));
                wait_gdn_out = SobTracker::tpc_bit(t_ns);
            }

            if (gdn_df8) {
                const int32_t t_goq = emit_quant_f8(ops, sob, kb, ws, S.gdn_out, S.gdn_out_f8, S.gdn_out_sc,
                                                    d.gdn_out_dim, rows, wait_gdn_out);
                const int32_t m_gout = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.gdn_out_f8, S.gdn_out_f8, lw.gdn_out_va, S.sub_out,
                                          SobTracker::tpc_bit(t_goq), m_gout));
                const int32_t t_gosc = emit_dense_post_scale(ops, sob, kb, ws, S.sub_out, lw.gdn_out_sc,
                                                             S.gdn_out_sc, d.hidden_size, rows,
                                                             cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_gout));
                wait_sub_out = SobTracker::tpc_bit(t_gosc);
            } else {
                const int32_t m_gout = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.gdn_out, S.gdn_out, lw.gdn_out_va, S.sub_out,
                                          wait_gdn_out, m_gout));
                wait_sub_out = SobTracker::mme_bit(m_gout);
            }
        } else {
            // QSA / SparseGQA Full-Attention Layer (BF16 or Q1 Dense-FP8 + Row 2 Fusions)
            const uint32_t qkv_stride = d.qsa_qg_dim + 2u * d.qsa_kv_dim; // 9216
            const bool qsa_df8_fused = use_df8 && cfg.use_fused_qsa_qkv &&
                                       lw.qsa_qkv_fused_va != 0ULL && lw.qsa_qkv_sc != 0ULL &&
                                       Qwen4MmeBank::tmpl_ready(mb.qsa_qkv_f8);
            const bool qsa_df8_split = use_df8 && !qsa_df8_fused &&
                                       lw.qsa_q_sc != 0ULL && lw.qsa_k_sc != 0ULL && lw.qsa_v_sc != 0ULL &&
                                       Qwen4MmeBank::tmpl_ready(mb.qsa_q_f8) && Qwen4MmeBank::tmpl_ready(mb.qsa_kv_f8);
            const bool joined = !use_df8 && lw.qsa_qkv_fused_va == lw.qsa_q_va &&
                lw.qsa_k_va == lw.qsa_q_va + 2ULL * d.qsa_qg_dim * d.hidden_size &&
                lw.qsa_v_va == lw.qsa_k_va + 2ULL * d.qsa_kv_dim * d.hidden_size;
            const bool bf16_fused_qkv = !use_df8 && cfg.use_fused_qsa_qkv && (rows == 1 || joined) &&
                lw.qsa_qkv_fused_va && Qwen4MmeBank::tmpl_ready(mb.qsa_qkv_fused);
            const bool fused_qkv = qsa_df8_fused || bf16_fused_qkv;
            uint64_t qsa_qg_va = S.qsa_qg;
            uint64_t qsa_k_va  = S.qsa_k;
            uint64_t qsa_v_va  = S.qsa_v;
            uint32_t wait_q    = 0u;
            uint32_t wait_k    = 0u;
            uint32_t wait_v    = 0u;
            if (qsa_df8_fused) {
                const int32_t t_mq = emit_quant_f8(ops, sob, kb, ws, S.mixed, S.mixed_f8, S.mixed_sc,
                                                   d.hidden_size, rows, wait_attn_in);
                const int32_t m_qkv = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.qsa_qkv_f8, S.mixed_f8, lw.qsa_qkv_fused_va, S.gdn_qkvz,
                                          SobTracker::tpc_bit(t_mq), m_qkv));
                const int32_t t_qsc = emit_dense_post_scale(ops, sob, kb, ws, S.gdn_qkvz, lw.qsa_qkv_sc,
                                                            S.mixed_sc, qkv_stride, rows,
                                                            cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_qkv));
                qsa_qg_va = S.gdn_qkvz;
                qsa_k_va  = S.gdn_qkvz + static_cast<uint64_t>(d.qsa_qg_dim) * 2ULL;
                qsa_v_va  = qsa_k_va + static_cast<uint64_t>(d.qsa_kv_dim) * 2ULL;
                wait_q = wait_k = wait_v = SobTracker::tpc_bit(t_qsc);
            } else if (qsa_df8_split) {
                const int32_t t_mq = emit_quant_f8(ops, sob, kb, ws, S.mixed, S.mixed_f8, S.mixed_sc,
                                                   d.hidden_size, rows, wait_attn_in);
                const int32_t m_q = sob.alloc_mme();
                const int32_t m_k = sob.alloc_mme();
                const int32_t m_v = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.qsa_q_f8,  S.mixed_f8, lw.qsa_q_va, S.qsa_qg, SobTracker::tpc_bit(t_mq), m_q));
                ops.push_back(make_mme_op(&mb.qsa_kv_f8, S.mixed_f8, lw.qsa_k_va, S.qsa_k,  SobTracker::tpc_bit(t_mq), m_k));
                ops.push_back(make_mme_op(&mb.qsa_kv_f8, S.mixed_f8, lw.qsa_v_va, S.qsa_v,  SobTracker::tpc_bit(t_mq), m_v));
                const int32_t t_qs = emit_dense_post_scale(ops, sob, kb, ws, S.qsa_qg, lw.qsa_q_sc, S.mixed_sc,
                                                           d.qsa_qg_dim, rows, cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_q));
                const int32_t t_ks = emit_dense_post_scale(ops, sob, kb, ws, S.qsa_k,  lw.qsa_k_sc, S.mixed_sc,
                                                           d.qsa_kv_dim, rows, cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_k));
                const int32_t t_vs = emit_dense_post_scale(ops, sob, kb, ws, S.qsa_v,  lw.qsa_v_sc, S.mixed_sc,
                                                           d.qsa_kv_dim, rows, cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_v));
                wait_q = SobTracker::tpc_bit(t_qs);
                wait_k = SobTracker::tpc_bit(t_ks);
                wait_v = SobTracker::tpc_bit(t_vs);
            } else if (bf16_fused_qkv) {
                const int32_t m_qkv = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.qsa_qkv_fused, S.mixed, lw.qsa_qkv_fused_va, S.gdn_qkvz,
                                          wait_attn_in, m_qkv));
                qsa_qg_va = S.gdn_qkvz;
                qsa_k_va  = S.gdn_qkvz + static_cast<uint64_t>(d.qsa_qg_dim) * 2ULL;
                qsa_v_va  = qsa_k_va + static_cast<uint64_t>(d.qsa_kv_dim) * 2ULL;
                wait_q = wait_k = wait_v = SobTracker::mme_bit(m_qkv);
            } else {
                const int32_t m_q = sob.alloc_mme();
                const int32_t m_k = sob.alloc_mme();
                const int32_t m_v = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.qsa_q, S.mixed, lw.qsa_q_va, S.qsa_qg, wait_attn_in, m_q));
                ops.push_back(make_mme_op(&mb.qsa_kv, S.mixed, lw.qsa_k_va, S.qsa_k, wait_attn_in, m_k));
                ops.push_back(make_mme_op(&mb.qsa_kv, S.mixed, lw.qsa_v_va, S.qsa_v, wait_attn_in, m_v));
                wait_q = SobTracker::mme_bit(m_q);
                wait_k = SobTracker::mme_bit(m_k);
                wait_v = SobTracker::mme_bit(m_v);
            }

            const uint64_t k_int4_sent  = make_q4_sentinel_va(Qwen4PatchTag::kQsaKCacheAddr,
                                                              static_cast<uint16_t>(li));
            const uint64_t k_sc_sent    = make_q4_sentinel_va(Qwen4PatchTag::kQsaKScaleAddr,
                                                              static_cast<uint16_t>(li));
            const uint64_t v_int4_sent  = make_q4_sentinel_va(Qwen4PatchTag::kQsaVCacheAddr,
                                                              static_cast<uint16_t>(li));
            const uint64_t v_sc_sent    = make_q4_sentinel_va(Qwen4PatchTag::kQsaVScaleAddr,
                                                              static_cast<uint16_t>(li));

            const uint32_t total_kv_rows = d.max_seq * batch;
            const ::banz::decode::Block block{batch, tokens};
            const ::banz::decode::KvScatter scatter{d.qsa_kv_heads, rows, total_kv_rows,
                                                    block.slot_stride(srf_ring_off), tokens, cfg.int4_kv_swizzled};
            uint32_t wait_splitkv = 0u;
            if (cfg.op_diet_row2 && kb.qsa_prep_kv.valid() && d.qsa_kv_heads == 2u) {
                // Row 2a (-30 ops across 10 QSA layers): fused Q/K norm+RoPE + K/V INT4 scatter!
                const auto sc_srfs = scatter.srfs(); // {num_tiles, +-rows, total_kv_rows, slot_stride, tokens}
                const uint32_t g0 = d.qsa_q_heads + 2u; // 18 disjoint owners
                const uint32_t b1 = std::max(1u, q4_ceil_div(g0 * rows, kQwen4DirectDefaultTpcCores));
                const uint32_t box0 = (g0 * rows <= kQwen4DirectDefaultTpcCores) ? 1u
                                    : std::min(g0, std::max(1u, q4_ceil_div(g0, std::max(1u, kQwen4DirectDefaultTpcCores / rows))));
                const uint32_t box1 = (g0 * rows <= kQwen4DirectDefaultTpcCores) ? 1u
                                    : std::max(1u, q4_ceil_div(rows, std::max(1u, kQwen4DirectDefaultTpcCores / std::max(1u, q4_ceil_div(g0, box0)))));
                (void)b1;
                const int32_t t_qpk = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    kb.qsa_prep_kv,
                    {q4_make_tpc_tensor_3d_strided(qsa_qg_va, ::ge::kTpcDtBf16, d.qsa_head_dim, d.qsa_q_heads,
                                                   rows, 2u * d.qsa_head_dim, fused_qkv ? qkv_stride : d.qsa_qg_dim),
                     q4_make_tpc_tensor_3d_strided(qsa_k_va, ::ge::kTpcDtBf16, d.qsa_head_dim, d.qsa_kv_heads,
                                                   rows, d.qsa_head_dim, fused_qkv ? qkv_stride : d.qsa_kv_dim),
                     q4_make_tpc_tensor_2d_strided(qsa_v_va, ::ge::kTpcDtBf16, d.qsa_kv_dim, rows,
                                                   fused_qkv ? qkv_stride : d.qsa_kv_dim),
                     q4_make_tpc_tensor_1d(lw.qsa_q_norm_va, ::ge::kTpcDtBf16, d.qsa_head_dim),
                     q4_make_tpc_tensor_1d(lw.qsa_k_norm_va, ::ge::kTpcDtBf16, d.qsa_head_dim),
                     q4_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
                     q4_make_tpc_tensor_2d(ws.rope_table_va, ::ge::kTpcDtFp32, 128u, d.max_seq),
                     q4_make_tpc_tensor_3d(S.qsa_q, ::ge::kTpcDtBf16, d.qsa_head_dim, d.qsa_q_heads, rows),
                     q4_make_tpc_tensor_2d(k_int4_sent, ::ge::kTpcDtUint8, d.qsa_kv_dim / 2u, total_kv_rows),
                     q4_make_tpc_tensor_2d(k_sc_sent, ::ge::kTpcDtFp32, d.qsa_kv_heads, total_kv_rows),
                     q4_make_tpc_tensor_2d(v_int4_sent, ::ge::kTpcDtUint8, d.qsa_kv_dim / 2u, total_kv_rows),
                     q4_make_tpc_tensor_2d(v_sc_sent, ::ge::kTpcDtFp32, d.qsa_kv_heads, total_kv_rows)},
                    {d.qsa_q_heads, sc_srfs[1], sc_srfs[2], sc_srfs[3], sc_srfs[4],
                     q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off), 0u},
                    {g0, rows, 1u}, {box0, box1, 1u},
                    wait_q | wait_k | wait_v, t_qpk));
                wait_splitkv = SobTracker::tpc_bit(t_qpk);
            } else {
                auto normalize = [&](uint64_t input, uint32_t head_stride, uint32_t row_stride,
                                     uint64_t gamma, uint64_t output, uint32_t heads, uint32_t wait) {
                    const int32_t signal = sob.alloc_tpc();
                    if (ws.head_norm) {
                        auto op = make_tpc_op_1d({}, {}, {}, rows, q4_active_tpcs(rows), wait, signal);
                        op.tpc = ws.head_norm(input, head_stride, row_stride, gamma, output, heads, rows, pos_sent);
                        ops.push_back(std::move(op));
                    } else {
                        ops.push_back(make_tpc_op_nd(
                            kb.megafused_norm_rope_f8,
                            {q4_make_tpc_tensor_3d_strided(input, ::ge::kTpcDtBf16, d.qsa_head_dim, heads,
                                                           rows, head_stride, row_stride),
                             q4_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
                             q4_make_tpc_tensor_1d(gamma, ::ge::kTpcDtBf16, d.qsa_head_dim),
                             q4_make_tpc_tensor_2d(ws.rope_table_va, ::ge::kTpcDtFp32, 128u, d.max_seq),
                             q4_make_tpc_tensor_3d(output, ::ge::kTpcDtBf16, d.qsa_head_dim, heads, rows),
                             dum, dum, dum},
                            {1u, 7u /*norm, rotary, linear output*/, 0u, d.qsa_rotary_dim,
                             q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off)},
                            {heads, rows, 1u}, {1u, std::max(1u, q4_ceil_div(heads * rows, 24u)), 1u},
                            wait, signal));
                    }
                    return signal;
                };
                const int32_t t_qnr = normalize(qsa_qg_va, 2u * d.qsa_head_dim, fused_qkv ? qkv_stride : d.qsa_qg_dim,
                                                lw.qsa_q_norm_va, S.qsa_q, d.qsa_q_heads, wait_q);
                const int32_t t_knr = normalize(qsa_k_va, d.qsa_head_dim, fused_qkv ? qkv_stride : d.qsa_kv_dim,
                                                lw.qsa_k_norm_va, S.qsa_k, d.qsa_kv_heads, wait_k);

                const int32_t t_qk = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    kb.kv_quant_idx,
                    {q4_make_tpc_tensor_2d(S.qsa_k, ::ge::kTpcDtBf16, d.qsa_kv_dim, rows),
                     q4_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
                     q4_make_tpc_tensor_2d(k_int4_sent, ::ge::kTpcDtUint8, d.qsa_kv_dim / 2u, total_kv_rows),
                     q4_make_tpc_tensor_2d(k_sc_sent, ::ge::kTpcDtFp32, d.qsa_kv_heads, total_kv_rows)},
                    scatter.srfs(),
                    {d.qsa_kv_heads, rows, 1u}, {d.qsa_kv_heads, std::max(1u, q4_ceil_div(rows, 24u)), 1u},
                    SobTracker::tpc_bit(t_knr), t_qk));

                const int32_t t_qv = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    kb.kv_quant_idx,
                    {q4_make_tpc_tensor_2d_strided(qsa_v_va, ::ge::kTpcDtBf16, d.qsa_kv_dim, rows,
                                                   fused_qkv ? qkv_stride : d.qsa_kv_dim),
                     q4_make_tpc_tensor_1d(pos_sent, ::ge::kTpcDtInt32, rows),
                     q4_make_tpc_tensor_2d(v_int4_sent, ::ge::kTpcDtUint8, d.qsa_kv_dim / 2u, total_kv_rows),
                     q4_make_tpc_tensor_2d(v_sc_sent, ::ge::kTpcDtFp32, d.qsa_kv_heads, total_kv_rows)},
                    scatter.srfs(),
                    {d.qsa_kv_heads, rows, 1u}, {d.qsa_kv_heads, std::max(1u, q4_ceil_div(rows, 24u)), 1u},
                    wait_v, t_qv));

                wait_splitkv = SobTracker::tpc_bit(t_qnr) | SobTracker::tpc_bit(t_qk) | SobTracker::tpc_bit(t_qv);
            }

            // Optional on-device 4-mode QSA sparse indexer (decode + B==1 verify when weights/workspace supplied)
            if (cfg.use_qsa_sparse_idx &&
                (!verify || (batch == 1u && (plan.index_only || plan.qsa_k_sparse != 0u))) &&
                kb.qsa_sparse_idx.valid() &&
                Qwen4MmeBank::tmpl_ready(mb.qsa_idx_qk) && lw.qsa_idx_qk_proj_va != 0ULL &&
                ws.qsa_idx_scores_va != 0ULL && ws.qsa_idx_gt_bits_va != 0ULL &&
                ws.qsa_idx_eq_bits_va != 0ULL && ws.qsa_idx_tau_meta_va != 0ULL) {
                const uint32_t max_pools = q4_ceil_div(d.max_seq, d.qsa_idx_kpool);
                const uint32_t max_words = q4_ceil_div(max_pools, 32u);
                const int32_t  m_iqk     = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.qsa_idx_qk, S.mixed, lw.qsa_idx_qk_proj_va, S.qsa_idx_qk,
                                          wait_attn_in, m_iqk));
                const uint64_t idx_ring_va = verify
                    ? make_q4_sentinel_va(Qwen4PatchTag::kQsaIdxKRingAddr, static_cast<uint16_t>(li))
                    : lw.qsa_idx_k_ring_va;
                const uint64_t idx_pool_va = verify
                    ? make_q4_sentinel_va(Qwen4PatchTag::kQsaIdxKPoolAddr, static_cast<uint16_t>(li))
                    : lw.qsa_idx_k_pool_va;
                const uint32_t idx_slot_cap = verify ? 1u : d.max_batch;
                auto make_idx_tensors = [&](uint64_t pos_or_len_va) {
                    return std::vector<::ge::BlockTpcTensor>{
                        q4_make_tpc_tensor_2d(S.qsa_idx_qk, ::ge::kTpcDtBf16, d.qsa_idx_qk_dim, rows),
                        q4_make_tpc_tensor_1d(lw.qsa_idx_q_ln_va, ::ge::kTpcDtBf16, d.qsa_idx_head_dim),
                        q4_make_tpc_tensor_1d(lw.qsa_idx_k_ln_va, ::ge::kTpcDtBf16, d.qsa_idx_head_dim),
                        q4_make_tpc_tensor_3d(S.qsa_idx_q_norm, ::ge::kTpcDtBf16, d.qsa_idx_head_dim,
                                              d.qsa_idx_heads, rows),
                        q4_make_tpc_tensor_3d(idx_ring_va, ::ge::kTpcDtBf16, d.qsa_idx_head_dim,
                                              d.qsa_idx_kpool, idx_slot_cap),
                        q4_make_tpc_tensor_3d(idx_pool_va, ::ge::kTpcDtBf16, d.qsa_idx_head_dim,
                                              max_pools, idx_slot_cap),
                        q4_make_tpc_tensor_1d(pos_or_len_va, ::ge::kTpcDtInt32, rows),
                        q4_make_tpc_tensor_1d(slots_sent, ::ge::kTpcDtInt32, rows),
                        q4_make_tpc_tensor_2d(ws.qsa_idx_scores_va, ::ge::kTpcDtBf16, max_pools, rows),
                        q4_make_tpc_tensor_2d(ws.qsa_idx_gt_bits_va, ::ge::kTpcDtUint32, max_words, rows),
                        q4_make_tpc_tensor_2d(ws.qsa_idx_eq_bits_va, ::ge::kTpcDtUint32, max_words, rows),
                        q4_make_tpc_tensor_2d(ws.qsa_idx_tau_meta_va, ::ge::kTpcDtInt32, 4u, rows),
                        q4_make_tpc_tensor_2d(S.qsa_idx_table, ::ge::kTpcDtInt32, d.qsa_idx_topk, rows),
                    };
                };
                const uint32_t idx_splits = std::max(1u, kQwen4DirectDefaultTpcCores / std::min(rows, 24u));
                // B==1 multi-token verify updates consecutive tokens of one sequence: use PREFILL_CHUNK
                // so each TPC owns a distinct 4-token pool with zero k_ring/k_pool write races.
                const uint32_t m0_flags = verify
                    ? (1u /*USE_SLOT_IDS*/ | 2u /*PREFILL_CHUNK*/ | (plan.index_only ? 4u /*SKIP_Q_NORM*/ : 0u))
                    : 1u /*USE_SLOT_IDS*/;
                const uint32_t m0_grid = verify ? (q4_ceil_div(rows, d.qsa_idx_kpool) + 1u) : rows;
                const int32_t  t_im0   = sob.alloc_tpc();
                ops.push_back(make_tpc_op_1d(
                    kb.qsa_sparse_idx, make_idx_tensors(pos_sent),
                    {0u, rows, 1u, d.qsa_idx_topk, d.qsa_idx_tail_pools, m0_flags,
                     q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off),
                     q4_f32_bits(1.0f / static_cast<float>(d.qsa_idx_head_dim))},
                    m0_grid, q4_active_tpcs(m0_grid), SobTracker::mme_bit(m_iqk), t_im0));

                if (plan.index_only) {
                    wait_splitkv |= SobTracker::tpc_bit(t_im0);
                } else {
                    const int32_t t_im1 = sob.alloc_tpc();
                    ops.push_back(make_tpc_op_nd(
                        kb.qsa_sparse_idx, make_idx_tensors(sl_sent),
                        {1u, rows, idx_splits, d.qsa_idx_topk, d.qsa_idx_tail_pools, 1u,
                         q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off),
                         q4_f32_bits(1.0f / static_cast<float>(d.qsa_idx_head_dim))},
                        {idx_splits, rows, 1u}, {1u, 1u, 1u}, SobTracker::tpc_bit(t_im0), t_im1));

                    const int32_t t_im2 = sob.alloc_tpc();
                    ops.push_back(make_tpc_op_1d(
                        kb.qsa_sparse_idx, make_idx_tensors(sl_sent),
                        {2u, rows, 1u, d.qsa_idx_topk, d.qsa_idx_tail_pools, 1u,
                         q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off),
                         q4_f32_bits(1.0f / static_cast<float>(d.qsa_idx_head_dim))},
                        rows, q4_active_tpcs(rows), SobTracker::tpc_bit(t_im1), t_im2));

                    const int32_t t_im3 = sob.alloc_tpc();
                    ops.push_back(make_tpc_op_1d(
                        kb.qsa_sparse_idx, make_idx_tensors(sl_sent),
                        {3u, rows, 1u, d.qsa_idx_topk, d.qsa_idx_tail_pools, 1u,
                         q4_f32_bits(d.rms_norm_eps), q4_f32_bits(d.gemma_w_off),
                         q4_f32_bits(1.0f / static_cast<float>(d.qsa_idx_head_dim))},
                        rows, q4_active_tpcs(rows), SobTracker::tpc_bit(t_im2), t_im3));

                    wait_splitkv |= SobTracker::tpc_bit(t_im3);
                }
            }

            // 24-TPC Full-GQA-8 Direct INT4 Split-KV Decode Attention (+ folded gate + Wave-2A 1-pass short-ctx!)
            const bool     fuse_skv_gate = (cfg.op_diet_row2 || cfg.op_diet_short_qsa) && kb.splitkv_int4_gated.valid();
            const uint32_t num_splits   = (plan.short_qsa && fuse_skv_gate) ? 1u : S.qsa_splits;
            const uint32_t q_per_kv     = d.qsa_q_heads / d.qsa_kv_heads; // 8
            const uint32_t skv_flags    = (cfg.int4_kv_swizzled ? 1u : 0u) | (rows > 1u ? 4u : 0u) |
                                          (fuse_skv_gate ? 16u /*Q4SKV_FLAG_FUSE_GATE*/ : 0u);
            auto make_skv_tensors = [&]() {
                std::vector<::ge::BlockTpcTensor> ts{
                    q4_make_tpc_tensor_3d(S.qsa_q, ::ge::kTpcDtBf16, d.qsa_head_dim, d.qsa_q_heads, rows),
                    q4_make_tpc_tensor_3d(k_int4_sent, ::ge::kTpcDtUint8, d.qsa_head_dim / 2u, d.qsa_kv_heads,
                                          total_kv_rows),
                    q4_make_tpc_tensor_2d(k_sc_sent, ::ge::kTpcDtFp32, d.qsa_kv_heads, total_kv_rows),
                    q4_make_tpc_tensor_3d(v_int4_sent, ::ge::kTpcDtUint8, d.qsa_head_dim / 2u, d.qsa_kv_heads,
                                          total_kv_rows),
                    q4_make_tpc_tensor_2d(v_sc_sent, ::ge::kTpcDtFp32, d.qsa_kv_heads, total_kv_rows),
                    q4_make_tpc_tensor_1d(slots_sent, ::ge::kTpcDtInt32, rows),
                    q4_make_tpc_tensor_1d(sl_sent, ::ge::kTpcDtInt32, rows),
                    q4_make_tpc_tensor_2d(S.qsa_idx_table, ::ge::kTpcDtInt32, d.qsa_idx_topk, rows),
                    q4_make_tpc_tensor_3d(S.qsa_attn_out, ::ge::kTpcDtBf16, d.qsa_head_dim, d.qsa_q_heads, rows),
                    q4_make_tpc_tensor_4d(S.qsa_out_part, ::ge::kTpcDtFp32, d.qsa_head_dim, num_splits,
                                          d.qsa_q_heads, rows),
                    q4_make_tpc_tensor_3d(S.qsa_m_part, ::ge::kTpcDtFp32, num_splits, d.qsa_q_heads, rows),
                    q4_make_tpc_tensor_3d(S.qsa_l_part, ::ge::kTpcDtFp32, num_splits, d.qsa_q_heads, rows),
                };
                if (fuse_skv_gate) {
                    ts.push_back(q4_make_tpc_tensor_2d_strided(
                        qsa_qg_va, ::ge::kTpcDtBf16, d.qsa_qg_dim, rows,
                        fused_qkv ? qkv_stride : d.qsa_qg_dim));
                }
                return ts;
            };
            const Qwen4KernelEntry& skv_kern = fuse_skv_gate ? kb.splitkv_int4_gated : kb.splitkv_int4;

            const int32_t t_skv0 = sob.alloc_tpc();
            ops.push_back(make_tpc_op_nd(
                skv_kern, make_skv_tensors(),
                {q4_f32_bits(d.qsa_softmax_scale), 0u /*mode=0*/, num_splits, q_per_kv,
                 srf_ring_off, srf_k_sparse, skv_flags},
                {d.qsa_kv_heads, num_splits, rows}, {1u, 1u, 1u}, wait_splitkv, t_skv0));

            uint32_t wait_attn_out = SobTracker::tpc_bit(t_skv0);
            if (num_splits > 1u) {
                const int32_t t_skv1 = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    skv_kern, make_skv_tensors(),
                    {q4_f32_bits(d.qsa_softmax_scale), 1u /*mode=1 LSE finalize*/, num_splits, q_per_kv,
                     srf_ring_off, srf_k_sparse, skv_flags},
                    {d.qsa_q_heads, 1u, rows}, {1u, 1u, 1u}, wait_attn_out, t_skv1));
                wait_attn_out = SobTracker::tpc_bit(t_skv1);
            }

            uint32_t wait_qsa_o_in = wait_attn_out;
            if (!fuse_skv_gate) {
                // Attention Output Sigmoid Gate (`gate_mode = 2` interleaved per-head `[Q_h, gate_h]`)
                const int32_t t_sig = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    kb.sigmoid_mul,
                    {q4_make_tpc_tensor_2d(S.qsa_attn_out, ::ge::kTpcDtBf16, d.qsa_q_dim, rows),
                     q4_make_tpc_tensor_2d_strided(qsa_qg_va, ::ge::kTpcDtBf16, d.qsa_qg_dim, rows,
                                                   fused_qkv ? qkv_stride : d.qsa_qg_dim),
                     q4_make_tpc_tensor_2d(S.qsa_attn_out, ::ge::kTpcDtBf16, d.qsa_q_dim, rows)},
                    {2u /*gate_mode=interleaved_per_head*/, d.qsa_head_dim},
                    {d.qsa_q_dim / 128u, rows, 1u},
                    {std::max(1u, q4_ceil_div((d.qsa_q_dim / 128u) * rows, kQwen4DirectDefaultTpcCores)), 1u, 1u},
                    wait_attn_out, t_sig));
                wait_qsa_o_in = SobTracker::tpc_bit(t_sig);
            }

            if (use_df8 && lw.qsa_o_sc != 0ULL && Qwen4MmeBank::tmpl_ready(mb.qsa_o_f8)) {
                const int32_t t_oq = emit_quant_f8(ops, sob, kb, ws, S.qsa_attn_out, S.gdn_out_f8, S.gdn_out_sc,
                                                   d.qsa_q_dim, rows, wait_qsa_o_in);
                const int32_t m_qo = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.qsa_o_f8, S.gdn_out_f8, lw.qsa_o_va, S.sub_out,
                                          SobTracker::tpc_bit(t_oq), m_qo));
                const int32_t t_osc = emit_dense_post_scale(ops, sob, kb, ws, S.sub_out, lw.qsa_o_sc,
                                                            S.gdn_out_sc, d.hidden_size, rows,
                                                            cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_qo));
                wait_sub_out = SobTracker::tpc_bit(t_osc);
            } else {
                const int32_t m_qo = sob.alloc_mme();
                ops.push_back(make_mme_op(&mb.qsa_o, S.qsa_attn_out, lw.qsa_o_va, S.sub_out,
                                          wait_qsa_o_in, m_qo));
                wait_sub_out = SobTracker::mme_bit(m_qo);
            }
        }

        // ---- C. Attention HC Post + MLP Grouped GemmaRMSNorm (24-TPC Mega-Post) ----
        const uint32_t wait_mlp_norm = emit_mega_post_norm(
            ops, sob, rows, /*sh_mode=*/0u, ws.dummy_va, lw.mlp_hc.hc_norm,
            /*fuse_next_norm=*/true, wait_sub_out | wait_attn_inj, d, S, kb, ws, combined(lw.attn_hc));

        // ---- D. MLP HC Pre-Mix ----
        const auto [wait_mlp_in, wait_mlp_inj] = emit_hc_pre_mix(
            ops, sob, rows, /*compute_inj=*/true, wait_mlp_norm, d, cfg, S, kb, mb, lw.mlp_hc, ws);

        // ---- E. MoE FFN (Router || Shared Expert || Native FP8-MAC Per-Route MoE) ----
        const bool sh_df8 = use_df8 && lw.sh_gate_up_sc != 0ULL && lw.sh_down_sc != 0ULL &&
                            Qwen4MmeBank::tmpl_ready(mb.sh_gate_up_f8) &&
                            Qwen4MmeBank::tmpl_ready(mb.sh_down_f8);
        const bool joint = !sh_df8 &&
                           lw.sh_gate_up_va == lw.router_w_va + 2ULL * d.hidden_size * d.moe_num_experts &&
                           Qwen4MmeBank::tmpl_ready(mb.router_shared);
        const uint32_t joint_stride = d.moe_num_experts + 2u * d.shared_inter;
        const uint64_t logits = joint ? S.gdn_qkvz : S.router_logits;
        const uint64_t shared = joint ? logits + 2ULL * d.moe_num_experts : S.sh_gu_out;

        uint32_t wait_routed_in = 0u;
        uint32_t wait_sh_done   = 0u;
        const bool use_op9_layer = (op9_sess != nullptr && op9_sess->valid() && !sh_df8);
        const uint64_t router_topk_dst_va =
            (use_op9_layer && !op9_sess->is_dedup && op9_sess->layer_topk_ids_va)
                ? op9_sess->layer_topk_ids_va(li)
                : S.topk_ids;
        const bool use_row3_prep = cfg.op_diet_row3 && kb.moe_prep.valid() &&
                                   d.moe_num_experts == 256u && d.moe_topk == 8u;

        if (sh_df8) {
            // Q1 Dense-FP8 MoE Preamble: quant S.mixed ONCE (shared by sh_gate_up_f8 AND routed GU!)
            const int32_t m_rtr = sob.alloc_mme();
            ops.push_back(make_mme_op(&mb.router, S.mixed, lw.router_w_va, logits, wait_mlp_in, m_rtr));
            const int32_t t_xq = emit_quant_f8(ops, sob, kb, ws, S.mixed, S.mixed_f8, S.mixed_sc,
                                               d.hidden_size, rows, wait_mlp_in);
            const int32_t m_shgu = sob.alloc_mme();
            ops.push_back(make_mme_op(&mb.sh_gate_up_f8, S.mixed_f8, lw.sh_gate_up_va, shared,
                                      SobTracker::tpc_bit(t_xq), m_shgu));
            const int32_t t_shsc = emit_dense_post_scale(ops, sob, kb, ws, shared, lw.sh_gate_up_sc,
                                                         S.mixed_sc, 2u * d.shared_inter, rows,
                                                         cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_shgu));
            uint32_t wait_sh_dn_in = 0u;
            if (use_row3_prep) {
                // Row 3 (dense FP8 variant, -40 ops): fused router top-8 + shared SwiGLU->FP8!
                const int32_t t_mp = sob.alloc_tpc();
                auto op = make_tpc_op_nd(
                    kb.moe_prep,
                    {q4_make_tpc_tensor_2d(logits, ::ge::kTpcDtBf16, d.moe_num_experts, rows),
                     q4_make_tpc_tensor_2d(shared, ::ge::kTpcDtBf16, 2u * d.shared_inter, rows),
                     dum,
                     q4_make_tpc_tensor_2d(S.topk_ids, ::ge::kTpcDtInt32, d.moe_topk, rows),
                     q4_make_tpc_tensor_2d(S.topk_weights, ::ge::kTpcDtFp32, d.moe_topk, rows),
                     dum,
                     q4_make_tpc_tensor_2d(S.sh_act_f8, ::ge::kTpcDtUint8, d.shared_inter, rows),
                     q4_make_tpc_tensor_1d(S.sh_act_sc, ::ge::kTpcDtFp32, rows),
                     dum, dum},
                    {d.hidden_size, d.shared_inter, rows, 3u /*SH_F8 | SKIP_QUANT*/, q4_f32_bits(d.routed_scale)},
                    {2u, rows, 1u}, {1u, std::max(1u, q4_ceil_div(2u * rows, kQwen4DirectDefaultTpcCores)), 1u},
                    SobTracker::mme_bit(m_rtr) | SobTracker::tpc_bit(t_shsc), t_mp);
                op.tpc.small_vlm = false;
                ops.push_back(std::move(op));
                wait_routed_in = SobTracker::tpc_bit(t_xq) | SobTracker::tpc_bit(t_mp);
                wait_sh_dn_in  = SobTracker::tpc_bit(t_mp);
            } else {
                const int32_t t_topk = sob.alloc_tpc();
                ops.push_back(make_tpc_op_1d(
                    kb.router_topk_fast,
                    {q4_make_tpc_tensor_2d(logits, ::ge::kTpcDtBf16, d.moe_num_experts, rows),
                     q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtFp32, d.moe_num_experts),
                     q4_make_tpc_tensor_2d(S.topk_ids, ::ge::kTpcDtInt32, d.moe_topk, rows),
                     q4_make_tpc_tensor_2d(S.topk_weights, ::ge::kTpcDtFp32, d.moe_topk, rows),
                     q4_make_tpc_tensor_1d(S.expert_hist, ::ge::kTpcDtInt32, d.moe_num_experts)},
                    {d.moe_topk, 0u, 1u, 0u, q4_f32_bits(d.routed_scale), 0u, 0u, 0u},
                    rows, q4_active_tpcs(rows), SobTracker::mme_bit(m_rtr), t_topk));
                const int32_t t_shsw = sob.alloc_tpc();
                auto swop = make_tpc_op_1d(
                    kb.slim_swiglu_f8,
                    {q4_make_tpc_tensor_2d(shared, ::ge::kTpcDtBf16, 2u * d.shared_inter, rows),
                     dum,
                     q4_make_tpc_tensor_2d(S.sh_act_f8, ::ge::kTpcDtUint8, d.shared_inter, rows),
                     q4_make_tpc_tensor_1d(S.sh_act_sc, ::ge::kTpcDtFp32, rows)},
                    {0u /*SwiGLU->FP8*/, q4_f32_bits(d.swiglu_limit), q4_f32_bits(1.0f), q4_f32_bits(0.0f), rows},
                    rows, q4_active_tpcs(rows), SobTracker::tpc_bit(t_shsc), t_shsw);
                swop.tpc.small_vlm = false;
                ops.push_back(std::move(swop));
                wait_routed_in = SobTracker::tpc_bit(t_xq) | SobTracker::tpc_bit(t_topk);
                wait_sh_dn_in  = SobTracker::tpc_bit(t_shsw);
            }
            const int32_t m_shdn = sob.alloc_mme();
            ops.push_back(make_mme_op(&mb.sh_down_f8, S.sh_act_f8, lw.sh_down_va, S.sh_out,
                                      wait_sh_dn_in, m_shdn));
            const int32_t t_shdsc = emit_dense_post_scale(ops, sob, kb, ws, S.sh_out, lw.sh_down_sc,
                                                          S.sh_act_sc, d.hidden_size, rows,
                                                          cfg.dense_fp8_per_channel, SobTracker::mme_bit(m_shdn));
            wait_sh_done = SobTracker::tpc_bit(t_shdsc);
        } else {
            const int32_t m_rtr  = sob.alloc_mme();
            const int32_t m_shgu = joint ? m_rtr : sob.alloc_mme();
            ops.push_back(make_mme_op(joint ? &mb.router_shared : &mb.router, S.mixed, lw.router_w_va,
                                      logits, wait_mlp_in, m_rtr));
            if (!joint)
                ops.push_back(make_mme_op(&mb.sh_gate_up, S.mixed, lw.sh_gate_up_va, shared, wait_mlp_in, m_shgu));

            uint32_t wait_sh_dn_in = 0u;
            if (use_row3_prep) {
                // Row 3 (-80 ops across 40 layers): combined router top-8 + shared SwiGLU + mixed FP8 quant!
                const int32_t t_mp = sob.alloc_tpc();
                auto op = make_tpc_op_nd(
                    kb.moe_prep,
                    {q4_make_tpc_tensor_2d_strided(logits, ::ge::kTpcDtBf16, d.moe_num_experts, rows,
                                                   joint ? joint_stride : d.moe_num_experts),
                     q4_make_tpc_tensor_2d_strided(shared, ::ge::kTpcDtBf16, 2u * d.shared_inter, rows,
                                                   joint ? joint_stride : 2u * d.shared_inter),
                     q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, rows),
                     q4_make_tpc_tensor_2d(router_topk_dst_va, ::ge::kTpcDtInt32, d.moe_topk, rows),
                     q4_make_tpc_tensor_2d(S.topk_weights, ::ge::kTpcDtFp32, d.moe_topk, rows),
                     q4_make_tpc_tensor_2d(S.sh_act_bf16, ::ge::kTpcDtBf16, d.shared_inter, rows),
                     dum, dum,
                     q4_make_tpc_tensor_2d(S.mixed_f8, ::ge::kTpcDtUint8, d.hidden_size, rows),
                     q4_make_tpc_tensor_1d(S.mixed_sc, ::ge::kTpcDtFp32, rows)},
                    {d.hidden_size, d.shared_inter, rows, 0u, q4_f32_bits(d.routed_scale)},
                    {3u, rows, 1u}, {1u, std::max(1u, q4_ceil_div(3u * rows, kQwen4DirectDefaultTpcCores)), 1u},
                    SobTracker::mme_bit(m_rtr) | SobTracker::mme_bit(m_shgu), t_mp);
                op.tpc.small_vlm = false;
                ops.push_back(std::move(op));
                wait_routed_in = SobTracker::tpc_bit(t_mp);
                wait_sh_dn_in  = SobTracker::tpc_bit(t_mp);
            } else {
                // Dynamic FP8_143 quant of `S.mixed` overlapped with router + sh_gate_up MMEs!
                const int32_t t_xq = sob.alloc_tpc();
                ops.push_back(make_tpc_op_1d(
                    kb.slim_swiglu_f8,
                    {q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, rows),
                     dum,
                     q4_make_tpc_tensor_2d(S.mixed_f8, ::ge::kTpcDtUint8, d.hidden_size, rows),
                     q4_make_tpc_tensor_1d(S.mixed_sc, ::ge::kTpcDtFp32, rows)},
                    {2u /*QuantOnly*/, 0u, 0u, 0u, rows},
                    rows, q4_active_tpcs(rows), wait_mlp_in, t_xq));

                // Top-8 Softmax Router (`banz_moe_router_topk_fast_bf16`)
                const int32_t t_topk = sob.alloc_tpc();
                ops.push_back(make_tpc_op_1d(
                    kb.router_topk_fast,
                    {q4_make_tpc_tensor_2d_strided(logits, ::ge::kTpcDtBf16, d.moe_num_experts, rows,
                                                   joint ? joint_stride : d.moe_num_experts),
                     q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtFp32, d.moe_num_experts),
                     q4_make_tpc_tensor_2d(router_topk_dst_va, ::ge::kTpcDtInt32, d.moe_topk, rows),
                     q4_make_tpc_tensor_2d(S.topk_weights, ::ge::kTpcDtFp32, d.moe_topk, rows),
                     q4_make_tpc_tensor_1d(S.expert_hist, ::ge::kTpcDtInt32, d.moe_num_experts)},
                    {d.moe_topk, 0u /*softmax*/, 1u /*renorm*/, 0u /*no bias*/,
                     q4_f32_bits(d.routed_scale), 0u /*parallel topk*/, 0u, 0u},
                    rows, q4_active_tpcs(rows), SobTracker::mme_bit(m_rtr), t_topk));

                // Shared Expert SwiGLU -> BF16 (matching BF16 mb.sh_down MME!)
                const int32_t t_shsw = sob.alloc_tpc();
                {
                    const uint32_t g0 = std::max(1u, d.shared_inter / 128u); // 4
                    const uint32_t b1 = std::max(1u, q4_ceil_div(rows, std::max(1u, kQwen4DirectDefaultTpcCores / g0)));
                    ops.push_back(make_tpc_op_nd(
                        kb.swiglu_bf16,
                        {q4_make_tpc_tensor_2d_strided(shared, ::ge::kTpcDtBf16, 2u * d.shared_inter, rows,
                                                       joint ? joint_stride : 2u * d.shared_inter),
                         q4_make_tpc_tensor_2d(S.sh_act_bf16, ::ge::kTpcDtBf16, d.shared_inter, rows)},
                        {q4_f32_bits(1.0f), q4_f32_bits(0.0f), q4_f32_bits(0.0f), 0u},
                        {g0, rows, 1u}, {1u, b1, 1u}, SobTracker::mme_bit(m_shgu), t_shsw));
                }
                wait_routed_in = SobTracker::tpc_bit(t_xq) | SobTracker::tpc_bit(t_topk);
                wait_sh_dn_in  = SobTracker::tpc_bit(t_shsw);
            }

            const int32_t m_shdn = sob.alloc_mme();
            ops.push_back(make_mme_op(&mb.sh_down, S.sh_act_bf16, lw.sh_down_va, S.sh_out,
                                      wait_sh_dn_in, m_shdn));
            wait_sh_done = SobTracker::mme_bit(m_shdn);
        }

        // Routed MoE: Wave-2B/3 Rescaled-FP8 2-MME (`kWaveMmeOp9`) OR native TPC FP8-MAC
        const bool     fuse_next  = Qwen4Topology::can_fuse_next_norm(li);
        const uint64_t next_gamma = (li + 1u < d.num_layers)
                                        ? layers[li + 1u].attn_hc.hc_norm
                                        : ws.final_hc.hc_norm;
        uint32_t wait_moe_routed = 0u;
        bool     fuse_epi        = false;
        bool     op9_did_post    = false;
        if (use_op9_layer) {
            Qwen4DirectOp9EpilogueInfo epi{};
            epi.sh_gate_w_va   = lw.sh_expert_gate_va;
            epi.next_gamma_va  = next_gamma;
            epi.wait_sh_done   = wait_sh_done;
            epi.wait_mlp_inj   = wait_mlp_inj;
            epi.fuse_next_norm = fuse_next;
            epi.combined_inj   = combined(lw.mlp_hc);
            wait_moe_routed = op9_sess->emit_layer(li, ops, sob, wait_routed_in, S, epi);
            if (wait_moe_routed == 0u) return {};
            op9_did_post = op9_sess->fused_epilogue;
            fuse_epi = false; // `dn_scale_scatter` wrote `S.sub_out` (or `op9_epilogue` finished full post+norm).
        } else {
        const uint32_t num_routes = rows * d.moe_topk;
        const bool use_ht_dedup = cfg.moe_halftile_dedup &&
                                  kb.prmoe_gu_htdedup.valid() && kb.prmoe_dn_htdedup.valid() &&
                                  rows >= 2u && num_routes <= 256u &&
                                  d.moe_num_experts <= 512u &&
                                  d.moe_inter == 512u && d.hidden_size == 2048u;
        if (use_ht_dedup) {
            // Wave-4: Half-Tile Deduped GU (1 MiB/item, 2*U across 24 TPCs) +
            // Paired 512-Col Deduped Down with Inline Bit-Exact VLM FP8 Quant (256 KiB/item, 4*U across 24 TPCs).
            // ZERO extra ops and ZERO extra barriers vs baseline!
            const uint32_t ht_flags =
                ((d.moe_topk == 8u) ? 0x01u : 0x00u) | (kQwen4DirectDefaultTpcCores << 8u);
            const int32_t t_rgu = sob.alloc_tpc();
            ops.push_back(make_tpc_op_1d(
                kb.prmoe_gu_htdedup,
                {q4_make_tpc_tensor_2d(S.mixed_f8, ::ge::kTpcDtUint8, d.hidden_size, rows),
                 q4_make_tpc_tensor_3d(lw.w_gate_up_f8_va, ::ge::kTpcDtUint8,
                                       2u * d.moe_inter, d.hidden_size, d.moe_num_experts),
                 q4_make_tpc_tensor_3d(lw.s_gate_up_f32_va, ::ge::kTpcDtFp32,
                                       (2u * d.moe_inter) / 128u, d.hidden_size / 128u, d.moe_num_experts),
                 q4_make_tpc_tensor_1d(S.topk_ids, ::ge::kTpcDtInt32, num_routes),
                 q4_make_tpc_tensor_1d(ws.route_tok_const_va, ::ge::kTpcDtInt32, num_routes),
                 q4_make_tpc_tensor_1d(S.mixed_sc, ::ge::kTpcDtFp32, rows),
                 q4_make_tpc_tensor_2d(S.routed_mid_f32, ::ge::kTpcDtFp32, d.moe_inter, num_routes),
                 q4_make_tpc_tensor_2d(S.routed_mid_hmax, ::ge::kTpcDtFp32, d.moe_inter / 256u, num_routes)},
                {num_routes, ht_flags, q4_f32_bits(1.0f), 1u /*use_dyn_xscale*/,
                 q4_f32_bits(d.swiglu_limit)},
                kQwen4DirectDefaultTpcCores, kQwen4DirectDefaultTpcCores,
                wait_routed_in, t_rgu));
            ops.back().tpc.small_vlm = false;

            const int32_t t_rdn = sob.alloc_tpc();
            ops.push_back(make_tpc_op_1d(
                kb.prmoe_dn_htdedup,
                {q4_make_tpc_tensor_2d(S.routed_mid_f32, ::ge::kTpcDtFp32, d.moe_inter, num_routes),
                 q4_make_tpc_tensor_2d(S.routed_mid_hmax, ::ge::kTpcDtFp32, d.moe_inter / 256u, num_routes),
                 q4_make_tpc_tensor_3d(lw.w_down_f8_va, ::ge::kTpcDtUint8,
                                       d.hidden_size, d.moe_inter, d.moe_num_experts),
                 q4_make_tpc_tensor_3d(lw.s_down_f32_va, ::ge::kTpcDtFp32,
                                       d.hidden_size / 128u, d.moe_inter / 128u, d.moe_num_experts),
                 q4_make_tpc_tensor_1d(S.topk_ids, ::ge::kTpcDtInt32, num_routes),
                 q4_make_tpc_tensor_1d(ws.route_tok_const_va, ::ge::kTpcDtInt32, num_routes),
                 q4_make_tpc_tensor_2d(S.routed_dn_out, ::ge::kTpcDtBf16, d.hidden_size, num_routes)},
                {num_routes, rows, ht_flags},
                kQwen4DirectDefaultTpcCores, kQwen4DirectDefaultTpcCores,
                SobTracker::tpc_bit(t_rgu), t_rdn));
            ops.back().tpc.small_vlm = false;
            wait_moe_routed = SobTracker::tpc_bit(t_rdn);
            fuse_epi = kb.moe_epilogue.valid();
            if (!fuse_epi) {
                const int32_t t_msum = sob.alloc_tpc();
                ops.push_back(make_tpc_op_nd(
                    kb.hc_ops,
                    {q4_make_tpc_tensor_3d(S.routed_dn_out, ::ge::kTpcDtBf16, d.hidden_size, d.moe_topk, rows),
                     q4_make_tpc_tensor_2d(S.topk_weights, ::ge::kTpcDtFp32, d.moe_topk, rows),
                     dum,
                     q4_make_tpc_tensor_2d(S.sub_out, ::ge::kTpcDtBf16, d.hidden_size, rows)},
                    {6u /*moe_weighted_sum*/, d.moe_topk, q4_f32_bits(1.0f)},
                    {d.hidden_size / 128u, rows, 1u},
                    {std::max(1u, q4_ceil_div((d.hidden_size / 128u) * rows, kQwen4DirectDefaultTpcCores)), 1u, 1u},
                    wait_moe_routed, t_msum));
                wait_moe_routed = SobTracker::tpc_bit(t_msum);
            }
        } else {
        const uint32_t rbank      = li & 1u;
        const Qwen4KernelEntry& p3_gu_cand =
            (cfg.p3_grp_moe_max_grp == 2u && kb.prmoe_gu_grp2_c2.valid())
                ? kb.prmoe_gu_grp2_c2
                : (kb.prmoe_gu_grp_c2.valid() ? kb.prmoe_gu_grp_c2 : kb.prmoe_gu_grp2_c2);
        const bool use_p3_gu_grp = cfg.p3_grp_moe && p3_gu_cand.valid() &&
                                   rows >= 2u && num_routes <= 256u &&
                                   d.moe_num_experts <= 512u && d.moe_inter <= 1024u;
        const uint32_t gu_flags = use_p3_gu_grp ? (0x20u | (kQwen4DirectDefaultTpcCores << 8u)) : 0u;
        const uint32_t gu_grid  = use_p3_gu_grp ? kQwen4DirectDefaultTpcCores : num_routes;
        const uint32_t gu_tpcs  = use_p3_gu_grp ? kQwen4DirectDefaultTpcCores : q4_active_tpcs(num_routes);
        const int32_t  t_rgu    = sob.alloc_tpc();
        ops.push_back(make_tpc_op_1d(
            use_p3_gu_grp ? p3_gu_cand : kb.prmoe_gu_swiglu_fp8,
            {q4_make_tpc_tensor_2d(S.mixed_f8, ::ge::kTpcDtUint8, d.hidden_size, rows),
             q4_make_tpc_tensor_3d(lw.w_gate_up_f8_va, ::ge::kTpcDtUint8,
                                   2u * d.moe_inter, d.hidden_size, d.moe_num_experts),
             q4_make_tpc_tensor_3d(lw.s_gate_up_f32_va, ::ge::kTpcDtFp32,
                                   (2u * d.moe_inter) / 128u, d.hidden_size / 128u, d.moe_num_experts),
             q4_make_tpc_tensor_1d(S.topk_ids, ::ge::kTpcDtInt32, num_routes),
             q4_make_tpc_tensor_1d(ws.route_tok_const_va, ::ge::kTpcDtInt32, num_routes),
             q4_make_tpc_tensor_1d(S.mixed_sc, ::ge::kTpcDtFp32, rows),
             q4_make_tpc_tensor_2d(S.routed_mid_f8[rbank], ::ge::kTpcDtUint8, d.moe_inter, num_routes),
             q4_make_tpc_tensor_1d(S.routed_mid_sc[rbank], ::ge::kTpcDtFp32, num_routes)},
            {num_routes, gu_flags, q4_f32_bits(1.0f), 1u /*use_dyn_xscale*/,
             q4_f32_bits(d.swiglu_limit)},
            gu_grid, gu_tpcs,
            wait_routed_in, t_rgu));

        ops.back().tpc.small_vlm = false;
        // Opt-in Phase 3 SLM-sorted grouped down handles R<=256 in 1 launch (grid {8,3,1}, flags=0x320).
        // Q3 opt-in 0-ULP register-only 2-token reuse down (`reg2_t8`) handles R<=128 (grid {8,3,1}, flags=0x320).
        const bool p3_dn_grp = cfg.p3_grp_moe && kb.prmoe_dn_grp_c2.valid() &&
                               rows >= 2u && num_routes <= 256u && d.moe_num_experts <= 512u;
        const bool reg2_dn   = !p3_dn_grp && cfg.reg2_down && kb.reg2_t8.valid() &&
                               rows >= 2u && num_routes <= 128u &&
                               d.hidden_size == 2048u && d.moe_inter == 512u;
        const bool dedup = !p3_dn_grp && !reg2_dn && rows >= 16 && cfg.dedup_moe && kb.dedup_t8.valid();
        const bool paired = !p3_dn_grp && !reg2_dn && !dedup && rows >= 2 && kb.paired_down.valid() &&
                            d.hidden_size == 2048 && d.moe_inter == 512;
        const bool accumulate = !p3_dn_grp && !reg2_dn && !paired && !dedup && rows <= 16;
        fuse_epi = !accumulate && kb.moe_epilogue.valid();
        const auto& down = p3_dn_grp ? kb.prmoe_dn_grp_c2
                         : reg2_dn   ? kb.reg2_t8
                         : dedup     ? kb.dedup_t8
                         : paired    ? kb.paired_down
                                     : kb.prmoe_f8mac_fast;
        for (uint32_t offset = 0; offset < num_routes; ) {
            const uint32_t count = dedup ? std::min(128u, num_routes - offset) : num_routes;
            const uint32_t columns = d.hidden_size / (paired ? 512u : 256u);
            const uint32_t workers = std::max(1u, kQwen4DirectDefaultTpcCores / columns);
            const bool worker_mode = p3_dn_grp || reg2_dn || dedup;
            const uint32_t flags = worker_mode ? (0x20u | (workers << 8u)) : 0u;
            const uint64_t output = accumulate ? S.sub_out : S.routed_dn_out + 2ULL * offset * d.hidden_size;
            const int32_t signal = sob.alloc_tpc();
            ops.push_back(make_tpc_op_nd(down,
                {q4_make_tpc_tensor_2d(S.routed_mid_f8[rbank] + uint64_t(offset) * d.moe_inter,
                                       ::ge::kTpcDtUint8, d.moe_inter, count),
                 q4_make_tpc_tensor_3d(lw.w_down_f8_va, ::ge::kTpcDtUint8,
                                       d.hidden_size, d.moe_inter, d.moe_num_experts),
                 q4_make_tpc_tensor_3d(lw.s_down_f32_va, ::ge::kTpcDtFp32,
                                       d.hidden_size / 128u, d.moe_inter / 128u, d.moe_num_experts),
                 q4_make_tpc_tensor_1d(S.topk_ids + offset * 4ULL, ::ge::kTpcDtInt32, count),
                 q4_make_tpc_tensor_1d(ws.route_tok_const_va + offset * 4ULL, ::ge::kTpcDtInt32, count),
                 q4_make_tpc_tensor_1d(S.topk_weights + offset * 4ULL, ::ge::kTpcDtFp32, count),
                 q4_make_tpc_tensor_2d(output, ::ge::kTpcDtBf16, d.hidden_size, accumulate ? rows : count),
                 q4_make_tpc_tensor_1d(S.routed_mid_sc[rbank] + offset * 4ULL, ::ge::kTpcDtFp32, count)},
                {count, rows, 1u, uint32_t(accumulate), uint32_t(accumulate), flags, q4_f32_bits(1.0f), 1u},
                {columns, worker_mode ? workers : accumulate ? 1u : count, 1u},
                {1u, worker_mode || accumulate ? 1u : q4_ceil_div(count, workers), 1u},
                SobTracker::tpc_bit(t_rgu), signal));
            ops.back().tpc.small_vlm = false;
            wait_moe_routed |= SobTracker::tpc_bit(signal);
            offset += count;
        }

        if (!accumulate && !fuse_epi) {
            const int32_t t_msum = sob.alloc_tpc();
            ops.push_back(make_tpc_op_nd(
                kb.hc_ops,
                {q4_make_tpc_tensor_3d(S.routed_dn_out, ::ge::kTpcDtBf16, d.hidden_size, d.moe_topk, rows),
                 q4_make_tpc_tensor_2d(S.topk_weights, ::ge::kTpcDtFp32, d.moe_topk, rows),
                 dum,
                 q4_make_tpc_tensor_2d(S.sub_out, ::ge::kTpcDtBf16, d.hidden_size, rows)},
                {6u /*moe_weighted_sum*/, d.moe_topk, q4_f32_bits(1.0f)},
                {d.hidden_size / 128u, rows, 1u},
                {std::max(1u, q4_ceil_div((d.hidden_size / 128u) * rows, kQwen4DirectDefaultTpcCores)), 1u, 1u},
                wait_moe_routed, t_msum));
            wait_moe_routed = SobTracker::tpc_bit(t_msum);
        }
        }
        }

        // ---- F. Fused Gated Shared Add + MLP HC Post + Next-Layer Grouped RMSNorm ----
        if (op9_did_post) {
            wait_layer_ready = wait_moe_routed;
        } else {
            wait_layer_ready = emit_mega_post_norm(
                ops, sob, rows, /*sh_mode=*/1u /*gated shared add*/, lw.sh_expert_gate_va, next_gamma,
                fuse_next, wait_moe_routed | wait_sh_done | wait_mlp_inj, d, S, kb, ws,
                combined(lw.mlp_hc), fuse_epi);
        }

        // The fifth tap completes the context input. All following projections
        // use disjoint persistent scratch. Consume each MME pair before SOB reuse.
        if (plan.ingest_taps && li == 36) {
            const auto fc = sob.alloc_mme();
            ops.push_back(make_mme_op(&mb.tap_projection, ws.tap_va, ws.tap_weight, ws.tap_projected,
                                      wait_layer_ready, fc));
            const auto norm = sob.alloc_tpc();
            auto emit = [&](::ge::TpcLaunchParams params, uint32_t wait, int32_t signal) {
                auto op = make_tpc_op_1d({}, {}, {}, 1, 1, wait, signal);
                op.tpc = std::move(params);
                ops.push_back(std::move(op));
            };
            emit(ws.context_norm(rows), SobTracker::mme_bit(fc), norm);
            int32_t prev_store = -1;
            int32_t prev2_store = -1;
            for (uint32_t i = 0; i < ws.context.size(); ++i) {
                const auto& c = ws.context[i];
                const uint32_t mme_wait = (prev2_store >= 0)
                    ? SobTracker::tpc_bit(prev2_store)
                    : SobTracker::tpc_bit(norm);
                const bool use_packed_kv = cfg.op_diet_row4 && c.kv_packed != 0ULL && c.kv_out != 0ULL &&
                                           Qwen4MmeBank::tmpl_ready(mb.qsa_kv) &&
                                           static_cast<bool>(ws.context_store_ex);
                uint32_t kv_wait = 0u;
                if (use_packed_kv) {
                    // Row 4 (-5 MME ops): packed 512-col DF2 context K/V projection!
                    const auto kv = sob.alloc_mme();
                    ops.push_back(make_mme_op(&mb.qsa_kv, ws.tap_normalized, c.kv_packed, c.kv_out, mme_wait, kv));
                    kv_wait = SobTracker::mme_bit(kv);
                } else {
                    const auto k = sob.alloc_mme(), v = sob.alloc_mme();
                    ops.push_back(make_mme_op(&mb.router, ws.tap_normalized, c.key, c.key_out, mme_wait, k));
                    ops.push_back(make_mme_op(&mb.router, ws.tap_normalized, c.value, c.value_out, mme_wait, v));
                    kv_wait = SobTracker::mme_bit(k) | SobTracker::mme_bit(v);
                }
                auto stores = (plan.df2_ring_per_slot && ws.context_store_per_slot)
                    ? ws.context_store_per_slot(i, rows, use_packed_kv)
                    : (use_packed_kv
                        ? ws.context_store_ex(i, rows, batch == 1, true)
                        : ws.context_store(i, rows, batch == 1));
                if (stores.empty() || stores.size() > 4) return {};
                uint32_t wait = kv_wait | ((prev_store >= 0) ? SobTracker::tpc_bit(prev_store) : 0u);
                int32_t last_sig = -1;
                for (size_t j = 0; j < stores.size(); ++j) {
                    last_sig = sob.alloc_tpc();
                    emit(std::move(stores[j]), wait, last_sig);
                    wait = SobTracker::tpc_bit(last_sig);
                }
                prev2_store = prev_store;
                prev_store = last_sig;
            }
            if (prev_store >= 0) {
                wait_layer_ready = SobTracker::tpc_bit(prev_store);
            }
        }
    }

    // ---- Epilogue: Final HC Pre-Mix (no w_inj) + LM Head MME (`2048 -> 248320`) ----
    const auto [wait_lm_in, unused_inj] = emit_hc_pre_mix(
        ops, sob, rows, /*compute_inj=*/false, wait_layer_ready, d, cfg, S, kb, mb, ws.final_hc, ws);
    (void)unused_inj;

    const bool use_lm_fp8 = ws.lm_head_w_f8_va != 0ULL && kb.slim_swiglu_f8.valid() &&
                            Qwen4MmeBank::tmpl_ready(mb.lm_head_f8);
    const bool has_tail_sampler = plan.greedy || plan.row_sampled;
    const int32_t lm_signal = has_tail_sampler ? sob.alloc_mme() : -1;
    if (use_lm_fp8) {
        const uint64_t lm_sc_va = (ws.lm_head_x_sc_va != 0ULL) ? ws.lm_head_x_sc_va : S.mixed_sc;
        const int32_t t_lmq = sob.alloc_tpc();
        ops.push_back(make_tpc_op_1d(
            kb.slim_swiglu_f8,
            {q4_make_tpc_tensor_2d(S.mixed, ::ge::kTpcDtBf16, d.hidden_size, rows),
             dum,
             q4_make_tpc_tensor_2d(S.mixed_f8, ::ge::kTpcDtUint8, d.hidden_size, rows),
             q4_make_tpc_tensor_1d(lm_sc_va, ::ge::kTpcDtFp32, rows)},
            {2u /*QuantOnly*/, 0u, 0u, 0u, rows},
            rows, q4_active_tpcs(rows), wait_lm_in, t_lmq));
        ops.push_back(make_mme_op(&mb.lm_head_f8, S.mixed_f8, ws.lm_head_w_f8_va, logits_sent,
                                  SobTracker::tpc_bit(t_lmq), lm_signal));
    } else {
        ops.push_back(make_mme_op(&mb.lm_head, S.mixed, ws.lm_head_w_va, logits_sent, wait_lm_in, lm_signal));
    }
    if (has_tail_sampler) {
        const int32_t samp_sig = plan.fused_spec ? sob.alloc_tpc() : -1;
        if (plan.greedy) {
            auto tail = make_tpc_op_1d({}, {}, {}, rows, q4_active_tpcs(rows), SobTracker::mme_bit(lm_signal), samp_sig);
            tail.tpc = ws.greedy_sampler(rows);
            if (!tail.tpc.kernel_text_hbm_va || tail.tpc.srfs.size() != 11u) return {};
            ops.push_back(std::move(tail));
        } else {
            // Sampled path: optional 24-TPC FP8 LM-head post-scale -> optional per-row penalties -> per-row card sampler.
            uint32_t wait_samp = SobTracker::mme_bit(lm_signal);
            if (use_lm_fp8) {
                if (!ws.lm_head_fp8_post_scale) return {};
                const int32_t t_lmsc = sob.alloc_tpc();
                auto op_sc = make_tpc_op_1d({}, {}, {}, 1u, 1u, wait_samp, t_lmsc);
                op_sc.tpc = ws.lm_head_fp8_post_scale(rows);
                if (!op_sc.tpc.kernel_text_hbm_va) return {};
                ops.push_back(std::move(op_sc));
                wait_samp = SobTracker::tpc_bit(t_lmsc);
            }
            if (plan.sampled_penalties) {
                if (!ws.sampled_penalties) return {};
                const int32_t t_pen = sob.alloc_tpc();
                auto op_pen = make_tpc_op_1d({}, {}, {}, 1u, 1u, wait_samp, t_pen);
                op_pen.tpc = ws.sampled_penalties(rows);
                if (!op_pen.tpc.kernel_text_hbm_va) return {};
                ops.push_back(std::move(op_pen));
                wait_samp = SobTracker::tpc_bit(t_pen);
            }
            if (plan.row_top64) {
                ::ge::TpcLaunchParams scan{}, merge{};
                if (!ws.row_top64 || !ws.cand_sampler || !ws.row_cand_ids_va ||
                    !ws.row_top64(rows, scan, merge)) {
                    return {};
                }
                for (::ge::TpcLaunchParams* p : {&scan, &merge}) {
                    if (!p->kernel_text_hbm_va) return {};
                    const int32_t sig = sob.alloc_tpc();
                    auto op = make_tpc_op_1d({}, {}, {}, 1u, 1u, wait_samp, sig);
                    op.tpc = std::move(*p);
                    ops.push_back(std::move(op));
                    wait_samp = SobTracker::tpc_bit(sig);
                }
            } else if (!ws.row_sampler) {
                return {};
            }
            auto tail = make_tpc_op_1d({}, {}, {}, rows, q4_active_tpcs(rows), wait_samp, samp_sig);
            tail.tpc = plan.row_top64 ? ws.cand_sampler(rows) : ws.row_sampler(rows);
            if (!tail.tpc.kernel_text_hbm_va) return {};
            ops.push_back(std::move(tail));
        }
        if (sec_counts != nullptr) {
            sec_counts->verify_ops = static_cast<uint32_t>(ops.size());
        }
        if (plan.fused_spec) {
            if (!kb.spec_accept_i32.valid() || !kb.ple_commit_bf16.valid() ||
                (!ws.fused_df2_draft_emitter && !ws.fused_df2_draft_emitter_ex) || !ws.samp_tok_va ||
                !ws.fused_spec_ctrl_va || !ws.fused_spec_out_va || !ws.fused_spec_cow_out_va ||
                !ws.df2_meta_va || !ws.df2_blk_pos_va || !ws.df2_blk_ids_va ||
                !ws.df2_bonus_va || !ws.df2_cur_pos_va || !ws.df2_next_ids_va ||
                batch != 1u || !is_qwen4_fused_spec_blk(tokens)) {
                return {};
            }
            const uint32_t ctrl_words =
                (tokens > kQwen4FusedSpecMaxBlk) ? kQwen4FusedSpecCtrlWordsV2 : kQwen4FusedSpecCtrlWords;
            // Stage 2: Pinned 1-TPC on-device accept + CoW slot selector + DF2 metadata writer.
            const int32_t t_accept = sob.alloc_tpc();
            {
                auto op_acc = make_tpc_op_nd(
                    kb.spec_accept_i32,
                    {q4_make_tpc_tensor_1d(tok_ids_sent, ::ge::kTpcDtInt32, tokens),
                     q4_make_tpc_tensor_1d(ws.samp_tok_va, ::ge::kTpcDtInt32, tokens),
                     q4_make_tpc_tensor_1d(ws.fused_spec_ctrl_va, ::ge::kTpcDtInt32, ctrl_words),
                     q4_make_tpc_tensor_1d(ws.fused_spec_out_va, ::ge::kTpcDtInt32, kQwen4FusedSpecOutWords),
                     q4_make_tpc_tensor_2d(ws.df2_meta_va, ::ge::kTpcDtInt32, 4u, tokens),
                     q4_make_tpc_tensor_1d(ws.df2_blk_pos_va, ::ge::kTpcDtInt32, tokens),
                     q4_make_tpc_tensor_1d(ws.df2_blk_ids_va, ::ge::kTpcDtInt32, tokens),
                     q4_make_tpc_tensor_1d(ws.df2_bonus_va, ::ge::kTpcDtInt32, 1u),
                     q4_make_tpc_tensor_1d(ws.df2_cur_pos_va, ::ge::kTpcDtInt32, 1u),
                     q4_make_tpc_tensor_1d(ws.fused_spec_cow_out_va, ::ge::kTpcDtInt32, kQwen4FusedSpecCowOutWords),
                     plan.row_top64
                         ? q4_make_tpc_tensor_2d(ws.row_cand_ids_va, ::ge::kTpcDtInt32, 64u, tokens)
                         : q4_make_tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtInt32, 16u)},
                    {d.vocab_size, uint32_t(plan.row_top64)},
                    {1u, 1u, 1u}, {1u, 1u, 1u},
                    SobTracker::tpc_bit(samp_sig), t_accept);
                op_acc.flags |= ::ge::kChainOpExplicitTpcStart;
                op_acc.tpc_start_engine = 0u;
                ops.push_back(std::move(op_acc));
            }
            // Stage 3: On-device Layer-1 PLE 9-row state commit reading device `acc` from `accept_out[1]`.
            const int32_t t_ple = sob.alloc_tpc();
            {
                const uint32_t ple_tiles = d.hidden4 / 128u;
                const uint32_t ple_box0  = std::max(1u, q4_ceil_div(ple_tiles, kQwen4DirectDefaultTpcCores));
                ops.push_back(make_tpc_op_nd(
                    kb.ple_commit_bf16,
                    {q4_make_tpc_tensor_3d(ws.ple_save_va, ::ge::kTpcDtBf16, d.hidden4, tokens, 1u),
                     q4_make_tpc_tensor_3d(ple_state, ::ge::kTpcDtBf16, d.hidden4, d.ple_conv_slots, 1u),
                     q4_make_tpc_tensor_1d(ws.fused_spec_out_va, ::ge::kTpcDtInt32, kQwen4FusedSpecOutWords)},
                    {srf_ple_init, tokens, 1u /*acc_index*/},
                    {ple_tiles, 1u, 1u}, {ple_box0, 1u, 1u},
                    SobTracker::tpc_bit(t_accept), t_ple));
            }
            if (sec_counts != nullptr) {
                sec_counts->accept_commit_ops = static_cast<uint32_t>(ops.size()) - sec_counts->verify_ops;
            }
            const size_t ops_before_draft = ops.size();
            // Stage 4: 5-layer DFlash2 draft + head + on-card top-k merge + selection walk in the same chain.
            const bool draft_ok = ws.fused_df2_draft_emitter_ex
                ? ws.fused_df2_draft_emitter_ex(ops, sob, SobTracker::tpc_bit(t_accept),
                                                SobTracker::tpc_bit(t_ple), tokens, plan.df2_ring_per_slot)
                : ws.fused_df2_draft_emitter(ops, sob, SobTracker::tpc_bit(t_accept),
                                             SobTracker::tpc_bit(t_ple), tokens);
            if (!draft_ok) {
                return {};
            }
            if (sec_counts != nullptr) {
                sec_counts->draft_ops = static_cast<uint32_t>(ops.size() - ops_before_draft);
            }
        }
    } else if (sec_counts != nullptr) {
        sec_counts->verify_ops = static_cast<uint32_t>(ops.size());
    }
    return ops;
}

} // namespace detail_dag

// ============================================================================
// 7. DirectScalCard Backend Adapter & Unbroken-Chain `Qwen4DirectDecodeEngine`
// ============================================================================

struct Qwen4DirectBackend {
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
    uint32_t      num_tpc           = kQwen4DirectDefaultTpcCores;
    uint32_t      num_mme           = 2u;
    uint64_t      sram_base         = 0x1000FFFFFD000000ULL;
    uint64_t      sram_bytes        = kQwen4DirectG2TotalSramBytes;
    uint64_t      first_free        = 0ULL;
    bool          use_scal_host_ecb = false;
    CompileFn     compile_fn;
    LaunchSyncFn  launch_sync_fn;
    LaunchAsyncFn launch_async_fn;
    WaitChainFn   wait_chain_fn;
    bool ordered_async = false;

    // Template binder for real `ge::DirectScalCard` (zero link dependency when unused in CPU tests).
    template <typename CardT>
    static Qwen4DirectBackend from_direct_scal_card(CardT& card) {
        std::string init_err;
        (void)card.init_chain_sync(&init_err);
        Qwen4DirectBackend b{};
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
            if constexpr (requires { card.compile_chain_images(ops, opts, out, err); }) {
                return card.compile_chain_images(ops, opts, out, err);
            } else {
                ::ge::ChainSyncConfig sync_cfg{};
                if (!card.get_chain_sync_config(sync_cfg, err)) return false;
                return ::ge::compile_chain_images(ops, sync_cfg, opts, out, err);
            }
        };
        b.launch_sync_fn = [&card](const ::ge::PreparedChain& ch, double timeout_ms, std::string* err) -> bool {
            return card.launch_chain_sync(ch, nullptr, err, timeout_ms);
        };
        if constexpr (requires { card.has_async_chain(); card.launch_chain_async(
                std::declval<const ::ge::PreparedChain&>(), &init_err); card.wait_chain(&init_err, 5000.0); })
            b.ordered_async = card.has_async_chain();
        b.launch_async_fn = [&card](const ::ge::PreparedChain& ch, std::string* err) -> bool {
            if constexpr (requires { card.has_async_chain(); card.launch_chain_async(ch, err); }) {
                return card.has_async_chain() ? card.launch_chain_async(ch, err)
                                              : card.launch_chain_sync(ch, nullptr, err, 5000.0);
            } else {
                return card.launch_chain_sync(ch, nullptr, err, 5000.0);
            }
        };
        b.wait_chain_fn = [&card](double timeout_ms, std::string* err) -> bool {
            if constexpr (requires { card.wait_chain(err, timeout_ms); }) {
                return card.wait_chain(err, timeout_ms);
            } else {
                (void)timeout_ms;
                (void)err;
                return true;
            }
        };
        return b;
    }

    // Standalone CPU backend for offline unit & parity tests (emits genuine Gaudi 2 QMAN/ECB images).
    static Qwen4DirectBackend make_cpu_mock(LaunchSyncFn on_launch_sync = {}) {
        Qwen4DirectBackend b{};
        b.use_scal_host_ecb = false;
        b.compile_fn        = [](const std::vector<::ge::ChainOpSpec>& ops,
                          const ::ge::ChainBuildOptions& opts,
                          ::ge::CompiledChainImages& out,
                          std::string* err) -> bool {
            if (!detail_ecb::build_synthetic_chain_ecb(ops, out, err)) return false;
            out.in_chain_sob_reset = opts.in_chain_sob_reset;
            return true;
        };
        b.launch_sync_fn = on_launch_sync
                               ? std::move(on_launch_sync)
                               : LaunchSyncFn{[](const ::ge::PreparedChain&, double, std::string*) { return true; }};
        b.launch_async_fn = [ls = b.launch_sync_fn](const ::ge::PreparedChain& ch, std::string* err) {
            return ls(ch, 5000.0, err);
        };
        b.wait_chain_fn = [](double, std::string*) { return true; };
        return b;
    }
};

struct Qwen4DirectBucketState {
    uint32_t              rows = 0u;
    Qwen4DirectSramLayout sram{};
    PatchedHostEcbChain   full_chain{}; // ONE unbroken 40-layer + LM-head chain (`host_breaks == 0`!)
    bool                  ready = false;
    bool                  launched = false;
    PatchedHostEcbChain alternate{};
    Qwen4PatchValues prediction{};
    bool predicted = false;
    bool next_alternate = false;
    bool attempted_clone = false;
    bool uses_op9_moe = false;
    std::shared_ptr<void> op9_owner;
};

class Qwen4DirectDecodeEngine {
public:
    Qwen4DirectDecodeEngine() = default;
    ~Qwen4DirectDecodeEngine() { clear(); }

    Qwen4DirectDecodeEngine(const Qwen4DirectDecodeEngine&)            = delete;
    Qwen4DirectDecodeEngine& operator=(const Qwen4DirectDecodeEngine&) = delete;

    // Initializes the engine and pre-compiles ONE unbroken 40-layer Direct-SCAL chain per bucket
    // in `buckets_to_prepare`. Fails closed cleanly on any missing weight, kernel, MME template,
    // topology mismatch, or SRAM overflow.
    bool init(const Qwen4DirectConfig& cfg,
              const Qwen4DirectDims& dims,
              const Qwen4DirectBackend& backend,
              const Qwen4KernelBank& kernels,
              const std::unordered_map<uint32_t, Qwen4MmeBank>& mme_banks_by_bucket,
              const std::vector<Qwen4LayerWeights>& layers,
              const Qwen4WorkspaceVas& ws,
              const std::vector<uint32_t>& buckets_to_prepare,
              std::string* err = nullptr) {
        clear();
        cfg_     = cfg;
        dims_    = dims;
        backend_ = backend;
        kernels_ = kernels;
        layers_  = layers;
        ws_      = ws;

        if (!cfg_.enabled) {
            return true; // Disabled by env -> stay inactive, fail-closed decline in try_step()
        }
        if (dims_.num_layers != kQwen4DirectNumLayers || layers_.size() != dims_.num_layers) {
            if (err != nullptr) *err = "Qwen4DirectDecodeEngine requires exactly 40 layers";
            return false;
        }
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            if (!layers_[li].valid(li)) {
                if (err != nullptr) {
                    *err = "Qwen4DirectDecodeEngine invalid weights or topology at layer " + std::to_string(li);
                }
                return false;
            }
        }
        if (!kernels_.core_complete(bool(ws_.head_norm)) || (backend_.use_scal_host_ecb && !kernels_.swiglu_bf16.valid())) {
            if (err != nullptr) *err = "Qwen4DirectDecodeEngine missing required decode TPC kernel ELF VA";
            return false;
        }
        if (!ws_.valid()) {
            if (err != nullptr) *err = "Qwen4DirectDecodeEngine missing required workspace or model weight VA";
            return false;
        }
        if (!backend_.compile_fn || !backend_.launch_sync_fn) {
            if (err != nullptr) *err = "Qwen4DirectDecodeEngine backend callbacks incomplete";
            return false;
        }

        // Size Host-ECB arena cleanly for the requested buckets (~4 MiB/bucket + safety headroom).
        std::vector<uint32_t> valid_buckets;
        for (uint32_t r : buckets_to_prepare) {
            if (!is_qwen4_direct_bucket(r, cfg_.max_rows)) continue;
            if (std::find(valid_buckets.begin(), valid_buckets.end(), r) == valid_buckets.end()) {
                valid_buckets.push_back(r);
            }
        }
        if (valid_buckets.empty()) {
            if (err != nullptr) *err = "Qwen4DirectDecodeEngine no eligible decode buckets to prepare";
            return false;
        }

        // Multi-slab Host-ECB arena (32 MiB slabs growing dynamically up to 768 MiB inside 1024 MiB host_shared).
        constexpr size_t kSlabBytes = 32u * 1024u * 1024u;
        constexpr size_t kMaxBytes  = 768u * 1024u * 1024u;
        const bool arena_ok = backend_.use_scal_host_ecb
                                  ? host_ecb_.init_scal(backend_.owner_scal, kSlabBytes, err, kMaxBytes)
                                  : host_ecb_.init_cpu(kSlabBytes, 0x00007F0000000000ULL, 0x41000000u, kMaxBytes);
        if (!arena_ok) return false;

        mme_banks_ = mme_banks_by_bucket;
        for (uint32_t rows : valid_buckets) {
            const auto mit = mme_banks_by_bucket.find(rows);
            if (mit == mme_banks_by_bucket.end() || !mit->second.core_ready(cfg_.dense_fp8_mme)) {
                if (err != nullptr) {
                    *err = "Qwen4DirectDecodeEngine missing MME templates for bucket R=" + std::to_string(rows);
                }
                clear();
                return false;
            }
            if (!prepare_bucket(rows, mit->second, err)) {
                clear();
                return false;
            }
        }

        initialized_ = !buckets_.empty();
        return initialized_;
    }

    void clear() noexcept {
        if (pending_) (void)wait_steps(nullptr);
        pending_ = 0;
        failed_ = false;
        buckets_.clear();
        mme_banks_.clear();
        host_ecb_.reset();
        initialized_ = false;
    }

    bool ready() const noexcept { return initialized_ && cfg_.enabled; }

    bool supports_index(uint32_t rows) const noexcept {
        const uint32_t work_cap = dims_.qsa_idx_work_rows ? dims_.qsa_idx_work_rows : dims_.max_batch;
        if (!cfg_.use_qsa_sparse_idx || !kernels_.qsa_sparse_idx.valid() || rows == 0u || rows > work_cap ||
            !ws_.qsa_idx_scores_va || !ws_.qsa_idx_gt_bits_va || !ws_.qsa_idx_eq_bits_va ||
            !ws_.qsa_idx_tau_meta_va) return false;
        const auto bank = mme_banks_.find(rows);
        return bank != mme_banks_.end() && Qwen4MmeBank::tmpl_ready(bank->second.qsa_idx_qk) &&
               std::all_of(layers_.begin(), layers_.end(), [](const auto& l) {
                   return !l.is_qsa || (l.qsa_idx_qk_proj_va && l.qsa_idx_q_ln_va && l.qsa_idx_k_ln_va &&
                                        l.qsa_idx_k_ring_va && l.qsa_idx_k_pool_va);
               });
    }

    bool uses_lm_head_fp8(uint32_t rows) const noexcept {
        if (!ready() || ws_.lm_head_w_f8_va == 0ULL || !kernels_.slim_swiglu_f8.valid()) return false;
        const auto bank = mme_banks_.find(rows);
        return bank != mme_banks_.end() && Qwen4MmeBank::tmpl_ready(bank->second.lm_head_f8);
    }

    bool uses_gdn_tile4_cow() const noexcept {
        return ready() && cfg_.p3_gdn_tile4_cow && kernels_.gdn_tile4_cow.valid();
    }

    bool uses_p3_grp_moe() const noexcept {
        return ready() && cfg_.p3_grp_moe &&
               (kernels_.prmoe_gu_grp_c2.valid() || kernels_.prmoe_gu_grp2_c2.valid() ||
                kernels_.prmoe_dn_grp_c2.valid());
    }

    bool uses_dense_fp8() const noexcept {
        return ready() && cfg_.dense_fp8_mme && kernels_.moe_mme_ops.valid() &&
               kernels_.swiglu_f8quant_full.valid() && ws_.zero_i32_va != 0ULL;
    }

    bool uses_reg2_down() const noexcept {
        return ready() && cfg_.reg2_down && kernels_.reg2_t8.valid();
    }

    bool uses_mme_b2b_no_eb() const noexcept {
        return ready() && cfg_.mme_b2b_no_eb;
    }

    uint32_t op_diet_mask() const noexcept {
        return (uint32_t(cfg_.op_diet_row1 && kernels_.embed_rep4_norm.valid()) << 0u) |
               (uint32_t(cfg_.op_diet_row2 && (kernels_.qsa_prep_kv.valid() || kernels_.splitkv_int4_gated.valid())) << 1u) |
               (uint32_t(cfg_.op_diet_row3 && kernels_.moe_prep.valid()) << 2u) |
               (uint32_t(cfg_.op_diet_row4 && ws_.context[0].kv_packed != 0ULL) << 3u) |
               (uint32_t(cfg_.op_diet_row5 && kernels_.ple_fuse.valid()) << 4u) |
               (uint32_t(cfg_.op_diet_df2_w2) << 5u) |
               (uint32_t(cfg_.op_diet_short_qsa && kernels_.splitkv_int4_gated.valid()) << 6u) |
               (uint32_t(cfg_.op_diet_hc_tap && kernels_.hc_mean_tap.valid()) << 7u);
    }

    bool uses_df2_w2_diet() const noexcept { return ready() && cfg_.op_diet_df2_w2; }
    bool uses_gdn_tile4_w2() const noexcept {
        return ready() && cfg_.p3_gdn_tile4_cow && cfg_.gdn_tile4_w2 && kernels_.gdn_tile4_cow_w2.valid();
    }
    bool uses_gdn_split_v2() const noexcept {
        return ready() && cfg_.gdn_split_v2 && kernels_.hc_pre_fused.valid();
    }
    bool uses_op9_moe() const noexcept {
        return ready() && cfg_.op9_moe && !cfg_.dense_fp8_mme && static_cast<bool>(ws_.create_op9_session);
    }
    bool uses_moe_halftile_dedup() const noexcept {
        return ready() && cfg_.moe_halftile_dedup &&
               kernels_.prmoe_gu_htdedup.valid() && kernels_.prmoe_dn_htdedup.valid();
    }

    bool fused_spec_enabled() const noexcept { return ready() && cfg_.fused_spec; }

    bool supports_fused_spec(uint32_t rows) const noexcept {
        return ready() && cfg_.fused_spec && is_qwen4_fused_spec_blk(rows) &&
               supports_ingest(rows) &&
               kernels_.spec_accept_i32.valid() && kernels_.ple_commit_bf16.valid() &&
               (static_cast<bool>(ws_.fused_df2_draft_emitter) ||
                static_cast<bool>(ws_.fused_df2_draft_emitter_ex)) &&
               ws_.samp_tok_va != 0ULL && ws_.fused_spec_ctrl_va != 0ULL &&
               ws_.fused_spec_out_va != 0ULL && ws_.fused_spec_cow_out_va != 0ULL &&
               ws_.df2_meta_va != 0ULL && ws_.df2_blk_pos_va != 0ULL &&
               ws_.df2_blk_ids_va != 0ULL && ws_.df2_bonus_va != 0ULL &&
               ws_.df2_cur_pos_va != 0ULL && ws_.df2_next_ids_va != 0ULL;
    }

    bool supports_fused_spec_sampled(uint32_t rows,
                                     bool with_penalties = false,
                                     bool with_top64 = false) const noexcept {
        return supports_fused_spec(rows) &&
               static_cast<bool>(ws_.row_sampler) &&
               (!uses_lm_head_fp8(rows) || static_cast<bool>(ws_.lm_head_fp8_post_scale)) &&
               (!with_penalties || static_cast<bool>(ws_.sampled_penalties)) &&
               (!with_top64 || (static_cast<bool>(ws_.row_top64) &&
                                static_cast<bool>(ws_.cand_sampler) &&
                                ws_.row_cand_ids_va != 0ULL));
    }

    bool supports_bucket(uint32_t rows) const noexcept {
        return ready() && is_qwen4_direct_bucket(rows, cfg_.max_rows) &&
               (buckets_.find(rows) != buckets_.end() || mme_banks_.find(rows) != mme_banks_.end());
    }

    uint32_t decode_bucket(uint32_t rows) const noexcept {
        for (auto width : kQwen4DirectSupportedBuckets) {
            if (width >= rows && width <= dims_.max_batch && supports_bucket(width)) return width;
        }
        return 0u;
    }

    const Qwen4DirectBucketState* bucket_state(uint32_t rows) const noexcept {
        const auto it = buckets_.find(rows);
        return (it != buckets_.end()) ? it->second.get() : nullptr;
    }

    size_t host_ecb_used_bytes() const noexcept { return host_ecb_.used_bytes(); }

    bool supports_ingest(uint32_t rows) const noexcept {
        const auto it = mme_banks_.find(rows);
        return ready() && it != mme_banks_.end() && Qwen4MmeBank::tmpl_ready(it->second.tap_projection) &&
               ws_.context_norm && ws_.context_store && ws_.tap_weight && ws_.tap_projected && ws_.tap_normalized &&
               std::all_of(ws_.context.begin(), ws_.context.end(), [](const auto& c) {
                   return c.key && c.value && c.key_out && c.value_out;
               });
    }

    bool can_handle_request(const Qwen4StepRequest& req) const noexcept {
        if (req.ingest_taps && (!req.capture_taps || !supports_ingest(req.bucket_rows))) return false;
        if (!ready()) return false;
        if (req.has_steering || req.has_dummy_slots || req.use_fwht_kv || req.requires_host_sparse ||
            !req.active_rows || req.active_rows != live_prefix_rows(req.bucket_rows, req.dummy_slot_mask) ||
            (req.dummy_slot_mask && (req.is_spec_verify || req.first_slot || req.conv_index())) ||
            !req.tokens_per_sequence ||
            req.bucket_rows > cfg_.max_rows || req.bucket_rows > kQwen4DirectMaxRowsCap ||
            req.is_spec_verify != (req.tokens_per_sequence > 1u)) return false;
        const ::banz::decode::Block block{req.bucket_rows / req.tokens_per_sequence, req.tokens_per_sequence};
        if (!block.fits(req.bucket_rows, dims_.max_batch, dims_.max_seq) ||
            req.first_slot > dims_.max_batch - block.sequences ||
            (block.sequences > 1u && (req.first_slot || req.conv_index())) ||
            req.conv_index() >= (dims_.gdn_conv_total_slots ? dims_.gdn_conv_total_slots : dims_.max_batch) ||
            req.seq_len > dims_.max_seq || req.seq_len < block.tokens || req.kv_pos >= req.seq_len ||
            (req.ring_offset && req.seq_len > req.ring_offset) || req.ring_offset > dims_.max_seq || (req.first_slot && req.ring_offset && req.ring_offset != dims_.max_seq) ||
            (req.greedy && (!ws_.greedy_sampler || (req.logits_dst_va && req.logits_dst_va != ws_.logits_dst_va))))
            return false;
        if (req.index_only && (req.qsa_k_sparse || !supports_index(req.bucket_rows) ||
                               (req.is_spec_verify && block.sequences != 1u)))
            return false;
        if (req.qsa_k_sparse && (req.qsa_k_sparse != dims_.qsa_idx_topk || !supports_index(req.bucket_rows)))
            return false;
        if (!req.is_spec_verify) {
            return !req.fused_spec && !req.row_sampled && !req.sampled_penalties && !req.row_top64 &&
                   !req.df2_ring_per_slot && !req.capture_taps && !req.unified_conv &&
                   supports_bucket(req.bucket_rows);
        }
        if (req.row_sampled && !req.fused_spec) return false;
        if (req.sampled_penalties && !req.row_sampled) return false;
        if (req.row_top64 && (!req.row_sampled || !ws_.row_top64 || !ws_.cand_sampler || !ws_.row_cand_ids_va)) {
            return false;
        }
        if (req.df2_ring_per_slot && (!req.fused_spec || !ws_.fused_df2_draft_emitter_ex || !ws_.context_store_per_slot)) {
            return false;
        }
        if (req.fused_spec) {
            const bool sampler_mode_ok =
                (req.greedy && !req.row_sampled && !req.sampled_penalties && !req.row_top64 &&
                 supports_fused_spec(req.bucket_rows)) ||
                (!req.greedy && req.row_sampled &&
                 (!req.logits_dst_va || req.logits_dst_va == ws_.logits_dst_va) &&
                 supports_fused_spec_sampled(req.bucket_rows, req.sampled_penalties, req.row_top64));
            if (!sampler_mode_ok || !req.capture_taps || !req.ingest_taps || !req.unified_conv ||
                block.sequences != 1u || !is_qwen4_fused_spec_blk(block.tokens) ||
                req.bucket_rows != block.tokens || req.active_rows != block.tokens) {
                return false;
            }
        }
        if (block.tokens > 16u || block.tokens > dims_.cow_stride || !ws_.ple_save_va || !ws_.conv_table_va ||
            !ws_.ssm_table_va || !req.slot_ids_va ||
            (req.qsa_k_sparse && block.sequences != 1u) ||
            (req.capture_taps && !ws_.tap_va) ||
            (req.unified_conv && (block.sequences != 1u || dims_.gdn_conv_total_slots <= dims_.max_batch)))
            return false;
        if (!req.unified_conv && (!dims_.conv_cow_slots ||
            std::any_of(layers_.begin(), layers_.end(), [](const auto& l) { return !l.is_qsa && !l.conv_cow_va; })))
            return false;
        const auto bank = mme_banks_.find(req.bucket_rows);
        return bank != mme_banks_.end() && bank->second.core_ready(cfg_.dense_fp8_mme);
    }

    // Fail-closed eligibility gate + full 40-layer unbroken-chain execution (`host_breaks == 0`!).
    // Returns `false` with empty `err` when declining (caller falls back cleanly to legacy runner).
    // Returns `false` with non-empty `err` ONLY on a real Host-ECB patch or hardware launch fault.
    bool wait_steps(std::string* err = nullptr) {
        if (err) err->clear();
        if (!pending_) return !failed_;
        if (!backend_.wait_chain_fn(cfg_.chain_timeout_ms, err)) {
            failed_ = true;
            if (err && err->empty()) *err = "Direct completion failed after submission";
            return false;
        }
        pending_ = 0;
        return !failed_;
    }

    // For independent, already staged inputs only. Callers must preserve all
    // buffers until wait_steps and use disjoint output regions for queued steps.
    bool enqueue_step(const Qwen4StepRequest& req, Qwen4StepStats* stats, std::string* err) {
        return submit_step(req, stats, err, true);
    }

    bool try_step(const Qwen4StepRequest& req, Qwen4StepStats* stats = nullptr, std::string* err = nullptr) {
        return submit_step(req, stats, err, false);
    }

private:
    bool submit_step(const Qwen4StepRequest& req,
                     Qwen4StepStats* out_stats, std::string* err, bool defer) {
        if (err) err->clear();
        if (failed_ || pending_ >= 2 || (!defer && pending_)) {
            if (err) *err = failed_ ? "Direct queue faulted" : "Drain outstanding Direct steps first";
            return false;
        }
        if (!can_handle_request(req)) {
            if (pending_ && err) *err = "Drain outstanding Direct steps before fallback";
            return false; // Clean decline -> legacy Qwen4 runner fallback
        }
        Qwen4StepRequest eff_req = req;
        if (cfg_.op_diet_short_qsa && kernels_.splitkv_int4_gated.valid() &&
            eff_req.bucket_rows >= 4u && eff_req.bucket_rows <= 8u &&
            eff_req.qsa_k_sparse == 0u && eff_req.seq_len <= 1024u) {
            eff_req.short_qsa = true;
        }
        const auto key = eff_req.chain_key();
        if (buckets_.find(key) == buckets_.end()) {
            std::string prep_err;
            if (!prepare_bucket(eff_req.bucket_rows, mme_banks_.at(eff_req.bucket_rows), &prep_err, eff_req)) {
                const bool arena_full = prep_err.find("HostEcbArena exhausted") != std::string::npos;
                if (arena_full && !buckets_.empty() && wait_steps(err)) {
                    buckets_.clear();
                    host_ecb_.rewind_slabs();
                    prep_err.clear();
                    if (!prepare_bucket(eff_req.bucket_rows, mme_banks_.at(eff_req.bucket_rows), &prep_err, eff_req)) {
                        if (err) *err = prep_err.empty() ? "Block chain preparation failed" : prep_err;
                        return false;
                    }
                } else {
                    if (err && err->empty()) *err = prep_err.empty() ? "Block chain preparation failed" : prep_err;
                    return false;
                }
            }
        }
        Qwen4DirectBucketState& bs = *buckets_.at(key);

        using clk = std::chrono::steady_clock;
        const auto t_step0 = clk::now();

        const bool async = cfg_.async_d2 && backend_.ordered_async && backend_.launch_async_fn &&
                           backend_.wait_chain_fn && bs.full_chain.prepared.in_chain_sob_reset;
        if (async && !bs.attempted_clone) {
            bs.attempted_clone = true;
            clone_image(bs);
        }
        const bool double_buffered = async && bs.alternate.valid;
        if (pending_ && !double_buffered) {
            if (err) *err = "Second Host-ECB image unavailable";
            return false;
        }
        auto& image = bs.next_alternate ? bs.alternate : bs.full_chain;
        const auto t_pat0 = clk::now();
        const Qwen4PatchValues pv = build_step_patch_values(req);
        size_t n_patches = 0u;
        const bool reuse = bs.predicted && pv == bs.prediction;
        bs.predicted = false;
        if (!reuse && !image.patch(pv, &n_patches)) {
            if (err != nullptr) *err = "Qwen4DirectDecodeEngine Host-ECB in-place patch failed";
            return false;
        }
        const double patch_us = std::chrono::duration<double, std::micro>(clk::now() - t_pat0).count();

        std::atomic_thread_fence(std::memory_order_release);
        if (double_buffered) {
            if (!backend_.launch_async_fn(image.prepared, err)) {
                failed_ = true;
                if (err && err->empty()) *err = "Direct asynchronous launch failed";
                return false;
            }
            ++pending_;
            bs.next_alternate = !bs.next_alternate;
            if (!defer) {
                // Only the descriptors are predicted. Acceptance, positions and
                // slot changes must match exactly before the next launch.
                if (!req.fused_spec) {
                    auto next = req;
                    if (next.seq_len <= dims_.max_seq - next.tokens_per_sequence) {
                        next.kv_pos += next.tokens_per_sequence;
                        next.seq_len += next.tokens_per_sequence;
                        next.has_initial_state = true;
                        bs.prediction = build_step_patch_values(next);
                        auto& spare = bs.next_alternate ? bs.alternate : bs.full_chain;
                        bs.predicted = spare.patch(bs.prediction);
                    }
                }
                if (!wait_steps(err)) return false;
            }
        } else if (!backend_.launch_sync_fn(image.prepared, cfg_.chain_timeout_ms, err)) {
            if (err && err->empty()) *err = "Block launch failed after submission";
            return false;
        }

        if (out_stats != nullptr) {
            Qwen4StepStats st{};
            st.hidden_va           = bs.sram.h_res;
            st.topk_ids_va         = bs.sram.topk_ids;
            st.first_launch        = !bs.launched;
            st.layers_executed     = dims_.num_layers;
            st.gdn_layers_executed = kQwen4DirectNumGdnLayers;
            st.qsa_layers_executed = kQwen4DirectNumQsaLayers;
            st.chains_submitted    = 1u;
            st.host_breaks         = 0u;
            st.op_count               = bs.full_chain.op_count;
            st.tpc_op_count           = bs.full_chain.tpc_op_count;
            st.mme_op_count           = bs.full_chain.mme_op_count;
            st.wave_op9_count         = bs.full_chain.wave_op9_count;
            st.verify_op_count        = bs.full_chain.verify_op_count;
            st.accept_commit_op_count = bs.full_chain.accept_commit_op_count;
            st.draft_op_count         = bs.full_chain.draft_op_count;
            st.fused_spec             = bs.full_chain.fused_spec;
            st.total_patches       = n_patches;
            st.patch_us            = patch_us;
            st.step_us             = std::chrono::duration<double, std::micro>(clk::now() - t_step0).count();
            *out_stats             = st;
        }
        bs.launched = true;
        return true;
    }

    // Builds the exact patch value bundle for `req` (exposed for parity testing & inspection).
public:
    Qwen4PatchValues build_step_patch_values(const Qwen4StepRequest& req) const noexcept {
        Qwen4PatchValues pv{};
        pv.set_va(Qwen4PatchTag::kTokenIdsAddr, req.token_ids_va != 0ULL ? req.token_ids_va : ws_.token_ids_va);
        pv.set_va(Qwen4PatchTag::kPleEmbAddr, req.ple_emb_va != 0ULL ? req.ple_emb_va : ws_.ple_emb_va);
        pv.set_va(Qwen4PatchTag::kPositionsAddr, req.positions_va != 0ULL ? req.positions_va : ws_.positions_va);
        pv.set_va(Qwen4PatchTag::kSeqLensAddr, req.seq_lens_va != 0ULL ? req.seq_lens_va : ws_.seq_lens_va);
        pv.set_va(Qwen4PatchTag::kSlotIdsAddr, req.slot_ids_va != 0ULL ? req.slot_ids_va : ws_.slot_ids_va);
        pv.set_va(Qwen4PatchTag::kGdnCacheIdxAddr,
                  req.gdn_cache_idx_va != 0ULL ? req.gdn_cache_idx_va : ws_.gdn_cache_idx_va);
        pv.set_va(Qwen4PatchTag::kGdnHasInitAddr,
                  req.gdn_has_init_va != 0ULL ? req.gdn_has_init_va : ws_.gdn_has_init_va);
        pv.set_va(Qwen4PatchTag::kLogitsDstAddr,
                  req.logits_dst_va != 0ULL ? req.logits_dst_va : ws_.logits_dst_va);

        const uint32_t eff_ring = (req.ring_offset != 0u) ? req.ring_offset : dims_.max_seq;
        const uint32_t has_init = (req.has_initial_state && req.kv_pos > 0u) ? 1u : 0u;
        pv.set_srf(Qwen4PatchTag::kKvPosSrf, req.kv_pos);
        pv.set_srf(Qwen4PatchTag::kSeqLenSrf, req.seq_len);
        pv.set_srf(Qwen4PatchTag::kRingOffsetSrf, eff_ring);
        pv.set_srf(Qwen4PatchTag::kPleHasInitSrf, has_init);
        pv.set_srf(Qwen4PatchTag::kGdnConvInitSrf, has_init);
        pv.set_srf(Qwen4PatchTag::kQsaKSparseSrf, req.qsa_k_sparse);

        const uint64_t slot = req.first_slot;
        pv.set_va(Qwen4PatchTag::kPleStateAddr, ws_.ple_conv_state_va +
                  slot * dims_.ple_conv_slots * dims_.hidden4 * sizeof(uint16_t));
        if (req.is_spec_verify)
            pv.set_va(Qwen4PatchTag::kConvTableAddr, ws_.conv_table_va + slot * dims_.cow_stride * sizeof(int32_t));
        const uint64_t conv_offset = uint64_t(req.conv_index()) * (dims_.gdn_conv_kernel - 1u) *
                                     dims_.gdn_qkv_dim * sizeof(uint16_t);
        const uint64_t packed = slot * eff_ring * (dims_.qsa_kv_dim / 2u);
        const uint64_t scales = slot * eff_ring * dims_.qsa_kv_heads * sizeof(float);
        const bool flip = (req.gdn_conv_parity & 1u) != 0u;
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            const Qwen4LayerWeights& lw = layers_[li];
            if (!lw.is_qsa) {
                const uint64_t a = lw.gdn_conv_state_a_va;
                const uint64_t b = (lw.gdn_conv_state_b_va != 0ULL) ? lw.gdn_conv_state_b_va : a;
                pv.set_gdn_conv(li, (flip ? b : a) + conv_offset, (flip ? a : b) + conv_offset);
            } else {
                pv.set_qsa_kv(li, lw.qsa_k_int4_va + packed, lw.qsa_k_scale_va + scales,
                              lw.qsa_v_int4_va + packed, lw.qsa_v_scale_va + scales);
                if (req.is_spec_verify && lw.qsa_idx_k_ring_va != 0ULL && lw.qsa_idx_k_pool_va != 0ULL) {
                    const uint64_t max_pools = q4_ceil_div(dims_.max_seq, dims_.qsa_idx_kpool);
                    const uint64_t ring_off  = slot * dims_.qsa_idx_kpool * dims_.qsa_idx_head_dim * sizeof(uint16_t);
                    const uint64_t pool_off  = slot * max_pools * dims_.qsa_idx_head_dim * sizeof(uint16_t);
                    pv.set_qsa_idx_kv(li, lw.qsa_idx_k_ring_va + ring_off, lw.qsa_idx_k_pool_va + pool_off);
                }
            }
        }
        return pv;
    }

private:
    void clone_image(Qwen4DirectBucketState& bs) {
        const auto& src = bs.full_chain;
        const size_t split = q4_align_up(src.tpc_bytes(), ::ge::kEcbChunkBytes);
        auto mem = host_ecb_.alloc(split + src.mme_bytes());
        if (!mem.valid()) return; // Keep the original synchronous image usable.
        auto& dst = bs.alternate;
        dst = src;
        dst.tpc_host_ptr = mem.host_ptr;
        dst.mme_host_ptr = mem.host_ptr + split;
        std::memcpy(dst.tpc_host_ptr, src.tpc_host_ptr, src.tpc_bytes());
        std::memcpy(dst.mme_host_ptr, src.mme_host_ptr, src.mme_bytes());
        dst.prepared.tpc_exec_dev_va = mem.dev_va;
        dst.prepared.tpc_dyn_core_addr = mem.core_addr;
        dst.prepared.mme_exec_dev_va = mem.dev_va + split;
        dst.prepared.mme_dyn_core_addr = mem.core_addr + static_cast<uint32_t>(split);
    }

    unsigned pending_ = 0;
    bool failed_ = false;

    bool compile_and_stage_chain(const std::vector<::ge::ChainOpSpec>& ops,
                                 PatchedHostEcbChain& out,
                                 std::string* err) {
        ::ge::ChainBuildOptions opts{};
        opts.use_tpc_auto_signal           = true;
        opts.enable_shadow_preload         = true;
        opts.omit_mme_qman_delay           = true;
        opts.in_chain_sob_reset            = true;
        opts.initial_cold_icache           = true;  // First op on each TPC after prefill must invalidate I-cache.
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_mme_hw_autosignal      = true;
        opts.enable_mme_b2b_no_eb          = cfg_.mme_b2b_no_eb;
        opts.enable_qman_compaction        = true;
        opts.enable_qman_delta_compaction  = false; // Preserve explicit tensor/MME base packets for O(1) patching

        ::ge::CompiledChainImages compiled{};
        if (!backend_.compile_fn(ops, opts, compiled, err)) return false;

        Qwen4PatchTable pt{};
        if (!compiled.tpc_img.empty()) {
            if (!detail_ecb::scan_ecb_image_for_patches(
                    compiled.tpc_img, compiled.tpc_stat_chunks, compiled.tpc_eng_off_chunks,
                    backend_.num_tpc, compiled.tpc_single_static, /*is_mme=*/false, pt.tpc_sites, err)) {
                return false;
            }
        }
        if (!compiled.mme_img.empty()) {
            if (!detail_ecb::scan_ecb_image_for_patches(
                    compiled.mme_img, compiled.mme_stat_chunks, compiled.mme_eng_off_chunks,
                    backend_.num_mme, compiled.mme_single_static, /*is_mme=*/true, pt.mme_sites, err)) {
                return false;
            }
        }

        PatchedHostEcbChain ch{};
        ch.patches        = std::move(pt);
        ch.op_count       = compiled.op_count;
        ch.tpc_op_count   = compiled.tpc_op_count;
        ch.mme_op_count   = compiled.mme_op_count;
        ch.wave_op9_count = compiled.wave_op9_count;
        ch.barrier_count  = compiled.barrier_count;

        ch.prepared.owner_scal         = backend_.owner_scal;
        ch.prepared.owner_instance_id  = backend_.owner_instance_id;
        ch.prepared.kernel_epoch       = backend_.kernel_epoch;
        ch.prepared.op_count           = compiled.op_count;
        ch.prepared.tpc_op_count       = compiled.tpc_op_count;
        ch.prepared.mme_op_count       = compiled.mme_op_count;
        ch.prepared.wave_op9_count     = compiled.wave_op9_count;
        ch.prepared.dyn_hbm_qman_count = compiled.dyn_hbm_qman_count;
        ch.prepared.mme_rw_qman_hbm_va = compiled.mme_rw_qman_hbm_va;
        ch.prepared.barrier_count      = compiled.barrier_count;
        ch.prepared.in_chain_sob_reset = compiled.in_chain_sob_reset;
        ch.prepared.used_sobs          = compiled.used_sobs;

        if (!compiled.tpc_img.empty()) {
            HostEcbSlice s = host_ecb_.alloc(compiled.tpc_img.size());
            if (!s.valid()) {
                if (err != nullptr) {
                    *err = "HostEcbArena exhausted staging Qwen4 TPC chain image (req=" +
                           std::to_string(compiled.tpc_img.size()) + " used=" +
                           std::to_string(host_ecb_.used_bytes()) + " cap=" +
                           std::to_string(host_ecb_.capacity_bytes()) + " slabs=" +
                           std::to_string(host_ecb_.slab_count()) + ")";
                }
                return false;
            }
            std::memcpy(s.host_ptr, compiled.tpc_img.data(), compiled.tpc_img.size());
            ch.tpc_host_ptr                = s.host_ptr;
            ch.prepared.tpc_exec_dev_va    = s.dev_va;
            ch.prepared.tpc_dyn_core_addr  = s.core_addr;
            ch.prepared.tpc_stat_chunks    = compiled.tpc_stat_chunks;
            ch.prepared.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
            ch.prepared.tpc_single_static  = compiled.tpc_single_static;
            ch.prepared.tpc_image_bytes    = static_cast<uint32_t>(compiled.tpc_img.size());
        }
        if (!compiled.mme_img.empty()) {
            HostEcbSlice s = host_ecb_.alloc(compiled.mme_img.size());
            if (!s.valid()) {
                if (err != nullptr) {
                    *err = "HostEcbArena exhausted staging Qwen4 MME chain image (req=" +
                           std::to_string(compiled.mme_img.size()) + " used=" +
                           std::to_string(host_ecb_.used_bytes()) + " cap=" +
                           std::to_string(host_ecb_.capacity_bytes()) + " slabs=" +
                           std::to_string(host_ecb_.slab_count()) + ")";
                }
                return false;
            }
            std::memcpy(s.host_ptr, compiled.mme_img.data(), compiled.mme_img.size());
            ch.mme_host_ptr                = s.host_ptr;
            ch.prepared.mme_exec_dev_va    = s.dev_va;
            ch.prepared.mme_dyn_core_addr  = s.core_addr;
            ch.prepared.mme_stat_chunks    = compiled.mme_stat_chunks;
            ch.prepared.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
            ch.prepared.mme_single_static  = compiled.mme_single_static;
            ch.prepared.mme_image_bytes    = static_cast<uint32_t>(compiled.mme_img.size());
        }

        ch.valid = ch.prepared.valid();
        out      = std::move(ch);
        return out.valid;
    }

    bool prepare_bucket(uint32_t rows, const Qwen4MmeBank& mme_bank, std::string* err,
                        Qwen4StepRequest plan = {}) {
        plan.bucket_rows = rows;
        auto bs  = std::make_unique<Qwen4DirectBucketState>();
        bs->rows = rows;

        if (!Qwen4DirectSramLayout::build(backend_.sram_base, backend_.sram_bytes, rows, dims_,
                                          bs->sram, err, backend_.first_free, false)) {
            return false;
        }
        auto config = cfg_;
        config.use_qsa_sparse_idx =
            (!plan.is_spec_verify || plan.index_only || plan.qsa_k_sparse != 0u) && supports_index(rows);
        // Dense MME descriptors and scratch retain their padded extent. All TPC launches,
        // including KV scatter, index history, PLE convolution and recurrent state, stop
        // at the live prefix. No dummy row can commit state or participate in routing.
        const uint32_t eff_rows = plan.active_rows ? plan.active_rows : rows;
        Qwen4DirectOp9Session op9_sess{};
        const Qwen4DirectOp9Session* op9_ptr = nullptr;
        if (config.op9_moe && !config.dense_fp8_mme &&
            eff_rows >= config.op9_moe_min_rows && static_cast<bool>(ws_.create_op9_session)) {
            std::string op9_err;
            if (ws_.create_op9_session(eff_rows, op9_sess, &op9_err) && op9_sess.valid()) {
                op9_ptr = &op9_sess;
            } else {
                std::fprintf(stderr,
                             "[WARN] [QWEN4-DIRECT] op9_moe unavailable for rows=%u (fallback to TPC MoE): %s\n",
                             eff_rows, op9_err.c_str());
            }
        }
        Qwen4ChainSectionCounts sec_counts{};
        const auto ops = detail_dag::build_full_decode_chain_ops(
            eff_rows, dims_, config, bs->sram, kernels_, mme_bank, layers_, ws_, plan,
            &sec_counts, op9_ptr);
        if (ops.empty()) {
            if (err != nullptr) *err = "Qwen4DirectDecodeEngine built empty chain ops";
            return false;
        }
        if (!compile_and_stage_chain(ops, bs->full_chain, err)) {
            return false;
        }
        if (op9_ptr != nullptr && op9_sess.upload_after_compile) {
            if (!op9_sess.upload_after_compile(err)) {
                return false;
            }
        }
        bs->op9_owner                         = std::move(op9_sess.owner);
        bs->uses_op9_moe                      = (bs->full_chain.wave_op9_count == 2u * dims_.num_layers);
        bs->full_chain.verify_op_count        = sec_counts.verify_ops;
        bs->full_chain.accept_commit_op_count = sec_counts.accept_commit_ops;
        bs->full_chain.draft_op_count         = sec_counts.draft_ops;
        bs->full_chain.fused_spec             = plan.fused_spec;
        bs->ready      = true;
        buckets_[plan.chain_key()] = std::move(bs);
        return true;
    }

    Qwen4DirectConfig                                                         cfg_{};
    Qwen4DirectDims                                                           dims_{};
    Qwen4DirectBackend                                                        backend_{};
    Qwen4KernelBank                                                           kernels_{};
    std::vector<Qwen4LayerWeights>                                            layers_;
    Qwen4WorkspaceVas                                                         ws_{};
    std::unordered_map<uint32_t, Qwen4MmeBank> mme_banks_;
    HostEcbArena                                                              host_ecb_;
    std::unordered_map<uint32_t, std::unique_ptr<Qwen4DirectBucketState>>     buckets_;
    bool                                                                      initialized_ = false;
};

} // namespace banz::qwen4
