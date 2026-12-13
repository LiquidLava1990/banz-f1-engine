// Copyright 2026 Banz F1 Engine Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Standalone Phase-3 Helper Header for Qwen4-35B-A3B (`tools/banz_qwen4_p3_drafter_fp8kv.hpp`):
//   1. Policy Lock Gate (`enforce_4bit_kv_policy`, permanent <= 4.0 bits/elem KV ceiling).
//   2. Fable #18 Single-Chain DFlash2 Drafter Planner (`3.53 ms -> ~1.53 ms` target):
//        - Position-invariant & token-invariant `PreparedChain` cache keyer (`Df2SingleChainKey`).
//        - Coalesced H2D upload slab (replaces 5 serial `h2d()` PDMA doorbells with 1 + static init).
//        - Balanced 21-TPC 3-way column-split Top-K shard planner feeding `dflash2_selector_bf16`.
//        - Cached `commit_verify_rollback` (`a in 1..8`) front-fold descriptor spec (`-0.133 ms`).
//        - Exact op/barrier/weight/latency budget model matching live `[PCHAIN] tag=df2_draft`.
//   3. Fable #19 Long-Context 128K/256K Card-5 MME Attention Planner (`4.60 -> 120-220+ t/s`):
//        - Shared-prefix `M = rows * q_per_kv` (`M=64` for `T=8`) + tiny causal suffix split for
//          TP1 `h_kv=2` (cuts KV reads 8x: `11.07 -> 1.38 GB/step`, ECB 5.55x: `183.8 -> 33.1 MiB`).
//        - Exact `h_kv=2` Q head-group remap & FP32/FP64 online-softmax 2-way LSE merge.
//        - Exact `SramPlan` + `prepare_chain` SCAL `hbm_shared` ECB footprint estimator preventing
//          cyclic 0%-hit LRU thrash and `64 -> 32 -> 16` OOM retry storms.
//        - Byte-aware pinned-prefix LRU cache tracker (`Q4Card5PlanCacheTracker`).
//   4. Strictly Policy-Gated Optional FP8_143 HBM Shadow Layout + Exact 0-ULP INT4->FP8_143 LUT
//      (FAIL-CLOSED whenever `enforce_4bit_kv_policy == true` without explicit experimental override).
//
// Clean-room Apache-2.0, zero external runtime dependencies, safe for CPU-only unit testing
// (`ACCEL_CNT=0`) and direct `#include` from `tools/banz_qwen4_runner.cpp`.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz_qwen4_p3_phase3 {

// ============================================================================
// 0. Canonical Qwen4-35B-A3B & DFlash2 Architecture Constants
// ============================================================================

inline constexpr uint32_t kQ4NumLayers            = 40u;
inline constexpr uint32_t kQ4NumGdnLayers         = 30u;
inline constexpr uint32_t kQ4NumQsaLayers         = 10u;
inline constexpr uint32_t kQ4Hidden               = 2048u;
inline constexpr uint32_t kQ4Hidden4              = 8192u;
inline constexpr uint32_t kQ4GdnQkvDim            = 8192u;
inline constexpr uint32_t kQ4VocabSize            = 248320u;
inline constexpr uint32_t kQ4Hq                   = 16u;
inline constexpr uint32_t kQ4Hkv                  = 2u;
inline constexpr uint32_t kQ4QPerKv               = 8u;
inline constexpr uint32_t kQ4HeadDim              = 256u;
inline constexpr uint32_t kQ4KvBlockTokens        = 128u;
inline constexpr uint32_t kQ4IndexerHeads         = 4u;
inline constexpr uint32_t kQ4IndexerKvHeads       = 1u;
inline constexpr uint32_t kQ4IndexerHeadDim       = 128u;
inline constexpr uint32_t kQ4IndexerKpoolRatio    = 4u;
inline constexpr uint32_t kQ4IndexerBudget        = 2048u;

inline constexpr uint32_t kDf2Layers              = 5u;
inline constexpr uint32_t kDf2BlockSize           = 8u;
inline constexpr uint32_t kDf2MaxBlockSize        = 16u;
inline constexpr uint32_t kDf2DraftK              = 7u;
inline constexpr int32_t  kDf2MaskTokenId         = 248077;
inline constexpr uint32_t kDf2RingBlocks          = 18u; // 18 * 128 = 2304 >= 2048 + 16 + 128
inline constexpr uint32_t kDf2RingBlockTokens     = 128u;
inline constexpr uint32_t kDf2RingCap             = kDf2RingBlocks * kDf2RingBlockTokens;
inline constexpr uint32_t kDf2SwaWindow           = 2048u;
inline constexpr uint32_t kDf2Hq                  = 16u;
inline constexpr uint32_t kDf2Hkv                 = 2u;
inline constexpr uint32_t kDf2HeadDim             = 128u;
inline constexpr uint32_t kDf2Inter               = 6144u;
inline constexpr uint32_t kDf2ConvKprojDim        = 512u;
inline constexpr uint32_t kDf2SelRank             = 256u;
inline constexpr uint32_t kDf2TopkIn              = 64u;
inline constexpr uint32_t kDf2TopkSel             = 16u;

inline constexpr uint32_t kGaudi2NumTpcs          = 24u;
inline constexpr uint32_t kGaudi2NumMmes          = 4u;
inline constexpr double   kGaudi2HbmBwGBs         = 2287.0;
inline constexpr double   kGaudi2Bf16MmeTflops    = 432.0;
inline constexpr double   kGaudi2Fp8MmeTflops     = 865.0;
inline constexpr uint64_t kDefaultScalHbmSharedB  = 128ULL << 20;
inline constexpr uint64_t kDefaultSramAttnResB    = 34ULL << 20;
inline constexpr uint64_t kMinFreeHbmHeadroomB    = 8ULL << 30;
inline constexpr double   kMaxPolicyKvBitsPerElem = 4.0;

inline constexpr uint64_t align_up_u64(uint64_t v, uint64_t a = 256ULL) noexcept {
    return (a <= 1ULL) ? v : ((v + a - 1ULL) & ~(a - 1ULL));
}

inline constexpr uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
    return (a <= 1u) ? v : (((v + a - 1u) / a) * a);
}

inline constexpr uint64_t kFnv1a64Offset = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1a64Prime  = 1099511628211ULL;

inline uint64_t fnv1a64_bytes(uint64_t h, const void* ptr, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0u; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnv1a64Prime;
    }
    return h;
}

template <typename T>
inline uint64_t fnv1a64_pod(uint64_t h, const T& v) noexcept {
    static_assert(std::is_trivially_copyable_v<T>, "fnv1a64_pod requires trivially copyable T");
    return fnv1a64_bytes(h, &v, sizeof(T));
}

// ============================================================================
// 1. Permanent <= 4.0 bits/elem KV Policy Gate (`enforce_4bit_kv_policy`)
// ============================================================================

enum class KvShadowKind : uint8_t {
    kCanonicalInt4Only             = 0, // INT4 packed (4.0 b/e; +0.125 b/e FP32 g256 scale)
    kCanonicalPure3BitOnly         = 1, // 3-bit Lloyd-Max FWHT-128 (3.125 b/e incl. BF16 g128 scale)
    kTransientSramTile             = 2, // Ephemeral on-chip SRAM unpack tile (0 persistent HBM b/e)
    kNativeSparseIndexerKPoolBf16  = 3, // Architectural QSA indexer K-pool [128, L/4] BF16 (0.25 b/e equiv)
    kNativeSparseIndexerKPoolFp8   = 4, // Architectural QSA indexer K-pool [128, L/4] FP8  (0.125 b/e equiv)
    kPersistentFp8ShadowFromInt4   = 5, // Persistent HBM FP8_143 shadow derived losslessly from INT4 (+8.0 b/e)
    kPersistentFp8Native           = 6, // Persistent HBM native FP8_143 KV (8.0 b/e, replaces INT4)
    kPersistentBf16IncrDeqShadow   = 7, // Persistent HBM BF16 incremental dequant shadow (+16.0 b/e)
};

struct KvPolicyGateResult {
    bool        allowed                        = false;
    double      canonical_bits_per_elem        = 0.0;
    double      extra_persistent_bits_per_elem = 0.0;
    double      total_persistent_bits_per_elem = 0.0;
    bool        violates_4bit_ceiling          = false;
    bool        requires_experimental_opt_in   = false;
    const char* code                           = "uninitialized";
    std::string reason{};
};

// Fail-closed policy gate matching `engine/src/speed_levers.cpp` (`kMaxPolicyKvBitsPerElem = 4.0`),
// `engine/include/banz/polar_qjl_kv.hpp:134` (`total_bytes * 8 <= dim * 4`), and
// `tools/check_default_profile.py:44-64, 344-369`.
//
// NOTE on derived persistent HBM shadows (`kPersistentFp8ShadowFromInt4` / `kPersistentBf16IncrDeqShadow`):
//   Even when populated solely by dequantizing canonical INT4 KV (`0` quality deviation from INT4),
//   retaining a full-sequence `8.0` or `16.0 b/e` copy in HBM multiplies persistent KV HBM usage to
//   `12.0` or `20.0 b/e`. Therefore strict default policy (`enforce_4bit_kv_policy == true`)
//   REFUSES them unless the caller passes BOTH `allow_experimental == true` AND
//   `allow_derived_dequant_shadow_override == true` (explicit owner exemption).
//   Native `> 4.0 b/e` KV (`kPersistentFp8Native`) is ALWAYS refused while `enforce_4bit_kv_policy == true`.
inline KvPolicyGateResult evaluate_kv_shadow_policy(
    bool enforce_4bit_kv_policy,
    bool allow_experimental,
    bool allow_derived_dequant_shadow_override,
    KvShadowKind kind,
    double canonical_bpe = 4.0) noexcept {
    KvPolicyGateResult r{};
    if (!std::isfinite(canonical_bpe) || canonical_bpe <= 0.0) {
        r.allowed = false;
        r.violates_4bit_ceiling = true;
        r.code = "invalid_canonical_bpe";
        r.reason = "canonical_bpe must be finite and > 0";
        return r;
    }
    r.canonical_bits_per_elem = canonical_bpe;

    if (kind == KvShadowKind::kCanonicalPure3BitOnly) {
        r.canonical_bits_per_elem = std::min(canonical_bpe, 3.125);
        r.extra_persistent_bits_per_elem = 0.0;
    } else if (kind == KvShadowKind::kCanonicalInt4Only ||
               kind == KvShadowKind::kTransientSramTile) {
        r.extra_persistent_bits_per_elem = 0.0;
    } else if (kind == KvShadowKind::kNativeSparseIndexerKPoolBf16) {
        // 1 KV head * 128 dims * 16 bits / 4 (kpool) = 512 bits/tok across
        // 2(K,V) * 2(H_kv) * 256(D) = 1,024 canonical K+V elems/tok -> 0.500 bits/elem (160 MiB @ 256K 10L).
        r.extra_persistent_bits_per_elem =
            double(kQ4IndexerKvHeads * kQ4IndexerHeadDim * 16u) /
            double(kQ4IndexerKpoolRatio * 2u * kQ4Hkv * kQ4HeadDim);
    } else if (kind == KvShadowKind::kNativeSparseIndexerKPoolFp8) {
        r.extra_persistent_bits_per_elem =
            double(kQ4IndexerKvHeads * kQ4IndexerHeadDim * 8u) /
            double(kQ4IndexerKpoolRatio * 2u * kQ4Hkv * kQ4HeadDim);
    } else if (kind == KvShadowKind::kPersistentFp8ShadowFromInt4) {
        r.extra_persistent_bits_per_elem = 8.0;
        r.requires_experimental_opt_in = true;
    } else if (kind == KvShadowKind::kPersistentFp8Native) {
        r.canonical_bits_per_elem = 8.0;
        r.extra_persistent_bits_per_elem = 0.0;
        r.requires_experimental_opt_in = true;
    } else if (kind == KvShadowKind::kPersistentBf16IncrDeqShadow) {
        r.extra_persistent_bits_per_elem = 16.0;
        r.requires_experimental_opt_in = true;
    } else {
        r.allowed = false;
        r.violates_4bit_ceiling = true;
        r.code = "unknown_shadow_kind";
        r.reason = "unrecognized KvShadowKind";
        return r;
    }

    r.total_persistent_bits_per_elem =
        r.canonical_bits_per_elem + r.extra_persistent_bits_per_elem;
    const bool canonical_over = (r.canonical_bits_per_elem > kMaxPolicyKvBitsPerElem);
    const bool total_over = (r.total_persistent_bits_per_elem > kMaxPolicyKvBitsPerElem);

    switch (kind) {
        case KvShadowKind::kCanonicalInt4Only:
        case KvShadowKind::kCanonicalPure3BitOnly:
        case KvShadowKind::kTransientSramTile:
            r.violates_4bit_ceiling = canonical_over;
            if (enforce_4bit_kv_policy && canonical_over) {
                r.allowed = false;
                r.code = "kv_policy_violation_canonical";
                r.reason = "canonical KV exceeds permanent <= 4.0 bits/elem ceiling";
            } else {
                r.allowed = true;
                r.code = "ok_policy_compliant";
                r.reason = "canonical KV <= 4.0 bits/elem with zero persistent >4-bit HBM shadow";
            }
            return r;

        case KvShadowKind::kNativeSparseIndexerKPoolBf16:
        case KvShadowKind::kNativeSparseIndexerKPoolFp8:
            // Native model architectural indexer state (distinct from canonical KV storage).
            r.violates_4bit_ceiling = canonical_over;
            if (enforce_4bit_kv_policy && canonical_over) {
                r.allowed = false;
                r.code = "kv_policy_violation_canonical";
                r.reason = "canonical KV exceeds permanent <= 4.0 bits/elem ceiling";
            } else {
                r.allowed = true;
                r.code = total_over ? "ok_native_indexer_separate_state" : "ok_within_4bit_incl_indexer";
                r.reason = "canonical KV <= 4.0 b/e; native QSA sparse_indexer K-pool is separate architectural state";
            }
            return r;

        case KvShadowKind::kPersistentFp8Native:
            r.violates_4bit_ceiling = true;
            if (enforce_4bit_kv_policy) {
                r.allowed = false;
                r.code = "kv_policy_violation_native_fp8";
                r.reason = "native FP8 KV (8.0 b/e) hard-rejected by enforce_4bit_kv_policy=true";
            } else if (!allow_experimental) {
                r.allowed = false;
                r.code = "experimental_gate_required";
                r.reason = "native FP8 KV requires allow_experimental=true";
            } else {
                r.allowed = true;
                r.code = "ok_experimental_policy_off";
                r.reason = "allowed only because enforce_4bit_kv_policy=false and allow_experimental=true";
            }
            return r;

        case KvShadowKind::kPersistentFp8ShadowFromInt4:
        case KvShadowKind::kPersistentBf16IncrDeqShadow:
            r.violates_4bit_ceiling = total_over;
            if (enforce_4bit_kv_policy && canonical_over) {
                r.allowed = false;
                r.code = "kv_policy_violation_canonical";
                r.reason = "canonical KV exceeds permanent <= 4.0 bits/elem ceiling";
            } else if (enforce_4bit_kv_policy && !allow_derived_dequant_shadow_override) {
                r.allowed = false;
                r.code = (kind == KvShadowKind::kPersistentFp8ShadowFromInt4)
                             ? "kv_policy_violation_fp8_shadow"
                             : "kv_policy_violation_bf16_shadow";
                r.reason = "persistent >4-bit HBM dequant shadow rejected by strict enforce_4bit_kv_policy=true "
                           "(use SharedM64 INT4 + SRAM tiles or pass explicit owner-approved override)";
            } else if (!allow_experimental) {
                r.allowed = false;
                r.code = "experimental_gate_required";
                r.reason = "persistent HBM KV dequant shadow requires allow_experimental=true";
            } else {
                r.allowed = true;
                r.code = enforce_4bit_kv_policy ? "ok_owner_override_derived_shadow"
                                                : "ok_experimental_policy_off";
                r.reason = "INT4-derived persistent HBM shadow explicitly enabled by opt-in override";
            }
            return r;
    }
    r.allowed = false;
    r.code = "unreachable";
    return r;
}

// ============================================================================
// 2. Fable #18: Single-Chain DFlash2 Drafter Helpers (`3.53 ms -> ~1.53 ms`)
// ============================================================================

// Position-invariant and token-invariant cache key for the single-doorbell DFlash2
// `PreparedChain` (5 layers + lm_head + topk + rank-256 selector + optional folded rollback).
// Dynamic `cur_pos` and `anchor_id` values MUST live in device slab memory, NEVER in this key!
struct Df2SingleChainKey {
    uint64_t kernel_epoch              = 0ULL;
    uint32_t batch                     = 1u;
    uint32_t active_vocab              = kQ4VocabSize;
    uint32_t pchain_max_bars           = 0u;
    uint32_t swa_mme_bucket            = 0u;     // 0 = TPC k_attn, else MME SWA bucket (e.g. 2048)
    uint8_t  compact_topk              = 1u;     // 1 when B==1 && !hook (M_lm = 7 instead of 8)
    uint8_t  use_lm_head_fp8           = 1u;     // per-tensor FP8_143 lm_head
    uint8_t  use_layer_fp8             = 0u;     // Phase 3b: FP8_143 5L drafter linear weights
    uint8_t  use_fused_qkn_rope_scat   = 0u;     // fuses q/k norm + rope + kv scatter (-10 bars, -15 ops)
    uint8_t  use_fused_conv_resnorm    = 0u;     // fuses conv2(side=1) + res_rmsnorm (-10 bars, -10 ops)
    uint8_t  use_fused_emb_in0         = 0u;     // fuses embed + L0 input rmsnorm (-1 bar, -1 op)
    uint8_t  use_fused_sel_scale       = 0u;     // folds x_scale * w_scale into selector (-2 bars, -2 ops)
    uint8_t  use_sram_draft_act        = 0u;     // pins B=1 ~0.5 MiB draft acts in SRAM tail (-0.16 ms)
    uint8_t  topk_col_splits           = 1u;     // 1 = baseline 7 TPCs, 3 = 21-TPC shard split
    uint8_t  folded_rollback_accept    = 0u;     // 0 = separate commit, 1..8 = folded into front of chain
    uint8_t  rollback_slot_idx         = 0u;     // active sequence slot when folded_rollback_accept > 0
    uint8_t  rollback_has_ple_hist     = 1u;     // seq_pos > 0 flag for PLE dilated d=3 conv commit
    uint8_t  prepared_chain            = 1u;
    uint8_t  pchain_autosig            = 1u;
    uint8_t  pchain_preload            = 1u;
    uint8_t  pchain_dep_waits          = 1u;
    uint8_t  epoch_snapshot            = 1u;

    uint64_t hash64() const noexcept {
        uint64_t h = 0xDF2D8AF750003001ULL;
        h = fnv1a64_pod(h, kernel_epoch);
        h = fnv1a64_pod(h, batch);
        h = fnv1a64_pod(h, active_vocab);
        h = fnv1a64_pod(h, pchain_max_bars);
        h = fnv1a64_pod(h, swa_mme_bucket);
        h = fnv1a64_pod(h, compact_topk);
        h = fnv1a64_pod(h, use_lm_head_fp8);
        h = fnv1a64_pod(h, use_layer_fp8);
        h = fnv1a64_pod(h, use_fused_qkn_rope_scat);
        h = fnv1a64_pod(h, use_fused_conv_resnorm);
        h = fnv1a64_pod(h, use_fused_emb_in0);
        h = fnv1a64_pod(h, use_fused_sel_scale);
        h = fnv1a64_pod(h, use_sram_draft_act);
        h = fnv1a64_pod(h, topk_col_splits);
        h = fnv1a64_pod(h, folded_rollback_accept);
        h = fnv1a64_pod(h, rollback_slot_idx);
        h = fnv1a64_pod(h, rollback_has_ple_hist);
        h = fnv1a64_pod(h, prepared_chain);
        h = fnv1a64_pod(h, pchain_autosig);
        h = fnv1a64_pod(h, pchain_preload);
        h = fnv1a64_pod(h, pchain_dep_waits);
        h = fnv1a64_pod(h, epoch_snapshot);
        return h;
    }

    bool operator==(const Df2SingleChainKey& o) const noexcept {
        return kernel_epoch == o.kernel_epoch &&
               batch == o.batch &&
               active_vocab == o.active_vocab &&
               pchain_max_bars == o.pchain_max_bars &&
               swa_mme_bucket == o.swa_mme_bucket &&
               compact_topk == o.compact_topk &&
               use_lm_head_fp8 == o.use_lm_head_fp8 &&
               use_layer_fp8 == o.use_layer_fp8 &&
               use_fused_qkn_rope_scat == o.use_fused_qkn_rope_scat &&
               use_fused_conv_resnorm == o.use_fused_conv_resnorm &&
               use_fused_emb_in0 == o.use_fused_emb_in0 &&
               use_fused_sel_scale == o.use_fused_sel_scale &&
               use_sram_draft_act == o.use_sram_draft_act &&
               topk_col_splits == o.topk_col_splits &&
               folded_rollback_accept == o.folded_rollback_accept &&
               rollback_slot_idx == o.rollback_slot_idx &&
               rollback_has_ple_hist == o.rollback_has_ple_hist &&
               prepared_chain == o.prepared_chain &&
               pchain_autosig == o.pchain_autosig &&
               pchain_preload == o.pchain_preload &&
               pchain_dep_waits == o.pchain_dep_waits &&
               epoch_snapshot == o.epoch_snapshot;
    }
};

// SWA-2048 ring block indexing & C2/C3 safety guards matching `dflash2_conv_bf16`.
inline constexpr uint32_t df2_ring_phys_block(uint32_t seq_idx, uint32_t pos) noexcept {
    const uint32_t logical_blk = pos / kDf2RingBlockTokens;
    return seq_idx * kDf2RingBlocks + (logical_blk % kDf2RingBlocks);
}

inline constexpr uint32_t df2_ring_slot_in_block(uint32_t pos) noexcept {
    return pos % kDf2RingBlockTokens;
}

inline bool validate_df2_draft_positions(uint32_t batch,
                                         const int32_t* cur_pos_b,
                                         uint32_t df2_max_pos,
                                         std::string* err = nullptr,
                                         uint32_t block_size = kDf2BlockSize) noexcept {
    if (batch == 0u || !cur_pos_b || block_size == 0u || block_size > kDf2MaxBlockSize) {
        if (err) *err = "empty batch, null cur_pos_b, or invalid block_size";
        return false;
    }
    for (uint32_t b = 0u; b < batch; ++b) {
        if (cur_pos_b[b] < 0 ||
            static_cast<uint64_t>(cur_pos_b[b]) + block_size >= df2_max_pos) {
            if (err) {
                *err = "DFlash2 C3 OOB cur_pos[" + std::to_string(b) + "]=" +
                       std::to_string(cur_pos_b[b]) + " blk=" + std::to_string(block_size) +
                       " max_pos=" + std::to_string(df2_max_pos);
            }
            return false;
        }
    }
    return true;
}

// Coalesced DFlash2 H2D upload slab (replaces 5 blocking `h2d()` calls in `df2_draft_block`!).
//   - Dynamic slab (uploaded ONCE per cycle via 1 PDMA doorbell):
//       [bonus_ids: INT32[B]] [cur_pos: INT32[B]] (optional [attn_meta: INT32[4, B*blk]])
//   - Static slab (uploaded ONLY when `(B, active_vocab, compact_topk, block_size)` changes):
//       [blk_seq: INT32[B*blk]] [tk_lim: INT32[M_lm]]
struct Df2HostUploadSlabLayout {
    uint32_t batch              = 0u;
    uint32_t block_size         = kDf2BlockSize;
    uint32_t m_rows             = 0u; // B * block_size
    uint32_t m_lm               = 0u; // (compact && B==1 && blk==8) ? 7 : B * block_size
    bool     device_builds_meta = false;

    uint64_t dyn_off_bonus      = 0ULL;
    uint64_t dyn_off_cur_pos    = 0ULL;
    uint64_t dyn_off_meta       = 0ULL; // 0 when device_builds_meta == true
    uint64_t dyn_total_bytes    = 0ULL;

    uint64_t stat_off_blk_seq   = 0ULL;
    uint64_t stat_off_tk_lim    = 0ULL;
    uint64_t stat_total_bytes   = 0ULL;

    static Df2HostUploadSlabLayout compute(uint32_t B,
                                           bool compact_topk,
                                           bool dev_builds_meta = false,
                                           uint64_t align = 16ULL,
                                           uint32_t blk = kDf2BlockSize) noexcept {
        Df2HostUploadSlabLayout l{};
        const uint32_t eff_blk = (blk >= 2u && blk <= kDf2MaxBlockSize) ? blk : kDf2BlockSize;
        l.batch = B;
        l.block_size = eff_blk;
        l.m_rows = B * eff_blk;
        l.m_lm = (compact_topk && B == 1u && eff_blk == kDf2BlockSize) ? kDf2DraftK : l.m_rows;
        l.device_builds_meta = dev_builds_meta;

        uint64_t cur = 0ULL;
        l.dyn_off_bonus = cur;
        cur = align_up_u64(cur + uint64_t(B) * 4ULL, align);
        l.dyn_off_cur_pos = cur;
        cur = align_up_u64(cur + uint64_t(B) * 4ULL, align);
        if (!dev_builds_meta) {
            l.dyn_off_meta = cur;
            cur = align_up_u64(cur + uint64_t(l.m_rows) * 16ULL, align);
        }
        l.dyn_total_bytes = cur;

        uint64_t sc = 0ULL;
        l.stat_off_blk_seq = sc;
        sc = align_up_u64(sc + uint64_t(l.m_rows) * 4ULL, align);
        l.stat_off_tk_lim = sc;
        sc = align_up_u64(sc + uint64_t(l.m_lm) * 4ULL, align);
        l.stat_total_bytes = sc;
        return l;
    }
};

// Tracks whether static `[blk_seq, tk_lim]` slab is already uploaded on device.
struct Df2StaticSlabState {
    uint32_t batch        = 0u;
    uint32_t active_vocab = 0u;
    uint32_t block_size   = kDf2BlockSize;
    bool     compact_topk = false;
    bool     valid        = false;

    bool needs_upload(uint32_t B, uint32_t vocab, bool compact,
                      uint32_t blk = kDf2BlockSize) const noexcept {
        return !valid || batch != B || active_vocab != vocab ||
               compact_topk != compact || block_size != blk;
    }
    void mark_uploaded(uint32_t B, uint32_t vocab, bool compact,
                       uint32_t blk = kDf2BlockSize) noexcept {
        batch = B;
        active_vocab = vocab;
        compact_topk = compact;
        block_size = blk;
        valid = true;
    }
    void invalidate() noexcept { valid = false; }
};

inline bool pack_df2_dynamic_slab(const Df2HostUploadSlabLayout& lay,
                                  const int32_t* anchor_ids,
                                  const int32_t* cur_pos_b,
                                  uint32_t df2_max_pos,
                                  std::vector<uint8_t>& out_buf,
                                  std::string* err = nullptr) {
    const uint32_t eff_blk = (lay.block_size >= 2u && lay.block_size <= kDf2MaxBlockSize)
                                 ? lay.block_size : kDf2BlockSize;
    if (!anchor_ids || !validate_df2_draft_positions(lay.batch, cur_pos_b, df2_max_pos, err, eff_blk)) {
        if (!anchor_ids && err) *err = "null anchor_ids";
        return false;
    }
    out_buf.assign(static_cast<size_t>(lay.dyn_total_bytes), 0u);
    std::memcpy(out_buf.data() + lay.dyn_off_bonus, anchor_ids, size_t(lay.batch) * 4u);
    std::memcpy(out_buf.data() + lay.dyn_off_cur_pos, cur_pos_b, size_t(lay.batch) * 4u);
    if (!lay.device_builds_meta) {
        auto* mp = reinterpret_cast<int32_t*>(out_buf.data() + lay.dyn_off_meta);
        for (uint32_t b = 0u; b < lay.batch; ++b) {
            const int32_t kv_len = cur_pos_b[b] + static_cast<int32_t>(eff_blk);
            for (uint32_t r = 0u; r < eff_blk; ++r) {
                const size_t idx = (size_t(b) * eff_blk + r) * 4u;
                mp[idx + 0u] = kv_len;
                mp[idx + 1u] = cur_pos_b[b] + static_cast<int32_t>(r);
                mp[idx + 2u] = 0;
                mp[idx + 3u] = 0;
            }
        }
    }
    return true;
}

inline void pack_df2_static_slab(const Df2HostUploadSlabLayout& lay,
                                 uint32_t active_vocab,
                                 std::vector<uint8_t>& out_buf) {
    const uint32_t eff_blk = (lay.block_size >= 2u && lay.block_size <= kDf2MaxBlockSize)
                                 ? lay.block_size : kDf2BlockSize;
    out_buf.assign(static_cast<size_t>(lay.stat_total_bytes), 0u);
    auto* seqp = reinterpret_cast<int32_t*>(out_buf.data() + lay.stat_off_blk_seq);
    for (uint32_t b = 0u; b < lay.batch; ++b) {
        for (uint32_t r = 0u; r < eff_blk; ++r) {
            seqp[size_t(b) * eff_blk + r] = static_cast<int32_t>(b);
        }
    }
    auto* limp = reinterpret_cast<int32_t*>(out_buf.data() + lay.stat_off_tk_lim);
    for (uint32_t r = 0u; r < lay.m_lm; ++r) {
        limp[r] = static_cast<int32_t>(active_vocab);
    }
}

// Balanced 128-aligned column-split Top-K shard plan (`7 -> 21` active TPCs for `B=1`!).
// Because `dflash2_selector_bf16` mode 1 selects top-16 descending (tie-break: lowest token ID)
// from ANY unsorted `K_in <= 64` buffer, splitting `V=248320` across `3` TPCs emitting `16`
// local winners each (`3 * 16 = 48 <= 64`) is 100% mathematically lossless and exact!
struct Df2TopkShard {
    uint32_t col_start = 0u;
    uint32_t col_len   = 0u;
    uint32_t out_off   = 0u;
};

struct Df2TopkShardPlan {
    bool                     valid            = false;
    uint32_t                 active_vocab     = 0u;
    uint32_t                 m_lm             = 0u;
    uint32_t                 splits_per_row   = 1u;
    uint32_t                 active_tpcs      = 0u;
    uint32_t                 k_per_shard      = kDf2TopkSel;
    uint32_t                 total_k_in       = kDf2TopkIn;
    std::vector<Df2TopkShard> shards{};
};

inline Df2TopkShardPlan plan_df2_split_topk(uint32_t active_vocab,
                                            uint32_t m_lm,
                                            uint32_t num_tpcs = kGaudi2NumTpcs,
                                            uint32_t k_per_shard = kDf2TopkSel,
                                            uint32_t max_k_in = kDf2TopkIn) {
    Df2TopkShardPlan p{};
    if (active_vocab == 0u || m_lm == 0u || num_tpcs == 0u ||
        k_per_shard < kDf2TopkSel || k_per_shard > max_k_in) {
        return p;
    }
    const uint32_t max_by_tpc = std::max(1u, num_tpcs / m_lm);
    const uint32_t max_by_k   = std::max(1u, max_k_in / k_per_shard);
    const uint32_t splits     = std::min(max_by_tpc, max_by_k);
    const uint32_t raw_chunk  = (active_vocab + splits - 1u) / splits;
    const uint32_t chunk_128  = align_up_u32(raw_chunk, 128u);

    p.active_vocab = active_vocab;
    p.m_lm = m_lm;
    p.k_per_shard = k_per_shard;
    uint32_t cur = 0u;
    for (uint32_t s = 0u; s < splits && cur < active_vocab; ++s) {
        const uint32_t len = std::min(chunk_128, active_vocab - cur);
        p.shards.push_back(Df2TopkShard{cur, len, s * k_per_shard});
        cur += len;
    }
    p.splits_per_row = static_cast<uint32_t>(p.shards.size());
    p.active_tpcs = std::min(num_tpcs, p.m_lm * p.splits_per_row);
    p.total_k_in = (p.splits_per_row == 1u) ? max_k_in : (p.splits_per_row * k_per_shard);
    p.valid = (cur == active_vocab) && (p.total_k_in <= max_k_in);
    return p;
}

// Descriptor spec for folding `commit_verify_rollback` (`30` GDN conv1d copies + `1` PLE d=3 commit)
// into the front of `df2_draft_block` (zero data dependency between rollback & DFlash2 drafter!).
struct Df2RollbackFoldSpec {
    bool                                    valid            = false;
    uint32_t                                slot_idx         = 0u;
    uint32_t                                accept_cnt       = 0u; // 1..block_size
    uint32_t                                block_size       = kDf2BlockSize;
    uint32_t                                ple_has_hist     = 0u;
    uint32_t                                tpc_ops          = 31u; // 30 GDN conv1d + 1 PLE commit
    uint64_t                                gdn_slot_bytes   = uint64_t(kQ4GdnQkvDim) * 3ULL * 2ULL; // 48 KiB
    uint64_t                                gdn_src_off      = 0ULL;
    uint64_t                                gdn_dst_off      = 0ULL;
    uint64_t                                ple_state_off    = 0ULL;
    std::array<uint32_t, 4>                 ple_srfs{};
};

inline Df2RollbackFoldSpec make_df2_rollback_fold_spec(uint32_t slot_idx,
                                                       uint32_t max_batch,
                                                       uint32_t prev_seq_pos,
                                                       uint32_t accept_cnt,
                                                       uint32_t block_size = kDf2BlockSize,
                                                       uint32_t cow_slots_per_seq = kDf2BlockSize,
                                                       uint32_t conv_cow_base = UINT32_MAX) noexcept {
    Df2RollbackFoldSpec s{};
    if (slot_idx >= max_batch || block_size == 0u || block_size > kDf2MaxBlockSize ||
        cow_slots_per_seq == 0u || cow_slots_per_seq > kDf2MaxBlockSize ||
        block_size > cow_slots_per_seq ||
        accept_cnt == 0u || accept_cnt > block_size) {
        return s;
    }
    const uint32_t base_slot = (conv_cow_base != UINT32_MAX) ? conv_cow_base : (slot_idx * cow_slots_per_seq);
    s.valid = true;
    s.slot_idx = slot_idx;
    s.accept_cnt = accept_cnt;
    s.block_size = block_size;
    s.ple_has_hist = (prev_seq_pos > 0u) ? 1u : 0u;
    s.tpc_ops = kQ4NumGdnLayers + 1u;
    s.gdn_src_off = uint64_t(base_slot + (accept_cnt - 1u)) * s.gdn_slot_bytes;
    s.gdn_dst_off = uint64_t(slot_idx) * s.gdn_slot_bytes;
    s.ple_state_off = uint64_t(slot_idx) * 9ULL * kQ4Hidden4 * 2ULL;
    s.ple_srfs = {1u, s.ple_has_hist, block_size, accept_cnt};
    return s;
}

// Exact op, barrier, weight, and latency budget model for `df2_draft_block`.
// Baseline (`use_lm_head_fp8=1`, all Phase-3 flags 0) reproduces live `[PCHAIN] tag=df2_draft`:
//   `tpc_ops=78, mme_ops=42, total_ops=120, inner_barriers=94, outer_barriers=1` EXACTLY!
// BF16 lm_head (`use_lm_head_fp8=0`, all Phase-3 flags 0) reproduces `QWEN4_PREPARED_CHAIN_RECEIPT`:
//   `tpc_ops=75, mme_ops=42, total_ops=117, inner_barriers=91, outer_barriers=1` EXACTLY!
struct Df2ChainOpCounts {
    uint32_t tpc_ops             = 0u;
    uint32_t mme_ops             = 0u;
    uint32_t total_ops           = 0u;
    uint32_t inner_barriers      = 0u;
    uint32_t outer_barriers      = 1u;
    uint32_t per_step_h2d_calls  = 1u; // 5 baseline, 1 coalesced
    uint32_t per_step_d2h_calls  = 1u;
    uint64_t layer_weight_bytes  = 0ULL;
    uint64_t lm_head_weight_bytes= 0ULL;
    uint64_t hproj_weight_bytes  = 0ULL;
    uint64_t total_weight_bytes  = 0ULL;
    double   hbm_weight_floor_ms = 0.0;
    double   est_total_draft_ms  = 0.0; // calibrated to live f6/f1 `3.53 ms` @ ctx~220
};

inline uint64_t df2_one_layer_linear_elems() noexcept {
    // attn_conv_kp(2048*512) + q(2048^2) + k(2048*256) + v(2048*256) + o(2048^2) +
    // mlp_conv_kp(2048*512) + gate_up(2048*12288) + down(6144*2048) = 49,283,072 elems/layer
    return uint64_t(kQ4Hidden) * (512ULL + 2048ULL + 256ULL + 256ULL + 2048ULL +
                                  512ULL + 2ULL * kDf2Inter + kDf2Inter);
}

inline uint64_t df2_one_layer_small_bf16_bytes() noexcept {
    // 2 * base_kernel [2,2,2048] + in_norm [2048] + post_norm [2048] + q_norm [128] + k_norm [128]
    return (2ULL * 4ULL * kQ4Hidden + 2ULL * kQ4Hidden + 2ULL * kDf2HeadDim) * 2ULL;
}

inline Df2ChainOpCounts compute_df2_chain_counts(const Df2SingleChainKey& key,
                                                 bool coalesced_h2d = false,
                                                 uint32_t avg_ctx_tokens = 220u) noexcept {
    Df2ChainOpCounts c{};
    // Prologue: sel_build, embed, in_norm0 (or fused embed+in_norm0)
    const uint32_t pro_tpc = key.use_fused_emb_in0 ? 2u : 3u;
    const uint32_t pro_bar = key.use_fused_emb_in0 ? 2u : 3u;

    // Optional folded commit_verify_rollback (31 TPC ops in 1 parallel front group with sel_build -> 0 extra bar!)
    const uint32_t rb_tpc = (key.folded_rollback_accept > 0u) ? (kQ4NumGdnLayers + 1u) : 0u;

    // Per drafter layer (baseline: 14 TPC, 8 MME, 17 barriers)
    uint32_t l_tpc = 14u;
    uint32_t l_mme = 8u;
    uint32_t l_bar = 17u;
    if (key.use_fused_qkn_rope_scat) {
        // {q_norm,k_norm} + {rope_q,rope_k,scat_v} + scat_k (6 ops, 3 bars) ->
        // {q_norm_rope, k_norm_rope_scat, scat_v} (3 ops, 1 bar)
        l_tpc -= 3u;
        l_bar -= 2u;
    }
    if (key.use_fused_conv_resnorm) {
        // Both attn and mlp: conv2(side=1) + res_rmsnorm -> 1 fused op (-2 ops, -2 bars)
        l_tpc -= 2u;
        l_bar -= 2u;
    }
    if (key.swa_mme_bucket > 0u) {
        // Replace 1 TPC k_attn with MME QK + TPC softmax + MME PV (approx +2 MME, +0 TPC, +2 bars)
        l_mme += 2u;
        l_bar += 2u;
    }

    // Epilogue
    uint32_t epi_tpc = 0u;
    uint32_t epi_mme = 2u; // hproj + lm_head
    uint32_t epi_bar = 0u;
    if (key.use_lm_head_fp8) {
        // {hproj, f8_quant} (1) -> lm_head_f8 (2) -> topk (3) -> [sc_x (4) -> sc_w (5)] -> sel_walk (6)
        epi_tpc = key.use_fused_sel_scale ? 3u : 5u;
        epi_bar = key.use_fused_sel_scale ? 4u : 6u;
    } else {
        // {lm_head, hproj} (1) -> topk (2) -> sel_walk (3)
        epi_tpc = 2u;
        epi_bar = 3u;
    }

    c.tpc_ops = pro_tpc + rb_tpc + kDf2Layers * l_tpc + epi_tpc;
    c.mme_ops = kDf2Layers * l_mme + epi_mme;
    c.total_ops = c.tpc_ops + c.mme_ops;
    c.inner_barriers = pro_bar + kDf2Layers * l_bar + epi_bar;
    c.outer_barriers = key.prepared_chain ? 1u : c.inner_barriers;
    c.per_step_h2d_calls = coalesced_h2d ? 1u : 5u;
    c.per_step_d2h_calls = 1u;

    const uint64_t lin_elem_b = key.use_layer_fp8 ? 1ULL : 2ULL;
    c.layer_weight_bytes = kDf2Layers * (df2_one_layer_linear_elems() * lin_elem_b +
                                         df2_one_layer_small_bf16_bytes());
    c.lm_head_weight_bytes = uint64_t(key.active_vocab) * kQ4Hidden * (key.use_lm_head_fp8 ? 1ULL : 2ULL);
    c.hproj_weight_bytes = uint64_t(kDf2SelRank) * kQ4Hidden * 2ULL;
    c.total_weight_bytes = c.layer_weight_bytes + c.lm_head_weight_bytes + c.hproj_weight_bytes;
    c.hbm_weight_floor_ms = double(c.total_weight_bytes) / (kGaudi2HbmBwGBs * 1.0e6);

    // Calibrated stage latency budget anchored to live Qwen4 Card 4 `f1`/`f6` (`3.53 ms` @ ctx=220).
    // Note: MME SWA-2048's extra `+2` inner barriers/layer (`+10` total) are already included inside
    // `t_attn = 0.12 ms`, so subtract them from `t_bar_tpc` to avoid double counting.
    const double t_io = coalesced_h2d ? 0.08 : 0.24;
    const double t_mme_layers = key.use_layer_fp8 ? 0.24 : 0.42;
    const double t_lm = (double(c.lm_head_weight_bytes) / 508.559e6) * 0.26;
    const uint32_t non_swa_bars = (key.swa_mme_bucket > 0u && c.inner_barriers >= 2u * kDf2Layers)
                                      ? (c.inner_barriers - 2u * kDf2Layers)
                                      : c.inner_barriers;
    const double t_bar_tpc = std::max(0.0, 0.85 * (double(non_swa_bars) / 94.0) -
                                               (key.use_sram_draft_act ? 0.16 : 0.0));
    const uint32_t eff_ctx = std::min(avg_ctx_tokens, kDf2SwaWindow);
    const double t_attn = (key.swa_mme_bucket > 0u)
                              ? 0.12
                              : (0.14 + 0.00141 * double(eff_ctx)); // ~0.45 ms @ 220, ~3.03 ms @ 2048
    const double t_topk_base = 1.05 * (double(key.active_vocab) / double(kQ4VocabSize));
    const double t_topk = (key.topk_col_splits <= 1u)
                              ? t_topk_base
                              : (t_topk_base / std::min(4.2, double(key.topk_col_splits) * 1.40));
    const double t_sel = key.use_fused_sel_scale ? 0.10 : 0.26;
    c.est_total_draft_ms = t_io + t_mme_layers + t_lm + t_bar_tpc + t_attn + t_topk + t_sel;
    return c;
}

// Symbolic stage entry describing each barrier group inside `df2_draft_block`.
struct Df2StageGroup {
    const char* name;
    int32_t     layer;   // -1 = prologue/epilogue, 0..4 = drafter layer
    uint8_t     tpc_cnt;
    uint8_t     mme_cnt;
};

inline std::vector<Df2StageGroup> build_df2_stage_schedule(const Df2SingleChainKey& key) {
    std::vector<Df2StageGroup> out;
    out.reserve(100u);
    const uint8_t rb = (key.folded_rollback_accept > 0u) ? static_cast<uint8_t>(kQ4NumGdnLayers + 1u) : 0u;
    out.push_back({"sel_build_and_opt_rollback", -1, static_cast<uint8_t>(1u + rb), 0u});
    if (key.use_fused_emb_in0) {
        out.push_back({"fused_embed_in_norm0", -1, 1u, 0u});
    } else {
        out.push_back({"embed_lookup", -1, 1u, 0u});
        out.push_back({"in_norm0", -1, 1u, 0u});
    }
    for (int32_t l = 0; l < static_cast<int32_t>(kDf2Layers); ++l) {
        out.push_back({"attn_conv_kp", l, 0u, 1u});
        out.push_back({"attn_conv_pre", l, 1u, 0u});
        out.push_back({"qkv_proj", l, 0u, 3u});
        if (key.use_fused_qkn_rope_scat) {
            out.push_back({"fused_qkn_rope_kv_scatter", l, 3u, 0u});
        } else {
            out.push_back({"qk_norm", l, 2u, 0u});
            out.push_back({"rope_qk_scatter_v", l, 3u, 0u});
            out.push_back({"scatter_k", l, 1u, 0u});
        }
        if (key.swa_mme_bucket > 0u) {
            out.push_back({"swa_mme_qk", l, 0u, 1u});
            out.push_back({"swa_softmax", l, 1u, 0u});
            out.push_back({"swa_mme_pv", l, 0u, 1u});
        } else {
            out.push_back({"swa_tpc_attn", l, 1u, 0u});
        }
        out.push_back({"o_proj", l, 0u, 1u});
        if (key.use_fused_conv_resnorm) {
            out.push_back({"fused_attn_conv_post_resnorm", l, 1u, 0u});
        } else {
            out.push_back({"attn_conv_post", l, 1u, 0u});
            out.push_back({"res_post_norm", l, 1u, 0u});
        }
        out.push_back({"mlp_conv_kp", l, 0u, 1u});
        out.push_back({"mlp_conv_pre", l, 1u, 0u});
        out.push_back({"gate_up_proj", l, 0u, 1u});
        out.push_back({"swiglu", l, 1u, 0u});
        out.push_back({"down_proj", l, 0u, 1u});
        if (key.use_fused_conv_resnorm) {
            out.push_back({"fused_mlp_conv_post_resnorm", l, 1u, 0u});
        } else {
            out.push_back({"mlp_conv_post", l, 1u, 0u});
            out.push_back({"res_next_norm", l, 1u, 0u});
        }
    }
    if (key.use_lm_head_fp8) {
        out.push_back({"hproj_and_f8_quant", -1, 1u, 1u});
        out.push_back({"lm_head_fp8", -1, 0u, 1u});
        out.push_back({"radix_topk", -1, 1u, 0u});
        if (!key.use_fused_sel_scale) {
            out.push_back({"topk_rescale_x", -1, 1u, 0u});
            out.push_back({"topk_rescale_w", -1, 1u, 0u});
        }
    } else {
        out.push_back({"lm_head_and_hproj", -1, 0u, 2u});
        out.push_back({"radix_topk", -1, 1u, 0u});
    }
    out.push_back({"selector_walk", -1, 1u, 0u});
    return out;
}

// ============================================================================
// 3. Fable #19: 256K Shared-Prefix M=64 (h_kv=2) & Zero-Thrash SCAL Planner
// ============================================================================

// Splits a single-sequence causal speculative verify block (`rows = T in 1..8` at `seq_pos`)
// into:
//   - Shared prefix `[0, prefix_len)` attended simultaneously by ALL `rows` via `M = rows * q_per_kv`
//     (eliminates 8x redundant KV unpack & 5.55x redundant ECB bloat on TP1 `h_kv=2`!).
//   - Tiny causal suffix `[prefix_len, seq_pos + r]` for each verify token `r = 0..rows-1`.
struct Q4LongCtxVerifySplit {
    bool     valid          = false;
    bool     has_prefix     = false;
    uint32_t seq_pos        = 0u;
    uint32_t verify_rows    = 0u;
    uint32_t prefix_len     = 0u; // Exact shared token count read via device tensor `s_qsa_sl_pre[0]`
    uint32_t prefix_bucket  = 0u; // Cached tile-multiple bucket (stable for `tile_len` generated tokens!)
    uint32_t prefix_tiles_per_kvh = 0u;
    uint32_t suffix_start   = 0u;
    uint32_t suffix_max_len = 0u; // `8` when unaligned, `<= 135` when 128-aligned
    uint32_t m_prefix       = 0u; // `verify_rows * q_per_kv` (64 for T=8, q_per_kv=8)
    uint32_t kv_heads       = kQ4Hkv;
    std::array<uint32_t, 8> suffix_row_lens{};
};

inline Q4LongCtxVerifySplit plan_q4_verify_split(uint32_t seq_pos,
                                                 uint32_t verify_rows,
                                                 uint32_t tile_len,
                                                 uint32_t q_per_kv = kQ4QPerKv,
                                                 uint32_t kv_heads = kQ4Hkv,
                                                 uint32_t block_tokens = kQ4KvBlockTokens,
                                                 bool align_prefix_to_block = false) noexcept {
    Q4LongCtxVerifySplit s{};
    if (verify_rows == 0u || verify_rows > 8u || tile_len == 0u || (tile_len & 255u) != 0u ||
        q_per_kv == 0u || kv_heads == 0u || block_tokens == 0u) {
        return s;
    }
    s.valid = true;
    s.seq_pos = seq_pos;
    s.verify_rows = verify_rows;
    s.prefix_len = align_prefix_to_block ? ((seq_pos / block_tokens) * block_tokens) : seq_pos;
    s.has_prefix = (s.prefix_len > 0u);
    s.prefix_bucket = s.has_prefix ? align_up_u32(s.prefix_len, tile_len) : 0u;
    s.prefix_tiles_per_kvh = s.has_prefix ? (s.prefix_bucket / tile_len) : 0u;
    s.suffix_start = s.prefix_len;
    s.m_prefix = verify_rows * q_per_kv;
    s.kv_heads = kv_heads;
    for (uint32_t r = 0u; r < verify_rows; ++r) {
        const uint32_t sl = (seq_pos - s.prefix_len) + r + 1u;
        s.suffix_row_lens[r] = sl;
        s.suffix_max_len = std::max(s.suffix_max_len, sl);
    }
    return s;
}

// Q head-group remap solving `h_kv == 2` contiguous `M = rows * q_per_kv` packing in SRAM:
//   Runner layout:  `[D, H_q, rows]` (row-major `idx = r * H_q + h`)
//   Grouped layout: `[D, q_per_kv, rows, H_kv]` (row-major `idx = kv_h * (rows * q_per_kv) + r * q_per_kv + q_in_kv`)
inline constexpr uint32_t q_row_interleaved_to_kv_grouped(uint32_t r,
                                                          uint32_t h,
                                                          uint32_t rows,
                                                          uint32_t h_q,
                                                          uint32_t h_kv) noexcept {
    const uint32_t q_per_kv = h_q / h_kv;
    const uint32_t kv_h = h / q_per_kv;
    const uint32_t q_local = h % q_per_kv;
    return kv_h * (rows * q_per_kv) + r * q_per_kv + q_local;
}

inline constexpr std::pair<uint32_t, uint32_t> q_row_kv_grouped_to_interleaved(
    uint32_t grouped_row,
    uint32_t rows,
    uint32_t h_q,
    uint32_t h_kv) noexcept {
    const uint32_t q_per_kv = h_q / h_kv;
    const uint32_t span = rows * q_per_kv;
    const uint32_t kv_h = grouped_row / span;
    const uint32_t rem = grouped_row % span;
    const uint32_t r = rem / q_per_kv;
    const uint32_t q_local = rem % q_per_kv;
    return {r, kv_h * q_per_kv + q_local};
}

// Exact online-softmax 2-way merge (`(o_a, m_a, l_a) + (o_b, m_b, l_b) -> out_norm`),
// numerically safe for empty prefix (`l_a == 0`), empty suffix (`l_b == 0`), and `-inf` maxes.
// Mirrors `banz_mme_attn_tile_bf16.c` Mode 3 `kFlagMergeTwo | kFlagFinalizeBf16`.
inline void merge_online_softmax_pair(const float* o_a, float m_a, float l_a,
                                      const float* o_b, float m_b, float l_b,
                                      uint32_t d_head,
                                      float* out_norm,
                                      float* out_m = nullptr,
                                      float* out_l = nullptr) noexcept {
    const bool va = (l_a > 0.0f) && std::isfinite(m_a);
    const bool vb = (l_b > 0.0f) && std::isfinite(m_b);
    if (!va && !vb) {
        for (uint32_t d = 0u; d < d_head; ++d) out_norm[d] = 0.0f;
        if (out_m) *out_m = -1.0e30f;
        if (out_l) *out_l = 0.0f;
        return;
    }
    if (va && !vb) {
        const double inv = 1.0 / double(l_a);
        for (uint32_t d = 0u; d < d_head; ++d) out_norm[d] = static_cast<float>(double(o_a[d]) * inv);
        if (out_m) *out_m = m_a;
        if (out_l) *out_l = l_a;
        return;
    }
    if (!va && vb) {
        const double inv = 1.0 / double(l_b);
        for (uint32_t d = 0u; d < d_head; ++d) out_norm[d] = static_cast<float>(double(o_b[d]) * inv);
        if (out_m) *out_m = m_b;
        if (out_l) *out_l = l_b;
        return;
    }
    const double m_new = std::max(double(m_a), double(m_b));
    const double wa = std::exp(double(m_a) - m_new);
    const double wb = std::exp(double(m_b) - m_new);
    const double l_new = double(l_a) * wa + double(l_b) * wb;
    const double inv = (l_new > 0.0) ? (1.0 / l_new) : 0.0;
    for (uint32_t d = 0u; d < d_head; ++d) {
        out_norm[d] = static_cast<float>((double(o_a[d]) * wa + double(o_b[d]) * wb) * inv);
    }
    if (out_m) *out_m = static_cast<float>(m_new);
    if (out_l) *out_l = static_cast<float>(l_new);
}

// Exact mirror of `banz_mme_attn::SramPlan::compute` (`tools/banz_mme_attn_dispatch.hpp:187-246`).
inline uint64_t estimate_c5_sram_bytes(uint32_t d_head,
                                       uint32_t tile_len,
                                       uint32_t m_rows,
                                       uint32_t h_q,
                                       uint32_t batch,
                                       bool shared_kv,
                                       bool is_fp8,
                                       bool need_q_rot = false,
                                       bool include_cascade_hdr = false,
                                       bool direct_hbm_kv = false) noexcept {
    uint64_t cur = 0ULL;
    auto alloc = [&](uint64_t n) noexcept {
        cur = align_up_u64(cur, 256ULL) + align_up_u64(n, 256ULL);
    };
    if (include_cascade_hdr) {
        const uint64_t o_sz = align_up_u64(uint64_t(batch) * h_q * d_head * 4ULL, 256ULL);
        const uint64_t ml_sz = align_up_u64(uint64_t(batch) * h_q * 2ULL * 4ULL, 256ULL);
        cur += 2ULL * (o_sz + ml_sz);
    }
    const uint64_t kv_elem = is_fp8 ? 1ULL : 2ULL;
    const uint64_t kv_sz   = uint64_t(tile_len) * d_head * kv_elem;
    const uint64_t sc_sz   = uint64_t(tile_len) * 4ULL;
    const uint64_t s_sz    = uint64_t(m_rows) * tile_len * 4ULL;
    const uint64_t p_sz    = uint64_t(m_rows) * tile_len * kv_elem;
    const uint64_t ot_sz   = uint64_t(m_rows) * d_head * 4ULL;
    const uint64_t mlt_sz  = std::max<uint64_t>(m_rows, 24ULL) * 16ULL;
    const uint64_t q_tot   = uint64_t(batch) * h_q * d_head;

    alloc(256ULL); // dummy
    if (!direct_hbm_kv) {
        if (shared_kv) {
            for (int i = 0; i < 3; ++i) alloc(kv_sz);
            for (int i = 0; i < 3; ++i) alloc(sc_sz);
        } else {
            for (int i = 0; i < 2; ++i) alloc(kv_sz);
            for (int i = 0; i < 2; ++i) alloc(kv_sz);
            for (int i = 0; i < 2; ++i) alloc(sc_sz);
            for (int i = 0; i < 2; ++i) alloc(sc_sz);
        }
    }
    for (int i = 0; i < 2; ++i) alloc(s_sz);
    for (int i = 0; i < 2; ++i) alloc(p_sz);
    for (int i = 0; i < 2; ++i) alloc(ot_sz);
    for (int i = 0; i < 3; ++i) alloc(mlt_sz);
    alloc(mlt_sz); // ml_part
    if (need_q_rot) alloc(q_tot * 2ULL);
    if (is_fp8) {
        alloc(q_tot);
        alloc(uint64_t(batch) * h_q * 4ULL);
    }
    alloc(q_tot * 4ULL);
    alloc(uint64_t(batch) * h_q * 8ULL);
    return cur;
}

// Exact `prepare_chain` static ECB footprint estimator matching `engine/src/hw_direct_scal.cpp:2530-2858`.
struct Q4Card5EcbEstimate {
    uint32_t seq_bucket          = 0u;
    uint32_t tiles_per_pair      = 0u;
    uint32_t tiles_per_layer     = 0u;
    uint32_t m_rows              = 0u;
    uint32_t sm_splits           = 1u;
    uint64_t bytes_per_tile_tpc  = 0ULL;
    uint64_t bytes_per_tile_mme  = 0ULL;
    uint64_t bytes_per_tile      = 0ULL;
    uint64_t bytes_per_layer     = 0ULL;
    uint64_t bytes_all_layers    = 0ULL;
    uint64_t unique_kv_read_bytes_all_layers = 0ULL;
    uint64_t actual_kv_read_bytes_all_layers = 0ULL;
};

inline Q4Card5EcbEstimate estimate_c5_ecb_bytes(uint32_t kv_len,
                                                uint32_t tile_len,
                                                uint32_t rows,
                                                uint32_t h_q,
                                                uint32_t h_kv,
                                                bool use_fp8_mme,
                                                bool shared_prefix_mode,
                                                bool use_compact_fast_f8_abi = false,
                                                bool direct_hbm_kv = false,
                                                bool single_template_reuse = false,
                                                uint32_t num_qsa_layers = kQ4NumQsaLayers) noexcept {
    Q4Card5EcbEstimate e{};
    if (tile_len == 0u || h_kv == 0u || (h_q % h_kv) != 0u || rows == 0u) return e;
    const uint32_t q_per_kv = h_q / h_kv;
    e.m_rows = shared_prefix_mode ? (rows * q_per_kv) : q_per_kv;
    e.seq_bucket = align_up_u32(std::max(1u, kv_len), tile_len);
    e.tiles_per_pair = e.seq_bucket / tile_len;
    const uint32_t b_iters = shared_prefix_mode ? 1u : rows;
    e.tiles_per_layer = b_iters * h_kv * e.tiles_per_pair;
    e.sm_splits = (e.m_rows <= 8u && tile_len >= (use_fp8_mme ? 8192u : 12288u))
                      ? std::min<uint32_t>(6u, kGaudi2NumTpcs / e.m_rows)
                      : 1u;

    auto tpc_op_b = [](uint32_t ntens, uint32_t boxes, uint32_t nwaits) noexcept -> uint64_t {
        // Per tensor: wreg32(8) + wreg_bulk(9 dw -> 48) + wreg32(8) = 64 B.
        // Non-tensor + sync + box0 + cmd = 16 + 8 + 112 + 80 + 8 = 224 B.
        // Wait = MON_ARM(16) + FENCE(8) = 24 B.
        return uint64_t(boxes) * (uint64_t(ntens) * 64ULL + 224ULL + uint64_t(nwaits) * 24ULL);
    };
    const uint32_t nt_unp = use_compact_fast_f8_abi ? 5u : 11u;
    const uint32_t nt_sm  = use_compact_fast_f8_abi ? 7u : 11u;
    const uint32_t nt_mrg = use_compact_fast_f8_abi ? 5u : 11u;
    const uint32_t active_m = std::min(e.m_rows, kGaudi2NumTpcs);

    uint64_t bt = 0ULL;
    if (!direct_hbm_kv) {
        bt += tpc_op_b(nt_unp, kGaudi2NumTpcs, 1u); // unpack K
        bt += tpc_op_b(nt_unp, kGaudi2NumTpcs, 0u); // unpack V
    }
    bt += tpc_op_b(nt_mrg, active_m, 0u); // merge_tile
    if (e.sm_splits > 1u) {
        bt += tpc_op_b(nt_sm, e.m_rows * e.sm_splits, 2u); // softmax P1
        bt += tpc_op_b(nt_sm, e.m_rows * e.sm_splits, 1u); // softmax P2
    } else {
        bt += tpc_op_b(nt_sm, active_m, 2u); // single softmax
    }
    if (e.m_rows > kGaudi2NumTpcs) {
        // Extra boxes on existing engines (10 * wreg32 + cmd = 88 B each for softmax & merge).
        bt += 2ULL * uint64_t(e.m_rows - kGaudi2NumTpcs) * 88ULL;
    }
    // +4% static ECB chunk header & 64B payload alignment overhead.
    e.bytes_per_tile_tpc = (bt * 104ULL) / 100ULL;

    const uint32_t qk_descs = (tile_len >= 12288u) ? 6u : ((tile_len >= 8192u) ? 4u : 2u);
    const uint32_t pv_descs = 2u;
    e.bytes_per_tile_mme = (uint64_t(qk_descs + pv_descs) * 800ULL * 105ULL) / 100ULL;
    e.bytes_per_tile = e.bytes_per_tile_tpc + e.bytes_per_tile_mme;
    e.bytes_per_layer = uint64_t(e.tiles_per_layer) * e.bytes_per_tile;
    const uint32_t resident_plans = single_template_reuse ? 1u : num_qsa_layers;
    e.bytes_all_layers = e.bytes_per_layer * resident_plans;

    const uint64_t bytes_per_tok_kvh = direct_hbm_kv ? (2ULL * (kQ4HeadDim + 4ULL))
                                                     : (2ULL * (kQ4HeadDim / 2ULL + 4ULL));
    e.unique_kv_read_bytes_all_layers =
        uint64_t(num_qsa_layers) * h_kv * kv_len * bytes_per_tok_kvh;
    e.actual_kv_read_bytes_all_layers =
        e.unique_kv_read_bytes_all_layers * b_iters;
    return e;
}

// End-to-end 3-stage `SharedM64` causal verify ECB estimator (Stage 1 shared prefix +
// Stage 2 causal suffix + Stage 3 Mode-3 merge_two), covering:
//   - Zero-new-ELF mode (`causal_suffix_mode = 0`): Stage 2 uses `rows * h_kv` `M=8` tiles of `suffix_tile`.
//   - Optional 4-line Mode-2 flag (`causal_suffix_mode = 1`): Stage 2 uses `h_kv` `M=64` tiles of `suffix_tile`.
//   - Optional `<6 KiB` 8-tok TPC helper (`causal_suffix_mode = 2`): Stage 2 is 1 launch/layer (~15 KiB/L).
struct Q4SharedM64TotalEcb {
    uint64_t stage1_prefix_10l_bytes = 0ULL;
    uint64_t stage2_suffix_10l_bytes = 0ULL;
    uint64_t stage3_merge_10l_bytes  = 0ULL;
    uint64_t q_remap_10l_bytes       = 0ULL;
    uint64_t total_10l_bytes         = 0ULL;
    bool     fits_scal_pool          = false;
};

inline Q4SharedM64TotalEcb estimate_shared_m64_verify_total_ecb(
    uint32_t prefix_len,
    uint32_t prefix_tile_len = 16384u,
    uint32_t suffix_tile_len = 4096u,
    uint32_t rows = 8u,
    uint32_t h_q = kQ4Hq,
    uint32_t h_kv = kQ4Hkv,
    bool use_fast_f8_interior = false,
    uint32_t causal_suffix_mode = 0u,
    uint64_t avail_scal_bytes = (90ULL << 20),
    uint32_t num_qsa_layers = kQ4NumQsaLayers) noexcept {
    Q4SharedM64TotalEcb r{};
    if (prefix_len > 0u) {
        const auto s1 = estimate_c5_ecb_bytes(
            prefix_len, prefix_tile_len, rows, h_q, h_kv,
            /*use_fp8_mme=*/true, /*shared_prefix_mode=*/true,
            use_fast_f8_interior, /*direct_hbm_kv=*/false, false, num_qsa_layers);
        r.stage1_prefix_10l_bytes = s1.bytes_all_layers;
        // If `fast_f8` paired P1+P2 log2 softmax is used at M=64 (sm_splits=1), add the extra 7-tensor P1 pass.
        if (use_fast_f8_interior && s1.sm_splits == 1u) {
            const uint32_t active_m = std::min(s1.m_rows, kGaudi2NumTpcs);
            const uint64_t p1_extra_per_tile =
                ((uint64_t(active_m) * (7ULL * 64ULL + 224ULL + 24ULL)) * 104ULL) / 100ULL;
            r.stage1_prefix_10l_bytes +=
                uint64_t(num_qsa_layers) * s1.tiles_per_layer * p1_extra_per_tile;
        }
        // 16 pinned 1-box Mode-4 Q quant+remap ops (`h_kv * rows * ~928 B` per layer).
        if (h_kv > 1u) {
            r.q_remap_10l_bytes = uint64_t(num_qsa_layers) * h_kv * rows * (11ULL * 64ULL + 224ULL);
        }
    }
    if (causal_suffix_mode == 0u) {
        const auto s2 = estimate_c5_ecb_bytes(
            suffix_tile_len, suffix_tile_len, rows, h_q, h_kv,
            /*use_fp8_mme=*/true, /*shared_prefix_mode=*/false,
            false, false, false, num_qsa_layers);
        r.stage2_suffix_10l_bytes = s2.bytes_all_layers;
    } else if (causal_suffix_mode == 1u) {
        const auto s2 = estimate_c5_ecb_bytes(
            suffix_tile_len, suffix_tile_len, rows, h_q, h_kv,
            /*use_fp8_mme=*/true, /*shared_prefix_mode=*/true,
            false, false, false, num_qsa_layers);
        r.stage2_suffix_10l_bytes = s2.bytes_all_layers;
    } else {
        // Standalone `<6 KiB` 8-token causal suffix TPC kernel (16 TPCs x 1 launch / layer).
        r.stage2_suffix_10l_bytes = uint64_t(num_qsa_layers) * 16ULL * 960ULL;
    }
    if (prefix_len > 0u) {
        // Stage 3: 1 Mode-3 merge_two launch (`h_q * rows` boxes across 24 TPCs ~ 24 KiB/L).
        r.stage3_merge_10l_bytes = uint64_t(num_qsa_layers) * 24ULL * 1024ULL;
    }
    r.total_10l_bytes = r.stage1_prefix_10l_bytes + r.q_remap_10l_bytes +
                        r.stage2_suffix_10l_bytes + r.stage3_merge_10l_bytes;
    r.fits_scal_pool = (r.total_10l_bytes <= avail_scal_bytes);
    return r;
}

struct Q4Card5PoolPlan {
    bool               valid                   = false;
    bool               use_shared_prefix       = false;
    bool               use_fp8_mme             = true;
    bool               fits_all_layers         = false;
    bool               recommend_single_tmpl   = false;
    uint32_t           tile_len                = 0u;
    uint32_t           max_tiles_per_chain     = 64u;
    uint32_t           max_resident_layers     = 0u;
    uint64_t           sram_bytes              = 0ULL;
    uint64_t           available_pool_bytes    = 0ULL;
    Q4Card5EcbEstimate ecb{};
};

// Picks the fastest Card-5 MME attention plan that fits BOTH `sram_budget` AND SCAL `hbm_shared`
// without cyclic LRU thrash or `64 -> 32 -> 16` OOM retry storms.
inline Q4Card5PoolPlan pick_c5_zero_thrash_plan(uint32_t kv_len,
                                                uint32_t rows,
                                                uint32_t h_q,
                                                uint32_t h_kv,
                                                uint64_t sram_budget,
                                                uint64_t scal_pool_total_bytes = kDefaultScalHbmSharedB,
                                                uint64_t non_c5_resident_bytes = 38ULL << 20,
                                                bool allow_shared_prefix_h2 = true,
                                                bool use_compact_fast_f8 = false,
                                                bool direct_hbm_kv = false,
                                                uint32_t num_qsa_layers = kQ4NumQsaLayers) noexcept {
    Q4Card5PoolPlan best{};
    const uint64_t avail = (scal_pool_total_bytes > non_c5_resident_bytes)
                               ? (scal_pool_total_bytes - non_c5_resident_bytes)
                               : 0ULL;
    best.available_pool_bytes = avail;
    if (rows == 0u || h_kv == 0u || (h_q % h_kv) != 0u || avail == 0ULL) return best;

    const bool want_shared = allow_shared_prefix_h2 && (rows >= 2u);
    const uint32_t q_per_kv = h_q / h_kv;
    const uint32_t m_rows = want_shared ? (rows * q_per_kv) : q_per_kv;

    static constexpr uint32_t kFp8Tiles[] = {32768u, 24576u, 16384u, 12288u, 8192u, 4096u};
    for (uint32_t tile : kFp8Tiles) {
        const uint64_t sb = estimate_c5_sram_bytes(
            kQ4HeadDim, tile, m_rows, h_q, rows,
            /*shared_kv=*/false, /*is_fp8=*/true, /*need_q_rot=*/false,
            /*include_cascade_hdr=*/want_shared, direct_hbm_kv);
        if (sb > sram_budget) continue;
        const auto est = estimate_c5_ecb_bytes(
            kv_len, tile, rows, h_q, h_kv, true, want_shared,
            use_compact_fast_f8, direct_hbm_kv, false, num_qsa_layers);
        best.valid = true;
        best.use_shared_prefix = want_shared;
        best.use_fp8_mme = true;
        best.tile_len = tile;
        best.sram_bytes = sb;
        best.ecb = est;
        best.max_resident_layers = (est.bytes_per_layer > 0ULL)
                                       ? static_cast<uint32_t>(std::min<uint64_t>(
                                             num_qsa_layers, avail / est.bytes_per_layer))
                                       : num_qsa_layers;
        best.fits_all_layers = (est.bytes_all_layers <= avail);
        best.recommend_single_tmpl = !best.fits_all_layers;
        // Pre-cap `max_tiles_per_chain` so no chunk exceeds 8 MiB (avoids fragmentation OOM retries).
        const uint64_t max_chunk_b = std::min<uint64_t>(8ULL << 20, avail / 2ULL);
        const uint32_t safe_tiles = (est.bytes_per_tile > 0ULL)
                                        ? static_cast<uint32_t>(max_chunk_b / est.bytes_per_tile)
                                        : 64u;
        best.max_tiles_per_chain = std::clamp(safe_tiles, 16u, 64u);
        return best;
    }
    return best;
}

// Byte-aware anti-thrash LRU cache tracker with pinned-prefix (`pin_first_k`) protection.
// When `10` QSA layers exceed `byte_budget`, standard LRU evicts the oldest layer EVERY call
// (cyclic 0% hit rate across `0,1,...,9,0,1,...`!). Keeping the first `k` layers pinned and
// streaming only unpinned layers via the remaining budget raises hit rate from `0%` -> `k/10`!
class Q4Card5PlanCacheTracker {
public:
    struct Entry {
        uint64_t key       = 0ULL;
        uint64_t bytes     = 0ULL;
        uint64_t last_tick = 0ULL;
        bool     pinned    = false;
    };

    struct Stats {
        uint64_t hits      = 0ULL;
        uint64_t misses    = 0ULL;
        uint64_t evictions = 0ULL;
        uint64_t cur_bytes = 0ULL;
        uint64_t peak_bytes= 0ULL;
        size_t   cur_count = 0u;
    };

    Q4Card5PlanCacheTracker(uint64_t max_bytes, size_t max_entries) noexcept
        : max_bytes_(max_bytes), max_entries_(max_entries) {}

    void set_limits(uint64_t max_bytes, size_t max_entries) noexcept {
        max_bytes_ = max_bytes;
        max_entries_ = max_entries;
    }

    bool lookup_touch(uint64_t key) noexcept {
        auto it = map_.find(key);
        if (it == map_.end()) {
            ++stats_.misses;
            return false;
        }
        it->second.last_tick = ++tick_;
        ++stats_.hits;
        return true;
    }

    // Inserts `key` (`bytes`, optional `pinned`), returning all evicted keys in eviction order.
    // Never evicts pinned keys unless no unpinned victim exists and `allow_evict_pinned == true`.
    std::vector<uint64_t> insert_and_collect_evictions(uint64_t key,
                                                       uint64_t bytes,
                                                       bool pinned = false,
                                                       bool allow_evict_pinned = false) {
        std::vector<uint64_t> evicted;
        auto existing = map_.find(key);
        if (existing != map_.end()) {
            stats_.cur_bytes -= existing->second.bytes;
            existing->second.bytes = bytes;
            existing->second.pinned = pinned;
            existing->second.last_tick = ++tick_;
            stats_.cur_bytes += bytes;
            stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.cur_bytes);
            return evicted;
        }
        while (!map_.empty() &&
               (map_.size() >= max_entries_ || stats_.cur_bytes + bytes > max_bytes_)) {
            uint64_t victim = 0ULL;
            if (!find_victim(false, victim)) {
                if (!allow_evict_pinned || !find_victim(true, victim)) break;
            }
            auto vit = map_.find(victim);
            stats_.cur_bytes -= vit->second.bytes;
            map_.erase(vit);
            evicted.push_back(victim);
            ++stats_.evictions;
        }
        map_.emplace(key, Entry{key, bytes, ++tick_, pinned});
        stats_.cur_bytes += bytes;
        stats_.cur_count = map_.size();
        stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.cur_bytes);
        return evicted;
    }

    bool erase(uint64_t key) noexcept {
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        stats_.cur_bytes -= it->second.bytes;
        map_.erase(it);
        stats_.cur_count = map_.size();
        return true;
    }

    void clear() noexcept {
        map_.clear();
        stats_.cur_bytes = 0ULL;
        stats_.cur_count = 0u;
    }

    Stats stats() const noexcept {
        Stats s = stats_;
        s.cur_count = map_.size();
        return s;
    }

    bool contains(uint64_t key) const noexcept { return map_.find(key) != map_.end(); }

private:
    bool find_victim(bool include_pinned, uint64_t& out_key) const noexcept {
        bool found = false;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (const auto& kv : map_) {
            if (!include_pinned && kv.second.pinned) continue;
            if (!found || kv.second.last_tick < best_tick) {
                found = true;
                best_tick = kv.second.last_tick;
                out_key = kv.first;
            }
        }
        return found;
    }

    uint64_t max_bytes_ = 0ULL;
    size_t   max_entries_ = 40u;
    uint64_t tick_ = 0ULL;
    std::unordered_map<uint64_t, Entry> map_{};
    Stats    stats_{};
};

// Computes how many layers `0..k-1` should be pinned inside `pool_bytes` while preserving
// 1 scratch streaming slot for the remaining layers (`k = 0` if `<= 1` layer fits,
// `num_layers` if all fit!).
inline uint32_t compute_optimal_pinned_layers(uint64_t pool_bytes,
                                              uint64_t layer_bytes,
                                              uint32_t num_layers = kQ4NumQsaLayers) noexcept {
    if (layer_bytes == 0u || num_layers == 0u) return num_layers;
    const uint64_t cap = pool_bytes / layer_bytes;
    if (cap >= num_layers) return num_layers;
    if (cap <= 1ULL) return 0u;
    return static_cast<uint32_t>(cap - 1ULL);
}

// ============================================================================
// 4. Policy-Gated FP8_143 HBM Shadow Layout + Exact 0-ULP INT4->FP8_143 Codec
// ============================================================================

// Exact Gaudi 2 IEEE `fp8_143` (E4M3, bias = 7) bit encodings for all 16 two's-complement
// signed INT4 codes (`0..7 -> +0..+7`, `8..15 -> -8..-1`).
// Matches `kernels/src/banz_mme_attn_tile_bf16.c:124` bit-for-bit (0 ULP error!).
// Note: attention MME descriptors operate at bias 7 (NOT 0.5x shifted bias-8 weight packs).
inline constexpr std::array<uint8_t, 16> kInt4ToG2Fp8E4M3Bias7Lut = {
    0x00u, //  0 ->  0.0
    0x38u, // +1 ->  1.0  (exp=7,  mant=0)
    0x40u, // +2 ->  2.0  (exp=8,  mant=0)
    0x44u, // +3 ->  3.0  (exp=8,  mant=4)
    0x48u, // +4 ->  4.0  (exp=9,  mant=0)
    0x4Au, // +5 ->  5.0  (exp=9,  mant=2)
    0x4Cu, // +6 ->  6.0  (exp=9,  mant=4)
    0x4Eu, // +7 ->  7.0  (exp=9,  mant=6)
    0xD0u, // -8 -> -8.0  (sign=1, exp=10, mant=0)
    0xCEu, // -7 -> -7.0
    0xCCu, // -6 -> -6.0
    0xCAu, // -5 -> -5.0
    0xC8u, // -4 -> -4.0
    0xC4u, // -3 -> -3.0
    0xC0u, // -2 -> -2.0
    0xB8u, // -1 -> -1.0
};

inline float decode_g2_fp8_e4m3_bias7(uint8_t bits) noexcept {
    const uint32_t sign = (bits >> 7u) & 1u;
    const uint32_t exp  = (bits >> 3u) & 0xFu;
    const uint32_t mant = bits & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return std::numeric_limits<float>::quiet_NaN();
    float mag = 0.0f;
    if (exp == 0u) {
        mag = std::ldexp(static_cast<float>(mant), -9); // mant / 8 * 2^(1 - 7)
    } else {
        mag = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -mag : mag;
}

inline void unpack_int4_row256_to_fp8_swz(const uint8_t packed[128], uint8_t out_fp8[256]) noexcept {
    for (uint32_t j = 0u; j < 128u; ++j) {
        const uint8_t b = packed[j];
        out_fp8[j]        = kInt4ToG2Fp8E4M3Bias7Lut[b & 0x0Fu];
        out_fp8[j + 128u] = kInt4ToG2Fp8E4M3Bias7Lut[(b >> 4u) & 0x0Fu];
    }
}

inline void unpack_int4_row256_to_fp8_lin(const uint8_t packed[128], uint8_t out_fp8[256]) noexcept {
    for (uint32_t j = 0u; j < 128u; ++j) {
        const uint8_t b = packed[j];
        out_fp8[2u * j]      = kInt4ToG2Fp8E4M3Bias7Lut[b & 0x0Fu];
        out_fp8[2u * j + 1u] = kInt4ToG2Fp8E4M3Bias7Lut[(b >> 4u) & 0x0Fu];
    }
}

// Contiguous direct-HBM FP8_143 shadow layout (`[D=256, max_seq, H_kv, 2(K/V), 10L, slots]`).
// Every contiguous `32,768`-token slice `kv_base + t0 * 256` directly feeds existing baked MME
// templates `(M, 256, 32768, FP8_143, tb=1, FP32)` and `(M, 32768, 256, FP8_143, tb=0, FP32)`
// in `qwen4_mme_tp1_allfp8_p6.bzf1` with ZERO new Synapse forge and 20.0 MiB SRAM (`S[2]+P[2]`).
//
// Strictly FAIL-CLOSED under `enforce_4bit_kv_policy == true` unless explicit opt-in override is set!
struct Fp8KvShadowLayout {
    bool               valid              = false;
    KvPolicyGateResult policy{};
    uint32_t           num_layers         = kQ4NumQsaLayers;
    uint32_t           h_kv               = kQ4Hkv;
    uint32_t           d_head             = kQ4HeadDim;
    uint32_t           max_seq            = 0u;
    uint32_t           slots              = 0u;
    uint64_t           head_fp8_stride    = 0ULL; // align_up(max_seq * d_head, 256)
    uint64_t           head_scale_stride  = 0ULL; // align_up(max_seq * 4, 256)
    uint64_t           data_bytes_per_slot  = 0ULL;
    uint64_t           scale_bytes_per_slot = 0ULL; // 0 if reusing contiguous canonical scales
    uint64_t           total_bytes          = 0ULL;
    uint64_t           scales_base_off      = 0ULL;

    uint64_t kv_data_off(uint32_t slot, uint32_t layer, uint32_t is_v, uint32_t kv_h) const noexcept {
        const uint64_t idx = ((uint64_t(slot) * num_layers + layer) * 2ULL + (is_v & 1u)) * h_kv + kv_h;
        return idx * head_fp8_stride;
    }

    uint64_t kv_tile_off(uint32_t slot, uint32_t layer, uint32_t is_v, uint32_t kv_h,
                         uint32_t tok_start) const noexcept {
        return kv_data_off(slot, layer, is_v, kv_h) + uint64_t(tok_start) * d_head;
    }

    uint64_t kv_scale_off(uint32_t slot, uint32_t layer, uint32_t is_v, uint32_t kv_h) const noexcept {
        const uint64_t idx = ((uint64_t(slot) * num_layers + layer) * 2ULL + (is_v & 1u)) * h_kv + kv_h;
        return scales_base_off + idx * head_scale_stride;
    }
};

inline Fp8KvShadowLayout compute_fp8_kv_shadow_layout(
    uint32_t max_seq,
    uint32_t max_batch,
    uint64_t free_hbm_bytes,
    bool enforce_4bit_kv_policy,
    bool allow_experimental,
    bool allow_derived_dequant_shadow_override,
    bool alloc_contiguous_scales = true,
    uint64_t cap_bytes = 16ULL << 30,
    uint64_t headroom_bytes = kMinFreeHbmHeadroomB,
    uint32_t num_layers = kQ4NumQsaLayers,
    uint32_t h_kv = kQ4Hkv,
    uint32_t d_head = kQ4HeadDim) noexcept {
    Fp8KvShadowLayout l{};
    l.num_layers = num_layers;
    l.h_kv = h_kv;
    l.d_head = d_head;
    l.max_seq = max_seq;
    l.policy = evaluate_kv_shadow_policy(
        enforce_4bit_kv_policy,
        allow_experimental,
        allow_derived_dequant_shadow_override,
        KvShadowKind::kPersistentFp8ShadowFromInt4,
        4.0);
    if (!l.policy.allowed) return l;
    if (max_seq == 0u || max_batch == 0u || num_layers == 0u || h_kv == 0u || d_head == 0u) return l;
    if (free_hbm_bytes <= headroom_bytes) return l;

    l.head_fp8_stride = align_up_u64(uint64_t(max_seq) * d_head, 256ULL);
    l.head_scale_stride = alloc_contiguous_scales ? align_up_u64(uint64_t(max_seq) * 4ULL, 256ULL) : 0ULL;
    const uint64_t heads_per_slot = uint64_t(num_layers) * 2ULL * h_kv;
    l.data_bytes_per_slot = heads_per_slot * l.head_fp8_stride;
    l.scale_bytes_per_slot = heads_per_slot * l.head_scale_stride;
    const uint64_t one_slot = l.data_bytes_per_slot + l.scale_bytes_per_slot;
    const uint64_t budget = std::min(free_hbm_bytes - headroom_bytes, cap_bytes);
    if (one_slot == 0ULL || budget < one_slot) return l;

    l.slots = static_cast<uint32_t>(std::min<uint64_t>(max_batch, budget / one_slot));
    l.scales_base_off = align_up_u64(uint64_t(l.slots) * l.data_bytes_per_slot, 256ULL);
    l.total_bytes = align_up_u64(l.scales_base_off + uint64_t(l.slots) * l.scale_bytes_per_slot, 4096ULL);
    l.valid = (l.slots >= 1u);
    return l;
}

} // namespace banz_qwen4_p3_phase3
