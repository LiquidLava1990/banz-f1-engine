// Copyright 2026 Banz F1 Engine Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Tiled Causal MME FlashAttention Prefill Dispatcher
// (`tools/banz_mme_prefill_flash_dispatch.hpp`).
//
// Companion C++20 header for `kernels/src/banz_mme_prefill_flash_bf16.c`.
// Eliminates quadratic un-tiled TPC causal prefill attention for BOTH:
//   1. Qwen4 GQA causal prefill: D=256, Hq in {4, 8, 16}, Hkv in {1, 2}
//      (GQA group broadcast M_tile = BQ * (Hq / Hkv), optional chunked prefix q_offset > 0,
//      BF16 or INT4 linear/paged g256 KV, exact BF16 MME and fast FP8_143 MME).
//   2. GLM-5.3 MLA causal prefill: D=256 unabsorbed (K_nope + V, strided or contiguous,
//      Hq=16 per TP4 rank) AND D=512 absorbed shared latent (K == V, Hq=16, Hkv=1),
//      zero RoPE, exact softmax scale (default 256**-0.5 = 0.0625f), full causal,
//      chunked prefix q_offset > 0, and optional sliding window (window_size > 0).
//
// Zero-hazard 48 MiB SRAM overlapped pipeline (steady-state `i >= 3`):
//   Sync:  TPC merge(i-3) [kWaitAll]   (tiny M*D SRAM accumulate)
//   Wave:  MME QK^T(i) [kWaitTpc] + MME PV(i-2) [kNone]
//       || TPC softmax(i-1) [kWaitTpc] + StageK(i+1) [kNone] + StageV(i) [kNone]
//   - Strictly upper-triangular tiles (`bk * BK > q_offset + q_last_in_tile`) are skipped
//     completely (2x causal speedup + zero wasted tail tiles).
//   - Separate K/V uses K[2], k_sc[3], V[3], v_sc[3], S[2], P[2], O_tile[2], ml_tile[3].
//   - Shared latent K==V (GLM-5.3 absorbed MLA) uses KV[4], kv_sc[4], S[2], P[2],
//     O_tile[2], ml_tile[3].
//   - All `kNone`-chained TPC ops guarantee all 24 TPCs active via `pick_box_all24()`.
//   - Strictly `compute0` only (`submit_compute_ccb` + `wait_compute_cg`, `pad_to_256()`,
//     `reset_recipe_base_trackers()`).

#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <list>
#include <new>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz_mme_flash {

inline constexpr float kLog2E = 1.4426950408889634f;
// Strict upper bound (< INT32_MAX / 2) for uint32 -> int32 TPC scalar args and
// wrap-free `q_offset + t_q` / `q_offset + q_last + 1` arithmetic (internal #31 P2-4).
inline constexpr uint32_t kMaxFlashIndex = (1u << 30);

// Typed build status stored on OwnedFlashPlan so callers (e.g. chunk auto-halving)
// do not rely on raw error-message substring matching (internal #31 P2-8).
enum class FlashBuildError : uint8_t {
    kNone                  = 0,
    kInvalidConfig         = 1,
    kMissingBuffer         = 2,
    kSramExceeded          = 3,
    kMissingMmeTemplate    = 4,
    kDescriptorAllocFailed = 5,
    kPrepareChainFailed    = 6,
};

// Bit flags matching `kernels/src/banz_mme_prefill_flash_bf16.c` exactly.
enum PfFlag : int32_t {
    kFlagFp8        = 1 << 0,
    kFlagSwz        = 1 << 1,
    kFlagHeadMajor  = 1 << 2,
    kFlagKvInt4     = 1 << 3,
    kFlagKvPaged    = 1 << 4,
    kFlagFlatScales = 1 << 5,
    kFlagCausal     = 1 << 6,
    kFlagKScale     = 1 << 7,
    kFlagVScale     = 1 << 8,
    kFlagQScale     = 1 << 9,
    kFlagResetAcc   = 1 << 10,
    kFlagFinalize   = 1 << 11,
    kFlagWriteMl    = 1 << 12,
    kFlagUnmasked   = 1 << 13,
    kFlagSinglePass = 1 << 16, // [Fable W2] banz_mme_prefill_flash_sm1p_bf16.o Mode-2 BF16 hint flag
    kFlagSoftcap    = 1 << 17, // [Wave 11] PF_FLAG_SOFTCAP: logit soft-capping via SRF 12 `float softcap`
};

enum class PrefillKvFormat : uint8_t {
    kBf16Linear    = 0, // BF16  [D, H_kv, T_kv] (or [D, T_kv, H_kv] if head_major; strided ok)
    kBf16Paged     = 1, // BF16  [D, block_tokens, H_kv, num_blocks] + block_table[max_blocks]
    kInt4LinLinear = 2, // UINT8 [D/2, H_kv, T_kv] linear nibbles + FP32 scales [D/256, H_kv, T_kv]
    kInt4SwzLinear = 3, // UINT8 [D/2, H_kv, T_kv] split-halves  + FP32 scales [D/256, H_kv, T_kv]
    kInt4LinPaged  = 4, // UINT8 [D/2, block_tokens, H_kv, num_blocks] linear + FP32 scales + bt
    kInt4SwzPaged  = 5, // UINT8 [D/2, block_tokens, H_kv, num_blocks] split-halves + scales + bt
};

inline bool kv_is_int4(PrefillKvFormat f) noexcept {
    return f == PrefillKvFormat::kInt4LinLinear || f == PrefillKvFormat::kInt4SwzLinear ||
           f == PrefillKvFormat::kInt4LinPaged  || f == PrefillKvFormat::kInt4SwzPaged;
}

inline bool kv_is_paged(PrefillKvFormat f) noexcept {
    return f == PrefillKvFormat::kBf16Paged    ||
           f == PrefillKvFormat::kInt4LinPaged ||
           f == PrefillKvFormat::kInt4SwzPaged;
}

inline bool kv_is_swz(PrefillKvFormat f) noexcept {
    return f == PrefillKvFormat::kInt4SwzLinear || f == PrefillKvFormat::kInt4SwzPaged;
}

inline uint32_t f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline uint64_t align_up(uint64_t v, uint64_t a = 256ULL) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

// Guarantees ALL 24 TPCs receive at least one box whenever `grid >= 24`, while preferring
// exact 1-box-per-TPC (`use_tpc_auto_signal` fast path) when `ceil(grid / ceil(grid/24)) == 24`.
inline uint32_t pick_box_all24(uint32_t grid) noexcept {
    if (grid <= 24u) return 1u;
    const uint32_t b_hi = (grid + 23u) / 24u;
    if ((grid + b_hi - 1u) / b_hi >= 24u) return b_hi;
    return std::max(1u, grid / 24u);
}

inline ge::BlockTpcTensor make_tpc_1d(uint64_t va, ge::TpcTensorDataType dt,
                                      uint32_t d0, bool bypass_l0 = false) noexcept {
    return ge::make_tpc_tensor_2d(va, dt, std::max(1u, d0), 1u, bypass_l0);
}

inline ge::BlockTpcTensor make_tpc_2d(uint64_t va, ge::TpcTensorDataType dt,
                                      uint32_t d0, uint32_t d1, bool bypass_l0 = false) noexcept {
    return ge::make_tpc_tensor_2d(va, dt, std::max(1u, d0), std::max(1u, d1), bypass_l0);
}

inline ge::BlockTpcTensor make_tpc_3d_strided(uint64_t va, ge::TpcTensorDataType dt,
                                              uint32_t d0, uint32_t d1, uint32_t d2,
                                              uint32_t st1_elem = 0u,
                                              uint64_t st2_elem = 0ULL,
                                              bool bypass_l0 = false) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(va >> 32);
    const uint32_t s0 = std::max(1u, d0);
    const uint32_t s1 = std::max(1u, d1);
    const uint32_t s2 = std::max(1u, d2);
    const uint32_t stride1 = (st1_elem > 0u) ? st1_elem : s0;
    const uint64_t stride2 = (st2_elem > 0ULL) ? st2_elem : (uint64_t(stride1) * uint64_t(s1));
    const uint32_t last_dim = (s2 > 1u) ? 2u : ((s1 > 1u) ? 1u : 0u);
    t.tensor_config = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8) | (last_dim << 16) |
                      (bypass_l0 ? (1u << 25) : 0u);
    t.dim_0_size = s0; t.dim_0_stride = 1u;
    t.dim_1_size = s1; t.dim_1_stride = stride1;
    t.dim_2_size = s2; t.dim_2_stride = static_cast<uint32_t>(stride2 & 0xFFFFFFFFULL);
    t.dim_2_size_stride_high = static_cast<uint32_t>((stride2 >> 32) << 16);
    t.dim_3_size = 1u; t.dim_3_stride = 0u;
    t.dim_4_size = 1u; t.dim_4_stride = 0u;
    return t;
}

inline ge::BlockTpcTensor make_tpc_4d(uint64_t va, ge::TpcTensorDataType dt,
                                      uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
                                      bool bypass_l0 = false) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(va >> 32);
    const uint32_t s0 = std::max(1u, d0);
    const uint32_t s1 = std::max(1u, d1);
    const uint32_t s2 = std::max(1u, d2);
    const uint32_t s3 = std::max(1u, d3);
    const uint32_t last_dim = (s3 > 1u) ? 3u : ((s2 > 1u) ? 2u : ((s1 > 1u) ? 1u : 0u));
    t.tensor_config = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8) | (last_dim << 16) |
                      (bypass_l0 ? (1u << 25) : 0u);
    const uint64_t st2 = uint64_t(s0) * uint64_t(s1);
    const uint64_t st3 = st2 * uint64_t(s2);
    t.dim_0_size = s0; t.dim_0_stride = 1u;
    t.dim_1_size = s1; t.dim_1_stride = s0;
    t.dim_2_size = s2; t.dim_2_stride = static_cast<uint32_t>(st2 & 0xFFFFFFFFULL);
    t.dim_2_size_stride_high = static_cast<uint32_t>((st2 >> 32) << 16);
    t.dim_3_size = s3; t.dim_3_stride = static_cast<uint32_t>(st3 & 0xFFFFFFFFULL);
    t.dim_3_size_stride_high = static_cast<uint32_t>((st3 >> 32) << 16);
    t.dim_4_size = 1u; t.dim_4_stride = 0u;
    return t;
}

inline ge::BlockTpcTensor make_tpc_dummy(uint64_t safe_va) noexcept {
    return make_tpc_1d(safe_va, ge::kTpcDtFp32, 1u, false);
}

struct FlashSramPlan {
    bool     valid      = false;
    bool     shared_kv  = false;
    bool     is_fp8     = false;
    uint32_t m_tile     = 0u;
    uint32_t bk_tile    = 0u;
    uint64_t base       = 0ULL;
    uint64_t used_bytes = 0ULL;

    uint64_t dummy      = 0ULL;
    uint64_t q_buf      = 0ULL; // [D, M] BF16 or FP8_143
    uint64_t q_sc       = 0ULL; // [M] FP32 (when is_fp8)
    uint64_t k_buf[4]{};        // shared_kv uses [0..3]; separate uses [0..1]
    uint64_t k_sc[4]{};         // shared_kv uses [0..3]; separate uses [0..2]
    uint64_t v_buf[3]{};        // separate K/V only [0..2]
    uint64_t v_sc[3]{};         // separate K/V only [0..2]
    uint64_t s_buf[2]{};        // [BK, M] FP32
    uint64_t p_buf[2]{};        // [BK, M] BF16 or FP8_143
    uint64_t o_tile[2]{};       // [D, M] FP32
    uint64_t ml_tile[3]{};      // [4, M] FP32
    uint64_t o_acc      = 0ULL; // [D, M] FP32
    uint64_t ml_acc     = 0ULL; // [2, M] FP32

    static FlashSramPlan compute(uint64_t sram_base,
                                 uint64_t sram_budget,
                                 uint32_t d_head,
                                 uint32_t m_tile_in,
                                 uint32_t bk_tile_in,
                                 bool shared_kv_in,
                                 bool is_fp8_in) noexcept {
        FlashSramPlan p{};
        p.shared_kv = shared_kv_in;
        p.is_fp8    = is_fp8_in;
        p.m_tile    = m_tile_in;
        p.bk_tile   = bk_tile_in;
        p.base      = align_up(sram_base, 256ULL);
        uint64_t cur = p.base;
        auto alloc = [&](uint64_t n) noexcept -> uint64_t {
            const uint64_t addr = align_up(cur, 256ULL);
            cur = addr + align_up(n, 256ULL);
            return addr;
        };

        const uint64_t eb    = is_fp8_in ? 1ULL : 2ULL;
        const uint64_t q_sz  = uint64_t(m_tile_in) * uint64_t(d_head) * eb;
        const uint64_t kv_sz = uint64_t(bk_tile_in) * uint64_t(d_head) * eb;
        const uint64_t sc_sz = uint64_t(bk_tile_in) * 4ULL;
        const uint64_t s_sz  = uint64_t(m_tile_in) * uint64_t(bk_tile_in) * 4ULL;
        const uint64_t p_sz  = uint64_t(m_tile_in) * uint64_t(bk_tile_in) * eb;
        const uint64_t o_sz  = uint64_t(m_tile_in) * uint64_t(d_head) * 4ULL;
        const uint64_t mlt_sz = uint64_t(m_tile_in) * 4ULL * 4ULL;
        const uint64_t mla_sz = uint64_t(m_tile_in) * 2ULL * 4ULL;

        p.dummy = alloc(256ULL);
        p.q_buf = alloc(q_sz);
        if (is_fp8_in) p.q_sc = alloc(uint64_t(m_tile_in) * 4ULL);
        if (shared_kv_in) {
            for (int i = 0; i < 4; ++i) p.k_buf[i] = alloc(kv_sz);
            if (is_fp8_in) {
                for (int i = 0; i < 4; ++i) p.k_sc[i] = alloc(sc_sz);
            } else {
                for (int i = 0; i < 4; ++i) p.k_sc[i] = p.dummy;
            }
        } else {
            for (int i = 0; i < 2; ++i) p.k_buf[i] = alloc(kv_sz);
            for (int i = 0; i < 3; ++i) p.v_buf[i] = alloc(kv_sz);
            if (is_fp8_in) {
                for (int i = 0; i < 3; ++i) p.k_sc[i] = alloc(sc_sz);
                for (int i = 0; i < 3; ++i) p.v_sc[i] = alloc(sc_sz);
            } else {
                for (int i = 0; i < 3; ++i) p.k_sc[i] = p.dummy;
                for (int i = 0; i < 3; ++i) p.v_sc[i] = p.dummy;
            }
        }
        for (int i = 0; i < 2; ++i) p.s_buf[i]   = alloc(s_sz);
        for (int i = 0; i < 2; ++i) p.p_buf[i]   = alloc(p_sz);
        for (int i = 0; i < 2; ++i) p.o_tile[i]  = alloc(o_sz);
        for (int i = 0; i < 3; ++i) p.ml_tile[i] = alloc(mlt_sz);
        p.o_acc  = alloc(o_sz);
        p.ml_acc = alloc(mla_sz);

        p.used_bytes = cur - sram_base;
        p.valid = (p.used_bytes <= sram_budget);
        return p;
    }
};

// Key lanes the masked softmax kernel can expand at once (its vector memory table).
inline constexpr uint32_t kMaxDsaSoftmaxTileKeys = 8192u;

struct PrefillFlashConfig {
    uint32_t d_head        = 256u;   // 256 (Qwen4 / GLM-5.3 unabsorbed) or 512 (GLM-5.3 absorbed)
    uint32_t h_q           = 16u;    // Query heads per rank (4, 8, 16)
    uint32_t h_kv          = 2u;     // KV heads per rank (1, 2, 16; h_q % h_kv == 0)
    uint32_t t_q           = 0u;     // Query tokens in this chunk (>= 1, tail-safe)
    uint32_t t_kv          = 0u;     // Valid KV tokens (0 -> defaults to q_offset + t_q)
    uint32_t q_offset      = 0u;     // Global position of query token 0 (chunked prefill)
    uint32_t window_size   = 0u;     // 0 = full causal; >0 = sliding window length
    bool     causal        = true;   // Causal upper-triangle mask + tile skip
    bool     shared_kv     = false;  // true for GLM-5.3 absorbed MLA (K == V latent)
    bool     use_fp8_mme   = false;  // false = BF16 MME->FP32, true = FP8_143 MME->FP32
    bool     head_major    = false;  // false = [D, H, T] token-major, true = [D, T, H]
    bool     write_ml      = false;  // Write optional [2, H_q, T_q] FP32 (m_nat, l)
    float    softmax_scale = 0.0625f;// Exact 256**-0.5 default (both Qwen4 and GLM-5.3 MLA!)
    float    softcap       = 0.0f;   // [Wave 11] <= 0.0f disables (0-ULP no-op); > 0.0f sets PF_FLAG_SOFTCAP (1<<17)

    PrefillKvFormat kv_format = PrefillKvFormat::kBf16Linear;
    uint32_t block_tokens  = 128u;   // Paged KV only
    uint32_t num_blocks    = 0u;     // Paged KV only
    uint32_t max_blocks    = 0u;     // Paged KV only
    bool     flat_scales   = true;   // Paged INT4 only

    // Optional element strides for zero-copy strided linear BF16 KV (e.g. GLM-5.3 interleaved
    // `s_mla_kv_exp` [K_nope(256), V(256)] per head: dim1_stride=512, dim2_stride=Hq*512).
    // Leave 0 for packed contiguous default.
    uint32_t k_dim1_stride = 0u;
    uint64_t k_dim2_stride = 0ULL;
    uint32_t v_dim1_stride = 0u;
    uint64_t v_dim2_stride = 0ULL;

    // Tile size overrides (0 = auto-select optimal cached shape fitting sram_budget).
    uint32_t bq_tokens     = 0u;     // Query tokens per tile (M_tile = bq_tokens * (h_q / h_kv))
    uint32_t bk_tokens     = 0u;     // KV tokens per tile (multiple of 128 BF16 / 256 FP8)

    bool     use_two_grp_barrier = true;
    uint32_t max_tiles_per_chain = 128u; // Max active K-tiles per PreparedChain segment (0=all)
    uint32_t sync_every_n_segs   = 16u;  // Bound inflight CCB packets for ultra-long T=32K+

    // [Fable Section 4 #2] Opt-in BF16 Mode-2 compact single-pass softmax companion kernel
    // (`banz_mme_prefill_flash_sm1p_bf16.o`). Fails closed to 2-pass `flash_kernel_va` whenever
    // `single_pass_softmax == false`, `sm1p_kernel_va == 0`, or FP8 / K_SCALE / V_SCALE is active.
    bool     single_pass_softmax = false;
    uint64_t sm1p_kernel_va      = 0ULL;

    // [Fable Wave 5] Opt-in standalone sparse-bitmask DSA Mode-2 online softmax kernel
    // (`banz_mme_dsa_softmax_bf16.o`, 4 tensors, 9 SRFs). Exact BF16 MME only (`!use_fp8_mme`);
    // disables `single_pass_softmax` and `kFlagUnmasked` on every tile (causal upper-triangle
    // tiles still skipped!). Zero behavior change when `use_dsa_bitmask == false`.
    bool     use_dsa_bitmask       = false;
    uint64_t dsa_softmax_kernel_va = 0ULL;

    // Optional companion kernel for the K/V stage step of D = 512 paged swizzled INT4 (`banz_mme_flash_stage_i4_bf16.o`).
    // 0 keeps mode 1 of the main kernel. Same bits either way; see `uses_fast_i4_stage`.
    uint64_t stage_i4_kernel_va    = 0ULL;

    // [Fable Wave 2 #14] Opt-in resident reusable PreparedChain template replay (default false
    // so existing callers keep 100% legacy behavior until wired). Pre-builds a tiny canonical
    // radix set of PreparedChains (`{64,32,16,8,4,3,2,1}` <= `resident_max_template_tiles`) +
    // standalone `StageQ` / `EmptyTile` templates and patches only TPC HBM tensors + 13 SRFs
    // in-place (MME descriptors are 100% SRAM-invariant and never rebuilt or re-uploaded).
    bool     use_resident_template       = false;
    uint32_t resident_max_template_tiles = 32u;  // Clamped to [1, 64]
    bool     resident_double_buffer      = true; // 2-slot ping-pong overlapping PDMA H2D || compute0

    // [Wave 11 SCAL defrag part 2] Optional soft byte cap per PreparedChain TPC static ECB image
    // (0 = honor `max_tiles_per_chain` verbatim; zero change for legacy callers). Prevents single
    // contiguous 6-9+ MiB SCAL `hbm_shared` allocations on 128-tile segments.
    uint32_t max_chain_bytes             = 0u;
    // Optional [begin, end) KV-head and Q-tile slice bounds (end == 0 means full [0, h_kv) / [0, n_bq)).
    // Works identically for both token-major (`head_major=false`) and head-major (`head_major=true`,
    // including `use_dsa_bitmask=true` and `dsa_qt_tile_masks`) without tensor stride changes.
    uint32_t kv_head_begin               = 0u;
    uint32_t kv_head_end                 = 0u;
    uint32_t q_tile_begin                = 0u;
    uint32_t q_tile_end                  = 0u;
};

struct PrefillFlashBuffers {
    uint64_t q_bf16_va      = 0ULL; // BF16 [D, H_q, T_q] (or [D, T_q, H_q])
    uint64_t k_va           = 0ULL; // BF16 or UINT8 packed INT4 K (or shared KV latent)
    uint64_t k_scales_va    = 0ULL; // FP32 scales (INT4 KV only)
    uint64_t v_va           = 0ULL; // BF16 or UINT8 packed INT4 V (unread if shared_kv)
    uint64_t v_scales_va    = 0ULL; // FP32 scales (INT4 KV only, unread if shared_kv)
    uint64_t block_table_va = 0ULL; // INT32 [max_blocks] (paged KV only)
    uint64_t out_bf16_va    = 0ULL; // BF16 [D, H_q, T_q] (or [D, T_q, H_q])
    uint64_t out_ml_fp32_va = 0ULL; // Optional FP32 [2, H_q, T_q] (when write_ml == true)
    // [Fable Wave 5] Sparse DSA 1-bit-per-token bitmask (required iff `cfg.use_dsa_bitmask`):
    // HBM 2D INT32/UINT32 [dsa_mask_stride_u32, t_q] (l0cd=0), bit (k_pos & 31) of [k_pos >> 5, q_tok].
    // `dsa_mask_stride_u32` MUST be >= `required_dsa_mask_stride_u32(t_q, t_kv, q_offset, causal, bk)`.
    uint64_t dsa_mask_u32_va     = 0ULL;
    uint32_t dsa_mask_stride_u32 = 0u;
    // [Fable Wave 6] Optional per-Q-tile host bitmask of non-empty KV tiles (`use_dsa_bitmask` only):
    // `[n_bq, dsa_qt_tile_mask_words]` uint64_t words where bit `(kb & 63)` of word `(kb >> 6)` is 1
    // iff at least one query in Q-tile `qb` selects a valid key in `[kb*bk, (kb+1)*bk)`.
    // Zero-bit KV tiles emit 0 StageK/QK^T/Softmax/PV/Merge ops (100% bit-exact skip!).
    const uint64_t* dsa_qt_tile_masks      = nullptr;
    uint32_t        dsa_qt_tile_mask_words = 0u;
    uint32_t        dsa_qt_tile_mask_rows  = 0u;
};

// Exact minimum `mask_u32` dim0 (`uint32_t` words per query row) required by
// `banz_mme_dsa_softmax_bf16.c` (`(k_start + tile_len) >> 5` on the last active K-tile).
inline uint32_t required_dsa_mask_stride_u32(uint32_t t_q,
                                             uint32_t t_kv,
                                             uint32_t q_offset,
                                             bool causal,
                                             uint32_t bk) noexcept {
    if (t_q == 0u || t_kv == 0u || bk == 0u) return 0u;
    const uint64_t k_max_excl = causal
        ? std::min<uint64_t>(uint64_t(t_kv), uint64_t(q_offset) + uint64_t(t_q))
        : uint64_t(t_kv);
    if (k_max_excl == 0ULL) return 0u;
    const uint64_t n_bk = (k_max_excl + uint64_t(bk) - 1ULL) / uint64_t(bk);
    const uint64_t max_k_end = n_bk * uint64_t(bk);
    return static_cast<uint32_t>((max_k_end + 31ULL) >> 5u);
}

struct OwnedFlashPlan {
    std::vector<ge::PreparedChain>    chains;
    std::vector<std::vector<uint8_t>> seg_pkts; // 1 outer ALLOC_BARRIER_V2 per packet
    FlashSramPlan                     sram{};
    uint32_t                          bq_tokens       = 0u;
    uint32_t                          bk_tokens       = 0u;
    uint32_t                          m_tile          = 0u;
    uint32_t                          active_tiles    = 0u;
    uint32_t                          skipped_tiles   = 0u;
    uint32_t                          dsa_empty_skipped_tiles = 0u;
    uint32_t                          unmasked_tiles    = 0u;
    uint32_t                          single_pass_tiles = 0u;
    uint32_t                          outer_barriers    = 0u;
    uint32_t                          inner_barriers  = 0u;
    uint32_t                          tpc_ops         = 0u;
    uint32_t                          mme_ops         = 0u;
    uint32_t                          sync_every_segs = 16u;
    uint64_t                          chain_hbm_bytes = 0ULL;
    FlashBuildError                   last_error      = FlashBuildError::kNone;
    mutable bool                      quarantined     = false;
    ge::DirectScalCard*               owner_card_     = nullptr;

    OwnedFlashPlan() = default;
    OwnedFlashPlan(const OwnedFlashPlan&) = delete;
    OwnedFlashPlan& operator=(const OwnedFlashPlan&) = delete;

    OwnedFlashPlan(OwnedFlashPlan&& other) noexcept
        : chains(std::move(other.chains)),
          seg_pkts(std::move(other.seg_pkts)),
          sram(other.sram),
          bq_tokens(std::exchange(other.bq_tokens, 0u)),
          bk_tokens(std::exchange(other.bk_tokens, 0u)),
          m_tile(std::exchange(other.m_tile, 0u)),
          active_tiles(std::exchange(other.active_tiles, 0u)),
          skipped_tiles(std::exchange(other.skipped_tiles, 0u)),
          dsa_empty_skipped_tiles(std::exchange(other.dsa_empty_skipped_tiles, 0u)),
          unmasked_tiles(std::exchange(other.unmasked_tiles, 0u)),
          single_pass_tiles(std::exchange(other.single_pass_tiles, 0u)),
          outer_barriers(std::exchange(other.outer_barriers, 0u)),
          inner_barriers(std::exchange(other.inner_barriers, 0u)),
          tpc_ops(std::exchange(other.tpc_ops, 0u)),
          mme_ops(std::exchange(other.mme_ops, 0u)),
          sync_every_segs(std::exchange(other.sync_every_segs, 16u)),
          chain_hbm_bytes(std::exchange(other.chain_hbm_bytes, 0ULL)),
          last_error(std::exchange(other.last_error, FlashBuildError::kNone)),
          quarantined(std::exchange(other.quarantined, false)),
          owner_card_(std::exchange(other.owner_card_, nullptr)) {
        other.chains.clear();
        other.seg_pkts.clear();
        other.sram = FlashSramPlan{};
    }

    OwnedFlashPlan& operator=(OwnedFlashPlan&& other) noexcept {
        if (this != &other) {
            if (owner_card_ != nullptr && !chains.empty()) {
                free(*owner_card_);
            } else {
                chains.clear();
                seg_pkts.clear();
            }
            chains          = std::move(other.chains);
            seg_pkts        = std::move(other.seg_pkts);
            sram            = other.sram;
            bq_tokens       = std::exchange(other.bq_tokens, 0u);
            bk_tokens       = std::exchange(other.bk_tokens, 0u);
            m_tile          = std::exchange(other.m_tile, 0u);
            active_tiles    = std::exchange(other.active_tiles, 0u);
            skipped_tiles   = std::exchange(other.skipped_tiles, 0u);
            dsa_empty_skipped_tiles = std::exchange(other.dsa_empty_skipped_tiles, 0u);
            unmasked_tiles    = std::exchange(other.unmasked_tiles, 0u);
            single_pass_tiles = std::exchange(other.single_pass_tiles, 0u);
            outer_barriers    = std::exchange(other.outer_barriers, 0u);
            inner_barriers  = std::exchange(other.inner_barriers, 0u);
            tpc_ops         = std::exchange(other.tpc_ops, 0u);
            mme_ops         = std::exchange(other.mme_ops, 0u);
            sync_every_segs = std::exchange(other.sync_every_segs, 16u);
            chain_hbm_bytes = std::exchange(other.chain_hbm_bytes, 0ULL);
            last_error      = std::exchange(other.last_error, FlashBuildError::kNone);
            quarantined     = std::exchange(other.quarantined, false);
            owner_card_     = std::exchange(other.owner_card_, nullptr);
            other.chains.clear();
            other.seg_pkts.clear();
            other.sram = FlashSramPlan{};
        }
        return *this;
    }

    ~OwnedFlashPlan() noexcept {
        if (owner_card_ != nullptr && !chains.empty()) {
            free(*owner_card_);
        }
    }

    void free(ge::DirectScalCard& card) noexcept {
        // After a submit/wait failure, deliberately quarantine (do not reclaim)
        // SCAL hbm_shared chain memory so the device cannot fetch reallocated ECBs
        // while earlier packets may still be running (internal #31 P2-7).
        if (!quarantined) {
            for (auto& ch : chains) card.free_prepared_chain(ch);
        }
        chains.clear();
        seg_pkts.clear();
        sram = FlashSramPlan{};
        bq_tokens = bk_tokens = m_tile = 0u;
        active_tiles = skipped_tiles = dsa_empty_skipped_tiles = unmasked_tiles = single_pass_tiles = 0u;
        outer_barriers = inner_barriers = tpc_ops = mme_ops = 0u;
        chain_hbm_bytes = 0ULL;
        last_error = FlashBuildError::kNone;
        quarantined = false;
        owner_card_ = nullptr;
    }

    bool valid() const noexcept { return !quarantined && !chains.empty() && !seg_pkts.empty(); }

    bool execute_sync(ge::DirectScalCard& card,
                      double* submit_us = nullptr,
                      std::string* err_msg = nullptr,
                      double timeout_ms = 10000.0) const {
        if (quarantined) {
            if (err_msg) *err_msg = "OwnedFlashPlan is quarantined after prior submit/wait failure";
            return false;
        }
        if (!valid()) {
            if (err_msg) *err_msg = "OwnedFlashPlan is empty";
            return false;
        }
        uint64_t target = 0ULL;
        double tot_sub = 0.0;
        const uint32_t flush_n = (sync_every_segs > 0u) ? sync_every_segs : 16u;
        uint32_t inflight = 0u;
        for (size_t i = 0u; i < seg_pkts.size(); ++i) {
            double su = 0.0;
            if (!card.submit_compute_ccb(seg_pkts[i], &target, submit_us ? &su : nullptr, err_msg)) {
                card.reset_recipe_base_trackers();
                quarantined = true;
                if (inflight > 0u) card.mark_poisoned();
                return false;
            }
            tot_sub += su;
            ++inflight;
            if (inflight >= flush_n && (i + 1u) < seg_pkts.size()) {
                if (!card.wait_compute_cg(target, timeout_ms, err_msg)) {
                    card.reset_recipe_base_trackers();
                    quarantined = true;
                    card.mark_poisoned();
                    return false;
                }
                inflight = 0u;
            }
        }
        card.reset_recipe_base_trackers();
        if (submit_us) *submit_us = tot_sub;
        if (!card.wait_compute_cg(target, timeout_ms, err_msg)) {
            quarantined = true;
            card.mark_poisoned();
            return false;
        }
        return true;
    }
};

namespace detail {

// O(n_bq) tile counter with O(1) closed-form unmasked K-tile math per Q-block.
// Saturates outputs at UINT32_MAX so tiny tile sizes on huge sequences cannot wrap (internal P2-4).
inline void count_active_tiles(uint32_t t_q, uint32_t t_kv, uint32_t q_offset,
                               uint32_t window_size, bool causal,
                               uint32_t bq, uint32_t bk,
                               uint32_t& active_out, uint32_t& unmasked_out,
                               uint32_t& total_out) noexcept {
    if (bq == 0u || bk == 0u || t_q == 0u || t_kv == 0u) {
        total_out = active_out = unmasked_out = 0u;
        return;
    }
    const uint64_t tq64 = t_q;
    const uint64_t tkv64 = t_kv;
    const uint64_t qoff64 = q_offset;
    const uint64_t win64 = window_size;
    const uint64_t bq64 = bq;
    const uint64_t bk64 = bk;
    const uint64_t n_bq = (tq64 + bq64 - 1ULL) / bq64;
    const uint64_t n_bk = (tkv64 + bk64 - 1ULL) / bk64;
    const uint64_t full_k_hi = tkv64 / bk64;
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    total_out = static_cast<uint32_t>(std::min<uint64_t>(n_bq * n_bk, kMaxU32));
    uint64_t act = 0ULL;
    uint64_t unm = 0ULL;
    for (uint64_t qb = 0ULL; qb < n_bq; ++qb) {
        const uint64_t q0 = qb * bq64;
        const uint64_t q1 = std::min(q0 + bq64, tq64) - 1ULL;
        const bool full_q = (q0 + bq64 <= tq64);
        const uint64_t k_max_excl = causal ? std::min<uint64_t>(tkv64, qoff64 + q1 + 1u) : tkv64;
        const uint64_t k_min_incl =
            (win64 > 0u && (qoff64 + q0 + 1u) > win64)
                ? (qoff64 + q0 + 1u - win64)
                : 0u;
        if (k_min_incl >= k_max_excl) continue;
        const uint64_t bk_lo = k_min_incl / bk64;
        const uint64_t bk_hi = (k_max_excl + bk64 - 1u) / bk64;
        act += (bk_hi - bk_lo);
        if (!full_q) continue;
        // Exact O(1) closed-form count of unmasked K-tiles in [bk_lo, bk_hi):
        //   full_k     : (kb + 1) * bk <= t_kv         <=> kb < t_kv / bk
        //   below_diag : q_offset + q0 + 1 >= (kb+1)*bk <=> kb < (q_offset + q0 + 1) / bk
        //   above_win  : kb * bk >= wmin               <=> kb >= ceil(wmin / bk)
        uint64_t lo_u = bk_lo;
        uint64_t hi_u = std::min<uint64_t>(bk_hi, full_k_hi);
        if (causal) {
            hi_u = std::min<uint64_t>(hi_u, (qoff64 + q0 + 1u) / bk64);
        }
        if (win64 > 0u && (qoff64 + q1 + 1u) > win64) {
            const uint64_t wmin = qoff64 + q1 + 1u - win64;
            lo_u = std::max<uint64_t>(lo_u, (wmin + bk64 - 1u) / bk64);
        }
        if (hi_u > lo_u) unm += (hi_u - lo_u);
    }
    active_out = static_cast<uint32_t>(std::min<uint64_t>(act, kMaxU32));
    unmasked_out = static_cast<uint32_t>(std::min<uint64_t>(unm, kMaxU32));
}

// The fast stage kernel covers exactly one shape; every other request stays on the main kernel. Resident templates
// are keyed by the main kernel only, so they stay there too.
inline bool uses_fast_i4_stage(const PrefillFlashConfig& cfg) noexcept {
    return cfg.stage_i4_kernel_va != 0ULL && cfg.d_head == 512u && !cfg.use_fp8_mme && !cfg.use_resident_template &&
           cfg.kv_format == PrefillKvFormat::kInt4SwzPaged && cfg.block_tokens > 0u &&
           (cfg.block_tokens & (cfg.block_tokens - 1u)) == 0u;
}

inline bool is_flash_tile_unmasked(const PrefillFlashConfig& cfg,
                                   uint32_t t_kv, uint32_t bk,
                                   uint32_t q_start, uint32_t q_last,
                                   bool full_q, uint32_t kb) noexcept {
    if (cfg.use_dsa_bitmask) return false; // sparse bitmask must evaluate every active tile
    if (!full_q) return false;
    const uint64_t k0 = uint64_t(kb) * uint64_t(bk);
    const uint64_t k_last = k0 + uint64_t(bk) - 1ULL;
    const bool full_k = (k0 + uint64_t(bk) <= uint64_t(t_kv));
    const bool below_diag = !cfg.causal || (uint64_t(cfg.q_offset) + uint64_t(q_start) >= k_last);
    const bool above_win =
        (cfg.window_size == 0u) ||
        (uint64_t(cfg.q_offset) + uint64_t(q_last) + 1ULL <= uint64_t(cfg.window_size)) ||
        (k0 >= (uint64_t(cfg.q_offset) + uint64_t(q_last) + 1ULL - uint64_t(cfg.window_size)));
    return full_k && below_diag && above_win;
}

inline bool append_seg_pkt(ge::DirectScalCard& card,
                           std::vector<std::vector<uint8_t>>& seg_pkts,
                           const ge::PreparedChain& ch,
                           bool use_two_grp,
                           uint64_t& lb_tpc,
                           uint64_t& lb_mme,
                           uint32_t& outer_bars) {
    static constexpr uint8_t kAll[4] = {
        ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr};
    static constexpr uint8_t kTwo[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};
    const uint32_t fo_inc = card.compute_force_order() ? card.compute_force_order_inc() : 0u;
    const uint16_t two_tgt = static_cast<uint16_t>(card.tpc_completions() + card.mme_completions() + fo_inc);
    const uint16_t all_tgt = card.compute_barrier_target_all();
    const bool two = use_two_grp && (card.tpc_completions() + card.mme_completions() > 0u);
    const uint8_t* grps = two ? kTwo : kAll;
    const uint8_t ngrps = two ? 2u : 4u;
    const uint16_t tgt = two ? two_tgt : all_tgt;
    const uint8_t cg_idx = static_cast<uint8_t>(card.compute_cg_index());

    // Emit UPDATE_RECIPE_BASE0 per packet whenever base changes (always safe across resets).
    const bool upd_tpc = ch.has_tpc() && (lb_tpc != ch.tpc_exec_dev_va);
    const bool upd_mme = ch.has_mme() && (lb_mme != ch.mme_exec_dev_va);

    ge::CommandStreamBuilder sc;
    sc.set_command_alignment(card.compute_cmd_align());
    sc.emit_alloc_barrier_v2(cg_idx, tgt, grps, ngrps, true, true, 1u, false);
    if (ch.has_tpc()) {
        if (upd_tpc) {
            const uint8_t g = ge::kScalGroupTpc;
            sc.emit_update_recipe_base0(ch.tpc_exec_dev_va, &g, 1u);
        }
        sc.emit_dispatch_ecb_v3(ge::kScalGroupTpc, ch.tpc_dyn_core_addr, ch.tpc_stat_chunks,
                                ch.tpc_single_static, true, ch.tpc_eng_off_chunks);
    }
    if (ch.has_mme()) {
        if (upd_mme) {
            const uint8_t g = ge::kScalGroupMme;
            sc.emit_update_recipe_base0(ch.mme_exec_dev_va, &g, 1u);
        }
        sc.emit_dispatch_ecb_v3(ge::kScalGroupMme, ch.mme_dyn_core_addr, ch.mme_stat_chunks,
                                ch.mme_single_static, true, ch.mme_eng_off_chunks);
    }
    sc.emit_dispatch_barrier(grps, ngrps);
    sc.pad_to_256();
    if (sc.has_error()) return false;
    seg_pkts.push_back(sc.bytes());

    if (upd_tpc) lb_tpc = ch.tpc_exec_dev_va;
    if (upd_mme) lb_mme = ch.mme_exec_dev_va;
    ++outer_bars;
    return true;
}

inline std::array<uint32_t, 13> pack_flash_srfs(int32_t mode, int32_t flags, float scale_log2e,
                                                int32_t tile_len, int32_t q_per_kv,
                                                int32_t q_start, int32_t k_start,
                                                int32_t t_q, int32_t t_kv,
                                                int32_t q_offset, int32_t kv_h,
                                                int32_t window_size,
                                                float softcap = 0.0f) noexcept {
    const float eff_softcap = (softcap > 0.0f && std::isfinite(softcap)) ? softcap : 0.0f;
    return {
        static_cast<uint32_t>(mode),
        static_cast<uint32_t>(flags),
        f32_to_u32(scale_log2e),
        static_cast<uint32_t>(tile_len),
        static_cast<uint32_t>(q_per_kv),
        static_cast<uint32_t>(q_start),
        static_cast<uint32_t>(k_start),
        static_cast<uint32_t>(t_q),
        static_cast<uint32_t>(t_kv),
        static_cast<uint32_t>(q_offset),
        static_cast<uint32_t>(kv_h),
        static_cast<uint32_t>(window_size),
        f32_to_u32(eff_softcap),
    };
}

// Zero-temporary emplace into `ops` (avoids per-op temporary std::vector<BlockTpcTensor> copies).
inline void emplace_flash_tpc_op(std::vector<ge::ChainOpSpec>& ops,
                                 ge::ChainBarrierMode wm,
                                 uint64_t va,
                                 const std::array<ge::BlockTpcTensor, 8>& tensors,
                                 const std::array<uint32_t, 13>& srfs,
                                 uint32_t g0,
                                 uint32_t box0) {
    ge::ChainOpSpec& s = ops.emplace_back();
    s.engine_group = ge::kScalGroupTpc;
    s.wait_before  = wm;
    s.signal_after = true;
    s.tpc.kernel_text_hbm_va = va;
    s.tpc.tensors.assign(tensors.begin(), tensors.end());
    s.tpc.srfs.assign(srfs.begin(), srfs.end());
    s.tpc.grid_size[0] = std::max(1u, g0);
    s.tpc.box_size[0]  = box0;
    s.tpc.small_vlm    = false;
}

// [Fable Wave 5] 4-tensor / 9-SRF emplace for `banz_mme_dsa_softmax_bf16.o`.
inline void emplace_dsa_softmax_tpc_op(std::vector<ge::ChainOpSpec>& ops,
                                       ge::ChainBarrierMode wm,
                                       uint64_t va,
                                       const std::array<ge::BlockTpcTensor, 4>& tensors,
                                       const std::array<uint32_t, 9>& srfs,
                                       uint32_t g0,
                                       uint32_t box0) {
    ge::ChainOpSpec& s = ops.emplace_back();
    s.engine_group = ge::kScalGroupTpc;
    s.wait_before  = wm;
    s.signal_after = true;
    s.tpc.kernel_text_hbm_va = va;
    s.tpc.tensors.assign(tensors.begin(), tensors.end());
    s.tpc.srfs.assign(srfs.begin(), srfs.end());
    s.tpc.grid_size[0] = std::max(1u, g0);
    s.tpc.box_size[0]  = box0;
    s.tpc.small_vlm    = false;
}

inline void emplace_flash_mme_op(std::vector<ge::ChainOpSpec>& ops,
                                 const ge::MmeDescriptorTemplate* tmpl,
                                 uint64_t a, uint64_t b, uint64_t c,
                                 ge::ChainBarrierMode wm) {
    ge::ChainOpSpec& s = ops.emplace_back();
    s.engine_group = ge::kScalGroupMme;
    s.wait_before  = wm;
    s.signal_after = true;
    s.mme_tmpl     = tmpl;
    s.mme_addr_a   = a;
    s.mme_addr_b   = b;
    s.mme_addr_c   = c;
}

inline ge::TpcLaunchParams make_flash_op(uint64_t va,
                                         const std::vector<ge::BlockTpcTensor>& tensors,
                                         int32_t mode, int32_t flags, float scale_log2e,
                                         int32_t tile_len, int32_t q_per_kv,
                                         int32_t q_start, int32_t k_start,
                                         int32_t t_q, int32_t t_kv,
                                         int32_t q_offset, int32_t kv_h,
                                         int32_t window_size,
                                         uint32_t g0,
                                         float softcap = 0.0f) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = va;
    p.tensors = tensors;
    const auto s = pack_flash_srfs(mode, flags, scale_log2e, tile_len, q_per_kv,
                                   q_start, k_start, t_q, t_kv, q_offset, kv_h, window_size,
                                   softcap);
    p.srfs.assign(s.begin(), s.end());
    p.grid_size[0] = std::max(1u, g0);
    p.box_size[0]  = pick_box_all24(p.grid_size[0]);
    p.small_vlm    = false;
    return p;
}

enum class FlashTpcOpRole : uint8_t {
    kStageQ       = 0u,
    kStageK       = 1u,
    kStageV       = 2u,
    kSoftmax      = 3u,
    kMerge        = 4u,
    kEmptySoftmax = 5u,
    kEmptyMerge   = 6u,
};

struct FlashTpcOpMeta {
    FlashTpcOpRole role           = FlashTpcOpRole::kStageQ;
    uint32_t       tile_i         = 0u;
    bool           is_first_merge = false;
    bool           is_last_merge  = false;
};

// Shared precomputed descriptor & flag bundle used identically by both `build_prefill_flash_plan`
// and `PrefillFlashTemplateCache` so tensor/flag logic can never drift apart.
struct FlashResolvedDescriptors {
    FlashSramPlan sp{};
    uint32_t      bq           = 0u;
    uint32_t      bk           = 0u;
    uint32_t      m_tile       = 0u;
    uint32_t      qpk          = 0u;
    uint32_t      t_kv         = 0u;
    uint32_t      box_m        = 1u;
    uint32_t      box_bk       = 1u;
    float         scale_log2e  = 0.0f;
    float         softcap      = 0.0f;
    bool          is_int4      = false;
    bool          is_paged     = false;
    bool          is_swz       = false;
    bool          fp8_swz_perm = false;
    bool          use_sm1p        = false;
    bool          use_dsa_bitmask = false;
    int32_t       base_hm      = 0;
    int32_t       sq_flags     = 0;
    int32_t       skv_flags    = 0;
    int32_t       sm_base_flags = 0;
    uint64_t      flash_kva    = 0ULL;
    uint64_t      sm_kva       = 0ULL;
    uint64_t      dsa_sm_kva   = 0ULL;
    uint64_t      stage_kva    = 0ULL;

    // Runtime-varying HBM tensors (patched in-place on resident templates):
    ge::BlockTpcTensor q_in_t{};
    ge::BlockTpcTensor o_out_t{};
    ge::BlockTpcTensor ml_out_t{};
    ge::BlockTpcTensor k_src_t{};
    ge::BlockTpcTensor v_src_t{};
    ge::BlockTpcTensor k_i4sc_t{};
    ge::BlockTpcTensor v_i4sc_t{};
    ge::BlockTpcTensor bt_t{};
    ge::BlockTpcTensor dsa_mask_t{}; // 2D [dsa_mask_stride_u32, t_q] INT32/U32 in HBM (l0cd=0)

    // SRAM-invariant tensors (precomputed ONCE per call/template):
    ge::BlockTpcTensor dum{};
    ge::BlockTpcTensor q_sr_t{};
    ge::BlockTpcTensor q_sc_t{};
    ge::BlockTpcTensor o_acc_t{};
    ge::BlockTpcTensor ml_acc_t{};
    ge::BlockTpcTensor k_dst_t[4]{};
    ge::BlockTpcTensor k_sc_t[4]{};
    ge::BlockTpcTensor v_dst_t[3]{};
    ge::BlockTpcTensor v_sc_t[3]{};
    ge::BlockTpcTensor s_t[2]{};
    ge::BlockTpcTensor p_t[2]{};
    ge::BlockTpcTensor ot_t[2]{};
    ge::BlockTpcTensor mlt_t[3]{};

    static FlashResolvedDescriptors build(const PrefillFlashConfig& cfg,
                                          const PrefillFlashBuffers& buf,
                                          uint64_t flash_kernel_va,
                                          const FlashSramPlan& sram_in,
                                          uint32_t bq_in,
                                          uint32_t bk_in,
                                          uint32_t t_kv_in) noexcept {
        FlashResolvedDescriptors d{};
        d.sp           = sram_in;
        d.bq           = bq_in;
        d.bk           = bk_in;
        d.qpk          = cfg.h_q / cfg.h_kv;
        d.m_tile       = bq_in * d.qpk;
        d.t_kv         = t_kv_in;
        d.box_m        = pick_box_all24(std::max(1u, d.m_tile));
        d.box_bk       = pick_box_all24(std::max(1u, bk_in));
        d.scale_log2e  = cfg.softmax_scale * kLog2E;
        d.is_int4      = kv_is_int4(cfg.kv_format);
        d.is_paged     = kv_is_paged(cfg.kv_format);
        d.is_swz       = kv_is_swz(cfg.kv_format);
        d.fp8_swz_perm = cfg.use_fp8_mme && d.is_int4 && d.is_swz && (cfg.d_head == 256u);

        const uint32_t n_tiles_d = cfg.d_head / 256u;
        const ge::TpcTensorDataType sram_dt = cfg.use_fp8_mme ? ge::kTpcDtFp8_143 : ge::kTpcDtBf16;
        d.dum = make_tpc_dummy(d.sp.dummy);

        const uint32_t q_d1 = cfg.head_major ? cfg.t_q : cfg.h_q;
        const uint32_t q_d2 = cfg.head_major ? cfg.h_q : cfg.t_q;
        d.q_in_t   = make_tpc_3d_strided(buf.q_bf16_va,   ge::kTpcDtBf16, cfg.d_head, q_d1, q_d2);
        d.o_out_t  = make_tpc_3d_strided(buf.out_bf16_va, ge::kTpcDtBf16, cfg.d_head, q_d1, q_d2);
        d.ml_out_t = cfg.write_ml
                         ? make_tpc_3d_strided(buf.out_ml_fp32_va, ge::kTpcDtFp32, 2u, q_d1, q_d2)
                         : d.dum;
        d.q_sr_t   = make_tpc_2d(d.sp.q_buf, sram_dt, cfg.d_head, d.m_tile, false);
        d.q_sc_t   = cfg.use_fp8_mme ? make_tpc_1d(d.sp.q_sc, ge::kTpcDtFp32, d.m_tile, false) : d.dum;
        d.o_acc_t  = make_tpc_2d(d.sp.o_acc,  ge::kTpcDtFp32, cfg.d_head, d.m_tile, false);
        d.ml_acc_t = make_tpc_2d(d.sp.ml_acc, ge::kTpcDtFp32, 2u, d.m_tile, false);

        const uint32_t n_kb = cfg.shared_kv ? 4u : 2u;
        const uint32_t n_ksc = cfg.shared_kv ? 4u : 3u;
        for (uint32_t s = 0u; s < n_kb; ++s) {
            d.k_dst_t[s] = make_tpc_2d(d.sp.k_buf[s], sram_dt, cfg.d_head, bk_in, false);
        }
        for (uint32_t s = 0u; s < n_ksc; ++s) {
            d.k_sc_t[s] = cfg.use_fp8_mme
                              ? make_tpc_1d(d.sp.k_sc[s], ge::kTpcDtFp32, bk_in, false)
                              : d.dum;
        }
        if (!cfg.shared_kv) {
            for (uint32_t s = 0u; s < 3u; ++s) {
                d.v_dst_t[s] = make_tpc_2d(d.sp.v_buf[s], sram_dt, cfg.d_head, bk_in, false);
                d.v_sc_t[s]  = cfg.use_fp8_mme
                                   ? make_tpc_1d(d.sp.v_sc[s], ge::kTpcDtFp32, bk_in, false)
                                   : d.dum;
            }
        }
        for (uint32_t s = 0u; s < 2u; ++s) {
            d.s_t[s]  = make_tpc_2d(d.sp.s_buf[s],  ge::kTpcDtFp32, bk_in, d.m_tile, false);
            d.p_t[s]  = make_tpc_2d(d.sp.p_buf[s],  sram_dt,        bk_in, d.m_tile, false);
            d.ot_t[s] = make_tpc_2d(d.sp.o_tile[s], ge::kTpcDtFp32, cfg.d_head, d.m_tile, false);
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            d.mlt_t[s] = make_tpc_2d(d.sp.ml_tile[s], ge::kTpcDtFp32, 4u, d.m_tile, false);
        }

        // Keep l0cd=0 (bypass_l0=false) for 256 B HBM line coalescing on packed INT4 and BF16 KV.
        const ge::TpcTensorDataType kv_src_dt = d.is_int4 ? ge::kTpcDtUint8 : ge::kTpcDtBf16;
        const uint32_t kv_d0 = d.is_int4 ? (cfg.d_head / 2u) : cfg.d_head;
        const uint32_t kv_d1 = cfg.head_major ? t_kv_in : cfg.h_kv;
        const uint32_t kv_d2 = cfg.head_major ? cfg.h_kv : t_kv_in;
        d.k_src_t = d.is_paged
                        ? make_tpc_4d(buf.k_va, kv_src_dt, kv_d0, cfg.block_tokens, cfg.h_kv, cfg.num_blocks, false)
                        : make_tpc_3d_strided(buf.k_va, kv_src_dt, kv_d0, kv_d1, kv_d2,
                                              cfg.k_dim1_stride, cfg.k_dim2_stride, false);
        const uint64_t v_va_eff = cfg.shared_kv ? buf.k_va : buf.v_va;
        d.v_src_t = d.is_paged
                        ? make_tpc_4d(v_va_eff, kv_src_dt, kv_d0, cfg.block_tokens, cfg.h_kv, cfg.num_blocks, false)
                        : make_tpc_3d_strided(v_va_eff, kv_src_dt, kv_d0, kv_d1, kv_d2,
                                              cfg.shared_kv ? cfg.k_dim1_stride : cfg.v_dim1_stride,
                                              cfg.shared_kv ? cfg.k_dim2_stride : cfg.v_dim2_stride, false);
        auto make_i4_sc_t = [&](uint64_t va) noexcept -> ge::BlockTpcTensor {
            if (!d.is_int4) return d.dum;
            if (d.is_paged) {
                return cfg.flat_scales
                           ? make_tpc_3d_strided(va, ge::kTpcDtFp32, n_tiles_d * cfg.block_tokens, cfg.h_kv, cfg.num_blocks)
                           : make_tpc_4d(va, ge::kTpcDtFp32, n_tiles_d, cfg.block_tokens, cfg.h_kv, cfg.num_blocks);
            }
            return make_tpc_3d_strided(va, ge::kTpcDtFp32, n_tiles_d, kv_d1, kv_d2);
        };
        d.k_i4sc_t = make_i4_sc_t(buf.k_scales_va);
        d.v_i4sc_t = make_i4_sc_t(cfg.shared_kv ? buf.k_scales_va : buf.v_scales_va);
        d.bt_t = d.is_paged ? make_tpc_1d(buf.block_table_va, ge::kTpcDtInt32, cfg.max_blocks, false) : d.dum;

        d.base_hm   = cfg.head_major ? kFlagHeadMajor : 0;
        d.sq_flags  = d.base_hm | (cfg.use_fp8_mme ? kFlagFp8 : 0) | (d.fp8_swz_perm ? kFlagSwz : 0);
        d.skv_flags = d.base_hm |
                      (cfg.use_fp8_mme ? kFlagFp8 : 0) |
                      (d.is_int4 ? kFlagKvInt4 : 0) |
                      (d.is_paged ? kFlagKvPaged : 0) |
                      (d.is_swz ? kFlagSwz : 0) |
                      (cfg.flat_scales ? kFlagFlatScales : 0);
        d.softcap = (cfg.softcap > 0.0f && std::isfinite(cfg.softcap)) ? cfg.softcap : 0.0f;
        d.sm_base_flags =
            (cfg.use_fp8_mme ? (kFlagFp8 | kFlagKScale | kFlagVScale | kFlagQScale) : 0) |
            (cfg.causal ? kFlagCausal : 0) |
            ((d.softcap > 0.0f) ? kFlagSoftcap : 0);
        // [Fable Section 4 #2] Fail-closed BF16-only gate for single-pass Mode-2 softmax companion ELF.
        // Disabled whenever `use_dsa_bitmask` or `softcap > 0.0f` is active (`sm1p` lacks both).
        d.use_dsa_bitmask = cfg.use_dsa_bitmask;
        d.dsa_sm_kva      = cfg.use_dsa_bitmask ? cfg.dsa_softmax_kernel_va : 0ULL;
        d.dsa_mask_t      = cfg.use_dsa_bitmask
                                ? make_tpc_2d(buf.dsa_mask_u32_va, ge::kTpcDtInt32,
                                              buf.dsa_mask_stride_u32, cfg.t_q, /*bypass_l0=*/false)
                                : d.dum;
        d.use_sm1p  = !cfg.use_dsa_bitmask && !(d.softcap > 0.0f) &&
                      cfg.single_pass_softmax && (cfg.sm1p_kernel_va != 0ULL) &&
                      !cfg.use_fp8_mme &&
                      ((d.sm_base_flags & (kFlagFp8 | kFlagKScale | kFlagVScale)) == 0);
        d.flash_kva = flash_kernel_va;
        d.stage_kva = uses_fast_i4_stage(cfg) ? cfg.stage_i4_kernel_va : flash_kernel_va;
        d.sm_kva    = d.use_sm1p ? cfg.sm1p_kernel_va : flash_kernel_va;
        return d;
    }
};

// Shared sub-segment op emitter (`n >= 1` K-tiles) used identically by `build_prefill_flash_plan`
// and `PrefillFlashTemplateCache`. Optionally records per-TPC-op `FlashTpcOpMeta` for patching.
inline void emit_flash_stage_q_op(std::vector<ge::ChainOpSpec>& ops,
                                  std::vector<FlashTpcOpMeta>* tpc_meta_out,
                                  const FlashResolvedDescriptors& d,
                                  const PrefillFlashConfig& cfg,
                                  uint32_t kh,
                                  uint32_t q_start,
                                  ge::ChainBarrierMode wm) {
    emplace_flash_tpc_op(
        ops, wm, d.flash_kva,
        {d.q_in_t, d.q_sr_t, d.q_sc_t, d.dum, d.dum, d.dum, d.dum, d.dum},
        pack_flash_srfs(0, d.sq_flags, 0.0f, int32_t(d.bk), int32_t(d.qpk),
                        int32_t(q_start), 0, int32_t(cfg.t_q), int32_t(d.t_kv),
                        int32_t(cfg.q_offset), int32_t(kh), 0),
        d.m_tile, d.box_m);
    if (tpc_meta_out) {
        tpc_meta_out->push_back(FlashTpcOpMeta{FlashTpcOpRole::kStageQ, 0u, false, false});
    }
}

inline void emit_flash_empty_tile_ops(std::vector<ge::ChainOpSpec>& ops,
                                      std::vector<FlashTpcOpMeta>* tpc_meta_out,
                                      const FlashResolvedDescriptors& d,
                                      const PrefillFlashConfig& cfg,
                                      uint32_t kh,
                                      uint32_t q_start,
                                      ge::ChainBarrierMode w0) {
    const int32_t empty_sm_flags = d.sm_base_flags & ~(kFlagKScale | kFlagVScale | kFlagQScale);
    emplace_flash_tpc_op(
        ops, w0, d.flash_kva,
        {d.s_t[0], d.dum, d.dum, d.p_t[0], d.mlt_t[0], d.dum, d.dum, d.dum},
        pack_flash_srfs(2, empty_sm_flags, d.scale_log2e, int32_t(d.bk), int32_t(d.qpk),
                        int32_t(q_start), int32_t(d.t_kv), int32_t(cfg.t_q), int32_t(d.t_kv),
                        int32_t(cfg.q_offset), int32_t(kh), int32_t(cfg.window_size), d.softcap),
        d.m_tile, d.box_m);
    if (tpc_meta_out) {
        tpc_meta_out->push_back(FlashTpcOpMeta{FlashTpcOpRole::kEmptySoftmax, 0u, false, false});
    }
    emplace_flash_tpc_op(
        ops, ge::ChainBarrierMode::kWaitTpc, d.flash_kva,
        {d.ot_t[0], d.mlt_t[0], d.o_acc_t, d.ml_acc_t, d.o_out_t, d.ml_out_t, d.dum, d.dum},
        pack_flash_srfs(3, d.base_hm | kFlagResetAcc | kFlagFinalize | (cfg.write_ml ? kFlagWriteMl : 0),
                        0.0f, 0, int32_t(d.qpk), int32_t(q_start), 0,
                        int32_t(cfg.t_q), int32_t(d.t_kv), int32_t(cfg.q_offset), int32_t(kh), 0),
        d.m_tile, d.box_m);
    if (tpc_meta_out) {
        tpc_meta_out->push_back(FlashTpcOpMeta{FlashTpcOpRole::kEmptyMerge, 0u, true, true});
    }
}

inline void emit_flash_kv_loop_ops(std::vector<ge::ChainOpSpec>& ops,
                                   std::vector<FlashTpcOpMeta>* tpc_meta_out,
                                   const FlashResolvedDescriptors& d,
                                   const PrefillFlashConfig& cfg,
                                   const ge::MmeDescriptorTemplate* qk_tmpl,
                                   const ge::MmeDescriptorTemplate* pv_tmpl,
                                   uint32_t kh,
                                   uint32_t q_start,
                                   uint32_t q_last,
                                   bool full_q,
                                   uint32_t sub_lo,
                                   uint32_t n,
                                   bool include_stage_q,
                                   bool reset_acc_first,
                                   bool finalize_last,
                                   ge::ChainBarrierMode w_pro,
                                   uint32_t* unmasked_counter,
                                   uint32_t* single_pass_counter,
                                   const uint32_t* kb_list = nullptr) {
    const bool sh = cfg.shared_kv;
    auto k_slot   = [sh](uint32_t i) noexcept -> uint32_t { return sh ? (i & 3u) : (i & 1u); };
    auto ksc_slot = [sh](uint32_t i) noexcept -> uint32_t { return sh ? (i & 3u) : (i % 3u); };
    auto v_va_of  = [&](uint32_t i) noexcept -> uint64_t {
        return sh ? d.sp.k_buf[i & 3u] : d.sp.v_buf[i % 3u];
    };

    auto emit_stage_k = [&](uint32_t i, ge::ChainBarrierMode wm) {
        const uint32_t kb = kb_list ? kb_list[i] : (sub_lo + i);
        emplace_flash_tpc_op(
            ops, wm, d.stage_kva,
            {d.k_src_t, d.k_dst_t[k_slot(i)], d.k_sc_t[ksc_slot(i)], d.k_i4sc_t, d.bt_t, d.dum, d.dum, d.dum},
            pack_flash_srfs(1, d.skv_flags, 0.0f, int32_t(d.bk), int32_t(d.qpk),
                            int32_t(q_start), int32_t(kb * d.bk), int32_t(cfg.t_q), int32_t(d.t_kv),
                            int32_t(cfg.q_offset), int32_t(kh), 0),
            d.bk, d.box_bk);
        if (tpc_meta_out) {
            tpc_meta_out->push_back(FlashTpcOpMeta{FlashTpcOpRole::kStageK, i, false, false});
        }
    };
    auto emit_stage_v = [&](uint32_t i, ge::ChainBarrierMode wm) {
        const uint32_t kb = kb_list ? kb_list[i] : (sub_lo + i);
        const uint32_t vs = i % 3u;
        emplace_flash_tpc_op(
            ops, wm, d.stage_kva,
            {d.v_src_t, d.v_dst_t[vs], d.v_sc_t[vs], d.v_i4sc_t, d.bt_t, d.dum, d.dum, d.dum},
            pack_flash_srfs(1, d.skv_flags, 0.0f, int32_t(d.bk), int32_t(d.qpk),
                            int32_t(q_start), int32_t(kb * d.bk), int32_t(cfg.t_q), int32_t(d.t_kv),
                            int32_t(cfg.q_offset), int32_t(kh), 0),
            d.bk, d.box_bk);
        if (tpc_meta_out) {
            tpc_meta_out->push_back(FlashTpcOpMeta{FlashTpcOpRole::kStageV, i, false, false});
        }
    };
    auto emit_qk = [&](uint32_t i, ge::ChainBarrierMode wm) {
        emplace_flash_mme_op(ops, qk_tmpl, d.sp.q_buf, d.sp.k_buf[k_slot(i)], d.sp.s_buf[i & 1u], wm);
    };
    auto emit_pv = [&](uint32_t i, ge::ChainBarrierMode wm) {
        emplace_flash_mme_op(ops, pv_tmpl, d.sp.p_buf[i & 1u], v_va_of(i), d.sp.o_tile[i & 1u], wm);
    };
    auto emit_sm = [&](uint32_t i, ge::ChainBarrierMode wm) {
        const uint32_t kb = kb_list ? kb_list[i] : (sub_lo + i);
        if (d.use_dsa_bitmask) {
            // [Fable Wave 5] Exact sparse-bitmask Mode-2 softmax (`banz_mme_dsa_softmax_bf16.o`):
            // NEVER sets `kFlagUnmasked` or `sm1p`; output `P_tile` & `ml_tile` drop straight into Mode 3!
            const std::array<uint32_t, 9> dsa_srfs = {
                static_cast<uint32_t>(int32_t(d.bk)),
                static_cast<uint32_t>(int32_t(kb * d.bk)),
                static_cast<uint32_t>(int32_t(q_start)),
                static_cast<uint32_t>(int32_t(cfg.t_q)),
                static_cast<uint32_t>(int32_t(d.t_kv)),
                static_cast<uint32_t>(int32_t(cfg.q_offset)),
                static_cast<uint32_t>(int32_t(d.qpk)),
                static_cast<uint32_t>(cfg.causal ? 1 : 0),
                f32_to_u32(d.scale_log2e),
            };
            emplace_dsa_softmax_tpc_op(
                ops, wm, d.dsa_sm_kva,
                {d.s_t[i & 1u], d.dsa_mask_t, d.p_t[i & 1u], d.mlt_t[i % 3u]},
                dsa_srfs, d.m_tile, d.box_m);
            if (tpc_meta_out) {
                tpc_meta_out->push_back(FlashTpcOpMeta{FlashTpcOpRole::kSoftmax, i, false, false});
            }
            return;
        }
        const bool unm = is_flash_tile_unmasked(cfg, d.t_kv, d.bk, q_start, q_last, full_q, kb);
        if (unm && unmasked_counter) ++(*unmasked_counter);
        const bool sp_on = d.use_sm1p && (i > 0u);
        if (sp_on && single_pass_counter) ++(*single_pass_counter);
        const int32_t sf = d.sm_base_flags | (unm ? kFlagUnmasked : 0) |
                           (sp_on ? kFlagSinglePass : 0);
        const auto& vsc_t = sh ? d.k_sc_t[i & 3u] : d.v_sc_t[i % 3u];
        // Read-only settled prior tile max hint (NEVER ml_acc -> zero RAW/WAR with merge!).
        const auto& hint_t = sp_on ? d.mlt_t[(i - 1u) % 3u] : d.dum;
        emplace_flash_tpc_op(
            ops, wm, d.sm_kva,
            {d.s_t[i & 1u], d.k_sc_t[ksc_slot(i)], vsc_t, d.p_t[i & 1u],
             d.mlt_t[i % 3u], d.q_sc_t, hint_t, d.dum},
            pack_flash_srfs(2, sf, d.scale_log2e, int32_t(d.bk), int32_t(d.qpk),
                            int32_t(q_start), int32_t(kb * d.bk), int32_t(cfg.t_q), int32_t(d.t_kv),
                            int32_t(cfg.q_offset), int32_t(kh), int32_t(cfg.window_size), d.softcap),
            d.m_tile, d.box_m);
        if (tpc_meta_out) {
            tpc_meta_out->push_back(FlashTpcOpMeta{FlashTpcOpRole::kSoftmax, i, false, false});
        }
    };
    auto emit_merge = [&](uint32_t i, bool rst, bool fin, ge::ChainBarrierMode wm) {
        const int32_t mf = d.base_hm |
                           (rst ? kFlagResetAcc : 0) |
                           (fin ? kFlagFinalize : 0) |
                           ((fin && d.fp8_swz_perm) ? kFlagSwz : 0) |
                           ((fin && cfg.write_ml) ? kFlagWriteMl : 0);
        emplace_flash_tpc_op(
            ops, wm, d.flash_kva,
            {d.ot_t[i & 1u], d.mlt_t[i % 3u], d.o_acc_t, d.ml_acc_t,
             fin ? d.o_out_t : d.dum,
             (fin && cfg.write_ml) ? d.ml_out_t : d.dum, d.dum, d.dum},
            pack_flash_srfs(3, mf, 0.0f, 0, int32_t(d.qpk),
                            int32_t(q_start), 0, int32_t(cfg.t_q), int32_t(d.t_kv),
                            int32_t(cfg.q_offset), int32_t(kh), 0),
            d.m_tile, d.box_m);
        if (tpc_meta_out) {
            tpc_meta_out->push_back(FlashTpcOpMeta{
                FlashTpcOpRole::kMerge, i, (i == 0u), (i + 1u == n)});
        }
    };

    static const bool fa_n1_ovl = (std::getenv("BANZ_PF_FA_N1_OVL") && std::getenv("BANZ_PF_FA_N1_OVL")[0] == '1');
    if (n == 1u) {
        if (include_stage_q) {
            emit_flash_stage_q_op(ops, tpc_meta_out, d, cfg, kh, q_start, w_pro);
            emit_stage_k(0u, ge::ChainBarrierMode::kNone);
        } else {
            emit_stage_k(0u, w_pro);
        }
        if (fa_n1_ovl && !sh) {
            emit_qk(0u, ge::ChainBarrierMode::kWaitTpc);
            emit_stage_v(0u, ge::ChainBarrierMode::kWaitTpc);
            emit_sm(0u, ge::ChainBarrierMode::kWaitAll);
        } else {
            if (!sh) emit_stage_v(0u, ge::ChainBarrierMode::kNone);
            emit_qk(0u, ge::ChainBarrierMode::kWaitTpc);
            emit_sm(0u, ge::ChainBarrierMode::kWaitMme);
        }
        emit_pv(0u, ge::ChainBarrierMode::kWaitTpc);
        emit_merge(0u, reset_acc_first, finalize_last, ge::ChainBarrierMode::kWaitMme);
    } else if (n == 2u) {
        if (include_stage_q) {
            emit_flash_stage_q_op(ops, tpc_meta_out, d, cfg, kh, q_start, w_pro);
            emit_stage_k(0u, ge::ChainBarrierMode::kNone);
        } else {
            emit_stage_k(0u, w_pro);
        }
        // Wave 0: QK^T(0) || StageK(1) [+ StageV(0)]
        emit_qk(0u, ge::ChainBarrierMode::kWaitTpc);
        emit_stage_k(1u, ge::ChainBarrierMode::kWaitTpc);
        if (!sh) emit_stage_v(0u, ge::ChainBarrierMode::kNone);
        // Sync: Softmax(0)
        emit_sm(0u, ge::ChainBarrierMode::kWaitAll);
        // Wave 1: QK^T(1) + PV(0) || [StageV(1)]
        emit_qk(1u, ge::ChainBarrierMode::kWaitTpc);
        emit_pv(0u, ge::ChainBarrierMode::kNone);
        if (!sh) emit_stage_v(1u, ge::ChainBarrierMode::kWaitTpc);
        // Sync: Softmax(1) + Merge(0) (disjoint buffers, all 24 TPCs active)
        emit_sm(1u, ge::ChainBarrierMode::kWaitAll);
        emit_merge(0u, reset_acc_first, false, ge::ChainBarrierMode::kNone);
        // Epilogue: PV(1) -> Merge(1)
        emit_pv(1u, ge::ChainBarrierMode::kWaitTpc);
        emit_merge(1u, false, finalize_last, ge::ChainBarrierMode::kWaitMme);
    } else {
        // n >= 3: full steady-state MME(QK^T(i)+PV(i-2)) || TPC(SM(i-1)+K(i+1)+V(i)) overlap!
        if (include_stage_q) {
            emit_flash_stage_q_op(ops, tpc_meta_out, d, cfg, kh, q_start, w_pro);
            emit_stage_k(0u, ge::ChainBarrierMode::kNone);
        } else {
            emit_stage_k(0u, w_pro);
        }
        // Wave 0
        emit_qk(0u, ge::ChainBarrierMode::kWaitTpc);
        emit_stage_k(1u, ge::ChainBarrierMode::kWaitTpc);
        if (!sh) emit_stage_v(0u, ge::ChainBarrierMode::kNone);

        static const int fa_wave_ovl = []() {
            const char* s = std::getenv("BANZ_PF_FA_WAVE_OVL");
            return (s && s[0]) ? std::atoi(s) : 0;
        }();
        static const bool fa_w12_ovl = (std::getenv("BANZ_PF_FA_W12_OVL") && std::getenv("BANZ_PF_FA_W12_OVL")[0] == '1');

        // Sync + Wave 1
        if (!sh) {
            if (fa_wave_ovl >= 3) {
                emit_qk(1u, ge::ChainBarrierMode::kWaitAll);
                emit_sm(0u, ge::ChainBarrierMode::kWaitAll);
                ops.back().flags |= ge::kChainOpSameGroupAsPrev;
                emit_stage_k(2u, ge::ChainBarrierMode::kNone);
                emit_stage_v(1u, ge::ChainBarrierMode::kNone);
            } else if (fa_w12_ovl) {
                emit_qk(1u, ge::ChainBarrierMode::kWaitAll);
                emit_stage_v(1u, ge::ChainBarrierMode::kWaitAll);
                ops.back().flags |= ge::kChainOpSameGroupAsPrev;
                emit_sm(0u, ge::ChainBarrierMode::kWaitTpc);
                emit_stage_k(2u, ge::ChainBarrierMode::kNone);
            } else {
                emit_stage_v(1u, ge::ChainBarrierMode::kWaitAll);
                emit_qk(1u, ge::ChainBarrierMode::kWaitTpc);
                emit_sm(0u, ge::ChainBarrierMode::kWaitTpc);
                emit_stage_k(2u, ge::ChainBarrierMode::kNone);
            }
        } else {
            emit_stage_k(2u, ge::ChainBarrierMode::kWaitAll);
            emit_qk(1u, ge::ChainBarrierMode::kWaitTpc);
            emit_sm(0u, ge::ChainBarrierMode::kWaitTpc);
        }

        // Sync + Wave 2
        if (!sh) {
            if (fa_wave_ovl >= 3) {
                emit_qk(2u, ge::ChainBarrierMode::kWaitAll);
                emit_pv(0u, ge::ChainBarrierMode::kNone);
                emit_sm(1u, ge::ChainBarrierMode::kWaitAll);
                ops.back().flags |= ge::kChainOpSameGroupAsPrev;
                if (n > 3u) emit_stage_k(3u, ge::ChainBarrierMode::kNone);
                emit_stage_v(2u, ge::ChainBarrierMode::kNone);
            } else if (fa_w12_ovl) {
                emit_qk(2u, ge::ChainBarrierMode::kWaitAll);
                emit_pv(0u, ge::ChainBarrierMode::kNone);
                emit_stage_v(2u, ge::ChainBarrierMode::kWaitAll);
                ops.back().flags |= ge::kChainOpSameGroupAsPrev;
                emit_sm(1u, ge::ChainBarrierMode::kWaitTpc);
                if (n > 3u) emit_stage_k(3u, ge::ChainBarrierMode::kNone);
            } else {
                emit_stage_v(2u, ge::ChainBarrierMode::kWaitAll);
                emit_qk(2u, ge::ChainBarrierMode::kWaitTpc);
                emit_pv(0u, ge::ChainBarrierMode::kNone);
                emit_sm(1u, ge::ChainBarrierMode::kWaitTpc);
                if (n > 3u) emit_stage_k(3u, ge::ChainBarrierMode::kNone);
            }
        } else if (n > 3u) {
            emit_stage_k(3u, ge::ChainBarrierMode::kWaitAll);
            emit_qk(2u, ge::ChainBarrierMode::kWaitTpc);
            emit_pv(0u, ge::ChainBarrierMode::kNone);
            emit_sm(1u, ge::ChainBarrierMode::kWaitTpc);
        } else {
            emit_sm(1u, ge::ChainBarrierMode::kWaitAll);
            emit_qk(2u, ge::ChainBarrierMode::kWaitTpc);
            emit_pv(0u, ge::ChainBarrierMode::kNone);
        }
        // Steady state i = 3 .. n - 1
        for (uint32_t i = 3u; i < n; ++i) {
            if (fa_wave_ovl >= 1) {
                emit_qk(i, ge::ChainBarrierMode::kWaitAll);
                emit_pv(i - 2u, ge::ChainBarrierMode::kNone);
                emit_merge(i - 3u, reset_acc_first && (i == 3u), false,
                           ge::ChainBarrierMode::kWaitAll);
                ops.back().flags |= ge::kChainOpSameGroupAsPrev;
                emit_sm(i - 1u, (fa_wave_ovl >= 2) ? ge::ChainBarrierMode::kNone
                                                   : ge::ChainBarrierMode::kWaitTpc);
                if (i + 1u < n) emit_stage_k(i + 1u, ge::ChainBarrierMode::kNone);
                if (!sh)        emit_stage_v(i, ge::ChainBarrierMode::kNone);
            } else {
                emit_merge(i - 3u, reset_acc_first && (i == 3u), false,
                           ge::ChainBarrierMode::kWaitAll);
                emit_qk(i, ge::ChainBarrierMode::kWaitTpc);
                emit_pv(i - 2u, ge::ChainBarrierMode::kNone);
                emit_sm(i - 1u, ge::ChainBarrierMode::kWaitTpc);
                if (i + 1u < n) emit_stage_k(i + 1u, ge::ChainBarrierMode::kNone);
                if (!sh)        emit_stage_v(i, ge::ChainBarrierMode::kNone);
            }
        }

        // Epilogue
        if (fa_wave_ovl >= 1) {
            emit_pv(n - 2u, ge::ChainBarrierMode::kWaitAll);
            emit_merge(n - 3u, reset_acc_first && (n == 3u), false,
                       ge::ChainBarrierMode::kWaitAll);
            ops.back().flags |= ge::kChainOpSameGroupAsPrev;
            emit_sm(n - 1u, (fa_wave_ovl >= 2) ? ge::ChainBarrierMode::kNone
                                               : ge::ChainBarrierMode::kWaitTpc);
        } else {
            emit_merge(n - 3u, reset_acc_first && (n == 3u), false,
                       ge::ChainBarrierMode::kWaitAll);
            emit_pv(n - 2u, ge::ChainBarrierMode::kWaitTpc);
            emit_sm(n - 1u, ge::ChainBarrierMode::kWaitTpc);
        }
        static const bool fa_epi_ovl = (std::getenv("BANZ_PF_FA_EPI_OVL") && std::getenv("BANZ_PF_FA_EPI_OVL")[0] == '1');
        if (fa_wave_ovl >= 3 || fa_epi_ovl) {
            emit_pv(n - 1u, ge::ChainBarrierMode::kWaitAll);
            emit_merge(n - 2u, false, false, ge::ChainBarrierMode::kWaitAll);
            ops.back().flags |= ge::kChainOpSameGroupAsPrev;
            emit_merge(n - 1u, false, finalize_last, ge::ChainBarrierMode::kWaitAll);
        } else {
            emit_merge(n - 2u, false, false, ge::ChainBarrierMode::kWaitAll);
            emit_pv(n - 1u, ge::ChainBarrierMode::kWaitTpc);
            emit_merge(n - 1u, false, finalize_last, ge::ChainBarrierMode::kWaitMme);
        }
    }
}

inline FlashBuildError validate_flash_request(uint64_t flash_kernel_va,
                                              const PrefillFlashConfig& cfg,
                                              const PrefillFlashBuffers& buf,
                                              uint32_t& t_kv_out,
                                              std::string* err_msg) {
    auto fail = [&](FlashBuildError code, const std::string& msg) -> FlashBuildError {
        if (err_msg) *err_msg = msg;
        return code;
    };
    if (flash_kernel_va == 0ULL) {
        return fail(FlashBuildError::kMissingBuffer, "flash_kernel_va is zero");
    }
    if ((cfg.d_head != 256u && cfg.d_head != 512u) || cfg.h_q == 0u || cfg.h_kv == 0u ||
        (cfg.h_q % cfg.h_kv) != 0u || cfg.t_q == 0u) {
        return fail(FlashBuildError::kInvalidConfig, "Invalid PrefillFlashConfig dimensions");
    }
    const float scale_log2e = cfg.softmax_scale * kLog2E;
    if (!(cfg.softmax_scale > 0.0f && std::isfinite(cfg.softmax_scale) &&
          scale_log2e > 0.0f && std::isfinite(scale_log2e))) {
        return fail(FlashBuildError::kInvalidConfig, "softmax_scale must be finite and > 0");
    }
    if (!std::isfinite(cfg.softcap)) {
        return fail(FlashBuildError::kInvalidConfig, "softcap must be finite");
    }
    if (cfg.t_q >= kMaxFlashIndex || cfg.t_kv >= kMaxFlashIndex ||
        cfg.q_offset >= kMaxFlashIndex || cfg.window_size >= kMaxFlashIndex ||
        cfg.h_q >= kMaxFlashIndex || cfg.h_kv >= kMaxFlashIndex) {
        return fail(FlashBuildError::kInvalidConfig,
                    "PrefillFlashConfig index/dimension exceeds kMaxFlashIndex (2^30)");
    }
    const uint64_t q_end = uint64_t(cfg.q_offset) + uint64_t(cfg.t_q);
    if (q_end >= uint64_t(kMaxFlashIndex)) {
        return fail(FlashBuildError::kInvalidConfig, "q_offset + t_q exceeds kMaxFlashIndex (2^30)");
    }
    t_kv_out = (cfg.t_kv > 0u) ? cfg.t_kv : static_cast<uint32_t>(q_end);
    if (t_kv_out == 0u) {
        return fail(FlashBuildError::kInvalidConfig, "t_kv must be >= 1");
    }
    if (buf.q_bf16_va == 0ULL || buf.k_va == 0ULL || buf.out_bf16_va == 0ULL ||
        (!cfg.shared_kv && buf.v_va == 0ULL)) {
        return fail(FlashBuildError::kMissingBuffer, "Missing required Q/K/V/O buffer VA");
    }
    const bool is_int4  = kv_is_int4(cfg.kv_format);
    const bool is_paged = kv_is_paged(cfg.kv_format);
    if (is_int4 && (buf.k_scales_va == 0ULL || (!cfg.shared_kv && buf.v_scales_va == 0ULL))) {
        return fail(FlashBuildError::kMissingBuffer,
                    "INT4 KV requires valid k_scales_va (and v_scales_va if !shared_kv)");
    }
    if (is_paged) {
        if (buf.block_table_va == 0ULL || cfg.block_tokens == 0u ||
            cfg.num_blocks == 0u || cfg.max_blocks == 0u) {
            return fail(FlashBuildError::kInvalidConfig,
                        "Paged KV requires block_table_va, block_tokens, num_blocks, max_blocks");
        }
        if (cfg.block_tokens >= kMaxFlashIndex || cfg.num_blocks >= kMaxFlashIndex ||
            cfg.max_blocks >= kMaxFlashIndex) {
            return fail(FlashBuildError::kInvalidConfig,
                        "Paged KV parameters exceed kMaxFlashIndex (2^30)");
        }
        if (uint64_t(cfg.max_blocks) * uint64_t(cfg.block_tokens) < uint64_t(t_kv_out)) {
            return fail(FlashBuildError::kInvalidConfig,
                        "Paged KV capacity (max_blocks * block_tokens) is less than t_kv");
        }
    }
    const bool has_k_stride = (cfg.k_dim1_stride != 0u || cfg.k_dim2_stride != 0ULL);
    const bool has_v_stride = (!cfg.shared_kv && (cfg.v_dim1_stride != 0u || cfg.v_dim2_stride != 0ULL));
    if (has_k_stride || has_v_stride) {
        if (cfg.kv_format != PrefillKvFormat::kBf16Linear) {
            return fail(FlashBuildError::kInvalidConfig,
                        "KV stride overrides are only supported for kBf16Linear");
        }
        const uint32_t d0 = cfg.d_head;
        const uint32_t d1 = cfg.head_major ? t_kv_out : cfg.h_kv;
        auto check_stride = [&](uint32_t st1, uint64_t st2, const char* tag) -> bool {
            const uint32_t eff_st1 = (st1 != 0u) ? st1 : d0;
            if (eff_st1 < d0) {
                if (err_msg) *err_msg = std::string(tag) + "_dim1_stride must be >= d_head";
                return false;
            }
            if (st2 != 0ULL) {
                const uint64_t min_st2 = uint64_t(eff_st1) * uint64_t(d1);
                if (st2 < min_st2 || (st2 >> 48) != 0ULL) {
                    if (err_msg) *err_msg = std::string(tag) + "_dim2_stride is invalid or out of 48-bit range";
                    return false;
                }
            }
            return true;
        };
        if (has_k_stride && !check_stride(cfg.k_dim1_stride, cfg.k_dim2_stride, "k")) {
            return FlashBuildError::kInvalidConfig;
        }
        if (has_v_stride && !check_stride(cfg.v_dim1_stride, cfg.v_dim2_stride, "v")) {
            return FlashBuildError::kInvalidConfig;
        }
    }
    if (cfg.write_ml && buf.out_ml_fp32_va == 0ULL) {
        return fail(FlashBuildError::kMissingBuffer, "write_ml == true requires out_ml_fp32_va");
    }
    if (cfg.use_dsa_bitmask) {
        if (cfg.use_fp8_mme) {
            return fail(FlashBuildError::kInvalidConfig,
                        "use_dsa_bitmask requires exact BF16 MME (use_fp8_mme == false)");
        }
        if (cfg.window_size != 0u) {
            return fail(FlashBuildError::kInvalidConfig,
                        "use_dsa_bitmask does not support sliding window_size > 0");
        }
        if (cfg.softcap > 0.0f) {
            return fail(FlashBuildError::kInvalidConfig,
                        "use_dsa_bitmask does not support softcap > 0");
        }
        if (cfg.bk_tokens > kMaxDsaSoftmaxTileKeys) {
            return fail(FlashBuildError::kInvalidConfig,
                        "use_dsa_bitmask supports at most 8192 keys per tile");
        }
        if (cfg.dsa_softmax_kernel_va == 0ULL) {
            return fail(FlashBuildError::kMissingBuffer,
                        "use_dsa_bitmask requires valid dsa_softmax_kernel_va");
        }
        if (buf.dsa_mask_u32_va == 0ULL) {
            return fail(FlashBuildError::kMissingBuffer,
                        "use_dsa_bitmask requires valid dsa_mask_u32_va");
        }
        const uint32_t min_words = static_cast<uint32_t>((uint64_t(t_kv_out) + 31ULL) >> 5u);
        if (buf.dsa_mask_stride_u32 == 0u || buf.dsa_mask_stride_u32 >= kMaxFlashIndex ||
            buf.dsa_mask_stride_u32 < min_words) {
            return fail(FlashBuildError::kInvalidConfig,
                        "use_dsa_bitmask requires dsa_mask_stride_u32 >= ceil(t_kv / 32)");
        }
        if (buf.dsa_qt_tile_masks != nullptr) {
            if (buf.dsa_qt_tile_mask_words == 0u || buf.dsa_qt_tile_mask_rows == 0u) {
                return fail(FlashBuildError::kInvalidConfig,
                            "dsa_qt_tile_masks requires nonzero dsa_qt_tile_mask_words and dsa_qt_tile_mask_rows");
            }
            if (cfg.bq_tokens == 0u || cfg.bk_tokens == 0u) {
                return fail(FlashBuildError::kInvalidConfig,
                            "dsa_qt_tile_masks requires explicit nonzero bq_tokens and bk_tokens");
            }
        }
    } else if (buf.dsa_qt_tile_masks != nullptr) {
        return fail(FlashBuildError::kInvalidConfig,
                    "dsa_qt_tile_masks requires use_dsa_bitmask == true");
    }
    return FlashBuildError::kNone;
}

template <typename HasShapePairFn>
inline bool auto_pick_tile_with_probe(const PrefillFlashConfig& cfg,
                                      uint64_t sram_base,
                                      uint64_t sram_budget,
                                      HasShapePairFn&& has_pair_fn,
                                      uint32_t& out_bq,
                                      uint32_t& out_bk) noexcept {
    if (cfg.h_kv == 0u || (cfg.h_q % cfg.h_kv) != 0u || cfg.t_q == 0u) return false;
    if (!std::isfinite(cfg.softcap)) return false;
    if (cfg.use_dsa_bitmask && (cfg.use_fp8_mme || cfg.window_size != 0u || cfg.softcap > 0.0f)) return false;
    if (cfg.t_q >= kMaxFlashIndex || cfg.t_kv >= kMaxFlashIndex ||
        cfg.q_offset >= kMaxFlashIndex || cfg.window_size >= kMaxFlashIndex ||
        cfg.h_q >= kMaxFlashIndex || cfg.h_kv >= kMaxFlashIndex) {
        return false;
    }
    const uint64_t q_end = uint64_t(cfg.q_offset) + uint64_t(cfg.t_q);
    if (q_end >= uint64_t(kMaxFlashIndex)) return false;
    const uint32_t qpk = cfg.h_q / cfg.h_kv;
    const uint32_t t_kv = (cfg.t_kv > 0u) ? cfg.t_kv : static_cast<uint32_t>(q_end);
    if (t_kv == 0u) return false;
    const ge::MmeDType dt = cfg.use_fp8_mme ? ge::MmeDType::FP8_143 : ge::MmeDType::BF16;
    const uint32_t bk_min = cfg.use_fp8_mme ? 256u : 128u;

    static constexpr std::array<uint32_t, 5> kMs  = {128u, 256u, 512u, 1024u, 2048u};
    static constexpr std::array<uint32_t, 6> kBks = {128u, 256u, 512u, 1024u, 2048u, 4096u};

    double best_fit_score = std::numeric_limits<double>::infinity();
    uint32_t best_fit_bq = 0u, best_fit_bk = 0u;
    double best_any_score = std::numeric_limits<double>::infinity();
    uint32_t best_any_bq = 0u, best_any_bk = 0u;
    // Soft single-plan SCAL hbm_shared tile budget (~1088 tiles ~= 123 MiB ECB image).
    constexpr uint32_t kSoftSinglePlanTileCap = 1088u;

    for (uint32_t m : kMs) {
        if ((m % qpk) != 0u) continue;
        const uint32_t bq = m / qpk;
        for (uint32_t bk : kBks) {
            if (bk < bk_min) continue;
            if (!FlashSramPlan::compute(sram_base, sram_budget, cfg.d_head, m, bk,
                                        cfg.shared_kv, cfg.use_fp8_mme).valid) {
                continue;
            }
            uint32_t act = 0u, unm = 0u, tot = 0u;
            count_active_tiles(cfg.t_q, t_kv, cfg.q_offset, cfg.window_size, cfg.causal,
                               bq, bk, act, unm, tot);
            if (cfg.use_dsa_bitmask) unm = 0u;
            if (act == 0u) continue;

            const uint32_t n_bq = (cfg.t_q + bq - 1u) / bq;
            const uint32_t diag = act - unm;
            // Calibrated live Card 5 Gaudi 2 cost model (microseconds, normalized):
            //   BF16 softmax_unm: 30.3 (512), 53.3 (1024), 70.0 (2048+) G elem/s
            //   FP8  softmax_unm: 15.9 (512), 22.6 (1024), 26.2 (2048+) G elem/s
            //   stage_kv: 320 GB/s BF16, 64 GB/s FP8; merge_acc_f32: 369 GB/s SRAM rw.
            const double sm_rate = cfg.use_fp8_mme
                                       ? ((bk >= 2048u) ? 2.62e4 : ((bk >= 1024u) ? 2.26e4 : 1.59e4))
                                       : ((bk >= 2048u) ? 7.00e4 : ((bk >= 1024u) ? 5.33e4 : 3.03e4));
            const double elems_unm = double(unm) * double(m) * double(bk);
            const double elems_diag = double(diag) * double(m) * double(bk) * 0.65;
            const double kv_bytes = double(act) * double(bk) * double(cfg.d_head) *
                                    (cfg.shared_kv ? 1.0 : 2.0) * 2.0;
            const double kv_rate = cfg.use_fp8_mme ? 6.4e4 : 3.2e5;
            const double merge_us = double(act) * (double(m) * double(cfg.d_head) * 12.0 / 3.6e5);
            const double m_eff = (m >= 512u) ? 1.0 : ((m >= 256u) ? 1.08 : 1.25);
            const double score =
                m_eff * (elems_unm + elems_diag) / sm_rate +
                merge_us +
                double(act) * 2.0 +
                kv_bytes / kv_rate +
                double(n_bq) * 3.0;
            const bool fits_cap = (uint64_t(act) * uint64_t(cfg.h_kv) <= uint64_t(kSoftSinglePlanTileCap));
            // Skip expensive by-value MME cache lookup when candidate cannot beat current bests!
            if (score >= best_any_score && (!fits_cap || score >= best_fit_score)) continue;
            if (!has_pair_fn(m, cfg.d_head, bk, dt)) continue;

            if (score < best_any_score) {
                best_any_score = score;
                best_any_bq = bq;
                best_any_bk = bk;
            }
            if (fits_cap && score < best_fit_score) {
                best_fit_score = score;
                best_fit_bq = bq;
                best_fit_bk = bk;
            }
        }
    }
    if (best_fit_bq > 0u) {
        out_bq = best_fit_bq;
        out_bk = best_fit_bk;
        return true;
    }
    if (best_any_bq == 0u || best_any_bk == 0u) return false;
    out_bq = best_any_bq;
    out_bk = best_any_bk;
    return true;
}

inline FlashBuildError classify_prepare_chain_error(const std::string& msg) noexcept {
    if (msg.find("scal_allocate_buffer") != std::string::npos ||
        msg.find("scal_allocate_aligned_buffer") != std::string::npos) {
        return FlashBuildError::kDescriptorAllocFailed;
    }
    return FlashBuildError::kPrepareChainFailed;
}

inline bool validate_index_bounds(const PrefillFlashConfig& cfg,
                                  uint32_t& t_kv_out,
                                  std::string* err_msg) {
    if (cfg.t_q >= kMaxFlashIndex || cfg.t_kv >= kMaxFlashIndex ||
        cfg.q_offset >= kMaxFlashIndex || cfg.window_size >= kMaxFlashIndex ||
        cfg.h_q >= kMaxFlashIndex || cfg.h_kv >= kMaxFlashIndex) {
        if (err_msg) *err_msg = "PrefillFlashConfig index/dimension exceeds kMaxFlashIndex (2^30)";
        return false;
    }
    const uint64_t q_end = uint64_t(cfg.q_offset) + uint64_t(cfg.t_q);
    if (q_end >= uint64_t(kMaxFlashIndex)) {
        if (err_msg) *err_msg = "q_offset + t_q exceeds kMaxFlashIndex (2^30)";
        return false;
    }
    t_kv_out = (cfg.t_kv > 0u) ? cfg.t_kv : static_cast<uint32_t>(q_end);
    if (t_kv_out == 0u) {
        if (err_msg) *err_msg = "t_kv must be >= 1";
        return false;
    }
    return true;
}

// Wave 7 (internal Vet W6 R2 [P2]): Extract sparse KV-tile lookup & Q-tile segment emission
// helpers so `build_prefill_flash_plan` stays flat (max nesting <= 2).
inline uint32_t collect_sparse_kv_tiles(const uint64_t* qt_tile_masks,
                                        uint32_t mask_words,
                                        uint32_t qb,
                                        uint32_t bk_lo,
                                        uint32_t bk_hi,
                                        std::vector<uint32_t>& out_kbs) {
    out_kbs.clear();
    const uint64_t* qrow = qt_tile_masks + size_t(qb) * size_t(mask_words);
    for (uint32_t kb = bk_lo; kb < bk_hi; ++kb) {
        if (((qrow[kb >> 6u] >> (kb & 63u)) & 1ULL) != 0ULL) {
            out_kbs.push_back(kb);
        }
    }
    return static_cast<uint32_t>(out_kbs.size());
}

template <class FlushFn>
inline bool emit_flash_qtile_segments(const FlashResolvedDescriptors& desc,
                                      const PrefillFlashConfig& cfg,
                                      const ge::MmeDescriptorTemplate& qk_tmpl,
                                      const ge::MmeDescriptorTemplate& pv_tmpl,
                                      uint32_t kh,
                                      uint32_t q_start,
                                      uint32_t q_last,
                                      bool full_q,
                                      uint32_t bk_lo,
                                      const uint32_t* sparse_kbs,
                                      uint32_t n_act,
                                      uint32_t seg_cap,
                                      std::vector<ge::ChainOpSpec>& cur_ops,
                                      uint32_t& cur_seg_tiles,
                                      OwnedFlashPlan& out,
                                      FlushFn&& flush_seg) {
    if (n_act == 0u) {
        // Zero-valid-keys edge case: emit single empty tile finalizing 0.0f to O_out.
        if (cur_seg_tiles + 1u > seg_cap && !flush_seg()) return false;
        const ge::ChainBarrierMode w0 = cur_ops.empty() ? ge::ChainBarrierMode::kNone
                                                        : ge::ChainBarrierMode::kWaitTpc;
        emit_flash_empty_tile_ops(cur_ops, nullptr, desc, cfg, kh, q_start, w0);
        cur_seg_tiles += 1u;
        return true;
    }

    // Flush before starting a new Q-tile if it would overflow segment cap (when it fits alone).
    if (cur_seg_tiles > 0u && n_act <= seg_cap && (cur_seg_tiles + n_act) > seg_cap) {
        if (!flush_seg()) return false;
    }

    for (uint32_t sub_off = 0u; sub_off < n_act; ) {
        if (cur_seg_tiles >= seg_cap && !flush_seg()) return false;
        const uint32_t n = std::min(n_act - sub_off, seg_cap - cur_seg_tiles);
        const bool is_first_sub = (sub_off == 0u);
        const bool is_last_sub  = (sub_off + n == n_act);
        const ge::ChainBarrierMode w_pro = cur_ops.empty() ? ge::ChainBarrierMode::kNone
                                                           : ge::ChainBarrierMode::kWaitTpc;

        emit_flash_kv_loop_ops(
            cur_ops, nullptr, desc, cfg, &qk_tmpl, &pv_tmpl,
            kh, q_start, q_last, full_q,
            sparse_kbs ? 0u : (bk_lo + sub_off), n,
            /*include_stage_q=*/is_first_sub,
            /*reset_acc_first=*/is_first_sub,
            /*finalize_last=*/is_last_sub,
            w_pro, &out.unmasked_tiles, &out.single_pass_tiles,
            sparse_kbs ? (sparse_kbs + sub_off) : nullptr);

        out.active_tiles += n;
        cur_seg_tiles    += n;
        sub_off          += n;
    }
    return true;
}

} // namespace detail

// Conservative upper-bound PreparedChain TPC static ECB tile cap targeting `max_chain_bytes`
// (0 = preserve `max_tiles_per_chain` verbatim, or 4096 when both are 0). Includes StaticDescV2
// header and >= 8% margin over `DirectScalCard::prepare_chain()` per-TPC QMAN stream encoding so
// each contiguous `hbm_shared` allocation stays under `max_chain_bytes` (e.g. <= 2 MiB instead of
// 6.35 MiB DSA / 9.00 MiB unabsorbed at 128 tiles/chain).
inline constexpr uint64_t estimate_flash_chain_tpc_bytes(bool shared_kv,
                                                         bool use_dsa_bitmask,
                                                         uint32_t tiles_in_seg,
                                                         uint32_t num_tpc = 24u) noexcept {
    const uint64_t tpc = (num_tpc > 0u) ? uint64_t(num_tpc) : 24ULL;
    const uint64_t op8_24 = 22016ULL; // 21.5 KiB @ 24 TPC (actual ~19.2 KiB incl. waits + chunk pad)
    const uint64_t op4_24 = 14848ULL; // 14.5 KiB @ 24 TPC for 4-tensor dsa_softmax (actual ~13.1 KiB)
    const uint64_t per_tile_24 = (shared_kv ? op8_24 : (2ULL * op8_24)) +
                                 (use_dsa_bitmask ? op4_24 : op8_24) +
                                 op8_24;
    const uint64_t fixed_24 = 32768ULL; // StageQ + dynamic/static ECB headers + SOB reset tail
    const uint64_t raw_24 = fixed_24 + uint64_t(tiles_in_seg) * per_tile_24;
    return (raw_24 * tpc + 23ULL) / 24ULL;
}

inline constexpr uint32_t estimate_max_tiles_for_chain_bytes(bool shared_kv,
                                                             bool use_dsa_bitmask,
                                                             uint32_t max_chain_bytes,
                                                             uint32_t max_tiles_per_chain,
                                                             uint32_t num_tpc = 24u) noexcept {
    const uint32_t base_cap = (max_tiles_per_chain > 0u) ? max_tiles_per_chain : 4096u;
    if (max_chain_bytes == 0u) return base_cap;
    const uint64_t tpc = (num_tpc > 0u) ? uint64_t(num_tpc) : 24ULL;
    const uint64_t fixed = (32768ULL * tpc + 23ULL) / 24ULL;
    const uint64_t per_tile_0 = estimate_flash_chain_tpc_bytes(shared_kv, use_dsa_bitmask, 0u, num_tpc);
    const uint64_t per_tile_1 = estimate_flash_chain_tpc_bytes(shared_kv, use_dsa_bitmask, 1u, num_tpc);
    const uint64_t per_tile = (per_tile_1 > per_tile_0) ? (per_tile_1 - per_tile_0) : 1ULL;
    if (uint64_t(max_chain_bytes) <= fixed + per_tile) return 1u;
    const uint64_t fit = (uint64_t(max_chain_bytes) - fixed) / per_tile;
    const uint32_t clamped = (fit >= uint64_t(base_cap)) ? base_cap : static_cast<uint32_t>(std::max<uint64_t>(1ULL, fit));
    return clamped;
}

// Select optimal cached `(bq_tokens, bk_tokens)` pair fitting `sram_budget`.
inline bool auto_pick_tile(const ge::MmeDescriptorCache& mme_cache,
                           const PrefillFlashConfig& cfg,
                           uint64_t sram_base,
                           uint64_t sram_budget,
                           uint32_t& out_bq,
                           uint32_t& out_bk) noexcept {
    auto probe = [&](uint32_t m, uint32_t d_head, uint32_t bk, ge::MmeDType dt) noexcept -> bool {
        const ge::MmeShapeKey qk{m, d_head, bk, dt, 0u, 1u, ge::MmeDType::FP32, 1u};
        const ge::MmeShapeKey pv{m, bk, d_head, dt, 0u, 0u, ge::MmeDType::FP32, 1u};
        return mme_cache.lookup(qk).has_value() && mme_cache.lookup(pv).has_value();
    };
    return detail::auto_pick_tile_with_probe(cfg, sram_base, sram_budget, probe, out_bq, out_bk);
}

// Build complete standalone cached tiled causal MME FlashAttention prefill plan in SRAM.
namespace detail {
inline bool build_prefill_flash_plan_once(ge::DirectScalCard& card,
                                          const ge::MmeDescriptorCache& mme_cache,
                                          uint64_t flash_kernel_va,
                                          const PrefillFlashConfig& cfg,
                                          const PrefillFlashBuffers& buf,
                                          uint64_t sram_base,
                                          uint64_t sram_budget,
                                          OwnedFlashPlan& out,
                                          std::string* err_msg) {
    if (out.owner_card_ != nullptr && out.owner_card_ != &card) {
        out.free(*out.owner_card_);
    } else {
        out.free(card);
    }
    auto fail = [&](FlashBuildError code, const std::string& msg) -> bool {
        out.last_error = code;
        if (err_msg) *err_msg = msg;
        return false;
    };
    uint32_t t_kv = 0u;
    {
        std::string verr;
        const FlashBuildError vc = detail::validate_flash_request(flash_kernel_va, cfg, buf, t_kv, &verr);
        if (vc != FlashBuildError::kNone) return fail(vc, verr);
    }

    const uint32_t qpk = cfg.h_q / cfg.h_kv;
    uint32_t bq = cfg.bq_tokens;
    uint32_t bk = cfg.bk_tokens;
    if (bq == 0u || bk == 0u) {
        if (buf.dsa_qt_tile_masks != nullptr) {
            return fail(FlashBuildError::kInvalidConfig,
                        "dsa_qt_tile_masks cannot be paired with auto-picked bq_tokens/bk_tokens");
        }
        if (!auto_pick_tile(mme_cache, cfg, sram_base, sram_budget, bq, bk)) {
            return fail(FlashBuildError::kMissingMmeTemplate,
                        "No cached MME prefill flash tile found for D=" + std::to_string(cfg.d_head) +
                        " qpk=" + std::to_string(qpk) +
                        (cfg.use_fp8_mme ? " FP8_143" : " BF16") +
                        " within SRAM budget " + std::to_string(sram_budget));
        }
    }
    const uint32_t align_mask = cfg.use_fp8_mme ? 255u : 127u;
    if ((bk & align_mask) != 0u || bk == 0u) {
        return fail(FlashBuildError::kInvalidConfig,
                    cfg.use_fp8_mme ? "bk_tokens must be a positive multiple of 256 for FP8"
                                    : "bk_tokens must be a positive multiple of 128 for BF16");
    }
    if (bq >= kMaxFlashIndex || bk >= kMaxFlashIndex ||
        uint64_t(bq) * uint64_t(qpk) >= uint64_t(kMaxFlashIndex) ||
        uint64_t(t_kv) + uint64_t(bk) >= (1ULL << 31)) {
        return fail(FlashBuildError::kInvalidConfig,
                    "Tile dimensions exceed kMaxFlashIndex (2^30) safe range");
    }
    const uint32_t m_tile = bq * qpk;
    if (m_tile < 24u || bk < 24u) {
        return fail(FlashBuildError::kInvalidConfig,
                    "m_tile and bk_tokens must be >= 24 for 24-TPC overlap");
    }
    if (cfg.use_dsa_bitmask) {
        if ((bk & 127u) != 0u) {
            return fail(FlashBuildError::kInvalidConfig,
                        "use_dsa_bitmask requires bk_tokens multiple of 128");
        }
        const uint32_t req_stride = required_dsa_mask_stride_u32(
            cfg.t_q, t_kv, cfg.q_offset, cfg.causal, bk);
        if (buf.dsa_mask_stride_u32 < req_stride) {
            return fail(FlashBuildError::kInvalidConfig,
                        "dsa_mask_stride_u32 (" + std::to_string(buf.dsa_mask_stride_u32) +
                        ") < required tile-padded words (" + std::to_string(req_stride) +
                        ") for bk=" + std::to_string(bk));
        }
    }

    const FlashSramPlan sp = FlashSramPlan::compute(
        sram_base, sram_budget, cfg.d_head, m_tile, bk, cfg.shared_kv, cfg.use_fp8_mme);
    if (!sp.valid) {
        return fail(FlashBuildError::kSramExceeded,
                    "SRAM budget exceeded: need " + std::to_string(sp.used_bytes) +
                    " B, budget " + std::to_string(sram_budget) + " B");
    }

    const ge::MmeDType mme_dt = cfg.use_fp8_mme ? ge::MmeDType::FP8_143 : ge::MmeDType::BF16;
    const ge::MmeShapeKey qk_key{m_tile, cfg.d_head, bk, mme_dt, 0u, 1u, ge::MmeDType::FP32, 1u};
    const ge::MmeShapeKey pv_key{m_tile, bk, cfg.d_head, mme_dt, 0u, 0u, ge::MmeDType::FP32, 1u};
    auto qk_opt = mme_cache.lookup(qk_key);
    auto pv_opt = mme_cache.lookup(pv_key);
    if (!qk_opt.has_value() || !pv_opt.has_value()) {
        return fail(FlashBuildError::kMissingMmeTemplate,
                    "Missing MME template for M=" + std::to_string(m_tile) +
                    " D=" + std::to_string(cfg.d_head) +
                    " BK=" + std::to_string(bk) +
                    (cfg.use_fp8_mme ? " FP8_143->FP32" : " BF16->FP32"));
    }
    const ge::MmeDescriptorTemplate qk_tmpl = std::move(*qk_opt);
    const ge::MmeDescriptorTemplate pv_tmpl = std::move(*pv_opt);

    out.sram            = sp;
    out.bq_tokens       = bq;
    out.bk_tokens       = bk;
    out.m_tile          = m_tile;
    out.sync_every_segs = (cfg.sync_every_n_segs > 0u) ? cfg.sync_every_n_segs : 16u;
    out.owner_card_     = &card;

    const auto desc = detail::FlashResolvedDescriptors::build(
        cfg, buf, flash_kernel_va, sp, bq, bk, t_kv);

    ge::ChainBuildOptions copts{};
    copts.in_chain_sob_reset    = true;
    copts.use_tpc_auto_signal   = true;
    copts.enable_shadow_preload = true;
    copts.omit_mme_qman_delay   = true;
    copts.initial_cold_icache   = true;

    const uint32_t n_bq = (cfg.t_q + bq - 1u) / bq;
    const uint32_t n_bk = (t_kv + bk - 1u) / bk;
    const uint32_t kh_begin = cfg.kv_head_begin;
    const uint32_t kh_end   = (cfg.kv_head_end > 0u) ? cfg.kv_head_end : cfg.h_kv;
    const uint32_t qb_begin = cfg.q_tile_begin;
    const uint32_t qb_end   = (cfg.q_tile_end > 0u) ? cfg.q_tile_end : n_bq;
    if (kh_begin >= kh_end || kh_end > cfg.h_kv || qb_begin >= qb_end || qb_end > n_bq) {
        return fail(FlashBuildError::kInvalidConfig,
                    "kv_head_begin/end or q_tile_begin/end slice bounds out of range");
    }
    const bool use_qt_skip = cfg.use_dsa_bitmask && (buf.dsa_qt_tile_masks != nullptr);
    if (use_qt_skip) {
        const uint32_t need_words = (n_bk + 63u) >> 6u;
        if (buf.dsa_qt_tile_mask_rows < n_bq || buf.dsa_qt_tile_mask_words < need_words) {
            return fail(FlashBuildError::kInvalidConfig,
                        "dsa_qt_tile_masks dims smaller than required (n_bq, ceil(n_bk/64))");
        }
    }
    const uint32_t eff_tpc = (card.tpc_completions() > 0u) ? card.tpc_completions() : 24u;
    const uint32_t seg_cap = estimate_max_tiles_for_chain_bytes(
        cfg.shared_kv, cfg.use_dsa_bitmask, cfg.max_chain_bytes, cfg.max_tiles_per_chain, eff_tpc);
    uint32_t est_act = 0u, est_unm = 0u, est_tot = 0u;
    detail::count_active_tiles(cfg.t_q, t_kv, cfg.q_offset, cfg.window_size, cfg.causal,
                               bq, bk, est_act, est_unm, est_tot);
    const uint32_t slice_kh = kh_end - kh_begin;
    const uint32_t reserve_tiles = std::max(1u, std::min(seg_cap, est_act * slice_kh));

    uint64_t lb_tpc = 0ULL, lb_mme = 0ULL;
    std::vector<ge::ChainOpSpec> cur_ops;
    cur_ops.reserve(static_cast<size_t>(reserve_tiles) * (cfg.shared_kv ? 5u : 6u) + 8u);
    uint32_t cur_seg_tiles = 0u;

    auto flush_seg = [&]() -> bool {
        if (cur_ops.empty()) return true;
        ge::PreparedChain ch{};
        std::string perr;
        if (!card.prepare_chain(cur_ops, ch, copts, &perr)) {
            const FlashBuildError code = detail::classify_prepare_chain_error(perr);
            out.free(card);
            out.last_error = code;
            if (err_msg) *err_msg = std::move(perr);
            return false;
        }
        if (!detail::append_seg_pkt(card, out.seg_pkts, ch, cfg.use_two_grp_barrier,
                                    lb_tpc, lb_mme, out.outer_barriers)) {
            card.free_prepared_chain(ch);
            out.free(card);
            out.last_error = FlashBuildError::kPrepareChainFailed;
            if (err_msg) *err_msg = "CommandStreamBuilder overflow building FlashAttn CCB packet";
            return false;
        }
        out.inner_barriers  += ch.barrier_count;
        out.tpc_ops         += ch.tpc_op_count;
        out.mme_ops         += ch.mme_op_count;
        out.chain_hbm_bytes += uint64_t(ch.tpc_image_bytes) + ch.mme_image_bytes;
        out.chains.push_back(std::move(ch));
        cur_ops.clear();
        cur_seg_tiles = 0u;
        return true;
    };

    std::vector<uint32_t> sparse_kbs;
    if (use_qt_skip) sparse_kbs.reserve(n_bk);
    for (uint32_t kh = kh_begin; kh < kh_end; ++kh) {
        for (uint32_t qb = qb_begin; qb < qb_end; ++qb) {
            const uint32_t q_start = qb * bq;
            const uint32_t q_last  = std::min(q_start + bq, cfg.t_q) - 1u;
            const bool full_q = (q_start + bq <= cfg.t_q);

            const uint32_t k_max_excl = cfg.causal ? std::min(t_kv, cfg.q_offset + q_last + 1u) : t_kv;
            const uint32_t k_min_incl =
                (cfg.window_size > 0u && (cfg.q_offset + q_start + 1u) > cfg.window_size)
                    ? (cfg.q_offset + q_start + 1u - cfg.window_size)
                    : 0u;
            const uint32_t bk_lo = (k_min_incl < k_max_excl) ? (k_min_incl / bk) : 0u;
            const uint32_t bk_hi = (k_min_incl < k_max_excl) ? ((k_max_excl + bk - 1u) / bk) : 0u;
            const uint32_t n_causal = bk_hi - bk_lo;
            const uint32_t n_act = (use_qt_skip && n_causal > 0u)
                ? detail::collect_sparse_kv_tiles(
                      buf.dsa_qt_tile_masks, buf.dsa_qt_tile_mask_words, qb, bk_lo, bk_hi, sparse_kbs)
                : n_causal;
            out.dsa_empty_skipped_tiles += (n_causal - n_act);
            out.skipped_tiles += (n_bk - n_act);

            if (!detail::emit_flash_qtile_segments(
                    desc, cfg, qk_tmpl, pv_tmpl, kh, q_start, q_last, full_q,
                    bk_lo, use_qt_skip ? sparse_kbs.data() : nullptr, n_act,
                    seg_cap, cur_ops, cur_seg_tiles, out, flush_seg)) {
                return false;
            }
        }
    }

    if (!flush_seg()) return false;
    return out.valid();
}
} // namespace detail

// Build a tiled MME FlashAttention prefill plan. When optional `reclaim_cb` is supplied and a
// `PreparedChain` fails with `FlashBuildError::kDescriptorAllocFailed`, partial chains in `out`
// are already released before invoking `reclaim_cb()` (allowing incremental LRU eviction followed
// by a full rank-local SCAL pool defragment/coalesce pass) and retrying up to 32 times.
inline bool build_prefill_flash_plan(ge::DirectScalCard& card,
                                     const ge::MmeDescriptorCache& mme_cache,
                                     uint64_t flash_kernel_va,
                                     const PrefillFlashConfig& cfg,
                                     const PrefillFlashBuffers& buf,
                                     uint64_t sram_base,
                                     uint64_t sram_budget,
                                     OwnedFlashPlan& out,
                                     std::string* err_msg = nullptr,
                                     const std::function<bool()>& reclaim_cb = {}) {
    for (uint32_t attempt = 0u; ; ++attempt) {
        if (err_msg) err_msg->clear();
        if (detail::build_prefill_flash_plan_once(card, mme_cache, flash_kernel_va, cfg, buf,
                                                  sram_base, sram_budget, out, err_msg)) {
            return true;
        }
        if (out.last_error != FlashBuildError::kDescriptorAllocFailed ||
            !reclaim_cb || attempt >= 32u) {
            return false;
        }
        out.free(card);
        if (!reclaim_cb()) return false;
    }
}

// ============================================================================
// [Fable Wave 2 #14] Resident Reusable FlashAttention Template Cache & Replay
// ============================================================================
// Pre-builds a tiny canonical set of resident `PreparedChain`s (`StageQ`, `EmptyTile`,
// and K-loop radix lengths from `{64, 32, 16, 8, 4, 3, 2, 1}` <= `max_template_tiles`)
// keyed ONLY by structural tile geometry and MME descriptor hashes `(d_head, h_q, h_kv,
// bq, bk, shared_kv, use_fp8_mme, use_sm1p, kernel_vas, sram_base, qk_desc_hash,
// pv_desc_hash, use_two_grp_barrier, num_tpc)`.
//
// Independent of layer `qs`, HBM Q/K/V/O/scale/block_table VAs, `kv_format`, `t_q`,
// `t_kv`, `q_offset`, `window_size`, `softmax_scale`, `head_major`, `write_ml`,
// `causal`, `kh`, `qb`, and `sub_lo`!
//   - MME descriptors (`ch.mme_exec_dev_va`) touch ONLY fixed SRAM addresses -> 100%
//     invariant, NEVER patched or re-uploaded!
//   - TPC Static ECB images (`ch.tpc_exec_dev_va`) are structurally verified once at
//     template build time (fail-closed on any unexpected opcode/offset/sentinel dword),
//     patched monotonically engine-major in a 4 KiB-aligned page-pinned host shadow
//     buffer (skipping unchanged HBM tensors across Q-tiles & heads), and uploaded over
//     independent `pdma_tx` double-buffered in parallel with `compute0` execution!

struct ResidentReplayStats {
    uint64_t template_builds        = 0ULL;
    uint64_t template_hits          = 0ULL;
    uint64_t template_evictions     = 0ULL;
    uint64_t ping_pong_allocs       = 0ULL;
    uint64_t single_slot_fallbacks  = 0ULL;
    uint64_t map_host_fallbacks     = 0ULL;
    uint64_t segments_replayed      = 0ULL;
    uint64_t empty_tiles_replayed   = 0ULL;
    uint64_t active_tiles_replayed  = 0ULL;
    uint64_t skipped_tiles          = 0ULL;
    uint64_t unmasked_tiles         = 0ULL;
    uint64_t single_pass_tiles      = 0ULL;
    uint64_t pdma_uploads           = 0ULL;
    uint64_t pdma_skipped_clean     = 0ULL;
    uint64_t pdma_bytes_uploaded    = 0ULL;
    uint64_t tensor_patches_applied = 0ULL;
    uint64_t tensor_patches_skipped = 0ULL;
    uint64_t srf_patches_applied    = 0ULL;
    double   patch_cpu_us           = 0.0;
    double   pdma_us                = 0.0;
    double   submit_us              = 0.0;
    uint64_t resident_hbm_bytes     = 0ULL;
    FlashBuildError last_error      = FlashBuildError::kNone;
};

namespace detail {

inline constexpr uint32_t kFlashTpcNumTensors   = 8u;
inline constexpr uint32_t kFlashTpcNumSrfs      = 13u;
inline constexpr uint32_t kFlashMaxResidentTile = 64u;
inline constexpr uint32_t kFlashHostPageAlign   = 4096u;
static_assert(offsetof(ge::BlockTpcNonTensorDesc, srf) == 15u * sizeof(uint32_t),
              "BlockTpcNonTensorDesc::srf must begin at dword 15");
static_assert(sizeof(ge::BlockTpcTensor) == 20u * sizeof(uint32_t),
              "BlockTpcTensor must be 20 dwords (80 bytes)");

// Exact canonical greedy radix decomposition of `n_act >= 1` K-tiles into chunks <= `max_chunk`.
inline void decompose_flash_tile_count(uint32_t n_act,
                                       uint32_t max_chunk,
                                       std::vector<uint32_t>& out_parts) {
    out_parts.clear();
    if (n_act == 0u) return;
    static constexpr std::array<uint32_t, 8> kRadix = {64u, 32u, 16u, 8u, 4u, 3u, 2u, 1u};
    const uint32_t cap = std::max(1u, std::min(max_chunk, kFlashMaxResidentTile));
    uint32_t rem = n_act;
    while (rem > 0u) {
        uint32_t chosen = 1u;
        for (uint32_t r : kRadix) {
            if (r <= cap && r <= rem) {
                chosen = r;
                break;
            }
        }
        out_parts.push_back(chosen);
        rem -= chosen;
    }
}

// Byte offsets of the 3 QMAN packet payloads storing one `BlockTpcTensor` (20 dwords).
struct TpcTensorPatchLoc {
    uint32_t dw0_off  = 0u; // `WREG_32(tbase)` value word (tw[0])
    uint32_t bulk_off = 0u; // `WREG_BULK(tbase + 4, 9)` payload start (tw[1..18], 72 B)
    uint32_t dw19_off = 0u; // `WREG_32(tbase + 76)` value word (tw[19])
};

// Which runtime-varying tensor slot inside `FlashResolvedDescriptors` maps to a patchable tensor.
enum class FlashTensorBinding : uint8_t {
    kQIn   = 0u,
    kKSrc  = 1u,
    kKI4Sc = 2u,
    kVSrc  = 3u,
    kVI4Sc = 4u,
    kBt    = 5u,
    kOOut  = 6u, // Patched to `o_out_t` when finalizing, else `dum`
    kMlOut = 7u, // Patched to `ml_out_t` when finalizing && write_ml, else `dum`
    kCount = 8u,
};

struct EngineTensorPatch {
    FlashTensorBinding binding = FlashTensorBinding::kQIn;
    TpcTensorPatchLoc  loc{};
};

struct EngineSrfPatch {
    uint32_t op_idx   = 0u; // Index into `TpcChainPatchTable::op_meta`
    uint32_t srf0_off = 0u; // Byte offset in `tpc_img` of contiguous `srf[0..12]` (52 B)
};

// Engine-major cache-friendly patch table scanned once from `tpc_img` at template build time.
struct TpcChainPatchTable {
    uint32_t                    num_tpc   = 0u;
    uint32_t                    img_bytes = 0u;
    std::vector<FlashTpcOpMeta> op_meta;
    // Sorted monotonically by byte offset inside `tpc_img` (engine 0, then engine 1, ...).
    std::vector<EngineTensorPatch> tensor_patches;
    std::vector<EngineSrfPatch>    srf_patches;
    uint32_t                       tensor_count_by_binding[8]{};
    bool                           valid = false;
};

struct TemplateDirtyState {
    bool               initialized = false;
    ge::BlockTpcTensor last_t[8]{};
    std::vector<std::array<uint32_t, kFlashTpcNumSrfs>> last_srfs;
    std::vector<uint8_t>                                op_dirty_scratch;
};

inline bool tensor_equal(const ge::BlockTpcTensor& a, const ge::BlockTpcTensor& b) noexcept {
    return std::memcmp(&a, &b, sizeof(ge::BlockTpcTensor)) == 0;
}

inline void write_tpc_tensor_patch(uint8_t* img,
                                   const TpcTensorPatchLoc& loc,
                                   const ge::BlockTpcTensor& t,
                                   uint64_t& min_dirty,
                                   uint64_t& max_dirty) noexcept {
    const auto* tw = reinterpret_cast<const uint32_t*>(&t);
    std::memcpy(img + loc.dw0_off,  tw + 0,  sizeof(uint32_t));
    std::memcpy(img + loc.bulk_off, tw + 1,  18u * sizeof(uint32_t));
    std::memcpy(img + loc.dw19_off, tw + 19, sizeof(uint32_t));
    const uint64_t lo = std::min<uint64_t>({loc.dw0_off, loc.bulk_off, loc.dw19_off});
    const uint64_t hi = std::max<uint64_t>({
        uint64_t(loc.dw0_off) + 4ULL,
        uint64_t(loc.bulk_off) + 72ULL,
        uint64_t(loc.dw19_off) + 4ULL,
    });
    if (lo < min_dirty) min_dirty = lo;
    if (hi > max_dirty) max_dirty = hi;
}

// Non-tensor descriptor dwords written by the `WREG_BULK(kRegTpcNonTensorBase + 4, 26 QW)` packet
// (`ntw[1..52]`). With BANZ_INLINE_FIRST_BOX=1, `compile_chain_images` folds box 0 coordinates
// (`tid_base_dim_0 .. tid_size_dim_4`) into this bulk instead of emitting separate box writes.
// Those dwords are launch geometry that the resident template never patches, so the sentinel
// compare skips them; every other dword (kernel base, SRFs, flags) must still match exactly.
inline constexpr uint32_t kNtBulkDwords = 52u;
inline constexpr uint32_t kNtBoxFirstDword =
    static_cast<uint32_t>(offsetof(ge::BlockTpcNonTensorDesc, tid_base_dim_0) / sizeof(uint32_t));
inline constexpr uint32_t kNtBoxLastDword =
    static_cast<uint32_t>(offsetof(ge::BlockTpcNonTensorDesc, tid_size_dim_4) / sizeof(uint32_t));
static_assert(offsetof(ge::BlockTpcNonTensorDesc, tid_base_dim_0) % sizeof(uint32_t) == 0u,
              "tid_base_dim_0 must be dword aligned");
static_assert(kNtBoxFirstDword >= 1u && kNtBoxFirstDword <= kNtBoxLastDword,
              "box coordinate dwords must sit inside the non-tensor bulk write");
static_assert(kNtBoxLastDword - kNtBoxFirstDword + 1u == 10u,
              "box coordinates are 5 (base, size) dword pairs");
static_assert(kNtBoxLastDword < offsetof(ge::BlockTpcNonTensorDesc, srf) / sizeof(uint32_t),
              "box coordinates must precede the SRF block so SRF patch offsets stay unchanged");
static_assert(sizeof(ge::BlockTpcNonTensorDesc) >= (kNtBulkDwords + 1u) * sizeof(uint32_t),
              "BlockTpcNonTensorDesc must cover dw0 plus the 52-dword bulk");

// `bulk` points at the image copy of `ntw[1..52]`; `ntw` is the canonical expected descriptor.
inline bool non_tensor_bulk_matches(const uint8_t* bulk, const uint32_t* ntw) noexcept {
    for (uint32_t w = 1u; w <= kNtBulkDwords; ++w) {
        if (w >= kNtBoxFirstDword && w <= kNtBoxLastDword) continue;
        uint32_t got = 0u;
        std::memcpy(&got, bulk + size_t(w - 1u) * sizeof(uint32_t), sizeof(got));
        if (got != ntw[w]) return false;
    }
    return true;
}

inline bool verify_tpc_tensor_at(const uint8_t* img,
                                 size_t img_bytes,
                                 const TpcTensorPatchLoc& loc,
                                 const ge::BlockTpcTensor& exp) noexcept {
    if (uint64_t(loc.dw0_off) + 4ULL > img_bytes ||
        uint64_t(loc.bulk_off) + 72ULL > img_bytes ||
        uint64_t(loc.dw19_off) + 4ULL > img_bytes) {
        return false;
    }
    const auto* tw = reinterpret_cast<const uint32_t*>(&exp);
    return std::memcmp(img + loc.dw0_off,  tw + 0,  sizeof(uint32_t)) == 0 &&
           std::memcmp(img + loc.bulk_off, tw + 1,  18u * sizeof(uint32_t)) == 0 &&
           std::memcmp(img + loc.dw19_off, tw + 19, sizeof(uint32_t)) == 0;
}

// Fail-closed structural scanner of a `DirectScalCard::prepare_chain` multi-chunk TPC Static ECB.
// Verifies EVERY tensor descriptor dword (`0..7`), EVERY non-tensor descriptor dword (including
// all 13 sentinel SRFs), `kRegTpcExecute`, and exact per-engine op count before marking `valid`.
inline bool scan_tpc_chain_patch_table(const uint8_t* img,
                                       size_t img_bytes,
                                       uint16_t stat_chunks,
                                       uint16_t eng_off_chunks,
                                       uint32_t num_tpc,
                                       const std::vector<ge::ChainOpSpec>& sentinel_ops,
                                       const std::vector<FlashTpcOpMeta>& metas,
                                       TpcChainPatchTable& out,
                                       std::string* err_msg = nullptr) {
    out = TpcChainPatchTable{};
    auto fail = [&](const std::string& msg) -> bool {
        out = TpcChainPatchTable{};
        if (err_msg) *err_msg = msg;
        return false;
    };
    if (!img || img_bytes == 0u || img_bytes > 0xFFFFFFFFULL ||
        num_tpc == 0u || num_tpc > 24u || eng_off_chunks == 0u) {
        return fail("Invalid TPC image parameters for patch table scan");
    }

    // Collect the TPC-only op sequence in program order and verify metadata length matches.
    std::vector<const ge::ChainOpSpec*> tpc_ops;
    tpc_ops.reserve(metas.size());
    for (const auto& op : sentinel_ops) {
        if (op.engine_group == ge::kScalGroupTpc) {
            if (op.tpc.tensors.size() != kFlashTpcNumTensors ||
                op.tpc.srfs.size() != kFlashTpcNumSrfs) {
                return fail("Unexpected tensor/SRF count in FlashAttn TPC sentinel op");
            }
            tpc_ops.push_back(&op);
        }
    }
    if (tpc_ops.size() != metas.size() || tpc_ops.empty()) {
        return fail("Sentinel TPC op count mismatch against FlashTpcOpMeta");
    }

    // Compute exact expected TPC op indices per hardware engine (rotation=false).
    std::vector<std::vector<uint32_t>> expected_eng_ops(num_tpc);
    uint32_t cursor = 0u;
    for (uint32_t oi = 0u; oi < static_cast<uint32_t>(tpc_ops.size()); ++oi) {
        const auto a = ge::assign_chain_tpc_engines(*tpc_ops[oi], num_tpc, false, cursor);
        if (a.out_of_range || a.active_engines == 0u) {
            return fail("Invalid TPC engine assignment during patch table scan");
        }
        for (uint32_t e = 0u; e < num_tpc; ++e) {
            if ((a.engine_mask & (1u << e)) != 0u) {
                expected_eng_ops[e].push_back(oi);
            }
        }
    }

    out.num_tpc   = num_tpc;
    out.img_bytes = static_cast<uint32_t>(img_bytes);
    out.op_meta   = metas;
    out.srf_patches.reserve(tpc_ops.size() * num_tpc);
    out.tensor_patches.reserve(tpc_ops.size() * num_tpc * 2u);

    const size_t ecb_span = size_t(eng_off_chunks) * size_t(ge::kEcbChunkBytes);
    const size_t expected_payload_base =
        (size_t(stat_chunks) + size_t(num_tpc) * size_t(eng_off_chunks)) *
        size_t(ge::kEcbChunkBytes);
    if (expected_payload_base >= img_bytes) {
        return fail("Static ECB header region exceeds TPC image size");
    }
    size_t max_slice_end = expected_payload_base;
    for (uint32_t e = 0u; e < num_tpc; ++e) {
        const size_t ecb_base = (size_t(stat_chunks) + size_t(e) * size_t(eng_off_chunks)) *
                                size_t(ge::kEcbChunkBytes);
        if (ecb_base + ecb_span > img_bytes || ecb_span < 4u) {
            return fail("Static ECB table out of bounds for TPC engine " + std::to_string(e));
        }
        uint32_t hdr_dw = 0u;
        std::memcpy(&hdr_dw, img + ecb_base, sizeof(hdr_dw));
        ge::EngCmdListSize lsz{};
        std::memcpy(&lsz, &hdr_dw, sizeof(lsz));
        if (lsz.cmd_type != ge::kEcbListSize || lsz.list_size < 4u || lsz.list_size > ecb_span) {
            return fail("Malformed EngCmdListSize for TPC engine " + std::to_string(e));
        }

        std::vector<std::pair<size_t, size_t>> slices;
        size_t pos = 4u;
        while (pos < lsz.list_size) {
            uint32_t w = 0u;
            std::memcpy(&w, img + ecb_base + pos, sizeof(w));
            const uint32_t ctype = w & 0xFu;
            if (ctype == ge::kEcbStaticDescV2) {
                if (pos + sizeof(ge::EngCmdStaticDescV2) > lsz.list_size) {
                    return fail("Truncated EngCmdStaticDescV2 for TPC engine " + std::to_string(e));
                }
                ge::EngCmdStaticDescV2 sd{};
                std::memcpy(&sd, img + ecb_base + pos, sizeof(sd));
                if (sd.cpu_index != e || sd.addr_index != 1u ||
                    size_t(sd.addr_offset) < expected_payload_base ||
                    size_t(sd.addr_offset) + size_t(sd.size) > img_bytes) {
                    return fail("Invalid StaticDescV2 entry for TPC engine " + std::to_string(e));
                }
                if (e == 0u && slices.empty() && size_t(sd.addr_offset) != expected_payload_base) {
                    return fail("Engine 0 payload offset mismatch (num_tpc header count mismatch)");
                }
                const size_t send = size_t(sd.addr_offset) + size_t(sd.size);
                if (send > max_slice_end) max_slice_end = send;
                slices.emplace_back(size_t(sd.addr_offset), size_t(sd.size));
                pos += sizeof(ge::EngCmdStaticDescV2);
            } else if (ctype == ge::kEcbNop) {
                ge::EngCmdNop np{};
                std::memcpy(&np, &w, sizeof(np));
                const size_t step = 4u + size_t(np.padding) * 4u;
                if (pos + step > lsz.list_size) {
                    return fail("Truncated EngCmdNop for TPC engine " + std::to_string(e));
                }
                pos += step;
            } else {
                return fail("Unexpected ECB command type in TPC Static ECB");
            }
        }

        struct PendingOp {
            bool              active      = false;
            uint32_t          op_idx      = 0u;
            uint8_t           dw0_seen    = 0u;
            uint8_t           bulk_seen   = 0u;
            uint8_t           dw19_seen   = 0u;
            bool              nt0_seen    = false;
            bool              ntbulk_seen = false;
            bool              exec_seen   = false;
            TpcTensorPatchLoc tloc[kFlashTpcNumTensors]{};
            uint32_t          nt0_off     = 0u;
            uint32_t          ntbulk_off  = 0u;
        } cur{};

        const auto& exp_list = expected_eng_ops[e];
        size_t exp_pos = 0u;

        auto finish_pending = [&]() -> bool {
            if (!cur.active) return true;
            if (cur.dw0_seen != 0xFFu || cur.bulk_seen != 0xFFu || cur.dw19_seen != 0xFFu ||
                !cur.nt0_seen || !cur.ntbulk_seen || !cur.exec_seen) {
                return fail("Incomplete TPC op descriptor sequence on engine " + std::to_string(e));
            }
            const ge::TpcLaunchParams& tp = tpc_ops[cur.op_idx]->tpc;
            for (uint32_t ti = 0u; ti < kFlashTpcNumTensors; ++ti) {
                if (!verify_tpc_tensor_at(img, img_bytes, cur.tloc[ti], tp.tensors[ti])) {
                    return fail("Sentinel tensor " + std::to_string(ti) +
                                " dword mismatch at op " + std::to_string(cur.op_idx));
                }
            }
            const ge::BlockTpcNonTensorDesc exp_nt = ge::make_tpc_non_tensor_desc(
                tp.kernel_text_hbm_va, tp.srfs.data(), kFlashTpcNumSrfs,
                tp.small_vlm, tp.wr_rate_limit_rst_token, tp.rd_rate_limit_rst_token);
            const auto* ntw = reinterpret_cast<const uint32_t*>(&exp_nt);
            if (uint64_t(cur.nt0_off) + 4ULL > img_bytes ||
                uint64_t(cur.ntbulk_off) + uint64_t(kNtBulkDwords) * sizeof(uint32_t) > img_bytes ||
                std::memcmp(img + cur.nt0_off, ntw + 0, sizeof(uint32_t)) != 0 ||
                !non_tensor_bulk_matches(img + cur.ntbulk_off, ntw)) {
                return fail("Sentinel non-tensor/SRF dword mismatch at op " + std::to_string(cur.op_idx));
            }

            const FlashTpcOpMeta& m = metas[cur.op_idx];
            auto add_t = [&](FlashTensorBinding b, uint32_t ti) {
                out.tensor_patches.push_back(EngineTensorPatch{b, cur.tloc[ti]});
                ++out.tensor_count_by_binding[static_cast<size_t>(b)];
            };
            switch (m.role) {
                case FlashTpcOpRole::kStageQ:
                    add_t(FlashTensorBinding::kQIn, 0u);
                    break;
                case FlashTpcOpRole::kStageK:
                    add_t(FlashTensorBinding::kKSrc,  0u);
                    add_t(FlashTensorBinding::kKI4Sc, 3u);
                    add_t(FlashTensorBinding::kBt,    4u);
                    break;
                case FlashTpcOpRole::kStageV:
                    add_t(FlashTensorBinding::kVSrc,  0u);
                    add_t(FlashTensorBinding::kVI4Sc, 3u);
                    add_t(FlashTensorBinding::kBt,    4u);
                    break;
                case FlashTpcOpRole::kMerge:
                    if (m.is_last_merge) {
                        add_t(FlashTensorBinding::kOOut,  4u);
                        add_t(FlashTensorBinding::kMlOut, 5u);
                    }
                    break;
                case FlashTpcOpRole::kEmptyMerge:
                    add_t(FlashTensorBinding::kOOut,  4u);
                    add_t(FlashTensorBinding::kMlOut, 5u);
                    break;
                case FlashTpcOpRole::kSoftmax:
                case FlashTpcOpRole::kEmptySoftmax:
                    break;
            }
            // `ntbulk_off` holds `ntw[1]`; `srf[0]` is `ntw[15]` -> `+14 * 4 = +56` bytes.
            const uint32_t srf0_off = cur.ntbulk_off + 14u * static_cast<uint32_t>(sizeof(uint32_t));
            out.srf_patches.push_back(EngineSrfPatch{cur.op_idx, srf0_off});
            cur = PendingOp{};
            return true;
        };

        for (const auto& sl : slices) {
            size_t p = sl.first;
            const size_t end = sl.first + sl.second;
            while (p < end) {
                if (p + 8u > end) return fail("Truncated QMAN packet header in TPC slice");
                uint32_t lo = 0u, hi = 0u;
                std::memcpy(&lo, img + p, 4u);
                std::memcpy(&hi, img + p + 4u, 4u);
                const uint32_t opcode = (hi >> 24) & 0x1Fu;
                const uint16_t reg    = static_cast<uint16_t>((hi >> 8) & 0xFFFFu);
                if (opcode == ge::kQmanWreg32) {
                    if (reg == ge::kRegTpcTensor0Base) {
                        if (!finish_pending()) return false;
                        if (exp_pos >= exp_list.size()) {
                            return fail("Unexpected extra TPC op on engine " + std::to_string(e));
                        }
                        cur = PendingOp{};
                        cur.active = true;
                        cur.op_idx = exp_list[exp_pos++];
                        cur.dw0_seen |= 1u;
                        cur.tloc[0].dw0_off = static_cast<uint32_t>(p);
                    } else if (cur.active &&
                               reg >= ge::kRegTpcTensor0Base &&
                               reg < ge::kRegTpcTensor0Base + kFlashTpcNumTensors * 80u) {
                        const uint32_t rel = static_cast<uint32_t>(reg - ge::kRegTpcTensor0Base);
                        const uint32_t ti  = rel / 80u;
                        const uint32_t off = rel % 80u;
                        if (off == 0u) {
                            if ((cur.dw0_seen & (1u << ti)) != 0u) return fail("Duplicate tensor dw0 write");
                            cur.dw0_seen |= static_cast<uint8_t>(1u << ti);
                            cur.tloc[ti].dw0_off = static_cast<uint32_t>(p);
                        } else if (off == 76u) {
                            if ((cur.dw19_seen & (1u << ti)) != 0u) return fail("Duplicate tensor dw19 write");
                            cur.dw19_seen |= static_cast<uint8_t>(1u << ti);
                            cur.tloc[ti].dw19_off = static_cast<uint32_t>(p);
                        }
                    } else if (cur.active && reg == ge::kRegTpcNonTensorBase) {
                        if (cur.nt0_seen) return fail("Duplicate non-tensor dw0 write");
                        cur.nt0_seen = true;
                        cur.nt0_off  = static_cast<uint32_t>(p);
                    } else if (cur.active && reg == ge::kRegTpcExecute) {
                        if (lo != 1u) return fail("Unexpected TPC_EXECUTE value");
                        cur.exec_seen = true;
                    }
                    p += 8u;
                } else if (opcode == ge::kQmanWregBulk) {
                    const size_t nqw = lo & 0xFFFFu;
                    const size_t sz  = 8u + nqw * 8u;
                    if (p + sz > end) return fail("Truncated WREG_BULK packet in TPC slice");
                    if (cur.active &&
                        reg >= ge::kRegTpcTensor0Base &&
                        reg < ge::kRegTpcTensor0Base + kFlashTpcNumTensors * 80u) {
                        const uint32_t rel = static_cast<uint32_t>(reg - ge::kRegTpcTensor0Base);
                        const uint32_t ti  = rel / 80u;
                        const uint32_t off = rel % 80u;
                        if (off == 4u && nqw == 9u) {
                            if ((cur.bulk_seen & (1u << ti)) != 0u) return fail("Duplicate tensor bulk write");
                            cur.bulk_seen |= static_cast<uint8_t>(1u << ti);
                            cur.tloc[ti].bulk_off = static_cast<uint32_t>(p + 8u);
                        }
                    } else if (cur.active && reg == static_cast<uint16_t>(ge::kRegTpcNonTensorBase + 4u) &&
                               nqw == 26u) {
                        if (cur.ntbulk_seen) return fail("Duplicate non-tensor bulk write");
                        cur.ntbulk_seen = true;
                        cur.ntbulk_off  = static_cast<uint32_t>(p + 8u);
                    }
                    p += sz;
                } else if (opcode == ge::kQmanMsgLong) {
                    if (p + sizeof(ge::QmanPacketMsgLong) > end) return fail("Truncated MSG_LONG packet");
                    p += sizeof(ge::QmanPacketMsgLong);
                } else if (opcode == ge::kQmanNop || opcode == ge::kQmanFence) {
                    p += 8u;
                } else {
                    return fail("Unexpected QMAN opcode=" + std::to_string(opcode) + " in TPC slice");
                }
            }
        }
        if (!finish_pending()) return false;
        if (exp_pos != exp_list.size()) {
            return fail("Missing TPC ops on engine " + std::to_string(e) +
                        " (got " + std::to_string(exp_pos) + ", expected " + std::to_string(exp_list.size()) + ")");
        }
    }

    const uint64_t expected_rel_end = align_up(uint64_t(max_slice_end - expected_payload_base), 64ULL);
    if (align_up(uint64_t(expected_payload_base) + expected_rel_end, ge::kEcbChunkBytes) != img_bytes) {
        return fail("Unscanned trailing payload bytes in TPC image (possible engine count mismatch)");
    }

    out.valid = true;
    return true;
}

struct FlashPatchCallParams {
    const FlashResolvedDescriptors* desc            = nullptr;
    const PrefillFlashConfig*       cfg             = nullptr;
    uint32_t                        kh              = 0u;
    uint32_t                        q_start         = 0u;
    uint32_t                        q_last          = 0u;
    bool                            full_q          = false;
    uint32_t                        sub_lo          = 0u;
    bool                            reset_acc_first = false;
    bool                            finalize_last   = false;
};

// Patches `img` strictly forward engine-major in-place using `table` and skips any HBM tensor
// binding or op SRF vector that matches `dirty` from the slot's previous replay.
inline bool patch_tpc_chain_in_place(uint8_t* img,
                                     size_t img_bytes,
                                     const TpcChainPatchTable& table,
                                     TemplateDirtyState& dirty,
                                     const FlashPatchCallParams& p,
                                     std::vector<std::array<uint32_t, kFlashTpcNumSrfs>>& scratch_srfs,
                                     uint64_t& min_dirty_out,
                                     uint64_t& max_dirty_out,
                                     uint32_t* unmasked_counter = nullptr,
                                     uint32_t* single_pass_counter = nullptr,
                                     ResidentReplayStats* stats = nullptr) {
    min_dirty_out = std::numeric_limits<uint64_t>::max();
    max_dirty_out = 0ULL;
    if (!img || !table.valid || img_bytes < table.img_bytes || !p.desc || !p.cfg) {
        return false;
    }
    const FlashResolvedDescriptors& d = *p.desc;
    const PrefillFlashConfig& cfg     = *p.cfg;

    // 1. Determine which of the 8 HBM tensor bindings actually changed since last upload.
    const ge::BlockTpcTensor cur_t[8] = {
        d.q_in_t,
        d.k_src_t,
        d.k_i4sc_t,
        d.v_src_t,
        d.v_i4sc_t,
        d.bt_t,
        p.finalize_last ? d.o_out_t : d.dum,
        (p.finalize_last && cfg.write_ml) ? d.ml_out_t : d.dum,
    };
    uint8_t dirty_t_mask = 0u;
    for (uint32_t b = 0u; b < 8u; ++b) {
        if (table.tensor_count_by_binding[b] == 0u) continue;
        if (!dirty.initialized || !tensor_equal(dirty.last_t[b], cur_t[b])) {
            dirty_t_mask |= static_cast<uint8_t>(1u << b);
            dirty.last_t[b] = cur_t[b];
        } else if (stats) {
            stats->tensor_patches_skipped += table.tensor_count_by_binding[b];
        }
    }
    if (dirty_t_mask != 0u) {
        uint64_t applied = 0ULL;
        for (const auto& ep : table.tensor_patches) {
            const uint32_t b = static_cast<uint32_t>(ep.binding);
            if ((dirty_t_mask & (1u << b)) == 0u) continue;
            write_tpc_tensor_patch(img, ep.loc, cur_t[b], min_dirty_out, max_dirty_out);
            ++applied;
        }
        if (stats) stats->tensor_patches_applied += applied;
    }

    // 2. Precompute per-op 13-dword SRF arrays ONCE (fits in L1 cache for n <= 64).
    const size_t n_ops = table.op_meta.size();
    scratch_srfs.resize(n_ops);
    const bool first_init = !dirty.initialized || (dirty.last_srfs.size() != n_ops);
    if (first_init) dirty.last_srfs.resize(n_ops);
    if (dirty.op_dirty_scratch.size() < n_ops) dirty.op_dirty_scratch.resize(n_ops);

    bool any_srf_dirty = first_init;
    for (size_t oi = 0u; oi < n_ops; ++oi) {
        const FlashTpcOpMeta& m = table.op_meta[oi];
        std::array<uint32_t, kFlashTpcNumSrfs> s{};
        switch (m.role) {
            case FlashTpcOpRole::kStageQ:
                s = pack_flash_srfs(0, d.sq_flags, 0.0f, int32_t(d.bk), int32_t(d.qpk),
                                    int32_t(p.q_start), 0, int32_t(cfg.t_q), int32_t(d.t_kv),
                                    int32_t(cfg.q_offset), int32_t(p.kh), 0);
                break;
            case FlashTpcOpRole::kStageK:
            case FlashTpcOpRole::kStageV: {
                const uint32_t kb = p.sub_lo + m.tile_i;
                s = pack_flash_srfs(1, d.skv_flags, 0.0f, int32_t(d.bk), int32_t(d.qpk),
                                    int32_t(p.q_start), int32_t(kb * d.bk), int32_t(cfg.t_q), int32_t(d.t_kv),
                                    int32_t(cfg.q_offset), int32_t(p.kh), 0);
                break;
            }
            case FlashTpcOpRole::kSoftmax: {
                const uint32_t kb = p.sub_lo + m.tile_i;
                const bool unm = is_flash_tile_unmasked(
                    cfg, d.t_kv, d.bk, p.q_start, p.q_last, p.full_q, kb);
                if (unm && unmasked_counter) ++(*unmasked_counter);
                const bool sp_on = d.use_sm1p && (m.tile_i > 0u);
                if (sp_on && single_pass_counter) ++(*single_pass_counter);
                const int32_t sf = d.sm_base_flags | (unm ? kFlagUnmasked : 0) |
                                   (sp_on ? kFlagSinglePass : 0);
                s = pack_flash_srfs(2, sf, d.scale_log2e, int32_t(d.bk), int32_t(d.qpk),
                                    int32_t(p.q_start), int32_t(kb * d.bk), int32_t(cfg.t_q), int32_t(d.t_kv),
                                    int32_t(cfg.q_offset), int32_t(p.kh), int32_t(cfg.window_size), d.softcap);
                break;
            }
            case FlashTpcOpRole::kMerge: {
                const bool rst = m.is_first_merge && p.reset_acc_first;
                const bool fin = m.is_last_merge  && p.finalize_last;
                const int32_t mf = d.base_hm |
                                   (rst ? kFlagResetAcc : 0) |
                                   (fin ? kFlagFinalize : 0) |
                                   ((fin && d.fp8_swz_perm) ? kFlagSwz : 0) |
                                   ((fin && cfg.write_ml) ? kFlagWriteMl : 0);
                s = pack_flash_srfs(3, mf, 0.0f, 0, int32_t(d.qpk),
                                    int32_t(p.q_start), 0, int32_t(cfg.t_q), int32_t(d.t_kv),
                                    int32_t(cfg.q_offset), int32_t(p.kh), 0);
                break;
            }
            case FlashTpcOpRole::kEmptySoftmax: {
                const int32_t empty_sm_flags = d.sm_base_flags & ~(kFlagKScale | kFlagVScale | kFlagQScale);
                s = pack_flash_srfs(2, empty_sm_flags, d.scale_log2e, int32_t(d.bk), int32_t(d.qpk),
                                    int32_t(p.q_start), int32_t(d.t_kv), int32_t(cfg.t_q), int32_t(d.t_kv),
                                    int32_t(cfg.q_offset), int32_t(p.kh), int32_t(cfg.window_size), d.softcap);
                break;
            }
            case FlashTpcOpRole::kEmptyMerge: {
                const int32_t mf = d.base_hm | kFlagResetAcc | kFlagFinalize |
                                   (cfg.write_ml ? kFlagWriteMl : 0);
                s = pack_flash_srfs(3, mf, 0.0f, 0, int32_t(d.qpk),
                                    int32_t(p.q_start), 0, int32_t(cfg.t_q), int32_t(d.t_kv),
                                    int32_t(cfg.q_offset), int32_t(p.kh), 0);
                break;
            }
        }
        scratch_srfs[oi] = s;
        const bool op_ch = first_init || (s != dirty.last_srfs[oi]);
        dirty.op_dirty_scratch[oi] = op_ch ? 1u : 0u;
        if (op_ch) any_srf_dirty = true;
    }

    if (any_srf_dirty) {
        constexpr size_t kSrfBytes = kFlashTpcNumSrfs * sizeof(uint32_t);
        uint64_t applied = 0ULL;
        const uint8_t* od = dirty.op_dirty_scratch.data();
        for (const auto& sp : table.srf_patches) {
            if (!od[sp.op_idx]) continue;
            std::memcpy(img + sp.srf0_off, scratch_srfs[sp.op_idx].data(), kSrfBytes);
            const uint64_t lo = sp.srf0_off;
            const uint64_t hi = lo + kSrfBytes;
            if (lo < min_dirty_out) min_dirty_out = lo;
            if (hi > max_dirty_out) max_dirty_out = hi;
            ++applied;
        }
        for (size_t oi = 0u; oi < n_ops; ++oi) {
            if (od[oi]) dirty.last_srfs[oi] = scratch_srfs[oi];
        }
        if (stats) stats->srf_patches_applied += applied;
    }

    dirty.initialized = true;
    return true;
}

// Page-aligned (4 KiB) portable ISO C++20 RAII host shadow buffer for zero-copy `card.map_host`.
class PageAlignedHostBuffer {
public:
    PageAlignedHostBuffer() = default;
    PageAlignedHostBuffer(const PageAlignedHostBuffer&) = delete;
    PageAlignedHostBuffer& operator=(const PageAlignedHostBuffer&) = delete;
    PageAlignedHostBuffer(PageAlignedHostBuffer&& o) noexcept
        : ptr_(std::exchange(o.ptr_, nullptr)),
          size_(std::exchange(o.size_, 0u)),
          alloc_bytes_(std::exchange(o.alloc_bytes_, 0u)) {}
    PageAlignedHostBuffer& operator=(PageAlignedHostBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_         = std::exchange(o.ptr_, nullptr);
            size_        = std::exchange(o.size_, 0u);
            alloc_bytes_ = std::exchange(o.alloc_bytes_, 0u);
        }
        return *this;
    }
    ~PageAlignedHostBuffer() noexcept { reset(); }

    bool allocate(size_t logical_bytes) noexcept {
        reset();
        if (logical_bytes == 0u) return false;
        const size_t aligned = static_cast<size_t>(align_up(logical_bytes, kFlashHostPageAlign));
        if (aligned < logical_bytes) return false;
        void* p = ::operator new(aligned, std::align_val_t{kFlashHostPageAlign}, std::nothrow);
        if (!p) return false;
        std::memset(p, 0, aligned);
        ptr_         = static_cast<uint8_t*>(p);
        size_        = logical_bytes;
        alloc_bytes_ = aligned;
        return true;
    }

    void reset() noexcept {
        if (ptr_) {
            ::operator delete(ptr_, std::align_val_t{kFlashHostPageAlign});
            ptr_ = nullptr;
        }
        size_ = 0u;
        alloc_bytes_ = 0u;
    }

    // Deliberately detach storage when a mapped slot is quarantined after device timeout/abort.
    void detach_leaked() noexcept {
        ptr_ = nullptr;
        size_ = 0u;
        alloc_bytes_ = 0u;
    }

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    size_t alloc_bytes() const noexcept { return alloc_bytes_; }

private:
    uint8_t* ptr_         = nullptr;
    size_t   size_        = 0u;
    size_t   alloc_bytes_ = 0u;
};

// Guard preventing stale `unmap_host` / `free_prepared_chain` after card close/reopen
// (internal P1-1 + R2). Matches `DirectScalCard::free_prepared_chain` ownership semantics:
// even if `malloc` reuses the same SCAL handle address on reopen, `open()` assigns a fresh
// non-zero `scal_instance_id_` while `invalidate_tpc_icache()` (ELF reload) keeps the same
// `scal_instance_id_` so `clear()` properly unmaps host shadows and frees SCAL HBM.
inline bool slot_matches_card_context(const void* slot_scal,
                                      uint64_t slot_instance_id,
                                      const void* card_scal,
                                      uint64_t card_instance_id) noexcept {
    return card_scal != nullptr && card_instance_id != 0ULL &&
           slot_scal == card_scal && slot_instance_id == card_instance_id;
}

inline void fnv1a_update_bytes(uint64_t& h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0u; i < len; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
}

template <typename T>
inline void fnv1a_update_val(uint64_t& h, const T& v) noexcept {
    static_assert(std::is_trivially_copyable_v<T>, "fnv1a_update_val requires trivial type");
    fnv1a_update_bytes(h, &v, sizeof(T));
}

// Deterministic 64-bit FNV-1a content hash of an `MmeDescriptorTemplate` (internal P1-2).
// Hashes explicit scalar fields (no struct padding) plus primary and per-engine descriptor
// dword arrays so in-place retunes or binary reloads never alias cached templates.
inline uint64_t hash_mme_descriptor_template(const ge::MmeDescriptorTemplate& t) noexcept {
    uint64_t h = 14695981039346656037ULL;
    fnv1a_update_val(h, t.key.m);
    fnv1a_update_val(h, t.key.k);
    fnv1a_update_val(h, t.key.n);
    fnv1a_update_val(h, static_cast<uint8_t>(t.key.dtype));
    fnv1a_update_val(h, t.key.trans_a);
    fnv1a_update_val(h, t.key.trans_b);
    fnv1a_update_val(h, static_cast<uint8_t>(t.key.out_dtype));
    fnv1a_update_val(h, t.key.batch);
    fnv1a_update_val(h, t.a_addr_lo_idx);
    fnv1a_update_val(h, t.b_addr_lo_idx);
    fnv1a_update_val(h, t.c_addr_lo_idx);
    fnv1a_update_val(h, t.sob_addr_idx);
    fnv1a_update_val(h, t.cout1_addr_lo_idx);
    fnv1a_update_val(h, t.delta_a);
    fnv1a_update_val(h, t.delta_b);
    fnv1a_update_val(h, t.delta_c);
    fnv1a_update_val(h, t.delta_cout1);
    fnv1a_update_bytes(h, t.dwords.data(), t.dwords.size() * sizeof(uint32_t));
    const uint64_t nd = static_cast<uint64_t>(t.descs.size());
    fnv1a_update_val(h, nd);
    for (const auto& ed : t.descs) {
        fnv1a_update_val(h, ed.activation);
        fnv1a_update_val(h, ed.engine_id);
        fnv1a_update_val(h, ed.delta_a);
        fnv1a_update_val(h, ed.delta_b);
        fnv1a_update_val(h, ed.delta_c);
        fnv1a_update_val(h, ed.delta_cout1);
        fnv1a_update_bytes(h, ed.dwords.data(), ed.dwords.size() * sizeof(uint32_t));
    }
    return h;
}

enum class ResidentTemplateKind : uint8_t {
    kStageQ      = 0u,
    kEmptyTile   = 1u,
    kKvLoop      = 2u,
    kKvLoopWithQ = 3u,
};

struct ResidentTemplateKey {
    uint64_t             flash_kernel_va     = 0ULL;
    uint64_t             sm1p_kernel_va      = 0ULL; // Zeroed when `!use_sm1p`
    uint64_t             sram_base_aligned   = 0ULL;
    uint64_t             qk_desc_hash        = 0ULL; // FNV-1a-64 of QK^T MmeDescriptorTemplate
    uint64_t             pv_desc_hash        = 0ULL; // FNV-1a-64 of PV MmeDescriptorTemplate
    uint32_t             d_head              = 0u;
    uint32_t             h_q                 = 0u;
    uint32_t             h_kv                = 0u;
    uint32_t             bq_tokens           = 0u;
    uint32_t             bk_tokens           = 0u;
    uint32_t             num_tpc             = 0u;
    uint32_t             n_tiles             = 0u;
    ResidentTemplateKind kind                = ResidentTemplateKind::kStageQ;
    bool                 shared_kv           = false;
    bool                 use_fp8_mme         = false;
    bool                 use_sm1p            = false;
    bool                 use_two_grp_barrier = true;

    bool operator==(const ResidentTemplateKey& o) const noexcept {
        return flash_kernel_va == o.flash_kernel_va &&
               sm1p_kernel_va == o.sm1p_kernel_va &&
               sram_base_aligned == o.sram_base_aligned &&
               qk_desc_hash == o.qk_desc_hash &&
               pv_desc_hash == o.pv_desc_hash &&
               d_head == o.d_head && h_q == o.h_q && h_kv == o.h_kv &&
               bq_tokens == o.bq_tokens && bk_tokens == o.bk_tokens &&
               num_tpc == o.num_tpc && n_tiles == o.n_tiles &&
               kind == o.kind && shared_kv == o.shared_kv &&
               use_fp8_mme == o.use_fp8_mme && use_sm1p == o.use_sm1p &&
               use_two_grp_barrier == o.use_two_grp_barrier;
    }
};

struct ResidentTemplateKeyHash {
    size_t operator()(const ResidentTemplateKey& k) const noexcept {
        auto mix = [](uint64_t x) noexcept -> uint64_t {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        uint64_t h = mix(k.flash_kernel_va);
        h ^= mix(k.sm1p_kernel_va + 1ULL);
        h ^= mix(k.sram_base_aligned + 3ULL);
        h ^= mix(k.qk_desc_hash + 5ULL);
        h ^= mix(k.pv_desc_hash + 7ULL);
        h ^= mix((uint64_t(k.d_head) << 32) | uint64_t(k.h_q));
        h ^= mix((uint64_t(k.h_kv) << 32) | uint64_t(k.bq_tokens));
        h ^= mix((uint64_t(k.bk_tokens) << 32) | uint64_t(k.num_tpc));
        const uint64_t flags = uint64_t(k.kind) |
                               (uint64_t(k.shared_kv ? 1u : 0u) << 8) |
                               (uint64_t(k.use_fp8_mme ? 1u : 0u) << 9) |
                               (uint64_t(k.use_sm1p ? 1u : 0u) << 10) |
                               (uint64_t(k.use_two_grp_barrier ? 1u : 0u) << 11);
        h ^= mix((uint64_t(k.n_tiles) << 32) | flags);
        return static_cast<size_t>(h);
    }
};

struct MmePairMemoKey {
    const ge::MmeDescriptorCache* cache_ptr  = nullptr;
    size_t                        cache_size = 0u;
    uint32_t                      m          = 0u;
    uint32_t                      d_head     = 0u;
    uint32_t                      bk         = 0u;
    uint8_t                       dtype      = 0u;

    bool operator==(const MmePairMemoKey& o) const noexcept {
        return cache_ptr == o.cache_ptr && cache_size == o.cache_size &&
               m == o.m && d_head == o.d_head && bk == o.bk && dtype == o.dtype;
    }
};

struct MmePairMemoKeyHash {
    size_t operator()(const MmePairMemoKey& k) const noexcept {
        auto mix = [](uint64_t x) noexcept -> uint64_t {
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        uint64_t h = mix(reinterpret_cast<uintptr_t>(k.cache_ptr));
        h ^= mix(uint64_t(k.cache_size));
        h ^= mix((uint64_t(k.m) << 32) | uint64_t(k.d_head));
        h ^= mix((uint64_t(k.bk) << 8) | uint64_t(k.dtype));
        return static_cast<size_t>(h);
    }
};

struct MmePairMemoVal {
    bool                      present      = false;
    uint64_t                  qk_desc_hash = 0ULL;
    uint64_t                  pv_desc_hash = 0ULL;
    ge::MmeDescriptorTemplate qk_tmpl{};
    ge::MmeDescriptorTemplate pv_tmpl{};
};

inline bool copy_d2h_shadow(ge::DirectScalCard& card,
                            uint64_t src_dev_va,
                            PageAlignedHostBuffer& shadow,
                            uint64_t shadow_dev_va,
                            std::string* err_msg) {
    if (shadow_dev_va != 0ULL) {
        return card.memcpy_d2h(shadow_dev_va, src_dev_va, shadow.size(), nullptr, err_msg);
    }
    void* sp = card.scratch_host_ptr();
    const uint64_t sva = card.scratch_dev_va();
    const uint64_t sbytes = card.scratch_bytes();
    if (!sp || sva == 0ULL || sbytes == 0ULL) {
        if (err_msg) *err_msg = "No mapped host shadow or card scratch buffer available for D2H";
        return false;
    }
    size_t off = 0u;
    while (off < shadow.size()) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(shadow.size() - off, sbytes));
        if (!card.memcpy_d2h(sva, src_dev_va + off, chunk, nullptr, err_msg)) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        std::memcpy(shadow.data() + off, sp, chunk);
        off += chunk;
    }
    return true;
}

inline bool copy_h2d_shadow_slice(ge::DirectScalCard& card,
                                  uint64_t dst_dev_va,
                                  const PageAlignedHostBuffer& shadow,
                                  uint64_t shadow_dev_va,
                                  size_t off,
                                  size_t len,
                                  double* elapsed_us,
                                  std::string* err_msg) {
    if (len == 0u) return true;
    std::atomic_thread_fence(std::memory_order_release);
    if (shadow_dev_va != 0ULL) {
        return card.memcpy_h2d(dst_dev_va + off, shadow_dev_va + off, len, elapsed_us, err_msg);
    }
    void* sp = card.scratch_host_ptr();
    const uint64_t sva = card.scratch_dev_va();
    const uint64_t sbytes = card.scratch_bytes();
    if (!sp || sva == 0ULL || sbytes == 0ULL) {
        if (err_msg) *err_msg = "No mapped host shadow or card scratch buffer available for H2D";
        return false;
    }
    double tot = 0.0;
    size_t pos = 0u;
    while (pos < len) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(len - pos, sbytes));
        std::memcpy(sp, shadow.data() + off + pos, chunk);
        std::atomic_thread_fence(std::memory_order_release);
        double cu = 0.0;
        if (!card.memcpy_h2d(dst_dev_va + off + pos, sva, chunk, elapsed_us ? &cu : nullptr, err_msg)) {
            return false;
        }
        tot += cu;
        pos += chunk;
    }
    if (elapsed_us) *elapsed_us = tot;
    return true;
}

} // namespace detail

// Resident reusable FlashAttention template cache with optional 2-slot ping-pong double buffering
// overlapping `pdma_tx` H2D descriptor patching against `compute0` execution (Fable Wave 2 #14).
// Lifetime requirement (internal P2-1): the bound `DirectScalCard` must outlive this cache, or the
// caller must invoke `clear(card)` before destroying or replacing that `DirectScalCard` instance.
class PrefillFlashTemplateCache {
public:
    explicit PrefillFlashTemplateCache(uint64_t hbm_budget_bytes = (24ULL << 20)) noexcept
        : budget_bytes_(hbm_budget_bytes) {}

    PrefillFlashTemplateCache(const PrefillFlashTemplateCache&) = delete;
    PrefillFlashTemplateCache& operator=(const PrefillFlashTemplateCache&) = delete;

    PrefillFlashTemplateCache(PrefillFlashTemplateCache&& o) noexcept
        : budget_bytes_(o.budget_bytes_),
          total_hbm_bytes_(std::exchange(o.total_hbm_bytes_, 0ULL)),
          owner_card_(std::exchange(o.owner_card_, nullptr)),
          owner_scal_(std::exchange(o.owner_scal_, nullptr)),
          kernel_epoch_(std::exchange(o.kernel_epoch_, 0ULL)),
          entries_(std::move(o.entries_)),
          lru_(std::move(o.lru_)),
          mme_memo_(std::move(o.mme_memo_)),
          stats_(o.stats_) {
        o.entries_.clear();
        o.lru_.clear();
        o.mme_memo_.clear();
    }

    PrefillFlashTemplateCache& operator=(PrefillFlashTemplateCache&& o) noexcept {
        if (this != &o) {
            if (owner_card_ != nullptr && !entries_.empty()) clear(*owner_card_);
            budget_bytes_    = o.budget_bytes_;
            total_hbm_bytes_ = std::exchange(o.total_hbm_bytes_, 0ULL);
            owner_card_      = std::exchange(o.owner_card_, nullptr);
            owner_scal_      = std::exchange(o.owner_scal_, nullptr);
            kernel_epoch_    = std::exchange(o.kernel_epoch_, 0ULL);
            entries_         = std::move(o.entries_);
            lru_             = std::move(o.lru_);
            mme_memo_        = std::move(o.mme_memo_);
            stats_           = o.stats_;
            o.entries_.clear();
            o.lru_.clear();
            o.mme_memo_.clear();
        }
        return *this;
    }

    ~PrefillFlashTemplateCache() noexcept {
        if (owner_card_ != nullptr && !entries_.empty()) {
            clear(*owner_card_);
        }
    }

    void set_hbm_budget_bytes(uint64_t bytes) noexcept { budget_bytes_ = bytes; }
    uint64_t hbm_budget_bytes() const noexcept { return budget_bytes_; }
    uint64_t resident_hbm_bytes() const noexcept { return total_hbm_bytes_; }
    size_t entry_count() const noexcept { return entries_.size(); }
    const ResidentReplayStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept {
        const uint64_t hb = total_hbm_bytes_;
        stats_ = ResidentReplayStats{};
        stats_.resident_hbm_bytes = hb;
    }

    // Call if an `MmeDescriptorCache` is mutated in-place or reloaded: drops memoized
    // MME lookups AND evicts all idle cached templates (internal P1-2). Inflight or
    // quarantined slots stay protected until drained or cleared.
    void invalidate_mme_memo(ge::DirectScalCard* card = nullptr) noexcept {
        mme_memo_.clear();
        ge::DirectScalCard* target = (card != nullptr) ? card : owner_card_;
        if (target != nullptr) {
            (void)evict_all_idle(*target);
        }
    }

    size_t evict_all_idle(ge::DirectScalCard& card) noexcept {
        size_t evicted = 0u;
        while (evict_one_idle(card)) {
            ++evicted;
        }
        return evicted;
    }

    bool has_quarantined() const noexcept {
        for (const auto& kv : entries_) {
            for (const auto& sl : kv.second.slots) {
                if (sl.quarantined) return true;
            }
        }
        return false;
    }

    // Memoized tile selector eliminating repeated by-value `MmeDescriptorCache::lookup` copies.
    bool pick_tile_cached(const ge::MmeDescriptorCache& mme_cache,
                          const PrefillFlashConfig& cfg,
                          uint64_t sram_base,
                          uint64_t sram_budget,
                          uint32_t& out_bq,
                          uint32_t& out_bk) {
        auto probe = [&](uint32_t m, uint32_t d_head, uint32_t bk, ge::MmeDType dt) -> bool {
            return lookup_mme_pair(mme_cache, m, d_head, bk, dt).present;
        };
        return detail::auto_pick_tile_with_probe(cfg, sram_base, sram_budget, probe, out_bq, out_bk);
    }

    bool evict_one_idle(ge::DirectScalCard& card) noexcept {
        for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
            auto eit = entries_.find(*it);
            if (eit == entries_.end()) continue;
            bool busy_or_q = false;
            for (const auto& sl : eit->second.slots) {
                if (sl.inflight || sl.quarantined) {
                    busy_or_q = true;
                    break;
                }
            }
            if (busy_or_q) continue;
            free_entry_slots(card, eit->second);
            entries_.erase(eit);
            lru_.erase(std::next(it).base());
            ++stats_.template_evictions;
            stats_.resident_hbm_bytes = total_hbm_bytes_;
            return true;
        }
        return false;
    }

    // Clears cached templates. When `free_quarantined == false` (e.g. `reload_tpc_elfs` mid-run,
    // internal P2-d), idle slots are freed while active quarantined or inflight slots after a timeout
    // remain retained and accounted for until teardown (`free_quarantined == true`).
    void clear(ge::DirectScalCard& card, bool free_quarantined = true) noexcept {
        if (free_quarantined) {
            for (auto& kv : entries_) {
                free_entry_slots(card, kv.second);
            }
            entries_.clear();
            lru_.clear();
            total_hbm_bytes_ = 0ULL;
            stats_.resident_hbm_bytes = 0ULL;
            owner_card_ = nullptr;
            owner_scal_ = nullptr;
            kernel_epoch_ = 0ULL;
            return;
        }
        for (auto it = entries_.begin(); it != entries_.end(); ) {
            auto& slots = it->second.slots;
            size_t keep = 0u;
            for (size_t i = 0u; i < slots.size(); ++i) {
                if (slots[i].quarantined || slots[i].inflight) {
                    if (i != keep) slots[keep] = std::move(slots[i]);
                    ++keep;
                } else {
                    free_slot(card, slots[i]);
                }
            }
            while (slots.size() > keep) {
                slots.pop_back();
            }
            if (slots.empty()) {
                lru_.erase(it->second.lru_it);
                it = entries_.erase(it);
            } else {
                ++it;
            }
        }
        if (entries_.empty()) {
            total_hbm_bytes_ = 0ULL;
            owner_card_ = nullptr;
            owner_scal_ = nullptr;
            kernel_epoch_ = 0ULL;
        } else if (owner_card_ == &card && owner_scal_ == card.scal_handle()) {
            kernel_epoch_ = card.kernel_epoch();
        }
        stats_.resident_hbm_bytes = total_hbm_bytes_;
    }

    bool execute_sync(ge::DirectScalCard& card,
                      const ge::MmeDescriptorCache& mme_cache,
                      uint64_t flash_kernel_va,
                      const PrefillFlashConfig& cfg,
                      const PrefillFlashBuffers& buf,
                      uint64_t sram_base,
                      uint64_t sram_budget,
                      ResidentReplayStats* call_stats = nullptr,
                      std::string* err_msg = nullptr,
                      double timeout_ms = 10000.0) {
        ResidentReplayStats local{};
        auto finish_fail = [&](FlashBuildError code, const std::string& msg) -> bool {
            local.last_error = code;
            local.resident_hbm_bytes = total_hbm_bytes_;
            accumulate_stats(local);
            stats_.last_error = code;
            stats_.resident_hbm_bytes = total_hbm_bytes_;
            if (call_stats) *call_stats = local;
            if (err_msg) *err_msg = msg;
            return false;
        };

        // Invalidate cache cleanly if bound card, SCAL instance, or kernel ELF epoch changed.
        // Preserve active quarantined/inflight slots when only `kernel_epoch_` bumped on the
        // same open card/SCAL instance (internal P2-d).
        if (owner_card_ != nullptr &&
            (owner_card_ != &card || owner_scal_ != card.scal_handle() ||
             kernel_epoch_ != card.kernel_epoch())) {
            const bool drop_quarantined =
                (owner_card_ != &card || owner_scal_ != card.scal_handle());
            clear(*owner_card_, drop_quarantined);
        }
        owner_card_   = &card;
        owner_scal_   = card.scal_handle();
        kernel_epoch_ = card.kernel_epoch();

        if (cfg.use_dsa_bitmask) {
            return finish_fail(FlashBuildError::kInvalidConfig,
                               "use_dsa_bitmask is not supported with resident template replay");
        }
        uint32_t t_kv = 0u;
        {
            std::string verr;
            const FlashBuildError vc = detail::validate_flash_request(flash_kernel_va, cfg, buf, t_kv, &verr);
            if (vc != FlashBuildError::kNone) return finish_fail(vc, verr);
        }

        const uint32_t qpk = cfg.h_q / cfg.h_kv;
        uint32_t bq = cfg.bq_tokens;
        uint32_t bk = cfg.bk_tokens;
        if (bq == 0u || bk == 0u) {
            if (!pick_tile_cached(mme_cache, cfg, sram_base, sram_budget, bq, bk)) {
                return finish_fail(FlashBuildError::kMissingMmeTemplate,
                                   "No cached MME prefill flash tile found for resident template");
            }
        }
        const uint32_t align_mask = cfg.use_fp8_mme ? 255u : 127u;
        if ((bk & align_mask) != 0u || bk == 0u) {
            return finish_fail(FlashBuildError::kInvalidConfig,
                               cfg.use_fp8_mme ? "bk_tokens must be a positive multiple of 256 for FP8"
                                               : "bk_tokens must be a positive multiple of 128 for BF16");
        }
        if (bq >= kMaxFlashIndex || bk >= kMaxFlashIndex ||
            uint64_t(bq) * uint64_t(qpk) >= uint64_t(kMaxFlashIndex) ||
            uint64_t(t_kv) + uint64_t(bk) >= (1ULL << 31)) {
            return finish_fail(FlashBuildError::kInvalidConfig,
                               "Tile dimensions exceed kMaxFlashIndex (2^30) safe range");
        }
        if (cfg.kv_head_begin != 0u || cfg.kv_head_end != 0u ||
            cfg.q_tile_begin != 0u || cfg.q_tile_end != 0u) {
            return finish_fail(FlashBuildError::kInvalidConfig,
                               "Resident template FlashAttn does not support kv_head/q_tile slicing");
        }
        const uint32_t m_tile = bq * qpk;
        if (m_tile < 24u || bk < 24u) {
            return finish_fail(FlashBuildError::kInvalidConfig,
                               "m_tile and bk_tokens must be >= 24 for 24-TPC overlap");
        }

        const FlashSramPlan sp = FlashSramPlan::compute(
            sram_base, sram_budget, cfg.d_head, m_tile, bk, cfg.shared_kv, cfg.use_fp8_mme);
        if (!sp.valid) {
            return finish_fail(FlashBuildError::kSramExceeded,
                               "SRAM budget exceeded for resident FlashAttn template");
        }

        const ge::MmeDType mme_dt = cfg.use_fp8_mme ? ge::MmeDType::FP8_143 : ge::MmeDType::BF16;
        // Validate the single chosen `(m_tile, d_head, bk, mme_dt)` pair directly against
        // `mme_cache` once per layer call so in-place descriptor overwrites (same pointer and
        // same `size()`) never silently alias a stale cached template (internal P1-2).
        const auto& mme_pair = refresh_mme_pair(mme_cache, m_tile, cfg.d_head, bk, mme_dt);
        if (!mme_pair.present) {
            return finish_fail(FlashBuildError::kMissingMmeTemplate,
                               "Missing MME template for resident FlashAttn tile");
        }

        // Initialize PreparedChain sync state BEFORE reading `chain_num_tpc()` (internal P1-1).
        {
            std::string serr;
            if (!card.init_chain_sync(&serr)) {
                return finish_fail(FlashBuildError::kPrepareChainFailed, serr);
            }
        }
        const uint32_t num_tpc = card.chain_num_tpc();
        if (num_tpc == 0u || num_tpc > 24u) {
            return finish_fail(FlashBuildError::kPrepareChainFailed,
                               "Invalid DirectScalCard::chain_num_tpc() for resident FlashAttn");
        }

        const auto desc = detail::FlashResolvedDescriptors::build(
            cfg, buf, flash_kernel_va, sp, bq, bk, t_kv);
        const uint32_t seg_cap = (cfg.max_tiles_per_chain > 0u) ? cfg.max_tiles_per_chain : 4096u;
        const uint32_t max_tmpl = std::max(
            1u, std::min({cfg.resident_max_template_tiles > 0u ? cfg.resident_max_template_tiles : 32u,
                          seg_cap, detail::kFlashMaxResidentTile}));
        static const uint32_t fa_sync_env = []() -> uint32_t {
            const char* s = std::getenv("BANZ_PF_FA_SYNC_N");
            const int v = (s && s[0]) ? std::atoi(s) : 0;
            return (v >= 1 && v <= 128) ? uint32_t(v) : 0u;
        }();
        const uint32_t flush_n = (fa_sync_env > 0u) ? fa_sync_env
                                                    : ((cfg.sync_every_n_segs > 0u) ? cfg.sync_every_n_segs : 16u);

        detail::ResidentTemplateKey base_key{};
        base_key.flash_kernel_va     = flash_kernel_va;
        base_key.sm1p_kernel_va      = desc.use_sm1p ? cfg.sm1p_kernel_va : 0ULL;
        base_key.sram_base_aligned   = sp.base;
        base_key.qk_desc_hash        = mme_pair.qk_desc_hash;
        base_key.pv_desc_hash        = mme_pair.pv_desc_hash;
        base_key.d_head              = cfg.d_head;
        base_key.h_q                 = cfg.h_q;
        base_key.h_kv                = cfg.h_kv;
        base_key.bq_tokens           = bq;
        base_key.bk_tokens           = bk;
        base_key.num_tpc             = num_tpc;
        base_key.shared_kv           = cfg.shared_kv;
        base_key.use_fp8_mme         = cfg.use_fp8_mme;
        base_key.use_sm1p            = desc.use_sm1p;
        base_key.use_two_grp_barrier = cfg.use_two_grp_barrier;

        uint64_t last_target = 0ULL;
        uint32_t inflight_count = 0u;
        bool any_inflight = false;
        bool failed_poisoned = false;

        auto clear_completed_up_to = [&](uint64_t done_tgt) noexcept {
            for (auto& kv : entries_) {
                for (auto& sl : kv.second.slots) {
                    if (sl.inflight && sl.inflight_cg_target <= done_tgt) {
                        sl.inflight = false;
                        sl.inflight_cg_target = 0ULL;
                    }
                }
            }
        };

        auto quarantine_inflight = [&](TemplateSlot* extra_slot) noexcept {
            if (extra_slot) extra_slot->quarantined = true;
            for (auto& kv : entries_) {
                for (auto& sl : kv.second.slots) {
                    if (sl.inflight) sl.quarantined = true;
                }
            }
            card.reset_recipe_base_trackers();
            if (any_inflight || extra_slot != nullptr) {
                card.mark_poisoned();
                failed_poisoned = true;
            }
        };

        auto drain_on_error = [&]() noexcept {
            if (!any_inflight || failed_poisoned) return;
            if (card.wait_compute_cg(last_target, timeout_ms, nullptr)) {
                clear_completed_up_to(last_target);
                card.reset_recipe_base_trackers();
                inflight_count = 0u;
                any_inflight = false;
            } else {
                quarantine_inflight(nullptr);
            }
        };

        auto wait_target = [&](uint64_t tgt, std::string& werr) -> bool {
            if (!card.wait_compute_cg(tgt, timeout_ms, &werr)) {
                quarantine_inflight(nullptr);
                return false;
            }
            clear_completed_up_to(tgt);
            if (tgt >= last_target) {
                inflight_count = 0u;
                any_inflight = false;
            }
            return true;
        };

        auto dispatch_template = [&](detail::ResidentTemplateKind kind,
                                     uint32_t n_tiles,
                                     const detail::FlashPatchCallParams& pp,
                                     uint32_t* unm_cnt,
                                     uint32_t* sp_cnt,
                                     FlashBuildError& out_err_code,
                                     std::string& out_err_msg) -> bool {
            detail::ResidentTemplateKey key = base_key;
            key.kind    = kind;
            key.n_tiles = n_tiles;

            TemplateEntry* ent = nullptr;
            auto it = entries_.find(key);
            if (it != entries_.end()) {
                touch_lru(key, it->second);
                ent = &it->second;
                ++local.template_hits;
            } else {
                TemplateSlot s0{};
                bool built = build_template_slot(
                    card, cfg, mme_pair, key, desc, s0, out_err_code, out_err_msg);
                // On SCAL pool OOM, evict idle LRU templates (and drain inflight once if needed) & retry.
                while (!built && out_err_code == FlashBuildError::kDescriptorAllocFailed) {
                    if (!evict_one_idle(card)) {
                        if (any_inflight) {
                            std::string werr;
                            if (!wait_target(last_target, werr)) {
                                out_err_code = FlashBuildError::kPrepareChainFailed;
                                out_err_msg = std::move(werr);
                                return false;
                            }
                            if (!evict_one_idle(card)) break;
                        } else {
                            break;
                        }
                    }
                    ++local.template_evictions;
                    out_err_msg.clear();
                    built = build_template_slot(
                        card, cfg, mme_pair, key, desc, s0, out_err_code, out_err_msg);
                }
                if (!built) {
                    return false;
                }
                if (s0.shadow_dev_va == 0ULL) ++local.map_host_fallbacks;
                const uint64_t sb = s0.hbm_bytes;
                while (budget_bytes_ > 0ULL && total_hbm_bytes_ + sb > budget_bytes_) {
                    if (!evict_one_idle(card)) break;
                    ++local.template_evictions;
                }
                TemplateEntry ne{};
                ne.slots.push_back(std::move(s0));
                total_hbm_bytes_ += sb;
                lru_.push_front(key);
                ne.lru_it = lru_.begin();
                auto [ins_it, ok] = entries_.emplace(key, std::move(ne));
                (void)ok;
                ent = &ins_it->second;
                ++local.template_builds;
            }

            // Pick an idle non-quarantined slot; lazily allocate ping-pong slot [1] only when
            // slot [0] is actively inflight and within HBM budget.
            TemplateSlot* chosen = nullptr;
            for (auto& sl : ent->slots) {
                if (!sl.quarantined && !sl.inflight) {
                    chosen = &sl;
                    break;
                }
            }
            if (!chosen && cfg.resident_double_buffer && ent->slots.size() < 2u) {
                const uint64_t est_b = ent->slots[0].hbm_bytes;
                const bool within_budget = (budget_bytes_ == 0ULL) ||
                                           (total_hbm_bytes_ + est_b <= budget_bytes_);
                if (within_budget) {
                    TemplateSlot s1{};
                    FlashBuildError pcode = FlashBuildError::kNone;
                    std::string perr;
                    if (build_template_slot(card, cfg, mme_pair, key, desc, s1, pcode, perr)) {
                        if (s1.shadow_dev_va == 0ULL) ++local.map_host_fallbacks;
                        total_hbm_bytes_ += s1.hbm_bytes;
                        ent->slots.push_back(std::move(s1));
                        chosen = &ent->slots.back();
                        ++local.template_builds;
                        ++local.ping_pong_allocs;
                    } else {
                        // Graceful degradation to single-slot synchronous replay on pool pressure.
                        ++local.single_slot_fallbacks;
                    }
                } else {
                    ++local.single_slot_fallbacks;
                }
            }
            if (!chosen) {
                // Find the earliest inflight non-quarantined slot and wait for it to finish.
                for (auto& sl : ent->slots) {
                    if (!sl.quarantined) {
                        if (!chosen || sl.inflight_cg_target < chosen->inflight_cg_target) {
                            chosen = &sl;
                        }
                    }
                }
                if (!chosen) {
                    out_err_code = FlashBuildError::kPrepareChainFailed;
                    out_err_msg = "All slots for resident FlashAttn template are quarantined";
                    return false;
                }
                if (chosen->inflight) {
                    if (!wait_target(chosen->inflight_cg_target, out_err_msg)) {
                        out_err_code = FlashBuildError::kPrepareChainFailed;
                        return false;
                    }
                }
            }

            // Patch host shadow monotonically engine-major (100% safe: `chosen` is NOT inflight).
            const auto tp0 = std::chrono::steady_clock::now();
            uint64_t min_d = 0ULL, max_d = 0ULL;
            if (!detail::patch_tpc_chain_in_place(
                    chosen->shadow.data(), chosen->shadow.size(),
                    chosen->patch_table, chosen->dirty, pp, scratch_srfs_,
                    min_d, max_d, unm_cnt, sp_cnt, &local)) {
                out_err_code = FlashBuildError::kPrepareChainFailed;
                out_err_msg = "patch_tpc_chain_in_place failed on resident FlashAttn template";
                return false;
            }
            const auto tp1 = std::chrono::steady_clock::now();
            local.patch_cpu_us += std::chrono::duration<double, std::micro>(tp1 - tp0).count();

            // Upload dirty 256B-aligned slice via independent `pdma_tx` (overlaps `compute0`!).
            if (min_d < max_d) {
                const size_t uoff = static_cast<size_t>(min_d & ~255ULL);
                const size_t uend = static_cast<size_t>(
                    std::min<uint64_t>(chosen->shadow.size(), align_up(max_d, 256ULL)));
                const size_t ulen = uend - uoff;
                double pu = 0.0;
                if (!detail::copy_h2d_shadow_slice(
                        card, chosen->ch.tpc_exec_dev_va, chosen->shadow,
                        chosen->shadow_dev_va, uoff, ulen, &pu, &out_err_msg)) {
                    quarantine_inflight(chosen);
                    out_err_code = FlashBuildError::kPrepareChainFailed;
                    return false;
                }
                ++local.pdma_uploads;
                local.pdma_bytes_uploaded += ulen;
                local.pdma_us += pu;
            } else {
                ++local.pdma_skipped_clean;
            }

            // Submit prebuilt 256B CCB packet (unconditionally updates TPC + MME recipe_base0).
            uint64_t tgt = 0ULL;
            double su = 0.0;
            if (!card.submit_compute_ccb(chosen->seg_pkt, &tgt, &su, &out_err_msg)) {
                quarantine_inflight(chosen);
                out_err_code = FlashBuildError::kPrepareChainFailed;
                return false;
            }
            chosen->inflight = true;
            chosen->inflight_cg_target = tgt;
            last_target = tgt;
            any_inflight = true;
            ++inflight_count;
            ++local.segments_replayed;
            local.submit_us += su;

            if (inflight_count >= flush_n) {
                if (!wait_target(last_target, out_err_msg)) {
                    out_err_code = FlashBuildError::kPrepareChainFailed;
                    return false;
                }
            }
            return true;
        };

        const uint32_t n_bq = (cfg.t_q + bq - 1u) / bq;
        const uint32_t n_bk = (t_kv + bk - 1u) / bk;
        uint32_t unm_u32 = 0u, sp_u32 = 0u;
        std::vector<uint32_t> parts;
        parts.reserve(16u);

        for (uint32_t kh = 0u; kh < cfg.h_kv; ++kh) {
            for (uint32_t qb = 0u; qb < n_bq; ++qb) {
                const uint32_t q_start = qb * bq;
                const uint32_t q_last  = std::min(q_start + bq, cfg.t_q) - 1u;
                const bool full_q = (q_start + bq <= cfg.t_q);

                const uint32_t k_max_excl = cfg.causal ? std::min(t_kv, cfg.q_offset + q_last + 1u) : t_kv;
                const uint32_t k_min_incl =
                    (cfg.window_size > 0u && (cfg.q_offset + q_start + 1u) > cfg.window_size)
                        ? (cfg.q_offset + q_start + 1u - cfg.window_size)
                        : 0u;

                uint32_t bk_lo = 0u, bk_hi = 0u;
                if (k_min_incl < k_max_excl) {
                    bk_lo = k_min_incl / bk;
                    bk_hi = (k_max_excl + bk - 1u) / bk;
                }
                const uint32_t n_act = bk_hi - bk_lo;
                local.skipped_tiles += (n_bk - n_act);

                FlashBuildError ecode = FlashBuildError::kNone;
                std::string emsg;
                if (n_act == 0u) {
                    detail::FlashPatchCallParams pp{&desc, &cfg, kh, q_start, q_last, full_q, 0u, true, true};
                    if (!dispatch_template(detail::ResidentTemplateKind::kEmptyTile, 0u,
                                           pp, nullptr, nullptr, ecode, emsg)) {
                        drain_on_error();
                        return finish_fail(ecode, emsg);
                    }
                    ++local.empty_tiles_replayed;
                    continue;
                }

                static const bool fa_inline_q = (std::getenv("BANZ_PF_FA_INLINE_Q") && std::getenv("BANZ_PF_FA_INLINE_Q")[0] == '1');
                if (!fa_inline_q) {
                    // Launch compact 1-op StageQ once per (kh, qb) Q-tile into SRAM `sp.q_buf`.
                    detail::FlashPatchCallParams pp{&desc, &cfg, kh, q_start, q_last, full_q, 0u, false, false};
                    if (!dispatch_template(detail::ResidentTemplateKind::kStageQ, 0u,
                                           pp, nullptr, nullptr, ecode, emsg)) {
                        drain_on_error();
                        return finish_fail(ecode, emsg);
                    }
                }

                // Decompose `n_act` across canonical resident K-loop templates (`{64,32,16,8,4,3,2,1}`).
                detail::decompose_flash_tile_count(n_act, max_tmpl, parts);
                uint32_t sub_lo = bk_lo;
                for (size_t pi = 0u; pi < parts.size(); ++pi) {
                    const uint32_t n = parts[pi];
                    const bool is_first_sub = (pi == 0u);
                    const bool is_last_sub  = (pi + 1u == parts.size());
                    const auto tkind = (fa_inline_q && is_first_sub)
                                           ? detail::ResidentTemplateKind::kKvLoopWithQ
                                           : detail::ResidentTemplateKind::kKvLoop;
                    detail::FlashPatchCallParams pp{
                        &desc, &cfg, kh, q_start, q_last, full_q,
                        sub_lo, is_first_sub, is_last_sub};
                    if (!dispatch_template(tkind, n,
                                           pp, &unm_u32, &sp_u32, ecode, emsg)) {
                        drain_on_error();
                        return finish_fail(ecode, emsg);
                    }
                    local.active_tiles_replayed += n;
                    sub_lo += n;
                }
            }
        }

        card.reset_recipe_base_trackers();
        if (any_inflight) {
            std::string werr;
            if (!wait_target(last_target, werr)) {
                return finish_fail(FlashBuildError::kPrepareChainFailed, werr);
            }
        }

        local.unmasked_tiles     = unm_u32;
        local.single_pass_tiles  = sp_u32;
        local.resident_hbm_bytes = total_hbm_bytes_;
        accumulate_stats(local);
        if (call_stats) *call_stats = local;
        return true;
    }

private:
    struct TemplateSlot {
        ge::PreparedChain             ch{};
        std::vector<uint8_t>          seg_pkt;
        detail::PageAlignedHostBuffer shadow;
        uint64_t                      shadow_dev_va      = 0ULL;
        void*                         owner_scal         = nullptr;
        uint64_t                      owner_instance_id  = 0ULL;
        detail::TpcChainPatchTable    patch_table{};
        detail::TemplateDirtyState    dirty{};
        uint64_t                      hbm_bytes          = 0ULL;
        uint64_t                      inflight_cg_target = 0ULL;
        bool                          inflight           = false;
        bool                          quarantined        = false;
    };

    struct TemplateEntry {
        std::vector<TemplateSlot> slots;
        std::list<detail::ResidentTemplateKey>::iterator lru_it{};
    };

    const detail::MmePairMemoVal& lookup_mme_pair(const ge::MmeDescriptorCache& mme_cache,
                                                  uint32_t m, uint32_t d_head,
                                                  uint32_t bk, ge::MmeDType dt) {
        detail::MmePairMemoKey mk{&mme_cache, mme_cache.size(), m, d_head, bk, static_cast<uint8_t>(dt)};
        auto it = mme_memo_.find(mk);
        if (it != mme_memo_.end()) return it->second;
        return refresh_mme_pair(mme_cache, m, d_head, bk, dt);
    }

    const detail::MmePairMemoVal& refresh_mme_pair(const ge::MmeDescriptorCache& mme_cache,
                                                   uint32_t m, uint32_t d_head,
                                                   uint32_t bk, ge::MmeDType dt) {
        detail::MmePairMemoKey mk{&mme_cache, mme_cache.size(), m, d_head, bk, static_cast<uint8_t>(dt)};
        detail::MmePairMemoVal val{};
        const ge::MmeShapeKey qk{m, d_head, bk, dt, 0u, 1u, ge::MmeDType::FP32, 1u};
        const ge::MmeShapeKey pv{m, bk, d_head, dt, 0u, 0u, ge::MmeDType::FP32, 1u};
        auto qk_opt = mme_cache.lookup(qk);
        auto pv_opt = mme_cache.lookup(pv);
        if (qk_opt.has_value() && pv_opt.has_value()) {
            val.present      = true;
            val.qk_desc_hash = detail::hash_mme_descriptor_template(*qk_opt);
            val.pv_desc_hash = detail::hash_mme_descriptor_template(*pv_opt);
            val.qk_tmpl      = std::move(*qk_opt);
            val.pv_tmpl      = std::move(*pv_opt);
        }
        auto it = mme_memo_.find(mk);
        if (it != mme_memo_.end()) {
            if (it->second.present != val.present ||
                it->second.qk_desc_hash != val.qk_desc_hash ||
                it->second.pv_desc_hash != val.pv_desc_hash) {
                it->second = std::move(val);
            }
            return it->second;
        }
        auto [ins_it, ok] = mme_memo_.emplace(mk, std::move(val));
        (void)ok;
        return ins_it->second;
    }

    void touch_lru(const detail::ResidentTemplateKey& key, TemplateEntry& ent) {
        lru_.erase(ent.lru_it);
        lru_.push_front(key);
        ent.lru_it = lru_.begin();
    }

    void free_slot(ge::DirectScalCard& card, TemplateSlot& sl) noexcept {
        const bool same_ctx = detail::slot_matches_card_context(
            sl.owner_scal, sl.owner_instance_id, card.scal_handle(), card.scal_instance_id());
        if (!sl.quarantined && !sl.inflight && same_ctx) {
            if (sl.shadow_dev_va != 0ULL) {
                card.unmap_host(sl.shadow_dev_va);
                sl.shadow_dev_va = 0ULL;
            }
            card.free_prepared_chain(sl.ch);
            sl.shadow.reset();
        } else {
            // Quarantine (internal #31 P2-7) OR stale SCAL instance after close/reopen
            // (internal P1-1): detach cleanly without calling `unmap_host` or
            // `free_prepared_chain` against a different driver context.
            if (sl.quarantined || sl.inflight || sl.shadow_dev_va != 0ULL) {
                sl.shadow.detach_leaked();
            } else {
                sl.shadow.reset();
            }
            sl.shadow_dev_va = 0ULL;
            sl.ch = ge::PreparedChain{};
        }
        sl.owner_scal = nullptr;
        sl.owner_instance_id = 0ULL;
        sl.seg_pkt.clear();
        sl.patch_table = detail::TpcChainPatchTable{};
        sl.dirty = detail::TemplateDirtyState{};
        if (total_hbm_bytes_ >= sl.hbm_bytes) total_hbm_bytes_ -= sl.hbm_bytes;
        else                                  total_hbm_bytes_ = 0ULL;
        sl.hbm_bytes = 0ULL;
        sl.inflight = false;
        sl.inflight_cg_target = 0ULL;
    }

    void free_entry_slots(ge::DirectScalCard& card, TemplateEntry& ent) noexcept {
        for (auto& sl : ent.slots) free_slot(card, sl);
        ent.slots.clear();
    }

    bool build_template_slot(ge::DirectScalCard& card,
                             const PrefillFlashConfig& cfg,
                             const detail::MmePairMemoVal& mme_pair,
                             const detail::ResidentTemplateKey& key,
                             const detail::FlashResolvedDescriptors& live_desc,
                             TemplateSlot& out_slot,
                             FlashBuildError& err_code,
                             std::string& err_msg) {
        std::vector<ge::ChainOpSpec> ops;
        std::vector<detail::FlashTpcOpMeta> metas;
        const bool is_kv_loop = (key.kind == detail::ResidentTemplateKind::kKvLoop ||
                                 key.kind == detail::ResidentTemplateKind::kKvLoopWithQ);
        const size_t est = is_kv_loop
                               ? (size_t(key.n_tiles) * (cfg.shared_kv ? 5u : 6u) + 5u)
                               : 4u;
        ops.reserve(est);
        metas.reserve(est);

        if (key.kind == detail::ResidentTemplateKind::kStageQ) {
            detail::emit_flash_stage_q_op(ops, &metas, live_desc, cfg, 0u, 0u,
                                          ge::ChainBarrierMode::kNone);
        } else if (key.kind == detail::ResidentTemplateKind::kEmptyTile) {
            detail::emit_flash_empty_tile_ops(ops, &metas, live_desc, cfg, 0u, 0u,
                                              ge::ChainBarrierMode::kNone);
        } else {
            detail::emit_flash_kv_loop_ops(
                ops, &metas, live_desc, cfg, &mme_pair.qk_tmpl, &mme_pair.pv_tmpl,
                /*kh=*/0u, /*q_start=*/0u, /*q_last=*/0u, /*full_q=*/false,
                /*sub_lo=*/0u, key.n_tiles,
                /*include_stage_q=*/(key.kind == detail::ResidentTemplateKind::kKvLoopWithQ),
                /*reset_acc_first=*/true,
                /*finalize_last=*/true,
                ge::ChainBarrierMode::kNone, nullptr, nullptr);
        }

        ge::ChainBuildOptions copts{};
        copts.in_chain_sob_reset    = true;
        copts.use_tpc_auto_signal   = true;
        copts.enable_shadow_preload = true;
        copts.omit_mme_qman_delay   = true;
        copts.initial_cold_icache   = true;
        copts.rotate_single_box_tpc = false;

        ge::PreparedChain ch{};
        if (!card.prepare_chain(ops, ch, copts, &err_msg)) {
            err_code = detail::classify_prepare_chain_error(err_msg);
            return false;
        }
        if (!ch.has_tpc() || ch.tpc_image_bytes == 0u) {
            card.free_prepared_chain(ch);
            err_code = FlashBuildError::kPrepareChainFailed;
            err_msg = "Resident FlashAttn template missing TPC image";
            return false;
        }

        // Build standalone CCB packet with unconditional UPDATE_RECIPE_BASE0 (Pass-7 P0-1).
        std::vector<std::vector<uint8_t>> pkts;
        uint64_t lb_tpc = 0ULL, lb_mme = 0ULL;
        uint32_t ob = 0u;
        if (!detail::append_seg_pkt(card, pkts, ch, key.use_two_grp_barrier, lb_tpc, lb_mme, ob) ||
            pkts.empty()) {
            card.free_prepared_chain(ch);
            err_code = FlashBuildError::kPrepareChainFailed;
            err_msg = "Failed to build resident FlashAttn CCB packet";
            return false;
        }

        detail::PageAlignedHostBuffer shadow;
        if (!shadow.allocate(ch.tpc_image_bytes)) {
            card.free_prepared_chain(ch);
            err_code = FlashBuildError::kPrepareChainFailed;
            err_msg = "Failed to allocate 4 KiB-aligned host shadow buffer";
            return false;
        }
        uint64_t shadow_va = card.map_host(shadow.data(), shadow.alloc_bytes(), nullptr);
        if (!detail::copy_d2h_shadow(card, ch.tpc_exec_dev_va, shadow, shadow_va, &err_msg)) {
            if (shadow_va != 0ULL) card.unmap_host(shadow_va);
            card.free_prepared_chain(ch);
            err_code = FlashBuildError::kPrepareChainFailed;
            return false;
        }

        detail::TpcChainPatchTable pt{};
        if (!detail::scan_tpc_chain_patch_table(
                shadow.data(), shadow.size(),
                ch.tpc_stat_chunks, ch.tpc_eng_off_chunks, key.num_tpc,
                ops, metas, pt, &err_msg)) {
            if (shadow_va != 0ULL) card.unmap_host(shadow_va);
            card.free_prepared_chain(ch);
            err_code = FlashBuildError::kPrepareChainFailed;
            return false;
        }

        out_slot.ch            = std::move(ch);
        out_slot.seg_pkt       = std::move(pkts[0]);
        out_slot.shadow        = std::move(shadow);
        out_slot.shadow_dev_va = shadow_va;
        out_slot.owner_scal        = card.scal_handle();
        out_slot.owner_instance_id = card.scal_instance_id();
        out_slot.patch_table   = std::move(pt);
        out_slot.dirty         = detail::TemplateDirtyState{}; // Forces full initial patch on first replay
        out_slot.hbm_bytes     = uint64_t(out_slot.ch.tpc_image_bytes) + out_slot.ch.mme_image_bytes;
        out_slot.inflight      = false;
        out_slot.quarantined   = false;
        return true;
    }

    void accumulate_stats(const ResidentReplayStats& l) noexcept {
        stats_.template_builds        += l.template_builds;
        stats_.template_hits          += l.template_hits;
        // `stats_.template_evictions` is already incremented inside `evict_one_idle`.
        stats_.ping_pong_allocs       += l.ping_pong_allocs;
        stats_.single_slot_fallbacks  += l.single_slot_fallbacks;
        stats_.map_host_fallbacks     += l.map_host_fallbacks;
        stats_.segments_replayed      += l.segments_replayed;
        stats_.empty_tiles_replayed   += l.empty_tiles_replayed;
        stats_.active_tiles_replayed  += l.active_tiles_replayed;
        stats_.skipped_tiles          += l.skipped_tiles;
        stats_.unmasked_tiles         += l.unmasked_tiles;
        stats_.single_pass_tiles      += l.single_pass_tiles;
        stats_.pdma_uploads           += l.pdma_uploads;
        stats_.pdma_skipped_clean     += l.pdma_skipped_clean;
        stats_.pdma_bytes_uploaded    += l.pdma_bytes_uploaded;
        stats_.tensor_patches_applied += l.tensor_patches_applied;
        stats_.tensor_patches_skipped += l.tensor_patches_skipped;
        stats_.srf_patches_applied    += l.srf_patches_applied;
        stats_.patch_cpu_us           += l.patch_cpu_us;
        stats_.pdma_us                += l.pdma_us;
        stats_.submit_us              += l.submit_us;
        stats_.resident_hbm_bytes      = total_hbm_bytes_;
        stats_.last_error              = FlashBuildError::kNone;
    }

    uint64_t budget_bytes_    = (24ULL << 20);
    uint64_t total_hbm_bytes_ = 0ULL;
    ge::DirectScalCard* owner_card_ = nullptr;
    void*               owner_scal_ = nullptr;
    uint64_t            kernel_epoch_ = 0ULL;
    std::unordered_map<detail::ResidentTemplateKey, TemplateEntry,
                       detail::ResidentTemplateKeyHash> entries_;
    std::list<detail::ResidentTemplateKey> lru_;
    std::unordered_map<detail::MmePairMemoKey, detail::MmePairMemoVal,
                       detail::MmePairMemoKeyHash> mme_memo_;
    std::vector<std::array<uint32_t, detail::kFlashTpcNumSrfs>> scratch_srfs_;
    ResidentReplayStats stats_{};
};

// Convenience wrapper matching `build_prefill_flash_plan` parameter ordering.
inline bool execute_prefill_flash_resident(PrefillFlashTemplateCache& cache,
                                           ge::DirectScalCard& card,
                                           const ge::MmeDescriptorCache& mme_cache,
                                           uint64_t flash_kernel_va,
                                           const PrefillFlashConfig& cfg,
                                           const PrefillFlashBuffers& buf,
                                           uint64_t sram_base,
                                           uint64_t sram_budget,
                                           ResidentReplayStats* call_stats = nullptr,
                                           std::string* err_msg = nullptr,
                                           double timeout_ms = 10000.0) {
    return cache.execute_sync(card, mme_cache, flash_kernel_va, cfg, buf,
                              sram_base, sram_budget, call_stats, err_msg, timeout_ms);
}

// Opt-in router: uses `tmpl_cache` when `cfg.use_resident_template && tmpl_cache != nullptr`,
// otherwise runs legacy `build_prefill_flash_plan` + `execute_sync` + `free`.
inline bool run_prefill_flash_sync(ge::DirectScalCard& card,
                                   const ge::MmeDescriptorCache& mme_cache,
                                   uint64_t flash_kernel_va,
                                   const PrefillFlashConfig& cfg,
                                   const PrefillFlashBuffers& buf,
                                   uint64_t sram_base,
                                   uint64_t sram_budget,
                                   PrefillFlashTemplateCache* tmpl_cache = nullptr,
                                   ResidentReplayStats* call_stats = nullptr,
                                   std::string* err_msg = nullptr,
                                   double timeout_ms = 10000.0) {
    if (cfg.use_resident_template && tmpl_cache != nullptr) {
        return tmpl_cache->execute_sync(card, mme_cache, flash_kernel_va, cfg, buf,
                                        sram_base, sram_budget, call_stats, err_msg, timeout_ms);
    }
    OwnedFlashPlan plan{};
    if (!build_prefill_flash_plan(card, mme_cache, flash_kernel_va, cfg, buf,
                                  sram_base, sram_budget, plan, err_msg)) {
        if (call_stats) call_stats->last_error = plan.last_error;
        return false;
    }
    const bool ok = plan.execute_sync(card, nullptr, err_msg, timeout_ms);
    plan.free(card);
    return ok;
}

// Chunked resident prefill helper for ultra-long sequences (e.g. 64K / 128K / 256K) with bounded
// ~7-15 MiB constant resident HBM regardless of sequence length or layer count.
inline bool run_prefill_flash_chunked_resident_sync(PrefillFlashTemplateCache& cache,
                                                    ge::DirectScalCard& card,
                                                    const ge::MmeDescriptorCache& mme_cache,
                                                    uint64_t flash_kernel_va,
                                                    const PrefillFlashConfig& cfg,
                                                    const PrefillFlashBuffers& buf,
                                                    uint32_t chunk_q,
                                                    uint64_t sram_base,
                                                    uint64_t sram_budget,
                                                    double* total_exec_ms = nullptr,
                                                    ResidentReplayStats* total_stats = nullptr,
                                                    std::string* err_msg = nullptr,
                                                    double timeout_ms = 10000.0) {
    if (cfg.head_major) {
        if (err_msg) *err_msg = "run_prefill_flash_chunked_resident_sync requires token-major [D, H, T] Q/O";
        return false;
    }
    if (cfg.t_q == 0u) {
        if (err_msg) *err_msg = "t_q must be >= 1";
        return false;
    }
    uint32_t t_kv_eff = 0u;
    if (!detail::validate_index_bounds(cfg, t_kv_eff, err_msg)) {
        return false;
    }
    const uint32_t cq = (chunk_q > 0u) ? chunk_q : cfg.t_q;
    double acc_ms = 0.0;
    ResidentReplayStats agg{};
    for (uint32_t q0 = 0u; q0 < cfg.t_q; ) {
        const uint32_t cur_q = std::min(cq, cfg.t_q - q0);
        const uint64_t row_bytes = uint64_t(cfg.h_q) * uint64_t(cfg.d_head) * 2ULL;
        PrefillFlashBuffers sub_buf = buf;
        sub_buf.q_bf16_va   = buf.q_bf16_va   + uint64_t(q0) * row_bytes;
        sub_buf.out_bf16_va = buf.out_bf16_va + uint64_t(q0) * row_bytes;
        if (cfg.write_ml && buf.out_ml_fp32_va != 0ULL) {
            sub_buf.out_ml_fp32_va = buf.out_ml_fp32_va + uint64_t(q0) * uint64_t(cfg.h_q) * 8ULL;
        }
        PrefillFlashConfig sub_cfg = cfg;
        sub_cfg.t_q      = cur_q;
        sub_cfg.t_kv     = t_kv_eff;
        sub_cfg.q_offset = cfg.q_offset + q0;

        ResidentReplayStats cs{};
        const auto t0 = std::chrono::steady_clock::now();
        if (!cache.execute_sync(card, mme_cache, flash_kernel_va, sub_cfg, sub_buf,
                                sram_base, sram_budget, total_stats ? &cs : nullptr,
                                err_msg, timeout_ms)) {
            if (total_stats) {
                agg.last_error = cs.last_error;
                *total_stats = agg;
            }
            return false;
        }
        const auto t1 = std::chrono::steady_clock::now();
        acc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (total_stats) {
            agg.template_builds        += cs.template_builds;
            agg.template_hits          += cs.template_hits;
            agg.template_evictions     += cs.template_evictions;
            agg.ping_pong_allocs       += cs.ping_pong_allocs;
            agg.single_slot_fallbacks  += cs.single_slot_fallbacks;
            agg.segments_replayed      += cs.segments_replayed;
            agg.empty_tiles_replayed   += cs.empty_tiles_replayed;
            agg.active_tiles_replayed  += cs.active_tiles_replayed;
            agg.skipped_tiles          += cs.skipped_tiles;
            agg.unmasked_tiles         += cs.unmasked_tiles;
            agg.single_pass_tiles      += cs.single_pass_tiles;
            agg.pdma_uploads           += cs.pdma_uploads;
            agg.pdma_skipped_clean     += cs.pdma_skipped_clean;
            agg.pdma_bytes_uploaded    += cs.pdma_bytes_uploaded;
            agg.tensor_patches_applied += cs.tensor_patches_applied;
            agg.tensor_patches_skipped += cs.tensor_patches_skipped;
            agg.srf_patches_applied    += cs.srf_patches_applied;
            agg.patch_cpu_us           += cs.patch_cpu_us;
            agg.pdma_us                += cs.pdma_us;
            agg.submit_us              += cs.submit_us;
            agg.resident_hbm_bytes      = cs.resident_hbm_bytes;
        }
        q0 += cur_q;
    }
    if (total_exec_ms) *total_exec_ms = acc_ms;
    if (total_stats) *total_stats = agg;
    return true;
}

// Convenience helper for chunked prefill on ultra-long sequences (e.g. T=32768) with bounded
// SCAL `hbm_shared` descriptor memory: slices `t_q` into `chunk_q` blocks (with `q_offset + q0`)
// and executes sequentially in-place into `[D, H_q, T_q]` (token-major only).
inline bool run_prefill_flash_chunked_sync(ge::DirectScalCard& card,
                                           const ge::MmeDescriptorCache& mme_cache,
                                           uint64_t flash_kernel_va,
                                           const PrefillFlashConfig& cfg,
                                           const PrefillFlashBuffers& buf,
                                           uint32_t chunk_q,
                                           uint64_t sram_base,
                                           uint64_t sram_budget,
                                           double* total_exec_ms = nullptr,
                                           std::string* err_msg = nullptr,
                                           double timeout_ms = 10000.0) {
    if (cfg.head_major) {
        if (err_msg) *err_msg = "run_prefill_flash_chunked_sync requires token-major [D, H, T] Q/O";
        return false;
    }
    if (cfg.t_q == 0u) {
        if (err_msg) *err_msg = "t_q must be >= 1";
        return false;
    }
    uint32_t t_kv_eff = 0u;
    if (!detail::validate_index_bounds(cfg, t_kv_eff, err_msg)) {
        return false;
    }
    uint32_t cq = (chunk_q > 0u) ? chunk_q : cfg.t_q;
    double acc_ms = 0.0;
    for (uint32_t q0 = 0u; q0 < cfg.t_q; ) {
        uint32_t cur_q = std::min(cq, cfg.t_q - q0);
        const uint64_t row_bytes = uint64_t(cfg.h_q) * uint64_t(cfg.d_head) * 2ULL;
        PrefillFlashBuffers sub_buf = buf;
        sub_buf.q_bf16_va   = buf.q_bf16_va   + uint64_t(q0) * row_bytes;
        sub_buf.out_bf16_va = buf.out_bf16_va + uint64_t(q0) * row_bytes;
        if (cfg.write_ml && buf.out_ml_fp32_va != 0ULL) {
            sub_buf.out_ml_fp32_va = buf.out_ml_fp32_va + uint64_t(q0) * uint64_t(cfg.h_q) * 8ULL;
        }

        OwnedFlashPlan plan;
        std::string berr;
        bool built = false;
        while (cur_q >= 1u) {
            PrefillFlashConfig sub_cfg = cfg;
            sub_cfg.t_q      = cur_q;
            sub_cfg.t_kv     = t_kv_eff;
            sub_cfg.q_offset = cfg.q_offset + q0;
            berr.clear();
            if (build_prefill_flash_plan(card, mme_cache, flash_kernel_va, sub_cfg, sub_buf,
                                         sram_base, sram_budget, plan, &berr)) {
                built = true;
                break;
            }
            // Auto-halve chunk size if SCAL `hbm_shared` descriptor pool is full (internal #31 P2-8).
            if (plan.last_error == FlashBuildError::kDescriptorAllocFailed && cur_q > 256u) {
                cur_q = std::max(256u, (cur_q / 2u) & ~127u);
                cq = cur_q;
                continue;
            }
            break;
        }
        if (!built) {
            if (err_msg) *err_msg = berr;
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = plan.execute_sync(card, nullptr, err_msg, timeout_ms);
        const auto t1 = std::chrono::steady_clock::now();
        plan.free(card);
        if (!ok) return false;
        acc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        q0 += cur_q;
    }
    if (total_exec_ms) *total_exec_ms = acc_ms;
    return true;
}

} // namespace banz_mme_flash
