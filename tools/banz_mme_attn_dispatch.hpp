// Copyright 2026 Banz F1 Engine Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Reusable 48 MiB SRAM Ping-Pong + MME Long-Context Attention & Cascade Shared-Prefix
// Attention Dispatcher (`tools/banz_mme_attn_dispatch.hpp`).
//
// Designed for direct inclusion by Wave 2 Qwen4 (`banz_qwen4_tp_runner.cpp`) and GLM-5.3
// (`banz_glm53_runner.cpp`) runners as well as standalone silicon probes.
//
// Key features:
//   - Overlaps 24-TPC paged INT4 (or pure3bit) KV -> 48 MiB SRAM unpack simultaneously with
//     back-to-back Gaudi 2 MME Q@K^T + P@V GEMMs inside re-entrant `ge::PreparedChain`
//     segments (0.636 us direct QMAN SOB+MON+FENCE barriers, 1 outer CCB doorbell).
//   - Zero-hazard buffer plan:
//       * Separate K/V (Qwen4 D=256, GQA): double-buffered K[2], V[2], S[2], P[2], O_tile[2].
//       * Shared latent K==V (GLM-5.3 D=512, absorbed MLA): triple-buffered KV[3] so
//         QK^T(i) + PV(i-1) run back-to-back on MME while TPC unpacks KV(i+1) in parallel!
//   - Supports BOTH BF16 MME (out=FP32, cos >= 0.99999) and FP8_143 MME (out=FP32, 2x smaller
//     SRAM tile footprint, bit-exact 0-ULP INT4->fp8_143 for D=256 g256).
//   - Reads `seq_lens[b]` on device inside every tile for zero-rebuild dynamic decode lengths
//     (including empty seq_len==0, non-multiple tails, and mixed-length batches).
//   - Supports dense paged attention, sparse DSA (`idx_table[K_sparse, B]` with -1 sentinels),
//     optional Q/O-side FWHT-128 (`turboquant_fwht_bf16.o`, zero KV inverse FWHT), and
//     optional 3-bit Lloyd-Max FWHT-128 KV cache (`banz_kv_pure3bit_bf16.o`).
//   - Shared-prefix Cascade Attention:
//       * MME tiled path (`build_cascade_mme_plan`): multiplies ALL B users' queries
//         `Q[B * q_per_kv, D]` against `K_prefix_tile^T[D, TILE]` in ONE SINGLE MME GEMM,
//         runs per-user suffix `[prefix_len, seq_lens[b])`, and merges `(O_pre, ml_pre)` +
//         `(O_suf, ml_suf)` via exact FP32 online softmax.
//       * TPC helper (`make_cascade_prefix_tpc_params`): host-validated descriptor builder
//         for `cascade_prefix_attn_bf16.o` (`kv_is_int4 in {0, 1, 2}`, `normalize_o in {0..3}`).

#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace banz_mme_attn {

// Bit flags matching `kernels/src/banz_mme_attn_tile_bf16.c` exactly.
enum MatFlag : int32_t {
    kFlagSwz          = 1 << 0,
    kFlagDualKv       = 1 << 1,
    kFlagG128         = 1 << 2,
    kFlagFlatScales   = 1 << 3,
    kFlagSparse       = 1 << 4,
    kFlagKScale       = 1 << 5,
    kFlagVScale       = 1 << 6,
    kFlagQScale       = 1 << 7,
    kFlagPFp8         = 1 << 8,
    kFlagFusedMerge   = 1 << 9,
    kFlagResetAcc     = 1 << 10,
    kFlagCascade      = 1 << 11,
    kFlagFinalizeBf16 = 1 << 12,
    kFlagMergeTwo     = 1 << 13,
    kFlagZeroTail     = 1 << 14,
    kFlagExplicitLen  = 1 << 15,
    kFlagSmSplitP1       = 1 << 16,
    kFlagSmSplitP2       = 1 << 17,
    kFlagCausalVerify    = 1 << 18,
    kFlagTokMajorH2Scales = 1 << 19, // 0x80000: 2D [2*spt*blk_toks, num_blks] token-major h_kv==2 vec scales
};

// Bit flags matching `kernels/src/banz_kv_pure3bit_bf16.c` exactly.
enum P3bFlag : int32_t {
    kP3bFwht     = 1 << 0,
    kP3bSignFlip = 1 << 1,
    kP3bLsScale  = 1 << 2,
    kP3bZeroTail = 1 << 3,
    kP3bExplLen  = 1 << 4,
};

enum class KvFormat : uint8_t {
    kInt4Lin  = 0, // Linear interleaved nibbles: byte[j] = q[2j] | (q[2j+1] << 4)
    kInt4Swz  = 1, // Split-halves nibbles:       byte[j] = q[j]  | (q[j+128] << 4)
    kPure3Bit = 2, // 3-bit Lloyd-Max FWHT-128:   8 values packed in 3 bytes + BF16/128 scale
};

inline uint32_t f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline uint64_t align_up(uint64_t v, uint64_t a = 256ULL) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline ge::BlockTpcTensor make_tpc_1d(uint64_t va, ge::TpcTensorDataType dt,
                                      uint32_t d0, bool bypass_l0 = false) noexcept {
    return ge::make_tpc_tensor_2d(va, dt, std::max(1u, d0), 1u, bypass_l0);
}

inline ge::BlockTpcTensor make_tpc_2d(uint64_t va, ge::TpcTensorDataType dt,
                                      uint32_t d0, uint32_t d1, bool bypass_l0 = false) noexcept {
    return ge::make_tpc_tensor_2d(va, dt, std::max(1u, d0), std::max(1u, d1), bypass_l0);
}

inline ge::BlockTpcTensor make_tpc_3d(uint64_t va, ge::TpcTensorDataType dt,
                                      uint32_t d0, uint32_t d1, uint32_t d2,
                                      bool bypass_l0 = false) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(va >> 32);
    const uint32_t s0 = std::max(1u, d0);
    const uint32_t s1 = std::max(1u, d1);
    const uint32_t s2 = std::max(1u, d2);
    const uint32_t last_dim = (s2 > 1u) ? 2u : ((s1 > 1u) ? 1u : 0u);
    t.tensor_config = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8) | (last_dim << 16) |
                      (bypass_l0 ? (1u << 25) : 0u);
    t.dim_0_size = s0; t.dim_0_stride = 1u;
    t.dim_1_size = s1; t.dim_1_stride = s0;
    const uint64_t st2 = uint64_t(s0) * uint64_t(s1);
    t.dim_2_size = s2; t.dim_2_stride = static_cast<uint32_t>(st2 & 0xFFFFFFFFULL);
    t.dim_2_size_stride_high = static_cast<uint32_t>((st2 >> 32) << 16);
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

inline ge::BlockTpcTensor make_tpc_4d_strided(uint64_t va, ge::TpcTensorDataType dt,
                                              uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
                                              uint64_t st1_elem, uint64_t st2_elem,
                                              uint64_t st3_elem,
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
    t.dim_0_size = s0; t.dim_0_stride = 1u;
    t.dim_1_size = s1; t.dim_1_stride = static_cast<uint32_t>(st1_elem & 0xFFFFFFFFULL);
    t.dim_1_size_stride_high = static_cast<uint32_t>((st1_elem >> 32) << 16);
    t.dim_2_size = s2; t.dim_2_stride = static_cast<uint32_t>(st2_elem & 0xFFFFFFFFULL);
    t.dim_2_size_stride_high = static_cast<uint32_t>((st2_elem >> 32) << 16);
    t.dim_3_size = s3; t.dim_3_stride = static_cast<uint32_t>(st3_elem & 0xFFFFFFFFULL);
    t.dim_3_size_stride_high = static_cast<uint32_t>((st3_elem >> 32) << 16);
    t.dim_4_size = 1u; t.dim_4_stride = 0u;
    return t;
}

inline ge::BlockTpcTensor make_tpc_dummy(uint64_t safe_va) noexcept {
    return make_tpc_1d(safe_va, ge::kTpcDtFp32, 1u, false);
}

struct KernelVAs {
    uint64_t tile_helper_va   = 0ULL; // `banz_mme_attn_tile_bf16.o` (required, small_vlm=0)
    uint64_t pure3bit_va      = 0ULL; // `banz_kv_pure3bit_bf16.o`   (optional, for kPure3Bit)
    uint64_t cascade_tpc_va   = 0ULL; // `cascade_prefix_attn_bf16.o`(optional, for TPC cascade)
    uint64_t fwht_va          = 0ULL; // `turboquant_fwht_bf16.o`    (optional, for Q/O FWHT-128)
    uint64_t fast_f8_va       = 0ULL; // `banz_mme_attn_tile_fast_f8.o` (optional, interior FP8 tiles)
    uint64_t q_copy_va        = 0ULL; // `qwen4_hc_ops_bf16.o` (optional, mode 3 BF16 Q remap for h_kv=2)
    uint64_t causal_suffix_va = 0ULL; // Optional future <8 KiB dynamic 8-tok causal suffix kernel
};

struct SramPlan {
    bool     valid = false;
    bool     shared_kv = false;
    bool     is_fp8 = false;
    uint64_t base = 0ULL;
    uint64_t used_bytes = 0ULL;

    uint64_t k_buf[3]{};          // shared_kv uses [0..2]; separate uses [0..1]
    uint64_t v_buf[2]{};          // separate K/V only
    uint64_t k_sc[3]{};           // [TILE] FP32
    uint64_t v_sc[2]{};           // [TILE] FP32
    uint64_t s_buf[2]{};          // [TILE, M] FP32
    uint64_t p_buf[2]{};          // [TILE, M] BF16 or FP8_143
    uint64_t o_tile[2]{};         // [D, M] FP32
    uint64_t ml_tile[3]{};        // [4, M * sm_splits] FP32
    uint64_t ml_part = 0ULL;      // [4, M * sm_splits] FP32 (24-TPC split-column softmax Pass 1 -> Pass 2)
    uint64_t q_rot = 0ULL;        // [D, H_q, B] BF16 (when Q/O FWHT enabled)
    uint64_t q_grp_bf16 = 0ULL;   // [D, q_per_kv, B, H_kv] BF16 (when SharedM64 BF16 h_kv > 1)
    uint64_t q_fp8 = 0ULL;        // [D, H_q, B] FP8_143 (or [D, q_per_kv, B, H_kv] for SharedM64)
    uint64_t q_sc  = 0ULL;        // [H_q, B] FP32 (or H_kv * q_sc_kvh_stride B when h_kv_in > 1)
    uint64_t q_sc_kvh_stride = 0ULL; // 256B-aligned per-KV-head q_sc stride (cacheline isolation)
    uint64_t o_acc = 0ULL;        // [D, H_q, B] FP32
    uint64_t ml_acc = 0ULL;       // [2, H_q, B] FP32
    uint64_t dummy = 0ULL;        // 256 B safe dummy slot

    static SramPlan compute(uint64_t sram_base,
                            uint64_t sram_budget,
                            uint32_t d_head,
                            uint32_t tile_len,
                            uint32_t m_rows,
                            uint32_t h_q,
                            uint32_t batch,
                            bool shared_kv_in,
                            bool is_fp8_in,
                            bool need_q_rot,
                            uint32_t h_kv_in = 1u,
                            bool need_q_grp_bf16 = false) noexcept {
        SramPlan p{};
        p.shared_kv = shared_kv_in;
        p.is_fp8    = is_fp8_in;
        p.base      = align_up(sram_base, 256ULL);
        uint64_t cur = p.base;
        auto alloc = [&](uint64_t n) noexcept -> uint64_t {
            const uint64_t addr = align_up(cur, 256ULL);
            cur = addr + align_up(n, 256ULL);
            return addr;
        };

        const uint64_t kv_elem = is_fp8_in ? 1ULL : 2ULL;
        const uint64_t kv_sz   = uint64_t(tile_len) * uint64_t(d_head) * kv_elem;
        const uint64_t sc_sz   = uint64_t(tile_len) * 4ULL;
        const uint64_t s_sz    = uint64_t(m_rows) * uint64_t(tile_len) * 4ULL;
        const uint64_t p_sz    = uint64_t(m_rows) * uint64_t(tile_len) * kv_elem;
        const uint64_t ot_sz   = uint64_t(m_rows) * uint64_t(d_head) * 4ULL;
        const uint64_t mlt_rows = std::max<uint64_t>(m_rows, 24ULL);
        const uint64_t mlt_sz  = mlt_rows * 4ULL * 4ULL;
        const uint64_t q_tot   = uint64_t(batch) * uint64_t(h_q) * uint64_t(d_head);

        p.dummy = alloc(256ULL);
        if (shared_kv_in) {
            for (int i = 0; i < 3; ++i) p.k_buf[i] = alloc(kv_sz);
            for (int i = 0; i < 3; ++i) p.k_sc[i]  = alloc(sc_sz);
        } else {
            for (int i = 0; i < 2; ++i) p.k_buf[i] = alloc(kv_sz);
            for (int i = 0; i < 2; ++i) p.v_buf[i] = alloc(kv_sz);
            for (int i = 0; i < 2; ++i) p.k_sc[i]  = alloc(sc_sz);
            for (int i = 0; i < 2; ++i) p.v_sc[i]  = alloc(sc_sz);
        }
        for (int i = 0; i < 2; ++i) p.s_buf[i]   = alloc(s_sz);
        for (int i = 0; i < 2; ++i) p.p_buf[i]   = alloc(p_sz);
        for (int i = 0; i < 2; ++i) p.o_tile[i]  = alloc(ot_sz);
        for (int i = 0; i < 3; ++i) p.ml_tile[i] = alloc(mlt_sz);
        p.ml_part = alloc(mlt_sz);
        if (need_q_rot) {
            p.q_rot = alloc(q_tot * 2ULL);
        }
        if (need_q_grp_bf16 && !is_fp8_in && h_kv_in > 1u) {
            p.q_grp_bf16 = alloc(q_tot * 2ULL);
        }
        if (is_fp8_in) {
            p.q_fp8 = alloc(q_tot);
            if (h_kv_in > 1u && (h_q % h_kv_in) == 0u) {
                const uint32_t qpk = h_q / h_kv_in;
                p.q_sc_kvh_stride = align_up(uint64_t(batch) * uint64_t(qpk) * 4ULL, 256ULL);
                p.q_sc = alloc(uint64_t(h_kv_in) * p.q_sc_kvh_stride);
            } else {
                p.q_sc_kvh_stride = 0ULL;
                p.q_sc = alloc(uint64_t(batch) * uint64_t(h_q) * 4ULL);
            }
        }
        p.o_acc  = alloc(q_tot * 4ULL);
        p.ml_acc = alloc(uint64_t(batch) * uint64_t(h_q) * 2ULL * 4ULL);

        p.used_bytes = cur - sram_base;
        p.valid = (p.used_bytes <= sram_budget);
        return p;
    }
};

struct LongCtxConfig {
    uint32_t d_head = 256u;            // 256 (Qwen4) or 512 (GLM-5.3)
    uint32_t h_q = 4u;                 // Query heads per rank
    uint32_t h_kv = 1u;                // KV heads per rank (h_q % h_kv == 0)
    uint32_t batch = 1u;               // Concurrent sequences B
    uint32_t block_tokens = 128u;      // Tokens per physical KV page
    uint32_t num_blocks = 0u;          // Total physical KV pages allocated
    uint32_t max_blocks_per_seq = 0u;  // block_table dim0
    uint32_t max_seq_bucket = 0u;      // Upper bound token count covered by cached chain (or k_sparse)
    uint32_t tok_offset = 0u;          // Starting token offset (0 normal, prefix_len for suffix)
    uint32_t tile_len = 6144u;         // Tile width (multiple of 256, must exist in mme_cache)
    uint32_t group_size = 256u;        // 256 or 128 (ignored for kPure3Bit, which is always 128)
    uint32_t k_sparse = 0u;            // 0 = dense; >0 = sparse idx_table[k_sparse, B]
    float    softmax_scale = 0.0625f;  // 1 / sqrt(D)
    bool     shared_kv = false;        // true for GLM-5.3 absorbed MLA (K == V)
    bool     use_fp8_mme = false;      // true for FP8_143 MME (out=FP32), false for BF16 MME (out=FP32)
    bool     flat_scales = true;       // true when k_scales/v_scales are contiguous along (d0, block_tokens)
    bool     emit_unnormalized = false;// true -> write FP32 out_o + out_ml (skip BF16 finalize)
    bool     explicit_len_mode = false;// true -> use explicit_len instead of reading seq_lens[b]
    uint32_t explicit_len = 0u;
    bool     cascade_shared = false;   // true -> single M = batch * q_per_kv GEMM on seq 0's block_table
    bool     qo_fwht = false;          // true -> forward FWHT-128 on Q, inverse FWHT-128 on out_bf16
    int32_t  fwht_sign_mode = 0;       // 0 = pure FWHT, 1 = pre/post Knuth sign flip (+1/-1)
    bool     zero_tail = true;         // Zero padded KV tail rows (prevents 0*NaN)
    bool     use_two_grp_barrier = true;
    uint32_t max_tiles_per_chain = 64u;// Safe auto-chunking per PreparedChain segment (0 = unchunked)
    KvFormat kv_format = KvFormat::kInt4Swz;
    // [Phase 3 Path A] Opt-in shared-KV M = batch * q_per_kv (M=64 for T=8) with h_kv == 2!
    // Default OFF for 100% backward compatibility with existing callers; strictly <= 4-bit KV!
    bool     allow_shared_m64_hkv2 = false;
    // Optional smaller tile width for Stage-2 suffix in `build_cascade_mme_plan` (0 = inherit tile_len).
    uint32_t suffix_tile_len = 0u;
    // Opt-in compact <16 KiB `banz_mme_attn_tile_fast_f8.o` for strictly full 128-aligned interior tiles.
    bool     use_fast_f8_interior = false;
    // [Phase 3 Path A] Opt-in 2D token-major INT4 KV layout for TP1 `h_kv == 2`:
    // packed `[h0(128B), h1(128B)]` per token (`stride1=256, stride2=128, stride3=block_tokens*256`)
    // and 8 B FP32 scales `[s_h0, s_h1]` (`stride1=2, stride2=1, stride3=block_tokens*2`).
    // Restricted to `d_head == 256 && group_size == 256` (`sc_per_tok == 1`, 8 B scale rows;
    // internal P2-1 fail-closed guard). Clears `kFlagFlatScales` and disables `use_fast_f8_interior`.
    bool     kv_token_major_h2 = false;
    // Opt-in 32-float vectorized scale load (`MAT_FLAG_TOK_MAJOR_H2_SC = 1<<19`, requires updated
    // `banz_mme_attn_tile_bf16.o` ELF + `kv_token_major_h2 == true && h_kv == 2`).
    // Encodes `ks_t`/`vs_t` as contiguous 2D `[2*spt*block_tokens, num_blocks]` FP32 (`l0cd=0`).
    bool     kv_token_major_h2_vec_scales = false;
    // [Wave 4] Opt-in shared M=batch*q_per_kv (M=64) Stage-2 causal verify suffix using
    // `MAT_FLAG_CAUSAL_VERIFY = (1 << 18)` in `banz_mme_attn_tile_bf16.o` Mode 2 softmax.
    // Cuts Stage-2 suffix KV unpacks & MME ops by `batch`x (e.g. 8x: 16 -> 2 tiles for T=8, h_kv=2)
    // while keeping dynamic `seq_lens[0..batch-1]` (must be non-decreasing, e.g. `seq_pos + r + 1`)
    // and 2,048-token cache-key invariance intact. Also supports `explicit_len_mode` (`limit_len + c_grp`).
    bool     use_causal_verify_suffix = false;
};

// Strictly <= 4.0 bits/elem canonical KV policy helper (0 B persistent FP8/BF16 shadow!).
inline constexpr bool is_4bit_kv_policy_compliant(KvFormat fmt) noexcept {
    return fmt == KvFormat::kInt4Lin || fmt == KvFormat::kInt4Swz || fmt == KvFormat::kPure3Bit;
}

// [internal Sweep #3 P2 #11] Causal-verify shared mode unpacks up to `seq_lens[batch - 1]` while Mode 2
// softmax masks each row group `r` to `seq_lens[r]`. Host callers MUST supply non-decreasing,
// non-negative `seq_lens[0..count-1]`; fails closed if violated.
inline bool validate_causal_verify_seq_lens(const int32_t* seq_lens,
                                            uint32_t count,
                                            std::string* err_msg = nullptr) noexcept {
    if (count == 0u) return true;
    if (!seq_lens) {
        if (err_msg) *err_msg = "use_causal_verify_suffix: null host seq_lens pointer";
        return false;
    }
    if (seq_lens[0] < 0) {
        if (err_msg) *err_msg = "use_causal_verify_suffix: negative seq_lens[0]";
        return false;
    }
    for (uint32_t r = 0u; r + 1u < count; ++r) {
        if (seq_lens[r] > seq_lens[r + 1u]) {
            if (err_msg) {
                *err_msg = "use_causal_verify_suffix: seq_lens must be non-decreasing (idx " +
                           std::to_string(r) + ": " + std::to_string(seq_lens[r]) +
                           " > " + std::to_string(seq_lens[r + 1u]) + ")";
            }
            return false;
        }
    }
    return true;
}

struct LongCtxBuffers {
    uint64_t q_bf16_va = 0ULL;       // BF16  [D, H_q, B]
    uint64_t k_packed_va = 0ULL;     // UINT8 [D/2 or 3*D/8, block_tokens, H_kv, num_blocks]
    uint64_t k_scales_va = 0ULL;     // FP32  [D/G, ...] or BF16 [D/128, ...] for kPure3Bit
    uint64_t v_packed_va = 0ULL;     // UINT8 (unread when shared_kv == true)
    uint64_t v_scales_va = 0ULL;     // FP32 / BF16 (unread when shared_kv == true)
    uint64_t block_table_va = 0ULL;  // INT32 [max_blocks_per_seq, B] (or [max_blocks] if cascade_shared)
    uint64_t seq_lens_va = 0ULL;     // INT32 [B]
    uint64_t idx_table_va = 0ULL;    // INT32 [k_sparse, B] (when k_sparse > 0)
    uint64_t out_bf16_va = 0ULL;     // BF16  [D, H_q, B] (when !emit_unnormalized)
    uint64_t out_o_fp32_va = 0ULL;   // Optional override for FP32 [D, H_q, B] (0 -> use SRAM plan)
    uint64_t out_ml_fp32_va = 0ULL;  // Optional override for FP32 [2, H_q, B] (0 -> use SRAM plan)
    const int32_t* host_seq_lens = nullptr; // Optional host shadow of seq_lens[0..B-1] for causal-verify guard
};

struct OwnedAttnPlan {
    std::vector<ge::PreparedChain>      chains;
    std::vector<uint8_t>                ccb_pkt;  // Full multi-barrier CCB (for external batch builders)
    std::vector<std::vector<uint8_t>>   seg_pkts; // 1 outer barrier per pkt (keeps DirectScalCard cg_target exact!)
    SramPlan                            sram{};
    uint32_t                            total_tiles = 0u;
    uint32_t                            outer_barriers = 0u;
    uint32_t                            inner_barriers = 0u;
    uint32_t                            tpc_ops = 0u;
    uint32_t                            mme_ops = 0u;
    uint64_t                            chain_hbm_bytes = 0ULL;
    uint64_t                            out_o_va = 0ULL;
    uint64_t                            out_ml_va = 0ULL;

    void free(ge::DirectScalCard& card) noexcept {
        for (auto& ch : chains) card.free_prepared_chain(ch);
        chains.clear();
        ccb_pkt.clear();
        seg_pkts.clear();
        total_tiles = outer_barriers = inner_barriers = tpc_ops = mme_ops = 0u;
        chain_hbm_bytes = 0ULL;
    }

    bool valid() const noexcept { return !chains.empty() && !seg_pkts.empty(); }

    // Pipelines all single-barrier segment packets back-to-back on compute0 and waits ONCE
    // for the final segment's CG target (100% cg_target-exact when mixed with launch_tpc_sync!).
    bool execute_sync(ge::DirectScalCard& card,
                      double* submit_us = nullptr,
                      std::string* err_msg = nullptr,
                      double timeout_ms = 5000.0) const {
        if (!valid()) {
            if (err_msg) *err_msg = "OwnedAttnPlan is empty";
            return false;
        }
        uint64_t target = 0ULL;
        double tot_sub = 0.0;
        for (const auto& pkt : seg_pkts) {
            double su = 0.0;
            if (!card.submit_compute_ccb(pkt, &target, submit_us ? &su : nullptr, err_msg)) {
                card.reset_recipe_base_trackers();
                return false;
            }
            tot_sub += su;
        }
        // Custom submit_compute_ccb updates hardware RECIPE_BASE0_{TPC,MME}; clear host trackers
        // so any subsequent launch_tpc_sync / launch_prepared_sync re-emits UPDATE_RECIPE_BASE0!
        card.reset_recipe_base_trackers();
        if (submit_us) *submit_us = tot_sub;
        return card.wait_compute_cg(target, timeout_ms, err_msg);
    }
};

namespace detail {

inline void append_chain_to_ccb(ge::DirectScalCard& card,
                                ge::CommandStreamBuilder& ccb,
                                std::vector<std::vector<uint8_t>>& seg_pkts,
                                const ge::PreparedChain& ch,
                                bool use_two_grp,
                                uint64_t& lb_tpc,
                                uint64_t& lb_mme,
                                uint32_t& outer_bars) {
    static constexpr uint8_t kAll[4] = {ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr};
    static constexpr uint8_t kTwo[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};
    const uint32_t fo_inc = card.compute_force_order() ? card.compute_force_order_inc() : 0u;
    const uint16_t two_tgt = static_cast<uint16_t>(card.tpc_completions() + card.mme_completions() + fo_inc);
    const uint16_t all_tgt = card.compute_barrier_target_all();
    const bool two = use_two_grp && (card.tpc_completions() + card.mme_completions() > 0u);
    const uint8_t* grps = two ? kTwo : kAll;
    const uint8_t ngrps = two ? 2u : 4u;
    const uint16_t tgt = two ? two_tgt : all_tgt;
    const uint8_t cg_idx = static_cast<uint8_t>(card.compute_cg_index());

    const bool upd_tpc = ch.has_tpc() && (lb_tpc != ch.tpc_exec_dev_va);
    const bool upd_mme = ch.has_mme() && (lb_mme != ch.mme_exec_dev_va);
    auto emit_into = [&](ge::CommandStreamBuilder& dst) {
        dst.emit_alloc_barrier_v2(cg_idx, tgt, grps, ngrps, true, true, 1u, false);
        if (ch.has_tpc()) {
            if (upd_tpc) {
                const uint8_t g = ge::kScalGroupTpc;
                dst.emit_update_recipe_base0(ch.tpc_exec_dev_va, &g, 1u);
            }
            dst.emit_dispatch_ecb_v3(ge::kScalGroupTpc, ch.tpc_dyn_core_addr, ch.tpc_stat_chunks,
                                     ch.tpc_single_static, true, ch.tpc_eng_off_chunks);
        }
        if (ch.has_mme()) {
            if (upd_mme) {
                const uint8_t g = ge::kScalGroupMme;
                dst.emit_update_recipe_base0(ch.mme_exec_dev_va, &g, 1u);
            }
            dst.emit_dispatch_ecb_v3(ge::kScalGroupMme, ch.mme_dyn_core_addr, ch.mme_stat_chunks,
                                     ch.mme_single_static, true, ch.mme_eng_off_chunks);
        }
        dst.emit_dispatch_barrier(grps, ngrps);
    };
    emit_into(ccb);

    ge::CommandStreamBuilder sc;
    sc.set_command_alignment(card.compute_cmd_align());
    emit_into(sc);
    sc.pad_to_256();
    seg_pkts.push_back(sc.bytes());

    if (upd_tpc) lb_tpc = ch.tpc_exec_dev_va;
    if (upd_mme) lb_mme = ch.mme_exec_dev_va;
    ++outer_bars;
}

inline ge::TpcLaunchParams make_tile_helper_op(uint64_t va,
                                               const std::vector<ge::BlockTpcTensor>& tensors,
                                               int32_t mode,
                                               int32_t flags,
                                               float scale,
                                               int32_t tile_len,
                                               int32_t seq_a,
                                               int32_t start_a,
                                               int32_t seq_b,
                                               int32_t start_b,
                                               int32_t q_per_kv,
                                               int32_t limit_len,
                                               uint32_t g0, uint32_t g1,
                                               uint32_t b0, uint32_t b1) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = va;
    p.tensors = tensors;
    p.srfs = {
        static_cast<uint32_t>(mode),
        static_cast<uint32_t>(flags),
        f32_to_u32(scale),
        static_cast<uint32_t>(tile_len),
        static_cast<uint32_t>(seq_a),
        static_cast<uint32_t>(start_a),
        static_cast<uint32_t>(seq_b),
        static_cast<uint32_t>(start_b),
        static_cast<uint32_t>(q_per_kv),
        static_cast<uint32_t>(limit_len),
    };
    p.grid_size[0] = std::max(1u, g0);
    p.grid_size[1] = std::max(1u, g1);
    p.box_size[0]  = std::max(1u, b0);
    p.box_size[1]  = std::max(1u, b1);
    p.small_vlm    = false;
    return p;
}

inline ge::TpcLaunchParams make_fwht128_op(uint64_t fwht_va, uint64_t in_va, uint64_t out_va,
                                          uint32_t num_rows, uint32_t num_blocks, int32_t sign_mode) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = fwht_va;
    p.tensors = {
        make_tpc_3d(in_va,  ge::kTpcDtBf16, 128u, num_blocks, num_rows, false),
        make_tpc_3d(out_va, ge::kTpcDtBf16, 128u, num_blocks, num_rows, false),
    };
    p.srfs = {num_rows, num_blocks, 128u, static_cast<uint32_t>(sign_mode)};
    p.grid_size[0] = std::max(1u, num_blocks);
    p.grid_size[1] = std::max(1u, num_rows);
    p.box_size[0]  = 1u;
    p.box_size[1]  = 1u;
    p.small_vlm    = false;
    return p;
}

inline ge::TpcLaunchParams make_p3b_unpack_op(uint64_t p3b_va,
                                              uint64_t packed_va,
                                              uint64_t scales_va,
                                              uint64_t out_bf16_va,
                                              uint64_t bt_va,
                                              uint64_t sl_va,
                                              const LongCtxConfig& cfg,
                                              uint32_t bt_cols,
                                              uint32_t b_seq,
                                              uint32_t kv_h,
                                              uint32_t tok_start,
                                              int32_t limit_len) {
    const uint32_t n_grp  = cfg.d_head / 128u;
    const uint32_t p_cols = n_grp * 48u;
    const uint32_t n_chk  = (cfg.tile_len + 15u) / 16u;
    const uint32_t box0   = std::max(1u, (n_chk + 23u) / 24u);
    int32_t pflags = (cfg.zero_tail ? kP3bZeroTail : 0) |
                     (cfg.explicit_len_mode ? kP3bExplLen : 0);
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = p3b_va;
    p.tensors = {
        make_tpc_4d(packed_va,   ge::kTpcDtUint8, p_cols, cfg.block_tokens, cfg.h_kv, cfg.num_blocks, false),
        make_tpc_4d(scales_va,   ge::kTpcDtBf16,  n_grp,  cfg.block_tokens, cfg.h_kv, cfg.num_blocks, false),
        make_tpc_2d(out_bf16_va, ge::kTpcDtBf16,  cfg.d_head, cfg.tile_len, false),
        make_tpc_2d(bt_va,       ge::kTpcDtInt32, cfg.max_blocks_per_seq, bt_cols, false),
        make_tpc_1d(sl_va,       ge::kTpcDtInt32, bt_cols, false),
    };
    const int32_t seq_info = static_cast<int32_t>((b_seq & 0xFFFFu) | ((kv_h & 0xFFFFu) << 16));
    p.srfs = {
        2u, // mode 2: paged_unpack_to_sram
        static_cast<uint32_t>(pflags),
        cfg.tile_len,
        static_cast<uint32_t>(seq_info),
        tok_start,
        static_cast<uint32_t>(limit_len),
    };
    p.grid_size[0] = n_chk;
    p.box_size[0]  = box0;
    p.small_vlm    = false;
    return p;
}

// Compact 7-tensor descriptor for `banz_mme_attn_tile_fast_f8.o` Mode 0 (`unpack_kv_fp8_blk128`).
// Caller MUST verify strictly full, 128-token-aligned interior tile (no partial token tail!).
inline ge::TpcLaunchParams make_fast_f8_unpack_op(uint64_t fast_f8_va,
                                                  const ge::BlockTpcTensor& kp_t,
                                                  const ge::BlockTpcTensor& ks_t,
                                                  uint64_t dst_kv_va,
                                                  uint64_t dst_sc_va,
                                                  const ge::BlockTpcTensor& bt_t,
                                                  const ge::BlockTpcTensor& dum,
                                                  uint32_t tile_len,
                                                  int32_t seq_info,
                                                  uint32_t tok_start) {
    const uint32_t n_blks = tile_len >> 7u;
    const uint32_t box0   = std::max(1u, (n_blks + 23u) / 24u);
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = fast_f8_va;
    p.tensors = {
        kp_t,
        ks_t,
        make_tpc_2d(dst_kv_va, ge::kTpcDtFp8_143, 256u, tile_len, false),
        make_tpc_1d(dst_sc_va, ge::kTpcDtFp32, tile_len, false),
        bt_t,
        dum,
        dum,
    };
    p.srfs = {
        0u,
        tile_len,
        static_cast<uint32_t>(seq_info),
        tok_start >> 7u,
        0u,
        0u,
        0u,
    };
    p.grid_size[0] = std::max(1u, n_blks);
    p.box_size[0]  = box0;
    p.small_vlm    = false;
    return p;
}

// Compact 7-tensor descriptor for `banz_mme_attn_tile_fast_f8.o` Modes 1 & 2 (paired log2 softmax).
// Mode 1 writes log2 partials to `ml_part`; Mode 2 reads `ml_part` and emits natural-log `ml_out`
// `[mg*ln(2), l_split, p_sc, 1.0f]` directly matching stock Mode 3 merge. NEVER mix with stock P1!
inline ge::TpcLaunchParams make_fast_f8_softmax_op(uint64_t fast_f8_va,
                                                   uint32_t mode_1_or_2,
                                                   const ge::BlockTpcTensor& s_t,
                                                   const ge::BlockTpcTensor& ksc_t,
                                                   const ge::BlockTpcTensor& vsc_t,
                                                   const ge::BlockTpcTensor& p_or_dum,
                                                   const ge::BlockTpcTensor& ml_dst,
                                                   const ge::BlockTpcTensor& qsc_t,
                                                   const ge::BlockTpcTensor& mlp_or_dum,
                                                   uint32_t tile_len,
                                                   float softmax_scale,
                                                   uint32_t m_rows,
                                                   uint32_t k_splits,
                                                   uint32_t chunk_256) {
    static constexpr float kLog2E = 1.4426950408889634f;
    const uint32_t b0 = (k_splits > 1u) ? 1u : std::max(1u, (m_rows + 23u) / 24u);
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = fast_f8_va;
    p.tensors = {s_t, ksc_t, vsc_t, p_or_dum, ml_dst, qsc_t, mlp_or_dum};
    p.srfs = {
        mode_1_or_2,
        tile_len,
        0u,
        0u,
        f32_to_u32(softmax_scale * kLog2E),
        k_splits,
        chunk_256,
    };
    p.grid_size[0] = std::max(1u, m_rows);
    p.grid_size[1] = std::max(1u, k_splits);
    p.box_size[0]  = b0;
    p.box_size[1]  = 1u;
    p.small_vlm    = false;
    return p;
}

// 2D BF16 copy using `qwen4_hc_ops_bf16.o` Mode 3 (`repeat4_bf16` with `S = 1`).
// Used only when caller opts into BF16 `allow_shared_m64_hkv2` (`use_fp8_mme == false`).
inline ge::TpcLaunchParams make_bf16_q_copy_op(uint64_t hc_ops_va,
                                               uint64_t src_va,
                                               uint64_t dst_va,
                                               uint64_t dummy_va,
                                               uint32_t d_head,
                                               uint32_t rows) {
    const auto dum_bf = make_tpc_1d(dummy_va, ge::kTpcDtBf16, 16u, false);
    const uint32_t g0 = std::max(1u, d_head / 128u);
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = hc_ops_va;
    p.tensors = {
        make_tpc_2d(src_va, ge::kTpcDtBf16, d_head, rows, false),
        dum_bf,
        dum_bf,
        make_tpc_2d(dst_va, ge::kTpcDtBf16, d_head, rows, false),
    };
    p.srfs = {3u, 1u, f32_to_u32(1.0f)};
    p.grid_size[0] = g0;
    p.grid_size[1] = std::max(1u, rows);
    p.box_size[0]  = g0;
    p.box_size[1]  = std::max(1u, rows); // Single box pinned to explicit TPC `kh` for clean ordering
    p.small_vlm    = false;
    return p;
}

// Pure CPU-testable segment `ChainOpSpec` generator (requires NO `DirectScalCard`!).
// Used by `append_longctx_chains()` and verified exhaustively by CPU-only unit tests (`ACCEL_CNT=0`).
struct BuiltLongCtxSegments {
    std::vector<std::vector<ge::ChainOpSpec>> segments;
    ge::MmeDescriptorTemplate                 qk_tmpl{};
    ge::MmeDescriptorTemplate                 pv_tmpl{};
    uint32_t                                  total_tiles     = 0u;
    uint32_t                                  fast_f8_tiles   = 0u;
    uint32_t                                  stock_tiles     = 0u;
    uint32_t                                  q_remap_ops     = 0u;
    uint32_t                                  m_rows          = 0u;
    uint32_t                                  sm_splits       = 1u;
    uint64_t                                  out_o_va        = 0ULL;
    uint64_t                                  out_ml_va       = 0ULL;
};

inline bool build_longctx_segment_ops(const ge::MmeDescriptorCache& mme_cache,
                                      const KernelVAs& kernels,
                                      const LongCtxConfig& cfg,
                                      const LongCtxBuffers& buf,
                                      const SramPlan& sp,
                                      BuiltLongCtxSegments& out,
                                      std::string* err_msg = nullptr) {
    out = BuiltLongCtxSegments{};
    if (!is_4bit_kv_policy_compliant(cfg.kv_format)) {
        if (err_msg) *err_msg = "KvFormat violates permanent <= 4.0 bits/elem KV policy";
        return false;
    }
    if (kernels.tile_helper_va == 0ULL) {
        if (err_msg) *err_msg = "tile_helper_va is zero";
        return false;
    }
    if ((cfg.d_head != 256u && cfg.d_head != 512u) || cfg.h_q == 0u || cfg.h_kv == 0u ||
        (cfg.h_q % cfg.h_kv) != 0u || cfg.batch == 0u || cfg.tile_len == 0u ||
        (cfg.tile_len & 255u) != 0u) {
        if (err_msg) *err_msg = "Invalid LongCtxConfig geometry";
        return false;
    }
    if (cfg.kv_format == KvFormat::kPure3Bit) {
        if (kernels.pure3bit_va == 0ULL) {
            if (err_msg) *err_msg = "pure3bit_va required for KvFormat::kPure3Bit";
            return false;
        }
        if (cfg.use_fp8_mme || cfg.k_sparse > 0u) {
            if (err_msg) *err_msg = "kPure3Bit currently requires BF16 MME and dense mode";
            return false;
        }
    }
    if (cfg.use_fp8_mme && cfg.group_size != 256u) {
        if (err_msg) *err_msg = "FP8 MME path requires group_size == 256";
        return false;
    }
    if (cfg.kv_token_major_h2) {
        if (cfg.kv_format == KvFormat::kPure3Bit) {
            if (err_msg) *err_msg = "kv_token_major_h2 is not supported with KvFormat::kPure3Bit";
            return false;
        }
        if (cfg.h_kv != 1u && cfg.h_kv != 2u) {
            if (err_msg) *err_msg = "kv_token_major_h2 requires h_kv in {1, 2}";
            return false;
        }
        if (cfg.block_tokens == 0u || cfg.num_blocks == 0u) {
            if (err_msg) *err_msg = "kv_token_major_h2 requires non-zero block_tokens and num_blocks";
            return false;
        }
        // internal P2-1: Qwen4 token-major scale rows are 8 B (`[s_h0, s_h1]`, sc_per_tok == 1).
        // Fail closed on g128 or D=512 (16 B scale rows) to prevent silent stride overrun.
        if (cfg.d_head != 256u || cfg.group_size != 256u) {
            if (err_msg) {
                *err_msg = "kv_token_major_h2 requires d_head == 256 and group_size == 256 "
                           "(sc_per_tok == 1, 8 B scale rows)";
            }
            return false;
        }
    }
    if (cfg.kv_token_major_h2_vec_scales) {
        if (!cfg.kv_token_major_h2) {
            if (err_msg) {
                *err_msg = "kv_token_major_h2_vec_scales requires kv_token_major_h2 == true";
            }
            return false;
        }
        if (cfg.h_kv != 2u) {
            if (err_msg) {
                *err_msg = "kv_token_major_h2_vec_scales requires h_kv == 2";
            }
            return false;
        }
        if (cfg.block_tokens > 0x7FFFFFFFu) {
            if (err_msg) {
                *err_msg = "kv_token_major_h2_vec_scales block_tokens exceeds 2D dim_0 limit";
            }
            return false;
        }
    }
    const bool tok_major_h2 = cfg.kv_token_major_h2 && (cfg.h_kv == 2u);
    const bool tok_major_h2_vec_sc = tok_major_h2 && cfg.kv_token_major_h2_vec_scales;
    const bool eff_flat_scales = cfg.flat_scales && !tok_major_h2;
    const bool shared_hkv2 = cfg.cascade_shared && (cfg.h_kv == 2u) && cfg.allow_shared_m64_hkv2;
    if (cfg.cascade_shared && cfg.h_kv != 1u && !shared_hkv2) {
        if (err_msg) {
            *err_msg = "cascade_shared requires h_kv == 1 (or h_kv == 2 with allow_shared_m64_hkv2=true)";
        }
        return false;
    }
    if (shared_hkv2) {
        if (cfg.use_fp8_mme) {
            const uint32_t qpk = cfg.h_q / cfg.h_kv;
            if (sp.q_sc_kvh_stride < uint64_t(cfg.batch) * uint64_t(qpk) * 4ULL) {
                if (err_msg) {
                    *err_msg = "SharedM64 h_kv==2 FP8 requires SramPlan::compute(..., h_kv_in=2) "
                               "for 256B-isolated per-KV-head q_sc";
                }
                return false;
            }
        } else {
            if (kernels.q_copy_va == 0ULL || sp.q_grp_bf16 == 0ULL) {
                if (err_msg) {
                    *err_msg = "SharedM64 h_kv==2 BF16 requires kernels.q_copy_va and "
                               "SramPlan::compute(..., h_kv_in=2, need_q_grp_bf16=true)";
                }
                return false;
            }
        }
    }
    if (cfg.qo_fwht && kernels.fwht_va == 0ULL) {
        if (err_msg) *err_msg = "fwht_va required when qo_fwht == true";
        return false;
    }
    const bool causal_ver = cfg.use_causal_verify_suffix;
    if (causal_ver) {
        if (!cfg.cascade_shared) {
            if (err_msg) *err_msg = "use_causal_verify_suffix requires cascade_shared == true";
            return false;
        }
        if (cfg.k_sparse > 0u) {
            if (err_msg) *err_msg = "use_causal_verify_suffix is incompatible with sparse k_sparse > 0";
            return false;
        }
        if (cfg.batch < 2u || cfg.batch > 32u) {
            if (err_msg) *err_msg = "use_causal_verify_suffix requires batch in 2..32";
            return false;
        }
        if ((cfg.h_q / cfg.h_kv) == 0u) {
            if (err_msg) *err_msg = "use_causal_verify_suffix requires q_per_kv >= 1";
            return false;
        }
        if (!cfg.explicit_len_mode && buf.seq_lens_va == 0ULL) {
            if (err_msg) *err_msg = "use_causal_verify_suffix requires non-zero seq_lens_va when !explicit_len_mode";
            return false;
        }
        if (!cfg.explicit_len_mode && buf.host_seq_lens != nullptr) {
            if (!validate_causal_verify_seq_lens(buf.host_seq_lens, cfg.batch, err_msg)) {
                return false;
            }
        }
        if (cfg.explicit_len_mode &&
            (uint64_t(cfg.explicit_len) + uint64_t(cfg.batch - 1u) > 0x7FFFFFFFULL)) {
            if (err_msg) *err_msg = "use_causal_verify_suffix explicit_len + (batch - 1) overflows int32";
            return false;
        }
    }

    const uint32_t q_per_kv = cfg.h_q / cfg.h_kv;
    const uint32_t m_rows   = cfg.cascade_shared ? (cfg.batch * q_per_kv) : q_per_kv;
    const ge::MmeDType mme_dt = cfg.use_fp8_mme ? ge::MmeDType::FP8_143 : ge::MmeDType::BF16;

    const ge::MmeShapeKey qk_key{m_rows, cfg.d_head, cfg.tile_len, mme_dt, 0u, 1u, ge::MmeDType::FP32, 1u};
    const ge::MmeShapeKey pv_key{m_rows, cfg.tile_len, cfg.d_head, mme_dt, 0u, 0u, ge::MmeDType::FP32, 1u};
    auto qk_opt = mme_cache.lookup(qk_key);
    auto pv_opt = mme_cache.lookup(pv_key);
    if (!qk_opt.has_value() || !pv_opt.has_value()) {
        if (err_msg) {
            *err_msg = "Missing MME template for M=" + std::to_string(m_rows) +
                       " D=" + std::to_string(cfg.d_head) +
                       " TILE=" + std::to_string(cfg.tile_len) +
                       (cfg.use_fp8_mme ? " FP8_143->FP32" : " BF16->FP32");
        }
        return false;
    }
    out.qk_tmpl = *qk_opt;
    out.pv_tmpl = *pv_opt;
    out.m_rows  = m_rows;

    const uint32_t span = (cfg.k_sparse > 0u)
                              ? cfg.k_sparse
                              : ((cfg.max_seq_bucket > cfg.tok_offset)
                                     ? (cfg.max_seq_bucket - cfg.tok_offset)
                                     : 0u);
    const uint32_t tiles_per_pair = std::max(1u, (span + cfg.tile_len - 1u) / cfg.tile_len);

    struct TileWork {
        uint16_t b;
        uint16_t kv_h;
        uint32_t tok_start;
        bool     is_first;
        bool     is_fast_f8;
    };
    const bool fast_f8_eligible =
        cfg.use_fast_f8_interior && !tok_major_h2 && !causal_ver && (kernels.fast_f8_va != 0ULL) &&
        cfg.use_fp8_mme && (cfg.kv_format == KvFormat::kInt4Swz) &&
        (cfg.d_head == 256u) && (cfg.block_tokens == 128u) &&
        eff_flat_scales && (cfg.k_sparse == 0u) && !cfg.shared_kv &&
        cfg.explicit_len_mode && ((cfg.tile_len & 255u) == 0u);

    std::vector<TileWork> work;
    const uint32_t b_iters = cfg.cascade_shared ? 1u : cfg.batch;
    work.reserve(size_t(b_iters) * cfg.h_kv * tiles_per_pair);
    for (uint32_t b = 0u; b < b_iters; ++b) {
        for (uint32_t kh = 0u; kh < cfg.h_kv; ++kh) {
            for (uint32_t ti = 0u; ti < tiles_per_pair; ++ti) {
                const uint32_t ts = cfg.tok_offset + ti * cfg.tile_len;
                const bool use_ff8 =
                    fast_f8_eligible && ((ts & 127u) == 0u) &&
                    (uint64_t(ts) + uint64_t(cfg.tile_len) <= uint64_t(cfg.explicit_len));
                if (use_ff8) ++out.fast_f8_tiles;
                else ++out.stock_tiles;
                work.push_back(TileWork{
                    static_cast<uint16_t>(b),
                    static_cast<uint16_t>(kh),
                    ts,
                    ti == 0u,
                    use_ff8,
                });
            }
        }
    }

    const uint64_t o_acc_va  = (buf.out_o_fp32_va  != 0ULL) ? buf.out_o_fp32_va  : sp.o_acc;
    const uint64_t ml_acc_va = (buf.out_ml_fp32_va != 0ULL) ? buf.out_ml_fp32_va : sp.ml_acc;
    out.out_o_va  = o_acc_va;
    out.out_ml_va = ml_acc_va;

    const uint32_t n_tiles_d = cfg.d_head / 256u;
    const bool is_swz = (cfg.kv_format == KvFormat::kInt4Swz);
    const bool is_g128 = (cfg.group_size == 128u);
    const uint32_t sc_per_tok = n_tiles_d * (is_g128 ? 2u : 1u);
    const uint32_t bt_cols = cfg.cascade_shared ? 1u : cfg.batch;
    const uint32_t n_chk = (cfg.tile_len + 15u) / 16u;
    const uint32_t unp_box0 = std::max(1u, (n_chk + 23u) / 24u);
    const uint32_t sm_box0  = std::max(1u, (m_rows + 23u) / 24u);
    const ge::BlockTpcTensor dum = make_tpc_dummy(sp.dummy);

    // Crucial: bypass_l0 = false (l0cd = 0) on packed INT4 KV for 256B line coalescing!
    // When `tok_major_h2` is enabled (`kv_token_major_h2 && h_kv == 2`), map 2D token-major
    // UINT8 `[h0(D/2), h1(D/2)]` per token and FP32 `[s_h0, s_h1]` via element-unit 4D strides
    // with `eff_flat_scales = false` (`banz_mme_attn_tile_bf16.c` 4D `mat_sc1` + `v_u8_ld_tnsr_b`).
    const uint32_t half_d = cfg.d_head / 2u;
    const uint64_t vp_va = cfg.shared_kv ? buf.k_packed_va : buf.v_packed_va;
    const uint64_t vs_va = cfg.shared_kv ? buf.k_scales_va : buf.v_scales_va;
    const auto kp_t = tok_major_h2
                          ? make_tpc_4d_strided(buf.k_packed_va, ge::kTpcDtUint8,
                                                half_d, cfg.block_tokens, 2u, cfg.num_blocks,
                                                uint64_t(half_d) * 2ULL,
                                                uint64_t(half_d),
                                                uint64_t(cfg.block_tokens) * uint64_t(half_d) * 2ULL,
                                                false)
                          : make_tpc_4d(buf.k_packed_va, ge::kTpcDtUint8,
                                        half_d, cfg.block_tokens, cfg.h_kv, cfg.num_blocks, false);
    const auto vp_t = tok_major_h2
                          ? make_tpc_4d_strided(vp_va, ge::kTpcDtUint8,
                                                half_d, cfg.block_tokens, 2u, cfg.num_blocks,
                                                uint64_t(half_d) * 2ULL,
                                                uint64_t(half_d),
                                                uint64_t(cfg.block_tokens) * uint64_t(half_d) * 2ULL,
                                                false)
                          : make_tpc_4d(vp_va, ge::kTpcDtUint8,
                                        half_d, cfg.block_tokens, cfg.h_kv, cfg.num_blocks, false);
    const auto ks_t = tok_major_h2_vec_sc
                          ? make_tpc_2d(buf.k_scales_va, ge::kTpcDtFp32,
                                        2u * sc_per_tok * cfg.block_tokens, cfg.num_blocks, false)
                          : (tok_major_h2
                                 ? make_tpc_4d_strided(buf.k_scales_va, ge::kTpcDtFp32,
                                                       sc_per_tok, cfg.block_tokens, 2u, cfg.num_blocks,
                                                       uint64_t(sc_per_tok) * 2ULL,
                                                       uint64_t(sc_per_tok),
                                                       uint64_t(cfg.block_tokens) * uint64_t(sc_per_tok) * 2ULL,
                                                       false)
                                 : (eff_flat_scales
                                        ? make_tpc_3d(buf.k_scales_va, ge::kTpcDtFp32,
                                                      sc_per_tok * cfg.block_tokens, cfg.h_kv, cfg.num_blocks, false)
                                        : make_tpc_4d(buf.k_scales_va, ge::kTpcDtFp32,
                                                      sc_per_tok, cfg.block_tokens, cfg.h_kv, cfg.num_blocks, false)));
    const auto vs_t = tok_major_h2_vec_sc
                          ? make_tpc_2d(vs_va, ge::kTpcDtFp32,
                                        2u * sc_per_tok * cfg.block_tokens, cfg.num_blocks, false)
                          : (tok_major_h2
                                 ? make_tpc_4d_strided(vs_va, ge::kTpcDtFp32,
                                                       sc_per_tok, cfg.block_tokens, 2u, cfg.num_blocks,
                                                       uint64_t(sc_per_tok) * 2ULL,
                                                       uint64_t(sc_per_tok),
                                                       uint64_t(cfg.block_tokens) * uint64_t(sc_per_tok) * 2ULL,
                                                       false)
                                 : (eff_flat_scales
                                        ? make_tpc_3d(vs_va, ge::kTpcDtFp32,
                                                      sc_per_tok * cfg.block_tokens, cfg.h_kv, cfg.num_blocks, false)
                                        : make_tpc_4d(vs_va, ge::kTpcDtFp32,
                                                      sc_per_tok, cfg.block_tokens, cfg.h_kv, cfg.num_blocks, false)));
    const uint32_t sl_cols = (cfg.cascade_shared && !causal_ver) ? 1u : cfg.batch;
    const auto bt_t  = make_tpc_2d(buf.block_table_va, ge::kTpcDtInt32, cfg.max_blocks_per_seq, bt_cols, false);
    const auto sl_t  = (buf.seq_lens_va != 0ULL)
                           ? make_tpc_1d(buf.seq_lens_va, ge::kTpcDtInt32, sl_cols, false)
                           : dum;
    // In causal-verify shared mode (`seq_lens[0..batch-1]` non-decreasing, e.g. `seq_pos + r + 1`),
    // Mode 0/1 unpack decodes up to `seq_lens[batch - 1]` while reading `block_table` row 0 (`b_seq=0`);
    // Mode 2 softmax (`MAT_FLAG_CAUSAL_VERIFY`) then masks each row group `c_grp = r / q_per_kv`
    // strictly to `seq_lens[c_grp]` (or `limit_len + c_grp` when `explicit_len_mode == true`).
    const uint64_t unp_sl_va = (causal_ver && !cfg.explicit_len_mode && buf.seq_lens_va != 0ULL)
                                   ? (buf.seq_lens_va + uint64_t(cfg.batch - 1u) * 4ULL)
                                   : buf.seq_lens_va;
    const auto unp_sl_t = (causal_ver && !cfg.explicit_len_mode && buf.seq_lens_va != 0ULL)
                              ? make_tpc_1d(unp_sl_va, ge::kTpcDtInt32, 1u, false)
                              : sl_t;
    const auto idx_t = (cfg.k_sparse > 0u && buf.idx_table_va != 0ULL)
                           ? make_tpc_2d(buf.idx_table_va, ge::kTpcDtInt32, cfg.k_sparse, cfg.batch, false)
                           : dum;
    const auto o_acc_t  = make_tpc_3d(o_acc_va,  ge::kTpcDtFp32, cfg.d_head, cfg.h_q, cfg.batch, false);
    const auto ml_acc_t = make_tpc_3d(ml_acc_va, ge::kTpcDtFp32, 2u,         cfg.h_q, cfg.batch, false);
    const auto out_bf_t = (buf.out_bf16_va != 0ULL)
                              ? make_tpc_3d(buf.out_bf16_va, ge::kTpcDtBf16, cfg.d_head, cfg.h_q, cfg.batch, false)
                              : dum;

    const int32_t unp_mode = cfg.use_fp8_mme ? 1 : 0;
    const int32_t unp_base_flags =
        (is_swz ? kFlagSwz : 0) |
        (is_g128 ? kFlagG128 : 0) |
        (eff_flat_scales ? kFlagFlatScales : 0) |
        (tok_major_h2_vec_sc ? kFlagTokMajorH2Scales : 0) |
        (cfg.k_sparse > 0u ? kFlagSparse : 0) |
        (cfg.zero_tail ? kFlagZeroTail : 0) |
        (cfg.explicit_len_mode ? kFlagExplicitLen : 0);
    const int32_t limit_val = cfg.explicit_len_mode
                                  ? static_cast<int32_t>(cfg.explicit_len)
                                  : static_cast<int32_t>(cfg.k_sparse);
    const int32_t unp_limit_val = (causal_ver && cfg.explicit_len_mode)
                                      ? static_cast<int32_t>(cfg.explicit_len + (cfg.batch - 1u))
                                      : limit_val;
    const bool fp8_swz_perm = cfg.use_fp8_mme && is_swz && (cfg.d_head == 256u);
    const ge::TpcTensorDataType kv_tpc_dt = cfg.use_fp8_mme ? ge::kTpcDtFp8_143 : ge::kTpcDtBf16;

    const uint64_t q_bf_src   = cfg.qo_fwht ? sp.q_rot : buf.q_bf16_va;
    const uint64_t q_mme_base = cfg.use_fp8_mme ? sp.q_fp8 : (shared_hkv2 ? sp.q_grp_bf16 : q_bf_src);
    const uint64_t q_elem_b   = cfg.use_fp8_mme ? 1ULL : 2ULL;

    auto q_va_for = [&](const TileWork& tw) noexcept -> uint64_t {
        if (cfg.cascade_shared) {
            return q_mme_base + uint64_t(tw.kv_h) * uint64_t(m_rows) * uint64_t(cfg.d_head) * q_elem_b;
        }
        return q_mme_base + (uint64_t(tw.b) * cfg.h_q + uint64_t(tw.kv_h) * q_per_kv) * cfg.d_head * q_elem_b;
    };
    auto qsc_va_for = [&](const TileWork& tw) noexcept -> uint64_t {
        if (!cfg.use_fp8_mme) return sp.dummy;
        if (cfg.cascade_shared) {
            return sp.q_sc + uint64_t(tw.kv_h) * sp.q_sc_kvh_stride;
        }
        return sp.q_sc + (uint64_t(tw.b) * cfg.h_q + uint64_t(tw.kv_h) * q_per_kv) * 4ULL;
    };
    auto pack_seq = [](const TileWork& tw) noexcept -> int32_t {
        return static_cast<int32_t>((uint32_t(tw.b) & 0xFFFFu) | ((uint32_t(tw.kv_h) & 0xFFFFu) << 16));
    };

    auto push_tpc = [](std::vector<ge::ChainOpSpec>& ops, const ge::TpcLaunchParams& tp,
                       ge::ChainBarrierMode wm, bool sig = true,
                       uint8_t flags = 0u, uint8_t start_eng = 0u) {
        ge::ChainOpSpec s{};
        s.engine_group     = ge::kScalGroupTpc;
        s.wait_before      = wm;
        s.signal_after     = sig;
        s.flags            = flags;
        s.tpc_start_engine = start_eng;
        s.tpc              = tp;
        ops.push_back(std::move(s));
    };
    auto push_mme = [](std::vector<ge::ChainOpSpec>& ops, const ge::MmeDescriptorTemplate* tmpl,
                       uint64_t a, uint64_t b, uint64_t c,
                       ge::ChainBarrierMode wm, bool sig = true) {
        ge::ChainOpSpec s{};
        s.engine_group = ge::kScalGroupMme;
        s.wait_before  = wm;
        s.signal_after = sig;
        s.mme_tmpl     = tmpl;
        s.mme_addr_a   = a;
        s.mme_addr_b   = b;
        s.mme_addr_c   = c;
        ops.push_back(std::move(s));
    };

    auto emit_unpack_single = [&](std::vector<ge::ChainOpSpec>& ops, const TileWork& tw,
                                  bool is_v, uint64_t dst_kv, uint64_t dst_sc,
                                  ge::ChainBarrierMode wm) {
        if (cfg.kv_format == KvFormat::kPure3Bit) {
            const uint64_t pva = (is_v && !cfg.shared_kv) ? buf.v_packed_va : buf.k_packed_va;
            const uint64_t sva = (is_v && !cfg.shared_kv) ? buf.v_scales_va : buf.k_scales_va;
            push_tpc(ops, make_p3b_unpack_op(
                              kernels.pure3bit_va, pva, sva, dst_kv,
                              buf.block_table_va, unp_sl_va, cfg, bt_cols,
                              tw.b, tw.kv_h, tw.tok_start, unp_limit_val),
                     wm, true);
            return;
        }
        const auto& pt = (is_v && !cfg.shared_kv) ? vp_t : kp_t;
        const auto& st = (is_v && !cfg.shared_kv) ? vs_t : ks_t;
        if (tw.is_fast_f8) {
            push_tpc(ops, make_fast_f8_unpack_op(
                              kernels.fast_f8_va, pt, st, dst_kv, dst_sc, bt_t, dum,
                              cfg.tile_len, pack_seq(tw), tw.tok_start),
                     wm, true);
            return;
        }
        const auto out_t = make_tpc_2d(dst_kv, kv_tpc_dt, cfg.d_head, cfg.tile_len, false);
        const auto osc_t = make_tpc_1d(dst_sc, ge::kTpcDtFp32, cfg.tile_len, false);
        push_tpc(ops, make_tile_helper_op(
                          kernels.tile_helper_va,
                          {pt, st, out_t, osc_t, dum, dum, dum, dum, bt_t, unp_sl_t, idx_t},
                          unp_mode, unp_base_flags, 0.0f,
                          static_cast<int32_t>(cfg.tile_len),
                          pack_seq(tw), static_cast<int32_t>(tw.tok_start),
                          0, 0, static_cast<int32_t>(q_per_kv), unp_limit_val,
                          n_chk, 1u, unp_box0, 1u),
                 wm, true);
    };

    auto emit_unpack_dual = [&](std::vector<ge::ChainOpSpec>& ops,
                                const TileWork& tw_k, uint64_t dst_k, uint64_t dst_ks,
                                const TileWork& tw_v, uint64_t dst_v, uint64_t dst_vs,
                                ge::ChainBarrierMode wm) {
        emit_unpack_single(ops, tw_k, false, dst_k, dst_ks, wm);
        emit_unpack_single(ops, tw_v, true,  dst_v, dst_vs, ge::ChainBarrierMode::kNone);
    };

    const uint32_t sm_splits =
        (m_rows <= 8u && cfg.tile_len >= (cfg.use_fp8_mme ? 8192u : 12288u))
            ? std::min<uint32_t>(6u, 24u / m_rows)
            : 1u;
    const uint32_t sm_chunk =
        (sm_splits > 1u) ? ((((cfg.tile_len + sm_splits - 1u) / sm_splits) + 255u) & ~255u) : cfg.tile_len;
    out.sm_splits = sm_splits;

    auto emit_softmax = [&](std::vector<ge::ChainOpSpec>& ops,
                            const TileWork& tw_cur,
                            uint64_t s_va, uint64_t ksc_va, uint64_t vsc_va,
                            uint64_t p_va, uint64_t ml_out_va,
                            ge::ChainBarrierMode wm) {
        const auto s_t   = make_tpc_2d(s_va,      ge::kTpcDtFp32, cfg.tile_len, m_rows, false);
        const auto ksc_t = make_tpc_1d(ksc_va,    ge::kTpcDtFp32, cfg.tile_len, false);
        const auto vsc_t = make_tpc_1d(vsc_va,    ge::kTpcDtFp32, cfg.tile_len, false);
        const auto p_t   = make_tpc_2d(p_va,      kv_tpc_dt,      cfg.tile_len, m_rows, false);
        const auto mlo_t = make_tpc_2d(ml_out_va, ge::kTpcDtFp32, 4u,           m_rows * sm_splits, false);
        const auto mlp_t = make_tpc_2d(sp.ml_part,ge::kTpcDtFp32, 4u,           m_rows * sm_splits, false);
        const auto qsc_t = cfg.use_fp8_mme
                               ? make_tpc_1d(qsc_va_for(tw_cur), ge::kTpcDtFp32, m_rows, false)
                               : dum;
        if (tw_cur.is_fast_f8) {
            // Paired log2-space P1 + P2 from `banz_mme_attn_tile_fast_f8.o` (never mixed with stock!).
            push_tpc(ops, make_fast_f8_softmax_op(
                              kernels.fast_f8_va, 1u, s_t, ksc_t, vsc_t, dum, mlp_t, qsc_t, dum,
                              cfg.tile_len, cfg.softmax_scale, m_rows, sm_splits, sm_chunk),
                     wm, true);
            push_tpc(ops, make_fast_f8_softmax_op(
                              kernels.fast_f8_va, 2u, s_t, ksc_t, vsc_t, p_t, mlo_t, qsc_t, mlp_t,
                              cfg.tile_len, cfg.softmax_scale, m_rows, sm_splits, sm_chunk),
                     ge::ChainBarrierMode::kWaitTpc, true);
            return;
        }
        const int32_t sflags =
            (cfg.k_sparse > 0u ? kFlagSparse : 0) |
            (cfg.use_fp8_mme ? (kFlagKScale | kFlagVScale | kFlagQScale | kFlagPFp8) : 0) |
            (cfg.cascade_shared ? kFlagCascade : 0) |
            (causal_ver ? kFlagCausalVerify : 0) |
            (cfg.explicit_len_mode ? kFlagExplicitLen : 0);
        if (sm_splits > 1u) {
            push_tpc(ops, make_tile_helper_op(
                              kernels.tile_helper_va,
                              {s_t, ksc_t, vsc_t, p_t, mlp_t, qsc_t, dum, dum, dum, sl_t, dum},
                              2, sflags | kFlagSmSplitP1, cfg.softmax_scale,
                              static_cast<int32_t>(cfg.tile_len),
                              pack_seq(tw_cur), static_cast<int32_t>(tw_cur.tok_start),
                              static_cast<int32_t>(sm_splits), static_cast<int32_t>(sm_chunk),
                              static_cast<int32_t>(q_per_kv), limit_val,
                              m_rows, sm_splits, 1u, 1u),
                     wm, true);
            push_tpc(ops, make_tile_helper_op(
                              kernels.tile_helper_va,
                              {s_t, ksc_t, vsc_t, p_t, mlo_t, qsc_t, mlp_t, dum, dum, sl_t, dum},
                              2, sflags | kFlagSmSplitP2, cfg.softmax_scale,
                              static_cast<int32_t>(cfg.tile_len),
                              pack_seq(tw_cur), static_cast<int32_t>(tw_cur.tok_start),
                              static_cast<int32_t>(sm_splits), static_cast<int32_t>(sm_chunk),
                              static_cast<int32_t>(q_per_kv), limit_val,
                              m_rows, sm_splits, 1u, 1u),
                     ge::ChainBarrierMode::kWaitTpc, true);
        } else {
            push_tpc(ops, make_tile_helper_op(
                              kernels.tile_helper_va,
                              {s_t, ksc_t, vsc_t, p_t, mlo_t, qsc_t, dum, dum, dum, sl_t, dum},
                              2, sflags, cfg.softmax_scale,
                              static_cast<int32_t>(cfg.tile_len),
                              pack_seq(tw_cur), static_cast<int32_t>(tw_cur.tok_start),
                              1, static_cast<int32_t>(cfg.tile_len),
                              static_cast<int32_t>(q_per_kv), limit_val,
                              m_rows, 1u, sm_box0, 1u),
                     wm, true);
        }
    };

    auto emit_merge_tile = [&](std::vector<ge::ChainOpSpec>& ops,
                               const TileWork& tw, uint64_t ot_va, uint64_t mlt_va,
                               bool finalize_now, ge::ChainBarrierMode wm) {
        int32_t mflags =
            (tw.is_first ? kFlagResetAcc : 0) |
            (cfg.cascade_shared ? kFlagCascade : 0) |
            (finalize_now ? kFlagFinalizeBf16 : 0) |
            ((finalize_now && fp8_swz_perm) ? kFlagSwz : 0);
        const auto ot_t  = make_tpc_2d(ot_va,  ge::kTpcDtFp32, cfg.d_head, m_rows, false);
        const auto mlt_t = make_tpc_2d(mlt_va, ge::kTpcDtFp32, 4u,         m_rows * sm_splits, false);
        push_tpc(ops, make_tile_helper_op(
                          kernels.tile_helper_va,
                          {ot_t, mlt_t, o_acc_t, ml_acc_t,
                           finalize_now ? out_bf_t : dum,
                           dum, dum, dum, dum, dum, dum},
                          3, mflags, 0.0f, 1,
                          pack_seq(tw), 0, 0, 0, static_cast<int32_t>(q_per_kv),
                          static_cast<int32_t>(sm_splits),
                          m_rows, 1u, sm_box0, 1u),
                 wm, true);
    };

    const size_t total_n = work.size();
    const size_t chunk_lim = (cfg.max_tiles_per_chain == 0u) ? total_n : size_t(cfg.max_tiles_per_chain);
    for (size_t seg_st = 0u; seg_st < total_n; seg_st += chunk_lim) {
        const size_t seg_en = std::min(total_n, seg_st + chunk_lim);
        const size_t n = seg_en - seg_st;
        std::vector<ge::ChainOpSpec> ops;
        ops.reserve(n * 5u + (shared_hkv2 ? (cfg.batch * cfg.h_kv + 8u) : 8u));

        // Segment 0 setup: optional forward Q FWHT-128 + Q quant / h_kv==2 SharedM64 head-group remap.
        bool prev_tpc = false;
        if (seg_st == 0u) {
            if (cfg.qo_fwht) {
                const uint32_t nblk = (cfg.d_head / 128u) * cfg.h_q;
                const int32_t sm = (cfg.fwht_sign_mode > 0) ? 1 : 0;
                push_tpc(ops, make_fwht128_op(kernels.fwht_va, buf.q_bf16_va, sp.q_rot,
                                              cfg.batch, nblk, sm),
                         ge::ChainBarrierMode::kNone, true);
                prev_tpc = true;
            }
            if (shared_hkv2) {
                // Remap interleaved Q[D, H_q=16, B] -> kv-grouped [D, q_per_kv=8, B, H_kv=2].
                // Pin each KV head `kh` exclusively to TPC engine `kh` so all B slices of `kh`
                // execute strictly in-order on one TPC (256B-isolated `q_sc` cachelines!) while
                // `kh=0` (TPC 0) and `kh=1` (TPC 1) execute simultaneously in parallel (~1.2 us)!
                const ge::ChainBarrierMode grp_wait =
                    prev_tpc ? ge::ChainBarrierMode::kWaitTpc : ge::ChainBarrierMode::kNone;
                bool first_op = true;
                for (uint32_t kh = 0u; kh < cfg.h_kv; ++kh) {
                    for (uint32_t b = 0u; b < cfg.batch; ++b) {
                        const uint64_t src_va =
                            q_bf_src + (uint64_t(b) * cfg.h_q + uint64_t(kh) * q_per_kv) * cfg.d_head * 2ULL;
                        const uint8_t op_flags = static_cast<uint8_t>(
                            ge::kChainOpExplicitTpcStart | (first_op ? 0u : ge::kChainOpSameGroupAsPrev));
                        const ge::ChainBarrierMode wm = (b == 0u) ? grp_wait : ge::ChainBarrierMode::kNone;
                        if (cfg.use_fp8_mme) {
                            const uint64_t dst_va =
                                sp.q_fp8 + (uint64_t(kh) * m_rows + uint64_t(b) * q_per_kv) * cfg.d_head;
                            const uint64_t sc_va =
                                sp.q_sc + uint64_t(kh) * sp.q_sc_kvh_stride + uint64_t(b) * q_per_kv * 4ULL;
                            const auto qin_t  = make_tpc_2d(src_va, ge::kTpcDtBf16,    cfg.d_head, q_per_kv, false);
                            const auto qout_t = make_tpc_2d(dst_va, ge::kTpcDtFp8_143, cfg.d_head, q_per_kv, false);
                            const auto qsc_t  = make_tpc_1d(sc_va,  ge::kTpcDtFp32,    q_per_kv, false);
                            push_tpc(ops, make_tile_helper_op(
                                              kernels.tile_helper_va,
                                              {qin_t, qout_t, qsc_t, dum, dum, dum, dum, dum, dum, dum, dum},
                                              4, fp8_swz_perm ? kFlagSwz : 0, 0.0f, 0,
                                              0, 0, 0, 0, 0, 0,
                                              q_per_kv, 1u, q_per_kv, 1u),
                                     wm, true, op_flags, static_cast<uint8_t>(kh));
                        } else {
                            const uint64_t dst_va =
                                sp.q_grp_bf16 + (uint64_t(kh) * m_rows + uint64_t(b) * q_per_kv) * cfg.d_head * 2ULL;
                            push_tpc(ops, make_bf16_q_copy_op(
                                              kernels.q_copy_va, src_va, dst_va, sp.dummy, cfg.d_head, q_per_kv),
                                     wm, true, op_flags, static_cast<uint8_t>(kh));
                        }
                        first_op = false;
                        ++out.q_remap_ops;
                    }
                }
                prev_tpc = true;
            } else if (cfg.use_fp8_mme) {
                const uint32_t tot_q = cfg.batch * cfg.h_q;
                const uint32_t qbox  = std::max(1u, (tot_q + 23u) / 24u);
                const auto qin_t  = make_tpc_2d(q_bf_src, ge::kTpcDtBf16,    cfg.d_head, tot_q, false);
                const auto qout_t = make_tpc_2d(sp.q_fp8, ge::kTpcDtFp8_143, cfg.d_head, tot_q, false);
                const auto qsc_t  = make_tpc_1d(sp.q_sc,  ge::kTpcDtFp32,    tot_q, false);
                push_tpc(ops, make_tile_helper_op(
                                  kernels.tile_helper_va,
                                  {qin_t, qout_t, qsc_t, dum, dum, dum, dum, dum, dum, dum, dum},
                                  4, fp8_swz_perm ? kFlagSwz : 0, 0.0f, 0,
                                  0, 0, 0, 0, 0, 0,
                                  tot_q, 1u, qbox, 1u),
                         prev_tpc ? ge::ChainBarrierMode::kWaitTpc : ge::ChainBarrierMode::kNone,
                         true);
                prev_tpc = true;
            }
        }

        // Prologue: unpack K (or shared KV) for tile 0 of this segment into slot 0.
        emit_unpack_single(ops, work[seg_st], false, sp.k_buf[0], sp.k_sc[0],
                           prev_tpc ? ge::ChainBarrierMode::kWaitTpc : ge::ChainBarrierMode::kNone);

        // Main 2-phase pipelined tile loop (`i = 0 .. n-1`).
        for (size_t i = 0u; i < n; ++i) {
            const TileWork& tw = work[seg_st + i];
            const size_t s_cur = i & 1u;
            const size_t s_alt = s_cur ^ 1u;
            const size_t ml_c  = i % 3u;
            const size_t kv_c  = cfg.shared_kv ? (i % 3u) : s_cur;
            const size_t kv_n  = cfg.shared_kv ? ((i + 1u) % 3u) : s_alt;
            const size_t kv_p  = cfg.shared_kv ? ((i + 2u) % 3u) : s_alt;

            // Phase 1a: MME QK^T(i) [kWaitTpc]
            push_mme(ops, &out.qk_tmpl, q_va_for(tw), sp.k_buf[kv_c], sp.s_buf[s_cur],
                     ge::ChainBarrierMode::kWaitTpc, true);

            // Phase 1b: MME PV(i-1) [kNone -> 0-gap back-to-back with QK^T(i)!]
            if (i >= 1u) {
                const uint64_t v_src = cfg.shared_kv ? sp.k_buf[kv_p] : sp.v_buf[s_alt];
                push_mme(ops, &out.pv_tmpl, sp.p_buf[s_alt], v_src, sp.o_tile[s_alt],
                         ge::ChainBarrierMode::kNone, true);
            }

            // Phase 1c: TPC unpack [kWaitTpc -> runs 100% in parallel with QK^T(i) + PV(i-1)!]
            bool p1_had_tpc = false;
            if (cfg.shared_kv) {
                if (i + 1u < n) {
                    emit_unpack_single(ops, work[seg_st + i + 1u], false,
                                       sp.k_buf[kv_n], sp.k_sc[kv_n],
                                       ge::ChainBarrierMode::kWaitTpc);
                    p1_had_tpc = true;
                }
            } else {
                if (i + 1u < n) {
                    emit_unpack_dual(ops,
                                     work[seg_st + i + 1u], sp.k_buf[s_alt], sp.k_sc[s_alt],
                                     tw,                    sp.v_buf[s_cur], sp.v_sc[s_cur],
                                     ge::ChainBarrierMode::kWaitTpc);
                    p1_had_tpc = true;
                } else {
                    emit_unpack_single(ops, tw, true, sp.v_buf[s_cur], sp.v_sc[s_cur],
                                       ge::ChainBarrierMode::kWaitTpc);
                    p1_had_tpc = true;
                }
            }

            // Phase 1d: Merge O_tile(i-2) right inside Phase 1 (also overlapped with QK^T + PV!).
            if (i >= 2u) {
                emit_merge_tile(ops, work[seg_st + i - 2u],
                                sp.o_tile[s_cur], sp.ml_tile[(i + 1u) % 3u],
                                false,
                                p1_had_tpc ? ge::ChainBarrierMode::kNone
                                           : ge::ChainBarrierMode::kWaitTpc);
            }

            // Phase 2: TPC softmax(i) [kWaitAll]
            const uint64_t vsc_va = cfg.shared_kv ? sp.k_sc[kv_c] : sp.v_sc[s_cur];
            emit_softmax(ops, tw,
                         sp.s_buf[s_cur], sp.k_sc[kv_c], vsc_va,
                         sp.p_buf[s_cur], sp.ml_tile[ml_c],
                         ge::ChainBarrierMode::kWaitAll);
        }

        // Epilogue: PV(n-1) [kWaitTpc] || merge_o(n-2) [kWaitTpc], then merge_o(n-1) [kWaitAll].
        const size_t last = n - 1u;
        const size_t s_last = last & 1u;
        const size_t kv_last = cfg.shared_kv ? (last % 3u) : s_last;
        const uint64_t v_last = cfg.shared_kv ? sp.k_buf[kv_last] : sp.v_buf[s_last];
        push_mme(ops, &out.pv_tmpl, sp.p_buf[s_last], v_last, sp.o_tile[s_last],
                 ge::ChainBarrierMode::kWaitTpc, true);
        if (n >= 2u) {
            const size_t prev = n - 2u;
            emit_merge_tile(ops, work[seg_st + prev],
                            sp.o_tile[prev & 1u], sp.ml_tile[prev % 3u],
                            false, ge::ChainBarrierMode::kWaitTpc);
        }
        emit_merge_tile(ops, work[seg_st + last],
                        sp.o_tile[s_last], sp.ml_tile[last % 3u],
                        false, ge::ChainBarrierMode::kWaitAll);

        // Last segment: finalize BF16 (unless emit_unnormalized) + optional inverse O FWHT-128.
        if (seg_en == total_n && !cfg.emit_unnormalized) {
            push_tpc(ops, make_tile_helper_op(
                              kernels.tile_helper_va,
                              {dum, dum, o_acc_t, ml_acc_t, out_bf_t, dum, dum, dum, dum, dum, dum},
                              3, kFlagFinalizeBf16 | (fp8_swz_perm ? kFlagSwz : 0),
                              0.0f, 0, 0, 0, 0, 0, 0, 0,
                              cfg.h_q, cfg.batch, 1u, 1u),
                     ge::ChainBarrierMode::kWaitTpc, true);
            if (cfg.qo_fwht) {
                const uint32_t nblk = (cfg.d_head / 128u) * cfg.h_q;
                const int32_t sm = (cfg.fwht_sign_mode > 0) ? -1 : 0;
                push_tpc(ops, make_fwht128_op(kernels.fwht_va, buf.out_bf16_va, buf.out_bf16_va,
                                              cfg.batch, nblk, sm),
                         ge::ChainBarrierMode::kWaitTpc, true);
            }
        }
        out.segments.push_back(std::move(ops));
    }

    out.total_tiles = static_cast<uint32_t>(total_n);
    return true;
}

// Single source of truth for Stage-3 online-softmax `(O_pre, ml_pre) + (O_suf, ml_suf)` merge
// (+ optional FP32 unnormalized output routing on t5/t6 or BF16 finalize & inverse FWHT-128).
// Shared verbatim by both `build_cascade_mme_plan` and `plan_shared_m64_verify_ops`.
inline void build_cascade_stage3_ops(const KernelVAs& kernels,
                                     const LongCtxConfig& base_cfg,
                                     const LongCtxBuffers& buf,
                                     uint64_t dummy_va,
                                     uint64_t o_pre_va,
                                     uint64_t ml_pre_va,
                                     uint64_t o_suf_va,
                                     uint64_t ml_suf_va,
                                     bool fp8_swz_perm,
                                     std::vector<ge::ChainOpSpec>& out_ops,
                                     uint64_t& out_fin_o_va,
                                     uint64_t& out_fin_ml_va) {
    out_ops.clear();
    const auto dum   = make_tpc_dummy(dummy_va);
    const auto op_t  = make_tpc_3d(o_pre_va,  ge::kTpcDtFp32, base_cfg.d_head, base_cfg.h_q, base_cfg.batch, false);
    const auto mlp_t = make_tpc_3d(ml_pre_va, ge::kTpcDtFp32, 2u,              base_cfg.h_q, base_cfg.batch, false);
    const auto os_t  = make_tpc_3d(o_suf_va,  ge::kTpcDtFp32, base_cfg.d_head, base_cfg.h_q, base_cfg.batch, false);
    const auto mls_t = make_tpc_3d(ml_suf_va, ge::kTpcDtFp32, 2u,              base_cfg.h_q, base_cfg.batch, false);
    const auto obf_t = make_tpc_3d(buf.out_bf16_va, ge::kTpcDtBf16, base_cfg.d_head, base_cfg.h_q, base_cfg.batch, false);
    const uint64_t fin_o  = (buf.out_o_fp32_va  != 0ULL) ? buf.out_o_fp32_va  : o_pre_va;
    const uint64_t fin_ml = (buf.out_ml_fp32_va != 0ULL) ? buf.out_ml_fp32_va : ml_pre_va;
    const auto fo_t  = make_tpc_3d(fin_o,  ge::kTpcDtFp32, base_cfg.d_head, base_cfg.h_q, base_cfg.batch, false);
    const auto fml_t = make_tpc_3d(fin_ml, ge::kTpcDtFp32, 2u,              base_cfg.h_q, base_cfg.batch, false);

    const int32_t mflags = kFlagMergeTwo |
                           (base_cfg.emit_unnormalized ? 0 : kFlagFinalizeBf16) |
                           ((!base_cfg.emit_unnormalized && fp8_swz_perm) ? kFlagSwz : 0);
    ge::ChainOpSpec ms{};
    ms.engine_group = ge::kScalGroupTpc;
    ms.wait_before  = ge::ChainBarrierMode::kNone;
    ms.signal_after = true;
    ms.tpc = make_tile_helper_op(
        kernels.tile_helper_va,
        {op_t, mlp_t, os_t, mls_t, base_cfg.emit_unnormalized ? dum : obf_t,
         base_cfg.emit_unnormalized ? fo_t : dum,
         base_cfg.emit_unnormalized ? fml_t : dum,
         dum, dum, dum, dum},
        3, mflags, 0.0f, 0, 0, 0, 0, 0, 0, 0,
        base_cfg.h_q, base_cfg.batch, 1u, 1u);
    out_ops.push_back(std::move(ms));

    if (!base_cfg.emit_unnormalized && base_cfg.qo_fwht) {
        ge::ChainOpSpec fo{};
        fo.engine_group = ge::kScalGroupTpc;
        fo.wait_before  = ge::ChainBarrierMode::kWaitTpc;
        fo.signal_after = true;
        const uint32_t nblk = (base_cfg.d_head / 128u) * base_cfg.h_q;
        const int32_t sm = (base_cfg.fwht_sign_mode > 0) ? -1 : 0;
        fo.tpc = make_fwht128_op(kernels.fwht_va, buf.out_bf16_va, buf.out_bf16_va,
                                 base_cfg.batch, nblk, sm);
        out_ops.push_back(std::move(fo));
    }

    out_fin_o_va  = fin_o;
    out_fin_ml_va = fin_ml;
}

} // namespace detail

// Emit `ChainOpSpec` stream for a single contiguous tile range, using the proven
// zero-hazard 2-phase schedule:
//   Phase 1: MME QK^T(i) [kWaitTpc] + MME PV(i-1) [kNone]  ||  TPC unpack(i+1) [kWaitTpc]
//   Phase 2: TPC softmax(i) + fused merge_o(i-2) [kWaitAll]
inline bool append_longctx_chains(ge::DirectScalCard& card,
                                  const ge::MmeDescriptorCache& mme_cache,
                                  const KernelVAs& kernels,
                                  const LongCtxConfig& cfg,
                                  const LongCtxBuffers& buf,
                                  const SramPlan& sp,
                                  ge::CommandStreamBuilder& ccb,
                                  uint64_t& lb_tpc,
                                  uint64_t& lb_mme,
                                  OwnedAttnPlan& out,
                                  std::string* err_msg = nullptr) {
    detail::BuiltLongCtxSegments built{};
    if (!detail::build_longctx_segment_ops(mme_cache, kernels, cfg, buf, sp, built, err_msg)) {
        return false;
    }
    out.out_o_va  = built.out_o_va;
    out.out_ml_va = built.out_ml_va;

    ge::ChainBuildOptions copts{};
    copts.in_chain_sob_reset    = true;
    copts.use_tpc_auto_signal   = true;
    copts.enable_shadow_preload = true;
    copts.omit_mme_qman_delay   = true;
    copts.initial_cold_icache   = true;

    for (const auto& ops : built.segments) {
        ge::PreparedChain ch{};
        if (!card.prepare_chain(ops, ch, copts, err_msg)) {
            out.free(card);
            return false;
        }
        detail::append_chain_to_ccb(card, ccb, out.seg_pkts, ch, cfg.use_two_grp_barrier,
                                    lb_tpc, lb_mme, out.outer_barriers);
        out.inner_barriers  += ch.barrier_count;
        out.tpc_ops         += ch.tpc_op_count;
        out.mme_ops         += ch.mme_op_count;
        out.chain_hbm_bytes += uint64_t(ch.tpc_image_bytes) + ch.mme_image_bytes;
        out.chains.push_back(std::move(ch));
    }

    out.total_tiles += built.total_tiles;
    return !ccb.has_error();
}

// Build complete standalone cached MME long-context attention plan inside a caller SRAM window.
inline bool build_mme_longctx_plan(ge::DirectScalCard& card,
                                   const ge::MmeDescriptorCache& mme_cache,
                                   const KernelVAs& kernels,
                                   const LongCtxConfig& cfg,
                                   const LongCtxBuffers& buf,
                                   uint64_t sram_base,
                                   uint64_t sram_budget,
                                   OwnedAttnPlan& out,
                                   std::string* err_msg = nullptr) {
    out.free(card);
    if (cfg.h_kv == 0u || (cfg.h_q % cfg.h_kv) != 0u) {
        if (err_msg) *err_msg = "Invalid h_q / h_kv";
        return false;
    }
    const uint32_t q_per_kv = cfg.h_q / cfg.h_kv;
    const uint32_t m_rows   = cfg.cascade_shared ? (cfg.batch * q_per_kv) : q_per_kv;
    const uint32_t hkv_sram = (cfg.cascade_shared && cfg.h_kv > 1u && cfg.allow_shared_m64_hkv2)
                                  ? cfg.h_kv
                                  : 1u;
    const bool need_qgrp_bf = (hkv_sram > 1u) && !cfg.use_fp8_mme;
    const SramPlan sp = SramPlan::compute(sram_base, sram_budget, cfg.d_head, cfg.tile_len,
                                          m_rows, cfg.h_q, cfg.batch, cfg.shared_kv,
                                          cfg.use_fp8_mme, cfg.qo_fwht, hkv_sram, need_qgrp_bf);
    if (!sp.valid) {
        if (err_msg) {
            *err_msg = "SRAM budget exceeded: need " + std::to_string(sp.used_bytes) +
                       " B, budget " + std::to_string(sram_budget) + " B";
        }
        return false;
    }
    out.sram = sp;

    ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(card.compute_cmd_align());
    uint64_t lb_tpc = 0ULL, lb_mme = 0ULL;
    if (!append_longctx_chains(card, mme_cache, kernels, cfg, buf, sp, ccb, lb_tpc, lb_mme, out, err_msg)) {
        out.free(card);
        return false;
    }
    ccb.pad_to_256();
    if (ccb.has_error()) {
        out.free(card);
        if (err_msg) *err_msg = "CCB overflow";
        return false;
    }
    out.ccb_pkt = ccb.bytes();
    return true;
}

// Build complete MME Cascade Shared-Prefix + Per-User Unique Suffix + Exact Online-Softmax Merge
// plan inside ONE cached CCB doorbell!
// Reads shared prefix `[0, prefix_len)` ONCE across all B users via `Q[B*H_q, D] @ K_prefix^T`,
// then reads each user's unique suffix `[prefix_len, seq_lens[b])`, and merges `(O_pre, ml_pre)`
// with `(O_suf, ml_suf)` -> `out_bf16[D, H_q, B]`.
inline bool build_cascade_mme_plan(ge::DirectScalCard& card,
                                   const ge::MmeDescriptorCache& mme_cache,
                                   const KernelVAs& kernels,
                                   const LongCtxConfig& base_cfg,
                                   uint32_t prefix_len,
                                   uint64_t prefix_bt_va,
                                   uint32_t prefix_max_blocks,
                                   const LongCtxBuffers& buf,
                                   uint64_t sram_base,
                                   uint64_t sram_budget,
                                   OwnedAttnPlan& out,
                                   std::string* err_msg = nullptr) {
    out.free(card);
    if (!is_4bit_kv_policy_compliant(base_cfg.kv_format)) {
        if (err_msg) *err_msg = "KvFormat violates permanent <= 4.0 bits/elem KV policy";
        return false;
    }
    const bool shared_hkv2 = (base_cfg.h_kv == 2u) && base_cfg.allow_shared_m64_hkv2;
    if (base_cfg.h_kv != 1u && !shared_hkv2) {
        if (err_msg) {
            *err_msg = "build_cascade_mme_plan requires h_kv == 1 "
                       "(or h_kv == 2 with allow_shared_m64_hkv2=true)";
        }
        return false;
    }
    if (base_cfg.h_kv == 0u || base_cfg.h_q == 0u ||
        (base_cfg.h_q % base_cfg.h_kv) != 0u || base_cfg.batch == 0u) {
        if (err_msg) *err_msg = "Invalid h_q / h_kv / batch in build_cascade_mme_plan";
        return false;
    }
    if (base_cfg.use_causal_verify_suffix && base_cfg.k_sparse > 0u) {
        if (err_msg) *err_msg = "use_causal_verify_suffix is incompatible with sparse k_sparse > 0";
        return false;
    }
    const uint32_t eff_suf_tile =
        (base_cfg.suffix_tile_len > 0u) ? base_cfg.suffix_tile_len : base_cfg.tile_len;
    if ((eff_suf_tile & 255u) != 0u || eff_suf_tile > base_cfg.tile_len) {
        if (err_msg) {
            *err_msg = "suffix_tile_len must be a non-zero multiple of 256 and <= tile_len";
        }
        return false;
    }
    // Reserve second accumulator pair (o_pre, ml_pre) + (o_suf, ml_suf) at front of SRAM window.
    const uint64_t o_sz  = align_up(uint64_t(base_cfg.batch) * base_cfg.h_q * base_cfg.d_head * 4ULL);
    const uint64_t ml_sz = align_up(uint64_t(base_cfg.batch) * base_cfg.h_q * 2ULL * 4ULL);
    const uint64_t o_pre_va  = align_up(sram_base, 256ULL);
    const uint64_t ml_pre_va = o_pre_va + o_sz;
    const uint64_t o_suf_va  = ml_pre_va + ml_sz;
    const uint64_t ml_suf_va = o_suf_va + o_sz;
    const uint64_t sub_base  = ml_suf_va + ml_sz;
    if (sub_base - sram_base >= sram_budget) {
        if (err_msg) *err_msg = "SRAM budget too small for cascade accumulators";
        return false;
    }
    const uint64_t sub_budget = sram_budget - (sub_base - sram_base);

    const uint32_t q_per_kv = base_cfg.h_q / base_cfg.h_kv;
    const uint32_t m_pre    = base_cfg.batch * q_per_kv;
    const uint32_t hkv_sram = shared_hkv2 ? base_cfg.h_kv : 1u;
    const bool need_qgrp_bf = shared_hkv2 && !base_cfg.use_fp8_mme;
    const SramPlan sp_pre = SramPlan::compute(sub_base, sub_budget, base_cfg.d_head, base_cfg.tile_len,
                                              m_pre, base_cfg.h_q, base_cfg.batch,
                                              base_cfg.shared_kv, base_cfg.use_fp8_mme, base_cfg.qo_fwht,
                                              hkv_sram, need_qgrp_bf);
    if (!sp_pre.valid) {
        if (err_msg) {
            *err_msg = "SRAM budget exceeded for cascade prefix (need " +
                       std::to_string((sub_base - sram_base) + sp_pre.used_bytes) + " B)";
        }
        return false;
    }
    out.sram = sp_pre;
    out.sram.used_bytes = (sub_base - sram_base) + sp_pre.used_bytes;

    ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(card.compute_cmd_align());
    uint64_t lb_tpc = 0ULL, lb_mme = 0ULL;

    const bool has_prefix = (prefix_len > 0u);
    const bool has_suffix = (base_cfg.max_seq_bucket > prefix_len);
    const bool fp8_swz_perm =
        base_cfg.use_fp8_mme && (base_cfg.kv_format == KvFormat::kInt4Swz) && (base_cfg.d_head == 256u);

    // Stage 1: Shared prefix (reads prefix KV ONCE across all B users!).
    if (has_prefix) {
        LongCtxConfig pcfg = base_cfg;
        pcfg.cascade_shared           = true;
        pcfg.use_causal_verify_suffix = false; // Prefix [0, prefix_len) is shared uniformly by all rows.
        pcfg.explicit_len_mode        = true;
        pcfg.explicit_len             = prefix_len;
        pcfg.max_seq_bucket           = prefix_len;
        pcfg.tok_offset               = 0u;
        pcfg.max_blocks_per_seq       = prefix_max_blocks;
        pcfg.emit_unnormalized        = has_suffix || base_cfg.emit_unnormalized;

        LongCtxBuffers pbuf = buf;
        pbuf.block_table_va = prefix_bt_va;
        pbuf.out_o_fp32_va  = (has_suffix || buf.out_o_fp32_va == 0ULL) ? o_pre_va : buf.out_o_fp32_va;
        pbuf.out_ml_fp32_va = (has_suffix || buf.out_ml_fp32_va == 0ULL) ? ml_pre_va : buf.out_ml_fp32_va;

        if (!append_longctx_chains(card, mme_cache, kernels, pcfg, pbuf, sp_pre,
                                   ccb, lb_tpc, lb_mme, out, err_msg)) {
            out.free(card);
            return false;
        }
    }

    // Stage 2: Unique per-user (or shared M=batch*q_per_kv causal-verify) suffix `[prefix_len, seq_lens[b])`.
    // Uses identical `use_fp8_mme` and `kv_format` so Stage-1 & Stage-2 share identical D-lane order!
    if (has_suffix) {
        const bool cver_suf = base_cfg.use_causal_verify_suffix;
        LongCtxConfig scfg = base_cfg;
        scfg.cascade_shared           = cver_suf;
        scfg.use_causal_verify_suffix = cver_suf;
        scfg.explicit_len_mode        = false;
        scfg.use_fast_f8_interior     = false; // dynamic per-row seq_lens causal clipping requires stock ELF
        scfg.tile_len                 = eff_suf_tile;
        scfg.tok_offset               = prefix_len;
        scfg.emit_unnormalized        = has_prefix || base_cfg.emit_unnormalized;
        // Reuse already-rotated Q from Stage 1 when both prefix & suffix run!
        const bool reuse_q_rot = has_prefix && base_cfg.qo_fwht;
        if (reuse_q_rot) scfg.qo_fwht = false;

        LongCtxBuffers sbuf = buf;
        if (reuse_q_rot) sbuf.q_bf16_va = sp_pre.q_rot;
        sbuf.out_o_fp32_va  = (has_prefix || buf.out_o_fp32_va == 0ULL) ? o_suf_va : buf.out_o_fp32_va;
        sbuf.out_ml_fp32_va = (has_prefix || buf.out_ml_fp32_va == 0ULL) ? ml_suf_va : buf.out_ml_fp32_va;

        if (!append_longctx_chains(card, mme_cache, kernels, scfg, sbuf, sp_pre,
                                   ccb, lb_tpc, lb_mme, out, err_msg)) {
            out.free(card);
            return false;
        }
    }

    // Stage 3: Exact online-softmax `(O_pre, ml_pre) + (O_suf, ml_suf)` merge + optional finalize & inv-FWHT.
    if (has_prefix && has_suffix) {
        std::vector<ge::ChainOpSpec> mops;
        uint64_t fin_o = 0ULL;
        uint64_t fin_ml = 0ULL;
        detail::build_cascade_stage3_ops(kernels, base_cfg, buf, sp_pre.dummy,
                                         o_pre_va, ml_pre_va, o_suf_va, ml_suf_va,
                                         fp8_swz_perm, mops, fin_o, fin_ml);

        ge::ChainBuildOptions copts{};
        copts.in_chain_sob_reset = true;
        ge::PreparedChain mch{};
        if (!card.prepare_chain(mops, mch, copts, err_msg)) {
            out.free(card);
            return false;
        }
        detail::append_chain_to_ccb(card, ccb, out.seg_pkts, mch, base_cfg.use_two_grp_barrier,
                                    lb_tpc, lb_mme, out.outer_barriers);
        out.inner_barriers  += mch.barrier_count;
        out.tpc_ops         += mch.tpc_op_count;
        out.chain_hbm_bytes += uint64_t(mch.tpc_image_bytes);
        out.chains.push_back(std::move(mch));
        out.out_o_va  = fin_o;
        out.out_ml_va = fin_ml;
    }

    ccb.pad_to_256();
    if (ccb.has_error()) {
        out.free(card);
        if (err_msg) *err_msg = "Cascade CCB overflow";
        return false;
    }
    out.ccb_pkt = ccb.bytes();
    return true;
}

// ============================================================================
// [Phase 3 Path A] SharedM64 (`h_kv == 2` / `h_kv == 1`) Causal T=8 Verify Helpers
//   - Cuts 256K DFlash2 T=8 KV HBM traffic by 8x (`11.073 -> 1.384 GB/step`).
//   - Shrinks 10L SCAL `hbm_shared` ECB from `183.77 MiB` -> `33.11 MiB` prefix (+`10.9 MiB`
//     zero-new-ELF suffix = `44.2 MiB` total, or `33.5 MiB` w/ `fast_f8`), fitting 10/10 layers!
//   - 100% strictly <= 4-bit canonical KV policy compliant (`0 B` persistent FP8/BF16 KV shadow!).
//   - Zero new Synapse MME forge templates needed (uses baked M=64 T=16384 + M=8 T=4096 FP8).
// ============================================================================

struct SharedM64VerifyTilePick {
    bool     valid            = false;
    bool     use_fp8_mme      = false;
    uint32_t prefix_tile_len  = 0u; // e.g. 16384 for FP8 in 34 MiB SRAM window
    uint32_t suffix_tile_len  = 0u; // e.g. 4096 for FP8 (2048 for BF16)
    uint32_t m_prefix         = 0u; // rows * (h_q / h_kv) == 64 for T=8, h_q=16, h_kv=2
    uint32_t m_suffix         = 0u; // h_q / h_kv == 8
    uint64_t sram_used_bytes  = 0ULL;
};

// Picks the fastest baked `(prefix_tile_len, suffix_tile_len)` pair for `SharedM64` causal verify
// that fits inside `sram_budget` (incl. `2 * (o_sz + ml_sz)` cascade accumulator header and
// 256B-isolated per-KV-head `q_sc`). Prefers `T=16384` FP8 (`26.80 MiB <= 34 MiB`) + `T=4096` suffix.
inline SharedM64VerifyTilePick pick_shared_m64_verify_tiles(
    const ge::MmeDescriptorCache& mme_cache,
    uint64_t sram_base,
    uint64_t sram_budget,
    uint32_t d_head,
    uint32_t h_q,
    uint32_t h_kv,
    uint32_t verify_rows,
    bool prefer_fp8 = true,
    bool allow_bf16_fallback = false,
    bool need_q_rot = false,
    uint32_t forced_prefix_tile = 0u,
    uint32_t forced_suffix_tile = 0u,
    bool causal_verify_suffix = false) noexcept {
    SharedM64VerifyTilePick res{};
    if ((h_kv != 1u && h_kv != 2u) || h_q == 0u || (h_q % h_kv) != 0u ||
        verify_rows < 2u || verify_rows > 32u || sram_base == 0ULL || sram_budget == 0ULL) {
        return res;
    }
    const uint32_t q_per_kv = h_q / h_kv;
    const uint32_t m_pre    = verify_rows * q_per_kv;
    const uint32_t m_suf    = causal_verify_suffix ? m_pre : q_per_kv;
    const uint64_t o_sz     = align_up(uint64_t(verify_rows) * h_q * d_head * 4ULL);
    const uint64_t ml_sz    = align_up(uint64_t(verify_rows) * h_q * 2ULL * 4ULL);
    const uint64_t hdr_base = align_up(sram_base, 256ULL);
    const uint64_t sub_base = hdr_base + 2ULL * (o_sz + ml_sz);
    if (sub_base - sram_base >= sram_budget) return res;
    const uint64_t sub_budget = sram_budget - (sub_base - sram_base);

    auto has_pair = [&](uint32_t m, uint32_t tile, ge::MmeDType dt) noexcept -> bool {
        const ge::MmeShapeKey qk{m, d_head, tile, dt, 0u, 1u, ge::MmeDType::FP32, 1u};
        const ge::MmeShapeKey pv{m, tile, d_head, dt, 0u, 0u, ge::MmeDType::FP32, 1u};
        return mme_cache.lookup(qk).has_value() && mme_cache.lookup(pv).has_value();
    };

    auto try_dtype = [&](bool is_fp8) noexcept -> bool {
        const ge::MmeDType dt = is_fp8 ? ge::MmeDType::FP8_143 : ge::MmeDType::BF16;
        static constexpr uint32_t kPreFp8[]  = {32768u, 24576u, 16384u, 12288u, 8192u, 4096u};
        static constexpr uint32_t kPreBf16[] = {16384u, 12288u, 8192u, 6144u, 4096u};
        static constexpr uint32_t kSufFp8[]  = {4096u, 6144u, 8192u, 12288u, 16384u, 24576u, 32768u};
        static constexpr uint32_t kSufBf16[] = {2048u, 3072u, 4096u, 6144u, 8192u, 12288u, 16384u};

        const uint32_t* pre_list = is_fp8 ? kPreFp8 : kPreBf16;
        const size_t    pre_n    = is_fp8 ? std::size(kPreFp8) : std::size(kPreBf16);
        const uint32_t* suf_list = is_fp8 ? kSufFp8 : kSufBf16;
        const size_t    suf_n    = is_fp8 ? std::size(kSufFp8) : std::size(kSufBf16);

        const uint32_t hkv_sram = (h_kv > 1u) ? h_kv : 1u;
        const bool need_qgrp_bf = (h_kv > 1u) && !is_fp8;

        auto pick_pre = [&](uint32_t p_tile) noexcept -> bool {
            if (p_tile == 0u || (p_tile & 255u) != 0u) return false;
            if (!has_pair(m_pre, p_tile, dt)) return false;
            const SramPlan sp = SramPlan::compute(
                sub_base, sub_budget, d_head, p_tile, m_pre, h_q, verify_rows,
                /*shared_kv=*/false, is_fp8, need_q_rot, hkv_sram, need_qgrp_bf);
            if (!sp.valid) return false;

            auto try_suf = [&](uint32_t s_tile) noexcept -> bool {
                if (s_tile == 0u || (s_tile & 255u) != 0u || s_tile > p_tile) return false;
                if (!has_pair(m_suf, s_tile, dt)) return false;
                res.valid           = true;
                res.use_fp8_mme     = is_fp8;
                res.prefix_tile_len = p_tile;
                res.suffix_tile_len = s_tile;
                res.m_prefix        = m_pre;
                res.m_suffix        = m_suf;
                res.sram_used_bytes = (sub_base - sram_base) + sp.used_bytes;
                return true;
            };
            if (forced_suffix_tile > 0u) return try_suf(forced_suffix_tile);
            for (size_t j = 0u; j < suf_n; ++j) {
                if (try_suf(suf_list[j])) return true;
            }
            return false;
        };

        if (forced_prefix_tile > 0u) return pick_pre(forced_prefix_tile);
        for (size_t i = 0u; i < pre_n; ++i) {
            if (pick_pre(pre_list[i])) return true;
        }
        return false;
    };

    if (prefer_fp8) {
        if (try_dtype(true)) return res;
        if (allow_bf16_fallback) (void)try_dtype(false);
    } else {
        if (allow_bf16_fallback && try_dtype(false)) return res;
        (void)try_dtype(true);
    }
    return res;
}

// Zero-rebuild, zero-clipping causal prefix/suffix partition for single-sequence `T`-row verify.
// Uses stride `half_suf = suffix_tile_len / 2` (2048 for FP8 T_suf=4096), which:
//   1. Divides 4096, 16384, 32768, 65536, 131072, and 262144 EXACTLY (`prefix_len == seq_pos`!).
//   2. Guarantees `rem = seq_pos - prefix_len` in `[0, half_suf - 1]`, so `rem + verify_rows <= suffix_tile_len`
//      for EVERY `seq_pos >= 0` (100% of positions fit in EXACTLY 1 suffix tile, ZERO clipped tokens!).
//   3. Keeps `(prefix_len, suffix_max_bucket)` constant for `half_suf` (2,048) generated tokens!
//   4. Every row `r in 0..verify_rows-1` attends to `[0, prefix_len)` (shared M=64 prefix) UNION
//      `[prefix_len, seq_pos + r]` (causal suffix via `seq_lens[r] = seq_pos + r + 1`), zero future leakage!
struct SharedM64VerifySplit {
    bool     valid              = false;
    bool     has_prefix         = false;
    uint32_t seq_pos            = 0u;
    uint32_t verify_rows        = 0u;
    uint32_t prefix_tile_len    = 0u;
    uint32_t suffix_tile_len    = 0u;
    uint32_t prefix_stride      = 0u; // half_suf (zero-rebuild stability window)
    uint32_t prefix_len         = 0u; // Exact shared prefix length (always 128-tok block aligned)
    uint32_t prefix_bucket      = 0u; // ceil(prefix_len / prefix_tile_len) * prefix_tile_len
    uint32_t prefix_tiles_kvh   = 0u; // prefix_bucket / prefix_tile_len
    uint32_t prefix_full_tiles  = 0u; // floor(prefix_len / prefix_tile_len) (safe for fast_f8!)
    uint32_t suffix_start       = 0u; // == prefix_len
    uint32_t suffix_max_bucket  = 0u; // == prefix_len + suffix_tile_len (always >= seq_pos + verify_rows!)
    uint32_t suffix_tiles_pair  = 1u; // Always 1 when verify_rows <= suffix_tile_len / 2
};

inline SharedM64VerifySplit compute_shared_m64_verify_split(uint32_t seq_pos,
                                                            uint32_t verify_rows,
                                                            uint32_t prefix_tile_len,
                                                            uint32_t suffix_tile_len) noexcept {
    SharedM64VerifySplit s{};
    if (verify_rows == 0u || verify_rows > 32u ||
        prefix_tile_len == 0u || (prefix_tile_len & 255u) != 0u ||
        suffix_tile_len < 256u || (suffix_tile_len & 255u) != 0u ||
        suffix_tile_len > prefix_tile_len) {
        return s;
    }
    const uint32_t half_suf = (suffix_tile_len / 2u) & ~127u;
    if (half_suf == 0u || (half_suf + verify_rows) > suffix_tile_len) return s;

    s.valid             = true;
    s.seq_pos           = seq_pos;
    s.verify_rows       = verify_rows;
    s.prefix_tile_len   = prefix_tile_len;
    s.suffix_tile_len   = suffix_tile_len;
    s.prefix_stride     = half_suf;
    s.prefix_len        = (seq_pos / half_suf) * half_suf;
    s.has_prefix        = (s.prefix_len > 0u);
    s.prefix_bucket     = s.has_prefix
                              ? (((s.prefix_len + prefix_tile_len - 1u) / prefix_tile_len) * prefix_tile_len)
                              : 0u;
    s.prefix_tiles_kvh  = s.has_prefix ? (s.prefix_bucket / prefix_tile_len) : 0u;
    s.prefix_full_tiles = s.has_prefix ? (s.prefix_len / prefix_tile_len) : 0u;
    s.suffix_start      = s.prefix_len;
    s.suffix_max_bucket = s.prefix_len + suffix_tile_len;
    s.suffix_tiles_pair = 1u;
    return s;
}

// Stable cache key for `SharedM64` verify plans (invariant for `prefix_stride` = 2,048 tokens!).
// Pass `kernels` so distinct loaded TPC ELF addresses never alias cached plans.
inline uint64_t make_shared_m64_verify_cache_key(uint32_t qsa_slot,
                                                 const SharedM64VerifySplit& sp,
                                                 const LongCtxConfig& cfg,
                                                 const LongCtxBuffers& buf,
                                                 uint64_t sram_base,
                                                 uint64_t sram_budget,
                                                 bool use_fast_f8,
                                                 const KernelVAs& kernels = KernelVAs{}) noexcept {
    auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (i * 8)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
        return h;
    };
    uint32_t scale_bits = 0u;
    std::memcpy(&scale_bits, &cfg.softmax_scale, sizeof(scale_bits));
    const uint64_t flags =
        (cfg.use_fp8_mme ? (1ULL << 0) : 0ULL) |
        ((use_fast_f8 || cfg.use_fast_f8_interior) ? (1ULL << 1) : 0ULL) |
        (cfg.qo_fwht ? (1ULL << 2) : 0ULL) |
        (cfg.flat_scales ? (1ULL << 3) : 0ULL) |
        (cfg.zero_tail ? (1ULL << 4) : 0ULL) |
        (cfg.shared_kv ? (1ULL << 5) : 0ULL) |
        (cfg.emit_unnormalized ? (1ULL << 6) : 0ULL) |
        (cfg.use_two_grp_barrier ? (1ULL << 7) : 0ULL) |
        (static_cast<uint64_t>(static_cast<uint8_t>(cfg.kv_format)) << 8) |
        (static_cast<uint64_t>(static_cast<uint32_t>(cfg.fwht_sign_mode)) << 16) |
        (cfg.kv_token_major_h2 ? (1ULL << 48) : 0ULL) |
        (cfg.kv_token_major_h2_vec_scales ? (1ULL << 49) : 0ULL) |
        (cfg.use_causal_verify_suffix ? (1ULL << 50) : 0ULL);

    uint64_t h = 0x5A64BEEFC5A77001ULL;
    h = mix(h, qsa_slot);
    h = mix(h, sp.verify_rows);
    h = mix(h, sp.prefix_len);
    h = mix(h, sp.prefix_tile_len);
    h = mix(h, sp.suffix_tile_len);
    h = mix(h, sp.suffix_max_bucket);
    h = mix(h, (uint64_t(cfg.h_q) << 32) | cfg.h_kv);
    h = mix(h, (uint64_t(cfg.d_head) << 32) | cfg.block_tokens);
    h = mix(h, (uint64_t(cfg.group_size) << 32) | cfg.max_tiles_per_chain);
    h = mix(h, (uint64_t(cfg.num_blocks) << 32) | cfg.max_blocks_per_seq);
    h = mix(h, scale_bits);
    h = mix(h, flags);
    h = mix(h, buf.q_bf16_va);
    h = mix(h, buf.k_packed_va);
    h = mix(h, buf.k_scales_va);
    h = mix(h, buf.v_packed_va);
    h = mix(h, buf.v_scales_va);
    h = mix(h, buf.block_table_va);
    h = mix(h, buf.seq_lens_va);
    h = mix(h, buf.out_bf16_va);
    h = mix(h, buf.out_o_fp32_va);
    h = mix(h, buf.out_ml_fp32_va);
    h = mix(h, kernels.tile_helper_va);
    h = mix(h, kernels.fast_f8_va);
    h = mix(h, kernels.q_copy_va);
    h = mix(h, kernels.fwht_va);
    h = mix(h, sram_base);
    h = mix(h, sram_budget);
    return h;
}

// Pure CPU-inspectable Stage 1 + Stage 2 + Stage 3 `SharedM64` causal verify op planner
// (NO `DirectScalCard` required; mirrors `build_shared_m64_verify_plan()` exact validation & layout).
struct BuiltSharedM64VerifyOps {
    SharedM64VerifyTilePick      pick{};
    SharedM64VerifySplit         split{};
    SramPlan                     sram_pre{};
    uint64_t                     total_sram_bytes = 0ULL;
    uint64_t                     o_pre_va         = 0ULL;
    uint64_t                     ml_pre_va        = 0ULL;
    uint64_t                     o_suf_va         = 0ULL;
    uint64_t                     ml_suf_va        = 0ULL;
    uint64_t                     out_o_va         = 0ULL;
    uint64_t                     out_ml_va        = 0ULL;
    detail::BuiltLongCtxSegments stage1_prefix{};
    detail::BuiltLongCtxSegments stage2_suffix{};
    std::vector<ge::ChainOpSpec> stage3_merge{};
};

inline bool plan_shared_m64_verify_ops(const ge::MmeDescriptorCache& mme_cache,
                                       const KernelVAs& kernels,
                                       const LongCtxConfig& base_cfg,
                                       uint32_t seq_pos,
                                       const LongCtxBuffers& buf,
                                       uint64_t sram_base,
                                       uint64_t sram_budget,
                                       BuiltSharedM64VerifyOps& out,
                                       uint32_t forced_prefix_tile = 0u,
                                       uint32_t forced_suffix_tile = 0u,
                                       std::string* err_msg = nullptr) {
    out = BuiltSharedM64VerifyOps{};
    if (!base_cfg.allow_shared_m64_hkv2) {
        if (err_msg) {
            *err_msg = "SharedM64 verify disabled (set allow_shared_m64_hkv2=true to opt in)";
        }
        return false;
    }
    if (!is_4bit_kv_policy_compliant(base_cfg.kv_format)) {
        if (err_msg) *err_msg = "KvFormat violates permanent <= 4.0 bits/elem KV policy";
        return false;
    }
    if ((base_cfg.h_kv != 1u && base_cfg.h_kv != 2u) || base_cfg.h_q == 0u ||
        (base_cfg.h_q % base_cfg.h_kv) != 0u || base_cfg.batch < 2u || base_cfg.batch > 32u) {
        if (err_msg) *err_msg = "SharedM64 verify requires h_kv in {1,2}, h_q % h_kv == 0, batch in 2..32";
        return false;
    }
    if (base_cfg.use_causal_verify_suffix && base_cfg.k_sparse > 0u) {
        if (err_msg) *err_msg = "use_causal_verify_suffix is incompatible with sparse k_sparse > 0";
        return false;
    }
    if (buf.seq_lens_va == 0ULL || buf.block_table_va == 0ULL) {
        if (err_msg) *err_msg = "SharedM64 verify requires valid seq_lens_va and block_table_va";
        return false;
    }
    const bool allow_bf16 = (base_cfg.h_kv == 1u) || (kernels.q_copy_va != 0ULL);
    const bool want_p3b   = (base_cfg.kv_format == KvFormat::kPure3Bit);
    const uint32_t f_suf  = (forced_suffix_tile > 0u) ? forced_suffix_tile : base_cfg.suffix_tile_len;
    out.pick = pick_shared_m64_verify_tiles(
        mme_cache, sram_base, sram_budget, base_cfg.d_head, base_cfg.h_q, base_cfg.h_kv,
        base_cfg.batch, /*prefer_fp8=*/(!want_p3b && base_cfg.use_fp8_mme),
        allow_bf16, base_cfg.qo_fwht, forced_prefix_tile, f_suf,
        base_cfg.use_causal_verify_suffix);
    if (!out.pick.valid) {
        if (err_msg) *err_msg = "No cached SharedM64 (prefix_tile, suffix_tile) fits SRAM window";
        return false;
    }
    out.split = compute_shared_m64_verify_split(
        seq_pos, base_cfg.batch, out.pick.prefix_tile_len, out.pick.suffix_tile_len);
    if (!out.split.valid) {
        if (err_msg) *err_msg = "Failed to compute zero-clipping SharedM64 verify split";
        return false;
    }

    const uint64_t o_sz  = align_up(uint64_t(base_cfg.batch) * base_cfg.h_q * base_cfg.d_head * 4ULL);
    const uint64_t ml_sz = align_up(uint64_t(base_cfg.batch) * base_cfg.h_q * 2ULL * 4ULL);
    out.o_pre_va         = align_up(sram_base, 256ULL);
    out.ml_pre_va        = out.o_pre_va + o_sz;
    out.o_suf_va         = out.ml_pre_va + ml_sz;
    out.ml_suf_va        = out.o_suf_va + o_sz;
    const uint64_t sub_b = out.ml_suf_va + ml_sz;
    const uint32_t hkv_s = (base_cfg.h_kv > 1u) ? base_cfg.h_kv : 1u;
    const bool qgrp_bf   = (base_cfg.h_kv > 1u) && !out.pick.use_fp8_mme;
    out.sram_pre = SramPlan::compute(
        sub_b, sram_budget - (sub_b - sram_base), base_cfg.d_head, out.pick.prefix_tile_len,
        out.pick.m_prefix, base_cfg.h_q, base_cfg.batch, base_cfg.shared_kv,
        out.pick.use_fp8_mme, base_cfg.qo_fwht, hkv_s, qgrp_bf);
    if (!out.sram_pre.valid) {
        if (err_msg) *err_msg = "SharedM64 SRAM layout exceeded budget";
        return false;
    }
    out.total_sram_bytes = (sub_b - sram_base) + out.sram_pre.used_bytes;

    const bool has_pre = out.split.has_prefix;
    const bool has_suf = (out.split.suffix_max_bucket > out.split.prefix_len);
    if (has_pre) {
        LongCtxConfig pcfg            = base_cfg;
        pcfg.use_fp8_mme              = out.pick.use_fp8_mme;
        pcfg.tile_len                 = out.pick.prefix_tile_len;
        pcfg.cascade_shared           = true;
        pcfg.use_causal_verify_suffix = false; // Prefix [0, prefix_len) is shared uniformly by all rows.
        pcfg.explicit_len_mode        = true;
        pcfg.explicit_len             = out.split.prefix_len;
        pcfg.max_seq_bucket           = out.split.prefix_len;
        pcfg.tok_offset               = 0u;
        pcfg.k_sparse                 = 0u;
        pcfg.emit_unnormalized        = has_suf || base_cfg.emit_unnormalized;

        LongCtxBuffers pbuf = buf;
        pbuf.out_o_fp32_va  = (has_suf || buf.out_o_fp32_va == 0ULL) ? out.o_pre_va : buf.out_o_fp32_va;
        pbuf.out_ml_fp32_va = (has_suf || buf.out_ml_fp32_va == 0ULL) ? out.ml_pre_va : buf.out_ml_fp32_va;
        if (!detail::build_longctx_segment_ops(mme_cache, kernels, pcfg, pbuf, out.sram_pre,
                                               out.stage1_prefix, err_msg)) {
            return false;
        }
        out.out_o_va  = out.stage1_prefix.out_o_va;
        out.out_ml_va = out.stage1_prefix.out_ml_va;
    }
    if (has_suf) {
        const bool cver_suf           = base_cfg.use_causal_verify_suffix;
        LongCtxConfig scfg            = base_cfg;
        scfg.use_fp8_mme              = out.pick.use_fp8_mme;
        scfg.tile_len                 = out.pick.suffix_tile_len;
        scfg.cascade_shared           = cver_suf;
        scfg.use_causal_verify_suffix = cver_suf;
        scfg.explicit_len_mode        = false;
        scfg.use_fast_f8_interior     = false;
        scfg.tok_offset               = out.split.prefix_len;
        scfg.max_seq_bucket           = out.split.suffix_max_bucket;
        scfg.k_sparse                 = 0u;
        scfg.emit_unnormalized        = has_pre || base_cfg.emit_unnormalized;
        const bool reuse_qr       = has_pre && base_cfg.qo_fwht;
        if (reuse_qr) scfg.qo_fwht = false;

        LongCtxBuffers sbuf = buf;
        if (reuse_qr) sbuf.q_bf16_va = out.sram_pre.q_rot;
        sbuf.out_o_fp32_va  = (has_pre || buf.out_o_fp32_va == 0ULL) ? out.o_suf_va : buf.out_o_fp32_va;
        sbuf.out_ml_fp32_va = (has_pre || buf.out_ml_fp32_va == 0ULL) ? out.ml_suf_va : buf.out_ml_fp32_va;
        if (!detail::build_longctx_segment_ops(mme_cache, kernels, scfg, sbuf, out.sram_pre,
                                               out.stage2_suffix, err_msg)) {
            return false;
        }
        out.out_o_va  = out.stage2_suffix.out_o_va;
        out.out_ml_va = out.stage2_suffix.out_ml_va;
    }
    if (has_pre && has_suf) {
        const bool fp8_swz = out.pick.use_fp8_mme && (base_cfg.kv_format == KvFormat::kInt4Swz) &&
                             (base_cfg.d_head == 256u);
        detail::build_cascade_stage3_ops(kernels, base_cfg, buf, out.sram_pre.dummy,
                                         out.o_pre_va, out.ml_pre_va, out.o_suf_va, out.ml_suf_va,
                                         fp8_swz, out.stage3_merge, out.out_o_va, out.out_ml_va);
    }
    return true;
}

// Complete Stage 1 + Stage 2 + Stage 3 `SharedM64` causal verify plan builder (`OwnedAttnPlan`).
// Caller supplies `buf.seq_lens_va` populated with `seq_lens[r] = seq_pos + r + 1` (`r = 0..T-1`)
// and `buf.block_table_va` with `T` copies of sequence 0's block table (matching `s_qsa_bt_v8`).
// Pass `forced_prefix_tile = 0` / `forced_suffix_tile = 0` to auto-pick `T=16384` FP8 + `T=4096`.
inline bool build_shared_m64_verify_plan(ge::DirectScalCard& card,
                                         const ge::MmeDescriptorCache& mme_cache,
                                         const KernelVAs& kernels,
                                         const LongCtxConfig& base_cfg,
                                         uint32_t seq_pos,
                                         const LongCtxBuffers& buf,
                                         uint64_t sram_base,
                                         uint64_t sram_budget,
                                         OwnedAttnPlan& out,
                                         SharedM64VerifySplit* out_split = nullptr,
                                         SharedM64VerifyTilePick* out_pick = nullptr,
                                         std::string* err_msg = nullptr,
                                         uint32_t forced_prefix_tile = 0u,
                                         uint32_t forced_suffix_tile = 0u) {
    out.free(card);
    if (!base_cfg.allow_shared_m64_hkv2) {
        if (err_msg) {
            *err_msg = "build_shared_m64_verify_plan disabled (set allow_shared_m64_hkv2=true to opt in)";
        }
        return false;
    }
    if (!is_4bit_kv_policy_compliant(base_cfg.kv_format)) {
        if (err_msg) *err_msg = "KvFormat violates permanent <= 4.0 bits/elem KV policy";
        return false;
    }
    if ((base_cfg.h_kv != 1u && base_cfg.h_kv != 2u) || base_cfg.h_q == 0u ||
        (base_cfg.h_q % base_cfg.h_kv) != 0u || base_cfg.batch < 2u || base_cfg.batch > 32u) {
        if (err_msg) {
            *err_msg = "build_shared_m64_verify_plan requires h_kv in {1,2}, h_q % h_kv == 0, batch in 2..32";
        }
        return false;
    }
    if (base_cfg.use_causal_verify_suffix && base_cfg.k_sparse > 0u) {
        if (err_msg) *err_msg = "use_causal_verify_suffix is incompatible with sparse k_sparse > 0";
        return false;
    }
    if (buf.seq_lens_va == 0ULL || buf.block_table_va == 0ULL) {
        if (err_msg) *err_msg = "build_shared_m64_verify_plan requires valid seq_lens_va and block_table_va";
        return false;
    }
    const bool allow_bf16 = (base_cfg.h_kv == 1u) || (kernels.q_copy_va != 0ULL);
    const bool want_p3b   = (base_cfg.kv_format == KvFormat::kPure3Bit);
    const uint32_t f_suf  = (forced_suffix_tile > 0u) ? forced_suffix_tile : base_cfg.suffix_tile_len;
    const SharedM64VerifyTilePick pick = pick_shared_m64_verify_tiles(
        mme_cache, sram_base, sram_budget, base_cfg.d_head, base_cfg.h_q, base_cfg.h_kv,
        base_cfg.batch, /*prefer_fp8=*/(!want_p3b && base_cfg.use_fp8_mme),
        allow_bf16, base_cfg.qo_fwht, forced_prefix_tile, f_suf,
        base_cfg.use_causal_verify_suffix);
    if (!pick.valid) {
        if (err_msg) *err_msg = "No cached SharedM64 (prefix_tile, suffix_tile) fits SRAM window";
        return false;
    }
    const SharedM64VerifySplit split = compute_shared_m64_verify_split(
        seq_pos, base_cfg.batch, pick.prefix_tile_len, pick.suffix_tile_len);
    if (!split.valid) {
        if (err_msg) *err_msg = "Failed to compute zero-clipping SharedM64 verify split";
        return false;
    }
    LongCtxConfig ccfg = base_cfg;
    ccfg.use_fp8_mme     = pick.use_fp8_mme;
    ccfg.tile_len        = pick.prefix_tile_len;
    ccfg.suffix_tile_len = pick.suffix_tile_len;
    ccfg.max_seq_bucket  = split.suffix_max_bucket;
    ccfg.k_sparse        = 0u;
    if (!build_cascade_mme_plan(card, mme_cache, kernels, ccfg,
                                split.prefix_len, buf.block_table_va, base_cfg.max_blocks_per_seq,
                                buf, sram_base, sram_budget, out, err_msg)) {
        return false;
    }
    if (out_split) *out_split = split;
    if (out_pick)  *out_pick  = pick;
    return true;
}

// Host-validated descriptor builder for `kernels/src/cascade_prefix_attn_bf16.c`
// (`kv_is_int4`: 0=BF16, 1=INT4 linear interleaved, 2=INT4 split-halves D==256;
//  `normalize_o`: 0=unnorm, 1=norm, 2=merge suffix unnorm, 3=merge suffix norm).
struct CascadeTpcArgs {
    uint64_t kernel_va = 0ULL;
    uint64_t q_va = 0ULL;           // BF16  [D_qk, H_q, B]
    uint64_t k_cache_va = 0ULL;     // BF16/U8 [D_qk or D_qk/2, bs, H_kv, nb]
    uint64_t v_cache_va = 0ULL;     // BF16/U8 [D_v or D_v/2,   bs, H_kv, nb]
    uint64_t kv_scales_va = 0ULL;   // FP32  [2, bs, H_kv, nb] ([0]=K, [1]=V)
    uint64_t block_table_va = 0ULL; // INT32 [max_blocks]
    uint64_t out_o_va = 0ULL;       // FP32  [D_v, H_q, B]
    uint64_t out_lse_va = 0ULL;     // FP32  [H_q, B]
    uint64_t out_ml_va = 0ULL;      // FP32  [2, H_q, B]
    uint32_t d_qk = 256u;
    uint32_t d_v = 256u;
    uint32_t h_q = 4u;
    uint32_t h_kv = 1u;
    uint32_t batch = 1u;
    uint32_t block_size = 128u;
    uint32_t num_blocks = 0u;
    uint32_t max_blocks = 0u;
    uint32_t prefix_len = 0u;
    float    scale = 0.0625f;
    int32_t  kv_is_int4 = 0;        // 0=BF16, 1=INT4 linear, 2=INT4 split-halves (D==256)
    int32_t  normalize_o = 0;       // 0=unnorm, 1=norm, 2=merge unnorm, 3=merge norm
    bool     cache_is_swizzled = false; // Host layout assertion (prevents LIN/SWZ mismatch!)
};

inline bool make_cascade_prefix_tpc_params(const CascadeTpcArgs& a,
                                           ge::TpcLaunchParams& out,
                                           std::string* err_msg = nullptr) {
    if (a.kernel_va == 0ULL || a.batch < 1u || a.batch > 16u ||
        a.d_qk < 1u || a.d_qk > 256u || a.d_v < 1u || a.d_v > 256u ||
        a.h_q == 0u || a.h_kv == 0u || (a.h_q % a.h_kv) != 0u ||
        a.block_size == 0u || a.num_blocks == 0u || a.max_blocks == 0u) {
        if (err_msg) *err_msg = "Invalid CascadeTpcArgs dimensions";
        return false;
    }
    if (a.kv_is_int4 < 0 || a.kv_is_int4 > 2 || a.normalize_o < 0 || a.normalize_o > 3) {
        if (err_msg) *err_msg = "Invalid kv_is_int4 or normalize_o mode";
        return false;
    }
    if (a.kv_is_int4 == 1 && a.cache_is_swizzled) {
        if (err_msg) *err_msg = "kv_is_int4=1 requires LINEAR nibbles (use kv_is_int4=2 for split-halves)";
        return false;
    }
    if (a.kv_is_int4 == 2 && (!a.cache_is_swizzled || a.d_qk != 256u || a.d_v != 256u)) {
        if (err_msg) *err_msg = "kv_is_int4=2 requires split-halves nibbles and D_qk == D_v == 256";
        return false;
    }
    if (a.kv_is_int4 != 0 && ((a.d_qk & 1u) != 0u || (a.d_v & 1u) != 0u || a.kv_scales_va == 0ULL)) {
        if (err_msg) *err_msg = "INT4 cascade requires even D and valid kv_scales [2, bs, H_kv, nb]";
        return false;
    }
    if (a.normalize_o >= 2 && a.out_ml_va == 0ULL) {
        if (err_msg) *err_msg = "normalize_o >= 2 requires valid out_ml [2, H_q, B]";
        return false;
    }

    const ge::TpcTensorDataType kv_dt = (a.kv_is_int4 != 0) ? ge::kTpcDtUint8 : ge::kTpcDtBf16;
    const uint32_t k_d0 = (a.kv_is_int4 != 0) ? (a.d_qk / 2u) : a.d_qk;
    const uint32_t v_d0 = (a.kv_is_int4 != 0) ? (a.d_v / 2u) : a.d_v;
    const uint64_t sc_va = (a.kv_scales_va != 0ULL) ? a.kv_scales_va : a.out_lse_va;
    const uint64_t ml_va = (a.out_ml_va != 0ULL) ? a.out_ml_va : a.out_lse_va;

    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = a.kernel_va;
    out.tensors = {
        make_tpc_3d(a.q_va,           ge::kTpcDtBf16,  a.d_qk, a.h_q, a.batch, false),
        make_tpc_4d(a.k_cache_va,     kv_dt,           k_d0,   a.block_size, a.h_kv, a.num_blocks, false),
        make_tpc_4d(a.v_cache_va,     kv_dt,           v_d0,   a.block_size, a.h_kv, a.num_blocks, false),
        make_tpc_4d(sc_va,            ge::kTpcDtFp32,  (a.kv_is_int4 != 0) ? 2u : 1u,
                    a.block_size, a.h_kv, a.num_blocks, false),
        make_tpc_1d(a.block_table_va, ge::kTpcDtInt32, a.max_blocks, false),
        make_tpc_3d(a.out_o_va,       ge::kTpcDtFp32,  a.d_v, a.h_q, a.batch, false),
        make_tpc_2d(a.out_lse_va,     ge::kTpcDtFp32,  a.h_q, a.batch, false),
        make_tpc_3d(ml_va,            ge::kTpcDtFp32,  (a.out_ml_va != 0ULL) ? 2u : 1u,
                    a.h_q, a.batch, false),
    };
    out.srfs = {
        a.batch,
        a.prefix_len,
        f32_to_u32(a.scale),
        static_cast<uint32_t>(a.kv_is_int4),
        static_cast<uint32_t>(a.normalize_o),
    };
    out.grid_size[0] = a.h_q;
    out.box_size[0]  = 1u;
    out.small_vlm    = false; // MANDATORY: 32 KiB static VLM, 0 SFU LUTs.
    return true;
}

// Helper for GLM-5.3 DSA Lightning Indexer MME descriptor lookup.
inline ge::MmeShapeKey make_dsa_indexer_key(uint32_t m_rows, uint32_t n_pools,
                                            bool fp8_kpool,
                                            ge::MmeDType out_dt = ge::MmeDType::BF16) noexcept {
    return ge::MmeShapeKey{
        m_rows, 128u, n_pools,
        fp8_kpool ? ge::MmeDType::FP8_143 : ge::MmeDType::BF16,
        0u, 1u, out_dt, 1u
    };
}

} // namespace banz_mme_attn
