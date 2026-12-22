// Copyright 2026 Banz F1 Engine Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room reusable MME + TPC parallel chunked WY blockwise linear-attention
// prefill dispatcher for Intel Gaudi 2 Direct-SCAL (`banz_wy_prefill_ops_bf16.o`
// + optional `gdn_diag_inv16_bf16.o` + `kda_prefill_causal_bf16.o` + cached
// hardware MME `batch_gemm` descriptors).
//
// Supports BOTH:
//   1. Qwen4-35B-A3B asymmetric GDN (e.g. H=16 K/Q heads, HV=32 V heads, K=V=128,
//      scalar per-head softplus/exp decay, C in {16, 64}).
//   2. GLM-5.3-Flash TP4 KDA (e.g. H=HV=16 heads, K=V=128, per-K-channel safe-gate
//      lower_bound=-5.0 or softplus decay, q_scale=1/sqrt(128), C in {16, 64}).
//
// Chunk-head memory layout: `ch = c * HV + hv` (c in [0, N_c), hv in [0, HV)).
//   - All-chunk parallel MME BGEMMs (KK, QK, W, U, O_intra) run over contiguous
//     batches tiled cleanly into cached power-of-2 batch descriptors (<= 1024).
//   - Inter-chunk sequential scan slices contiguous `batch = HV` at chunk offset `c`,
//     overlapping TPC `Delta_c = U_c - WH_c` with MME `O_inter_c = Q_g_c @ H^T`
//     inside a single `PreparedChain` (zero per-op Scheduler ARC round-trips!).
//   - FP32 state `H_f32` (`HV * 128 * 128 * 4 B` = 1-2 MiB) + BF16 shadow `H_bf16`
//     (0.5-1 MiB) + FP32 `dH` (1-2 MiB) + per-chunk `WH` (0.25-0.5 MiB) fit 100%
//     inside Gaudi 2's 48 MiB on-chip SRAM when `sram_base_va != 0`!
//   - Non-multiple-of-C lengths (e.g. T=17) are padded with exact identity tokens
//     (q=k=v=g=beta=0) so output O and final FP32 ssm_out are mathematically exact.

#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"
#include "banz_pchain_adapter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace banz_wy {

enum class ModelKind : uint8_t {
    kGdnScalar = 0u, // Scalar per-head decay (Qwen4 GDN)
    kKdaPerK   = 1u, // Per-K-channel decay (GLM-5.3 KDA)
};

struct WyConfig {
    ModelKind model            = ModelKind::kGdnScalar;
    uint32_t  head_dim         = 128u;   // Must be 128
    uint32_t  val_dim          = 128u;   // Must be 128
    uint32_t  num_k_heads      = 16u;    // H (16 for both Qwen4 GDN & GLM-5.3 TP4 KDA)
    uint32_t  num_v_heads      = 32u;    // HV (32 Qwen4 GDN, 16 GLM-5.3 TP4 KDA)
    uint32_t  chunk_size       = 64u;    // 16 or 64 (C=16 midpoint-pivot for KDA; C=64 pairs w/ kda_prefill_causal)
    bool      fuse_gating      = true;
    float     q_scale          = 0.08838834764831845f; // 1 / sqrt(128)
    float     lower_bound      = -5.0f;  // KDA safe-gate when < 0; softplus when >= 0
    bool      dh_fp32          = true;   // True: MME outputs FP32 dH for highest state parity
    bool      use_diag_inv16   = false;  // When C==16 and diag_inv16_va != 0, invoke gdn_diag_inv16_bf16.o
    bool      overlap_o_inter  = true;   // Run MME O_inter_c in parallel with TPC Delta_c = U_c - WH_c
    bool      overlap_o_intra  = false;  // If false (default), compute all O_intra in 1 all-chunk BGEMM
    uint32_t  max_stage        = 5u;     // Debug probe cap (5 = full WY; 0..4 stops after stage k)
    bool      use_sram_state   = true;   // Pin H_f32, H_bf16, dH, WH inside on-chip SRAM if provided
    bool      use_epoch_snap   = false;  // Enable banz_pchain::CompileConfig::enable_epoch_snapshot
    bool      state_hilo_fp32  = false;  // Wave 6 opt-in FP32 hi+lo BF16 state split (~15-bit mantissa; default false)
    bool      f32_io           = false;  // Wave 8 opt-in FP32 MME outputs for WH/WH_lo/O_inter/O_inter_lo (requires state_hilo_fp32)
    bool      f32_aux          = false;  // Wave 10 (P1): FP32 MME outputs for U (mode 4) & O_intra (mode 6) (requires f32_io)
    bool      delta_hilo       = false;  // Wave 10 (P2): BF16 hi+lo split of Delta for dH_lo & O_intra_lo (requires f32_aux)
    bool      full_hilo        = false;  // Wave 22: Full hi+lo C=16 KDA precision (~400x lower err, <1e-5; requires delta_hilo & KDA C=16)
    bool      fuse_gns         = false;
    bool      use_c2m          = false;  // [Q4.38] C=64 -> C_eff=128 2-chunk associative merge  // [Q4.34] Fuse GDN RMSNorm+sigmoid(z) into Mode 6 (kWyFlagFuseGns)
    uint32_t  max_bgemm_batch  = 1024u;  // Largest cached BGEMM batch divisor
};

inline constexpr uint32_t kWyFlagHiloFp32  = 4u;  // flags bit 2 for banz_wy_prefill_ops_hilo_bf16.o
inline constexpr uint32_t kWyFlagF32Io     = 8u;  // flags bit 3: FP32 WH/WH_lo (mode 4) & O_inter/O_inter_lo (mode 6)
inline constexpr uint32_t kWyFlagF32Aux    = 16u; // flags bit 4: optional FP32 U (mode 4) & O_intra/O_intra_lo (mode 6)
inline constexpr uint32_t kWyFlagDeltaHilo = 32u; // flags bit 5: BF16 delta_lo (mode 4 t4), dH_lo (mode 5 t6), O_intra_lo (mode 6 t4)
inline constexpr uint32_t kWyFlagFullHilo  = 64u;
inline constexpr uint32_t kWyFlagFuseGns   = 128u; // [Q4.34] Mode 6 fused RMSNorm(t3) * sigmoid(t4), eps=f0 // flags bit 6: Wave-22 full hi+lo C=16 KDA (double-banked prep/A_qk/T_inv, FP32 KK/QK, Mode 7, WH_wl/dH_kl/O_inter_ql/O_intra_al)
// Wave 8.1: Stage-1 Mode 3 (wy_state_init) MUST wait on Stage-0 TPC completion (`kWaitTpc`) so
// idle or faster TPC engines cannot finish Mode 3 early and spoof the shared incrementing TPC SOB
// watched by Stage-1 MME KK/QK (or C=64 kk_raw) before slow Stage-0 TPCs finish writing scratch.
// For C=16, overlap between Mode 3 (TPC) and KK/QK (MME) is preserved 100% since both unblock
// together; for C=64, Mode 3 serializes after Stage-0 kk_raw/qk_raw completion before next launch.
inline constexpr ge::ChainBarrierMode kWyStateInitWaitMode = ge::ChainBarrierMode::kWaitTpc;

// review Vet W8 [P2-3]: Fail-closed host descriptor dtype check for Modes 4 & 6 of
// `banz_wy_prefill_ops_hilo_bf16.o` (kernel checks dim0 >= 128 only, not descriptor dtype).
inline bool validate_wy_mode46_dtypes(const ge::TpcLaunchParams& tp,
                                      std::string* err = nullptr) noexcept {
    auto fail = [&](const char* m) -> bool { if (err) *err = m; return false; };
    if (tp.tensors.size() < 4u || tp.srfs.size() < 7u)
        return fail("wy_mode46: expect >=4 tensors and >=7 SRFs");
    const uint32_t mode  = tp.srfs[0];
    const uint32_t flags = tp.srfs[6];
    if (mode != 4u && mode != 6u) return true;
    if ((flags & ~(kWyFlagHiloFp32 | kWyFlagF32Io | kWyFlagF32Aux | kWyFlagDeltaHilo | kWyFlagFullHilo | kWyFlagFuseGns)) != 0u)
        return fail("wy_mode46: unknown flags bits (allowed: 4|8|16|32|64|128)");
    const bool fuse_gns = (flags & kWyFlagFuseGns) != 0u;
    if (fuse_gns && (mode != 6u || tp.tensors.size() < 5u))
        return fail("wy_mode46: kWyFlagFuseGns requires mode==6 and >=5 tensors");
    const bool hilo       = (flags & kWyFlagHiloFp32) != 0u;
    const bool f32_io     = (flags & kWyFlagF32Io) != 0u;
    const bool f32_aux    = (flags & kWyFlagF32Aux) != 0u;
    const bool delta_hilo = (flags & kWyFlagDeltaHilo) != 0u;
    const bool full_hilo  = (flags & kWyFlagFullHilo) != 0u;
    if (delta_hilo && tp.tensors.size() < 5u)
        return fail("wy_mode46: kWyFlagDeltaHilo requires >=5 tensors");
    if (full_hilo) {
        if (!hilo || !f32_io || !f32_aux || !delta_hilo)
            return fail("wy_mode46: kWyFlagFullHilo requires hilo|f32_io|f32_aux|delta_hilo");
        if (mode == 4u && tp.tensors.size() < 6u)
            return fail("wy_mode4: kWyFlagFullHilo requires >=6 tensors");
        if (mode == 6u && tp.tensors.size() < 7u)
            return fail("wy_mode6: kWyFlagFullHilo requires >=7 tensors");
    }
    const uint32_t exp_io  = static_cast<uint32_t>(f32_io  ? ge::kTpcDtFp32 : ge::kTpcDtBf16);
    const uint32_t exp_aux = static_cast<uint32_t>(f32_aux ? ge::kTpcDtFp32 : ge::kTpcDtBf16);
    const uint32_t exp_bf  = static_cast<uint32_t>(ge::kTpcDtBf16);
    const uint32_t exp_f32 = static_cast<uint32_t>(ge::kTpcDtFp32);
    const uint32_t dt0 = tp.tensors[0].tensor_config & 0xFu;
    const uint32_t dt1 = tp.tensors[1].tensor_config & 0xFu;
    const uint32_t dt2 = tp.tensors[2].tensor_config & 0xFu;
    const uint32_t dt3 = tp.tensors[3].tensor_config & 0xFu;
    if (dt2 != exp_bf) return fail("wy_mode46: output tensor t2 must be BF16");
    if (mode == 4u) {
        if (dt0 != exp_aux) return fail("wy_mode4: t0 (U) dtype mismatch with kWyFlagF32Aux");
        if (dt1 != exp_io)  return fail("wy_mode4: t1 (WH) dtype mismatch with kWyFlagF32Io");
        if (hilo && dt3 != exp_io) return fail("wy_mode4: t3 (WH_lo) dtype mismatch with kWyFlagF32Io");
        if (delta_hilo && ((tp.tensors[4].tensor_config & 0xFu) != exp_bf))
            return fail("wy_mode4: t4 (delta_lo) must be BF16 when kWyFlagDeltaHilo is set");
        if (full_hilo && ((tp.tensors[5].tensor_config & 0xFu) != exp_f32))
            return fail("wy_mode4: t5 (WH_wl) must be FP32 when kWyFlagFullHilo is set");
    } else {
        if (dt0 != exp_io)  return fail("wy_mode6: t0 (O_inter) dtype mismatch with kWyFlagF32Io");
        if (dt1 != exp_aux) return fail("wy_mode6: t1 (O_intra) dtype mismatch with kWyFlagF32Aux");
        if (hilo && dt3 != exp_io) return fail("wy_mode6: t3 (O_inter_lo) dtype mismatch with kWyFlagF32Io");
        if (delta_hilo && ((tp.tensors[4].tensor_config & 0xFu) != exp_aux))
            return fail("wy_mode6: t4 (O_intra_lo) dtype mismatch with kWyFlagF32Aux");
        if (full_hilo) {
            if ((tp.tensors[5].tensor_config & 0xFu) != exp_f32)
                return fail("wy_mode6: t5 (O_inter_ql) must be FP32 when kWyFlagFullHilo is set");
            if ((tp.tensors[6].tensor_config & 0xFu) != exp_f32)
                return fail("wy_mode6: t6 (O_intra_al) must be FP32 when kWyFlagFullHilo is set");
        }
        if (fuse_gns) {
            if ((tp.tensors[3].tensor_config & 0xFu) != exp_bf)
                return fail("wy_mode6: t3 (gamma) must be BF16 when kWyFlagFuseGns is set");
            if ((tp.tensors[4].tensor_config & 0xFu) != exp_bf)
                return fail("wy_mode6: t4 (gate) must be BF16 when kWyFlagFuseGns is set");
        }
    }
    return true;
}

inline bool validate_wy_mode7_dtypes(const ge::TpcLaunchParams& tp,
                                     std::string* err = nullptr) noexcept {
    auto fail = [&](const char* m) -> bool { if (err) *err = m; return false; };
    if (tp.tensors.size() < 9u || tp.srfs.size() < 7u)
        return fail("wy_mode7: expect >=9 tensors and >=7 SRFs");
    if (tp.srfs[0] != 7u) return true;
    if (tp.srfs[6] != 0u) return fail("wy_mode7: flags must be 0");
    const uint32_t exp_bf  = static_cast<uint32_t>(ge::kTpcDtBf16);
    const uint32_t exp_f32 = static_cast<uint32_t>(ge::kTpcDtFp32);
    for (uint32_t i = 0u; i < 6u; ++i) {
        if ((tp.tensors[i].tensor_config & 0xFu) != exp_f32)
            return fail("wy_mode7: inputs t0..t5 must be FP32");
    }
    if ((tp.tensors[6].tensor_config & 0xFu) != exp_bf ||
        (tp.tensors[7].tensor_config & 0xFu) != exp_bf)
        return fail("wy_mode7: outputs t6 (W_hi) & t7 (W_lo) must be BF16");
    if ((tp.tensors[8].tensor_config & 0xFu) != exp_f32)
        return fail("wy_mode7: output t8 (U_f32) must be FP32");
    return true;
}

struct WyIoAddrs {
    uint64_t q         = 0ULL; // BF16 [128, H, T_total]
    uint64_t k         = 0ULL; // BF16 [128, H, T_total]
    uint64_t v         = 0ULL; // BF16 [128, HV, T_total]
    uint64_t a_or_g    = 0ULL; // GDN: FP32 [HV, T_total]; KDA: BF16 [128, HV, T_total]
    uint64_t b_or_beta = 0ULL; // FP32 [HV, T_total]
    uint64_t a_log     = 0ULL; // FP32 [HV]
    uint64_t dt_bias   = 0ULL; // GDN: FP32 [HV]; KDA: FP32 [128, HV]
    uint64_t ssm_in    = 0ULL; // FP32 [128, 128, HV, num_slots]
    uint64_t ssm_out   = 0ULL; // FP32 [128, 128, HV, num_slots]
    uint64_t out       = 0ULL; // BF16 [128, HV, T_total]
    uint32_t t_total   = 0u;   // Total dim2 size of q/k/v/out (must >= start + seq_len)
    uint32_t start     = 0u;   // Sequence start token index
    uint32_t seq_len   = 0u;   // Sequence length T
    uint32_t num_slots = 1u;   // dim3 size of ssm_in / ssm_out
    uint32_t slot      = 0u;   // State slot index
    bool     has_init  = false;// Whether to load initial state from ssm_in[slot]
    uint64_t gns_gamma = 0ULL; // [Q4.34] Optional BF16 [128] gamma for Mode 6 fused RMSNorm
    uint64_t gns_gate  = 0ULL; // [Q4.34] Optional BF16 [HV*128, T] gate for Mode 6 fused sigmoid
    uint32_t gns_gate_stride = 0u;
    float    gns_eps   = 1e-6f;
};

struct WyKernelVas {
    uint64_t wy_ops_va      = 0ULL; // banz_wy_prefill_ops_bf16.o (.text HBM VA, small_vlm=false)
    uint64_t diag_inv16_va  = 0ULL; // Optional gdn_diag_inv16_bf16.o (.text HBM VA)
    uint64_t kda_causal_va  = 0ULL; // Optional kda_prefill_causal_bf16.o (.text HBM VA, for KDA C=64)
    uint64_t wy_ops_hilo_va = 0ULL; // Optional banz_wy_prefill_ops_hilo_bf16.o (required iff cfg.state_hilo_fp32)
    uint64_t wy_fast_va     = 0ULL;
    uint64_t wy_m45_va      = 0ULL; // Optional vectorized GDN C=64 Mode0/Mode1 fast ELF
    uint32_t wy_fast_modes  = 3u;   // Bitmask: 1=Mode0, 2=Mode1, 3=both
    const ge::MmeDescriptorCache* bi16_f32_cache = nullptr; // [Q4.7B] FP32 16x16 & 32x32 BGEMMs
    uint64_t wy_c2m_va = 0ULL; // [Q4.38] qwen4_wy_c2m.o
    const ge::MmeDescriptorCache* c2m_cache = nullptr; // [Q4.38] C=128 merge + scan MME cache
};

struct WyPlan {
    WyConfig cfg{};
    uint32_t seq_len = 0u;
    uint32_t n_chunks = 0u;
    uint32_t outer_barriers = 0u;
    uint32_t tpc_ops = 0u;
    uint32_t mme_ops = 0u;
    uint32_t inner_barriers = 0u;
    uint64_t hbm_scratch_used = 0ULL;
    uint64_t sram_used = 0ULL;
    bool     used_chain = false;
    std::vector<uint8_t> ccb_pkt;
    ge::PreparedChain chain{};
    std::vector<std::unique_ptr<ge::MmeDescriptorTemplate>> owned_tmpls;
    bool valid() const noexcept { return !ccb_pkt.empty(); }
};

inline constexpr uint64_t align256(uint64_t x) noexcept {
    return (x + 255ULL) & ~255ULL;
}

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline ge::BlockTpcTensor make_tpc_tensor_nd(uint64_t dev_va,
                                             ge::TpcTensorDataType dt,
                                             uint32_t d0,
                                             uint32_t d1 = 1u,
                                             uint32_t d2 = 1u,
                                             uint32_t d3 = 1u,
                                             bool bypass_l0 = false) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    uint32_t last_dim = 0u;
    if (d3 > 1u) last_dim = 3u;
    else if (d2 > 1u) last_dim = 2u;
    else if (d1 > 1u) last_dim = 1u;
    t.tensor_config = (static_cast<uint32_t>(dt) & 0xFu)
                    | (0x1Fu << 8)
                    | (last_dim << 16)
                    | (bypass_l0 ? (1u << 25) : 0u);
    const uint64_t s1 = d0;
    const uint64_t s2 = s1 * d1;
    const uint64_t s3 = s2 * d2;
    t.dim_0_size   = d0;
    t.dim_0_stride = 1u;
    t.dim_1_size   = d1;
    t.dim_1_stride = static_cast<uint32_t>(s1 & 0xFFFFFFFFULL);
    t.dim_1_size_stride_high = static_cast<uint32_t>((s1 >> 32) << 16);
    t.dim_2_size   = d2;
    t.dim_2_stride = static_cast<uint32_t>(s2 & 0xFFFFFFFFULL);
    t.dim_2_size_stride_high = static_cast<uint32_t>((s2 >> 32) << 16);
    t.dim_3_size   = d3;
    t.dim_3_stride = static_cast<uint32_t>(s3 & 0xFFFFFFFFULL);
    t.dim_3_size_stride_high = static_cast<uint32_t>((s3 >> 32) << 16);
    t.dim_4_size   = 1u;
    t.dim_4_stride = 0u;
    return t;
}

inline ge::BlockTpcTensor make_tpc_tensor_2d_strided(uint64_t dev_va,
                                                     ge::TpcTensorDataType dt,
                                                     uint32_t d0,
                                                     uint32_t d1,
                                                     uint32_t s1) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8) | (1u << 16);
    t.dim_0_size     = d0;
    t.dim_0_stride   = 1u;
    t.dim_1_size     = d1;
    t.dim_1_stride   = s1;
    t.dim_2_size     = 1u;
    t.dim_3_size     = 1u;
    t.dim_4_size     = 1u;
    return t;
}

// Compute balanced 24-TPC 2D box size for grid [g0, g1] minimizing max work per TPC.
inline void balance_grid_2d(uint32_t g0, uint32_t g1, uint32_t& b0, uint32_t& b1, uint32_t n_tpc = 24u) noexcept {
    g0 = std::max(1u, g0);
    g1 = std::max(1u, g1);
    if (static_cast<uint64_t>(g0) * g1 <= n_tpc) { b0 = 1u; b1 = 1u; return; }
    uint64_t best_work = UINT64_MAX;
    uint32_t best_used = 0u;
    uint32_t best_b0 = g0, best_b1 = g1;
    const uint32_t max_d1 = std::min(g1, n_tpc);
    for (uint32_t d1 = 1u; d1 <= max_d1; ++d1) {
        const uint32_t tb1 = (g1 + d1 - 1u) / d1;
        const uint32_t act1 = (g1 + tb1 - 1u) / tb1;
        const uint32_t max_d0 = std::min(g0, n_tpc / act1);
        if (max_d0 == 0u) continue;
        const uint32_t tb0 = (g0 + max_d0 - 1u) / max_d0;
        const uint32_t act0 = (g0 + tb0 - 1u) / tb0;
        const uint32_t used = act0 * act1;
        if (used > n_tpc) continue;
        const uint64_t work = static_cast<uint64_t>(tb0) * tb1;
        if (work < best_work || (work == best_work && used > best_used)) {
            best_work = work;
            best_used = used;
            best_b0 = tb0;
            best_b1 = tb1;
        }
    }
    b0 = best_b0;
    b1 = best_b1;
}

struct ScratchLayout {
    uint64_t q_aux = 0ULL;     // GDN: q_norm [128,C,B_qk] BF16; KDA: q_mid/q_norm [128,C,B_ch] BF16
    uint64_t k_aux = 0ULL;     // GDN: k_norm [128,C,B_qk] BF16; KDA: k_mid_l/k_norm [128,C,B_ch] BF16
    uint64_t q_g = 0ULL;       // [128, C, B_ch] BF16
    uint64_t k_bg = 0ULL;      // [128, C, B_ch] BF16
    uint64_t v_b = 0ULL;       // [128, C, B_ch] BF16
    uint64_t k_end = 0ULL;     // [128, C, B_ch] BF16
    uint64_t aux0 = 0ULL;      // GDN: g_cum [C+1, B_ch] FP32; KDA mid: k_mid_r [128,C,B_ch] BF16; KDA raw: g_cum [128,C,B_ch] FP32
    uint64_t aux1 = 0ULL;      // GDN: beta [C, B_ch] FP32; KDA mid: decay_end [128,B_ch] FP32; KDA raw: [128, 2*B_ch] FP32
    uint64_t kk_raw = 0ULL;    // [C, C, B_in] BF16
    uint64_t qk_raw = 0ULL;    // [C, C, B_in] BF16
    uint64_t a_qk = 0ULL;      // [C, C, B_ch] BF16
    uint64_t a_kk_m = 0ULL;    // [C, C, B_ch] BF16 (only when use_diag_inv16=true)
    uint64_t t_inv = 0ULL;     // [C, C, B_ch] BF16
    uint64_t w_buf = 0ULL;     // [128, C, B_ch] BF16
    uint64_t u_buf = 0ULL;     // [128, C, B_ch] BF16 (or FP32 when f32_aux=true)
    uint64_t delta = 0ULL;     // [128, C, B_ch] BF16 (hi part when delta_hilo=true)
    uint64_t delta_lo = 0ULL;  // [128, C, B_ch] BF16 residual (only when delta_hilo=true)
    uint64_t o_inter = 0ULL;   // [128, C, B_ch] BF16 (or FP32 when f32_io=true)
    uint64_t o_inter_lo = 0ULL;// [128, C, B_ch] BF16 (or FP32 when f32_io=true; only when state_hilo_fp32=true)
    uint64_t o_intra = 0ULL;   // [128, C, B_ch] BF16 (or FP32 when f32_aux=true)
    uint64_t o_intra_lo = 0ULL;// [128, C, B_ch] BF16 (or FP32 when f32_aux=true; only when delta_hilo=true)
    // Wave-22 full_hilo double-banked lo pointers & cross-term scratch (0 when full_hilo=false):
    uint64_t q_aux_lo = 0ULL;  // [128, C, B_ch] BF16 (bank 1 of q_aux)
    uint64_t k_aux_lo = 0ULL;  // [128, C, B_ch] BF16 (bank 1 of k_aux)
    uint64_t q_g_lo = 0ULL;    // [128, C, B_ch] BF16 (bank 1 of q_g)
    uint64_t k_bg_lo = 0ULL;   // [128, C, B_ch] BF16 (bank 1 of k_bg)
    uint64_t v_b_lo = 0ULL;    // [128, C, B_ch] BF16 (bank 1 of v_b)
    uint64_t k_end_lo = 0ULL;  // [128, C, B_ch] BF16 (bank 1 of k_end)
    uint64_t aux0_lo = 0ULL;   // [128, C, B_ch] BF16 (bank 1 of aux0 = k_mid_r_lo)
    uint64_t kk_lh = 0ULL;     // [C, C, B_ch] FP32
    uint64_t kk_hl = 0ULL;     // [C, C, B_ch] FP32
    uint64_t qk_lh = 0ULL;     // [C, C, B_ch] FP32
    uint64_t qk_hl = 0ULL;     // [C, C, B_ch] FP32
    uint64_t a_qk_lo = 0ULL;   // [C, C, B_ch] BF16 (bank 1 of a_qk)
    uint64_t t_inv_lo = 0ULL;  // [C, C, B_ch] BF16 (bank 1 of t_inv)
    uint64_t w_buf_lo = 0ULL;  // [128, C, B_ch] BF16
    uint64_t w_hh = 0ULL;      // [128, C, B_ch] FP32
    uint64_t w_lh = 0ULL;      // [128, C, B_ch] FP32
    uint64_t w_hl = 0ULL;      // [128, C, B_ch] FP32
    uint64_t u_hh = 0ULL;      // [128, C, B_ch] FP32
    uint64_t u_lh = 0ULL;      // [128, C, B_ch] FP32
    uint64_t u_hl = 0ULL;      // [128, C, B_ch] FP32
    uint64_t o_inter_ql = 0ULL;// [128, C, B_ch] FP32
    uint64_t o_intra_al = 0ULL;// [128, C, B_ch] FP32
    // Hot recurrent state workspace (placed in SRAM if available, else HBM):
    uint64_t h_f32 = 0ULL;     // [128, 128, HV] FP32
    uint64_t h_bf16 = 0ULL;    // [128, 128, HV] BF16 (hi part when state_hilo_fp32=true)
    uint64_t h_lo_bf16 = 0ULL; // [128, 128, HV] BF16 residual (only when state_hilo_fp32=true)
    uint64_t dh_buf = 0ULL;    // [128, 128, HV] FP32 (or BF16)
    uint64_t dh_lo_buf = 0ULL; // [128, 128, HV] FP32 (or BF16; only when delta_hilo=true)
    uint64_t dh_kl_buf = 0ULL; // [128, 128, HV] FP32 (only when full_hilo=true)
    uint64_t wh_buf = 0ULL;    // [128, C, HV] BF16 (or FP32 when f32_io=true)
    uint64_t c2m_w128 = 0ULL, c2m_u128 = 0ULL, c2m_k128 = 0ULL, c2m_q128 = 0ULL, c2m_aqk128 = 0ULL;
    uint64_t c2m_w1o = 0ULL, c2m_k0e = 0ULL, c2m_q1o = 0ULL, c2m_u0e = 0ULL, c2m_w0e = 0ULL, c2m_u1o = 0ULL;
    uint64_t c2m_p = 0ULL, c2m_q1k0 = 0ULL, c2m_pw0 = 0ULL, c2m_pu0 = 0ULL, c2m_aux0 = 0ULL;
    uint64_t wh_lo_buf = 0ULL; // [128, C, HV] BF16 (or FP32 when f32_io=true; only when state_hilo_fp32=true)
    uint64_t wh_wl_buf = 0ULL; // [128, C, HV] FP32 (only when full_hilo=true)
    uint64_t hbm_bytes = 0ULL;
    uint64_t sram_bytes = 0ULL;
};

inline uint64_t required_sram_bytes(const WyConfig& cfg) noexcept {
    const uint64_t HV = cfg.num_v_heads;
    const uint64_t C  = cfg.chunk_size;
    uint64_t s = 0ULL;
    s += align256(HV * 128ULL * 128ULL * 4ULL); // h_f32
    s += align256(HV * 128ULL * 128ULL * 2ULL); // h_bf16
    if (cfg.state_hilo_fp32) {
        s += align256(HV * 128ULL * 128ULL * 2ULL); // h_lo_bf16
    }
    s += align256(HV * 128ULL * 128ULL * (cfg.dh_fp32 ? 4ULL : 2ULL)); // dh_buf
    if (cfg.delta_hilo) {
        s += align256(HV * 128ULL * 128ULL * (cfg.dh_fp32 ? 4ULL : 2ULL)); // dh_lo_buf
    }
    if (cfg.full_hilo) {
        s += align256(HV * 128ULL * 128ULL * 4ULL); // dh_kl_buf
    }
    const uint64_t io_eb = cfg.f32_io ? 4ULL : 2ULL;
    s += align256(HV * (cfg.use_c2m ? 128ULL : C) * 128ULL * io_eb); // wh_buf
    if (cfg.state_hilo_fp32) {
        s += align256(HV * C * 128ULL * io_eb);  // wh_lo_buf
    }
    if (cfg.full_hilo) {
        s += align256(HV * C * 128ULL * 4ULL);   // wh_wl_buf
    }
    return s;
}

inline ScratchLayout plan_scratch(const WyConfig& cfg, uint32_t seq_len,
                                  uint64_t hbm_base, uint64_t sram_base, uint64_t sram_cap) noexcept {
    ScratchLayout L{};
    const uint64_t C = cfg.chunk_size;
    const uint64_t H = cfg.num_k_heads;
    const uint64_t HV = cfg.num_v_heads;
    const uint64_t nc = (seq_len + C - 1ULL) / C;
    const uint64_t b_ch = nc * HV;
    const uint64_t b_qk = nc * H;
    const bool is_kda = (cfg.model == ModelKind::kKdaPerK);
    const bool kda_mid = is_kda && (C == 16ULL);
    const uint64_t b_in = is_kda ? b_ch : b_qk;

    uint64_t cur = 0ULL;
    auto alloc_h = [&](uint64_t bytes) -> uint64_t {
        const uint64_t va = hbm_base + cur;
        cur += align256(bytes);
        return va;
    };

    const uint64_t mat_ck_bf = C * 128ULL * 2ULL;
    const uint64_t mat_ck_f32 = C * 128ULL * 4ULL;
    const uint64_t mat_cc_bf = C * C * 2ULL;
    const uint64_t mat_cc_f32 = C * C * 4ULL;
    const uint64_t bank_mul = cfg.full_hilo ? 2ULL : 1ULL;
    L.q_aux  = alloc_h(bank_mul * b_in * mat_ck_bf);
    L.k_aux  = alloc_h(bank_mul * b_in * mat_ck_bf);
    L.q_g    = alloc_h(bank_mul * b_ch * mat_ck_bf);
    L.k_bg   = alloc_h(bank_mul * b_ch * mat_ck_bf);
    L.v_b    = alloc_h(bank_mul * b_ch * mat_ck_bf);
    L.k_end  = alloc_h(bank_mul * b_ch * mat_ck_bf);
    if (!is_kda) {
        L.aux0 = alloc_h(b_ch * (C + 1ULL) * 4ULL);
        L.aux1 = alloc_h(b_ch * C * 4ULL);
    } else if (kda_mid) {
        L.aux0 = alloc_h(bank_mul * b_ch * mat_ck_bf);
        L.aux1 = alloc_h(b_ch * 128ULL * 4ULL);
    } else {
        L.aux0 = alloc_h(b_ch * C * 128ULL * 4ULL);
        L.aux1 = alloc_h(2ULL * b_ch * 128ULL * 4ULL);
    }
    if (cfg.full_hilo) {
        L.q_aux_lo = L.q_aux + b_in * mat_ck_bf;
        L.k_aux_lo = L.k_aux + b_in * mat_ck_bf;
        L.q_g_lo   = L.q_g   + b_ch * mat_ck_bf;
        L.k_bg_lo  = L.k_bg  + b_ch * mat_ck_bf;
        L.v_b_lo   = L.v_b   + b_ch * mat_ck_bf;
        L.k_end_lo = L.k_end + b_ch * mat_ck_bf;
        L.aux0_lo  = L.aux0  + b_ch * mat_ck_bf;
        L.kk_raw   = alloc_h(b_in * mat_cc_f32);
        L.kk_lh    = alloc_h(b_in * mat_cc_f32);
        L.kk_hl    = alloc_h(b_in * mat_cc_f32);
        L.qk_raw   = alloc_h(b_in * mat_cc_f32);
        L.qk_lh    = alloc_h(b_in * mat_cc_f32);
        L.qk_hl    = alloc_h(b_in * mat_cc_f32);
    } else {
        L.kk_raw = alloc_h(b_in * mat_cc_bf);
        L.qk_raw = alloc_h(b_in * mat_cc_bf);
    }
    L.a_qk   = alloc_h(bank_mul * b_ch * mat_cc_bf);
    L.t_inv  = alloc_h(bank_mul * b_ch * mat_cc_bf);
    if (cfg.full_hilo) {
        L.a_qk_lo  = L.a_qk  + b_ch * mat_cc_bf;
        L.t_inv_lo = L.t_inv + b_ch * mat_cc_bf;
    }
    if (!cfg.full_hilo && cfg.use_diag_inv16 && C == 16ULL) {
        L.a_kk_m = alloc_h(b_ch * mat_cc_bf);
    }
    const uint64_t io_eb = cfg.f32_io ? 4ULL : 2ULL;
    const uint64_t aux_eb = cfg.f32_aux ? 4ULL : 2ULL;
    const uint64_t mat_ck_io = C * 128ULL * io_eb;
    const uint64_t mat_ck_aux = C * 128ULL * aux_eb;
    L.w_buf   = alloc_h(b_ch * mat_ck_bf);
    if (cfg.full_hilo) {
        L.w_buf_lo = alloc_h(b_ch * mat_ck_bf);
        L.w_hh     = alloc_h(b_ch * mat_ck_f32);
        L.w_lh     = alloc_h(b_ch * mat_ck_f32);
        L.w_hl     = alloc_h(b_ch * mat_ck_f32);
        L.u_hh     = alloc_h(b_ch * mat_ck_f32);
        L.u_lh     = alloc_h(b_ch * mat_ck_f32);
        L.u_hl     = alloc_h(b_ch * mat_ck_f32);
    }
    L.u_buf   = alloc_h(b_ch * mat_ck_aux);
    L.delta   = alloc_h(b_ch * mat_ck_bf);
    if (cfg.delta_hilo) {
        L.delta_lo = alloc_h(b_ch * mat_ck_bf);
    }
    L.o_inter = alloc_h(b_ch * mat_ck_io);
    if (cfg.state_hilo_fp32) {
        L.o_inter_lo = alloc_h(b_ch * mat_ck_io);
    }
    if (cfg.full_hilo) {
        L.o_inter_ql = alloc_h(b_ch * mat_ck_f32);
    }
    L.o_intra = alloc_h(b_ch * mat_ck_aux);
    if (cfg.delta_hilo) {
        L.o_intra_lo = alloc_h(b_ch * mat_ck_aux);
    }
    if (cfg.full_hilo) {
        L.o_intra_al = alloc_h(b_ch * mat_ck_f32);
    }

    const uint64_t need_sram = required_sram_bytes(cfg);
    if (cfg.use_sram_state && sram_base != 0ULL && sram_cap >= need_sram) {
        uint64_t sc = 0ULL;
        auto alloc_s = [&](uint64_t bytes) -> uint64_t {
            const uint64_t va = sram_base + sc;
            sc += align256(bytes);
            return va;
        };
        L.h_f32  = alloc_s(HV * 128ULL * 128ULL * 4ULL);
        L.h_bf16 = alloc_s(HV * 128ULL * 128ULL * 2ULL);
        if (cfg.state_hilo_fp32) L.h_lo_bf16 = alloc_s(HV * 128ULL * 128ULL * 2ULL);
        L.dh_buf = alloc_s(HV * 128ULL * 128ULL * (cfg.dh_fp32 ? 4ULL : 2ULL));
        if (cfg.delta_hilo) L.dh_lo_buf = alloc_s(HV * 128ULL * 128ULL * (cfg.dh_fp32 ? 4ULL : 2ULL));
        if (cfg.full_hilo)  L.dh_kl_buf = alloc_s(HV * 128ULL * 128ULL * 4ULL);
        L.wh_buf = alloc_s(HV * (cfg.use_c2m ? 128ULL : C) * 128ULL * io_eb);
        if (cfg.state_hilo_fp32) L.wh_lo_buf = alloc_s(HV * C * 128ULL * io_eb);
        if (cfg.full_hilo)       L.wh_wl_buf = alloc_s(HV * C * 128ULL * 4ULL);
        L.sram_bytes = sc;
    } else {
        L.h_f32  = alloc_h(HV * 128ULL * 128ULL * 4ULL);
        L.h_bf16 = alloc_h(HV * 128ULL * 128ULL * 2ULL);
        if (cfg.state_hilo_fp32) L.h_lo_bf16 = alloc_h(HV * 128ULL * 128ULL * 2ULL);
        L.dh_buf = alloc_h(HV * 128ULL * 128ULL * (cfg.dh_fp32 ? 4ULL : 2ULL));
        if (cfg.delta_hilo) L.dh_lo_buf = alloc_h(HV * 128ULL * 128ULL * (cfg.dh_fp32 ? 4ULL : 2ULL));
        if (cfg.full_hilo)  L.dh_kl_buf = alloc_h(HV * 128ULL * 128ULL * 4ULL);
        L.wh_buf = alloc_h(HV * (cfg.use_c2m ? 128ULL : C) * 128ULL * io_eb);
        if (cfg.state_hilo_fp32) L.wh_lo_buf = alloc_h(HV * C * 128ULL * io_eb);
        if (cfg.full_hilo)       L.wh_wl_buf = alloc_h(HV * C * 128ULL * 4ULL);
        L.sram_bytes = 0ULL;
    }
    if (cfg.use_c2m && !is_kda && C == 64ULL && nc >= 2ULL && (nc & 1ULL) == 0ULL) {
        const uint64_t b2 = (nc / 2ULL) * HV;
        const uint64_t m128 = 128ULL * 128ULL * 2ULL;
        const uint64_t m64k = 64ULL * 128ULL * 2ULL;
        const uint64_t m64  = 64ULL * 64ULL * 2ULL;
        L.c2m_w128   = alloc_h(b2 * m128);
        L.c2m_u128   = alloc_h(b2 * m128);
        L.c2m_k128   = alloc_h(b2 * m128);
        L.c2m_q128   = alloc_h(b2 * m128);
        L.c2m_aqk128 = alloc_h(b2 * m128);
        L.c2m_w1o    = alloc_h(b2 * m64k);
        L.c2m_k0e    = alloc_h(b2 * m64k);
        L.c2m_q1o    = alloc_h(b2 * m64k);
        L.c2m_u0e    = alloc_h(b2 * m64k);
        L.c2m_w0e    = alloc_h(b2 * m64k);
        L.c2m_u1o    = alloc_h(b2 * m64k);
        L.c2m_pw0    = alloc_h(b2 * m64k);
        L.c2m_pu0    = alloc_h(b2 * m64k);
        L.c2m_p      = alloc_h(b2 * m64);
        L.c2m_q1k0   = alloc_h(b2 * m64);
        L.c2m_aux0   = alloc_h(b2 * 129ULL * 4ULL);
    }
    L.hbm_bytes = cur;
    return L;
}

inline uint64_t required_scratch_bytes(const WyConfig& cfg, uint32_t max_seq_len,
                                       bool assume_sram = false) noexcept {
    const uint64_t sc = assume_sram ? required_sram_bytes(cfg) : 0ULL;
    return plan_scratch(cfg, max_seq_len, 0ULL, assume_sram ? 0x1000ULL : 0ULL, sc).hbm_bytes;
}

inline void free_plan(ge::DirectScalCard& card, WyPlan& plan) noexcept {
    if (plan.used_chain) {
        card.free_prepared_chain(plan.chain);
    }
    plan = WyPlan{};
}

// Build a persistent single-outer-barrier `PreparedChain` plan for one sequence chunked WY prefill.
inline bool build_plan(ge::DirectScalCard& card,
                       const ge::MmeDescriptorCache& mme_cache,
                       const WyKernelVas& kvas,
                       const WyConfig& cfg,
                       const WyIoAddrs& io,
                       uint64_t hbm_scratch_va,
                       uint64_t hbm_scratch_bytes,
                       uint64_t sram_va,
                       uint64_t sram_bytes,
                       WyPlan& out_plan,
                       std::string* err_msg = nullptr) {
    free_plan(card, out_plan);
    if (cfg.head_dim != 128u || cfg.val_dim != 128u || !cfg.dh_fp32 ||
        (cfg.chunk_size != 16u && cfg.chunk_size != 64u) ||
        cfg.num_k_heads == 0u || cfg.num_v_heads == 0u ||
        (cfg.num_v_heads % cfg.num_k_heads) != 0u) {
        if (err_msg) *err_msg = "Invalid WyConfig dimensions/chunk_size/dh_fp32";
        return false;
    }
    if (cfg.f32_io && !cfg.state_hilo_fp32) {
        if (err_msg) *err_msg = "f32_io requires state_hilo_fp32=true and wy_ops_hilo_va";
        return false;
    }
    if (cfg.f32_aux && !cfg.f32_io) {
        if (err_msg) *err_msg = "f32_aux requires f32_io=true and state_hilo_fp32=true";
        return false;
    }
    if (cfg.delta_hilo && !cfg.f32_aux) {
        if (err_msg) *err_msg = "delta_hilo requires f32_aux=true, f32_io=true, and state_hilo_fp32=true";
        return false;
    }
    if (cfg.full_hilo && (!cfg.delta_hilo || cfg.model != ModelKind::kKdaPerK || cfg.chunk_size != 16u)) {
        if (err_msg) *err_msg = "full_hilo requires delta_hilo=true, ModelKind::kKdaPerK, and chunk_size=16";
        return false;
    }
    const uint64_t eff_wy_ops_va = cfg.state_hilo_fp32 ? kvas.wy_ops_hilo_va : kvas.wy_ops_va;
    if (io.seq_len == 0u || io.start + io.seq_len > io.t_total || io.slot >= io.num_slots ||
        eff_wy_ops_va == 0ULL) {
        if (err_msg) {
            *err_msg = (cfg.state_hilo_fp32 && kvas.wy_ops_hilo_va == 0ULL)
                           ? "state_hilo_fp32 requires wy_ops_hilo_va (banz_wy_prefill_ops_hilo_bf16.o)"
                           : "Invalid WyIoAddrs or missing wy_ops_va";
        }
        return false;
    }
    const bool is_kda = (cfg.model == ModelKind::kKdaPerK);
    const bool kda_mid = is_kda && (cfg.chunk_size == 16u);
    if (is_kda && !kda_mid && kvas.kda_causal_va == 0ULL) {
        if (err_msg) *err_msg = "KDA C=64 requires kda_causal_va (kda_prefill_causal_bf16.o)";
        return false;
    }

    const ScratchLayout L = plan_scratch(cfg, io.seq_len, hbm_scratch_va, sram_va, sram_bytes);
    if (hbm_scratch_bytes < L.hbm_bytes) {
        if (err_msg) {
            *err_msg = "Insufficient HBM scratch: need " + std::to_string(L.hbm_bytes) +
                       ", got " + std::to_string(hbm_scratch_bytes);
        }
        return false;
    }

    const uint32_t C = cfg.chunk_size;
    const uint32_t H = cfg.num_k_heads;
    const uint32_t HV = cfg.num_v_heads;
    const uint32_t nc = (io.seq_len + C - 1u) / C;
    const uint32_t b_ch = nc * HV;
    const uint32_t b_qk = nc * H;
    const uint32_t b_in = is_kda ? b_ch : b_qk;
    const uint32_t seq_end = io.start + io.seq_len;
    const ge::BlockTpcTensor dummy_t = make_tpc_tensor_nd(hbm_scratch_va, ge::kTpcDtBf16, 128u, 1u);

    auto get_tmpl = [&](uint32_t batch, uint32_t m, uint32_t k, uint32_t n,
                        uint8_t ta, uint8_t tb, ge::MmeDType odt) -> const ge::MmeDescriptorTemplate* {
        ge::MmeShapeKey sk{};
        sk.batch = batch; sk.m = m; sk.k = k; sk.n = n;
        sk.dtype = ge::MmeDType::BF16; sk.trans_a = ta; sk.trans_b = tb; sk.out_dtype = odt;
        auto found = mme_cache.lookup(sk);
        if (!found.has_value()) return nullptr;
        out_plan.owned_tmpls.push_back(std::make_unique<ge::MmeDescriptorTemplate>(*found));
        return out_plan.owned_tmpls.back().get();
    };

    std::vector<ge::ChainOpSpec> ops;
    ops.reserve(24u + nc * (cfg.full_hilo ? 14u : (cfg.delta_hilo ? 10u : (cfg.state_hilo_fp32 ? 7u : 5u))));
    uint32_t tpc_cnt = 0u, mme_cnt = 0u;

    auto push_tpc = [&](const ge::TpcLaunchParams& tp, ge::ChainBarrierMode wm) {
        ge::ChainOpSpec sp{};
        sp.engine_group = ge::kScalGroupTpc;
        sp.wait_before = wm;
        sp.signal_after = true;
        sp.tpc = tp;
        ops.push_back(std::move(sp));
        ++tpc_cnt;
    };
    auto push_mme = [&](const ge::MmeDescriptorTemplate* tmpl,
                        uint64_t a, uint64_t b, uint64_t c, ge::ChainBarrierMode wm) {
        ge::ChainOpSpec sp{};
        sp.engine_group = ge::kScalGroupMme;
        sp.wait_before = wm;
        sp.signal_after = true;
        sp.mme_tmpl = tmpl;
        sp.mme_addr_a = a;
        sp.mme_addr_b = b;
        sp.mme_addr_c = c;
        ops.push_back(std::move(sp));
        ++mme_cnt;
    };

    // Helper: emit contiguous batch_gemm tiled over largest cached power-of-2 batch <= rem.
    auto emit_bgemm_tiled = [&](uint32_t total_b, uint32_t m, uint32_t k, uint32_t n,
                                uint8_t ta, uint8_t tb, ge::MmeDType odt,
                                uint64_t a_base, uint64_t b_base, uint64_t c_base,
                                ge::ChainBarrierMode first_wm) -> bool {
        const uint64_t sa = static_cast<uint64_t>(m) * k * 2ULL;
        const uint64_t sb = static_cast<uint64_t>(k) * n * 2ULL;
        const uint64_t sc = static_cast<uint64_t>(m) * n * (odt == ge::MmeDType::FP32 ? 4ULL : 2ULL);
        uint32_t done = 0u;
        while (done < total_b) {
            const uint32_t rem = total_b - done;
            uint32_t chunk_b = 0u;
            const ge::MmeDescriptorTemplate* tmpl = nullptr;
            for (uint32_t cand = std::min(rem, cfg.max_bgemm_batch); cand >= 16u; cand >>= 1u) {
                // Snap cand to largest power of 2 <= cand
                uint32_t p2 = 1u;
                while ((p2 << 1u) <= cand) p2 <<= 1u;
                if (p2 <= rem) {
                    tmpl = get_tmpl(p2, m, k, n, ta, tb, odt);
                    if (tmpl) { chunk_b = p2; break; }
                }
                if (p2 <= 16u) break;
                cand = p2;
            }
            if (!tmpl) {
                if (err_msg) {
                    *err_msg = "Missing cached BGEMM template rem=" + std::to_string(rem) +
                               " M=" + std::to_string(m) + " K=" + std::to_string(k) +
                               " N=" + std::to_string(n) + " ta=" + std::to_string(ta) +
                               " tb=" + std::to_string(tb);
                }
                return false;
            }
            push_mme(tmpl, a_base + done * sa, b_base + done * sb, c_base + done * sc,
                     (done == 0u) ? first_wm : ge::ChainBarrierMode::kNone);
            done += chunk_b;
        }
        return true;
    };

    auto make_wy_tp = [&](uint32_t mode, uint32_t c_arg,
                          uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint32_t flags,
                          float f0, float f1,
                          uint32_t g0, uint32_t g1) -> ge::TpcLaunchParams {
        ge::TpcLaunchParams tp{};
        tp.kernel_text_hbm_va = eff_wy_ops_va;
        tp.small_vlm = false;
        tp.tensors.assign(15u, dummy_t);
        tp.srfs = {mode, c_arg, p0, p1, p2, p3, flags, f32_bits(f0), f32_bits(f1)};
        uint32_t bx0 = 1u, bx1 = 1u;
        balance_grid_2d(g0, g1, bx0, bx1);
        tp.grid_size[0] = g0; tp.grid_size[1] = g1;
        tp.box_size[0]  = bx0; tp.box_size[1] = bx1;
        return tp;
    };

    // ---- Stage 0: Prep (Mode 0 GDN or Mode 2 KDA) + State Init (Mode 3) ----
    {
        const uint32_t pflags = (kda_mid ? 2u : 0u) | (cfg.full_hilo ? kWyFlagFullHilo : 0u);
        const uint32_t b_bank = cfg.full_hilo ? (2u * b_ch) : b_ch;
        const uint32_t b_in_bank = cfg.full_hilo ? (2u * b_in) : b_in;
        auto tp = make_wy_tp(is_kda ? 2u : 0u, C,
                             io.start, seq_end, nc, cfg.fuse_gating ? 1u : 0u, pflags,
                             cfg.q_scale, cfg.lower_bound, HV, nc);
        if (!is_kda && C == 64u && cfg.fuse_gating && !cfg.full_hilo && !cfg.state_hilo_fp32 &&
            kvas.wy_fast_va != 0ULL && (kvas.wy_fast_modes & 1u) != 0u) {
            tp.kernel_text_hbm_va = kvas.wy_fast_va;
        }
        tp.tensors[0] = make_tpc_tensor_nd(io.q, ge::kTpcDtBf16, 128u, H, io.t_total);
        tp.tensors[1] = make_tpc_tensor_nd(io.k, ge::kTpcDtBf16, 128u, H, io.t_total);
        tp.tensors[2] = make_tpc_tensor_nd(io.v, ge::kTpcDtBf16, 128u, HV, io.t_total);
        tp.tensors[3] = is_kda
                            ? make_tpc_tensor_nd(io.a_or_g, ge::kTpcDtBf16, 128u, HV, io.t_total)
                            : make_tpc_tensor_nd(io.a_or_g, ge::kTpcDtFp32, HV, io.t_total);
        tp.tensors[4] = make_tpc_tensor_nd(io.b_or_beta, ge::kTpcDtFp32, HV, io.t_total);
        tp.tensors[5] = make_tpc_tensor_nd(io.a_log, ge::kTpcDtFp32, HV);
        tp.tensors[6] = is_kda
                            ? make_tpc_tensor_nd(io.dt_bias, ge::kTpcDtFp32, 128u, HV)
                            : make_tpc_tensor_nd(io.dt_bias, ge::kTpcDtFp32, HV);
        tp.tensors[7]  = make_tpc_tensor_nd(L.q_aux, ge::kTpcDtBf16, 128u, C, b_in_bank);
        tp.tensors[8]  = make_tpc_tensor_nd(L.k_aux, ge::kTpcDtBf16, 128u, C, b_in_bank);
        tp.tensors[9]  = make_tpc_tensor_nd(L.q_g,   ge::kTpcDtBf16, 128u, C, b_bank);
        tp.tensors[10] = make_tpc_tensor_nd(L.k_bg,  ge::kTpcDtBf16, 128u, C, b_bank);
        tp.tensors[11] = make_tpc_tensor_nd(L.v_b,   ge::kTpcDtBf16, 128u, C, b_bank);
        tp.tensors[12] = make_tpc_tensor_nd(L.k_end, ge::kTpcDtBf16, 128u, C, b_bank);
        if (!is_kda) {
            tp.tensors[13] = make_tpc_tensor_nd(L.aux0, ge::kTpcDtFp32, C + 1u, b_ch);
            tp.tensors[14] = make_tpc_tensor_nd(L.aux1, ge::kTpcDtFp32, C, b_ch);
        } else if (kda_mid) {
            tp.tensors[13] = make_tpc_tensor_nd(L.aux0, ge::kTpcDtBf16, 128u, C, b_bank);
            tp.tensors[14] = make_tpc_tensor_nd(L.aux1, ge::kTpcDtFp32, 128u, b_ch);
        } else {
            tp.tensors[13] = make_tpc_tensor_nd(L.aux0, ge::kTpcDtFp32, 128u, C, b_ch);
            tp.tensors[14] = make_tpc_tensor_nd(L.aux1, ge::kTpcDtFp32, 128u, 2u * b_ch);
        }
        push_tpc(tp, ge::ChainBarrierMode::kNone);
    }

    const ge::MmeDType aux_dt = cfg.f32_aux ? ge::MmeDType::FP32 : ge::MmeDType::BF16;
    const ge::TpcTensorDataType aux_tpc_dt = cfg.f32_aux ? ge::kTpcDtFp32 : ge::kTpcDtBf16;
    const ge::TpcTensorDataType io_tpc_dt = cfg.f32_io ? ge::kTpcDtFp32 : ge::kTpcDtBf16;
    if (cfg.max_stage >= 1u) {
    // ---- Stage 1: Intra-chunk KK & QK (parallel MME BGEMMs, or kda_prefill_causal for KDA C=64) ----
    if (!is_kda || kda_mid) {
        const uint64_t kr_va = kda_mid ? L.aux0 : L.k_aux;
        const ge::MmeDType kk_dt = cfg.full_hilo ? ge::MmeDType::FP32 : ge::MmeDType::BF16;
        if (!emit_bgemm_tiled(b_in, C, 128u, C, 0u, 1u, kk_dt,
                              L.k_aux, kr_va, L.kk_raw, ge::ChainBarrierMode::kWaitTpc)) {
            return false;
        }
        if (cfg.full_hilo) {
            if (!emit_bgemm_tiled(b_in, C, 128u, C, 0u, 1u, ge::MmeDType::FP32,
                                  L.k_aux_lo, kr_va, L.kk_lh, ge::ChainBarrierMode::kNone) ||
                !emit_bgemm_tiled(b_in, C, 128u, C, 0u, 1u, ge::MmeDType::FP32,
                                  L.k_aux, L.aux0_lo, L.kk_hl, ge::ChainBarrierMode::kNone)) {
                return false;
            }
        }
        if (!emit_bgemm_tiled(b_in, C, 128u, C, 0u, 1u, kk_dt,
                              L.q_aux, kr_va, L.qk_raw, ge::ChainBarrierMode::kNone)) {
            return false;
        }
        if (cfg.full_hilo) {
            if (!emit_bgemm_tiled(b_in, C, 128u, C, 0u, 1u, ge::MmeDType::FP32,
                                  L.q_aux_lo, kr_va, L.qk_lh, ge::ChainBarrierMode::kNone) ||
                !emit_bgemm_tiled(b_in, C, 128u, C, 0u, 1u, ge::MmeDType::FP32,
                                  L.q_aux, L.aux0_lo, L.qk_hl, ge::ChainBarrierMode::kNone)) {
                return false;
            }
        }
        // Overlap state init (TPC) with MME KK/QK! Wait for Stage-0 TPCs first (`kWyStateInitWaitMode`)
        // so fast/idle TPCs cannot run Mode 3 early and spoof KK/QK's shared TPC SOB barrier.
        const uint32_t s3_flags = cfg.state_hilo_fp32 ? kWyFlagHiloFp32 : 0u;
        auto ts = make_wy_tp(3u, C, HV, io.slot, io.has_init ? 1u : 0u, 0u, s3_flags, 0.0f, 0.0f, 128u, HV);
        ts.tensors[0] = make_tpc_tensor_nd(io.ssm_in, ge::kTpcDtFp32, 128u, 128u, HV, io.num_slots);
        ts.tensors[3] = make_tpc_tensor_nd(L.h_f32,   ge::kTpcDtFp32, 128u, 128u, HV);
        ts.tensors[4] = make_tpc_tensor_nd(L.h_bf16,  ge::kTpcDtBf16, 128u, 128u, HV);
        if (cfg.state_hilo_fp32) {
            ts.tensors[5] = make_tpc_tensor_nd(L.h_lo_bf16, ge::kTpcDtBf16, 128u, 128u, HV);
        }
        push_tpc(ts, kWyStateInitWaitMode);
    } else {
        // KDA C=64: exact per-K causal intra-chunk dot using existing kda_prefill_causal_bf16.o.
        const uint64_t beta_va = L.aux1 + static_cast<uint64_t>(b_ch) * 128ULL * 4ULL;
        const uint32_t n_blk = (C + 15u) >> 4u;
        auto mk_kda_c = [&](uint64_t q_va, uint64_t out_va, uint32_t strict, uint32_t use_beta,
                            ge::ChainBarrierMode wm) {
            ge::TpcLaunchParams tp{};
            tp.kernel_text_hbm_va = kvas.kda_causal_va;
            tp.small_vlm = false;
            tp.tensors = {
                make_tpc_tensor_nd(q_va,    ge::kTpcDtBf16, 128u, C, b_ch, 1u),
                make_tpc_tensor_nd(L.k_aux, ge::kTpcDtBf16, 128u, C, b_ch, 1u),
                make_tpc_tensor_nd(L.aux0,  ge::kTpcDtFp32, 128u, C, b_ch, 1u),
                make_tpc_tensor_nd(beta_va, ge::kTpcDtFp32, 128u, b_ch, 1u, 1u),
                make_tpc_tensor_nd(out_va,  ge::kTpcDtBf16, C, C, b_ch, 1u),
            };
            tp.srfs = {C, 128u, f32_bits(1.0f), strict, use_beta, 1u};
            uint32_t bx0 = 1u, bx1 = 1u;
            balance_grid_2d(n_blk, b_ch, bx0, bx1);
            tp.grid_size[0] = n_blk; tp.grid_size[1] = b_ch; tp.grid_size[2] = 1u;
            tp.box_size[0]  = bx0;   tp.box_size[1]  = bx1;  tp.box_size[2]  = 1u;
            push_tpc(tp, wm);
        };
        mk_kda_c(L.k_aux, L.kk_raw, 1u, 1u, ge::ChainBarrierMode::kWaitTpc);
        mk_kda_c(L.q_aux, L.qk_raw, 0u, 0u, ge::ChainBarrierMode::kNone);
        const uint32_t s3_flags = cfg.state_hilo_fp32 ? kWyFlagHiloFp32 : 0u;
        auto ts = make_wy_tp(3u, C, HV, io.slot, io.has_init ? 1u : 0u, 0u, s3_flags, 0.0f, 0.0f, 128u, HV);
        ts.tensors[0] = make_tpc_tensor_nd(io.ssm_in, ge::kTpcDtFp32, 128u, 128u, HV, io.num_slots);
        ts.tensors[3] = make_tpc_tensor_nd(L.h_f32,   ge::kTpcDtFp32, 128u, 128u, HV);
        ts.tensors[4] = make_tpc_tensor_nd(L.h_bf16,  ge::kTpcDtBf16, 128u, 128u, HV);
        if (cfg.state_hilo_fp32) {
            ts.tensors[5] = make_tpc_tensor_nd(L.h_lo_bf16, ge::kTpcDtBf16, 128u, 128u, HV);
        }
        // Wave 8.1: Guard against shared TPC SOB spoofing if kk_raw uses < 24 active TPCs.
        push_tpc(ts, kWyStateInitWaitMode);
    }

    }
    if (cfg.max_stage >= 2u) {
    // ---- Stage 2: Causal Mask + GDN Decay + Unit Lower-Tri Inverse T_inv = (I + A_kk)^-1 ----
    const bool ext_inv16 = (!cfg.full_hilo && cfg.use_diag_inv16 && C == 16u && kvas.diag_inv16_va != 0ULL);
    const bool use_bi16_f32 = (!is_kda && C == 64u && !ext_inv16 && !cfg.full_hilo && !cfg.state_hilo_fp32 &&
                               kvas.bi16_f32_cache != nullptr && kvas.wy_fast_va != 0ULL &&
                               (kvas.wy_fast_modes & 2u) != 0u);
    if (use_bi16_f32) {
        auto emit_f32_bgemm = [&](uint32_t total_b, uint32_t sz, uint64_t a_va, uint64_t b_va, uint64_t c_va,
                                  ge::ChainBarrierMode first_wm) -> bool {
            const uint64_t stride_b = uint64_t(sz) * uint64_t(sz) * 4ULL;
            uint32_t done = 0u;
            while (done < total_b) {
                const uint32_t rem = total_b - done;
                uint32_t chunk_b = 0u;
                const ge::MmeDescriptorTemplate* tmpl = nullptr;
                for (uint32_t p2 = 1024u; p2 >= 16u; p2 >>= 1u) {
                    if (p2 <= rem) {
                        ge::MmeShapeKey key{};
                        key.m = sz; key.k = sz; key.n = sz;
                        key.dtype = ge::MmeDType::FP32;
                        key.out_dtype = ge::MmeDType::FP32;
                        key.trans_a = 0u; key.trans_b = 0u;
                        key.batch = p2;
                        auto found = kvas.bi16_f32_cache->lookup(key);
                        if (found.has_value()) {
                            out_plan.owned_tmpls.push_back(std::make_unique<ge::MmeDescriptorTemplate>(*found));
                            tmpl = out_plan.owned_tmpls.back().get();
                            chunk_b = p2;
                            break;
                        }
                    }
                }
                if (!tmpl) {
                    if (err_msg) *err_msg = "Missing bi16 FP32 BGEMM sz=" + std::to_string(sz) + " rem=" + std::to_string(rem);
                    return false;
                }
                push_mme(tmpl, a_va + uint64_t(done) * stride_b, b_va + uint64_t(done) * stride_b,
                         c_va + uint64_t(done) * stride_b, (done == 0u) ? first_wm : ge::ChainBarrierMode::kNone);
                done += chunk_b;
            }
            return true;
        };
        // [Q4.8] Exact IEEE-FP32 16->32->64 block-inverse via 3x TF32 (hi+lo), ZERO extra HBM scratch!
        const uint64_t s16 = uint64_t(2u * b_ch) * 16ULL * 16ULL * 4ULL; // 4 MiB @ T=4096
        const uint64_t s32 = uint64_t(b_ch) * 32ULL * 32ULL * 4ULL;      // 8 MiB @ T=4096
        const uint64_t de_h = L.w_buf + 0ULL * s16;
        const uint64_t de_l = L.w_buf + 1ULL * s16;
        const uint64_t do_h = L.w_buf + 2ULL * s16;
        const uint64_t do_l = L.w_buf + 3ULL * s16;
        const uint64_t a10_h = L.w_buf + 4ULL * s16;
        const uint64_t a10_l = L.w_buf + 5ULL * s16;
        const uint64_t th    = L.w_buf + 6ULL * s16;
        const uint64_t tl    = L.w_buf + 7ULL * s16;
        const uint64_t p0_v  = L.o_inter + 0ULL * s16;
        const uint64_t p1_v  = L.o_inter + 1ULL * s16;
        const uint64_t p2_v  = L.o_inter + 2ULL * s16;
        const uint64_t r0_v  = L.o_inter + 0ULL * s32;
        const uint64_t r1_v  = L.o_inter + 1ULL * s32;
        const uint64_t r2_v  = L.o_inter + 2ULL * s32;
        const uint64_t t0_h  = L.o_intra + 0ULL * s32;
        const uint64_t t0_l  = L.o_intra + 1ULL * s32;
        const uint64_t t1_h  = L.o_intra + 2ULL * s32;
        const uint64_t t1_l  = L.o_intra + 3ULL * s32;
        const uint64_t abl_h = L.u_buf + 0ULL * s32;
        const uint64_t abl_l = L.u_buf + 1ULL * s32;
        const uint64_t uh    = L.u_buf + 2ULL * s32;
        const uint64_t ul    = L.u_buf + 3ULL * s32;

        auto tp = make_wy_tp(1u, C, HV, H, nc, 0u, 2u, 0.0f, 0.0f, b_ch, 1u);
        tp.kernel_text_hbm_va = kvas.wy_fast_va;
        tp.tensors[0]  = make_tpc_tensor_nd(L.kk_raw, ge::kTpcDtBf16, C, C, b_in);
        tp.tensors[1]  = make_tpc_tensor_nd(L.qk_raw, ge::kTpcDtBf16, C, C, b_in);
        tp.tensors[2]  = make_tpc_tensor_nd(L.aux0,   ge::kTpcDtFp32, C + 1u, b_ch);
        tp.tensors[3]  = make_tpc_tensor_nd(L.aux1,   ge::kTpcDtFp32, C, b_ch);
        tp.tensors[4]  = make_tpc_tensor_nd(L.a_qk,   ge::kTpcDtBf16, C, C, b_ch);
        tp.tensors[5]  = make_tpc_tensor_nd(de_h,     ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        tp.tensors[6]  = make_tpc_tensor_nd(de_l,     ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        tp.tensors[7]  = make_tpc_tensor_nd(do_h,     ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        tp.tensors[8]  = make_tpc_tensor_nd(do_l,     ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        tp.tensors[9]  = make_tpc_tensor_nd(a10_h,    ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        tp.tensors[10] = make_tpc_tensor_nd(a10_l,    ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        tp.tensors[11] = make_tpc_tensor_nd(abl_h,    ge::kTpcDtFp32, 32u, 32u, b_ch);
        tp.tensors[12] = make_tpc_tensor_nd(abl_l,    ge::kTpcDtFp32, 32u, 32u, b_ch);
        push_tpc(tp, ge::ChainBarrierMode::kWaitMme);

        if (!emit_f32_bgemm(2u * b_ch, 16u, a10_h, de_h, p0_v, ge::ChainBarrierMode::kWaitTpc) ||
            !emit_f32_bgemm(2u * b_ch, 16u, a10_h, de_l, p1_v, ge::ChainBarrierMode::kNone) ||
            !emit_f32_bgemm(2u * b_ch, 16u, a10_l, de_h, p2_v, ge::ChainBarrierMode::kNone)) return false;

        auto t8 = make_wy_tp(8u, C, b_ch, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 2u * b_ch, 1u);
        t8.kernel_text_hbm_va = kvas.wy_fast_va;
        t8.tensors[0] = make_tpc_tensor_nd(p0_v, ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        t8.tensors[1] = make_tpc_tensor_nd(p1_v, ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        t8.tensors[2] = make_tpc_tensor_nd(p2_v, ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        t8.tensors[3] = make_tpc_tensor_nd(th,   ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        t8.tensors[4] = make_tpc_tensor_nd(tl,   ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        push_tpc(t8, ge::ChainBarrierMode::kWaitMme);

        if (!emit_f32_bgemm(2u * b_ch, 16u, do_h, th, p0_v, ge::ChainBarrierMode::kWaitTpc) ||
            !emit_f32_bgemm(2u * b_ch, 16u, do_h, tl, p1_v, ge::ChainBarrierMode::kNone) ||
            !emit_f32_bgemm(2u * b_ch, 16u, do_l, th, p2_v, ge::ChainBarrierMode::kNone)) return false;

        auto t9 = make_wy_tp(9u, C, b_ch, 0u, 0u, 0u, 0u, 0.0f, 0.0f, b_ch, 1u);
        t9.kernel_text_hbm_va = kvas.wy_fast_va;
        t9.tensors[0]  = make_tpc_tensor_nd(p0_v, ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        t9.tensors[1]  = make_tpc_tensor_nd(p1_v, ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        t9.tensors[2]  = make_tpc_tensor_nd(p2_v, ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        t9.tensors[3]  = make_tpc_tensor_nd(de_h, ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        t9.tensors[4]  = make_tpc_tensor_nd(de_l, ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        t9.tensors[5]  = make_tpc_tensor_nd(do_h, ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        t9.tensors[6]  = make_tpc_tensor_nd(do_l, ge::kTpcDtFp32, 16u, 16u, 2u * b_ch);
        t9.tensors[7]  = make_tpc_tensor_nd(t0_h, ge::kTpcDtFp32, 32u, 32u, b_ch);
        t9.tensors[8]  = make_tpc_tensor_nd(t0_l, ge::kTpcDtFp32, 32u, 32u, b_ch);
        t9.tensors[9]  = make_tpc_tensor_nd(t1_h, ge::kTpcDtFp32, 32u, 32u, b_ch);
        t9.tensors[10] = make_tpc_tensor_nd(t1_l, ge::kTpcDtFp32, 32u, 32u, b_ch);
        push_tpc(t9, ge::ChainBarrierMode::kWaitMme);

        if (!emit_f32_bgemm(b_ch, 32u, abl_h, t0_h, r0_v, ge::ChainBarrierMode::kWaitTpc) ||
            !emit_f32_bgemm(b_ch, 32u, abl_h, t0_l, r1_v, ge::ChainBarrierMode::kNone) ||
            !emit_f32_bgemm(b_ch, 32u, abl_l, t0_h, r2_v, ge::ChainBarrierMode::kNone)) return false;

        auto t10 = make_wy_tp(10u, C, b_ch, 0u, 0u, 0u, 0u, 0.0f, 0.0f, b_ch, 1u);
        t10.kernel_text_hbm_va = kvas.wy_fast_va;
        t10.tensors[0] = make_tpc_tensor_nd(r0_v, ge::kTpcDtFp32, 32u, 32u, b_ch);
        t10.tensors[1] = make_tpc_tensor_nd(r1_v, ge::kTpcDtFp32, 32u, 32u, b_ch);
        t10.tensors[2] = make_tpc_tensor_nd(r2_v, ge::kTpcDtFp32, 32u, 32u, b_ch);
        t10.tensors[3] = make_tpc_tensor_nd(uh,   ge::kTpcDtFp32, 32u, 32u, b_ch);
        t10.tensors[4] = make_tpc_tensor_nd(ul,   ge::kTpcDtFp32, 32u, 32u, b_ch);
        push_tpc(t10, ge::ChainBarrierMode::kWaitMme);

        if (!emit_f32_bgemm(b_ch, 32u, t1_h, uh, r0_v, ge::ChainBarrierMode::kWaitTpc) ||
            !emit_f32_bgemm(b_ch, 32u, t1_h, ul, r1_v, ge::ChainBarrierMode::kNone) ||
            !emit_f32_bgemm(b_ch, 32u, t1_l, uh, r2_v, ge::ChainBarrierMode::kNone)) return false;

        auto t11 = make_wy_tp(11u, C, b_ch, 0u, 0u, 0u, 0u, 0.0f, 0.0f, b_ch, 1u);
        t11.kernel_text_hbm_va = kvas.wy_fast_va;
        t11.tensors[0] = make_tpc_tensor_nd(r0_v,    ge::kTpcDtFp32, 32u, 32u, b_ch);
        t11.tensors[1] = make_tpc_tensor_nd(r1_v,    ge::kTpcDtFp32, 32u, 32u, b_ch);
        t11.tensors[2] = make_tpc_tensor_nd(r2_v,    ge::kTpcDtFp32, 32u, 32u, b_ch);
        t11.tensors[3] = make_tpc_tensor_nd(t0_h,    ge::kTpcDtFp32, 32u, 32u, b_ch);
        t11.tensors[4] = make_tpc_tensor_nd(t0_l,    ge::kTpcDtFp32, 32u, 32u, b_ch);
        t11.tensors[5] = make_tpc_tensor_nd(t1_h,    ge::kTpcDtFp32, 32u, 32u, b_ch);
        t11.tensors[6] = make_tpc_tensor_nd(t1_l,    ge::kTpcDtFp32, 32u, 32u, b_ch);
        t11.tensors[7] = make_tpc_tensor_nd(L.t_inv, ge::kTpcDtBf16, C, C, b_ch);
        push_tpc(t11, ge::ChainBarrierMode::kWaitMme);
    } else {
        const ge::ChainBarrierMode wm =
            (!is_kda || kda_mid) ? ge::ChainBarrierMode::kWaitMme : ge::ChainBarrierMode::kWaitTpc;
        const uint32_t m1_flags = (ext_inv16 ? 1u : 0u) | (cfg.full_hilo ? kWyFlagFullHilo : 0u);
        const ge::TpcTensorDataType m1_in_dt = cfg.full_hilo ? ge::kTpcDtFp32 : ge::kTpcDtBf16;
        const uint32_t m1_out_b = cfg.full_hilo ? (2u * b_ch) : b_ch;
        auto tp = make_wy_tp(1u, C, HV, H, nc, is_kda ? 1u : 0u, m1_flags,
                             0.0f, 0.0f, b_ch, 1u);
        if (!is_kda && C == 64u && !ext_inv16 && !cfg.full_hilo && !cfg.state_hilo_fp32 &&
            kvas.wy_fast_va != 0ULL && (kvas.wy_fast_modes & 2u) != 0u) {
            tp.kernel_text_hbm_va = kvas.wy_fast_va;
        }
        tp.tensors[0] = make_tpc_tensor_nd(L.kk_raw, m1_in_dt, C, C, b_in);
        tp.tensors[1] = make_tpc_tensor_nd(L.qk_raw, m1_in_dt, C, C, b_in);
        tp.tensors[2] = is_kda ? dummy_t : make_tpc_tensor_nd(L.aux0, ge::kTpcDtFp32, C + 1u, b_ch);
        tp.tensors[3] = is_kda ? dummy_t : make_tpc_tensor_nd(L.aux1, ge::kTpcDtFp32, C, b_ch);
        tp.tensors[4] = make_tpc_tensor_nd(L.a_qk,   ge::kTpcDtBf16, C, C, m1_out_b);
        tp.tensors[5] = make_tpc_tensor_nd(ext_inv16 ? L.a_kk_m : L.t_inv, ge::kTpcDtBf16, C, C, m1_out_b);
        if (cfg.full_hilo) {
            tp.tensors[6] = make_tpc_tensor_nd(L.kk_lh, ge::kTpcDtFp32, C, C, b_in);
            tp.tensors[7] = make_tpc_tensor_nd(L.kk_hl, ge::kTpcDtFp32, C, C, b_in);
            tp.tensors[8] = make_tpc_tensor_nd(L.qk_lh, ge::kTpcDtFp32, C, C, b_in);
            tp.tensors[9] = make_tpc_tensor_nd(L.qk_hl, ge::kTpcDtFp32, C, C, b_in);
        }
        push_tpc(tp, wm);
    }
    if (ext_inv16) {
        ge::TpcLaunchParams tp{};
        tp.kernel_text_hbm_va = kvas.diag_inv16_va;
        tp.small_vlm = false;
        tp.tensors = {
            make_tpc_tensor_nd(L.a_kk_m, ge::kTpcDtBf16, 16u, 16u, b_ch),
            make_tpc_tensor_nd(L.t_inv,  ge::kTpcDtBf16, 16u, 16u, b_ch),
        };
        tp.srfs = {b_ch, 0u /*out BF16*/, f32_bits(1.0f)};
        tp.grid_size[0] = b_ch;
        tp.box_size[0] = std::max(4u, ((b_ch + 23u) / 24u + 3u) & ~3u);
        push_tpc(tp, ge::ChainBarrierMode::kWaitTpc);
    }

    }
    if (cfg.max_stage >= 3u) {
    // ---- Stage 3: All-Chunk Parallel WY Factors W = T_inv @ k_bg, U = T_inv @ v_b ----
    if (cfg.full_hilo) {
        if (!emit_bgemm_tiled(b_ch, C, C, 128u, 0u, 0u, ge::MmeDType::FP32,
                              L.t_inv, L.k_bg, L.w_hh, ge::ChainBarrierMode::kWaitTpc) ||
            !emit_bgemm_tiled(b_ch, C, C, 128u, 0u, 0u, ge::MmeDType::FP32,
                              L.t_inv_lo, L.k_bg, L.w_lh, ge::ChainBarrierMode::kNone) ||
            !emit_bgemm_tiled(b_ch, C, C, 128u, 0u, 0u, ge::MmeDType::FP32,
                              L.t_inv, L.k_bg_lo, L.w_hl, ge::ChainBarrierMode::kNone) ||
            !emit_bgemm_tiled(b_ch, C, C, 128u, 0u, 0u, ge::MmeDType::FP32,
                              L.t_inv, L.v_b, L.u_hh, ge::ChainBarrierMode::kNone) ||
            !emit_bgemm_tiled(b_ch, C, C, 128u, 0u, 0u, ge::MmeDType::FP32,
                              L.t_inv_lo, L.v_b, L.u_lh, ge::ChainBarrierMode::kNone) ||
            !emit_bgemm_tiled(b_ch, C, C, 128u, 0u, 0u, ge::MmeDType::FP32,
                              L.t_inv, L.v_b_lo, L.u_hl, ge::ChainBarrierMode::kNone)) {
            return false;
        }
        const uint32_t all_rows = b_ch * C;
        auto t7 = make_wy_tp(7u, C, all_rows, 0u, 0u, 0u, 0u, 0.0f, 0.0f, all_rows, 1u);
        t7.tensors[0] = make_tpc_tensor_nd(L.w_hh,     ge::kTpcDtFp32, 128u, all_rows);
        t7.tensors[1] = make_tpc_tensor_nd(L.w_lh,     ge::kTpcDtFp32, 128u, all_rows);
        t7.tensors[2] = make_tpc_tensor_nd(L.w_hl,     ge::kTpcDtFp32, 128u, all_rows);
        t7.tensors[3] = make_tpc_tensor_nd(L.u_hh,     ge::kTpcDtFp32, 128u, all_rows);
        t7.tensors[4] = make_tpc_tensor_nd(L.u_lh,     ge::kTpcDtFp32, 128u, all_rows);
        t7.tensors[5] = make_tpc_tensor_nd(L.u_hl,     ge::kTpcDtFp32, 128u, all_rows);
        t7.tensors[6] = make_tpc_tensor_nd(L.w_buf,    ge::kTpcDtBf16, 128u, all_rows);
        t7.tensors[7] = make_tpc_tensor_nd(L.w_buf_lo, ge::kTpcDtBf16, 128u, all_rows);
        t7.tensors[8] = make_tpc_tensor_nd(L.u_buf,    ge::kTpcDtFp32, 128u, all_rows);
        if (!validate_wy_mode7_dtypes(t7, err_msg)) {
            out_plan.owned_tmpls.clear();
            return false;
        }
        push_tpc(t7, ge::ChainBarrierMode::kWaitMme);
    } else {
        if (!emit_bgemm_tiled(b_ch, C, C, 128u, 0u, 0u, ge::MmeDType::BF16,
                              L.t_inv, L.k_bg, L.w_buf, ge::ChainBarrierMode::kWaitTpc)) {
            return false;
        }
        if (!emit_bgemm_tiled(b_ch, C, C, 128u, 0u, 0u, aux_dt,
                              L.t_inv, L.v_b, L.u_buf, ge::ChainBarrierMode::kNone)) {
            return false;
        }
    }

    }
    const bool do_c2m = (cfg.use_c2m && !is_kda && C == 64u && nc >= 2u && (nc & 1u) == 0u &&
                         !cfg.full_hilo && !cfg.state_hilo_fp32 && !cfg.delta_hilo &&
                         !cfg.f32_io && !cfg.f32_aux && L.c2m_w128 != 0ULL &&
                         kvas.wy_c2m_va != 0ULL && kvas.c2m_cache != nullptr);
    const uint32_t C_s4  = do_c2m ? 128u : C;
    const uint32_t nc_s4 = do_c2m ? (nc >> 1) : nc;
    const uint32_t b_s4  = nc_s4 * HV;
    const uint64_t w_s4    = do_c2m ? L.c2m_w128   : L.w_buf;
    const uint64_t u_s4    = do_c2m ? L.c2m_u128   : L.u_buf;
    const uint64_t k_s4    = do_c2m ? L.c2m_k128   : L.k_end;
    const uint64_t q_s4    = do_c2m ? L.c2m_q128   : L.q_g;
    const uint64_t aqk_s4  = do_c2m ? L.c2m_aqk128 : L.a_qk;
    const uint64_t aux0_s4 = do_c2m ? L.c2m_aux0   : L.aux0;

    auto get_tmpl_c2m = [&](uint32_t batch, uint32_t m, uint32_t k, uint32_t n,
                            uint8_t ta, uint8_t tb, ge::MmeDType odt) -> const ge::MmeDescriptorTemplate* {
        ge::MmeShapeKey sk{};
        sk.batch = batch; sk.m = m; sk.k = k; sk.n = n;
        sk.dtype = ge::MmeDType::BF16; sk.trans_a = ta; sk.trans_b = tb; sk.out_dtype = odt;
        if (kvas.c2m_cache) {
            auto found = kvas.c2m_cache->lookup(sk);
            if (found.has_value()) {
                out_plan.owned_tmpls.push_back(std::make_unique<ge::MmeDescriptorTemplate>(*found));
                return out_plan.owned_tmpls.back().get();
            }
        }
        return get_tmpl(batch, m, k, n, ta, tb, odt);
    };
    auto emit_c2m_bgemm = [&](uint32_t total_b, uint32_t m, uint32_t k, uint32_t n,
                              uint8_t ta, uint8_t tb, uint64_t a_b, uint64_t b_b, uint64_t c_b,
                              ge::ChainBarrierMode first_wm) -> bool {
        const uint64_t sa = uint64_t(m) * k * 2ULL, sb = uint64_t(k) * n * 2ULL, sc = uint64_t(m) * n * 2ULL;
        uint32_t done = 0u;
        while (done < total_b) {
            uint32_t rem = total_b - done, chunk_b = 0u;
            const ge::MmeDescriptorTemplate* tmpl = nullptr;
            for (uint32_t cand = std::min(rem, 1024u); cand >= 16u; cand >>= 1u) {
                uint32_t p2 = 1u;
                while ((p2 << 1u) <= cand) p2 <<= 1u;
                if (p2 <= rem) {
                    tmpl = get_tmpl_c2m(p2, m, k, n, ta, tb, ge::MmeDType::BF16);
                    if (tmpl) { chunk_b = p2; break; }
                }
                if (p2 <= 16u) break;
                cand = p2;
            }
            if (!tmpl) {
                if (err_msg) *err_msg = "Missing c2m BGEMM template";
                return false;
            }
            push_mme(tmpl, a_b + done * sa, b_b + done * sb, c_b + done * sc,
                     (done == 0u) ? first_wm : ge::ChainBarrierMode::kNone);
            done += chunk_b;
        }
        return true;
    };

    if (cfg.max_stage >= 4u && do_c2m) {
        // ---- Stage 3.5: C=64 -> C_eff=128 2-chunk associative WY merge ----
        const uint32_t bx0 = std::max(1u, (b_s4 + 23u) / 24u);
        {
            ge::TpcLaunchParams tp{};
            tp.kernel_text_hbm_va = kvas.wy_c2m_va;
            tp.small_vlm = false;
            tp.tensors.assign(15u, dummy_t);
            tp.srfs = {0u, HV, b_s4};
            tp.grid_size[0] = b_s4; tp.grid_size[1] = 64u;
            tp.box_size[0]  = bx0;  tp.box_size[1]  = 64u;
            tp.tensors[0]  = make_tpc_tensor_nd(L.w_buf,    ge::kTpcDtBf16, 128u, 64u, b_ch);
            tp.tensors[1]  = make_tpc_tensor_nd(L.u_buf,    ge::kTpcDtBf16, 128u, 64u, b_ch);
            tp.tensors[2]  = make_tpc_tensor_nd(L.k_end,    ge::kTpcDtBf16, 128u, 64u, b_ch);
            tp.tensors[3]  = make_tpc_tensor_nd(L.q_g,      ge::kTpcDtBf16, 128u, 64u, b_ch);
            tp.tensors[4]  = make_tpc_tensor_nd(L.c2m_w128, ge::kTpcDtBf16, 128u, 128u, b_s4);
            tp.tensors[5]  = make_tpc_tensor_nd(L.c2m_u128, ge::kTpcDtBf16, 128u, 128u, b_s4);
            tp.tensors[6]  = make_tpc_tensor_nd(L.c2m_k128, ge::kTpcDtBf16, 128u, 128u, b_s4);
            tp.tensors[7]  = make_tpc_tensor_nd(L.c2m_q128, ge::kTpcDtBf16, 128u, 128u, b_s4);
            tp.tensors[8]  = make_tpc_tensor_nd(L.c2m_w1o,  ge::kTpcDtBf16, 128u, 64u, b_s4);
            tp.tensors[9]  = make_tpc_tensor_nd(L.c2m_k0e,  ge::kTpcDtBf16, 128u, 64u, b_s4);
            tp.tensors[10] = make_tpc_tensor_nd(L.c2m_q1o,  ge::kTpcDtBf16, 128u, 64u, b_s4);
            tp.tensors[11] = make_tpc_tensor_nd(L.c2m_u0e,  ge::kTpcDtBf16, 128u, 64u, b_s4);
            tp.tensors[12] = make_tpc_tensor_nd(L.c2m_w0e,  ge::kTpcDtBf16, 128u, 64u, b_s4);
            tp.tensors[13] = make_tpc_tensor_nd(L.c2m_u1o,  ge::kTpcDtBf16, 128u, 64u, b_s4);
            push_tpc(tp, ge::ChainBarrierMode::kWaitMme);
        }
        if (!emit_c2m_bgemm(b_s4, 64u, 128u, 64u, 0u, 1u, L.c2m_w1o, L.c2m_k0e, L.c2m_p,    ge::ChainBarrierMode::kWaitTpc) ||
            !emit_c2m_bgemm(b_s4, 64u, 128u, 64u, 0u, 1u, L.c2m_q1o, L.c2m_k0e, L.c2m_q1k0, ge::ChainBarrierMode::kNone) ||
            !emit_c2m_bgemm(b_s4, 64u, 64u, 128u, 0u, 0u, L.c2m_p,   L.c2m_w0e, L.c2m_pw0,  ge::ChainBarrierMode::kWaitMme) ||
            !emit_c2m_bgemm(b_s4, 64u, 64u, 128u, 0u, 0u, L.c2m_p,   L.c2m_u0e, L.c2m_pu0,  ge::ChainBarrierMode::kNone)) {
            return false;
        }
        {
            ge::TpcLaunchParams tp{};
            tp.kernel_text_hbm_va = kvas.wy_c2m_va;
            tp.small_vlm = false;
            tp.tensors.assign(15u, dummy_t);
            tp.srfs = {1u, HV, b_s4};
            tp.grid_size[0] = b_s4; tp.grid_size[1] = 64u;
            tp.box_size[0]  = bx0;  tp.box_size[1]  = 64u;
            tp.tensors[0]  = make_tpc_tensor_nd(L.aux0,       ge::kTpcDtFp32, 65u, b_ch);
            tp.tensors[1]  = make_tpc_tensor_nd(L.c2m_w1o,    ge::kTpcDtBf16, 128u, 64u, b_s4);
            tp.tensors[2]  = make_tpc_tensor_nd(L.c2m_u1o,    ge::kTpcDtBf16, 128u, 64u, b_s4);
            tp.tensors[3]  = make_tpc_tensor_nd(L.c2m_k0e,    ge::kTpcDtBf16, 128u, 64u, b_s4);
            tp.tensors[4]  = make_tpc_tensor_nd(L.c2m_q1o,    ge::kTpcDtBf16, 128u, 64u, b_s4);
            tp.tensors[5]  = make_tpc_tensor_nd(L.c2m_pw0,    ge::kTpcDtBf16, 128u, 64u, b_s4);
            tp.tensors[6]  = make_tpc_tensor_nd(L.c2m_pu0,    ge::kTpcDtBf16, 128u, 64u, b_s4);
            tp.tensors[7]  = make_tpc_tensor_nd(L.a_qk,       ge::kTpcDtBf16, 64u, 64u, b_ch);
            tp.tensors[8]  = make_tpc_tensor_nd(L.c2m_q1k0,   ge::kTpcDtBf16, 64u, 64u, b_s4);
            tp.tensors[9]  = make_tpc_tensor_nd(L.c2m_w128,   ge::kTpcDtBf16, 128u, 128u, b_s4);
            tp.tensors[10] = make_tpc_tensor_nd(L.c2m_u128,   ge::kTpcDtBf16, 128u, 128u, b_s4);
            tp.tensors[11] = make_tpc_tensor_nd(L.c2m_k128,   ge::kTpcDtBf16, 128u, 128u, b_s4);
            tp.tensors[12] = make_tpc_tensor_nd(L.c2m_q128,   ge::kTpcDtBf16, 128u, 128u, b_s4);
            tp.tensors[13] = make_tpc_tensor_nd(L.c2m_aux0,   ge::kTpcDtFp32, 129u, b_s4);
            tp.tensors[14] = make_tpc_tensor_nd(L.c2m_aqk128, ge::kTpcDtBf16, 128u, 128u, b_s4);
            push_tpc(tp, ge::ChainBarrierMode::kWaitMme);
        }
    }

    if (cfg.max_stage >= 4u) {
    // ---- Stage 4: Inter-Chunk Sequential State Scan (c = 0 .. nc_s4 - 1) ----
    const ge::MmeDType dh_dt = cfg.dh_fp32 ? ge::MmeDType::FP32 : ge::MmeDType::BF16;
    const ge::MmeDType wh_dt = cfg.f32_io  ? ge::MmeDType::FP32 : ge::MmeDType::BF16;
    const auto* tmpl_wh = do_c2m ? get_tmpl_c2m(HV, C_s4, 128u, 128u, 0u, 1u, wh_dt) : get_tmpl(HV, C_s4, 128u, 128u, 0u, 1u, wh_dt);
    const auto* tmpl_dh = do_c2m ? get_tmpl_c2m(HV, 128u, C_s4, 128u, 1u, 0u, dh_dt) : get_tmpl(HV, 128u, C_s4, 128u, 1u, 0u, dh_dt);
    const auto* tmpl_oi = cfg.overlap_o_intra ? (do_c2m ? get_tmpl_c2m(HV, C_s4, C_s4, 128u, 0u, 0u, aux_dt) : get_tmpl(HV, C_s4, C_s4, 128u, 0u, 0u, aux_dt)) : nullptr;
    if (!tmpl_wh || !tmpl_dh || (cfg.overlap_o_intra && !tmpl_oi)) {
        if (err_msg) {
            *err_msg = std::string("Missing cached inter-chunk BGEMM template for HV=") +
                       std::to_string(HV) + " C=" + std::to_string(C_s4);
        }
        return false;
    }
    const uint64_t chunk_ck_bytes     = static_cast<uint64_t>(HV) * C_s4 * 128ULL * 2ULL;
    const uint64_t chunk_ck_io_bytes  = static_cast<uint64_t>(HV) * C_s4 * 128ULL * (cfg.f32_io ? 4ULL : 2ULL);
    const uint64_t chunk_ck_aux_bytes = static_cast<uint64_t>(HV) * C_s4 * 128ULL * (cfg.f32_aux ? 4ULL : 2ULL);
    const uint64_t chunk_cc_bytes     = static_cast<uint64_t>(HV) * C_s4 * C_s4 * 2ULL;
    const uint32_t chunk_rows = HV * C_s4;

    for (uint32_t c = 0u; c < nc_s4; ++c) {
        const uint64_t off_ck     = c * chunk_ck_bytes;
        const uint64_t off_ck_io  = c * chunk_ck_io_bytes;
        const uint64_t off_ck_aux = c * chunk_ck_aux_bytes;
        const uint64_t off_cc     = c * chunk_cc_bytes;
        const bool is_last = (c + 1u == nc_s4);

        // 4A (MME): WH_c = W_c @ H_bf16^T [+ W_c @ H_lo_bf16^T] [+ W_lo_c @ H_bf16^T when full_hilo=true]
        push_mme(tmpl_wh, w_s4 + off_ck, L.h_bf16, L.wh_buf,
                 (c == 0u) ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kWaitTpc);
        if (cfg.state_hilo_fp32) {
            push_mme(tmpl_wh, w_s4 + off_ck, L.h_lo_bf16, L.wh_lo_buf, ge::ChainBarrierMode::kNone);
        }
        if (cfg.full_hilo) {
            push_mme(tmpl_wh, L.w_buf_lo + off_ck, L.h_bf16, L.wh_wl_buf, ge::ChainBarrierMode::kNone);
        }

        // 4B (TPC || MME OVERLAP):
        //   TPC: Delta_c = U_c - WH_hi [- WH_lo] [- WH_wl] [+ BF16 delta_lo residual in t4]
        //   MME: O_inter_c = Q_g_c @ H_bf16^T [+ O_inter_lo] [+ O_inter_ql = Q_g_lo_c @ H_bf16^T]
        const uint32_t d4_flags = (cfg.state_hilo_fp32 ? kWyFlagHiloFp32 : 0u) |
                                  (cfg.f32_io ? kWyFlagF32Io : 0u) |
                                  (cfg.f32_aux ? kWyFlagF32Aux : 0u) |
                                  (cfg.delta_hilo ? kWyFlagDeltaHilo : 0u) |
                                  (cfg.full_hilo ? kWyFlagFullHilo : 0u);
        auto td = make_wy_tp(4u, C_s4, chunk_rows, 0u, 0u, 0u, d4_flags, 0.0f, 0.0f, chunk_rows, 1u);
        if (kvas.wy_m45_va != 0ULL && !is_kda && d4_flags == 0u) td.kernel_text_hbm_va = kvas.wy_m45_va;
        td.tensors[0] = make_tpc_tensor_nd(u_s4 + off_ck_aux, aux_tpc_dt,      128u, chunk_rows);
        td.tensors[1] = make_tpc_tensor_nd(L.wh_buf,             io_tpc_dt,       128u, chunk_rows);
        td.tensors[2] = make_tpc_tensor_nd(L.delta + off_ck,     ge::kTpcDtBf16,  128u, chunk_rows);
        if (cfg.state_hilo_fp32) {
            td.tensors[3] = make_tpc_tensor_nd(L.wh_lo_buf, io_tpc_dt, 128u, chunk_rows);
        }
        if (cfg.delta_hilo) {
            td.tensors[4] = make_tpc_tensor_nd(L.delta_lo + off_ck, ge::kTpcDtBf16, 128u, chunk_rows);
        }
        if (cfg.full_hilo) {
            td.tensors[5] = make_tpc_tensor_nd(L.wh_wl_buf, ge::kTpcDtFp32, 128u, chunk_rows);
        }
        if (!validate_wy_mode46_dtypes(td, err_msg)) {
            out_plan.owned_tmpls.clear();
            return false;
        }
        if (cfg.overlap_o_inter) {
            // Both TPC Delta_c and MME O_inter_c wait for ALL MME engines to finish WH_c (kWaitMme).
            // Requiring kWaitMme on O_inter_c prevents a fast MME engine from overtaking a slow MME
            // engine on the shared incrementing mme_sob counter and waking TPC Delta_c early!
            push_tpc(td, ge::ChainBarrierMode::kWaitMme);
            push_mme(tmpl_wh, q_s4 + off_ck, L.h_bf16, L.o_inter + off_ck_io, ge::ChainBarrierMode::kWaitMme);
            if (cfg.state_hilo_fp32) {
                push_mme(tmpl_wh, q_s4 + off_ck, L.h_lo_bf16, L.o_inter_lo + off_ck_io, ge::ChainBarrierMode::kNone);
            }
            if (cfg.full_hilo) {
                push_mme(tmpl_wh, L.q_g_lo + off_ck, L.h_bf16, L.o_inter_ql + off_ck_io, ge::ChainBarrierMode::kNone);
            }
        } else {
            push_mme(tmpl_wh, q_s4 + off_ck, L.h_bf16, L.o_inter + off_ck_io, ge::ChainBarrierMode::kNone);
            if (cfg.state_hilo_fp32) {
                push_mme(tmpl_wh, q_s4 + off_ck, L.h_lo_bf16, L.o_inter_lo + off_ck_io, ge::ChainBarrierMode::kNone);
            }
            if (cfg.full_hilo) {
                push_mme(tmpl_wh, L.q_g_lo + off_ck, L.h_bf16, L.o_inter_ql + off_ck_io, ge::ChainBarrierMode::kNone);
            }
            push_tpc(td, ge::ChainBarrierMode::kWaitMme);
        }

        // 4C (MME): dH_c = Delta_c^T @ K_end_c [+ dH_lo_c] [+ dH_kl_c = Delta_c^T @ K_end_lo_c]
        push_mme(tmpl_dh, L.delta + off_ck, k_s4 + off_ck, L.dh_buf, ge::ChainBarrierMode::kWaitTpc);
        if (cfg.delta_hilo) {
            push_mme(tmpl_dh, L.delta_lo + off_ck, L.k_end + off_ck, L.dh_lo_buf, ge::ChainBarrierMode::kNone);
        }
        if (cfg.full_hilo) {
            push_mme(tmpl_dh, L.delta + off_ck, L.k_end_lo + off_ck, L.dh_kl_buf, ge::ChainBarrierMode::kNone);
        }

        // 4D (TPC): H_f32 = H_f32 * decay_end + dH_c [+ dH_lo_c] [+ dH_kl_c] (final chunk writes directly to ssm_out[slot]!)
        const uint32_t uflags = (is_last ? 1u : 0u) | (cfg.dh_fp32 ? 0u : 2u) |
                                ((!is_last && cfg.state_hilo_fp32) ? kWyFlagHiloFp32 : 0u) |
                                (cfg.delta_hilo ? kWyFlagDeltaHilo : 0u) |
                                (cfg.full_hilo ? kWyFlagFullHilo : 0u);
        const ge::TpcTensorDataType dh_tpc_dt = cfg.dh_fp32 ? ge::kTpcDtFp32 : ge::kTpcDtBf16;
        auto tu = make_wy_tp(5u, C_s4, HV, c, is_kda ? 1u : 0u, is_last ? io.slot : 0u, uflags,
                             0.0f, 0.0f, 128u, HV);
        if (kvas.wy_m45_va != 0ULL && !is_kda && (uflags & ~1u) == 0u) tu.kernel_text_hbm_va = kvas.wy_m45_va;
        tu.tensors[0] = make_tpc_tensor_nd(L.h_f32, ge::kTpcDtFp32, 128u, 128u, HV);
        tu.tensors[1] = make_tpc_tensor_nd(L.dh_buf, dh_tpc_dt, 128u, 128u, HV);
        tu.tensors[2] = is_kda
                            ? make_tpc_tensor_nd(L.aux1, ge::kTpcDtFp32, 128u, b_ch)
                            : make_tpc_tensor_nd(aux0_s4, ge::kTpcDtFp32, C_s4 + 1u, b_s4);
        tu.tensors[3] = is_last
                            ? make_tpc_tensor_nd(io.ssm_out, ge::kTpcDtFp32, 128u, 128u, HV, io.num_slots)
                            : make_tpc_tensor_nd(L.h_f32,    ge::kTpcDtFp32, 128u, 128u, HV);
        tu.tensors[4] = make_tpc_tensor_nd(L.h_bf16, ge::kTpcDtBf16, 128u, 128u, HV);
        if (!is_last && cfg.state_hilo_fp32) {
            tu.tensors[5] = make_tpc_tensor_nd(L.h_lo_bf16, ge::kTpcDtBf16, 128u, 128u, HV);
        }
        if (cfg.delta_hilo) {
            tu.tensors[6] = make_tpc_tensor_nd(L.dh_lo_buf, dh_tpc_dt, 128u, 128u, HV);
        }
        if (cfg.full_hilo) {
            tu.tensors[7] = make_tpc_tensor_nd(L.dh_kl_buf, ge::kTpcDtFp32, 128u, 128u, HV);
        }
        push_tpc(tu, ge::ChainBarrierMode::kWaitMme);

        // Optional overlap: compute O_intra_c = A_qk_c @ Delta_c [+ O_intra_lo_c] [+ O_intra_al_c] while TPC runs state update!
        // kWaitMme prevents a fast MME engine from overtaking dH_c on the shared mme_sob counter.
        if (cfg.overlap_o_intra) {
            push_mme(tmpl_oi, aqk_s4 + off_cc, L.delta + off_ck, L.o_intra + off_ck_aux,
                     ge::ChainBarrierMode::kWaitMme);
            if (cfg.delta_hilo) {
                push_mme(tmpl_oi, L.a_qk + off_cc, L.delta_lo + off_ck, L.o_intra_lo + off_ck_aux,
                         ge::ChainBarrierMode::kNone);
            }
            if (cfg.full_hilo) {
                push_mme(tmpl_oi, L.a_qk_lo + off_cc, L.delta + off_ck, L.o_intra_al + off_ck_aux,
                         ge::ChainBarrierMode::kNone);
            }
        }
    }

    }
    if (cfg.max_stage >= 5u) {
    // ---- Stage 5: All-Chunk Parallel O_intra = A_qk @ Delta [+ O_intra_lo] [+ O_intra_al] + Scatter-Add to out ----
    if (!cfg.overlap_o_intra) {
        if (!emit_bgemm_tiled(b_ch, C, C, 128u, 0u, 0u, aux_dt,
                              L.a_qk, L.delta, L.o_intra, ge::ChainBarrierMode::kWaitTpc)) {
            return false;
        }
        if (cfg.delta_hilo) {
            if (!emit_bgemm_tiled(b_ch, C, C, 128u, 0u, 0u, aux_dt,
                                  L.a_qk, L.delta_lo, L.o_intra_lo, ge::ChainBarrierMode::kNone)) {
                return false;
            }
        }
        if (cfg.full_hilo) {
            if (!emit_bgemm_tiled(b_ch, C, C, 128u, 0u, 0u, ge::MmeDType::FP32,
                                  L.a_qk_lo, L.delta, L.o_intra_al, ge::ChainBarrierMode::kNone)) {
                return false;
            }
        }
    }
    {
        const uint32_t o6_base = (cfg.state_hilo_fp32 ? kWyFlagHiloFp32 : 0u) |
                                 (cfg.f32_io ? kWyFlagF32Io : 0u) |
                                 (cfg.f32_aux ? kWyFlagF32Aux : 0u) |
                                 (cfg.delta_hilo ? kWyFlagDeltaHilo : 0u) |
                                 (cfg.full_hilo ? kWyFlagFullHilo : 0u);
        const bool do_fuse_gns = (cfg.fuse_gns && o6_base == 0u && !is_kda &&
                                  kvas.wy_m45_va != 0ULL && io.gns_gamma != 0ULL &&
                                  io.gns_gate != 0ULL && io.gns_gate_stride >= HV * 128u);
        const uint32_t o6_flags = o6_base | (do_fuse_gns ? kWyFlagFuseGns : 0u);
        auto to = make_wy_tp(6u, C_s4, HV, io.start, seq_end, nc_s4, o6_flags,
                             do_fuse_gns ? io.gns_eps : 0.0f, 0.0f, HV, nc_s4);
        if (kvas.wy_m45_va != 0ULL && !is_kda && (o6_base == 0u)) to.kernel_text_hbm_va = kvas.wy_m45_va;
        to.tensors[0] = make_tpc_tensor_nd(L.o_inter, io_tpc_dt,      128u, C_s4, b_s4);
        to.tensors[1] = make_tpc_tensor_nd(L.o_intra, aux_tpc_dt,     128u, C_s4, b_s4);
        to.tensors[2] = make_tpc_tensor_nd(io.out,    ge::kTpcDtBf16, 128u, HV, io.t_total);
        if (do_fuse_gns) {
            to.tensors[3] = make_tpc_tensor_nd(io.gns_gamma, ge::kTpcDtBf16, 128u);
            to.tensors[4] = make_tpc_tensor_2d_strided(io.gns_gate, ge::kTpcDtBf16, HV * 128u, io.t_total, io.gns_gate_stride);
        } else {
            if (cfg.state_hilo_fp32) {
                to.tensors[3] = make_tpc_tensor_nd(L.o_inter_lo, io_tpc_dt, 128u, C, b_ch);
            }
            if (cfg.delta_hilo) {
                to.tensors[4] = make_tpc_tensor_nd(L.o_intra_lo, aux_tpc_dt, 128u, C, b_ch);
            }
            if (cfg.full_hilo) {
                to.tensors[5] = make_tpc_tensor_nd(L.o_inter_ql, ge::kTpcDtFp32, 128u, C, b_ch);
                to.tensors[6] = make_tpc_tensor_nd(L.o_intra_al, ge::kTpcDtFp32, 128u, C, b_ch);
            }
        }
        if (!validate_wy_mode46_dtypes(to, err_msg)) {
            out_plan.owned_tmpls.clear();
            return false;
        }
        push_tpc(to, ge::ChainBarrierMode::kWaitMme);
    }

    }
    ge::ChainBuildOptions copts{};
    copts.use_tpc_auto_signal = true;
    copts.enable_shadow_preload = true;
    copts.omit_mme_qman_delay = true;
    copts.in_chain_sob_reset = true;
    copts.initial_cold_icache = true;
    if (!card.prepare_chain(ops, out_plan.chain, copts, err_msg)) {
        out_plan.owned_tmpls.clear();
        return false;
    }

    static constexpr uint8_t kTwo[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};
    // +1 accounts for the Scheduler ARC watchdog/alloc-barrier completion signal (24 TPC + 4 MME + 1 = 29).
    const uint16_t two_target = static_cast<uint16_t>(card.tpc_completions() + card.mme_completions() + 1u);
    ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(card.compute_cmd_align());
    ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                              two_target, kTwo, 2u, true, true, 1u, false);
    if (out_plan.chain.has_tpc()) {
        const uint8_t g = ge::kScalGroupTpc;
        ccb.emit_update_recipe_base0(out_plan.chain.tpc_exec_dev_va, &g, 1u);
        ccb.emit_dispatch_ecb_v3(ge::kScalGroupTpc, out_plan.chain.tpc_dyn_core_addr,
                                 out_plan.chain.tpc_stat_chunks, out_plan.chain.tpc_single_static,
                                 true, out_plan.chain.tpc_eng_off_chunks);
    }
    if (out_plan.chain.has_mme()) {
        const uint8_t g = ge::kScalGroupMme;
        ccb.emit_update_recipe_base0(out_plan.chain.mme_exec_dev_va, &g, 1u);
        ccb.emit_dispatch_ecb_v3(ge::kScalGroupMme, out_plan.chain.mme_dyn_core_addr,
                                 out_plan.chain.mme_stat_chunks, out_plan.chain.mme_single_static,
                                 true, out_plan.chain.mme_eng_off_chunks);
    }
    ccb.emit_dispatch_barrier(kTwo, 2u);
    ccb.pad_to_256();
    if (ccb.has_error()) {
        card.free_prepared_chain(out_plan.chain);
        out_plan.owned_tmpls.clear();
        if (err_msg) *err_msg = "CCB build overflow in banz_wy::build_plan";
        return false;
    }

    out_plan.cfg = cfg;
    out_plan.seq_len = io.seq_len;
    out_plan.n_chunks = nc;
    out_plan.outer_barriers = 1u;
    out_plan.tpc_ops = tpc_cnt;
    out_plan.mme_ops = mme_cnt;
    out_plan.inner_barriers = out_plan.chain.barrier_count;
    out_plan.hbm_scratch_used = L.hbm_bytes;
    out_plan.sram_used = L.sram_bytes;
    out_plan.used_chain = true;
    out_plan.ccb_pkt = ccb.bytes();
    return true;
}

inline bool run_sync(ge::DirectScalCard& card,
                     const WyPlan& plan,
                     double* gpu_us = nullptr,
                     double timeout_ms = 5000.0,
                     std::string* err_msg = nullptr) {
    if (!plan.valid()) {
        if (err_msg) *err_msg = "WyPlan is not valid";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t target = 0ULL;
    if (!card.submit_compute_ccb(plan.ccb_pkt, &target, nullptr, err_msg)) return false;
    if (!card.wait_compute_cg(target, timeout_ms, err_msg)) return false;
    if (gpu_us) {
        *gpu_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

} // namespace banz_wy
