// Copyright 2026 Banz F1 Engine Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Offline CPU golden reference test for GLM-5.3 KDA WY chunked prefill (Wave-22):
//   - Bit-faithful CPU emulation of `kernels/src/banz_wy_prefill_ops_hilo_bf16.c`
//     (exact Cephes-style `wy_exp_core`, BF16 RHNE, finite-safe hi+lo split,
//     minimax midpoint pivot `m = 0.5*(G[0]+G[15])`, partial-chunk identity
//     padding guard `valid_mid`, double-banked hi+lo prep / A_qk / T_inv,
//     3-term FP32 KK/QK, Stage-3 Mode 7 hi+lo reduction, Stage-4/5 WH/dH/O_inter/O_intra
//     hi+lo cross-terms).
//   - Compares Wave-10 C=16 baseline vs Wave-22 `full_hilo` C=16 AND C=64 against
//     exact FP64/FP32 sequential KDA recurrence across:
//       * T in {16, 17, 30, 31, 32, 33, 64, 65, 128, 130, 512, 1024, 1038, 2048}
//       * Multi-chunk state carry: `wyf_4k` (3870 = 2048 + 1822, mod16 = 14)
//         and `wyf_23k` (23142 = 11 * 2048 + 614, mod16 = 6), both padded WY
//         and odd-tail sequential split.
//       * Stress regimes: standard mixed decay, steep `-5.0` saturation,
//         correlated high-beta, and non-zero initial SSM state.
//   - On Linux (`#ifdef __linux__` or `-DBANZ_WY_TEST_HOST_HEADER`), also validates
//     `tools/banz_wy_prefill.hpp` host planner (`WyConfig::full_hilo`,
//     `required_sram_bytes`, `required_scratch_bytes`, `plan_scratch`,
//     `validate_wy_mode46_dtypes`, `validate_wy_mode7_dtypes`, and fail-closed guards).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__) || defined(BANZ_WY_TEST_HOST_HEADER)
#include "banz_wy_prefill.hpp"
#define HAS_BANZ_WY_HOST_HEADER 1
#else
#define HAS_BANZ_WY_HOST_HEADER 0
#endif

namespace {

constexpr int kD = 128;
constexpr float kQScale = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float kLowerBound = -5.0f;

// Exact IEEE-754 float32 -> bfloat16 round-to-nearest-even (matches TPC `SW_RHNE`).
inline uint16_t f32_to_bf16_bits(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float bf16_round(float x) noexcept {
    return bf16_bits_to_f32(f32_to_bf16_bits(x));
}

// Exact match to `wy_st_bf128_hilo` finite-safe hi+lo split.
inline void bf16_split_hilo(float x, float& hi, float& lo) noexcept {
    hi = bf16_round(x);
    uint32_t hu = 0;
    std::memcpy(&hu, &hi, sizeof(hu));
    if ((hu & 0x7FFFFFFFu) < 0x7F800000u) {
        lo = bf16_round(x - hi);
    } else {
        lo = 0.0f;
    }
}

// Exact match to `wy_exp_core` in `kernels/src/banz_wy_prefill_ops_hilo_bf16.c`.
inline float wy_exp_core(float x) noexcept {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2Hi = 0.6931457519531250f;
    constexpr float kLn2Lo = 1.4286067653301870e-06f;
    const float xc = std::min(std::max(x, -87.33654022f), 88.37626266f);
    const int32_t ni = static_cast<int32_t>(std::nearbyint(xc * kLog2E));
    const float nf = static_cast<float>(ni);
    float r = std::fma(nf, -kLn2Hi, xc);
    r = std::fma(nf, -kLn2Lo, r);
    const float r2 = r * r;
    const float q0 = std::fma(r2, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f);
    const float q1 = std::fma(r2, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f);
    const float mant = std::fma(r2 * r2, q0, q1);
    if (x < -87.33654022f) return 0.0f;
    uint32_t mu = 0;
    std::memcpy(&mu, &mant, sizeof(mu));
    mu = static_cast<uint32_t>(static_cast<int32_t>(mu) + (ni << 23));
    float out = 0.0f;
    std::memcpy(&out, &mu, sizeof(out));
    return out;
}

// Exact KDA safe-gate decay: `lower_bound * sigmoid(raw_g)` = `-5.0 / (1 + exp(-raw_g))`.
inline float kda_safe_gate(float raw_g, float lower_bound) noexcept {
    if (lower_bound < 0.0f) {
        const float en = wy_exp_core(-raw_g);
        return lower_bound / (1.0f + en);
    }
    // Softplus fallback: -log(1 + exp(raw_g))
    const float ax = std::fabs(raw_g);
    const float e = wy_exp_core(-ax);
    return -(std::max(raw_g, 0.0f) + std::log1p(e));
}

struct KdaInputs {
    int T = 0;
    std::vector<float> q;       // [T, D] (BF16-quantized realistic model inputs)
    std::vector<float> k;       // [T, D]
    std::vector<float> v;       // [T, D]
    std::vector<float> g_raw;   // [T, D] (raw pre-gate or direct negative log-decay)
    std::vector<float> beta;    // [T]
    std::vector<float> h_init;  // [D, D] row-major H[v, k] (matches kernel layout: dH[v, k] = k_end^T @ Delta)
};

enum class Regime {
    kStandardMixed,
    kSteepDecay,
    kCorrelatedHighBeta,
};

KdaInputs make_inputs(int T, uint32_t seed, Regime regime, bool nonzero_init) {
    KdaInputs in;
    in.T = T;
    in.q.resize(static_cast<size_t>(T) * kD);
    in.k.resize(static_cast<size_t>(T) * kD);
    in.v.resize(static_cast<size_t>(T) * kD);
    in.g_raw.resize(static_cast<size_t>(T) * kD);
    in.beta.resize(static_cast<size_t>(T));
    in.h_init.assign(static_cast<size_t>(kD) * kD, 0.0f);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    if (nonzero_init) {
        for (int i = 0; i < kD * kD; ++i) {
            in.h_init[static_cast<size_t>(i)] = 0.08f * nd(rng);
        }
    }

    // Optional correlated base key direction for high-beta stress.
    std::array<float, kD> base_k{};
    float base_norm = 0.0f;
    for (int d = 0; d < kD; ++d) {
        base_k[static_cast<size_t>(d)] = nd(rng);
        base_norm += base_k[static_cast<size_t>(d)] * base_k[static_cast<size_t>(d)];
    }
    base_norm = std::sqrt(base_norm);
    for (int d = 0; d < kD; ++d) base_k[static_cast<size_t>(d)] /= base_norm;

    for (int t = 0; t < T; ++t) {
        float qn = 0.0f;
        float kn = 0.0f;
        for (int d = 0; d < kD; ++d) {
            const size_t idx = static_cast<size_t>(t) * kD + static_cast<size_t>(d);
            const float qv = nd(rng);
            float kv = nd(rng);
            if (regime == Regime::kCorrelatedHighBeta) {
                kv = 0.85f * base_k[static_cast<size_t>(d)] + 0.15f * kv / std::sqrt(static_cast<float>(kD));
            }
            in.q[idx] = qv;
            in.k[idx] = kv;
            in.v[idx] = bf16_round(0.45f * nd(rng));
            qn += qv * qv;
            kn += kv * kv;
        }
        const float inv_q = 1.0f / std::sqrt(qn + 1e-6f);
        const float inv_k = 1.0f / std::sqrt(kn + 1e-6f);
        for (int d = 0; d < kD; ++d) {
            const size_t idx = static_cast<size_t>(t) * kD + static_cast<size_t>(d);
            // Realistic L2-normalized Q/K inputs stored as BF16 (as produced before WY).
            in.q[idx] = bf16_round(in.q[idx] * inv_q * 1.25f);
            in.k[idx] = bf16_round(in.k[idx] * inv_k);
            if (regime == Regime::kStandardMixed) {
                // Mix of fast-decay channels (d < 64) and slow-decay channels (d >= 64).
                const float mean = (d < 64) ? 0.6f : -4.2f;
                in.g_raw[idx] = bf16_round(mean + 0.9f * nd(rng));
            } else if (regime == Regime::kSteepDecay) {
                // Saturated near lower_bound = -5.0 -> G[15] - G[0] ~ -75!
                in.g_raw[idx] = bf16_round(6.0f + 1.5f * nd(rng));
            } else {
                // Correlated high-beta with moderate decay.
                in.g_raw[idx] = bf16_round(-2.8f + 0.6f * nd(rng));
            }
        }
        if (regime == Regime::kCorrelatedHighBeta) {
            in.beta[static_cast<size_t>(t)] = bf16_round(0.82f + 0.16f * ud(rng));
        } else {
            in.beta[static_cast<size_t>(t)] = bf16_round(0.08f + 0.84f * ud(rng));
        }
    }
    return in;
}

struct KdaOutputs {
    std::vector<float> out_f32;  // [T, D]
    std::vector<float> out_bf16; // [T, D]
    std::vector<float> h_final;  // [D, D] row-major H[v, k]
};

// Exact FP64/FP32 sequential KDA recurrence golden reference.
// Uses the exact same L2-norm + safe-gate decay math as Mode 2 (with zero BF16
// intermediate truncation) so we isolate pure WY algorithmic/precision error.
KdaOutputs run_sequential_kda_ref(const KdaInputs& in, int t_begin, int t_end, const std::vector<float>& h_in) {
    const int len = t_end - t_begin;
    KdaOutputs res;
    res.out_f32.assign(static_cast<size_t>(len) * kD, 0.0f);
    res.out_bf16.assign(static_cast<size_t>(len) * kD, 0.0f);
    std::vector<double> H(static_cast<size_t>(kD) * kD);
    for (int i = 0; i < kD * kD; ++i) H[static_cast<size_t>(i)] = static_cast<double>(h_in[static_cast<size_t>(i)]);

    std::array<double, kD> qn{}, kn{}, g_exp{}, hk{};
    for (int i = 0; i < len; ++i) {
        const int t = t_begin + i;
        double qq = 0.0, kk = 0.0;
        for (int d = 0; d < kD; ++d) {
            const size_t idx = static_cast<size_t>(t) * kD + static_cast<size_t>(d);
            const double qv = static_cast<double>(in.q[idx]);
            const double kv = static_cast<double>(in.k[idx]);
            qq += qv * qv;
            kk += kv * kv;
        }
        const double inv_q = 1.0 / std::sqrt(qq + 1e-6);
        const double inv_k = 1.0 / std::sqrt(kk + 1e-6);
        for (int d = 0; d < kD; ++d) {
            const size_t idx = static_cast<size_t>(t) * kD + static_cast<size_t>(d);
            qn[static_cast<size_t>(d)] = static_cast<double>(in.q[idx]) * inv_q * static_cast<double>(kQScale);
            kn[static_cast<size_t>(d)] = static_cast<double>(in.k[idx]) * inv_k;
            const double raw_g = static_cast<double>(in.g_raw[idx]);
            const double gt = static_cast<double>(kLowerBound) / (1.0 + std::exp(-raw_g));
            g_exp[static_cast<size_t>(d)] = std::exp(gt);
        }
        const double beta_t = static_cast<double>(in.beta[static_cast<size_t>(t)]);
        for (int v = 0; v < kD; ++v) {
            double acc = 0.0;
            double* hrow = &H[static_cast<size_t>(v) * kD];
            for (int d = 0; d < kD; ++d) {
                hrow[d] *= g_exp[static_cast<size_t>(d)];
                acc += hrow[d] * kn[static_cast<size_t>(d)];
            }
            hk[static_cast<size_t>(v)] = acc;
        }
        for (int v = 0; v < kD; ++v) {
            const double vt = static_cast<double>(in.v[static_cast<size_t>(t) * kD + static_cast<size_t>(v)]);
            const double delta = beta_t * (vt - hk[static_cast<size_t>(v)]);
            double* hrow = &H[static_cast<size_t>(v) * kD];
            double ov = 0.0;
            for (int d = 0; d < kD; ++d) {
                hrow[d] += delta * kn[static_cast<size_t>(d)];
                ov += hrow[d] * qn[static_cast<size_t>(d)];
            }
            const float of = static_cast<float>(ov);
            res.out_f32[static_cast<size_t>(i) * kD + static_cast<size_t>(v)] = of;
            res.out_bf16[static_cast<size_t>(i) * kD + static_cast<size_t>(v)] = bf16_round(of);
        }
    }

    res.h_final.resize(static_cast<size_t>(kD) * kD);
    for (int i = 0; i < kD * kD; ++i) res.h_final[static_cast<size_t>(i)] = static_cast<float>(H[static_cast<size_t>(i)]);
    return res;
}

enum class WyMode {
    kW10BaselineC16, // Wave-10: f32_io + f32_aux + delta_hilo (single-BF16 prep/KK/QK/A_qk/T_inv/W)
    kW22FullHiloC16, // Wave-22: full_hilo (double-banked hi+lo prep/A_qk/T_inv, 3-term FP32 KK/QK, Mode 7 W/U, WH_wl/dH_kl/O_inter_ql/O_intra_al)
    kW10C64Causal,   // Wave-10 C=64: exact FP32 kda_prefill_causal intra-chunk + f32_aux + delta_hilo
};

// Simulate exact MME FP32-accumulated matmul: C[M, N] = A[M, K] @ B[K, N] (inputs already BF16-rounded).
inline void matmul_bf16_f32(const float* A, int M, int K, const float* B, int N, float* C, bool b_transposed) {
    for (int m = 0; m < M; ++m) {
        const float* arow = A + static_cast<size_t>(m) * K;
        float* crow = C + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            if (!b_transposed) {
                for (int k = 0; k < K; ++k) acc += arow[k] * B[static_cast<size_t>(k) * N + n];
            } else {
                const float* brow = B + static_cast<size_t>(n) * K;
                for (int k = 0; k < K; ++k) acc += arow[k] * brow[k];
            }
            crow[n] = acc;
        }
    }
}

inline void matmul_at_b_bf16_f32(const float* A, int K, int M, const float* B, int N, float* C) {
    // C[M, N] = A^T[M, K] @ B[K, N], where A is [K, M]
    for (int m = 0; m < M; ++m) {
        float* crow = C + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += A[static_cast<size_t>(k) * M + m] * B[static_cast<size_t>(k) * N + n];
            }
            crow[n] = acc;
        }
    }
}

// Bit-faithful CPU simulator of `banz_wy_prefill_ops_hilo_bf16.c` + Gaudi 2 MME BGEMMs.
// Processes a single WY call over `[t_begin, t_end)` with chunk size `C in {16, 64}`.
// Supports arbitrary `len % C != 0` with exact identity padding (matching Mode 2 `t < seq_end`).
KdaOutputs run_wy_sim(const KdaInputs& in,
                      int t_begin,
                      int t_end,
                      const std::vector<float>& h_in,
                      WyMode mode,
                      int C,
                      bool inject_stale_vlm_sentinel = true) {
    const int len = t_end - t_begin;
    const int nc = (len + C - 1) / C;
    const bool full_hilo = (mode == WyMode::kW22FullHiloC16);
    const bool c64_causal = (mode == WyMode::kW10C64Causal);

    KdaOutputs res;
    res.out_f32.assign(static_cast<size_t>(len) * kD, 0.0f);
    res.out_bf16.assign(static_cast<size_t>(len) * kD, 0.0f);

    // Stage-1 Mode 3: initialize FP32 H_f32 and BF16 hi+lo shadows.
    std::vector<float> H_f32(h_in);
    std::vector<float> H_hi(static_cast<size_t>(kD) * kD, 0.0f);
    std::vector<float> H_lo(static_cast<size_t>(kD) * kD, 0.0f);
    for (int i = 0; i < kD * kD; ++i) {
        bf16_split_hilo(H_f32[static_cast<size_t>(i)], H_hi[static_cast<size_t>(i)], H_lo[static_cast<size_t>(i)]);
    }

    // Per-chunk workspace buffers (sized to C).
    std::vector<float> q_mid_hi(static_cast<size_t>(C) * kD), q_mid_lo(static_cast<size_t>(C) * kD);
    std::vector<float> k_mid_l_hi(static_cast<size_t>(C) * kD), k_mid_l_lo(static_cast<size_t>(C) * kD);
    std::vector<float> k_mid_r_hi(static_cast<size_t>(C) * kD), k_mid_r_lo(static_cast<size_t>(C) * kD);
    std::vector<float> q_g_hi(static_cast<size_t>(C) * kD), q_g_lo(static_cast<size_t>(C) * kD);
    std::vector<float> k_bg_hi(static_cast<size_t>(C) * kD), k_bg_lo(static_cast<size_t>(C) * kD);
    std::vector<float> v_b_hi(static_cast<size_t>(C) * kD), v_b_lo(static_cast<size_t>(C) * kD);
    std::vector<float> k_end_hi(static_cast<size_t>(C) * kD), k_end_lo(static_cast<size_t>(C) * kD);
    std::vector<float> q_norm_f32(static_cast<size_t>(C) * kD), k_norm_f32(static_cast<size_t>(C) * kD);
    std::vector<float> g_cum(static_cast<size_t>(C) * kD);
    std::vector<float> beta_c(static_cast<size_t>(C));

    std::vector<float> KK(static_cast<size_t>(C) * C), QK(static_cast<size_t>(C) * C);
    std::vector<float> KK_hl(static_cast<size_t>(C) * C), KK_lh(static_cast<size_t>(C) * C);
    std::vector<float> QK_hl(static_cast<size_t>(C) * C), QK_lh(static_cast<size_t>(C) * C);
    std::vector<float> A_hi(static_cast<size_t>(C) * C), A_lo(static_cast<size_t>(C) * C);
    std::vector<float> T_hi(static_cast<size_t>(C) * C), T_lo(static_cast<size_t>(C) * C);

    std::vector<float> W_f32(static_cast<size_t>(C) * kD), W_hl(static_cast<size_t>(C) * kD), W_lh(static_cast<size_t>(C) * kD);
    std::vector<float> W_hi(static_cast<size_t>(C) * kD), W_lo(static_cast<size_t>(C) * kD);
    std::vector<float> U_f32(static_cast<size_t>(C) * kD), U_hl(static_cast<size_t>(C) * kD), U_lh(static_cast<size_t>(C) * kD);

    std::vector<float> WH_hi(static_cast<size_t>(C) * kD), WH_lo(static_cast<size_t>(C) * kD), WH_wl(static_cast<size_t>(C) * kD);
    std::vector<float> Delta_hi(static_cast<size_t>(C) * kD), Delta_lo(static_cast<size_t>(C) * kD);
    std::vector<float> dH_hi(static_cast<size_t>(kD) * kD), dH_lo(static_cast<size_t>(kD) * kD), dH_kl(static_cast<size_t>(kD) * kD);
    std::vector<float> O_inter_hi(static_cast<size_t>(C) * kD), O_inter_lo(static_cast<size_t>(C) * kD), O_inter_ql(static_cast<size_t>(C) * kD);
    std::vector<float> O_intra_hi(static_cast<size_t>(C) * kD), O_intra_lo(static_cast<size_t>(C) * kD), O_intra_al(static_cast<size_t>(C) * kD);

    // Deliberately populate stale Inf/NaN sentinels when testing partial-chunk guard.
    std::array<float, kD> stale_mid_val{};
    stale_mid_val.fill(inject_stale_vlm_sentinel ? std::numeric_limits<float>::infinity() : 0.0f);

    for (int c = 0; c < nc; ++c) {
        // ---- Stage 0: Mode 2 (wy_prep_kda) ----
        // Pass 1: cumsum G[i, d], G_end[d], and pivot G_mid[d].
        std::array<float, kD> g_acc{};
        g_acc.fill(0.0f);
        std::array<float, kD> g_first{};
        std::array<float, kD> g_mid = stale_mid_val;
        const int half = C >> 1;

        for (int i = 0; i < C; ++i) {
            const int t_rel = c * C + i;
            const bool valid = (t_rel < len);
            for (int d = 0; d < kD; ++d) {
                float gt = 0.0f;
                if (valid) {
                    const int t = t_begin + t_rel;
                    gt = kda_safe_gate(in.g_raw[static_cast<size_t>(t) * kD + d], kLowerBound);
                }
                g_acc[static_cast<size_t>(d)] += gt;
                g_cum[static_cast<size_t>(i) * kD + d] = g_acc[static_cast<size_t>(d)];
                if (i == 0) g_first[static_cast<size_t>(d)] = g_acc[static_cast<size_t>(d)];
                if (!full_hilo && i == half - 1) g_mid[static_cast<size_t>(d)] = g_acc[static_cast<size_t>(d)];
            }
        }
        const std::array<float, kD> g_end = g_acc;
        if (full_hilo) {
            for (int d = 0; d < kD; ++d) {
                g_mid[static_cast<size_t>(d)] = 0.5f * (g_first[static_cast<size_t>(d)] + g_end[static_cast<size_t>(d)]);
            }
        }

        // Pass 2: emit prep tensors (hi + optional lo bank).
        for (int i = 0; i < C; ++i) {
            const int t_rel = c * C + i;
            const bool valid = (t_rel < len);
            float inv_q = 0.0f, inv_k = 0.0f;
            float bt = 0.0f;
            if (valid) {
                const int t = t_begin + t_rel;
                float qq = 0.0f, kk = 0.0f;
                for (int d = 0; d < kD; ++d) {
                    const size_t idx = static_cast<size_t>(t) * kD + d;
                    qq += in.q[idx] * in.q[idx];
                    kk += in.k[idx] * in.k[idx];
                }
                inv_q = 1.0f / std::sqrt(qq + 1e-6f);
                inv_k = 1.0f / std::sqrt(kk + 1e-6f);
                bt = in.beta[static_cast<size_t>(t)];
            }
            beta_c[static_cast<size_t>(i)] = bt;

            for (int d = 0; d < kD; ++d) {
                const size_t oidx = static_cast<size_t>(i) * kD + d;
                float qv = 0.0f, kv = 0.0f, vv = 0.0f;
                if (valid) {
                    const int t = t_begin + t_rel;
                    const size_t idx = static_cast<size_t>(t) * kD + d;
                    qv = in.q[idx] * inv_q * kQScale;
                    kv = in.k[idx] * inv_k;
                    vv = in.v[idx];
                }
                q_norm_f32[oidx] = qv;
                k_norm_f32[oidx] = kv;

                const float gi = g_cum[oidx];
                const float e_pos = wy_exp_core(gi);
                const float e_end = wy_exp_core(g_end[static_cast<size_t>(d)] - gi);

                const float qg_v = qv * e_pos;
                const float kbg_v = (kv * bt) * e_pos;
                const float vb_v = vv * bt;
                const float ke_v = kv * e_end;

                float qm_v = 0.0f, kml_v = 0.0f, kmr_v = 0.0f;
                if (!c64_causal) {
                    // Explicit valid_mid guard matching W22 kernel fix: if (!valid) emit 0 directly
                    // without touching `wy_exp_core(gi - g_mid)` (prevents 0 * Inf = NaN!).
                    if (full_hilo) {
                        if (valid) {
                            const float gd = gi - g_mid[static_cast<size_t>(d)];
                            const float e_mpos = wy_exp_core(gd);
                            const float e_mneg = wy_exp_core(-gd);
                            qm_v = qv * e_mpos;
                            kml_v = (kv * bt) * e_mpos;
                            kmr_v = kv * e_mneg;
                        }
                    } else {
                        const float gd = gi - g_mid[static_cast<size_t>(d)];
                        const float e_mpos = wy_exp_core(gd);
                        const float e_mneg = wy_exp_core(-gd);
                        qm_v = qv * e_mpos;
                        kml_v = (kv * bt) * e_mpos;
                        kmr_v = kv * e_mneg;
                    }
                }

                bf16_split_hilo(qm_v, q_mid_hi[oidx], q_mid_lo[oidx]);
                bf16_split_hilo(kml_v, k_mid_l_hi[oidx], k_mid_l_lo[oidx]);
                bf16_split_hilo(kmr_v, k_mid_r_hi[oidx], k_mid_r_lo[oidx]);
                bf16_split_hilo(qg_v, q_g_hi[oidx], q_g_lo[oidx]);
                bf16_split_hilo(kbg_v, k_bg_hi[oidx], k_bg_lo[oidx]);
                bf16_split_hilo(vb_v, v_b_hi[oidx], v_b_lo[oidx]);
                bf16_split_hilo(ke_v, k_end_hi[oidx], k_end_lo[oidx]);
            }
        }

        // ---- Stage 1 & 2: Intra-chunk KK, QK, causal mask, triangular inverse ----
        if (c64_causal) {
            // Exact FP32 `kda_prefill_causal_bf16.o` for C=64:
            // KK[i, j] = sum_d (k_norm[i, d] * beta[i]) * k_norm[j, d] * exp(G[i, d] - G[j, d]) for j < i
            // QK[i, j] = sum_d q_norm[i, d] * k_norm[j, d] * exp(G[i, d] - G[j, d]) for j <= i
            std::fill(A_hi.begin(), A_hi.end(), 0.0f);
            std::fill(T_hi.begin(), T_hi.end(), 0.0f);
            std::vector<float> M(static_cast<size_t>(C) * C, 0.0f);
            for (int i = 0; i < C; ++i) {
                for (int j = 0; j <= i; ++j) {
                    float qk_acc = 0.0f;
                    float kk_acc = 0.0f;
                    for (int d = 0; d < kD; ++d) {
                        const float ed = wy_exp_core(g_cum[static_cast<size_t>(i) * kD + d] -
                                                     g_cum[static_cast<size_t>(j) * kD + d]);
                        qk_acc += q_norm_f32[static_cast<size_t>(i) * kD + d] *
                                  k_norm_f32[static_cast<size_t>(j) * kD + d] * ed;
                        if (j < i) {
                            kk_acc += (k_norm_f32[static_cast<size_t>(i) * kD + d] * beta_c[static_cast<size_t>(i)]) *
                                      k_norm_f32[static_cast<size_t>(j) * kD + d] * ed;
                        }
                    }
                    A_hi[static_cast<size_t>(i) * C + j] = bf16_round(qk_acc);
                    if (j < i) M[static_cast<size_t>(i) * C + j] = kk_acc;
                }
            }
            // Exact FP32 forward-substitution inverse of (I + M), cast to BF16 T_inv.
            std::vector<float> T_f32(static_cast<size_t>(C) * C, 0.0f);
            for (int i = 0; i < C; ++i) {
                T_f32[static_cast<size_t>(i) * C + i] = 1.0f;
                for (int j = 0; j < i; ++j) {
                    float sum = 0.0f;
                    for (int m = j; m < i; ++m) {
                        sum += M[static_cast<size_t>(i) * C + m] * T_f32[static_cast<size_t>(m) * C + j];
                    }
                    T_f32[static_cast<size_t>(i) * C + j] = -sum;
                }
            }
            for (int i = 0; i < C * C; ++i) T_hi[static_cast<size_t>(i)] = bf16_round(T_f32[static_cast<size_t>(i)]);
        } else {
            // C=16 MME KK = K_mid_l @ K_mid_r^T, QK = Q_mid @ K_mid_r^T.
            matmul_bf16_f32(k_mid_l_hi.data(), C, kD, k_mid_r_hi.data(), C, KK.data(), true);
            matmul_bf16_f32(q_mid_hi.data(), C, kD, k_mid_r_hi.data(), C, QK.data(), true);
            if (full_hilo) {
                matmul_bf16_f32(k_mid_l_hi.data(), C, kD, k_mid_r_lo.data(), C, KK_hl.data(), true);
                matmul_bf16_f32(k_mid_l_lo.data(), C, kD, k_mid_r_hi.data(), C, KK_lh.data(), true);
                matmul_bf16_f32(q_mid_hi.data(), C, kD, k_mid_r_lo.data(), C, QK_hl.data(), true);
                matmul_bf16_f32(q_mid_lo.data(), C, kD, k_mid_r_hi.data(), C, QK_lh.data(), true);
                for (int i = 0; i < C * C; ++i) {
                    KK[static_cast<size_t>(i)] += KK_hl[static_cast<size_t>(i)] + KK_lh[static_cast<size_t>(i)];
                    QK[static_cast<size_t>(i)] += QK_hl[static_cast<size_t>(i)] + QK_lh[static_cast<size_t>(i)];
                }
            } else {
                // W10 baseline: MME outputs BF16 KK/QK.
                for (int i = 0; i < C * C; ++i) {
                    KK[static_cast<size_t>(i)] = bf16_round(KK[static_cast<size_t>(i)]);
                    QK[static_cast<size_t>(i)] = bf16_round(QK[static_cast<size_t>(i)]);
                }
            }

            // Mode 1: strict lower-triangular M = tril(KK, -1), A_qk = tril(QK, 0), T = (I + M)^-1.
            std::vector<float> M(static_cast<size_t>(C) * C, 0.0f);
            std::vector<float> T_f32(static_cast<size_t>(C) * C, 0.0f);
            for (int i = 0; i < C; ++i) {
                for (int j = 0; j < C; ++j) {
                    const size_t idx = static_cast<size_t>(i) * C + j;
                    const float a_val = (j <= i) ? QK[idx] : 0.0f;
                    bf16_split_hilo(a_val, A_hi[idx], A_lo[idx]);
                    if (!full_hilo) A_lo[idx] = 0.0f;
                    M[idx] = (j < i) ? KK[idx] : 0.0f;
                }
            }
            for (int i = 0; i < C; ++i) {
                T_f32[static_cast<size_t>(i) * C + i] = 1.0f;
                for (int j = 0; j < i; ++j) {
                    float sum = 0.0f;
                    for (int m = j; m < i; ++m) {
                        sum += M[static_cast<size_t>(i) * C + m] * T_f32[static_cast<size_t>(m) * C + j];
                    }
                    T_f32[static_cast<size_t>(i) * C + j] = -sum;
                }
            }
            for (int i = 0; i < C * C; ++i) {
                bf16_split_hilo(T_f32[static_cast<size_t>(i)], T_hi[static_cast<size_t>(i)], T_lo[static_cast<size_t>(i)]);
                if (!full_hilo) T_lo[static_cast<size_t>(i)] = 0.0f;
            }
        }

        // ---- Stage 3: W = T @ K_bg, U = T @ V_b (+ Mode 7 under full_hilo) ----
        matmul_bf16_f32(T_hi.data(), C, C, k_bg_hi.data(), kD, W_f32.data(), false);
        matmul_bf16_f32(T_hi.data(), C, C, v_b_hi.data(), kD, U_f32.data(), false);
        if (full_hilo) {
            matmul_bf16_f32(T_hi.data(), C, C, k_bg_lo.data(), kD, W_hl.data(), false);
            matmul_bf16_f32(T_lo.data(), C, C, k_bg_hi.data(), kD, W_lh.data(), false);
            matmul_bf16_f32(T_hi.data(), C, C, v_b_lo.data(), kD, U_hl.data(), false);
            matmul_bf16_f32(T_lo.data(), C, C, v_b_hi.data(), kD, U_lh.data(), false);
            // Mode 7 (`wy_sum3_hilo_f32`):
            for (int i = 0; i < C * kD; ++i) {
                const float wtot = W_f32[static_cast<size_t>(i)] + W_hl[static_cast<size_t>(i)] + W_lh[static_cast<size_t>(i)];
                bf16_split_hilo(wtot, W_hi[static_cast<size_t>(i)], W_lo[static_cast<size_t>(i)]);
                U_f32[static_cast<size_t>(i)] += U_hl[static_cast<size_t>(i)] + U_lh[static_cast<size_t>(i)];
            }
        } else {
            for (int i = 0; i < C * kD; ++i) {
                W_hi[static_cast<size_t>(i)] = bf16_round(W_f32[static_cast<size_t>(i)]);
                W_lo[static_cast<size_t>(i)] = 0.0f;
            }
        }

        // ---- Stage 4: Inter-chunk recurrence ----
        // WH = W @ H^T (with H_hi, H_lo, and W_lo under full_hilo)
        matmul_bf16_f32(W_hi.data(), C, kD, H_hi.data(), kD, WH_hi.data(), true);
        matmul_bf16_f32(W_hi.data(), C, kD, H_lo.data(), kD, WH_lo.data(), true);
        if (full_hilo) {
            matmul_bf16_f32(W_lo.data(), C, kD, H_hi.data(), kD, WH_wl.data(), true);
        } else {
            std::fill(WH_wl.begin(), WH_wl.end(), 0.0f);
        }

        // Mode 4: Delta = U_f32 - WH_hi - WH_lo - WH_wl -> (Delta_hi, Delta_lo)
        for (int i = 0; i < C * kD; ++i) {
            const float dv = U_f32[static_cast<size_t>(i)] - WH_hi[static_cast<size_t>(i)] -
                             WH_lo[static_cast<size_t>(i)] - WH_wl[static_cast<size_t>(i)];
            bf16_split_hilo(dv, Delta_hi[static_cast<size_t>(i)], Delta_lo[static_cast<size_t>(i)]);
        }

        // O_inter = Q_g @ H^T (parallel with Mode 4 in hardware!)
        matmul_bf16_f32(q_g_hi.data(), C, kD, H_hi.data(), kD, O_inter_hi.data(), true);
        matmul_bf16_f32(q_g_hi.data(), C, kD, H_lo.data(), kD, O_inter_lo.data(), true);
        if (full_hilo) {
            matmul_bf16_f32(q_g_lo.data(), C, kD, H_hi.data(), kD, O_inter_ql.data(), true);
        } else {
            std::fill(O_inter_ql.begin(), O_inter_ql.end(), 0.0f);
        }

        // dH = K_end^T @ Delta (note H layout is [V=128, K=128], so dH[v, k] = sum_i Delta[i, v] * K_end[i, k])
        // In hardware: MME computes [K=128, V=128] = K_end^T @ Delta, and Mode 5 stores H[k, v] equivalently.
        // Here H is indexed H[v, k], so dH[v, k] = Delta^T @ K_end.
        matmul_at_b_bf16_f32(Delta_hi.data(), C, kD, k_end_hi.data(), kD, dH_hi.data());
        matmul_at_b_bf16_f32(Delta_lo.data(), C, kD, k_end_hi.data(), kD, dH_lo.data());
        if (full_hilo) {
            matmul_at_b_bf16_f32(Delta_hi.data(), C, kD, k_end_lo.data(), kD, dH_kl.data());
        } else {
            std::fill(dH_kl.begin(), dH_kl.end(), 0.0f);
        }

        // Mode 5: H_f32[v, k] = H_f32[v, k] * exp(G_end[k]) + dH_hi + dH_lo + dH_kl -> (H_hi, H_lo)
        std::array<float, kD> e_end_vec{};
        for (int k = 0; k < kD; ++k) e_end_vec[static_cast<size_t>(k)] = wy_exp_core(g_end[static_cast<size_t>(k)]);
        for (int v = 0; v < kD; ++v) {
            for (int k = 0; k < kD; ++k) {
                const size_t idx = static_cast<size_t>(v) * kD + k;
                const float hnew = H_f32[idx] * e_end_vec[static_cast<size_t>(k)] +
                                   dH_hi[idx] + dH_lo[idx] + dH_kl[idx];
                H_f32[idx] = hnew;
                bf16_split_hilo(hnew, H_hi[idx], H_lo[idx]);
            }
        }

        // ---- Stage 5: O_intra = A_qk @ Delta + Mode 6 combine ----
        matmul_bf16_f32(A_hi.data(), C, C, Delta_hi.data(), kD, O_intra_hi.data(), false);
        matmul_bf16_f32(A_hi.data(), C, C, Delta_lo.data(), kD, O_intra_lo.data(), false);
        if (full_hilo) {
            matmul_bf16_f32(A_lo.data(), C, C, Delta_hi.data(), kD, O_intra_al.data(), false);
        } else {
            std::fill(O_intra_al.begin(), O_intra_al.end(), 0.0f);
        }

        for (int i = 0; i < C; ++i) {
            const int t_rel = c * C + i;
            if (t_rel >= len) break;
            for (int v = 0; v < kD; ++v) {
                const size_t src = static_cast<size_t>(i) * kD + v;
                const size_t dst = static_cast<size_t>(t_rel) * kD + v;
                const float of = O_inter_hi[src] + O_inter_lo[src] + O_inter_ql[src] +
                                 O_intra_hi[src] + O_intra_lo[src] + O_intra_al[src];
                res.out_f32[dst] = of;
                res.out_bf16[dst] = bf16_round(of);
            }
        }
    }

    res.h_final = std::move(H_f32);
    return res;
}

struct Metrics {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double cos_sim = 1.0;
    int non_finite = 0;
};

Metrics compare_vecs(const std::vector<float>& ref, const std::vector<float>& got) {
    Metrics m;
    double dot = 0.0, nr = 0.0, ng = 0.0, max_r = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++m.non_finite;
            continue;
        }
        const double d = std::fabs(r - g);
        if (d > m.max_abs) m.max_abs = d;
        if (std::fabs(r) > max_r) max_r = std::fabs(r);
        dot += r * g;
        nr += r * r;
        ng += g * g;
    }
    m.max_rel = (max_r > 1e-12) ? (m.max_abs / max_r) : m.max_abs;
    m.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : ((nr == 0.0 && ng == 0.0) ? 1.0 : 0.0);
    return m;
}

int g_failures = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void run_single_length_case(int T,
                            uint32_t seed,
                            Regime regime,
                            const char* tag,
                            bool nonzero_init,
                            bool check_c64) {
    const KdaInputs in = make_inputs(T, seed, regime, nonzero_init);
    const KdaOutputs ref = run_sequential_kda_ref(in, 0, T, in.h_init);
    const KdaOutputs w22 = run_wy_sim(in, 0, T, in.h_init, WyMode::kW22FullHiloC16, 16, true);

    const Metrics m_of32 = compare_vecs(ref.out_f32, w22.out_f32);
    const Metrics m_obf16 = compare_vecs(ref.out_f32, w22.out_bf16);
    const Metrics m_ssm = compare_vecs(ref.h_final, w22.h_final);

    std::printf("[C16 full_hilo] %-18s T=%5d (mod16=%2d): "
                "O_f32(max_rel=%.2e cos=%.8f) O_bf16(cos=%.7f) SSM(max_rel=%.2e cos=%.8f) nan=%d\n",
                tag, T, T % 16,
                m_of32.max_rel, m_of32.cos_sim,
                m_obf16.cos_sim,
                m_ssm.max_rel, m_ssm.cos_sim,
                m_of32.non_finite + m_ssm.non_finite);

    check_true(m_of32.non_finite == 0 && m_obf16.non_finite == 0 && m_ssm.non_finite == 0,
               "C16 full_hilo non-finite output or SSM");
    check_true(m_of32.cos_sim > 0.999999, "C16 full_hilo O_f32 cos <= 0.999999");
    check_true(m_obf16.cos_sim > 0.99999, "C16 full_hilo O_bf16 cos <= 0.99999");
    check_true(m_ssm.cos_sim > 0.999999, "C16 full_hilo SSM cos <= 0.999999");
    check_true(m_of32.max_rel < 2.0e-4, "C16 full_hilo O_f32 max_rel >= 2e-4");
    check_true(m_ssm.max_rel < 2.0e-4, "C16 full_hilo SSM max_rel >= 2e-4");

    if (check_c64) {
        const KdaOutputs c64 = run_wy_sim(in, 0, T, in.h_init, WyMode::kW10C64Causal, 64, true);
        const Metrics c64_o = compare_vecs(ref.out_f32, c64.out_f32);
        const Metrics c64_s = compare_vecs(ref.h_final, c64.h_final);
        std::printf("[C64 causal   ] %-18s T=%5d (mod64=%2d): "
                    "O_f32(max_rel=%.2e cos=%.8f) SSM(max_rel=%.2e cos=%.8f) nan=%d\n",
                    tag, T, T % 64,
                    c64_o.max_rel, c64_o.cos_sim,
                    c64_s.max_rel, c64_s.cos_sim,
                    c64_o.non_finite + c64_s.non_finite);
        check_true(c64_o.non_finite == 0 && c64_s.non_finite == 0, "C64 non-finite");
        check_true(c64_o.cos_sim > 0.99999, "C64 O_f32 cos <= 0.99999");
        check_true(c64_s.cos_sim > 0.99999, "C64 SSM cos <= 0.99999");
    }
}

// Simulate multi-chunk runner prefill carry (`prefill_chunk = 2048`) with BOTH:
//   (a) padded WY on the final partial chunk (exercising Mode 2 `valid_mid` guard)
//   (b) runner-style aligned-16 WY + sequential KDA odd-tail carry
void run_multichunk_carry_case(const char* name, int T_total, uint32_t seed, bool compare_vs_w10) {
    constexpr int kChunk = 2048;
    const KdaInputs in = make_inputs(T_total, seed, Regime::kStandardMixed, false);
    const KdaOutputs ref = run_sequential_kda_ref(in, 0, T_total, in.h_init);

    auto exec_multichunk = [&](WyMode mode, bool split_odd_tail) -> KdaOutputs {
        KdaOutputs acc;
        acc.out_f32.resize(static_cast<size_t>(T_total) * kD);
        acc.out_bf16.resize(static_cast<size_t>(T_total) * kD);
        std::vector<float> h = in.h_init;
        for (int pos = 0; pos < T_total; pos += kChunk) {
            const int end = std::min(pos + kChunk, T_total);
            const int len = end - pos;
            if (split_odd_tail && (len % 16 != 0)) {
                const int aligned = (len / 16) * 16;
                if (aligned > 0) {
                    KdaOutputs p = run_wy_sim(in, pos, pos + aligned, h, mode, 16, true);
                    std::copy(p.out_f32.begin(), p.out_f32.end(), acc.out_f32.begin() + static_cast<size_t>(pos) * kD);
                    std::copy(p.out_bf16.begin(), p.out_bf16.end(), acc.out_bf16.begin() + static_cast<size_t>(pos) * kD);
                    h = std::move(p.h_final);
                }
                KdaOutputs tail = run_sequential_kda_ref(in, pos + aligned, end, h);
                std::copy(tail.out_f32.begin(), tail.out_f32.end(),
                          acc.out_f32.begin() + static_cast<size_t>(pos + aligned) * kD);
                std::copy(tail.out_bf16.begin(), tail.out_bf16.end(),
                          acc.out_bf16.begin() + static_cast<size_t>(pos + aligned) * kD);
                h = std::move(tail.h_final);
            } else {
                KdaOutputs p = run_wy_sim(in, pos, end, h, mode, 16, true);
                std::copy(p.out_f32.begin(), p.out_f32.end(), acc.out_f32.begin() + static_cast<size_t>(pos) * kD);
                std::copy(p.out_bf16.begin(), p.out_bf16.end(), acc.out_bf16.begin() + static_cast<size_t>(pos) * kD);
                h = std::move(p.h_final);
            }
        }
        acc.h_final = std::move(h);
        return acc;
    };

    const KdaOutputs w22_pad = exec_multichunk(WyMode::kW22FullHiloC16, false);
    const KdaOutputs w22_split = exec_multichunk(WyMode::kW22FullHiloC16, true);
    const Metrics mp_o = compare_vecs(ref.out_f32, w22_pad.out_f32);
    const Metrics mp_s = compare_vecs(ref.h_final, w22_pad.h_final);
    const Metrics ms_o = compare_vecs(ref.out_f32, w22_split.out_f32);
    const Metrics ms_s = compare_vecs(ref.h_final, w22_split.h_final);

    std::printf("[MULTI %-7s] T=%5d (mod16=%2d) padded-WY:  O(max_rel=%.2e cos=%.8f) SSM(max_rel=%.2e cos=%.8f) nan=%d\n",
                name, T_total, T_total % 16, mp_o.max_rel, mp_o.cos_sim, mp_s.max_rel, mp_s.cos_sim,
                mp_o.non_finite + mp_s.non_finite);
    std::printf("[MULTI %-7s] T=%5d (mod16=%2d) split-tail: O(max_rel=%.2e cos=%.8f) SSM(max_rel=%.2e cos=%.8f) nan=%d\n",
                name, T_total, T_total % 16, ms_o.max_rel, ms_o.cos_sim, ms_s.max_rel, ms_s.cos_sim,
                ms_o.non_finite + ms_s.non_finite);

    check_true(mp_o.non_finite == 0 && mp_s.non_finite == 0, "multi-chunk padded-WY non-finite");
    check_true(ms_o.non_finite == 0 && ms_s.non_finite == 0, "multi-chunk split-tail non-finite");
    check_true(mp_o.cos_sim > 0.999999 && mp_s.cos_sim > 0.999999, "multi-chunk padded-WY cos <= 0.999999");
    check_true(ms_o.cos_sim > 0.999999 && ms_s.cos_sim > 0.999999, "multi-chunk split-tail cos <= 0.999999");
    check_true(mp_o.max_rel < 2.0e-4 && mp_s.max_rel < 2.0e-4, "multi-chunk padded-WY max_rel >= 2e-4");
    check_true(ms_o.max_rel < 2.0e-4 && ms_s.max_rel < 2.0e-4, "multi-chunk split-tail max_rel >= 2e-4");

    if (compare_vs_w10) {
        const KdaOutputs w10_split = exec_multichunk(WyMode::kW10BaselineC16, true);
        const Metrics mw10_o = compare_vecs(ref.out_f32, w10_split.out_f32);
        const Metrics mw10_s = compare_vecs(ref.h_final, w10_split.h_final);
        const double gain_o = mw10_o.max_rel / std::max(ms_o.max_rel, 1e-12);
        const double gain_s = mw10_s.max_rel / std::max(ms_s.max_rel, 1e-12);
        std::printf("[W10 vs W22   ] %-7s W10_C16: O(max_rel=%.2e cos=%.8f) SSM(max_rel=%.2e cos=%.8f) -> W22 gain: O=%.1fx SSM=%.1fx\n",
                    name, mw10_o.max_rel, mw10_o.cos_sim, mw10_s.max_rel, mw10_s.cos_sim, gain_o, gain_s);
        check_true(gain_o > 100.0 && gain_s > 100.0, "W22 full_hilo did not achieve >100x error reduction vs W10 baseline");
    }
}

#if HAS_BANZ_WY_HOST_HEADER
void run_host_header_checks() {
    banz_wy::WyConfig cfg{};
    cfg.model = banz_wy::ModelKind::kKdaPerK;
    cfg.num_k_heads = 16u;
    cfg.num_v_heads = 16u;
    cfg.chunk_size = 16u;
    cfg.use_sram_state = true;
    cfg.state_hilo_fp32 = true;
    cfg.f32_io = true;
    cfg.f32_aux = true;
    cfg.delta_hilo = true;
    cfg.full_hilo = true;

    const uint64_t sram_bytes = banz_wy::required_sram_bytes(cfg);
    // Expected for HV=16, C=16, full_hilo:
    // H_f32 (1 MiB) + H_bf16 (0.5 MiB) + H_lo (0.5 MiB) + dH (1 MiB) + dH_lo (1 MiB)
    // + WH (0.125 MiB) + WH_lo (0.125 MiB) + dH_kl (1 MiB) + WH_wl (0.125 MiB) = 5.375 MiB.
    check_true(sram_bytes == 5636096ULL, "required_sram_bytes(HV=16, C=16, full_hilo) != 5.375 MiB");

    const uint64_t scratch_2048 = banz_wy::required_scratch_bytes(cfg, 2048u, true);
    check_true(scratch_2048 > 0ULL && scratch_2048 < (512ULL << 20), "required_scratch_bytes(2048, full_hilo) out of bounds");

    const auto sl = banz_wy::plan_scratch(cfg, 2048u, 0x10000000ULL, 0x20000000ULL, 32ULL << 20);
    check_true(sl.w_hh != 0ULL && sl.w_hl != 0ULL && sl.w_lh != 0ULL, "full_hilo W 3-term scratch missing");
    check_true(sl.u_hh != 0ULL && sl.u_hl != 0ULL && sl.u_lh != 0ULL, "full_hilo U 3-term scratch missing");
    check_true(sl.kk_hl != 0ULL && sl.kk_lh != 0ULL && sl.qk_hl != 0ULL && sl.qk_lh != 0ULL,
               "full_hilo KK/QK cross-term scratch missing");
    check_true(sl.w_buf_lo != 0ULL && sl.wh_wl_buf != 0ULL && sl.dh_kl_buf != 0ULL &&
               sl.o_inter_ql != 0ULL && sl.o_intra_al != 0ULL,
               "full_hilo Stage-4/5 cross-term scratch missing");
    // Double-banked stride checks for T=2048, C=16, HV=16 -> b_ch = 128 * 16 = 2048.
    const uint64_t exp_prep_bank = 2048ULL * 16ULL * 128ULL * 2ULL;
    const uint64_t exp_cc_bank = 2048ULL * 16ULL * 16ULL * 2ULL;
    check_true(sl.q_aux_lo == sl.q_aux + exp_prep_bank, "q_aux_lo bank offset mismatch");
    check_true(sl.k_aux_lo == sl.k_aux + exp_prep_bank, "k_aux_lo bank offset mismatch");
    check_true(sl.q_g_lo == sl.q_g + exp_prep_bank, "q_g_lo bank offset mismatch");
    check_true(sl.k_bg_lo == sl.k_bg + exp_prep_bank, "k_bg_lo bank offset mismatch");
    check_true(sl.v_b_lo == sl.v_b + exp_prep_bank, "v_b_lo bank offset mismatch");
    check_true(sl.k_end_lo == sl.k_end + exp_prep_bank, "k_end_lo bank offset mismatch");
    check_true(sl.aux0_lo == sl.aux0 + exp_prep_bank, "aux0_lo bank offset mismatch");
    check_true(sl.a_qk_lo == sl.a_qk + exp_cc_bank, "a_qk_lo bank offset mismatch");
    check_true(sl.t_inv_lo == sl.t_inv + exp_cc_bank, "t_inv_lo bank offset mismatch");
    check_true(sl.sram_bytes == sram_bytes, "plan_scratch sram_bytes mismatch");

    // Dtype validator positive + fail-closed negative checks for Mode 4/6/7.
    constexpr uint32_t kFullFlags = banz_wy::kWyFlagHiloFp32 | banz_wy::kWyFlagF32Io |
                                    banz_wy::kWyFlagF32Aux | banz_wy::kWyFlagDeltaHilo |
                                    banz_wy::kWyFlagFullHilo;
    auto mk_tp = [](uint32_t mode, uint32_t flags, std::initializer_list<uint32_t> dts) {
        ge::TpcLaunchParams tp{};
        tp.srfs.assign(7u, 0u);
        tp.srfs[0] = mode;
        tp.srfs[6] = flags;
        for (uint32_t dt : dts) {
            ge::BlockTpcTensor td{};
            td.tensor_config = dt & 0xFu;
            tp.tensors.push_back(td);
        }
        return tp;
    };
    const uint32_t kBF = static_cast<uint32_t>(ge::kTpcDtBf16);
    const uint32_t kF3 = static_cast<uint32_t>(ge::kTpcDtFp32);
    std::string err;

    check_true(banz_wy::validate_wy_mode46_dtypes(mk_tp(4u, kFullFlags, {kF3, kF3, kBF, kF3, kBF, kF3}), &err),
               "Mode 4 full_hilo valid dtypes rejected");
    check_true(!banz_wy::validate_wy_mode46_dtypes(mk_tp(4u, kFullFlags, {kF3, kF3, kBF, kF3, kBF, kBF}), &err),
               "Mode 4 full_hilo bad t5 dtype accepted");
    check_true(!banz_wy::validate_wy_mode46_dtypes(mk_tp(4u, kFullFlags, {kF3, kF3, kBF, kF3, kBF}), &err),
               "Mode 4 full_hilo missing t5 tensor accepted");

    check_true(banz_wy::validate_wy_mode46_dtypes(mk_tp(6u, kFullFlags, {kF3, kF3, kBF, kF3, kF3, kF3, kF3}), &err),
               "Mode 6 full_hilo valid dtypes rejected");
    check_true(!banz_wy::validate_wy_mode46_dtypes(mk_tp(6u, kFullFlags, {kF3, kF3, kBF, kF3, kF3, kF3, kBF}), &err),
               "Mode 6 full_hilo bad t6 dtype accepted");
    check_true(!banz_wy::validate_wy_mode46_dtypes(mk_tp(6u, kFullFlags | 128u, {kF3, kF3, kBF, kF3, kF3, kF3, kF3}), &err),
               "Mode 6 unknown flags bit accepted");

    check_true(banz_wy::validate_wy_mode7_dtypes(mk_tp(7u, 0u, {kF3, kF3, kF3, kF3, kF3, kF3, kBF, kBF, kF3}), &err),
               "Mode 7 valid dtypes rejected");
    check_true(!banz_wy::validate_wy_mode7_dtypes(mk_tp(7u, 1u, {kF3, kF3, kF3, kF3, kF3, kF3, kBF, kBF, kF3}), &err),
               "Mode 7 nonzero flags accepted");
    check_true(!banz_wy::validate_wy_mode7_dtypes(mk_tp(7u, 0u, {kF3, kF3, kF3, kF3, kF3, kBF, kBF, kBF, kF3}), &err),
               "Mode 7 bad input dtype accepted");
    check_true(!banz_wy::validate_wy_mode7_dtypes(mk_tp(7u, 0u, {kF3, kF3, kF3, kF3, kF3, kF3, kBF, kBF, kBF}), &err),
               "Mode 7 bad U_f32 dtype accepted");

    std::printf("[HOST HEADER  ] banz_wy_prefill.hpp full_hilo checks PASS (sram=%.3f MiB, hbm_2048=%.2f MiB)\n",
                static_cast<double>(sram_bytes) / (1024.0 * 1024.0),
                static_cast<double>(scratch_2048) / (1024.0 * 1024.0));
}
#endif

} // namespace

int main() {
    std::printf("=== GLM-5.3 KDA WY C=16 / C=64 Wave-22 Offline Golden Reference Test ===\n");

    // 1. All requested lengths T in {16, 17, 30, 31, 32, 33, 64, 65, 128, 130, 512, 1024, 1038, 2048}
    const int lengths[] = {16, 17, 30, 31, 32, 33, 64, 65, 128, 130, 512, 1024, 1038, 2048};
    uint32_t seed = 20261211u;
    for (int T : lengths) {
        const bool nonzero_init = (T % 2 == 1) || (T == 16) || (T == 1024) || (T == 2048);
        const bool check_c64 = (T == 64 || T == 65 || T == 128 || T == 512 || T == 1024 || T == 2048);
        run_single_length_case(T, seed++, Regime::kStandardMixed, "standard_mixed", nonzero_init, check_c64);
    }

    // 2. Stress regimes: steep `-5.0` saturation (minimax pivot) & correlated high-beta (triangular inverse).
    run_single_length_case(30, seed++, Regime::kSteepDecay, "steep_decay_m5", true, false);
    run_single_length_case(128, seed++, Regime::kSteepDecay, "steep_decay_m5", true, true);
    run_single_length_case(1038, seed++, Regime::kSteepDecay, "steep_decay_m5", true, false);
    run_single_length_case(65, seed++, Regime::kCorrelatedHighBeta, "corr_high_beta", true, true);
    run_single_length_case(512, seed++, Regime::kCorrelatedHighBeta, "corr_high_beta", true, true);

    // 3. Multi-chunk state carry matching silicon prompts:
    //    `wyf_4k` = 3870 tokens (2048 + 1822, mod16 = 14)
    //    `wyf_23k` = 23142 tokens (11 * 2048 + 614, mod16 = 6) -- exact prompt that triggered 'U-CY0'!
    run_multichunk_carry_case("wyf_4k", 3870, seed++, true);
    run_multichunk_carry_case("wyf_23k", 23142, seed++, true);

#if HAS_BANZ_WY_HOST_HEADER
    run_host_header_checks();
#endif

    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d assertion(s) failed.\n", g_failures);
        return 1;
    }
    std::printf("\nALL TESTS PASSED (0 failures).\n");
    return 0;
}
