// Copyright 2026 Banz F1 Engine Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room host FP64 reference model for the Intel Gaudi 2 parallel chunked WY KDA
// prefill pipeline (`tools/banz_wy_prefill.hpp` + `banz_wy_prefill_ops_hilo_bf16.c`),
// with independent per-stage BF16 RHNE rounding toggles (W10-WY P0 specification in
// `W10_WY_PARITY_RCA_AND_SPEC.md`).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace banz_wy_ref {

inline constexpr double kKdaDefaultQScale     = 0.08838834764831845; // 1 / sqrt(128)
inline constexpr double kKdaDefaultLowerBound = -5.0;
inline constexpr double kKdaNormEps           = 1e-6;

inline float bf16_rhne_f32(double x) noexcept {
    const float f = static_cast<float>(x);
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) u |= 0x00400000u; // canonicalize qNaN
        u &= 0xFFFF0000u;
    } else {
        const uint32_t lsb = (u >> 16u) & 1u;
        u += 0x7FFFu + lsb;
        u &= 0xFFFF0000u;
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline void split_bf16_hilo(double x, double& hi, double& lo) noexcept {
    const float fhi = bf16_rhne_f32(x);
    hi = static_cast<double>(fhi);
    if (!std::isfinite(fhi)) {
        lo = 0.0;
        return;
    }
    lo = static_cast<double>(bf16_rhne_f32(static_cast<double>(static_cast<float>(x)) - hi));
}

inline double sigmoid_f64(double x) noexcept {
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

struct WyStageRoundFlags {
    bool round_prep         = false; // q_g, k_bg, v_b, k_end, q_mid, k_mid_l, k_mid_r -> BF16
    bool round_kk_qk        = false; // KK_raw, QK_raw MME output -> BF16
    bool round_a_tinv       = false; // A_qk, T_inv stores -> BF16
    bool round_w            = false; // W = T_inv @ k_bg -> BF16
    bool round_u            = false; // U = T_inv @ v_b -> BF16 (false when f32_aux=true)
    bool round_h_single     = false; // single BF16 H shadow (pre-W6)
    bool h_hilo             = false; // W6 BF16 hi+lo split of H_f32
    bool round_wh_ointer    = false; // WH / O_inter outputs -> BF16 (false when f32_io=true)
    bool round_delta_single = false; // single BF16 Delta (pre-W10 P2)
    bool delta_hilo         = false; // W10 P2 BF16 hi+lo split of Delta
    bool round_ointra       = false; // O_intra output -> BF16 (false when f32_aux=true)
    bool round_dh_bf16      = false; // dH output -> BF16 (false when dh_fp32=true)
    bool round_state_f32    = true;  // H_f32 accumulator precision
    bool round_out_bf16     = false; // final out BF16 cast

    static constexpr WyStageRoundFlags pure_fp64() noexcept {
        WyStageRoundFlags f{};
        f.round_state_f32 = false;
        return f;
    }
    // Isolate state + aux + delta stages (prep/kk_qk/a_tinv/w kept exact FP64).
    static constexpr WyStageRoundFlags mid_bf16_baseline() noexcept {
        WyStageRoundFlags f{};
        f.round_u = true;
        f.round_h_single = true;
        f.round_wh_ointer = true;
        f.round_delta_single = true;
        f.round_ointra = true;
        return f;
    }
    static constexpr WyStageRoundFlags mid_f32_aux_delta_hilo() noexcept {
        WyStageRoundFlags f{};
        f.h_hilo = true;
        f.delta_hilo = true;
        return f;
    }
    // Full hardware-stage models (including BF16 prep/kk_qk/a_tinv/w).
    static constexpr WyStageRoundFlags hw_w6_hilo() noexcept {
        WyStageRoundFlags f{};
        f.round_prep = true;
        f.round_kk_qk = true;
        f.round_a_tinv = true;
        f.round_w = true;
        f.round_u = true;
        f.h_hilo = true;
        f.round_wh_ointer = true;
        f.round_delta_single = true;
        f.round_ointra = true;
        return f;
    }
    static constexpr WyStageRoundFlags hw_w8_f32_io() noexcept {
        WyStageRoundFlags f = hw_w6_hilo();
        f.round_wh_ointer = false;
        return f;
    }
    static constexpr WyStageRoundFlags hw_w10_f32_aux() noexcept {
        WyStageRoundFlags f = hw_w8_f32_io();
        f.round_u = false;
        f.round_ointra = false;
        return f;
    }
    static constexpr WyStageRoundFlags hw_w10_f32_aux_delta_hilo() noexcept {
        WyStageRoundFlags f = hw_w10_f32_aux();
        f.round_delta_single = false;
        f.delta_hilo = true;
        return f;
    }
};

struct WyRelError {
    double out_max_rel = 0.0; // max |a - b| / max(max |b|, 1e-12)
    double ssm_max_rel = 0.0;
};

inline WyRelError compute_rel_error(const std::vector<float>& got_out,
                                    const std::vector<float>& ref_out,
                                    const std::vector<float>& got_ssm,
                                    const std::vector<float>& ref_ssm) noexcept {
    auto rel = [](const std::vector<float>& a, const std::vector<float>& b) noexcept {
        const size_t n = std::min(a.size(), b.size());
        double max_ref = 1e-12;
        double max_abs = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            const double bv = static_cast<double>(b[i]);
            const double av = static_cast<double>(a[i]);
            if (!std::isfinite(av)) return 1e30;
            max_ref = std::max(max_ref, std::abs(bv));
            max_abs = std::max(max_abs, std::abs(av - bv));
        }
        return max_abs / max_ref;
    };
    return WyRelError{rel(got_out, ref_out), rel(got_ssm, ref_ssm)};
}

// Single-head KDA gate + L2-norm preprocessing helper (matching `gdn_recurrent_body.h`).
inline void prepare_kda_token(const float* q_raw, const float* k_raw,
                              const float* g_raw, float b_raw,
                              float a_log, const float* dt_bias,
                              uint32_t D, double q_scale, double lower_bound,
                              double* q_out, double* k_out, double* g_out, double& beta_out) noexcept {
    double qn2 = 0.0;
    double kn2 = 0.0;
    for (uint32_t d = 0u; d < D; ++d) {
        const double qv = static_cast<double>(q_raw[d]);
        const double kv = static_cast<double>(k_raw[d]);
        qn2 += qv * qv;
        kn2 += kv * kv;
    }
    const double q_inv = q_scale / std::sqrt(qn2 + kKdaNormEps);
    const double k_inv = 1.0 / std::sqrt(kn2 + kKdaNormEps);
    const double a_exp = std::exp(static_cast<double>(a_log));
    for (uint32_t d = 0u; d < D; ++d) {
        q_out[d] = static_cast<double>(q_raw[d]) * q_inv;
        k_out[d] = static_cast<double>(k_raw[d]) * k_inv;
        const double x = a_exp * (static_cast<double>(g_raw[d]) + static_cast<double>(dt_bias[d]));
        g_out[d] = (lower_bound < 0.0)
                       ? (lower_bound * sigmoid_f64(x))
                       : (-std::log1p(std::exp(std::min(x, 40.0))));
    }
    beta_out = sigmoid_f64(static_cast<double>(b_raw));
}

// Sequential FP32 single-head KDA reference. Layouts: q/k/v/g/out [T, D], dt_bias [D], ssm [D, D].
inline void kda_sequential_f32_ref(uint32_t T, uint32_t D,
                                   const float* q, const float* k, const float* v,
                                   const float* g, const float* beta_raw,
                                   float a_log, const float* dt_bias,
                                   const float* ssm_init,
                                   std::vector<float>& out,
                                   std::vector<float>& ssm_out,
                                   double q_scale = kKdaDefaultQScale,
                                   double lower_bound = kKdaDefaultLowerBound) {
    out.assign(size_t(T) * D, 0.0f);
    ssm_out.assign(size_t(D) * D, 0.0f);
    if (ssm_init) std::memcpy(ssm_out.data(), ssm_init, size_t(D) * D * sizeof(float));
    std::vector<double> qt(D), kt(D), gt(D);
    std::vector<float> dec(D);
    for (uint32_t t = 0u; t < T; ++t) {
        double bt = 0.0;
        prepare_kda_token(q + size_t(t) * D, k + size_t(t) * D, g + size_t(t) * D,
                          beta_raw[t], a_log, dt_bias, D, q_scale, lower_bound,
                          qt.data(), kt.data(), gt.data(), bt);
        for (uint32_t d = 0u; d < D; ++d) dec[d] = std::exp(static_cast<float>(gt[d]));
        const float bf = static_cast<float>(bt);
        for (uint32_t vi = 0u; vi < D; ++vi) {
            float* hrow = ssm_out.data() + size_t(vi) * D;
            float v_hat = 0.0f;
            for (uint32_t ki = 0u; ki < D; ++ki) {
                const float hv = hrow[ki] * dec[ki];
                hrow[ki] = hv;
                v_hat += hv * static_cast<float>(kt[ki]);
            }
            const float dl = bf * (v[size_t(t) * D + vi] - v_hat);
            float ov = 0.0f;
            for (uint32_t ki = 0u; ki < D; ++ki) {
                const float hv = hrow[ki] + dl * static_cast<float>(kt[ki]);
                hrow[ki] = hv;
                ov += hv * static_cast<float>(qt[ki]);
            }
            out[size_t(t) * D + vi] = ov;
        }
    }
}

// Chunked WY FP64 single-head KDA reference with per-stage BF16 RHNE toggles (`T % C == 0`).
inline bool kda_wy_chunked_ref(uint32_t T, uint32_t D, uint32_t C,
                               const WyStageRoundFlags& rf,
                               const float* q, const float* k, const float* v,
                               const float* g, const float* beta_raw,
                               float a_log, const float* dt_bias,
                               const float* ssm_init,
                               std::vector<float>& out,
                               std::vector<float>& ssm_out,
                               double q_scale = kKdaDefaultQScale,
                               double lower_bound = kKdaDefaultLowerBound) {
    if (C == 0u || D == 0u || (T % C) != 0u) return false;
    auto maybe_bf = [](double x, bool en) noexcept -> double {
        return en ? static_cast<double>(bf16_rhne_f32(x)) : x;
    };
    const uint32_t nc = T / C;
    out.assign(size_t(T) * D, 0.0f);
    std::vector<double> H(size_t(D) * D, 0.0);
    if (ssm_init) {
        for (size_t i = 0u; i < size_t(D) * D; ++i) H[i] = static_cast<double>(ssm_init[i]);
    }
    const bool use_mid_pivot = (C == 16u);
    const uint32_t piv = C / 2u - 1u;

    std::vector<double> qn(size_t(C) * D), kn(size_t(C) * D), gc(size_t(C) * D), bv(C);
    std::vector<double> q_g(size_t(C) * D), k_bg(size_t(C) * D), v_b(size_t(C) * D), k_end(size_t(C) * D);
    std::vector<double> q_ml(size_t(C) * D), k_ml(size_t(C) * D), k_mr(size_t(C) * D);
    std::vector<double> dec_end(D);
    std::vector<double> a_kk(size_t(C) * C), a_qk(size_t(C) * C), t_inv(size_t(C) * C);
    std::vector<double> W(size_t(C) * D), U(size_t(C) * D);
    std::vector<double> h_hi(size_t(D) * D), h_lo(size_t(D) * D);
    std::vector<double> wh(size_t(C) * D), wh_lo(size_t(C) * D);
    std::vector<double> oi_tr(size_t(C) * D), oi_tr_lo(size_t(C) * D);
    std::vector<double> d_hi(size_t(C) * D), d_lo(size_t(C) * D);
    std::vector<double> o_in(size_t(C) * D), o_in_lo(size_t(C) * D);
    std::vector<double> gt(D);

    for (uint32_t c = 0u; c < nc; ++c) {
        const uint32_t t0 = c * C;
        for (uint32_t i = 0u; i < C; ++i) {
            prepare_kda_token(q + size_t(t0 + i) * D, k + size_t(t0 + i) * D,
                              g + size_t(t0 + i) * D, beta_raw[t0 + i], a_log, dt_bias,
                              D, q_scale, lower_bound,
                              qn.data() + size_t(i) * D, kn.data() + size_t(i) * D,
                              gt.data(), bv[i]);
            for (uint32_t d = 0u; d < D; ++d) {
                gc[size_t(i) * D + d] = ((i > 0u) ? gc[size_t(i - 1u) * D + d] : 0.0) + gt[d];
            }
        }
        for (uint32_t d = 0u; d < D; ++d) {
            const double ge = gc[size_t(C - 1u) * D + d];
            const double gm = gc[size_t(piv) * D + d];
            dec_end[d] = std::exp(ge);
            for (uint32_t i = 0u; i < C; ++i) {
                const size_t idx = size_t(i) * D + d;
                const double gi = gc[idx];
                q_g[idx]   = maybe_bf(qn[idx] * std::exp(gi), rf.round_prep);
                k_bg[idx]  = maybe_bf(bv[i] * kn[idx] * std::exp(gi), rf.round_prep);
                v_b[idx]   = maybe_bf(bv[i] * static_cast<double>(v[size_t(t0 + i) * D + d]), rf.round_prep);
                k_end[idx] = maybe_bf(kn[idx] * std::exp(ge - gi), rf.round_prep);
                if (use_mid_pivot) {
                    const double dl = std::clamp(gi - gm, -40.0, 40.0);
                    const double dr = std::clamp(gm - gi, -40.0, 40.0);
                    q_ml[idx] = maybe_bf(qn[idx] * std::exp(dl), rf.round_prep);
                    k_ml[idx] = maybe_bf(bv[i] * kn[idx] * std::exp(dl), rf.round_prep);
                    k_mr[idx] = maybe_bf(kn[idx] * std::exp(dr), rf.round_prep);
                } else {
                    q_ml[idx] = maybe_bf(qn[idx], rf.round_prep);
                    k_ml[idx] = maybe_bf(kn[idx], rf.round_prep);
                }
            }
        }
        std::fill(a_kk.begin(), a_kk.end(), 0.0);
        std::fill(a_qk.begin(), a_qk.end(), 0.0);
        for (uint32_t i = 0u; i < C; ++i) {
            for (uint32_t j = 0u; j <= i; ++j) {
                double skk = 0.0;
                double sqk = 0.0;
                for (uint32_t d = 0u; d < D; ++d) {
                    const size_t ii = size_t(i) * D + d;
                    const size_t jj = size_t(j) * D + d;
                    if (use_mid_pivot) {
                        if (j < i) skk += k_ml[ii] * k_mr[jj];
                        sqk += q_ml[ii] * k_mr[jj];
                    } else {
                        const double ed = std::exp(gc[ii] - gc[jj]);
                        if (j < i) skk += bv[i] * k_ml[ii] * k_ml[jj] * ed;
                        sqk += q_ml[ii] * k_ml[jj] * ed;
                    }
                }
                if (j < i) a_kk[size_t(i) * C + j] = maybe_bf(skk, rf.round_kk_qk);
                a_qk[size_t(i) * C + j] = maybe_bf(maybe_bf(sqk, rf.round_kk_qk), rf.round_a_tinv);
            }
        }
        std::fill(t_inv.begin(), t_inv.end(), 0.0);
        for (uint32_t i = 0u; i < C; ++i) {
            t_inv[size_t(i) * C + i] = 1.0;
            for (uint32_t j = 0u; j < i; ++j) {
                double acc = 0.0;
                for (uint32_t p = j; p < i; ++p) acc += a_kk[size_t(i) * C + p] * t_inv[size_t(p) * C + j];
                t_inv[size_t(i) * C + j] = maybe_bf(-acc, rf.round_a_tinv);
            }
        }
        for (uint32_t i = 0u; i < C; ++i) {
            for (uint32_t d = 0u; d < D; ++d) {
                double sw = 0.0;
                double su = 0.0;
                for (uint32_t j = 0u; j <= i; ++j) {
                    const double tv = t_inv[size_t(i) * C + j];
                    sw += tv * k_bg[size_t(j) * D + d];
                    su += tv * v_b[size_t(j) * D + d];
                }
                W[size_t(i) * D + d] = maybe_bf(sw, rf.round_w);
                U[size_t(i) * D + d] = maybe_bf(su, rf.round_u);
            }
        }
        for (size_t idx = 0u; idx < size_t(D) * D; ++idx) {
            if (rf.h_hilo) {
                split_bf16_hilo(H[idx], h_hi[idx], h_lo[idx]);
            } else {
                h_hi[idx] = maybe_bf(H[idx], rf.round_h_single);
                h_lo[idx] = 0.0;
            }
        }
        for (uint32_t i = 0u; i < C; ++i) {
            for (uint32_t vi = 0u; vi < D; ++vi) {
                double s_wh = 0.0, s_whl = 0.0, s_oi = 0.0, s_oil = 0.0;
                const size_t hr = size_t(vi) * D;
                const size_t ir = size_t(i) * D;
                for (uint32_t ki = 0u; ki < D; ++ki) {
                    s_wh += W[ir + ki] * h_hi[hr + ki];
                    s_oi += q_g[ir + ki] * h_hi[hr + ki];
                    if (rf.h_hilo) {
                        s_whl += W[ir + ki] * h_lo[hr + ki];
                        s_oil += q_g[ir + ki] * h_lo[hr + ki];
                    }
                }
                wh[ir + vi]       = maybe_bf(s_wh, rf.round_wh_ointer);
                wh_lo[ir + vi]    = rf.h_hilo ? maybe_bf(s_whl, rf.round_wh_ointer) : 0.0;
                oi_tr[ir + vi]    = maybe_bf(s_oi, rf.round_wh_ointer);
                oi_tr_lo[ir + vi] = rf.h_hilo ? maybe_bf(s_oil, rf.round_wh_ointer) : 0.0;
                const double r = U[ir + vi] - wh[ir + vi] - wh_lo[ir + vi];
                if (rf.delta_hilo) {
                    split_bf16_hilo(r, d_hi[ir + vi], d_lo[ir + vi]);
                } else {
                    d_hi[ir + vi] = maybe_bf(r, rf.round_delta_single);
                    d_lo[ir + vi] = 0.0;
                }
            }
        }
        for (uint32_t vi = 0u; vi < D; ++vi) {
            for (uint32_t ki = 0u; ki < D; ++ki) {
                double s_dh = 0.0, s_dhl = 0.0;
                for (uint32_t i = 0u; i < C; ++i) {
                    const size_t ir = size_t(i) * D;
                    s_dh += d_hi[ir + vi] * k_end[ir + ki];
                    if (rf.delta_hilo) s_dhl += d_lo[ir + vi] * k_end[ir + ki];
                }
                const double dh  = maybe_bf(s_dh, rf.round_dh_bf16);
                const double dhl = rf.delta_hilo ? maybe_bf(s_dhl, rf.round_dh_bf16) : 0.0;
                const size_t idx = size_t(vi) * D + ki;
                const double nxt = H[idx] * dec_end[ki] + dh + dhl;
                H[idx] = rf.round_state_f32 ? static_cast<double>(static_cast<float>(nxt)) : nxt;
            }
        }
        for (uint32_t i = 0u; i < C; ++i) {
            for (uint32_t vi = 0u; vi < D; ++vi) {
                double s_in = 0.0, s_inl = 0.0;
                for (uint32_t j = 0u; j <= i; ++j) {
                    const double aq = a_qk[size_t(i) * C + j];
                    s_in += aq * d_hi[size_t(j) * D + vi];
                    if (rf.delta_hilo) s_inl += aq * d_lo[size_t(j) * D + vi];
                }
                const size_t ir = size_t(i) * D + vi;
                o_in[ir]    = maybe_bf(s_in, rf.round_ointra);
                o_in_lo[ir] = rf.delta_hilo ? maybe_bf(s_inl, rf.round_ointra) : 0.0;
                const double ov = oi_tr[ir] + o_in[ir] + oi_tr_lo[ir] + o_in_lo[ir];
                out[size_t(t0 + i) * D + vi] = static_cast<float>(maybe_bf(ov, rf.round_out_bf16));
            }
        }
    }
    ssm_out.resize(size_t(D) * D);
    for (size_t i = 0u; i < size_t(D) * D; ++i) ssm_out[i] = static_cast<float>(H[i]);
    return true;
}

} // namespace banz_wy_ref
