// SPDX-License-Identifier: Apache-2.0
// Strict CPU numerical parity, edge-case, ELF hygiene, and wiring test for the 5-VPU-op linear
// MXFP4 -> FP8_143 SRAM unpacker (`BANZ_DSV41_A2_SRAM_UNPACK=1`).

#include "banz/tpc_elf.hpp"
#include "banz/dsv41_tile_records.hpp"
#include "banz_dsv41_fp8_mme.hpp"
#include "banz_dsv41_direct_decode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

static int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_fails;                                                                             \
        }                                                                                          \
    } while (0)

// Gaudi 2 IEEE-style FP8_143 (bias=7, max_normal=0x77=240.0, exp=15 -> Inf/NaN, canonical NaN=0x7F).
static float fp8_143_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7u) & 1u;
    const uint32_t e = (b >> 3u) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u) {
        if (m == 0u) return s ? -INFINITY : INFINITY;
        return NAN;
    }
    float val = 0.0f;
    if (e == 0u) {
        val = std::ldexp(static_cast<float>(m), -9); // m * 2^-9
    } else {
        val = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
    }
    return s ? -val : val;
}

// Gaudi 2 `convert.f32 target_type=f8_143 rhne clip_fp`.
static uint8_t f32_to_fp8_143_clip_fp(float x) {
    if (std::isnan(x)) return 0x7Fu;
    const uint32_t bits = [&]() {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        return u;
    }();
    const uint8_t sgn = static_cast<uint8_t>((bits >> 24u) & 0x80u);
    const float ax = std::fabs(x);
    if (ax >= 240.0f) return static_cast<uint8_t>(sgn | 0x77u);
    if (ax == 0.0f) return sgn;

    // Subnormal range: < 2^-6 = 0.015625 -> multiples of 2^-9
    if (ax < std::ldexp(1.0f, -6)) {
        const float scaled = std::ldexp(ax, 9);
        const float r = std::nearbyint(scaled); // RHNE (default FE_TONEAREST)
        const uint32_t ri = static_cast<uint32_t>(r);
        if (ri >= 8u) return static_cast<uint8_t>(sgn | 0x08u); // rounds up to smallest normal
        return static_cast<uint8_t>(sgn | static_cast<uint8_t>(ri));
    }

    int exp = 0;
    const float frac = std::frexp(ax, &exp); // ax = frac * 2^exp, frac in [0.5, 1.0)
    const int e_unbiased = exp - 1;
    const float m_scaled = (frac * 2.0f - 1.0f) * 8.0f;
    uint32_t m = static_cast<uint32_t>(std::nearbyint(m_scaled));
    int e_biased = e_unbiased + 7;
    if (m == 8u) {
        m = 0u;
        ++e_biased;
    }
    if (e_biased >= 15 || (e_biased == 14 && m > 7u)) {
        return static_cast<uint8_t>(sgn | 0x77u);
    }
    return static_cast<uint8_t>(sgn | (static_cast<uint8_t>(e_biased) << 3u) | static_cast<uint8_t>(m));
}

// Baseline `deq_ep4_batched_f8.c` / `unpack_sram_f8_pc.c` bit-exact reference.
static uint8_t baseline_deq_elem(uint8_t nibble, uint8_t cc, uint8_t bs) {
    static constexpr uint8_t kTopMag[8] = {0x00, 0x60, 0x68, 0x6C, 0x70, 0x74, 0x78, 0x7C};
    const uint8_t diff = (cc >= bs) ? static_cast<uint8_t>(cc - bs) : 0u;
    const uint8_t d_clamp = std::min<uint8_t>(diff, 16u);
    const uint8_t sh = (bs == 255u) ? 0xFFu : static_cast<uint8_t>(d_clamp << 3u);
    if (sh == 0xFFu) return 0x7Fu;
    const uint8_t mt = kTopMag[nibble & 7u];
    const uint8_t ms = (mt >= sh) ? static_cast<uint8_t>(mt - sh) : 0u;
    const uint8_t ok = std::min<uint8_t>(ms, 0x77u);
    const uint8_t sg = (nibble & 8u) ? 0x80u : 0x00u;
    return static_cast<uint8_t>(ok | sg);
}

// New 5-VPU-op hardware pipeline reference (`f8u_make_pot_scales` + `mul.f8_143 acc_fp32` + `convert clip_fp`).
static uint8_t fast5_pot_scale(uint8_t cc, uint8_t bs) {
    if (bs == 255u) return 0x7Fu;
    const uint8_t diff = (cc >= bs) ? static_cast<uint8_t>(cc - bs) : 0u;
    if (diff < 13u) return static_cast<uint8_t>((13u - diff) << 3u);
    if (diff == 13u) return 0x04u;
    if (diff == 14u) return 0x02u;
    if (diff == 15u) return 0x01u;
    return 0x00u;
}

static uint8_t fast5_deq_elem(uint8_t nibble, uint8_t cc, uint8_t bs) {
    static constexpr uint8_t kSignedE2M1[16] = {
        0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
        0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC,
    };
    const uint8_t w_f8  = kSignedE2M1[nibble & 15u];
    const uint8_t sc_f8 = fast5_pot_scale(cc, bs);
    const float prod = fp8_143_to_f32(w_f8) * fp8_143_to_f32(sc_f8);
    return f32_to_fp8_143_clip_fp(prod);
}

// Exact FP32 ground truth: `E2M1(u) * 2^(bs - 127) / 2^(cc - 133)` rounded to FP8_143 with `clip_fp`.
static uint8_t exact_truth_elem(uint8_t nibble, uint8_t cc, uint8_t bs) {
    static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    if (bs == 255u) return 0x7Fu;
    const float v = (nibble & 8u) ? -kE2M1[nibble & 7u] : kE2M1[nibble & 7u];
    const int d = (cc >= bs) ? (static_cast<int>(cc) - static_cast<int>(bs)) : 0;
    const float scaled = std::ldexp(v, 6 - d);
    return f32_to_fp8_143_clip_fp(scaled);
}

static uint8_t compute_ccode(const uint8_t* scales, size_t n_blocks) {
    uint8_t emax = 0u;
    for (size_t i = 0; i < n_blocks; ++i) {
        if (scales[i] != 255u && scales[i] > emax) emax = scales[i];
    }
    const uint32_t cc = std::max<uint32_t>(7u, std::min<uint32_t>(254u, static_cast<uint32_t>(emax) + 1u));
    return static_cast<uint8_t>(cc);
}

static void swizzle_row_linear_to_swz0x100(const uint8_t* lin, uint8_t* swz, uint32_t K) {
    const uint32_t full_tiles = K / 256u;
    for (uint32_t t = 0; t < full_tiles; ++t) {
        const uint8_t* s = lin + t * 128u;
        uint8_t* d = swz + t * 128u;
        uint8_t u[256];
        for (uint32_t m = 0; m < 128u; ++m) {
            u[2u * m]      = s[m] & 0x0Fu;
            u[2u * m + 1u] = (s[m] >> 4u) & 0x0Fu;
        }
        for (uint32_t k = 0; k < 128u; ++k) {
            d[k] = static_cast<uint8_t>(u[k] | (u[k + 128u] << 4u));
        }
    }
    const uint32_t tail_bytes = (K % 256u) / 2u;
    if (tail_bytes > 0u) {
        std::memcpy(swz + full_tiles * 128u, lin + full_tiles * 128u, tail_bytes);
    }
}

static void test_exhaustive_element_parity() {
    uint32_t max_ulp_normal = 0u;
    uint32_t max_ulp_nan = 0u;
    uint32_t max_ulp_underflow = 0u;
    uint32_t max_ulp_subnormal_vs_truth = 0u;
    double max_rel_subnormal_vs_baseline = 0.0;

    for (uint32_t cc = 7u; cc <= 254u; ++cc) {
        // Test all critical distances d = 0..20, bs=0, bs=254, bs=255
        std::vector<uint8_t> bs_list = {0u, 254u, 255u};
        for (int d = 0; d <= 20; ++d) {
            const int b = static_cast<int>(cc) - d;
            if (b >= 0 && b <= 254) bs_list.push_back(static_cast<uint8_t>(b));
        }
        for (uint8_t bs : bs_list) {
            for (uint8_t nib = 0u; nib < 16u; ++nib) {
                const uint8_t b_out = baseline_deq_elem(nib, static_cast<uint8_t>(cc), bs);
                const uint8_t f_out = fast5_deq_elem(nib, static_cast<uint8_t>(cc), bs);
                const uint8_t t_out = exact_truth_elem(nib, static_cast<uint8_t>(cc), bs);
                const uint32_t ulp_bf = (b_out > f_out) ? (b_out - f_out) : (f_out - b_out);
                const uint32_t ulp_ft = (f_out > t_out) ? (f_out - t_out) : (t_out - f_out);

                if (bs == 255u) {
                    max_ulp_nan = std::max(max_ulp_nan, ulp_bf);
                    CHECK(f_out == 0x7Fu, "bs==255 must produce 0x7F NaN");
                } else {
                    const int d = (cc >= bs) ? (static_cast<int>(cc) - static_cast<int>(bs)) : 0;
                    if (d <= 11) {
                        max_ulp_normal = std::max(max_ulp_normal, ulp_bf);
                        CHECK(f_out == b_out && f_out == t_out, "normal d<=11 must be 0-ULP bit-exact");
                    } else if (d <= 15) {
                        max_ulp_subnormal_vs_truth = std::max(max_ulp_subnormal_vs_truth, ulp_ft);
                        CHECK(f_out == t_out, "subnormal d in [12..15] must be 0-ULP vs exact IEEE FP8_143");
                        const double rel = std::fabs(static_cast<double>(fp8_143_to_f32(f_out)) -
                                                     static_cast<double>(fp8_143_to_f32(b_out))) / 192.0;
                        max_rel_subnormal_vs_baseline = std::max(max_rel_subnormal_vs_baseline, rel);
                    } else {
                        max_ulp_underflow = std::max(max_ulp_underflow, ulp_bf);
                        CHECK(f_out == b_out, "underflow d>=16 must be 0-ULP bit-exact");
                    }
                }
            }
        }
    }

    CHECK(max_ulp_normal == 0u, "max_ulp_normal == 0");
    CHECK(max_ulp_nan == 0u, "max_ulp_nan == 0");
    CHECK(max_ulp_underflow == 0u, "max_ulp_underflow == 0");
    CHECK(max_ulp_subnormal_vs_truth == 0u, "max_ulp_subnormal_vs_truth == 0");
    CHECK(max_rel_subnormal_vs_baseline < 1e-4, "subnormal delta vs legacy sat_sub < 1e-4");
    std::printf("PASS exhaustive_element_parity: max_ulp_normal=%u max_ulp_nan=%u max_ulp_underflow=%u "
                "max_ulp_subnormal_vs_ieee=%u max_rel_subnormal_vs_legacy=%.3e\n",
                max_ulp_normal, max_ulp_nan, max_ulp_underflow,
                max_ulp_subnormal_vs_truth, max_rel_subnormal_vs_baseline);
}

static void test_matrix_shape(const char* tag, uint32_t K, uint32_t N, uint32_t M, uint32_t seed) {
    std::mt19937 rng(seed);
    const uint32_t kb = K / 2u;
    const uint32_t ks = K / 32u;
    std::vector<uint8_t> w_lin(size_t(N) * kb);
    std::vector<uint8_t> w_swz(size_t(N) * kb);
    std::vector<uint8_t> sc(size_t(N) * ks);
    std::vector<uint8_t> cc(N);
    std::vector<float> cscale(N);

    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t i = 0; i < kb; ++i) w_lin[size_t(n) * kb + i] = static_cast<uint8_t>(rng() & 0xFFu);
        swizzle_row_linear_to_swz0x100(w_lin.data() + size_t(n) * kb, w_swz.data() + size_t(n) * kb, K);
        // Realistic scale spread around a per-column base + intentional edge columns
        const uint8_t base = (n == 0u) ? 254u : static_cast<uint8_t>(115u + (rng() % 20u));
        for (uint32_t b = 0; b < ks; ++b) {
            if (n == 0u && b == 0u) {
                sc[size_t(n) * ks + b] = 254u; // forces cc=254, d=0 clip
            } else if (n == 1u && b == ks - 1u) {
                sc[size_t(n) * ks + b] = 255u; // forces OCP MX NaN -> 0x7F
            } else {
                const uint32_t drop = (rng() % 10u == 0u) ? (12u + (rng() % 6u)) : (rng() % 8u);
                sc[size_t(n) * ks + b] = (base > drop) ? static_cast<uint8_t>(base - drop) : 0u;
            }
        }
        cc[n] = compute_ccode(sc.data() + size_t(n) * ks, ks);
        const uint32_t cs_bits = (static_cast<uint32_t>(cc[n]) - 6u) << 23u;
        std::memcpy(&cscale[n], &cs_bits, sizeof(float));
    }

    // Unpack full matrix via BOTH baseline SWZ-0x100 and new linear 5-op fast unpack
    std::vector<uint8_t> out_base(size_t(N) * K);
    std::vector<uint8_t> out_fast(size_t(N) * K);
    uint64_t normal_mismatches = 0;
    uint64_t nan_mismatches = 0;
    uint64_t total_elems = uint64_t(N) * K;

    for (uint32_t n = 0; n < N; ++n) {
        const uint32_t full_tiles = K / 256u;
        for (uint32_t t = 0; t < full_tiles; ++t) {
            const uint8_t* sl = w_lin.data() + size_t(n) * kb + t * 128u;
            const uint8_t* ss = w_swz.data() + size_t(n) * kb + t * 128u;
            for (uint32_t k_in = 0; k_in < 256u; ++k_in) {
                const uint32_t k = t * 256u + k_in;
                const uint8_t bs = sc[size_t(n) * ks + (k / 32u)];
                const uint8_t nib_lin = (k_in & 1u) ? ((sl[k_in >> 1u] >> 4u) & 0x0Fu) : (sl[k_in >> 1u] & 0x0Fu);
                const uint8_t nib_swz = (k_in < 128u) ? (ss[k_in] & 0x0Fu) : ((ss[k_in - 128u] >> 4u) & 0x0Fu);
                CHECK(nib_lin == nib_swz, "linear vs swz nibble identity");
                const uint8_t fb = baseline_deq_elem(nib_swz, cc[n], bs);
                const uint8_t ff = fast5_deq_elem(nib_lin, cc[n], bs);
                out_base[size_t(n) * K + k] = fb;
                out_fast[size_t(n) * K + k] = ff;
                if (bs == 255u) {
                    if (fb != 0x7Fu || ff != 0x7Fu) ++nan_mismatches;
                } else {
                    const int d = (cc[n] >= bs) ? (static_cast<int>(cc[n]) - static_cast<int>(bs)) : 0;
                    if (d <= 11 || d >= 16) {
                        if (fb != ff) ++normal_mismatches;
                    }
                }
            }
        }
        // Optional tail64 (e.g. K=576) stays linear in both
        for (uint32_t k = full_tiles * 256u; k < K; ++k) {
            const uint32_t k_in = k - full_tiles * 256u;
            const uint8_t* sl = w_lin.data() + size_t(n) * kb + full_tiles * 128u;
            const uint8_t bs = sc[size_t(n) * ks + (k / 32u)];
            const uint8_t nib = (k_in & 1u) ? ((sl[k_in >> 1u] >> 4u) & 0x0Fu) : (sl[k_in >> 1u] & 0x0Fu);
            const uint8_t fb = baseline_deq_elem(nib, cc[n], bs);
            const uint8_t ff = fast5_deq_elem(nib, cc[n], bs);
            out_base[size_t(n) * K + k] = fb;
            out_fast[size_t(n) * K + k] = ff;
            if (bs == 255u) {
                if (fb != 0x7Fu || ff != 0x7Fu) ++nan_mismatches;
            } else {
                const int d = (cc[n] >= bs) ? (static_cast<int>(cc[n]) - static_cast<int>(bs)) : 0;
                if ((d <= 11 || d >= 16) && fb != ff) ++normal_mismatches;
            }
        }
    }

    // GEMM parity on finite columns (n >= 2; n==1 has intentional NaN block)
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> X(size_t(M) * K);
    for (float& v : X) v = dist(rng);

    double max_rel_gemm_vs_base = 0.0;
    double max_rel_gemm_vs_truth = 0.0;
    double max_rel_gemm_base_vs_truth = 0.0;
    for (uint32_t m = 0; m < M; ++m) {
        double x_l2 = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            const double x = static_cast<double>(X[size_t(m) * K + k]);
            x_l2 += x * x;
        }
        x_l2 = std::sqrt(x_l2);
        for (uint32_t n = 2u; n < N; ++n) {
            double acc_b = 0.0, acc_f = 0.0, acc_t = 0.0, w_l2 = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const double x = static_cast<double>(X[size_t(m) * K + k]);
                acc_b += x * static_cast<double>(fp8_143_to_f32(out_base[size_t(n) * K + k]));
                acc_f += x * static_cast<double>(fp8_143_to_f32(out_fast[size_t(n) * K + k]));
                const uint32_t bi = k >> 1u;
                const uint8_t b = w_lin[size_t(n) * kb + bi];
                const uint8_t nib = (k & 1u) ? ((b >> 4u) & 0x0Fu) : (b & 0x0Fu);
                const uint8_t bs = sc[size_t(n) * ks + (k / 32u)];
                const double wt = static_cast<double>(fp8_143_to_f32(exact_truth_elem(nib, cc[n], bs)));
                acc_t += x * wt;
                w_l2 += wt * wt;
            }
            const double norm = std::max(1.0, x_l2 * std::sqrt(w_l2));
            max_rel_gemm_vs_base       = std::max(max_rel_gemm_vs_base, std::fabs(acc_f - acc_b) / norm);
            max_rel_gemm_vs_truth      = std::max(max_rel_gemm_vs_truth, std::fabs(acc_f - acc_t) / norm);
            max_rel_gemm_base_vs_truth = std::max(max_rel_gemm_base_vs_truth, std::fabs(acc_b - acc_t) / norm);
        }
    }

    CHECK(normal_mismatches == 0u, "0 normal weight mismatches");
    CHECK(nan_mismatches == 0u, "0 NaN weight mismatches");
    CHECK(max_rel_gemm_vs_truth < 1e-5, "GEMM vs exact IEEE FP8_143 truth < 1e-5");
    CHECK(max_rel_gemm_vs_truth <= max_rel_gemm_base_vs_truth + 1e-12, "fast5 is strictly more accurate than legacy sat_sub");
    CHECK(max_rel_gemm_vs_base < 1e-5, "GEMM vs legacy sat_sub baseline < 1e-5");
    std::printf("PASS matrix_%s (K=%u N=%u M=%u elems=%llu): normal_ulp=0 nan_ulp=0 "
                "gemm_rel_vs_ieee=%.3e (legacy=%.3e) gemm_rel_vs_legacy=%.3e\n",
                tag, K, N, M, static_cast<unsigned long long>(total_elems),
                max_rel_gemm_vs_truth, max_rel_gemm_base_vs_truth, max_rel_gemm_vs_base);
}

static void test_flags_and_elfs() {
    ::unsetenv("BANZ_DSV41_A2_SRAM_UNPACK");
    ::unsetenv("BANZ_DSV41_DD_EP4_PP_KSRAM");
    CHECK(!banz::dsv41::a2_sram_unpack_on(), "BANZ_DSV41_A2_SRAM_UNPACK defaults OFF");
    CHECK(banz::dsv41::ep4_pingpong_configured_ksram() == banz::dsv41::kEp4PingPongDefaultKSram,
          "ep4_pingpong ksram defaults to 18 when A2_SRAM_UNPACK=0");

    ::setenv("BANZ_DSV41_A2_SRAM_UNPACK", "1", 1);
    CHECK(banz::dsv41::a2_sram_unpack_on(), "BANZ_DSV41_A2_SRAM_UNPACK=1 enables flag");
    CHECK(banz::dsv41::ep4_pingpong_configured_ksram() == banz::dsv41::kEp4PingPongMaxKSram,
          "ep4_pingpong ksram auto-promotes to 36 (overflow-free) when A2_SRAM_UNPACK=1");
    ::setenv("BANZ_DSV41_DD_EP4_PP_KSRAM", "18", 1);
    ::setenv("BANZ_DSV41_DD_EP4_PP_FALLBACK_KSRAM", "24", 1);
    CHECK(banz::dsv41::ep4_pingpong_configured_ksram() == 18u,
          "explicit BANZ_DSV41_DD_EP4_PP_KSRAM=18 still respected");
    CHECK(banz::dsv41::ep4_pingpong_fallback_ksram(18u) == banz::dsv41::kEp4PingPongMaxKSram,
          "fallback auto-promotes to 36 when A2_SRAM_UNPACK=1 even if FALLBACK_KSRAM=24");
    ::unsetenv("BANZ_DSV41_DD_EP4_PP_KSRAM");
    ::unsetenv("BANZ_DSV41_DD_EP4_PP_FALLBACK_KSRAM");
    ::unsetenv("BANZ_DSV41_A2_SRAM_UNPACK");
    ::unsetenv("BANZ_DSV41_FAST5_SWZ");
    ::unsetenv("BANZ_DSV41_FAST5_SWZ_EP4_ONLY");
    CHECK(!banz::dsv41::fast5_swz_on(), "BANZ_DSV41_FAST5_SWZ defaults OFF");
    CHECK(!banz::dsv41::fast5_swz_ep4_only_on(), "BANZ_DSV41_FAST5_SWZ_EP4_ONLY defaults OFF");
    ::setenv("BANZ_DSV41_FAST5_SWZ", "1", 1);
    ::setenv("BANZ_DSV41_FAST5_SWZ_EP4_ONLY", "1", 1);
    CHECK(banz::dsv41::fast5_swz_on(), "BANZ_DSV41_FAST5_SWZ=1 enables flag");
    CHECK(banz::dsv41::fast5_swz_ep4_only_on(), "BANZ_DSV41_FAST5_SWZ_EP4_ONLY=1 enables split toggle");
    ::unsetenv("BANZ_DSV41_FAST5_SWZ");
    ::unsetenv("BANZ_DSV41_FAST5_SWZ_EP4_ONLY");

    // Verify tile_routes preserves SWZ-0x100 (mode=256.0) on MTP layers (layer 40..42) while
    // keeping backbone routed experts native linear under BANZ_DSV41_A2_SRAM_UNPACK=1.
    {
        auto make_moe_gemm = [](int32_t layer) {
            banz::dsv41::TiledGemm g{};
            g.op          = "dsv4_moe_up";
            g.layer       = layer;
            g.batch       = 1u;
            g.rows        = 1u;
            g.plan.expand = banz::dsv41::Expand::Fp4K32;
            g.plan.n      = 2304;
            g.plan.k      = 5120;
            banz::dsv41::BTile t{};
            t.row   = 0;
            t.rows  = 2304;
            t.slot  = 0u;
            banz::dsv41::TileLoad ld{};
            ld.piece     = 0u;
            ld.piece_row = 0;
            ld.col       = 0;
            ld.cols      = 5120;
            t.loads.push_back(ld);
            g.plan.tiles.push_back(t);
            return g;
        };
        auto has_swz_mode = [](const banz::act::RouteTable& rt, const std::string& op_name) {
            for (const auto& op : rt.ops) {
                if (op.op != op_name) continue;
                for (const auto& f : op.facts) {
                    if (f.name == "mode" && f.value == 256.0) return true;
                }
            }
            return false;
        };

        const banz::act::RouteTable& base = banz::act::dsv41_routes();
        std::string err;
        ::setenv("BANZ_DSV41_SWZ_WEIGHTS", "1", 1);
        ::setenv("BANZ_DSV41_A2_SRAM_UNPACK", "1", 1);

        banz::act::RouteTable rt_bb{};
        const std::vector<banz::dsv41::TiledGemm> bb_gemms{make_moe_gemm(2)};
        CHECK(banz::dsv41::tile_routes(base, bb_gemms, rt_bb, &err, /*is_mtp_graph=*/false),
              "tile_routes(backbone) succeeds");
        CHECK(!has_swz_mode(rt_bb, "dsv4_moe_up/x0.0"),
              "backbone routed MoE omits mode=256.0 under BANZ_DSV41_A2_SRAM_UNPACK=1");

        banz::act::RouteTable rt_mtp{};
        const std::vector<banz::dsv41::TiledGemm> mtp_gemms{make_moe_gemm(40)};
        CHECK(banz::dsv41::tile_routes(base, mtp_gemms, rt_mtp, &err, /*is_mtp_graph=*/true),
              "tile_routes(mtp layer 40) succeeds");
        CHECK(has_swz_mode(rt_mtp, "dsv4_moe_up/x0.0"),
              "MTP layer 40 routed MoE emits mode=256.0 (swz=1 fp8=1 for mtp_vmoe) under A2_SRAM_UNPACK=1");

        ::unsetenv("BANZ_DSV41_A2_SRAM_UNPACK");
        banz::act::RouteTable rt_bb_swz{};
        CHECK(banz::dsv41::tile_routes(base, bb_gemms, rt_bb_swz, &err, /*is_mtp_graph=*/false),
              "tile_routes(backbone, SWZ) succeeds");
        CHECK(has_swz_mode(rt_bb_swz, "dsv4_moe_up/x0.0"),
              "backbone routed MoE emits mode=256.0 when A2_SRAM_UNPACK=0");
        ::unsetenv("BANZ_DSV41_SWZ_WEIGHTS");
        std::printf("PASS tile_routes_mtp_swz: bb(a2=1)=linear mtp_L40(a2=1)=SWZ-0x100 bb(a2=0)=SWZ-0x100\n");
    }

    const char* elf_dir = std::getenv("BANZ_A2_UNPACK_ELF_DIR");
    if (elf_dir != nullptr && elf_dir[0] != '\0') {
        const std::array<const char*, 5> elfs = {
            "banz_dsv4_mxfp4_deq_ep4_fast_f8.o",
            "banz_dsv4_mxfp4_unpack_sram_f8_fast.o",
            "banz_dsv4_mxfp4_deq_ep4_fast_swz_f8.o",
            "banz_dsv4_mxfp4_unpack_sram_f8_fast_swz.o",
            "banz_dsv4_compact_b8_moe_f8.o",
        };
        for (const char* fn : elfs) {
            const std::string path = std::string(elf_dir) + "/" + fn;
            const auto img = ::ge::load_tpc_elf_text(path, fn, /*reject_rodata=*/true);
            CHECK(img.has_value(), ("load_tpc_elf_text failed for " + path).c_str());
            if (img.has_value()) {
                CHECK(img->raw_size > 0u && img->raw_size < 65536u, ".text < 64 KiB");
                CHECK(img->rodata_size == 0u && !img->has_unsupported_rodata, "0 B .rodata");
                CHECK(img->special_function_used == 0u && !img->small_vlm, "0 SFU LUTs (meta[4]==0x00)");
                std::printf("PASS elf_load %s: text=%uB (%.2fKiB) rodata=%uB meta[4]=0x%02x\n",
                            fn, img->raw_size, double(img->raw_size) / 1024.0,
                            img->rodata_size, static_cast<unsigned>(img->special_function_used));
            }
        }
    }
}

} // namespace

int main() {
    test_exhaustive_element_parity();
    test_matrix_shape("W13_K5120", 5120u, 64u, 6u, 0x1337u);
    test_matrix_shape("W2_K2304",  2304u, 64u, 8u, 0xBEEFu);
    test_matrix_shape("TP4_K576_tail64", 576u, 32u, 4u, 0xCAFEu);
    test_flags_and_elfs();
    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d checks failed\n", g_fails);
        return 1;
    }
    std::printf("ALL A2_SRAM_UNPACK PARITY + ELF + WIRING TESTS PASSED!\n");
    return 0;
}
