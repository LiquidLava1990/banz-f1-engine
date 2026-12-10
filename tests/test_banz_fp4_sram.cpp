// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CPU Unit Tests for Item #15 (FP4/MXFP4 SRAM Weight Unpack Path).

#include "banz_fp4_weight_path.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
        return false;
    }
    return true;
}

void test_e2m1_table_and_rounding() {
    std::printf("[TEST 1] Exact 16-entry OCP E2M1 table, RNE midpoints, subnormals & clamping...\n");
    const float expected[16] = {
        +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    for (uint8_t c = 0u; c < 16u; ++c) {
        const float v = banz_fp4::decode_e2m1_nibble(c);
        check(v == expected[c], "E2M1 table value mismatch");
        if (c != 8u) { // +0.0 canonicalized
            const uint8_t q = banz_fp4::quantize_e2m1_nibble(v);
            check(q == c, "exact E2M1 value must round-trip to identical nibble");
        }
    }
    // Exact IEEE round-to-nearest-even midpoint checks.
    check(banz_fp4::quantize_e2m1_nibble(+0.25f) == 0u,  "+0.25 -> 0.0 (even)");
    check(banz_fp4::quantize_e2m1_nibble(+0.26f) == 1u,  "+0.26 -> 0.5");
    check(banz_fp4::quantize_e2m1_nibble(+0.74f) == 1u,  "+0.74 -> 0.5");
    check(banz_fp4::quantize_e2m1_nibble(+0.75f) == 2u,  "+0.75 -> 1.0 (even)");
    check(banz_fp4::quantize_e2m1_nibble(+1.25f) == 2u,  "+1.25 -> 1.0 (even)");
    check(banz_fp4::quantize_e2m1_nibble(+1.75f) == 4u,  "+1.75 -> 2.0 (even)");
    check(banz_fp4::quantize_e2m1_nibble(+2.50f) == 4u,  "+2.50 -> 2.0 (even)");
    check(banz_fp4::quantize_e2m1_nibble(+3.50f) == 6u,  "+3.50 -> 4.0 (even)");
    check(banz_fp4::quantize_e2m1_nibble(+5.00f) == 6u,  "+5.00 -> 4.0 (even)");
    check(banz_fp4::quantize_e2m1_nibble(+5.01f) == 7u,  "+5.01 -> 6.0");
    // Negative symmetry & max clamping & NaN.
    check(banz_fp4::quantize_e2m1_nibble(-0.75f) == 10u, "-0.75 -> -1.0 (even)");
    check(banz_fp4::quantize_e2m1_nibble(+99.0f) == 7u,  "+99.0 clamps to +6.0");
    check(banz_fp4::quantize_e2m1_nibble(-99.0f) == 15u, "-99.0 clamps to -6.0");
    check(banz_fp4::quantize_e2m1_nibble(std::numeric_limits<float>::quiet_NaN()) == 0u,
          "NaN quantizes safely to 0");
    std::printf("  [OK] E2M1 table & RNE tie-breaking verified\n");
}

void test_block32_pack_unpack_and_sram_fp8_exact() {
    std::printf("[TEST 2] Block-32 MXFP4 pack -> unpack & bit-exact fp4_to_fp8_unpack_sram Mode 1...\n");

    // 2a. Exact round-trip across wide exponent range including e=0 (2^-127) and e=254 (2^127)!
    const uint8_t test_exps[] = {0u, 1u, 10u, 120u, 127u, 134u, 250u, 254u};
    for (uint8_t e : test_exps) {
        float src[32];
        const double sc = std::ldexp(1.0, static_cast<int>(e) - 127);
        for (int i = 0; i < 32; ++i) {
            const uint8_t code = static_cast<uint8_t>(i & 15);
            src[i] = static_cast<float>(static_cast<double>(banz_fp4::decode_e2m1_nibble(code)) * sc);
        }
        uint8_t packed[16];
        const uint8_t got_e = banz_fp4::pack_mxfp4_block32(src, packed);
        check(got_e == e, "exact E2M1 * 2^(e-127) block must recover identical UE8M0");
        float dec[32];
        banz_fp4::unpack_mxfp4_block32_f32(packed, got_e, dec);
        for (int i = 0; i < 32; ++i) {
            check(dec[i] == src[i], "exact E2M1 * 2^(e-127) block must unpack with 0 error");
        }
    }

    // 2b. All-zero block -> ue8m0 == 0 (never inflates tile e_max!).
    {
        float zeros[32] = {};
        uint8_t packed[16] = {};
        const uint8_t ez = banz_fp4::pack_mxfp4_block32(zeros, packed);
        check(ez == 0u, "all-zero block must emit ue8m0=0");
        for (int j = 0; j < 16; ++j) check(packed[j] == 0u, "all-zero block must emit 0 nibbles");
    }

    // 2c. Full matrix [K=512, N=16] Gaussian weights: pack -> direct unpack vs SRAM FP8 unpack!
    {
        const uint32_t K = 512u, N = 16u;
        std::mt19937 rng(0xF9458A11u);
        std::normal_distribution<float> nd(0.0f, 0.08f);
        std::vector<float> orig(size_t(K) * N);
        for (float& x : orig) x = nd(rng);
        // Zero out one whole block to confirm zero block doesn't degrade sibling blocks in tile!
        for (uint32_t i = 0u; i < 32u; ++i) orig[i] = 0.0f;

        std::vector<uint8_t> packed_w, scales;
        check(banz_fp4::pack_mxfp4_matrix_kn(orig.data(), K, N, packed_w, scales),
              "pack_mxfp4_matrix_kn succeeded");

        std::vector<uint8_t> sram_fp8(size_t(K) * N);
        std::vector<float>   super_sc(size_t(K / 256u) * N);
        check(banz_fp4::unpack_mxfp4_to_fp8_sram_ref(
                  packed_w.data(), scales.data(), K, N, sram_fp8.data(), super_sc.data()),
              "unpack_mxfp4_to_fp8_sram_ref succeeded");

        double dot = 0.0, norm_o = 0.0, norm_d = 0.0, max_sram_diff = 0.0;
        for (uint32_t col = 0u; col < N; ++col) {
            for (uint32_t b = 0u; b < K / 32u; ++b) {
                float direct[32];
                const uint8_t eb = scales[size_t(col) * (K / 32u) + b];
                banz_fp4::unpack_mxfp4_block32_f32(
                    packed_w.data() + size_t(col) * (K / 2u) + b * 16u, eb, direct);
                const float ss = super_sc[size_t(col) * (K / 256u) + (b / 8u)];
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const uint32_t idx = col * K + b * 32u + i;
                    const float sram_val = banz_fp4::fp8_143_to_f32(sram_fp8[idx]) * ss;
                    const double diff = std::fabs(static_cast<double>(sram_val) - static_cast<double>(direct[i]));
                    if (diff > max_sram_diff) max_sram_diff = diff;
                    dot    += static_cast<double>(orig[idx]) * static_cast<double>(sram_val);
                    norm_o += static_cast<double>(orig[idx]) * static_cast<double>(orig[idx]);
                    norm_d += static_cast<double>(sram_val) * static_cast<double>(sram_val);
                }
            }
        }
        const double cos_sim = dot / std::sqrt(norm_o * norm_d);
        std::printf("  [METRIC] MXFP4 Gaussian [512x16]: cos_sim=%.6f, max|sram_fp8*ss - direct|=%.3e\n",
                    cos_sim, max_sram_diff);
        check(max_sram_diff == 0.0, "SRAM fp8_143 * super_scale must be 0-ULP exact vs direct MXFP4");
        check(cos_sim > 0.985, "MXFP4 Gaussian cosine similarity must exceed 0.985");
    }

    // 2d. Edge cases: UE8M0 == 0 (2^-127) zero-FTZ loss, wide spread RHNE subnormals, UE8M0 == 255 NaN!
    {
        // Case 1: e == 0 (2^-127) -> e_ss == 1 (2^-126), shift == -1, 0.5 * 2^-127 == 0.25 * 2^-126 exact!
        const uint8_t fp8_half = banz_fp4::mxfp4_nibble_to_fp8_143_exact(1u, 0u, 1u);
        check(fp8_half == 0x28u, "e=0, u=1(0.5) -> fp8_143 0x28 (0.25) with 0 FTZ loss");
        check(banz_fp4::fp8_143_to_f32(fp8_half) == 0.25f, "0x28 decodes to 0.25f");

        // Case 2: RHNE subnormal boundary checks (e_raw = 0, -1, -2, -3, -4).
        // mag=3 (1.5 -> base_exp=7, m3=4):
        //   e_raw =  0 (shift=-7) -> 4 + 2 = 6 (6 * 2^-9 = 1.5 * 2^-7)
        //   e_raw = -1 (shift=-8) -> 2 + 1 = 3 (3 * 2^-9 = 1.5 * 2^-8)
        //   e_raw = -2 (shift=-9) -> 1 + 1 = 2 (1.5 * 2^-9 ties-to-even -> 2 * 2^-9)
        //   e_raw = -3 (shift=-10)-> 1 (0.75 * 2^-9 -> 1 * 2^-9)
        //   e_raw = -4 (shift=-11)-> 0 (underflow)
        check(banz_fp4::mxfp4_nibble_to_fp8_143_exact(3u, 100u, 107u) == 0x06u, "e_raw=0  m3=4 -> 0x06");
        check(banz_fp4::mxfp4_nibble_to_fp8_143_exact(3u, 100u, 108u) == 0x03u, "e_raw=-1 m3=4 -> 0x03");
        check(banz_fp4::mxfp4_nibble_to_fp8_143_exact(3u, 100u, 109u) == 0x02u, "e_raw=-2 m3=4 -> 0x02 (RNE)");
        check(banz_fp4::mxfp4_nibble_to_fp8_143_exact(3u, 100u, 110u) == 0x01u, "e_raw=-3 m3=4 -> 0x01");
        check(banz_fp4::mxfp4_nibble_to_fp8_143_exact(2u, 100u, 110u) == 0x00u, "e_raw=-3 m3=0 -> 0x00 (RNE)");
        check(banz_fp4::mxfp4_nibble_to_fp8_143_exact(3u, 100u, 111u) == 0x00u, "e_raw=-4 -> 0x00");

        // Case 3: UE8M0 == 255 -> NaN (0x7F) and all-255 tile -> NaN super_scale.
        check(banz_fp4::mxfp4_nibble_to_fp8_143_exact(5u, 255u, 127u) == 0x7Fu, "eb=255 -> fp8 NaN 0x7F");
        std::vector<uint8_t> pw(128u, 0x55u);
        std::vector<uint8_t> sc(8u, 255u);
        std::vector<uint8_t> out_fp8(256u, 0u);
        float out_ss = 0.0f;
        check(banz_fp4::unpack_mxfp4_to_fp8_sram_ref(pw.data(), sc.data(), 256u, 1u, out_fp8.data(), &out_ss),
              "all-NaN tile unpack runs cleanly");
        check(std::isnan(out_ss), "all-255 tile must produce NaN super_scale");
        for (uint8_t c : out_fp8) check(c == 0x7Fu, "all-255 tile must produce 0x7F fp8 NaNs");
    }
    std::printf("  [OK] Block-32 MXFP4 & SRAM FP8 exactness + edge cases verified\n");
}

void test_hbm_layout_and_descriptors() {
    std::printf("[TEST 3] HBM/SRAM layout math & fp4_to_fp8_unpack_sram descriptor validation...\n");
    const auto lay = banz_fp4::compute_fp4_weight_layout(4096u, 14336u, banz_fp4::kModeOcpMxfp4);
    check(lay.num_tiles_k == 16u, "4096/256 == 16 tiles");
    check(std::fabs(lay.effective_bits_per_weight - 4.25) < 1e-9, "MXFP4 must be exactly 4.25 bits/weight");
    check(lay.compression_vs_fp8 > 1.88 && lay.compression_vs_fp8 < 1.92,
          "MXFP4 compression vs FP8 block-128 must be ~1.88x");
    check(lay.compression_vs_bf16 > 3.75 && lay.compression_vs_bf16 < 3.78,
          "MXFP4 compression vs BF16 must be ~3.76x");
    check(lay.max_cols_per_sram_slab > 4000u, "48 MiB SRAM double-buffer must fit >4000 columns at K=4096");
    std::printf("  [LAYOUT] [4096x14336] MXFP4: %.2f MiB HBM vs %.2f MiB FP8 (%.2fx smaller, %.2f bpw, SRAM slab=%u cols)\n",
                static_cast<double>(lay.hbm_total_bytes) / (1024.0 * 1024.0),
                static_cast<double>(lay.fp8_block128_hbm_bytes) / (1024.0 * 1024.0),
                lay.compression_vs_fp8, lay.effective_bits_per_weight, lay.max_cols_per_sram_slab);

    // Valid descriptors for all 3 modes (0=INT4 G256, 1=OCP MXFP4, 2=INT4 G128).
    std::string err;
    for (uint32_t mode = 0u; mode <= 2u; ++mode) {
        ge::TpcLaunchParams lp{};
        check(banz_fp4::make_fp4_to_fp8_unpack_sram_params(
                  0x10000ULL, 0xF4ULL, 0x20000ULL, 0x30000ULL, 0x40000ULL, 0x50000ULL,
                  4096u, 1536u, mode, lp, &err),
              "make_fp4_to_fp8_unpack_sram_params valid mode");
        check(banz_fp4::validate_fp4_to_fp8_unpack_sram_params(lp, &err),
              "validate_fp4_to_fp8_unpack_sram_params valid mode");
    }

    // Negative fail-closed tests.
    ge::TpcLaunchParams good{};
    check(banz_fp4::make_fp4_to_fp8_unpack_sram_params(
              0x10000ULL, 0xF4ULL, 0x20000ULL, 0x30000ULL, 0x40000ULL, 0x50000ULL,
              4096u, 1536u, banz_fp4::kModeOcpMxfp4, good, &err),
          "build baseline MXFP4 descriptor");

    ge::TpcLaunchParams tmp{};
    check(!banz_fp4::make_fp4_to_fp8_unpack_sram_params(
              0x10000ULL, 0xF4ULL, 0x20000ULL, 0x30000ULL, 0x40000ULL, 0x50000ULL,
              300u, 1536u, banz_fp4::kModeOcpMxfp4, tmp, &err),
          "reject K not multiple of 256");

    auto bad = good; bad.tensors[0].tensor_config |= (1u << 25); // bypass_l0=true forbidden!
    check(!banz_fp4::validate_fp4_to_fp8_unpack_sram_params(bad, &err),
          "reject bypass_l0=true on in_packed_w");
    bad = good; bad.small_vlm = true;
    check(!banz_fp4::validate_fp4_to_fp8_unpack_sram_params(bad, &err), "reject small_vlm=true");
    bad = good; bad.srfs[2] = 3u;
    check(!banz_fp4::validate_fp4_to_fp8_unpack_sram_params(bad, &err), "reject mode=3");
    bad = good; bad.tensors[1].tensor_config = (bad.tensors[1].tensor_config & ~0xFu) | ge::kTpcDtFp32;
    check(!banz_fp4::validate_fp4_to_fp8_unpack_sram_params(bad, &err), "reject FP32 scales in mode 1");
    bad = good; bad.tensors[2].dim_0_size = 2048u;
    check(!banz_fp4::validate_fp4_to_fp8_unpack_sram_params(bad, &err), "reject undersized out_sram_fp8");
    bad = good; bad.rd_rate_limit_rst_token = 0u;
    check(!banz_fp4::validate_fp4_to_fp8_unpack_sram_params(bad, &err), "reject zero rate limit");
    std::printf("  [OK] Layout math & fail-closed TPC descriptor validation verified\n");
}

} // namespace

int main() {
    std::printf("=== BANZ F1 TEST: Item #15 FP4/MXFP4 SRAM Weight Unpack Path ===\n");
    test_e2m1_table_and_rounding();
    test_block32_pack_unpack_and_sram_fp8_exact();
    test_hbm_layout_and_descriptors();
    if (g_failures == 0) {
        std::printf("=== ALL TEST_BANZ_FP4_SRAM PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== TEST_BANZ_FP4_SRAM FAILED (%d failures) ===\n", g_failures);
    return 1;
}
