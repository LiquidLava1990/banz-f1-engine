// SPDX-License-Identifier: Apache-2.0
// Unit & statistical accuracy verification suite for `PolarQjlKvCodec`.

#include "banz/polar_qjl_kv.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_tests_passed = 0;
int g_tests_failed = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_tests_failed;                                                                      \
            return;                                                                                \
        }                                                                                          \
    } while (0)

double dot_fp64(const float* a, const float* b, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return acc;
}

double cosine_fp64(const float* a, const float* b, size_t n) {
    const double na = std::sqrt(dot_fp64(a, a, n));
    const double nb = std::sqrt(dot_fp64(b, b, n));
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0;
    }
    return dot_fp64(a, b, n) / (na * nb);
}

double cosine_vec_fp64(const std::vector<double>& a, const std::vector<double>& b) {
    double ab = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    return (aa > 0.0 && bb > 0.0) ? (ab / std::sqrt(aa * bb)) : 0.0;
}

double rms_fp64(const std::vector<double>& a) {
    double ss = 0.0;
    for (double v : a) {
        ss += v * v;
    }
    return a.empty() ? 0.0 : std::sqrt(ss / static_cast<double>(a.size()));
}

void test_bit_budgets_and_compression() {
    using namespace banz;
    const auto b_p3 = compute_polar_qjl_bit_budget(128u, PolarQjlMode::Pure3Bit);
    CHECK(b_p3.code_bytes == 48u, "Pure3Bit code_bytes == 48");
    CHECK(b_p3.qjl_sign_bytes == 0u, "Pure3Bit qjl_sign_bytes == 0");
    CHECK(b_p3.norm_bytes == 2u, "Pure3Bit norm_bytes == 2");
    CHECK(b_p3.total_bytes == 50u, "Pure3Bit total_bytes == 50");
    CHECK(b_p3.within_4bit_kv_policy, "Pure3Bit within <= 4-bit policy");
    CHECK(std::fabs(b_p3.bits_per_elem - 3.125) < 1e-12, "Pure3Bit 3.125 b/elem");
    CHECK(std::fabs(b_p3.compression_vs_bf16 - 5.12) < 1e-12, "Pure3Bit 5.12x vs BF16");

    const auto b_3q = compute_polar_qjl_bit_budget(128u, PolarQjlMode::Bit3PlusQjl1);
    CHECK(b_3q.code_bytes == 48u, "Bit3PlusQjl1 code_bytes == 48");
    CHECK(b_3q.qjl_sign_bytes == 16u, "Bit3PlusQjl1 qjl_sign_bytes == 16");
    CHECK(b_3q.norm_bytes == 4u, "Bit3PlusQjl1 norm_bytes == 4");
    CHECK(b_3q.total_bytes == 68u, "Bit3PlusQjl1 total_bytes == 68");
    CHECK(!b_3q.within_4bit_kv_policy, "Bit3PlusQjl1 exceeds <= 4-bit policy at d=128");
    CHECK(std::fabs(b_3q.bits_per_elem - 4.25) < 1e-12, "Bit3PlusQjl1 4.25 b/elem");

    const auto b_3q_256 = compute_polar_qjl_bit_budget(256u, PolarQjlMode::Bit3PlusQjl1);
    CHECK(b_3q_256.total_bytes == 132u, "Bit3PlusQjl1 total_bytes == 132 at d=256");
    CHECK(!b_3q_256.within_4bit_kv_policy, "Bit3PlusQjl1 exceeds <= 4-bit policy at d=256");

    const auto b_2q = compute_polar_qjl_bit_budget(128u, PolarQjlMode::Bit2PlusQjl1);
    CHECK(b_2q.code_bytes == 32u, "Bit2PlusQjl1 code_bytes == 32");
    CHECK(b_2q.qjl_sign_bytes == 16u, "Bit2PlusQjl1 qjl_sign_bytes == 16");
    CHECK(b_2q.norm_bytes == 4u, "Bit2PlusQjl1 norm_bytes == 4");
    CHECK(b_2q.total_bytes == 52u, "Bit2PlusQjl1 total_bytes == 52");
    CHECK(b_2q.within_4bit_kv_policy, "Bit2PlusQjl1 within <= 4-bit policy");
    CHECK(std::fabs(b_2q.bits_per_elem - 3.25) < 1e-12, "Bit2PlusQjl1 3.25 b/elem");

    const auto b_p2 = compute_polar_qjl_bit_budget(128u, PolarQjlMode::Pure2Bit);
    CHECK(b_p2.total_bytes == 34u, "Pure2Bit total_bytes == 34");
    CHECK(b_p2.within_4bit_kv_policy, "Pure2Bit within <= 4-bit policy");
    CHECK(std::fabs(b_p2.bits_per_elem - 2.125) < 1e-12, "Pure2Bit 2.125 b/elem");

    // Non-power-of-2 and too-small dims are rejected cleanly.
    CHECK(compute_polar_qjl_bit_budget(96u, PolarQjlMode::Pure3Bit).total_bytes == 0u,
          "non-pow2 dim rejected");
    CHECK(compute_polar_qjl_bit_budget(4u, PolarQjlMode::Pure3Bit).total_bytes == 0u,
          "dim < 8 rejected");

    std::printf(
        "  [budget d=128] Pure3Bit=%zuB (%.3fb/e, %.2fx) | 3+QJL=%zuB (%.2fb/e, %.2fx, GATED) | "
        "2+QJL=%zuB (%.2fb/e, %.2fx) | Pure2Bit=%zuB (%.3fb/e, %.2fx)\n",
        b_p3.total_bytes, b_p3.bits_per_elem, b_p3.compression_vs_bf16,
        b_3q.total_bytes, b_3q.bits_per_elem, b_3q.compression_vs_bf16,
        b_2q.total_bytes, b_2q.bits_per_elem, b_2q.compression_vs_bf16,
        b_p2.total_bytes, b_p2.bits_per_elem, b_p2.compression_vs_bf16);
    ++g_tests_passed;
}

void test_4bit_kv_policy_enforcement_p0_3() {
    using namespace banz;

    // Default config must have `enforce_4bit_policy == true` and use a compliant mode.
    PolarQjlConfig def{};
    CHECK(def.enforce_4bit_policy, "enforce_4bit_policy defaults ON");
    CHECK(!def.allow_scale_saturation, "allow_scale_saturation defaults OFF (fail-closed)");
    PolarQjlKvCodec def_codec(128u, def);
    CHECK(def_codec.valid(), "default codec valid at d=128");
    CHECK(def_codec.bit_budget().total_bytes * 8u <= 128u * 4u,
          "default codec respects bytes * 8 <= dim * 4");

    // Bit3PlusQjl1 MUST be rejected across EVERY supported dimension by default.
    for (uint32_t d : {8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u}) {
        PolarQjlConfig cfg{};
        cfg.mode = PolarQjlMode::Bit3PlusQjl1;
        PolarQjlKvCodec blocked(d, cfg);
        CHECK(!blocked.valid(), "Bit3PlusQjl1 rejected under default 4-bit policy");
        CHECK(blocked.rejected_by_4bit_policy(), "rejected_by_4bit_policy flag set");

        std::vector<float> dummy(d, 1.0f);
        PolarQjlCode code;
        CHECK(!blocked.encode(dummy.data(), code), "encode fails on policy-rejected codec");

        // Explicit opt-out enables offline diagnostic use.
        cfg.enforce_4bit_policy = false;
        PolarQjlKvCodec diag(d, cfg);
        CHECK(diag.valid(), "Bit3PlusQjl1 allowed with explicit enforce_4bit_policy=false");
        CHECK(!diag.rejected_by_4bit_policy(), "diagnostic opt-out not flagged rejected");
    }

    // Every mode accepted under default policy across all dims satisfies `bytes * 8 <= dim * 4`.
    for (uint32_t d : {8u, 16u, 32u, 64u, 128u, 256u, 512u}) {
        for (PolarQjlMode m : {PolarQjlMode::Pure3Bit, PolarQjlMode::Bit3PlusQjl1,
                               PolarQjlMode::Bit2PlusQjl1, PolarQjlMode::Pure2Bit}) {
            PolarQjlConfig cfg{};
            cfg.mode = m;
            PolarQjlKvCodec codec(d, cfg);
            const auto b = codec.bit_budget();
            if (codec.valid()) {
                CHECK(b.total_bytes * 8u <= static_cast<size_t>(d) * 4u,
                      "default-allowed mode strictly obeys bytes * 8 <= dim * 4");
            } else {
                CHECK(b.total_bytes * 8u > static_cast<size_t>(d) * 4u,
                      "rejected valid-dim mode exceeded 4 bits/elem");
            }
        }
    }

    // Standard head dims (64, 128, 256, 512): Pure3Bit, Bit2PlusQjl1, Pure2Bit ALL enabled!
    for (uint32_t d : {64u, 128u, 256u, 512u}) {
        for (PolarQjlMode m : {PolarQjlMode::Pure3Bit, PolarQjlMode::Bit2PlusQjl1,
                               PolarQjlMode::Pure2Bit}) {
            PolarQjlConfig cfg{};
            cfg.mode = m;
            PolarQjlKvCodec codec(d, cfg);
            CHECK(codec.valid(), "compliant mode enabled by default for d >= 64");
        }
    }
    ++g_tests_passed;
}

void test_fp16_scale_saturation_detection_p1_t3_4() {
    using namespace banz;
    constexpr uint32_t kDim = 128u;
    std::vector<float> huge(kDim, 0.0f);
    huge[0] = 100000.0f; // ||x||_2 = 100,000 > FP16 max 65,504

    // Default fail-closed (`allow_scale_saturation = false`): returns false + reports saturation.
    PolarQjlConfig strict_cfg{};
    strict_cfg.mode = PolarQjlMode::Bit2PlusQjl1;
    PolarQjlKvCodec strict_codec(kDim, strict_cfg);
    PolarQjlCode code;
    PolarQjlEncodeStats stats{};
    CHECK(!strict_codec.encode(huge.data(), code, &stats),
          "huge vector ||x|| > 65504 fails closed by default");
    CHECK(stats.primary_scale_saturated, "stats.primary_scale_saturated reported");
    CHECK(code.primary_scale_saturated, "code.primary_scale_saturated reported");
    CHECK(stats.non_finite_inputs == 0u, "finite huge vector counts 0 non-finite inputs");

    // Also verify extreme vector causes residual saturation when primary clamps at 65504.
    huge[0] = 500000.0f;
    CHECK(!strict_codec.encode(huge.data(), code, &stats), "500k norm fails closed");
    CHECK(stats.primary_scale_saturated && stats.residual_norm_saturated,
          "both primary and residual saturation flagged at ||x|| = 500,000");

    // Explicit opt-in (`allow_scale_saturation = true`): returns true, clamps safely, still reports!
    PolarQjlConfig clamp_cfg = strict_cfg;
    clamp_cfg.allow_scale_saturation = true;
    PolarQjlKvCodec clamp_codec(kDim, clamp_cfg);
    CHECK(clamp_codec.encode(huge.data(), code, &stats),
          "allow_scale_saturation=true permits clamped encode");
    CHECK(stats.primary_scale_saturated && code.primary_scale_saturated,
          "clamped encode still flags saturation");
    CHECK(std::fabs(fp16_to_fp32(code.primary_scale_fp16) - kPolarQjlFp16MaxFinite) < 1e-3f,
          "clamped primary scale equals 65504.0f (not Inf)");

    // Normal vector well inside FP16 range succeeds with zero saturation.
    std::vector<float> normal(kDim, 1.0f); // ||x||_2 = sqrt(128) = 11.31
    CHECK(strict_codec.encode(normal.data(), code, &stats), "normal vector encodes cleanly");
    CHECK(!stats.primary_scale_saturated && !stats.residual_norm_saturated,
          "normal vector reports zero saturation");
    ++g_tests_passed;
}

void test_bit_packing_and_serialization_roundtrip() {
    using namespace banz;
    std::mt19937 rng(0x12345678u);
    constexpr uint32_t kDim = 256u;

    // 3-bit packing exact round-trip (zero lost bits).
    std::vector<uint8_t> idx3(kDim), dec3(kDim);
    for (uint32_t i = 0; i < kDim; ++i) {
        idx3[i] = static_cast<uint8_t>(rng() & 0x07u);
    }
    std::vector<uint8_t> buf3(kDim * 3u / 8u, 0u);
    pack_3bit_indices(idx3.data(), kDim, buf3.data());
    unpack_3bit_indices(buf3.data(), kDim, dec3.data());
    for (uint32_t i = 0; i < kDim; ++i) {
        CHECK(idx3[i] == dec3[i], "3-bit unpack exact match");
    }

    // 2-bit packing exact round-trip.
    std::vector<uint8_t> idx2(kDim), dec2(kDim);
    for (uint32_t i = 0; i < kDim; ++i) {
        idx2[i] = static_cast<uint8_t>(rng() & 0x03u);
    }
    std::vector<uint8_t> buf2(kDim / 4u, 0u);
    pack_2bit_indices(idx2.data(), kDim, buf2.data());
    unpack_2bit_indices(buf2.data(), kDim, dec2.data());
    for (uint32_t i = 0; i < kDim; ++i) {
        CHECK(idx2[i] == dec2[i], "2-bit unpack exact match");
    }

    // 1-bit sign sketch exact round-trip (0.0f -> +1.0f).
    std::vector<float> vals(kDim), sdec(kDim);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (uint32_t i = 0; i < kDim; ++i) {
        vals[i] = (i == 0u) ? 0.0f : dist(rng);
    }
    std::vector<uint8_t> bufs(kDim / 8u, 0u);
    pack_1bit_signs(vals.data(), kDim, bufs.data());
    unpack_1bit_signs(bufs.data(), kDim, sdec.data());
    for (uint32_t i = 0; i < kDim; ++i) {
        const float expected = (vals[i] >= 0.0f) ? 1.0f : -1.0f;
        CHECK(sdec[i] == expected, "1-bit sign unpack exact match");
    }

    // Verify exact Max (1960) Gaussian Table 1 constants (P2-18).
    CHECK(std::fabs(kGaussianLloydMax3Bit[4] - 0.2450942f) < 1e-6f, "Max1960 3-bit c0");
    CHECK(std::fabs(kGaussianLloydMax3Bit[5] - 0.7560053f) < 1e-6f, "Max1960 3-bit c1");
    CHECK(std::fabs(kGaussianLloydMax3Bit[6] - 1.3439093f) < 1e-6f, "Max1960 3-bit c2");
    CHECK(std::fabs(kGaussianLloydMax3Bit[7] - 2.1519457f) < 1e-6f, "Max1960 3-bit c3");
    CHECK(std::fabs(kGaussianLloydMax2Bit[2] - 0.4527800f) < 1e-6f, "Max1960 2-bit c0");
    CHECK(std::fabs(kGaussianLloydMax2Bit[3] - 1.5104176f) < 1e-6f, "Max1960 2-bit c1");

    // FP16 round-trip across normals, subnormals, zero, negative, and boundary 65504.
    const float samples[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 12.25f, 100.5f, 65504.0f, 1e-4f, 6e-8f};
    for (float s : samples) {
        const uint16_t h = fp32_to_fp16(s);
        const float rt = fp16_to_fp32(h);
        CHECK(std::isfinite(rt), "fp16 roundtrip finite");
        if (std::fabs(s) >= 1e-4f) {
            CHECK(std::fabs(rt - s) <= std::fabs(s) * 1.5e-3f, "fp16 normal accuracy");
        } else if (s > 0.0f) {
            CHECK(rt > 0.0f, "fp16 subnormal nonzero");
        }
    }

    // Flat wire serialize/deserialize exact byte match across all 4 modes at d=128.
    std::vector<float> x(128u);
    for (float& v : x) {
        v = dist(rng);
    }
    for (PolarQjlMode m : {PolarQjlMode::Pure3Bit, PolarQjlMode::Bit3PlusQjl1,
                           PolarQjlMode::Bit2PlusQjl1, PolarQjlMode::Pure2Bit}) {
        PolarQjlConfig cfg{};
        cfg.mode = m;
        cfg.enforce_4bit_policy = (m != PolarQjlMode::Bit3PlusQjl1);
        PolarQjlKvCodec codec(128u, cfg);
        PolarQjlCode code;
        CHECK(codec.encode(x.data(), code), "encode succeeds");
        const auto raw = code.serialize_raw();
        CHECK(raw.size() == code.serialized_bytes(), "wire byte size exact");
        PolarQjlCode restored;
        CHECK(PolarQjlCode::deserialize_raw(raw.data(), raw.size(), 128u, m, restored),
              "deserialize succeeds");
        CHECK(restored.primary_scale_fp16 == code.primary_scale_fp16, "primary scale preserved");
        CHECK(restored.residual_norm_fp16 == code.residual_norm_fp16, "residual norm preserved");
        CHECK(restored.packed_codes == code.packed_codes, "packed_codes bit-exact");
        CHECK(restored.packed_qjl_signs == code.packed_qjl_signs, "packed_qjl_signs bit-exact");
        // Truncated wire buffer rejected cleanly.
        CHECK(!PolarQjlCode::deserialize_raw(raw.data(), raw.size() - 1u, 128u, m, restored),
              "truncated buffer rejected");
    }
    ++g_tests_passed;
}

void test_fwht_orthonormality() {
    using namespace banz;
    constexpr uint32_t kDim = 128u;
    std::mt19937 rng(0xCAFEBABEu);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<float> orig(kDim), work(kDim);
    for (uint32_t i = 0; i < kDim; ++i) {
        orig[i] = dist(rng);
        work[i] = orig[i];
    }
    const double norm_before = std::sqrt(dot_fp64(orig.data(), orig.data(), kDim));
    normalized_fwht_inplace(work.data(), kDim);
    const double norm_after = std::sqrt(dot_fp64(work.data(), work.data(), kDim));
    CHECK(std::fabs(norm_before - norm_after) < 1e-4, "FWHT preserves L2 norm");

    // Involution: H_d * H_d = I_d.
    normalized_fwht_inplace(work.data(), kDim);
    for (uint32_t i = 0; i < kDim; ++i) {
        CHECK(std::fabs(work[i] - orig[i]) < 1e-4f, "FWHT is its own inverse");
    }
    ++g_tests_passed;
}

void test_3bit_cosine_gaussian_and_heavy_outliers() {
    using namespace banz;
    constexpr uint32_t kDim = 128u;
    constexpr int kTrials = 1000;

    PolarQjlConfig cfg_double{};
    cfg_double.mode = PolarQjlMode::Pure3Bit;
    cfg_double.double_fwht_rotation = true;
    PolarQjlKvCodec codec_2rd(kDim, cfg_double);

    PolarQjlConfig cfg_single{};
    cfg_single.mode = PolarQjlMode::Pure3Bit;
    cfg_single.double_fwht_rotation = false;
    PolarQjlKvCodec codec_1rd(kDim, cfg_single);

    std::mt19937 rng(20261207u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> x(kDim), x_hat(kDim);
    PolarQjlCode code;
    double sum_cos_gauss = 0.0;
    double sum_cos_out1_2rd = 0.0;
    double sum_cos_out4_2rd = 0.0;
    double sum_cos_out1_1rd = 0.0;

    for (int t = 0; t < kTrials; ++t) {
        for (uint32_t i = 0; i < kDim; ++i) {
            x[i] = dist(rng);
        }
        CHECK(codec_2rd.encode(x.data(), code), "encode gauss");
        CHECK(codec_2rd.decode(code, x_hat.data()), "decode gauss");
        sum_cos_gauss += cosine_fp64(x.data(), x_hat.data(), kDim);

        // Single 100x heavy-outlier channel smoothed by FWHT.
        x[static_cast<uint32_t>(t) % kDim] = (t % 2 == 0) ? 100.0f : -100.0f;
        CHECK(codec_2rd.encode(x.data(), code), "encode outlier1 2rd");
        CHECK(codec_2rd.decode(code, x_hat.data()), "decode outlier1 2rd");
        sum_cos_out1_2rd += cosine_fp64(x.data(), x_hat.data(), kDim);

        CHECK(codec_1rd.encode(x.data(), code), "encode outlier1 1rd");
        CHECK(codec_1rd.decode(code, x_hat.data()), "decode outlier1 1rd");
        sum_cos_out1_1rd += cosine_fp64(x.data(), x_hat.data(), kDim);

        // 4 simultaneous +-100x outlier channels.
        for (uint32_t k = 1u; k < 4u; ++k) {
            x[(static_cast<uint32_t>(t) + k * 19u) % kDim] = (k % 2u == 0u) ? 100.0f : -100.0f;
        }
        CHECK(codec_2rd.encode(x.data(), code), "encode outlier4 2rd");
        CHECK(codec_2rd.decode(code, x_hat.data()), "decode outlier4 2rd");
        sum_cos_out4_2rd += cosine_fp64(x.data(), x_hat.data(), kDim);
    }

    const double mean_gauss = sum_cos_gauss / kTrials;
    const double mean_out1_2rd = sum_cos_out1_2rd / kTrials;
    const double mean_out4_2rd = sum_cos_out4_2rd / kTrials;
    const double mean_out1_1rd = sum_cos_out1_1rd / kTrials;
    const double mean_combined_1rd = 0.5 * (mean_gauss + mean_out1_1rd);
    const double mean_combined_2rd = 0.5 * (mean_gauss + mean_out1_2rd);

    std::printf(
        "  [3-bit 50B d=128 n=%d] gauss=%.5f (Max1960=0.98257) | 1x100out_2rd=%.5f | "
        "4x100out_2rd=%.5f | 1x100out_1rd=%.5f | comb_1rd=%.5f | comb_2rd=%.5f\n",
        kTrials, mean_gauss, mean_out1_2rd, mean_out4_2rd, mean_out1_1rd,
        mean_combined_1rd, mean_combined_2rd);

    CHECK(mean_gauss > 0.9835, "3-bit pure Gaussian beats S^{127} fixed-scale Lloyd-Max bound");
    CHECK(mean_out1_2rd > 0.9835, "3-bit 2-round FWHT 1x100x outlier immune (> S^127 bound)");
    CHECK(mean_out4_2rd > 0.9835, "3-bit 2-round FWHT 4x100x outlier immune (> S^127 bound)");
    CHECK(mean_out1_1rd > 0.9930, "3-bit 1-round FWHT 1x100x outlier cosine > 0.993");
    CHECK(mean_combined_1rd > 0.9880, "3-bit Gaussian + 1x100x outlier (1-rd) combined > 0.988");

    // Also smoke-test Qwen4 head_dim=256 (Max1960) & head_dim=64 (S^63).
    for (uint32_t d : {64u, 256u}) {
        PolarQjlKvCodec cd(d, cfg_double);
        std::vector<float> xd(d), xhd(d);
        for (float& v : xd) v = dist(rng);
        PolarQjlCode c;
        CHECK(cd.encode(xd.data(), c) && cd.decode(c, xhd.data()), "d=64/256 roundtrip");
        CHECK(cosine_fp64(xd.data(), xhd.data(), d) > 0.975, "d=64/256 single-vec cosine sane");
    }
    ++g_tests_passed;
}

void test_3bit_plus_qjl_2000_trials_diagnostic_opt_out() {
    using namespace banz;
    constexpr uint32_t kDim = 128u;
    constexpr int kTrials = 2000;

    // Bit3PlusQjl1 is 4.25 b/elem (> 4 b/elem policy): opt out explicitly for offline diagnostics.
    PolarQjlConfig cfg{};
    cfg.mode = PolarQjlMode::Bit3PlusQjl1;
    cfg.enforce_4bit_policy = false;
    PolarQjlKvCodec codec(kDim, cfg);
    CHECK(codec.valid(), "diagnostic Bit3PlusQjl1 valid with enforce_4bit_policy=false");

    std::mt19937 rng(0x51A1C0DEu);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> x(kDim), q(kDim), q_corr(kDim), x_mmse(kDim), x_unb(kDim);
    PolarQjlCode code;
    PreprojectedQuery pq;

    double sum_cos_mmse = 0.0;
    double sum_cos_unb = 0.0;
    double max_dual_diff = 0.0;

    std::vector<double> rand_true(kTrials), rand_est(kTrials), rand_err(kTrials);
    std::vector<double> corr_true(kTrials), corr_est(kTrials), corr_err(kTrials);
    std::vector<double> self_true(kTrials), self_base_err(kTrials), self_qjl_err(kTrials);

    for (int t = 0; t < kTrials; ++t) {
        for (uint32_t i = 0; i < kDim; ++i) {
            x[i] = dist(rng);
            q[i] = dist(rng);
            q_corr[i] = 0.7f * x[i] + 0.7f * q[i];
        }
        // Mix heavy 100x outlier into every 10th vector to stress residual path too.
        if ((t % 10) == 0) {
            x[static_cast<uint32_t>(t) % kDim] = (t % 20 == 0) ? 100.0f : -100.0f;
            q_corr[static_cast<uint32_t>(t) % kDim] =
                0.7f * x[static_cast<uint32_t>(t) % kDim] + 0.7f * q[static_cast<uint32_t>(t) % kDim];
        }

        CHECK(codec.encode(x.data(), code), "encode 3+QJL");
        CHECK(codec.decode(code, x_mmse.data(), true), "decode mmse");
        CHECK(codec.decode(code, x_unb.data(), false), "decode unbiased dual");

        sum_cos_mmse += cosine_fp64(x.data(), x_mmse.data(), kDim);
        sum_cos_unb += cosine_fp64(x.data(), x_unb.data(), kDim);

        // Verify exact duality: `estimate_dot_unbiased(q, code) == <q, decode(..., false)>`.
        CHECK(codec.preproject_query(q.data(), pq), "preproject q");
        const double d_fast = static_cast<double>(codec.estimate_dot_unbiased(pq, code));
        const double d_dual = dot_fp64(q.data(), x_unb.data(), kDim);
        max_dual_diff = std::max(max_dual_diff, std::fabs(d_fast - d_dual));

        const double dt_r = dot_fp64(q.data(), x.data(), kDim);
        rand_true[t] = dt_r;
        rand_est[t] = d_fast;
        rand_err[t] = d_fast - dt_r;

        const double dt_c = dot_fp64(q_corr.data(), x.data(), kDim);
        const double de_c = static_cast<double>(codec.estimate_dot_unbiased(q_corr.data(), code));
        corr_true[t] = dt_c;
        corr_est[t] = de_c;
        corr_err[t] = de_c - dt_c;

        // Self-query <x, x> exposes shrinkage bias of primary quantizer vs SRHT-QJL.
        std::vector<float> x_prim(kDim);
        CHECK(codec.decode_primary_only(code, x_prim.data()), "decode primary");
        const double dt_s = dot_fp64(x.data(), x.data(), kDim);
        const double db_s = dot_fp64(x.data(), x_prim.data(), kDim);
        const double dq_s = static_cast<double>(codec.estimate_dot_unbiased(x.data(), code));
        self_true[t] = dt_s;
        self_base_err[t] = db_s - dt_s;
        self_qjl_err[t] = dq_s - dt_s;
    }

    auto mean_of = [](const std::vector<double>& v) {
        double s = 0.0;
        for (double x_i : v) s += x_i;
        return s / static_cast<double>(v.size());
    };

    const double mean_cos_mmse = sum_cos_mmse / kTrials;
    const double mean_cos_unb = sum_cos_unb / kTrials;
    const double rand_dot_cos = cosine_vec_fp64(rand_true, rand_est);
    const double corr_dot_cos = cosine_vec_fp64(corr_true, corr_est);
    const double rand_bias_rel = std::fabs(mean_of(rand_err)) / rms_fp64(rand_true);
    const double corr_bias_rel = std::fabs(mean_of(corr_err)) / rms_fp64(corr_true);
    const double self_base_bias_rel = std::fabs(mean_of(self_base_err)) / rms_fp64(self_true);
    const double self_qjl_bias_rel = std::fabs(mean_of(self_qjl_err)) / rms_fp64(self_true);

    std::printf(
        "  [3+QJL 68B diag d=128 n=%d] vec_cos_mmse=%.5f | vec_cos_unb=%.5f | "
        "corr_dot_cos=%.5f | rand_dot_cos=%.5f | rand_bias=%.5f | corr_bias=%.5f | "
        "self_bias: base=%.5f -> qjl=%.5f | max_dual_diff=%.2e\n",
        kTrials, mean_cos_mmse, mean_cos_unb, corr_dot_cos, rand_dot_cos,
        rand_bias_rel, corr_bias_rel, self_base_bias_rel, self_qjl_bias_rel, max_dual_diff);

    CHECK(max_dual_diff < 5e-3, "preprojected dot matches explicit inverse-FWHT dual");
    CHECK(mean_cos_mmse > 0.9940, "3-bit + 1-bit QJL MMSE vector cosine > 0.994");
    CHECK(corr_dot_cos > 0.9990, "3-bit + 1-bit QJL correlated-query dot cosine > 0.999");
    CHECK(rand_dot_cos > 0.9900, "3-bit + 1-bit QJL random-query dot cosine > 0.990");
    CHECK(rand_bias_rel < 0.02, "random-query |mean_err| < 0.02 * rms_dot");
    CHECK(corr_bias_rel < 0.02, "correlated-query |mean_err| < 0.02 * rms_dot");
    CHECK(self_qjl_bias_rel < 0.005, "self-query QJL |mean_err| < 0.005 * rms_dot");
    CHECK(self_qjl_bias_rel < self_base_bias_rel * 0.25, "QJL dramatically lowers shrinkage bias");
    ++g_tests_passed;
}

void test_2bit_plus_qjl_accuracy_and_batch_dot() {
    using namespace banz;
    constexpr uint32_t kDim = 128u;
    constexpr int kTrials = 1000;

    PolarQjlConfig cfg{};
    cfg.mode = PolarQjlMode::Bit2PlusQjl1; // 3.25 b/elem — enabled under default 4-bit policy!
    PolarQjlKvCodec codec(kDim, cfg);
    CHECK(codec.valid(), "Bit2PlusQjl1 valid under default 4-bit policy");

    std::mt19937 rng(0x2B170001u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> q(kDim);
    for (float& v : q) v = dist(rng);

    std::vector<PolarQjlCode> keys(kTrials);
    std::vector<double> true_dots(kTrials), errs(kTrials);
    double sum_cos_mmse = 0.0;
    std::vector<float> x(kDim), x_hat(kDim);

    for (int t = 0; t < kTrials; ++t) {
        for (float& v : x) v = dist(rng);
        CHECK(codec.encode(x.data(), keys[t]), "encode 2+QJL");
        CHECK(codec.decode(keys[t], x_hat.data(), true), "decode 2+QJL mmse");
        sum_cos_mmse += cosine_fp64(x.data(), x_hat.data(), kDim);
        true_dots[t] = dot_fp64(q.data(), x.data(), kDim);
    }

    std::vector<float> batch_dots(kTrials, 0.0f);
    CHECK(codec.estimate_dots_batch_unbiased(q.data(), keys.data(), keys.size(), batch_dots.data()),
          "batch dot succeeds");
    double mean_err = 0.0;
    for (int t = 0; t < kTrials; ++t) {
        errs[t] = static_cast<double>(batch_dots[t]) - true_dots[t];
        mean_err += errs[t];
    }
    mean_err /= kTrials;
    const double rel_bias = std::fabs(mean_err) / rms_fp64(true_dots);
    const double mean_cos = sum_cos_mmse / kTrials;

    std::printf("  [2+QJL 52B d=128 n=%d] vec_cos_mmse=%.5f | batch_bias=%.5f\n",
                kTrials, mean_cos, rel_bias);
    CHECK(mean_cos > 0.975, "2-bit + 1-bit QJL MMSE cosine > 0.975");
    CHECK(rel_bias < 0.025, "2-bit + 1-bit QJL batch dot bias < 0.025 * rms");
    ++g_tests_passed;
}

void test_nan_inf_zero_and_mismatch_safety() {
    using namespace banz;
    constexpr uint32_t kDim = 128u;
    PolarQjlConfig cfg{};
    cfg.mode = PolarQjlMode::Bit2PlusQjl1;
    PolarQjlKvCodec codec(kDim, cfg);
    PolarQjlCode code;
    PolarQjlEncodeStats stats{};
    std::vector<float> out(kDim, 123.0f);

    // Exact zero vector.
    std::vector<float> zeros(kDim, 0.0f);
    CHECK(codec.encode(zeros.data(), code, &stats), "encode zeros");
    CHECK(stats.non_finite_inputs == 0u, "zeros has 0 non-finite inputs");
    CHECK(code.primary_scale_fp16 == 0u && code.residual_norm_fp16 == 0u, "zero norms");
    CHECK(codec.decode(code, out.data()), "decode zeros");
    for (float v : out) {
        CHECK(v == 0.0f, "zero vector decodes to exact 0");
    }
    CHECK(codec.estimate_dot_unbiased(zeros.data(), code) == 0.0f, "zero dot == 0");

    // NaN / +Inf / -Inf vector sanitized safely AND counted (P2-20).
    std::vector<float> poison(kDim, 1.0f);
    poison[0] = std::numeric_limits<float>::quiet_NaN();
    poison[7] = std::numeric_limits<float>::infinity();
    poison[63] = -std::numeric_limits<float>::infinity();
    CHECK(codec.encode(poison.data(), code, &stats), "encode poisoned");
    CHECK(stats.non_finite_inputs == 3u, "exact count of 3 non-finite inputs reported");
    CHECK(codec.decode(code, out.data()), "decode poisoned");
    for (float v : out) {
        CHECK(std::isfinite(v), "decoded element finite after NaN/Inf sanitization");
    }
    PreprojectedQuery pq;
    uint32_t q_non_finite = 0u;
    CHECK(codec.preproject_query(poison.data(), pq, &q_non_finite), "preproject poisoned");
    CHECK(q_non_finite == 3u, "query non-finite count == 3");
    const float pdot = codec.estimate_dot_unbiased(pq, code);
    CHECK(std::isfinite(pdot), "dot finite with poisoned query");

    // All-NaN vector acts like zero vector and counts all 128 elements.
    std::vector<float> all_nan(kDim, std::numeric_limits<float>::quiet_NaN());
    CHECK(codec.encode(all_nan.data(), code, &stats), "encode all-NaN");
    CHECK(stats.non_finite_inputs == kDim, "all-NaN reports non_finite_inputs == dim");
    CHECK(code.primary_scale_fp16 == 0u, "all-NaN gives zero scale");

    // Invalid codec / null pointers / mode mismatch rejected without crashing.
    PolarQjlKvCodec bad_codec(96u);
    CHECK(!bad_codec.valid(), "non-pow2 codec invalid");
    CHECK(!bad_codec.rejected_by_4bit_policy(), "non-pow2 not flagged as policy failure");
    CHECK(!bad_codec.encode(zeros.data(), code), "invalid codec encode fails");
    CHECK(!codec.encode(nullptr, code), "null src encode fails");
    CHECK(!codec.decode(code, nullptr), "null dst decode fails");

    PolarQjlKvCodec codec_p3(kDim, PolarQjlConfig{PolarQjlMode::Pure3Bit});
    CHECK(!codec_p3.decode(code, out.data()), "mode mismatch decode rejected");
    CHECK(codec_p3.estimate_dot_unbiased(zeros.data(), code) == 0.0f, "mode mismatch dot == 0");
    ++g_tests_passed;
}

} // namespace

int main() {
    std::printf("Running PolarQjlKvCodec clean-room C++20 verification suite...\n");
    test_bit_budgets_and_compression();
    test_4bit_kv_policy_enforcement_p0_3();
    test_fp16_scale_saturation_detection_p1_t3_4();
    test_bit_packing_and_serialization_roundtrip();
    test_fwht_orthonormality();
    test_3bit_cosine_gaussian_and_heavy_outliers();
    test_3bit_plus_qjl_2000_trials_diagnostic_opt_out();
    test_2bit_plus_qjl_accuracy_and_batch_dot();
    test_nan_inf_zero_and_mismatch_safety();

    std::printf("Summary: %d passed, %d failed\n", g_tests_passed, g_tests_failed);
    return (g_tests_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
