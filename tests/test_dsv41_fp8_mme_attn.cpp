// SPDX-License-Identifier: Apache-2.0
// Offline CPU + SRAM + Real Gaudi 2 MME + Chain ECB + FP8-vs-BF16 Accuracy Verification
// for DeepSeek V4.1 FP8 FlashAttention (`bq=128`, Dual-Bank `O[0..1]`, Col-Scaled `FP8_PV`).

#include "banz/chained_step_ecb.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_dsv41_mme_attn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace dsv = banz::dsv41;

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(c) check_impl((c), #c, __LINE__)

constexpr uint64_t kSramBase = 0x1000FFFFFD000000ULL;
constexpr uint64_t kHbmBase  = 0x1001000040000000ULL;
constexpr uint64_t kMiB      = 1ULL << 20u;
constexpr uint64_t kG2Cap47  = 47ULL * kMiB;

// ---- Exact IEEE-754 BF16 and Gaudi 2 FP8_143 (bias=7, max=240.0) helpers ----

float round_to_bf16(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Single-rounded FP32 -> RTO BF16 -> RHNE FP8_143 (bias=7, clip to [-240, 240]), matching TPC hardware.
float quant_dequant_fp8_143_val(float scaled_val) noexcept {
    float c = std::clamp(scaled_val, -240.0f, 240.0f);
    // Round-to-odd BF16 step (prevents double rounding).
    uint32_t u = 0u;
    std::memcpy(&u, &c, sizeof(u));
    if ((u & 0xFFFFu) != 0u) u |= 0x00010000u;
    u &= 0xFFFF0000u;
    float rto = 0.0f;
    std::memcpy(&rto, &u, sizeof(rto));

    const float sign = (rto < 0.0f) ? -1.0f : 1.0f;
    const float a    = std::fabs(rto);
    if (a == 0.0f) return 0.0f;
    // Subnormal range: < 2^-6 = 0.015625, step = 2^-9.
    constexpr float kMinNorm = 1.0f / 64.0f;
    constexpr float kSubStep = 1.0f / 512.0f;
    if (a < kMinNorm) {
        const float q = std::nearbyint(a / kSubStep) * kSubStep;
        return sign * std::min(q, kMinNorm);
    }
    int exp2 = 0;
    const float m = std::frexp(a, &exp2); // a = m * 2^exp2, m in [0.5, 1.0)
    // Represent as (1 + frac) * 2^(exp2 - 1), quantize frac to 3 bits (step 1/8) with RHNE.
    const float mant = m * 2.0f; // in [1.0, 2.0)
    const float qm   = std::nearbyint(mant * 8.0f) * 0.125f;
    float val        = std::ldexp(qm, exp2 - 1);
    if (val > 240.0f) val = 240.0f;
    return sign * val;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

bool verify_sram_plan(const dsv::MmeAttnFp8SramPlan& sp, uint64_t cap_bytes, const char* label) {
    if (!sp.ready) return false;
    if (sp.o_banks != 2u) return false;
    if (sp.o_va[0] == 0ULL || sp.o_va[1] == 0ULL || sp.o_va[0] == sp.o_va[1]) return false;
    if (sp.total_bytes == 0ULL || sp.total_bytes > cap_bytes || sp.total_bytes > kG2Cap47) return false;

    const auto regs = sp.regions();
    if (regs.empty()) return false;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(regs.size());
    uint64_t sum_bytes = 0ULL;
    for (const auto& r : regs) {
        if ((r.addr & 255ULL) != 0ULL) return false;
        if ((r.bytes & 255ULL) != 0ULL) return false;
        if (r.addr < sp.base || (r.addr + r.bytes) > (sp.base + cap_bytes)) return false;
        spans.emplace_back(r.addr, r.addr + r.bytes);
        sum_bytes += r.bytes;
    }
    if (sum_bytes != sp.total_bytes) return false;
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1u; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1u].second) return false;
    }
    std::printf("  %-36s bq=%3u M=%4u ks=%u q=%u o=%u colsc=%d  %6.3f MiB (%8llu B) [OK <= %.0f MiB]\n",
                label, sp.bq, sp.m_tile, sp.ks_banks, sp.q_banks, sp.o_banks, sp.col_scaled ? 1 : 0,
                double(sp.total_bytes) / double(kMiB),
                static_cast<unsigned long long>(sp.total_bytes),
                double(cap_bytes) / double(kMiB));
    return true;
}

void test_sram_layouts() {
    std::printf("=== [1/5] FP8 MME Attention SRAM Layout & Dual-Bank O[0..1] Audit ===\n");
    const uint64_t g2_sram = 47ULL * kMiB;

    const auto p64_s1 = dsv::MmeAttnFp8SramPlan::build(kSramBase, g2_sram, 64u, false, false, true);
    CHECK(verify_sram_plan(p64_s1, dsv::kMmeAttnFp8MaxSramBytes, "bq=64  Stage1 (FP8_QK + BF16_PV)"));
    CHECK(p64_s1.ks_banks == 3u && p64_s1.q_banks == 3u && p64_s1.o_banks == 2u);

    const auto p64_s2 = dsv::MmeAttnFp8SramPlan::build(kSramBase, g2_sram, 64u, true, true, true);
    CHECK(verify_sram_plan(p64_s2, dsv::kMmeAttnFp8MaxSramBytes, "bq=64  Stage2 (ColScaled FP8_PV)"));
    CHECK(p64_s2.ks_banks == 3u && p64_s2.q_banks == 3u && p64_s2.o_banks == 2u && p64_s2.col_scaled);

    const auto p128_s1 = dsv::MmeAttnFp8SramPlan::build(kSramBase, g2_sram, 128u, false, false, true);
    CHECK(verify_sram_plan(p128_s1, dsv::kMmeAttnFp8MaxSramBytes, "bq=128 Stage1 (FP8_QK + BF16_PV)"));
    CHECK(p128_s1.ks_banks == 2u && p128_s1.q_banks == 2u && p128_s1.o_banks == 2u);
    CHECK(p128_s1.total_bytes < 42ULL * kMiB);

    const auto p128_s2 = dsv::MmeAttnFp8SramPlan::build(kSramBase, g2_sram, 128u, true, true, true);
    CHECK(verify_sram_plan(p128_s2, dsv::kMmeAttnFp8MaxSramBytes, "bq=128 Stage2 (ColScaled 3-KS)"));
    CHECK(p128_s2.ks_banks == 3u && p128_s2.q_banks == 2u && p128_s2.o_banks == 2u && p128_s2.col_scaled);
    CHECK(p128_s2.total_bytes <= dsv::kMmeAttnFp8MaxSramBytes);

    const auto p128_s2_44 = dsv::MmeAttnFp8SramPlan::build(kSramBase, 44ULL * kMiB, 128u, true, true, true, 44ULL * kMiB);
    CHECK(verify_sram_plan(p128_s2_44, 44ULL * kMiB, "bq=128 Stage2 (44MiB 2-KS fallback)"));
    CHECK(p128_s2_44.ks_banks == 2u && p128_s2_44.q_banks == 2u && p128_s2_44.o_banks == 2u && p128_s2_44.col_scaled);

    const auto p128_leg = dsv::MmeAttnFp8SramPlan::build(kSramBase, g2_sram, 128u, true, false, true);
    CHECK(verify_sram_plan(p128_leg, dsv::kMmeAttnFp8MaxSramBytes, "bq=128 Stage2 (Legacy 3-KS)"));
    CHECK(p128_leg.ks_banks == 3u && p128_leg.q_banks == 2u && p128_leg.o_banks == 2u && !p128_leg.col_scaled);
}

bool compile_and_validate_f8(const ge::MmeShapeKey& key, ge::MmeDescriptorTemplate& dst) {
    ge::NativeMmeOptions opts{};
    opts.mem_a        = ge::MmeMemorySpace::SRAM;
    opts.mem_b        = ge::MmeMemorySpace::SRAM;
    opts.mem_c        = ge::MmeMemorySpace::SRAM;
    opts.fp8_bias_a   = 7u;
    opts.fp8_bias_b   = 7u;
    opts.fp8_bias_out = 0u;
    auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!res.ok || res.tmpl.descs.empty()) return false;
    std::string verr;
    if (!ge::validate_gaudi2_mme_desc(res.tmpl, &verr, false)) return false;
    dst = std::move(res.tmpl);
    return true;
}

void test_mme_compile_and_chain_ecb() {
    std::printf("=== [2/5] Real Gaudi 2 FP8 MME Compilation & Validation (bq=64 & bq=128, all 6 bk tiers) ===\n");
    dsv::MmeAttnPlanIndex pi64{};
    dsv::MmeAttnPlanIndex pi128{};
    pi64.bq = 64u;   pi64.m_tile  = 64u * dsv::kMmeAttnHq;
    pi128.bq = 128u; pi128.m_tile = 128u * dsv::kMmeAttnHq;

    for (uint32_t ti = 0u; ti < dsv::kMmeAttnNumBkTiers; ++ti) {
        const uint32_t bk = dsv::kMmeAttnBkTiers[ti];
        for (int is128 = 0; is128 < 2; ++is128) {
            auto& pi = is128 ? pi128 : pi64;
            const uint32_t m_t = pi.m_tile;

            // BF16 PV (needed for Stage 1 FP8_QK + BF16_PV).
            const ge::MmeShapeKey pv_bf_key{m_t, bk, dsv::kMmeAttnDim, ge::MmeDType::BF16,
                                            0u, 0u, ge::MmeDType::FP32, 1u};
            auto pv_bf = ge::synthesize_gaudi2_mme_template(pv_bf_key);
            CHECK(pv_bf.has_value());
            if (pv_bf.has_value()) {
                pi.tmpl_pv[ti] = std::move(*pv_bf);
                pi.fp_pv[ti]   = dsv::CompactMoeCache::compute_compact_mme_footprint(pi.tmpl_pv[ti]);
            }

            // FP8_143 QK^T -> FP32.
            const ge::MmeShapeKey qk_f8_key{m_t, dsv::kMmeAttnDim, bk, ge::MmeDType::FP8_143,
                                            0u, 1u, ge::MmeDType::FP32, 1u};
            CHECK(compile_and_validate_f8(qk_f8_key, pi.tmpl_qk_f8[ti]));
            pi.fp_qk_f8[ti] = dsv::CompactMoeCache::compute_compact_mme_footprint(pi.tmpl_qk_f8[ti]);

            // FP8_143 PV -> FP32.
            const ge::MmeShapeKey pv_f8_key{m_t, bk, dsv::kMmeAttnDim, ge::MmeDType::FP8_143,
                                            0u, 0u, ge::MmeDType::FP32, 1u};
            CHECK(compile_and_validate_f8(pv_f8_key, pi.tmpl_pv_f8[ti]));
            pi.fp_pv_f8[ti] = dsv::CompactMoeCache::compute_compact_mme_footprint(pi.tmpl_pv_f8[ti]);
        }
    }
    pi64.fp8_usable = pi64.fp8_pv_usable = true;
    pi128.fp8_usable = pi128.fp8_pv_usable = true;
    std::printf("  All 24 FP8_143 MME descriptors (bq=64,128 x 6 bk tiers x QK,PV) compiled & validated.\n");

    std::printf("=== [3/5] Real Gaudi 2 Chain ECB Compilation (Single-Tile, Stage 1 2-KS, Stage 2 3-KS ColScaled) ===\n");
    dsv::MmeAttnCache cache{};
    cache.gather_va        = kHbmBase + 0x00100000ULL;
    cache.gather_hash      = 0x11111111ULL;
    cache.softmax_va       = kHbmBase + 0x00120000ULL;
    cache.softmax_hash     = 0x22222222ULL;
    cache.merge_va         = kHbmBase + 0x00140000ULL;
    cache.merge_hash       = 0x33333333ULL;
    cache.bf16_to_f8_va    = kHbmBase + 0x00160000ULL;
    cache.bf16_to_f8_hash  = 0x44444444ULL;
    cache.hbm_scr[0].dev_va = kHbmBase + 0x02000000ULL;
    cache.hbm_scr[1].dev_va = kHbmBase + 0x04000000ULL;
    cache.dummy_va          = kHbmBase + 0x06000000ULL;

    const uint64_t g2_sram = 47ULL * kMiB;
    cache.sram64_fp8_qk  = dsv::MmeAttnFp8SramPlan::build(kSramBase, g2_sram, 64u, false, false, true);
    cache.sram64_fp8_pv  = dsv::MmeAttnFp8SramPlan::build(kSramBase, g2_sram, 64u, true, true, true);
    cache.sram128_fp8_qk = dsv::MmeAttnFp8SramPlan::build(kSramBase, g2_sram, 128u, false, false, true);
    cache.sram128_fp8_pv = dsv::MmeAttnFp8SramPlan::build(kSramBase, g2_sram, 128u, true, true, true);
    cache.sram_fp8_ready = cache.fp8_pv_sram_ready = true;
    cache.sram128_fp8_ready = cache.sram128_fp8_pv_ready = true;

    dsv::MmeAttnLayerPlan lp{};
    lp.layer_idx        = 0;
    lp.rows             = 2048u;
    lp.scale_log2e_bits = 0x3E4CCCCDu;
    lp.q_va             = kHbmBase + 0x10000000ULL;
    lp.k_cache_t             = ge::make_tpc_tensor_2d(kHbmBase + 0x20000000ULL, ge::kTpcDtBf16, 512u, 64u);
    lp.k_cache_t.dim_2_size  = 1u;
    lp.k_cache_t.dim_3_size  = 128u;
    lp.k_cache_t.dim_3_stride = 512u * 64u;
    lp.win_cache_t           = ge::make_tpc_tensor_2d(kHbmBase + 0x28000000ULL, ge::kTpcDtBf16, 512u, 640u);
    lp.win_cache_t.dim_2_size  = 1u;
    lp.win_cache_t.dim_3_size  = 16u;
    lp.win_cache_t.dim_3_stride = 512u * 640u;
    lp.out_t                 = ge::make_tpc_tensor_2d(kHbmBase + 0x30000000ULL, ge::kTpcDtBf16, 512u, 16u);
    lp.out_t.dim_2_size      = 2048u;
    lp.out_t.dim_2_stride    = 512u * 16u;
    lp.attn_sink_t           = ge::make_tpc_tensor_2d(kHbmBase + 0x38000000ULL, ge::kTpcDtFp32, 16u, 1u);

    // Multi-qchunk multi-tile sequence exercising q_mod=2 wraparound (3 q_chunks) and ks=t%3 wraparound (6 tiles).
    const std::array<dsv::MmeAttnCache::TileMeta, 6> tiles = {{
        {0u, 1u, 0u, 0u, 1024u},
        {0u, 3u, 0u, 0u, 512u},
        {1u, 1u, 0u, 0u, 1024u},
        {1u, 3u, 0u, 0u, 768u},
        {2u, 1u, 0u, 0u, 1024u},
        {2u, 3u, 0u, 0u, 256u},
    }};

    ge::ChainSyncConfig sync_cfg{};
    sync_cfg.sm_index         = 0u;
    sync_cfg.sm_base_addr     = 0x1000007FFC100000ULL;
    sync_cfg.num_tpc          = 24u;
    sync_cfg.num_mme          = 2u;
    sync_cfg.tpc_sink_sob_lbw = 0xFC100100u;
    for (uint32_t k = 0u; k < ge::ChainSyncConfig::kNumTpcSobs; ++k) sync_cfg.tpc_sobs[k] = static_cast<uint16_t>(100u + k);
    for (uint32_t k = 0u; k < ge::ChainSyncConfig::kNumMmeSobs; ++k) sync_cfg.mme_sobs[k] = static_cast<uint16_t>(140u + k);
    for (uint32_t i = 0u; i < 24u; ++i) sync_cfg.mon_tpc[i] = static_cast<uint16_t>(200u + i);
    for (uint32_t j = 0u; j < 2u; ++j)  sync_cfg.mon_mme[j] = static_cast<uint16_t>(230u + j);

    const ge::ChainBuildOptions opts = dsv::MmeAttnCache::mme_attn_chain_opts();

    auto compile_and_check = [&](const char* name, const std::vector<ge::ChainOpSpec>& ops,
                                 size_t expect_ops, bool expect_colsc, bool expect_dual_o) {
        CHECK(ops.size() == expect_ops);
        uint32_t n_quant_v = 0u;
        uint32_t n_sm_cols = 0u;
        uint32_t n_m_cols  = 0u;
        uint64_t seen_o0 = 0ULL, seen_o1 = 0ULL;
        for (const auto& op : ops) {
            if (op.engine_group == ge::kScalGroupTpc) {
                if (op.tpc.kernel_text_hbm_va == cache.merge_va && !op.tpc.srfs.empty()) {
                    if (op.tpc.srfs[0] == 4u) ++n_quant_v;
                    if (op.tpc.srfs[0] == 3u && (op.tpc.srfs[1] & dsv::kPfFlagColScale) != 0u) ++n_m_cols;
                }
                if (op.tpc.kernel_text_hbm_va == cache.softmax_va && op.tpc.srfs.size() >= 8u) {
                    if ((op.tpc.srfs[7] & dsv::kDsaSmFlagFp8PvCols) != 0u) ++n_sm_cols;
                }
            } else if (op.engine_group == ge::kScalGroupMme) {
                CHECK(op.mme_b2b_footprint_valid);
                // Track distinct PV output O banks (O_tile has mme_addr_c == o_va[0] or o_va[1]).
                if (op.mme_addr_c == cache.sram128_fp8_pv.o_va[0] || op.mme_addr_c == cache.sram128_fp8_qk.o_va[0] ||
                    op.mme_addr_c == cache.sram64_fp8_pv.o_va[0]) {
                    seen_o0 = op.mme_addr_c;
                }
                if (op.mme_addr_c == cache.sram128_fp8_pv.o_va[1] || op.mme_addr_c == cache.sram128_fp8_qk.o_va[1] ||
                    op.mme_addr_c == cache.sram64_fp8_pv.o_va[1]) {
                    seen_o1 = op.mme_addr_c;
                }
            }
        }
        if (expect_colsc) {
            CHECK(n_quant_v > 0u && n_sm_cols == n_quant_v && n_m_cols == n_quant_v);
        } else {
            CHECK(n_quant_v == 0u && n_sm_cols == 0u && n_m_cols == 0u);
        }
        if (expect_dual_o) {
            CHECK(seen_o0 != 0ULL && seen_o1 != 0ULL && seen_o0 != seen_o1);
        }

        ge::CompiledChainImages img{};
        std::string cerr;
        const bool ok = ge::compile_chain_images(ops, sync_cfg, opts, img, &cerr);
        if (!ok) {
            std::fprintf(stderr, "[FAIL] compile_chain_images(%s): %s\n", name, cerr.c_str());
        }
        CHECK(ok);
        CHECK(!img.tpc_img.empty() && !img.mme_img.empty());
        std::printf("  %-34s ops=%2zu tpc_ecb=%6zu B mme_ecb=%6zu B eb_elided=%u [PASS]\n",
                    name, ops.size(), img.tpc_img.size(), img.mme_img.size(), img.mme_eb_elided);
    };

    std::vector<ge::ChainOpSpec> ops;
    // 1. bq=128 single-tile Stage 1 (6 ops) & Stage 2 col-scaled (7 ops)
    cache.build_tile_ops_fp8(pi128, lp, 0u, 0u, 1024u, false, ops, 128u);
    compile_and_check("bq=128 single-tile Stage1", ops, 6u, false, false);
    cache.build_tile_ops_fp8(pi128, lp, 0u, 0u, 1024u, true, ops, 128u);
    compile_and_check("bq=128 single-tile Stage2 ColSc", ops, 7u, true, false);

    // 2. bq=128 6-tile multi-qchunk Stage 1 (2-KS + dual-bank O[0..1], 6*5 + 3 Q-quants = 33 ops)
    cache.build_pingpong_ops_fp8(pi128, lp, tiles.data(), 6u, false, ops, 128u);
    compile_and_check("bq=128 6-tile Stage1 2-KS + 2-O", ops, 33u, false, true);

    // 3. bq=128 6-tile multi-qchunk Stage 2 col-scaled (3-KS + dual-bank O[0..1], 6*6 + 3 Q-quants = 39 ops)
    cache.build_pingpong_ops_fp8(pi128, lp, tiles.data(), 6u, true, ops, 128u);
    compile_and_check("bq=128 6-tile Stage2 3-KS + 2-O", ops, 39u, true, true);

    // 4. bq=64 6-tile multi-qchunk Stage 2 col-scaled (3-KS + dual-bank O[0..1], 39 ops)
    cache.build_pingpong_ops_fp8(pi64, lp, tiles.data(), 6u, true, ops, 64u);
    compile_and_check("bq=64  6-tile Stage2 3-KS + 2-O", ops, 39u, true, true);
}

// Bit-exact CPU simulation of the 2-tile online FlashAttention pipeline (with attention sink):
//   - BF16 Gold (FP32 scores + exact exp2 + BF16 P x BF16 V -> FP32 online merge + sink)
//   - Stage 1: FP8_QK (per-row Q_f8, K_f8) + BF16_PV
//   - Legacy Stage 2: FP8_QK + k_scale-absorbed FP8_PV
//   - New Stage 2: FP8_QK + per-64-column v_gscale[8] FP8_PV (`P_f8` in [0, 1])
//   - PV-Isolated Stage 2: Exact BF16_QK + per-64-column v_gscale[8] FP8_PV (vs Legacy PV-Isolated)
void run_accuracy_scenario(const char* name,
                           uint32_t seed,
                           float outlier_key_frac,
                           float outlier_key_mult,
                           float col_group_mult_max,
                           float rope_mult) {
    constexpr uint32_t kM      = 64u;   // 4 query tokens x 16 MLA heads
    constexpr uint32_t kTiles  = 2u;    // 2 KV tiles merged online via Mode 3
    constexpr uint32_t kBk     = 512u;  // 512 keys per tile (1024 total keys)
    constexpr uint32_t kD      = 512u;
    constexpr uint32_t kTotK   = kTiles * kBk;
    const float sm_scale       = 1.0f / std::sqrt(float(kD));
    const float scale_log2e    = sm_scale * 1.4426950408889634f;

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    // Realistic DeepSeek V4.1 MLA latent distribution:
    //   - Shared rank-16 semantic basis + per-token residual (models real LLM KV subspace),
    //   - Per-64-column group channel scale variation (`col_group_mult_max`) + RoPE tail (`rope_mult`),
    //   - RMSNorm-normalized queries and normal keys (logits naturally in [-6, +12]),
    //   - Optional outlier key tokens (`outlier_key_frac`, `outlier_key_mult`x norm on non-aligned keys)
    //     that inflate `k_scale[k*]` without taking 100% of attention mass (exact subnormal-underflow trap!).
    constexpr uint32_t kBasis = 16u;
    std::vector<float> basis(size_t(kBasis) * kD);
    for (float& v : basis) v = norm(rng);

    std::array<float, 8> grp_scale{};
    for (uint32_t g = 0u; g < 8u; ++g) {
        grp_scale[g] = 1.0f + (col_group_mult_max - 1.0f) * (float(g) / 7.0f);
    }

    std::vector<float> Q(size_t(kM) * kD);
    std::vector<float> K(size_t(kTotK) * kD);
    std::vector<float> sink(16u);
    for (uint32_t h = 0u; h < 16u; ++h) sink[h] = -1.5f + 0.25f * float(h);

    auto rms_normalize_row = [&](float* row, float target_rms) {
        double ss = 0.0;
        for (uint32_t d = 0u; d < kD; ++d) ss += double(row[d]) * double(row[d]);
        const float inv = target_rms / std::sqrt(float(ss / double(kD)) + 1e-6f);
        for (uint32_t d = 0u; d < kD; ++d) row[d] = round_to_bf16(row[d] * inv);
    };

    for (uint32_t r = 0u; r < kM; ++r) {
        const uint32_t dom = r % kBasis;
        float* qr = &Q[size_t(r) * kD];
        for (uint32_t d = 0u; d < kD; ++d) {
            const float rm = (d >= 448u) ? rope_mult : 1.0f;
            qr[d] = (0.75f * basis[size_t(dom) * kD + d] + 0.35f * norm(rng)) * rm;
        }
        rms_normalize_row(qr, 1.0f);
    }
    for (uint32_t k = 0u; k < kTotK; ++k) {
        const bool is_out  = (uni(rng) < outlier_key_frac);
        const uint32_t dom = k % kBasis;
        float* kr = &K[size_t(k) * kD];
        for (uint32_t d = 0u; d < kD; ++d) {
            const float rm = (d >= 448u) ? rope_mult : 1.0f;
            const float gm = grp_scale[d >> 6u];
            // Outlier keys carry large magnitude on a single high-energy residual spike (e.g. BOS/delimiter),
            // inflating per-token `k_scale[k*]` while remaining only moderately attended.
            if (is_out) {
                kr[d] = (0.05f * basis[size_t(dom) * kD + d] + 0.20f * norm(rng)) * gm * rm;
            } else {
                kr[d] = (0.75f * basis[size_t(dom) * kD + d] + 0.35f * norm(rng)) * gm * rm;
            }
        }
        rms_normalize_row(kr, 1.0f);
        if (is_out) {
            // Inject massive per-token outlier spike on a few channels so `k_scale[k*]` inflates by `outlier_key_mult`.
            for (uint32_t d = 0u; d < 16u; ++d) {
                kr[d] = round_to_bf16(kr[d] * outlier_key_mult);
            }
        }
    }

    // Per-row Q_f8 quantization (shared across all FP8 modes).
    std::vector<float> Qf8(size_t(kM) * kD), qsc(kM);
    for (uint32_t r = 0u; r < kM; ++r) {
        float am = 1e-30f;
        for (uint32_t d = 0u; d < kD; ++d) am = std::max(am, std::fabs(Q[size_t(r) * kD + d]));
        qsc[r] = am / 240.0f;
        const float isc = 1.0f / qsc[r];
        for (uint32_t d = 0u; d < kD; ++d) {
            Qf8[size_t(r) * kD + d] = quant_dequant_fp8_143_val(Q[size_t(r) * kD + d] * isc);
        }
    }

    struct OnlineAcc {
        std::vector<float> O = std::vector<float>(size_t(kM) * kD, 0.0f);
        std::vector<float> m = std::vector<float>(kM, -1e30f);
        std::vector<float> l = std::vector<float>(kM, 0.0f);
    };
    OnlineAcc acc_gold, acc_s1, acc_leg, acc_s2, acc_pv_leg, acc_pv_s2;

    auto online_merge = [&](OnlineAcc& acc, const std::vector<float>& O_tile,
                            const std::vector<float>& mt, const std::vector<float>& lt,
                            const std::vector<float>& ps, const std::array<float, 8>& vgs,
                            bool fin) {
        for (uint32_t r = 0u; r < kM; ++r) {
            const float mo = acc.m[r], lo = acc.l[r];
            float mn = mt[r], ln = lt[r], ao = 0.0f, an = 1.0f;
            if (lo > 0.0f) {
                if (mt[r] > mo) {
                    mn = mt[r];
                    ao = std::exp2(mo - mt[r]);
                    an = 1.0f;
                } else {
                    mn = mo;
                    ao = 1.0f;
                    an = std::exp2(mt[r] - mo);
                }
                ln = lo * ao + lt[r] * an;
            }
            if (fin) {
                ln += std::exp2(sink[r & 15u] * 1.4426950408889634f - mn);
            }
            const float inv = fin ? (1.0f / ln) : 1.0f;
            const float vao = ao * inv;
            const float van = an * ps[r] * inv;
            for (uint32_t d = 0u; d < kD; ++d) {
                const float cs = vgs[d >> 6u];
                const float v  = acc.O[size_t(r) * kD + d] * vao + (van * cs) * O_tile[size_t(r) * kD + d];
                acc.O[size_t(r) * kD + d] = fin ? round_to_bf16(v) : v;
            }
            acc.m[r] = mn;
            acc.l[r] = ln;
        }
    };

    const std::array<float, 8> ones = {1, 1, 1, 1, 1, 1, 1, 1};
    for (uint32_t tile = 0u; tile < kTiles; ++tile) {
        const uint32_t k0  = tile * kBk;
        const bool     fin = (tile + 1u == kTiles);

        // Per-token K_f8 + k_scale.
        std::vector<float> Kf8(size_t(kBk) * kD), ksc(kBk);
        for (uint32_t k = 0u; k < kBk; ++k) {
            float am = 1e-30f;
            for (uint32_t d = 0u; d < kD; ++d) am = std::max(am, std::fabs(K[size_t(k0 + k) * kD + d]));
            ksc[k] = am / 240.0f;
            const float isc = 1.0f / ksc[k];
            for (uint32_t d = 0u; d < kD; ++d) {
                Kf8[size_t(k) * kD + d] = quant_dequant_fp8_143_val(K[size_t(k0 + k) * kD + d] * isc);
            }
        }

        // Per-64-column group V_f8 + v_gscale[8] (exact Mode 4 kernel math).
        std::array<float, 8> vgsc{};
        for (uint32_t g = 0u; g < 8u; ++g) {
            float am = 1e-30f;
            for (uint32_t k = 0u; k < kBk; ++k) {
                for (uint32_t d = g * 64u; d < (g + 1u) * 64u; ++d) {
                    am = std::max(am, std::fabs(K[size_t(k0 + k) * kD + d]));
                }
            }
            vgsc[g] = am / 240.0f;
        }
        std::vector<float> Vf8(size_t(kBk) * kD);
        for (uint32_t k = 0u; k < kBk; ++k) {
            for (uint32_t d = 0u; d < kD; ++d) {
                Vf8[size_t(k) * kD + d] = quant_dequant_fp8_143_val(K[size_t(k0 + k) * kD + d] / vgsc[d >> 6u]);
            }
        }

        // Compute BF16 gold S and FP8_QK S.
        std::vector<float> S_gold(size_t(kM) * kBk), S_f8(size_t(kM) * kBk);
        for (uint32_t r = 0u; r < kM; ++r) {
            for (uint32_t k = 0u; k < kBk; ++k) {
                float dg = 0.0f, df = 0.0f;
                const float* qr  = &Q[size_t(r) * kD];
                const float* qfr = &Qf8[size_t(r) * kD];
                const float* kr  = &K[size_t(k0 + k) * kD];
                const float* kfr = &Kf8[size_t(k) * kD];
                for (uint32_t d = 0u; d < kD; ++d) {
                    dg += qr[d] * kr[d];
                    df += qfr[d] * kfr[d];
                }
                S_gold[size_t(r) * kBk + k] = dg * scale_log2e;
                S_f8[size_t(r) * kBk + k]   = df * (qsc[r] * ksc[k] * scale_log2e);
            }
        }

        std::vector<float> P_gold(size_t(kM) * kBk), P_s1(size_t(kM) * kBk);
        std::vector<float> P_leg(size_t(kM) * kBk), P_s2(size_t(kM) * kBk);
        std::vector<float> P_pv_leg(size_t(kM) * kBk), P_pv_s2(size_t(kM) * kBk);
        std::vector<float> mt_g(kM), lt_g(kM), ps_1(kM, 1.0f), ps_pv_leg(kM);
        std::vector<float> mt_f(kM), lt_f(kM), ps_leg(kM), ps_s2(kM, 1.0f / 240.0f);

        for (uint32_t r = 0u; r < kM; ++r) {
            float mg = -1e30f, mf = -1e30f;
            for (uint32_t k = 0u; k < kBk; ++k) {
                mg = std::max(mg, S_gold[size_t(r) * kBk + k]);
                mf = std::max(mf, S_f8[size_t(r) * kBk + k]);
            }
            mt_g[r] = mg;
            mt_f[r] = mf;
            float lg = 0.0f, lf = 0.0f, p_amax_leg = 1e-30f, p_amax_gleg = 1e-30f;
            for (uint32_t k = 0u; k < kBk; ++k) {
                const float eg = std::exp2(S_gold[size_t(r) * kBk + k] - mg);
                const float ef = std::exp2(S_f8[size_t(r) * kBk + k] - mf);
                P_gold[size_t(r) * kBk + k]  = round_to_bf16(eg);
                P_s1[size_t(r) * kBk + k]    = round_to_bf16(ef);
                P_s2[size_t(r) * kBk + k]    = quant_dequant_fp8_143_val(ef * 240.0f);
                P_pv_s2[size_t(r) * kBk + k] = quant_dequant_fp8_143_val(eg * 240.0f);
                lg += eg;
                lf += ef;
                p_amax_leg  = std::max(p_amax_leg,  ef * ksc[k]);
                p_amax_gleg = std::max(p_amax_gleg, eg * ksc[k]);
            }
            lt_g[r]      = lg;
            lt_f[r]      = lf;
            ps_leg[r]    = p_amax_leg / 240.0f;
            ps_pv_leg[r] = p_amax_gleg / 240.0f;
            const float isc_leg  = 1.0f / ps_leg[r];
            const float isc_gleg = 1.0f / ps_pv_leg[r];
            for (uint32_t k = 0u; k < kBk; ++k) {
                const float eg = std::exp2(S_gold[size_t(r) * kBk + k] - mg);
                const float ef = std::exp2(S_f8[size_t(r) * kBk + k] - mf);
                P_leg[size_t(r) * kBk + k]    = quant_dequant_fp8_143_val((ef * ksc[k]) * isc_leg);
                P_pv_leg[size_t(r) * kBk + k] = quant_dequant_fp8_143_val((eg * ksc[k]) * isc_gleg);
            }
        }

        // PV GEMMs (FP32 outputs).
        std::vector<float> Og(size_t(kM) * kD, 0.0f), Os1(size_t(kM) * kD, 0.0f);
        std::vector<float> Oleg(size_t(kM) * kD, 0.0f), Os2(size_t(kM) * kD, 0.0f);
        std::vector<float> Opv_leg(size_t(kM) * kD, 0.0f), Opv_s2(size_t(kM) * kD, 0.0f);
        for (uint32_t r = 0u; r < kM; ++r) {
            for (uint32_t k = 0u; k < kBk; ++k) {
                const float pg    = P_gold[size_t(r) * kBk + k];
                const float ps1v  = P_s1[size_t(r) * kBk + k];
                const float plv   = P_leg[size_t(r) * kBk + k];
                const float ps2v  = P_s2[size_t(r) * kBk + k];
                const float pplv  = P_pv_leg[size_t(r) * kBk + k];
                const float pps2v = P_pv_s2[size_t(r) * kBk + k];
                const float* kr   = &K[size_t(k0 + k) * kD];
                const float* kfr  = &Kf8[size_t(k) * kD];
                const float* vfr  = &Vf8[size_t(k) * kD];
                for (uint32_t d = 0u; d < kD; ++d) {
                    Og[size_t(r) * kD + d]      += pg    * kr[d];
                    Os1[size_t(r) * kD + d]     += ps1v  * kr[d];
                    Oleg[size_t(r) * kD + d]    += plv   * kfr[d];
                    Os2[size_t(r) * kD + d]     += ps2v  * vfr[d];
                    Opv_leg[size_t(r) * kD + d] += pplv  * kfr[d];
                    Opv_s2[size_t(r) * kD + d]  += pps2v * vfr[d];
                }
            }
        }

        online_merge(acc_gold,   Og,      mt_g, lt_g, ps_1,      ones, fin);
        online_merge(acc_s1,     Os1,     mt_f, lt_f, ps_1,      ones, fin);
        online_merge(acc_leg,    Oleg,    mt_f, lt_f, ps_leg,    ones, fin);
        online_merge(acc_s2,     Os2,     mt_f, lt_f, ps_s2,     vgsc, fin);
        online_merge(acc_pv_leg, Opv_leg, mt_g, lt_g, ps_pv_leg, ones, fin);
        online_merge(acc_pv_s2,  Opv_s2,  mt_g, lt_g, ps_s2,     vgsc, fin);
    }

    const double cos_s1     = cosine_similarity(acc_gold.O, acc_s1.O);
    const double cos_leg    = cosine_similarity(acc_gold.O, acc_leg.O);
    const double cos_s2     = cosine_similarity(acc_gold.O, acc_s2.O);
    const double cos_pv_leg = cosine_similarity(acc_gold.O, acc_pv_leg.O);
    const double cos_pv_s2  = cosine_similarity(acc_gold.O, acc_pv_s2.O);
    std::printf("  %-36s  S1=%.6f  LegPV=%.6f  ColScPV=%.6f  (PV-only: Leg=%.6f vs ColSc=%.6f)\n",
                name, cos_s1, cos_leg, cos_s2, cos_pv_leg, cos_pv_s2);
    CHECK(cos_s1 >= 0.9994);
    CHECK(cos_s2 >= 0.9994);
    CHECK(cos_pv_s2 >= 0.9996);
    if (outlier_key_mult >= 40.0f) {
        CHECK(cos_pv_s2 > cos_pv_leg);
    }
}

void run_attended_outlier_stress_test() {
    // Exact subnormal-underflow trap: key 0 is an attended BOS/outlier token (huge norm on a single
    // channel inflating k_scale[0] by 80x, while carrying ~0.35 attention weight alongside 20 normal keys
    // carrying ~0.03 weight each). Legacy k_scale-absorbed FP8_PV inflates p_amax by ~28x, crushing
    // normal weights into FP8_143 subnormals; Col-Scaled FP8_PV keeps P_f8 strictly in [0, 1].
    constexpr uint32_t kM = 32u, kBk = 512u, kD = 512u;
    std::mt19937 rng(9999u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    std::vector<float> K(size_t(kBk) * kD);
    for (uint32_t k = 0u; k < kBk; ++k) {
        for (uint32_t d = 0u; d < kD; ++d) K[size_t(k) * kD + d] = round_to_bf16(norm(rng));
    }
    // Single outlier channel on key 0 (BOS token): 80x spike on d=0 only -> k_scale[0] inflates 80x,
    // while groups 1..7 (dims 64..511) stay completely unaffected in Col-Scaled FP8_PV!
    K[0] = round_to_bf16(80.0f);

    std::vector<float> Kf8(size_t(kBk) * kD), ksc(kBk);
    for (uint32_t k = 0u; k < kBk; ++k) {
        float am = 1e-30f;
        for (uint32_t d = 0u; d < kD; ++d) am = std::max(am, std::fabs(K[size_t(k) * kD + d]));
        ksc[k] = am / 240.0f;
        for (uint32_t d = 0u; d < kD; ++d) {
            Kf8[size_t(k) * kD + d] = quant_dequant_fp8_143_val(K[size_t(k) * kD + d] / ksc[k]);
        }
    }
    std::array<float, 8> vgsc{};
    for (uint32_t g = 0u; g < 8u; ++g) {
        float am = 1e-30f;
        for (uint32_t k = 0u; k < kBk; ++k) {
            for (uint32_t d = g * 64u; d < (g + 1u) * 64u; ++d) am = std::max(am, std::fabs(K[size_t(k) * kD + d]));
        }
        vgsc[g] = am / 240.0f;
    }
    std::vector<float> Vf8(size_t(kBk) * kD);
    for (uint32_t k = 0u; k < kBk; ++k) {
        for (uint32_t d = 0u; d < kD; ++d) {
            Vf8[size_t(k) * kD + d] = quant_dequant_fp8_143_val(K[size_t(k) * kD + d] / vgsc[d >> 6u]);
        }
    }

    // Construct realistic attention weights: peak key has weight 1.0, BOS key 0 has weight 0.35,
    // and 30 semantic keys have weights in [0.005, 0.04].
    std::vector<float> Og(size_t(kM) * kD, 0.0f), Oleg(size_t(kM) * kD, 0.0f), Os2(size_t(kM) * kD, 0.0f);
    for (uint32_t r = 0u; r < kM; ++r) {
        std::vector<float> P(kBk, 0.0f);
        P[0] = 0.35f;
        const uint32_t pk = 10u + r * 8u;
        P[pk] = 1.0f;
        for (uint32_t j = 1u; j <= 32u; ++j) {
            P[(pk + j) % kBk] = 0.006f + 0.001f * float(j);
        }
        float p_amax_leg = 1e-30f;
        for (uint32_t k = 0u; k < kBk; ++k) p_amax_leg = std::max(p_amax_leg, P[k] * ksc[k]);
        const float ps_leg = p_amax_leg / 240.0f;
        const float ps_s2  = 1.0f / 240.0f;
        for (uint32_t k = 0u; k < kBk; ++k) {
            if (P[k] == 0.0f) continue;
            const float pg   = round_to_bf16(P[k]);
            const float pleg = quant_dequant_fp8_143_val((P[k] * ksc[k]) / ps_leg);
            const float ps2  = quant_dequant_fp8_143_val(P[k] * 240.0f);
            for (uint32_t d = 0u; d < kD; ++d) {
                Og[size_t(r) * kD + d]   += pg   * K[size_t(k) * kD + d];
                Oleg[size_t(r) * kD + d] += pleg * Kf8[size_t(k) * kD + d] * ps_leg;
                Os2[size_t(r) * kD + d]  += ps2  * Vf8[size_t(k) * kD + d] * ps_s2 * vgsc[d >> 6u];
            }
        }
    }
    // Check cosine on the 448 non-spike channels (dims 64..511) AND all 512 channels!
    std::vector<float> Og_rest, Oleg_rest, Os2_rest;
    for (uint32_t r = 0u; r < kM; ++r) {
        for (uint32_t d = 64u; d < kD; ++d) {
            Og_rest.push_back(Og[size_t(r) * kD + d]);
            Oleg_rest.push_back(Oleg[size_t(r) * kD + d]);
            Os2_rest.push_back(Os2[size_t(r) * kD + d]);
        }
    }
    const double cos_leg_all  = cosine_similarity(Og, Oleg);
    const double cos_s2_all   = cosine_similarity(Og, Os2);
    const double cos_leg_rest = cosine_similarity(Og_rest, Oleg_rest);
    const double cos_s2_rest  = cosine_similarity(Og_rest, Os2_rest);
    std::printf("  %-36s  All512: Leg=%.6f vs ColSc=%.6f | Dims64..511: Leg=%.6f vs ColSc=%.6f\n",
                "D: Attended BOS 80x Outlier Trap", cos_leg_all, cos_s2_all, cos_leg_rest, cos_s2_rest);
    CHECK(cos_s2_all >= 0.9994);
    CHECK(cos_s2_rest >= 0.9994);
    CHECK(cos_s2_rest > cos_leg_rest);
}

void test_fp8_accuracy() {
    std::printf("=== [4/5] CPU FP8_143 vs BF16 Gold Cosine Similarity (2-Tile Online Merge + Sink) ===\n");
    run_accuracy_scenario("A: Standard MLA + 3x RoPE",           42u,   0.00f,  1.0f, 1.5f, 3.0f);
    run_accuracy_scenario("B: Outlier Keys (3% x 15x spike)",    1337u, 0.03f, 15.0f, 1.5f, 2.0f);
    run_accuracy_scenario("C: Heavy Col-Groups (5x) + Outliers", 2026u, 0.02f, 12.0f, 5.0f, 2.5f);
    run_attended_outlier_stress_test();
}

void test_elf_audit(int argc, char** argv) {
    if (argc < 2) {
        std::printf("=== [5/5] ELF Audit skipped (pass ELF paths as args to run) ===\n");
        return;
    }
    std::printf("=== [5/5] Compiled TPC ELF Hardware Hygiene Audit ===\n");
    for (int i = 1; i < argc; ++i) {
        auto img = ge::load_tpc_elf_text(argv[i], "", /*reject_rodata=*/true);
        if (!img.has_value()) {
            std::fprintf(stderr, "[FAIL] load_tpc_elf_text(%s) failed\n", argv[i]);
        }
        CHECK(img.has_value());
        if (!img.has_value()) continue;
        CHECK(img->raw_size > 0u && img->raw_size < 65536u);
        CHECK(img->rodata_size == 0u && !img->has_unsupported_rodata);
        CHECK(img->special_function_used == 0u);
        std::printf("  %-52s .text=%5u B (<64K) .rodata=%u B meta4=0x%02x small_vlm=%d [PASS]\n",
                    argv[i], img->raw_size, img->rodata_size, unsigned(img->special_function_used),
                    img->small_vlm ? 1 : 0);
    }
}

} // namespace

int main(int argc, char** argv) {
    test_sram_layouts();
    test_mme_compile_and_chain_ecb();
    test_fp8_accuracy();
    test_elf_audit(argc, argv);

    std::printf("========================================================================\n");
    std::printf("dsv41_fp8_mme_attn: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
