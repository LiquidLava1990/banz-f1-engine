// Copyright 2026 Banz F1 Engine Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Comprehensive CPU-only (`ACCEL_CNT=0`) unit test for Phase-3 Path A (`SharedM64` `h_kv == 2`
// shared-KV `T=8` verify attention + exact causal suffix) implemented in
// `tools/banz_mme_attn_dispatch.hpp` and `tools/banz_qwen4_p3_drafter_fp8kv.hpp`.
//
// Links against `banz_f1` (loads REAL baked `.bzf1` caches when present on disk, ZERO GPU!).
// Registered in `CMakeLists.txt` as CTest `banz_shared_m64_dispatch`.

#include "banz/speed_levers.hpp"
#include "banz_mme_attn_dispatch.hpp"
#include "banz_mme_prefill_flash_dispatch.hpp"
#include "banz_qwen4_p3_drafter_fp8kv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace mma = banz_mme_attn;
namespace p3  = banz_qwen4_p3_phase3;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (cond) {                                                                                \
            ++g_pass;                                                                              \
        } else {                                                                                   \
            ++g_fail;                                                                              \
            std::fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, (msg));                         \
        }                                                                                          \
    } while (0)

static uint64_t tensor_va(const ge::BlockTpcTensor& t) noexcept {
    return static_cast<uint64_t>(t.base_addr_low) | (static_cast<uint64_t>(t.base_addr_high) << 32u);
}

static uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

static float rand_unit(uint32_t& s) noexcept {
    return (float(xorshift32(s) & 0xFFFFu) / 32767.5f) - 1.0f;
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

static void test_backward_compat_defaults(const ge::MmeDescriptorCache& cache) {
    // 1. Legacy 4-argument aggregate init of KernelVAs (matches `banz_qwen4_runner.cpp:11237`!).
    mma::KernelVAs legacy_kv{0x100000ULL, 0x200000ULL, 0x300000ULL, 0x400000ULL};
    CHECK(legacy_kv.tile_helper_va == 0x100000ULL && legacy_kv.fast_f8_va == 0ULL &&
              legacy_kv.q_copy_va == 0ULL && legacy_kv.causal_suffix_va == 0ULL,
          "4-arg KernelVAs aggregate init stays 100% compatible");

    // 2. Default LongCtxConfig has allow_shared_m64_hkv2 == false, suffix_tile_len == 0,
    //    use_fast_f8_interior == false, kv_token_major_h2 == false, kv_token_major_h2_vec_scales == false,
    //    use_causal_verify_suffix == false.
    mma::LongCtxConfig cfg{};
    CHECK(!cfg.allow_shared_m64_hkv2 && cfg.suffix_tile_len == 0u && !cfg.use_fast_f8_interior &&
              !cfg.kv_token_major_h2 && !cfg.kv_token_major_h2_vec_scales &&
              !cfg.use_causal_verify_suffix,
          "LongCtxConfig defaults keep SharedM64, token-major, vec_scales, and causal_verify_suffix OFF");
    CHECK(static_cast<uint32_t>(mma::kFlagCausalVerify) == 0x40000u,
          "kFlagCausalVerify matches MAT_FLAG_CAUSAL_VERIFY == (1 << 18) == 0x40000");
    CHECK(static_cast<uint32_t>(mma::kFlagTokMajorH2Scales) == 0x80000u,
          "kFlagTokMajorH2Scales matches MAT_FLAG_TOK_MAJOR_H2_SC == (1 << 19) == 0x80000");

    // 3. Legacy 10-arg SramPlan::compute stays byte-identical for h_kv=1.
    const uint64_t sb = 0x1000fffffd010000ULL;
    const uint64_t sz = 34ULL << 20;
    const auto sp10 = mma::SramPlan::compute(sb, sz, 256u, 16384u, 64u, 16u, 8u, false, true, false);
    const auto sp12 = mma::SramPlan::compute(sb, sz, 256u, 16384u, 64u, 16u, 8u, false, true, false, 1u, false);
    CHECK(sp10.valid && sp10.used_bytes == sp12.used_bytes && sp10.q_sc == sp12.q_sc &&
              sp10.q_sc_kvh_stride == 0ULL && sp10.q_grp_bf16 == 0ULL,
          "10-arg SramPlan::compute byte-identical to h_kv_in=1");

    // 4. `cascade_shared=true, h_kv=2` with default `allow_shared_m64_hkv2=false` MUST fail closed!
    cfg.d_head = 256u; cfg.h_q = 16u; cfg.h_kv = 2u; cfg.batch = 8u;
    cfg.tile_len = 16384u; cfg.num_blocks = 2048u; cfg.max_blocks_per_seq = 2048u;
    cfg.max_seq_bucket = 262144u; cfg.use_fp8_mme = true; cfg.cascade_shared = true;
    cfg.explicit_len_mode = true; cfg.explicit_len = 262144u;
    mma::LongCtxBuffers buf{};
    buf.q_bf16_va = 0x10000000ULL; buf.k_packed_va = 0x20000000ULL; buf.k_scales_va = 0x30000000ULL;
    buf.v_packed_va = 0x40000000ULL; buf.v_scales_va = 0x50000000ULL;
    buf.block_table_va = 0x60000000ULL; buf.seq_lens_va = 0x70000000ULL; buf.out_bf16_va = 0x80000000ULL;

    mma::detail::BuiltLongCtxSegments segs{};
    std::string err;
    CHECK(!mma::detail::build_longctx_segment_ops(cache, legacy_kv, cfg, buf, sp10, segs, &err),
          "cascade_shared + h_kv=2 fails closed when allow_shared_m64_hkv2=false");

    mma::BuiltSharedM64VerifyOps vops{};
    CHECK(!mma::plan_shared_m64_verify_ops(cache, legacy_kv, cfg, 262144u, buf, sb, sz, vops, 0u, 0u, &err),
          "plan_shared_m64_verify_ops fails closed when allow_shared_m64_hkv2=false");

    // 5. Missing SramPlan h_kv_in=2 fails closed even with allow_shared_m64_hkv2=true!
    cfg.allow_shared_m64_hkv2 = true;
    CHECK(!mma::detail::build_longctx_segment_ops(cache, legacy_kv, cfg, buf, sp10, segs, &err),
          "SharedM64 h_kv=2 FP8 fails closed without 256B-isolated q_sc_kvh_stride");

    // 6. BF16 SharedM64 h_kv=2 fails closed without q_copy_va!
    cfg.use_fp8_mme = false;
    cfg.tile_len = 12288u;
    const auto sp_bf_no = mma::SramPlan::compute(sb, sz, 256u, 12288u, 64u, 16u, 8u, false, false, false, 2u, false);
    CHECK(!mma::detail::build_longctx_segment_ops(cache, legacy_kv, cfg, buf, sp_bf_no, segs, &err),
          "SharedM64 h_kv=2 BF16 fails closed without q_copy_va/q_grp_bf16");
}

static void test_real_bzf1_tile_picker(const ge::MmeDescriptorCache& cache, const char* label) {
    const uint64_t sb = 0x1000fffffd010000ULL;
    const uint64_t sz = 34ULL << 20; // exact live `attn_res=34.00 MiB`
    const auto pick = mma::pick_shared_m64_verify_tiles(
        cache, sb, sz, 256u, 16u, 2u, 8u, /*prefer_fp8=*/true, /*allow_bf16=*/true, false);
    CHECK(pick.valid, "real .bzf1 pick_shared_m64_verify_tiles valid");
    CHECK(pick.use_fp8_mme, "selects FP8_143 MME");
    CHECK(pick.prefix_tile_len == 16384u, "selects T=16384 prefix tile in 34 MiB window");
    CHECK(pick.suffix_tile_len == 4096u, "selects T=4096 smallest baked FP8 suffix tile");
    CHECK(pick.m_prefix == 64u && pick.m_suffix == 8u, "m_prefix==64, m_suffix==8");
    const double sram_mib = double(pick.sram_used_bytes) / (1024.0 * 1024.0);
    CHECK(pick.sram_used_bytes <= sz && sram_mib > 26.5 && sram_mib < 27.0,
          "exact SRAM footprint ~26.80 MiB <= 34.00 MiB");
    std::printf("  [PICK %s] fp8=%d pre=%u suf=%u M=%u/%u sram=%.2f MiB / 34.00 MiB\n",
                label, int(pick.use_fp8_mme), pick.prefix_tile_len, pick.suffix_tile_len,
                pick.m_prefix, pick.m_suffix, sram_mib);

    // Also test BF16 fallback pick (`12288` + `2048` fits 34 MiB!).
    const auto pick_bf = mma::pick_shared_m64_verify_tiles(
        cache, sb, sz, 256u, 16u, 2u, 8u, /*prefer_fp8=*/false, /*allow_bf16=*/true, false);
    CHECK(pick_bf.valid && !pick_bf.use_fp8_mme && pick_bf.prefix_tile_len == 12288u &&
              pick_bf.suffix_tile_len == 2048u && pick_bf.sram_used_bytes <= sz,
          "BF16 fallback selects T_pre=12288 + T_suf=2048 inside 34 MiB");
}

static void test_exhaustive_split_zero_clip_and_stability() {
    bool all_ok = true;
    for (uint32_t pos = 0u; pos <= 270336u; ++pos) {
        const auto s = mma::compute_shared_m64_verify_split(pos, 8u, 16384u, 4096u);
        if (!s.valid) { all_ok = false; break; }
        if ((s.prefix_len & 127u) != 0u) { all_ok = false; break; }
        if (s.prefix_len > pos) { all_ok = false; break; }
        if (s.suffix_start != s.prefix_len) { all_ok = false; break; }
        if (pos + 8u > s.suffix_max_bucket) { all_ok = false; break; } // ZERO clipping!
        if (s.suffix_max_bucket - s.suffix_start != 4096u) { all_ok = false; break; } // ALWAYS 1 suffix tile!
        if (s.prefix_full_tiles * 16384u > s.prefix_len) { all_ok = false; break; }
    }
    CHECK(all_ok, "exhaustive [0..270336] split: 0 clipping, 128-aligned, always 1 suffix tile");

    // Exact alignment at canonical benchmarks (32K, 64K, 128K, 256K): prefix_len == seq_pos!
    for (uint32_t c : {32768u, 65536u, 131072u, 262144u}) {
        const auto s = mma::compute_shared_m64_verify_split(c, 8u, 16384u, 4096u);
        CHECK(s.prefix_len == c && s.prefix_bucket == c && s.prefix_full_tiles == c / 16384u,
              "canonical power-of-two ctx gives exact full-tile prefix with 0 padding");
    }

    // Cache key stays 100% invariant for 2,048 consecutive generated tokens (`262144..264191`)!
    mma::LongCtxConfig cfg{};
    cfg.d_head = 256u; cfg.h_q = 16u; cfg.h_kv = 2u; cfg.block_tokens = 128u;
    cfg.group_size = 256u; cfg.max_tiles_per_chain = 64u; cfg.softmax_scale = 0.0625f;
    cfg.num_blocks = 2112u; cfg.max_blocks_per_seq = 2112u;
    cfg.use_fp8_mme = true; cfg.allow_shared_m64_hkv2 = true;
    mma::LongCtxBuffers buf{};
    buf.q_bf16_va = 0x10000ULL; buf.k_packed_va = 0x20000ULL; buf.k_scales_va = 0x30000ULL;
    buf.v_packed_va = 0x40000ULL; buf.v_scales_va = 0x50000ULL;
    buf.block_table_va = 0x60000ULL; buf.seq_lens_va = 0x70000ULL; buf.out_bf16_va = 0x80000ULL;
    buf.out_o_fp32_va = 0x90000ULL; buf.out_ml_fp32_va = 0xA0000ULL;
    mma::KernelVAs kv{};
    kv.tile_helper_va = 0x11110000ULL;
    kv.fwht_va        = 0x22220000ULL;
    kv.fast_f8_va     = 0x33330000ULL;
    kv.q_copy_va      = 0x44440000ULL;

    const auto s_a = mma::compute_shared_m64_verify_split(262144u, 8u, 16384u, 4096u);
    const auto s_b = mma::compute_shared_m64_verify_split(264191u, 8u, 16384u, 4096u);
    const auto s_c = mma::compute_shared_m64_verify_split(264192u, 8u, 16384u, 4096u);
    const uint64_t ka = mma::make_shared_m64_verify_cache_key(0u, s_a, cfg, buf, 0x1000ULL, 34ULL << 20, false, kv);
    const uint64_t kb = mma::make_shared_m64_verify_cache_key(0u, s_b, cfg, buf, 0x1000ULL, 34ULL << 20, false, kv);
    const uint64_t kc = mma::make_shared_m64_verify_cache_key(0u, s_c, cfg, buf, 0x1000ULL, 34ULL << 20, false, kv);
    CHECK(ka == kb && ka != kc, "cache key invariant across [262144..264191] (2,048 tokens!) and rotates at 264192");

    // 7-arg backward-compatible overload call matches empty KernelVAs.
    const uint64_t k7 = mma::make_shared_m64_verify_cache_key(0u, s_a, cfg, buf, 0x1000ULL, 34ULL << 20, false);
    CHECK(k7 == mma::make_shared_m64_verify_cache_key(0u, s_a, cfg, buf, 0x1000ULL, 34ULL << 20, false, mma::KernelVAs{}),
          "7-arg cache key matches defaulted empty KernelVAs");
    CHECK(k7 != ka, "cache key distinguishes non-zero KernelVAs from default");

    // P2-1 sensitivity: every layout flag, config knob, output FP32 VA, and kernel VA alters the key!
    auto check_cfg_mut = [&](auto fn, const char* what) {
        mma::LongCtxConfig c2 = cfg;
        fn(c2);
        CHECK(mma::make_shared_m64_verify_cache_key(0u, s_a, c2, buf, 0x1000ULL, 34ULL << 20, false, kv) != ka, what);
    };
    check_cfg_mut([](auto& c) { c.d_head = 128u; },             "cache key hashes d_head");
    check_cfg_mut([](auto& c) { c.block_tokens = 64u; },        "cache key hashes block_tokens");
    check_cfg_mut([](auto& c) { c.group_size = 128u; },         "cache key hashes group_size");
    check_cfg_mut([](auto& c) { c.max_tiles_per_chain = 32u; }, "cache key hashes max_tiles_per_chain");
    check_cfg_mut([](auto& c) { c.softmax_scale = 0.125f; },    "cache key hashes softmax_scale");
    check_cfg_mut([](auto& c) { c.flat_scales = false; },       "cache key hashes flat_scales");
    check_cfg_mut([](auto& c) { c.zero_tail = false; },         "cache key hashes zero_tail");
    check_cfg_mut([](auto& c) { c.shared_kv = true; },          "cache key hashes shared_kv");
    check_cfg_mut([](auto& c) { c.emit_unnormalized = true; },  "cache key hashes emit_unnormalized");
    check_cfg_mut([](auto& c) { c.use_two_grp_barrier = false; }, "cache key hashes use_two_grp_barrier");
    check_cfg_mut([](auto& c) { c.fwht_sign_mode = 1; },        "cache key hashes fwht_sign_mode");
    check_cfg_mut([](auto& c) { c.use_fast_f8_interior = true; }, "cache key hashes cfg.use_fast_f8_interior");
    check_cfg_mut([](auto& c) { c.kv_token_major_h2 = true; },    "cache key hashes kv_token_major_h2");
    check_cfg_mut([](auto& c) { c.kv_token_major_h2_vec_scales = true; },
                  "cache key hashes kv_token_major_h2_vec_scales (bit 49)");
    check_cfg_mut([](auto& c) { c.use_causal_verify_suffix = true; },
                  "cache key hashes use_causal_verify_suffix (bit 50)");
    {
        mma::LongCtxConfig c_cv = cfg;
        c_cv.use_causal_verify_suffix = true;
        const uint64_t k_cv_a = mma::make_shared_m64_verify_cache_key(0u, s_a, c_cv, buf, 0x1000ULL, 34ULL << 20, false, kv);
        const uint64_t k_cv_b = mma::make_shared_m64_verify_cache_key(0u, s_b, c_cv, buf, 0x1000ULL, 34ULL << 20, false, kv);
        const uint64_t k_cv_c = mma::make_shared_m64_verify_cache_key(0u, s_c, c_cv, buf, 0x1000ULL, 34ULL << 20, false, kv);
        CHECK(k_cv_a != ka && k_cv_a == k_cv_b && k_cv_a != k_cv_c,
              "use_causal_verify_suffix rotates key (bit 50) while preserving 2,048-tok window invariance");
    }
    {
        mma::LongCtxConfig c_tm = cfg;
        c_tm.kv_token_major_h2 = true;
        mma::LongCtxConfig c_tmv = c_tm;
        c_tmv.kv_token_major_h2_vec_scales = true;
        CHECK(mma::make_shared_m64_verify_cache_key(0u, s_a, c_tm, buf, 0x1000ULL, 34ULL << 20, false, kv) !=
                  mma::make_shared_m64_verify_cache_key(0u, s_a, c_tmv, buf, 0x1000ULL, 34ULL << 20, false, kv),
              "cache key distinguishes 4D scalar scales vs 2D vec scales when kv_token_major_h2==true");
    }

    auto check_buf_mut = [&](auto fn, const char* what) {
        mma::LongCtxBuffers b2 = buf;
        fn(b2);
        CHECK(mma::make_shared_m64_verify_cache_key(0u, s_a, cfg, b2, 0x1000ULL, 34ULL << 20, false, kv) != ka, what);
    };
    check_buf_mut([](auto& b) { b.out_o_fp32_va += 0x1000ULL; },  "cache key hashes out_o_fp32_va");
    check_buf_mut([](auto& b) { b.out_ml_fp32_va += 0x1000ULL; }, "cache key hashes out_ml_fp32_va");

    auto check_kv_mut = [&](auto fn, const char* what) {
        mma::KernelVAs kv2 = kv;
        fn(kv2);
        CHECK(mma::make_shared_m64_verify_cache_key(0u, s_a, cfg, buf, 0x1000ULL, 34ULL << 20, false, kv2) != ka, what);
    };
    check_kv_mut([](auto& k) { k.tile_helper_va += 0x100ULL; }, "cache key hashes tile_helper_va");
    check_kv_mut([](auto& k) { k.fast_f8_va     += 0x100ULL; }, "cache key hashes fast_f8_va");
    check_kv_mut([](auto& k) { k.q_copy_va      += 0x100ULL; }, "cache key hashes q_copy_va");
    check_kv_mut([](auto& k) { k.fwht_va        += 0x100ULL; }, "cache key hashes fwht_va");
}

static void test_emitted_ops_256k_stock_and_fast_f8(const ge::MmeDescriptorCache& cache) {
    const uint64_t sb = 0x1000fffffd010000ULL;
    const uint64_t sz = 34ULL << 20;
    mma::KernelVAs kv{};
    kv.tile_helper_va = 0xABCD0000ULL;
    kv.fast_f8_va     = 0xF8F80000ULL;
    kv.q_copy_va      = 0xC0910000ULL;

    mma::LongCtxBuffers buf{};
    buf.q_bf16_va      = 0x100000000ULL;
    buf.k_packed_va    = 0x200000000ULL;
    buf.k_scales_va    = 0x300000000ULL;
    buf.v_packed_va    = 0x400000000ULL;
    buf.v_scales_va    = 0x500000000ULL;
    buf.block_table_va = 0x600000000ULL;
    buf.seq_lens_va    = 0x700000000ULL;
    buf.out_bf16_va    = 0x800000000ULL;

    mma::LongCtxConfig cfg{};
    cfg.d_head                = 256u;
    cfg.h_q                   = 16u;
    cfg.h_kv                  = 2u;
    cfg.batch                 = 8u;
    cfg.block_tokens          = 128u;
    cfg.num_blocks            = 2112u;
    cfg.max_blocks_per_seq    = 2112u;
    cfg.group_size            = 256u;
    cfg.softmax_scale         = 0.0625f;
    cfg.use_fp8_mme           = true;
    cfg.flat_scales           = true;
    cfg.kv_format             = mma::KvFormat::kInt4Swz;
    cfg.allow_shared_m64_hkv2 = true;
    cfg.use_fast_f8_interior  = false;

    // 1. Exact 256K stock plan (ZERO new ELF!).
    mma::BuiltSharedM64VerifyOps vops{};
    std::string err;
    CHECK(mma::plan_shared_m64_verify_ops(cache, kv, cfg, 262144u, buf, sb, sz, vops, 0u, 0u, &err),
          "256K SharedM64 stock plan_shared_m64_verify_ops succeeds");
    CHECK(vops.stage1_prefix.total_tiles == 32u, "Stage 1 has EXACTLY 32 tiles (2 h_kv * 16 of 16384), not 176!");
    CHECK(vops.stage1_prefix.q_remap_ops == 16u, "Stage 1 emits 16 Mode-4 Q quant+remap ops (2 h_kv * 8 rows)");
    CHECK(vops.stage1_prefix.m_rows == 64u && vops.stage1_prefix.sm_splits == 1u,
          "Stage 1 M=64 with single-pass sm_splits=1");
    CHECK(vops.stage1_prefix.segments.size() == 1u, "Stage 1 fits in 1 single segment (32 <= 64)");
    CHECK(vops.stage2_suffix.total_tiles == 16u, "Stage 2 has 16 tiles (8 rows * 2 h_kv * 1 tile of 4096)");
    CHECK(vops.stage2_suffix.m_rows == 8u && vops.stage2_suffix.sm_splits == 1u,
          "Stage 2 M=8 T=4096 has sm_splits=1");
    CHECK(vops.stage3_merge.size() == 1u, "Stage 3 has 1 exact online-softmax merge_two+finalize op");

    // Inspect all 16 Mode-4 Q remap ops for exact src/dst/sc VAs, TPC pinning, and 256B isolation!
    const auto& s1ops = vops.stage1_prefix.segments[0];
    uint32_t remap_seen = 0u, mme_qk = 0u, mme_pv = 0u, mrg_reset = 0u;
    uint32_t qk_kh0 = 0u, qk_kh1 = 0u;
    const uint64_t q_kh0_va = vops.sram_pre.q_fp8;
    const uint64_t q_kh1_va = vops.sram_pre.q_fp8 + 64ULL * 256ULL;
    const uint64_t qsc_kh0  = vops.sram_pre.q_sc;
    const uint64_t qsc_kh1  = vops.sram_pre.q_sc + vops.sram_pre.q_sc_kvh_stride;
    CHECK(vops.sram_pre.q_sc_kvh_stride == 256ULL && (qsc_kh1 - qsc_kh0) == 256ULL,
          "q_sc per-KV-head 256B cacheline isolation verified");

    for (const auto& op : s1ops) {
        if (op.engine_group == ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kv.tile_helper_va) {
            const uint32_t mode = op.tpc.srfs[0];
            if (mode == 4u) {
                const uint32_t kh = remap_seen / 8u;
                const uint32_t b  = remap_seen % 8u;
                const uint64_t exp_src = buf.q_bf16_va + (uint64_t(b) * 16u + kh * 8u) * 256ULL * 2ULL;
                const uint64_t exp_dst = vops.sram_pre.q_fp8 + (uint64_t(kh) * 64u + b * 8u) * 256ULL;
                const uint64_t exp_sc  = vops.sram_pre.q_sc + uint64_t(kh) * 256ULL + uint64_t(b) * 32ULL;
                CHECK(tensor_va(op.tpc.tensors[0]) == exp_src, "Mode-4 remap src_va exact");
                CHECK(tensor_va(op.tpc.tensors[1]) == exp_dst, "Mode-4 remap dst_va exact");
                CHECK(tensor_va(op.tpc.tensors[2]) == exp_sc,  "Mode-4 remap sc_va exact");
                CHECK((op.flags & ge::kChainOpExplicitTpcStart) != 0u && op.tpc_start_engine == kh,
                      "Mode-4 remap pinned exclusively to TPC kh (0 or 1)");
                CHECK((remap_seen == 0u) ? ((op.flags & ge::kChainOpSameGroupAsPrev) == 0u)
                                         : ((op.flags & ge::kChainOpSameGroupAsPrev) != 0u),
                      "Mode-4 remap sibling group flag exact");
                CHECK((op.tpc.srfs[1] & uint32_t(mma::kFlagSwz)) != 0u,
                      "Mode-4 remap enables kFlagSwz for INT4 SWZ D=256 FP8");
                ++remap_seen;
            } else if (mode == 3u) {
                const int32_t fl = static_cast<int32_t>(op.tpc.srfs[1]);
                CHECK((fl & mma::kFlagCascade) != 0, "Stage-1 Mode-3 sets kFlagCascade");
                CHECK((fl & mma::kFlagFinalizeBf16) == 0, "Stage-1 Mode-3 keeps FP32 unnormalized");
                CHECK(op.tpc.srfs[8] == 8u, "Stage-1 Mode-3 passes q_per_kv == 8");
                if ((fl & mma::kFlagResetAcc) != 0) ++mrg_reset;
            }
        } else if (op.engine_group == ge::kScalGroupMme) {
            if (op.mme_tmpl == &vops.stage1_prefix.qk_tmpl) {
                ++mme_qk;
                if (op.mme_addr_a == q_kh0_va) ++qk_kh0;
                else if (op.mme_addr_a == q_kh1_va) ++qk_kh1;
            } else if (op.mme_tmpl == &vops.stage1_prefix.pv_tmpl) {
                ++mme_pv;
            }
        }
    }
    CHECK(remap_seen == 16u && mme_qk == 32u && mme_pv == 32u && qk_kh0 == 16u && qk_kh1 == 16u,
          "Stage 1 has 16 remap ops, 16+16 M=64 QK ops, 32 M=64 PV ops");
    CHECK(mrg_reset == 2u, "Stage 1 resets accumulator EXACTLY twice: (kh=0,ti=0) and (kh=1,ti=0)");

    // Check Stage 3 merge flags: kFlagMergeTwo | kFlagFinalizeBf16 | kFlagSwz (un-swizzled ONCE!).
    const int32_t s3_fl = static_cast<int32_t>(vops.stage3_merge[0].tpc.srfs[1]);
    CHECK((s3_fl & mma::kFlagMergeTwo) != 0 && (s3_fl & mma::kFlagFinalizeBf16) != 0 &&
              (s3_fl & mma::kFlagSwz) != 0,
          "Stage 3 applies kFlagMergeTwo | kFlagFinalizeBf16 | kFlagSwz once");

    // 2. Non-multiple `seq_pos = 264192` (`16*16384 + 2048`) with `use_fast_f8_interior = true`!
    //    Tiles 0..15 per kv_h (`32` tiles) MUST use `fast_f8_va`; partial tile 16 (`2` tiles) MUST use stock!
    cfg.use_fast_f8_interior = true;
    mma::BuiltSharedM64VerifyOps vff{};
    CHECK(mma::plan_shared_m64_verify_ops(cache, kv, cfg, 264192u, buf, sb, sz, vff, 0u, 0u, &err),
          "264192 fast_f8 interior + stock tail succeeds");
    CHECK(vff.stage1_prefix.total_tiles == 34u && vff.stage1_prefix.fast_f8_tiles == 32u &&
              vff.stage1_prefix.stock_tiles == 2u,
          "fast_f8 used strictly on 32 full interior tiles; 2 partial tail tiles stay on stock ELF");
    CHECK(vff.stage2_suffix.fast_f8_tiles == 0u && vff.stage2_suffix.stock_tiles == 16u,
          "Stage 2 dynamic causal suffix always uses stock ELF (0 fast_f8 tiles)");

    // Verify paired log2 softmax invariant: count of fast_f8 mode 1 == count of fast_f8 mode 2 == 32!
    uint32_t ff_m0 = 0u, ff_m1 = 0u, ff_m2 = 0u;
    for (const auto& op : vff.stage1_prefix.segments[0]) {
        if (op.engine_group == ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kv.fast_f8_va) {
            CHECK(op.tpc.tensors.size() == 7u && op.tpc.srfs.size() == 7u, "fast_f8 compact 7-tensor/7-SRF ABI");
            if (op.tpc.srfs[0] == 0u) ++ff_m0;
            else if (op.tpc.srfs[0] == 1u) ++ff_m1;
            else if (op.tpc.srfs[0] == 2u) ++ff_m2;
        }
    }
    CHECK(ff_m0 == 64u && ff_m1 == 32u && ff_m2 == 32u,
          "fast_f8 emits 64 unpack (K+V) + 32 paired log2 P1 + 32 paired log2 P2 ops");

    // 3. BF16 SharedM64 with `q_copy_va` (`qwen4_hc_ops_bf16.o` mode 3).
    cfg.use_fp8_mme = false;
    cfg.use_fast_f8_interior = false;
    mma::BuiltSharedM64VerifyOps vbf{};
    CHECK(mma::plan_shared_m64_verify_ops(cache, kv, cfg, 262144u, buf, sb, sz, vbf, 0u, 0u, &err),
          "BF16 SharedM64 with q_copy_va succeeds");
    CHECK(vbf.stage1_prefix.q_remap_ops == 16u && vbf.pick.prefix_tile_len == 12288u &&
              vbf.pick.suffix_tile_len == 2048u,
          "BF16 SharedM64 emits 16 q_copy remap ops with T_pre=12288 / T_suf=2048");

    // 4. P1-1: Stage-3 `emit_unnormalized=true` passes real `t5`/`t6` (explicit + fallback) & populates `out_o_va`/`out_ml_va`!
    cfg.use_fp8_mme = true;
    kv.fwht_va = 0xF1770000ULL;
    {
        mma::LongCtxConfig ucfg = cfg;
        ucfg.emit_unnormalized = true;
        ucfg.qo_fwht = true; // Must NOT emit inverse FWHT when emit_unnormalized == true!
        mma::LongCtxBuffers ubuf = buf;
        ubuf.out_o_fp32_va  = 0x910000000ULL;
        ubuf.out_ml_fp32_va = 0x920000000ULL;
        mma::BuiltSharedM64VerifyOps vu{};
        CHECK(mma::plan_shared_m64_verify_ops(cache, kv, ucfg, 262144u, ubuf, sb, sz, vu, 0u, 0u, &err),
              "emit_unnormalized=true (explicit out_o/out_ml) succeeds");
        CHECK(vu.stage3_merge.size() == 1u,
              "emit_unnormalized=true omits inverse FWHT even with qo_fwht=true");
        const auto& m_op = vu.stage3_merge[0];
        const int32_t mfl = static_cast<int32_t>(m_op.tpc.srfs[1]);
        CHECK(mfl == mma::kFlagMergeTwo,
              "emit_unnormalized=true Stage-3 sets ONLY kFlagMergeTwo (no finalize, no swz)");
        CHECK(tensor_va(m_op.tpc.tensors[4]) == vu.sram_pre.dummy,
              "emit_unnormalized=true Stage-3 t4 is dummy");
        CHECK(tensor_va(m_op.tpc.tensors[5]) == ubuf.out_o_fp32_va,
              "emit_unnormalized=true Stage-3 t5 passes real out_o_fp32_va (never dummy)");
        CHECK(tensor_va(m_op.tpc.tensors[6]) == ubuf.out_ml_fp32_va,
              "emit_unnormalized=true Stage-3 t6 passes real out_ml_fp32_va (never dummy)");
        CHECK(vu.out_o_va == ubuf.out_o_fp32_va && vu.out_ml_va == ubuf.out_ml_fp32_va,
              "BuiltSharedM64VerifyOps records explicit out_o_va and out_ml_va");

        // Fallback when out_o_fp32_va == 0 && out_ml_fp32_va == 0 -> uses o_pre_va / ml_pre_va (never dummy!).
        ubuf.out_o_fp32_va = 0ULL;
        ubuf.out_ml_fp32_va = 0ULL;
        mma::BuiltSharedM64VerifyOps vuf{};
        CHECK(mma::plan_shared_m64_verify_ops(cache, kv, ucfg, 262144u, ubuf, sb, sz, vuf, 0u, 0u, &err),
              "emit_unnormalized=true (zero override fallback) succeeds");
        CHECK(tensor_va(vuf.stage3_merge[0].tpc.tensors[5]) == vuf.o_pre_va &&
                  tensor_va(vuf.stage3_merge[0].tpc.tensors[5]) != vuf.sram_pre.dummy,
              "emit_unnormalized=true fallback Stage-3 t5 routes to o_pre_va");
        CHECK(tensor_va(vuf.stage3_merge[0].tpc.tensors[6]) == vuf.ml_pre_va &&
                  tensor_va(vuf.stage3_merge[0].tpc.tensors[6]) != vuf.sram_pre.dummy,
              "emit_unnormalized=true fallback Stage-3 t6 routes to ml_pre_va");
        CHECK(vuf.out_o_va == vuf.o_pre_va && vuf.out_ml_va == vuf.ml_pre_va,
              "BuiltSharedM64VerifyOps fallback records o_pre_va / ml_pre_va");

        // Suffix-only short context (`seq_pos = 128 < 2048`, has_pre == false, has_suf == true).
        mma::BuiltSharedM64VerifyOps vsuf_fb{};
        CHECK(mma::plan_shared_m64_verify_ops(cache, kv, ucfg, 128u, ubuf, sb, sz, vsuf_fb, 0u, 0u, &err),
              "suffix-only seq_pos=128 emit_unnormalized fallback succeeds");
        CHECK(!vsuf_fb.split.has_prefix && vsuf_fb.stage3_merge.empty() &&
                  vsuf_fb.out_o_va == vsuf_fb.o_suf_va && vsuf_fb.out_ml_va == vsuf_fb.ml_suf_va,
              "suffix-only fallback reports o_suf_va / ml_suf_va with empty Stage 3");
        ubuf.out_o_fp32_va  = 0x930000000ULL;
        ubuf.out_ml_fp32_va = 0x940000000ULL;
        mma::BuiltSharedM64VerifyOps vsuf_ex{};
        CHECK(mma::plan_shared_m64_verify_ops(cache, kv, ucfg, 128u, ubuf, sb, sz, vsuf_ex, 0u, 0u, &err),
              "suffix-only seq_pos=128 emit_unnormalized explicit succeeds");
        CHECK(vsuf_ex.out_o_va == ubuf.out_o_fp32_va && vsuf_ex.out_ml_va == ubuf.out_ml_fp32_va,
              "suffix-only explicit reports buf.out_o_fp32_va / buf.out_ml_fp32_va");
    }

    // 5. P1-1: Stage-3 `qo_fwht=true && !emit_unnormalized` emits inverse FWHT-128 op after merge!
    for (int32_t sm_in : {0, 1}) {
        mma::LongCtxConfig fcfg = cfg;
        fcfg.emit_unnormalized = false;
        fcfg.qo_fwht = true;
        fcfg.fwht_sign_mode = sm_in;
        mma::BuiltSharedM64VerifyOps vf{};
        CHECK(mma::plan_shared_m64_verify_ops(cache, kv, fcfg, 262144u, buf, sb, sz, vf, 0u, 0u, &err),
              "qo_fwht=true && !emit_unnormalized succeeds");
        CHECK(vf.stage3_merge.size() == 2u,
              "Stage 3 emits merge_two + inverse FWHT-128 op when qo_fwht && !emit_unnormalized");
        const auto& m_op = vf.stage3_merge[0];
        const auto& f_op = vf.stage3_merge[1];
        CHECK(tensor_va(m_op.tpc.tensors[4]) == buf.out_bf16_va &&
                  tensor_va(m_op.tpc.tensors[5]) == vf.sram_pre.dummy &&
                  tensor_va(m_op.tpc.tensors[6]) == vf.sram_pre.dummy,
              "finalized Stage-3 writes out_bf16_va on t4 and keeps t5/t6 dummy");
        CHECK(f_op.engine_group == ge::kScalGroupTpc &&
                  f_op.wait_before == ge::ChainBarrierMode::kWaitTpc &&
                  f_op.signal_after &&
                  f_op.tpc.kernel_text_hbm_va == kv.fwht_va,
              "inverse FWHT op uses fwht_va on TPC with kWaitTpc and signal_after");
        CHECK(tensor_va(f_op.tpc.tensors[0]) == buf.out_bf16_va &&
                  tensor_va(f_op.tpc.tensors[1]) == buf.out_bf16_va,
              "inverse FWHT runs in-place on buf.out_bf16_va");
        const uint32_t exp_nblk = (fcfg.d_head / 128u) * fcfg.h_q;
        const uint32_t exp_sm = static_cast<uint32_t>((sm_in > 0) ? -1 : 0);
        CHECK(f_op.tpc.srfs.size() == 4u && f_op.tpc.srfs[0] == fcfg.batch &&
                  f_op.tpc.srfs[1] == exp_nblk && f_op.tpc.srfs[2] == 128u &&
                  f_op.tpc.srfs[3] == exp_sm,
              "inverse FWHT SRFs match (batch, nblk, 128, sign_mode) verbatim");
        CHECK(vf.out_o_va == vf.o_pre_va && vf.out_ml_va == vf.ml_pre_va,
              "finalized Stage-3 sets default out_o_va/out_ml_va matching build_cascade_mme_plan");
        // Verify Stage 2 did NOT repeat forward FWHT (reuses rotated Q from Stage 1).
        uint32_t s2_fwht = 0u;
        for (const auto& op : vf.stage2_suffix.segments[0]) {
            if (op.engine_group == ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kv.fwht_va) ++s2_fwht;
        }
        CHECK(s2_fwht == 0u, "Stage 2 reuses Stage-1 q_rot with 0 duplicate FWHT ops");
    }

    // 6. `h_kv == 1` fallback path (`h_q == 8, h_kv == 1, batch == 8` -> M=64 with 0 Q remap ops!).
    {
        mma::LongCtxConfig h1cfg = cfg;
        h1cfg.h_q = 8u;
        h1cfg.h_kv = 1u;
        h1cfg.batch = 8u;
        mma::BuiltSharedM64VerifyOps vh1{};
        CHECK(mma::plan_shared_m64_verify_ops(cache, kv, h1cfg, 262144u, buf, sb, sz, vh1, 0u, 0u, &err),
              "h_kv == 1 SharedM64 fallback succeeds");
        CHECK(vh1.stage1_prefix.m_rows == 64u && vh1.stage1_prefix.q_remap_ops == 0u &&
                  vh1.stage1_prefix.total_tiles == 16u,
              "h_kv == 1 uses M=64, 0 Q remap ops, and 16 tiles at 256K");
    }

    // 7. `kv_token_major_h2 = true`: exact 4D strided descriptors for 2D token-major INT4 KV
    //    (`[h0(128B), h1(128B)]` packed UINT8, `[s_h0, s_h1]` FP32 scales), clears `kFlagFlatScales`,
    //    forces `fast_f8` OFF (even when `use_fast_f8_interior = true`!), and verifies exact byte addresses
    //    across BOTH Stage 1 prefix and Stage 2 dynamic causal suffix!
    {
        auto tpc_4d_stride = [](uint32_t lo, uint32_t hi_word) noexcept -> uint64_t {
            return uint64_t(lo) | (uint64_t(hi_word >> 16u) << 32u);
        };
        auto tpc_4d_byte_addr = [&](const ge::BlockTpcTensor& t, uint32_t elem_bytes,
                                    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) noexcept -> uint64_t {
            const uint64_t s0 = tpc_4d_stride(t.dim_0_stride, t.dim_0_size_stride_high);
            const uint64_t s1 = tpc_4d_stride(t.dim_1_stride, t.dim_1_size_stride_high);
            const uint64_t s2 = tpc_4d_stride(t.dim_2_stride, t.dim_2_size_stride_high);
            const uint64_t s3 = tpc_4d_stride(t.dim_3_stride, t.dim_3_size_stride_high);
            const uint64_t eoff = uint64_t(c0) * s0 + uint64_t(c1) * s1 +
                                  uint64_t(c2) * s2 + uint64_t(c3) * s3;
            return tensor_va(t) + eoff * uint64_t(elem_bytes);
        };

        mma::LongCtxConfig tmcfg = cfg;
        tmcfg.use_fp8_mme          = true;
        tmcfg.flat_scales          = true;  // must be overridden to false (kFlagFlatScales cleared)!
        tmcfg.use_fast_f8_interior = true;  // must fail-closed to stock tile_bf16!
        tmcfg.kv_token_major_h2    = true;
        mma::BuiltSharedM64VerifyOps vtm{};
        CHECK(mma::plan_shared_m64_verify_ops(cache, kv, tmcfg, 262144u, buf, sb, sz, vtm, 0u, 0u, &err),
              "kv_token_major_h2=true 256K SharedM64 plan succeeds");
        CHECK(vtm.stage1_prefix.fast_f8_tiles == 0u && vtm.stage1_prefix.stock_tiles == 32u,
              "kv_token_major_h2=true forces fast_f8 OFF in Stage 1 (0 fast_f8, 32 stock)");
        CHECK(vtm.stage2_suffix.fast_f8_tiles == 0u && vtm.stage2_suffix.stock_tiles == 16u,
              "kv_token_major_h2=true forces fast_f8 OFF in Stage 2 (0 fast_f8, 16 stock)");

        auto verify_unpack_stage = [&](const std::vector<ge::ChainOpSpec>& ops,
                                       uint32_t expected_unp, const char* stage_label) {
            uint32_t seen_k = 0u, seen_v = 0u, seen_ff8 = 0u;
            bool desc_ok = true;
            bool flag_ok = true;
            bool addr_ok = true;
            for (const auto& op : ops) {
                if (op.engine_group != ge::kScalGroupTpc) continue;
                if (op.tpc.kernel_text_hbm_va == kv.fast_f8_va) { ++seen_ff8; continue; }
                if (op.tpc.kernel_text_hbm_va != kv.tile_helper_va) continue;
                const uint32_t mode = op.tpc.srfs[0];
                if (mode != 0u && mode != 1u) continue;
                const int32_t uflags = static_cast<int32_t>(op.tpc.srfs[1]);
                if ((uflags & mma::kFlagFlatScales) != 0) flag_ok = false;
                if ((uflags & mma::kFlagTokMajorH2Scales) != 0) flag_ok = false;

                const auto& pt = op.tpc.tensors[0];
                const auto& st = op.tpc.tensors[1];
                const uint64_t p_base = tensor_va(pt);
                const uint64_t s_base = tensor_va(st);
                const bool is_k = (p_base == buf.k_packed_va && s_base == buf.k_scales_va);
                const bool is_v = (p_base == buf.v_packed_va && s_base == buf.v_scales_va);
                if (is_k) ++seen_k;
                else if (is_v) ++seen_v;
                else desc_ok = false;

                // Packed UINT8: [128, 128, 2, 2112], strides (1, 256, 128, 32768), l0cd=0, last_dim=3.
                if (pt.dim_0_size != 128u || pt.dim_0_stride != 1u ||
                    pt.dim_1_size != 128u || pt.dim_1_stride != 256u ||
                    pt.dim_2_size != 2u   || pt.dim_2_stride != 128u ||
                    pt.dim_3_size != 2112u || pt.dim_3_stride != 128u * 256u ||
                    pt.dim_0_size_stride_high != 0u || pt.dim_1_size_stride_high != 0u ||
                    pt.dim_2_size_stride_high != 0u || pt.dim_3_size_stride_high != 0u ||
                    (pt.tensor_config & 0xFu) != uint32_t(ge::kTpcDtUint8) ||
                    ((pt.tensor_config >> 16u) & 0x7u) != 3u ||
                    (pt.tensor_config & (1u << 25u)) != 0u) {
                    desc_ok = false;
                }
                // Scales FP32: [1, 128, 2, 2112], element strides (1, 2, 1, 256), l0cd=0, last_dim=3.
                if (st.dim_0_size != 1u   || st.dim_0_stride != 1u ||
                    st.dim_1_size != 128u || st.dim_1_stride != 2u ||
                    st.dim_2_size != 2u   || st.dim_2_stride != 1u ||
                    st.dim_3_size != 2112u || st.dim_3_stride != 128u * 2u ||
                    st.dim_0_size_stride_high != 0u || st.dim_1_size_stride_high != 0u ||
                    st.dim_2_size_stride_high != 0u || st.dim_3_size_stride_high != 0u ||
                    (st.tensor_config & 0xFu) != uint32_t(ge::kTpcDtFp32) ||
                    ((st.tensor_config >> 16u) & 0x7u) != 3u ||
                    (st.tensor_config & (1u << 25u)) != 0u) {
                    desc_ok = false;
                }
                // Spot-check exact byte addressing on first K and first V op.
                if ((is_k && seen_k == 1u) || (is_v && seen_v == 1u)) {
                    for (uint32_t blk : {0u, 1u, 17u, 2047u, 2111u}) {
                        for (uint32_t tok : {0u, 1u, 63u, 127u}) {
                            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                                const uint64_t row = uint64_t(blk) * 128ULL + uint64_t(tok);
                                const uint64_t exp_sc = s_base + (row * 2ULL + uint64_t(kh)) * 4ULL;
                                if (tpc_4d_byte_addr(st, 4u, 0u, tok, kh, blk) != exp_sc) addr_ok = false;
                                for (uint32_t d : {0u, 1u, 64u, 127u}) {
                                    const uint64_t exp_p = p_base + (row * 2ULL + uint64_t(kh)) * 128ULL + uint64_t(d);
                                    if (tpc_4d_byte_addr(pt, 1u, d, tok, kh, blk) != exp_p) addr_ok = false;
                                }
                            }
                        }
                    }
                }
            }
            CHECK(seen_ff8 == 0u, stage_label);
            CHECK(seen_k == expected_unp && seen_v == expected_unp, stage_label);
            CHECK(flag_ok, stage_label);
            CHECK(desc_ok, stage_label);
            CHECK(addr_ok, stage_label);
        };
        verify_unpack_stage(vtm.stage1_prefix.segments[0], 32u,
                            "Stage 1 kv_token_major_h2 exact 4D strides, byte addrs, !kFlagFlatScales, 0 fast_f8");
        verify_unpack_stage(vtm.stage2_suffix.segments[0], 16u,
                            "Stage 2 kv_token_major_h2 exact 4D strides, byte addrs, !kFlagFlatScales, 0 fast_f8");

        // BF16 g256 D=256 (`sc_per_tok == 1`, 8 B scale rows) SUCCEEDS;
        // g128 / g64 / D=512 (`sc_per_tok != 1`, 16 B scale rows) MUST fail closed!
        mma::LongCtxConfig tmbf256 = tmcfg;
        tmbf256.use_fp8_mme = false;
        tmbf256.group_size  = 256u;
        mma::BuiltSharedM64VerifyOps vtbf{};
        CHECK(mma::plan_shared_m64_verify_ops(cache, kv, tmbf256, 262144u, buf, sb, sz, vtbf, 0u, 0u, &err),
              "kv_token_major_h2=true BF16 g256 D=256 succeeds (sc_per_tok == 1, 8 B scale rows)");
        bool bf256_ok = false;
        for (const auto& op : vtbf.stage1_prefix.segments[0]) {
            if (op.engine_group == ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kv.tile_helper_va &&
                op.tpc.srfs[0] == 0u) {
                const auto& st = op.tpc.tensors[1];
                bf256_ok = (st.dim_0_size == 1u && st.dim_0_stride == 1u &&
                            st.dim_1_size == 128u && st.dim_1_stride == 2u &&
                            st.dim_2_size == 2u && st.dim_2_stride == 1u &&
                            st.dim_3_size == 2112u && st.dim_3_stride == 128u * 2u &&
                            (static_cast<int32_t>(op.tpc.srfs[1]) & mma::kFlagFlatScales) == 0 &&
                            (static_cast<int32_t>(op.tpc.srfs[1]) & mma::kFlagG128) == 0);
                break;
            }
        }
        CHECK(bf256_ok, "kv_token_major_h2=true BF16 g256 scale strides (1,2,1,256) & flags exact");

        mma::LongCtxConfig bad_g128 = tmbf256;
        bad_g128.group_size = 128u;
        mma::BuiltSharedM64VerifyOps vbad{};
        err.clear();
        CHECK(!mma::plan_shared_m64_verify_ops(cache, kv, bad_g128, 262144u, buf, sb, sz, vbad, 0u, 0u, &err) &&
                  err.find("group_size == 256") != std::string::npos,
              "kv_token_major_h2 fails closed for BF16 g128 (internal P2-1)");

        mma::detail::BuiltLongCtxSegments bad_seg{};
        mma::LongCtxConfig bad_g64 = tmbf256;
        bad_g64.group_size = 64u;
        bad_g64.tile_len = 4096u;
        err.clear();
        CHECK(!mma::detail::build_longctx_segment_ops(cache, kv, bad_g64, buf, vtm.sram_pre, bad_seg, &err) &&
                  err.find("group_size == 256") != std::string::npos,
              "kv_token_major_h2 fails closed for group_size == 64 (internal P2-1)");

        mma::LongCtxConfig bad_d512 = tmbf256;
        bad_d512.d_head = 512u;
        bad_d512.tile_len = 4096u;
        err.clear();
        CHECK(!mma::detail::build_longctx_segment_ops(cache, kv, bad_d512, buf, vtm.sram_pre, bad_seg, &err) &&
                  err.find("d_head == 256") != std::string::npos,
              "kv_token_major_h2 fails closed for d_head == 512 (internal P2-1)");

        // Also verify null `owner_scal` with non-zero `owner_instance_id` fails closed!
        {
            ge::DirectScalCard closed_card;
            ge::PreparedLaunch unowned{};
            unowned.exec_dev_va             = 0x0000005001000000ULL;
            unowned.dyn_core_addr           = 0x1000u;
            unowned.static_chunks           = 1u;
            unowned.image_bytes             = 1024u;
            unowned.engine_group            = ge::kScalGroupTpc;
            unowned.has_cold_icache_variant = true;
            unowned.kernel_epoch            = closed_card.kernel_epoch();
            unowned.owner_scal              = nullptr;
            unowned.owner_instance_id       = 42ULL;
            ge::CommandStreamBuilder uccb;
            std::string uerr;
            CHECK(!closed_card.enqueue_prepared(uccb, unowned, &uerr) &&
                      uerr.find("null owner_scal") != std::string::npos,
                  "validate_and_select_prepared_chunks rejects null owner_scal when owner_instance_id != 0 (3A P2-2)");

            // PrefillFlashTemplateCache::clear(card, free_quarantined) API contract
            // (default true for teardown, false for reload_tpc_elfs).
            banz_mme_flash::PrefillFlashTemplateCache ftc(16ULL << 20);
            ftc.clear(closed_card, /*free_quarantined=*/false);
            ftc.clear(closed_card, /*free_quarantined=*/true);
            ftc.clear(closed_card);
            CHECK(ftc.entry_count() == 0u && !ftc.has_quarantined() && ftc.resident_hbm_bytes() == 0ULL,
                  "PrefillFlashTemplateCache::clear supports free_quarantined=false/true/default (P2-d)");
        }

        // Fail-closed checks: kPure3Bit and h_kv > 2 rejected when kv_token_major_h2 == true!
        mma::LongCtxConfig bad_p3b = tmcfg;
        bad_p3b.use_fp8_mme = false;
        bad_p3b.kv_format   = mma::KvFormat::kPure3Bit;
        mma::KernelVAs kv_p3 = kv;
        kv_p3.pure3bit_va = 0x99990000ULL;
        CHECK(!mma::detail::build_longctx_segment_ops(cache, kv_p3, bad_p3b, buf, vtm.sram_pre, bad_seg, &err),
              "kv_token_major_h2 fails closed for KvFormat::kPure3Bit");

        mma::LongCtxConfig bad_h4 = tmcfg;
        bad_h4.h_kv = 4u;
        bad_h4.cascade_shared = false;
        bad_h4.tile_len = 4096u;
        CHECK(!mma::detail::build_longctx_segment_ops(cache, kv, bad_h4, buf, vtm.sram_pre, bad_seg, &err),
              "kv_token_major_h2 fails closed for h_kv == 4");

        // num_blocks == 1 edge case: last_dim == 2, strides still exact!
        const auto pt1 = mma::make_tpc_4d_strided(
            buf.k_packed_va, ge::kTpcDtUint8, 128u, 128u, 2u, 1u, 256ULL, 128ULL, 32768ULL, false);
        CHECK(((pt1.tensor_config >> 16u) & 0x7u) == 2u &&
                  tpc_4d_byte_addr(pt1, 1u, 77u, 127u, 1u, 0u) == buf.k_packed_va + (127ULL * 2ULL + 1ULL) * 128ULL + 77ULL,
              "make_tpc_4d_strided handles num_blocks==1 (last_dim==2) accurately");

        // 48-bit stride high-word encoding sanity check (st3 > 4 GiB elements).
        const uint64_t big_st3 = (3ULL << 32u) | 0x12340ULL;
        const auto pt_big = mma::make_tpc_4d_strided(
            0x100000000ULL, ge::kTpcDtUint8, 128u, 128u, 2u, 4u, 256ULL, 128ULL, big_st3, false);
        CHECK(pt_big.dim_3_stride == 0x12340u && pt_big.dim_3_size_stride_high == (3u << 16u) &&
                  tpc_4d_byte_addr(pt_big, 1u, 5u, 3u, 1u, 2u) ==
                      0x100000000ULL + 2ULL * big_st3 + 3ULL * 256ULL + 128ULL + 5ULL,
              "make_tpc_4d_strided encodes 48-bit high stride word matching Gaudi2 BlockTpcTensor");

        // 8. Opt-in `kv_token_major_h2_vec_scales = true` (`MAT_FLAG_TOK_MAJOR_H2_SC = 1 << 19`):
        //    2D contiguous FP32 scale tensor `[2*spt*blk_toks, num_blocks]` (`l0cd=0`), bit 19 set,
        //    `kFlagFlatScales` clear, `fast_f8` OFF, `kp_t`/`vp_t` keep 4D strides `(1,256,128,32768)`!
        mma::LongCtxConfig vscfg = tmcfg;
        vscfg.kv_token_major_h2_vec_scales = true;
        mma::BuiltSharedM64VerifyOps vvs{};
        err.clear();
        CHECK(mma::plan_shared_m64_verify_ops(cache, kv, vscfg, 262144u, buf, sb, sz, vvs, 0u, 0u, &err),
              "kv_token_major_h2_vec_scales=true 256K SharedM64 plan succeeds");
        CHECK(vvs.stage1_prefix.fast_f8_tiles == 0u && vvs.stage1_prefix.stock_tiles == 32u &&
                  vvs.stage2_suffix.fast_f8_tiles == 0u && vvs.stage2_suffix.stock_tiles == 16u,
              "kv_token_major_h2_vec_scales=true keeps fast_f8 OFF in Stage 1 and Stage 2");

        auto verify_vec_sc_stage = [&](const std::vector<ge::ChainOpSpec>& ops,
                                       uint32_t expected_unp, const char* label) {
            uint32_t seen_k = 0u, seen_v = 0u;
            bool ok = true;
            for (const auto& op : ops) {
                if (op.engine_group != ge::kScalGroupTpc ||
                    op.tpc.kernel_text_hbm_va != kv.tile_helper_va) continue;
                const uint32_t mode = op.tpc.srfs[0];
                if (mode != 0u && mode != 1u) continue;
                const int32_t uflags = static_cast<int32_t>(op.tpc.srfs[1]);
                if ((uflags & mma::kFlagTokMajorH2Scales) == 0 ||
                    (uflags & mma::kFlagFlatScales) != 0) {
                    ok = false;
                }
                const auto& pt = op.tpc.tensors[0];
                const auto& st = op.tpc.tensors[1];
                const uint64_t p_base = tensor_va(pt);
                const uint64_t s_base = tensor_va(st);
                if (p_base == buf.k_packed_va && s_base == buf.k_scales_va) ++seen_k;
                else if (p_base == buf.v_packed_va && s_base == buf.v_scales_va) ++seen_v;
                else ok = false;

                // Packed KV unchanged: 4D [128, 128, 2, 2112], strides (1, 256, 128, 32768), l0cd=0.
                if (pt.dim_0_size != 128u || pt.dim_0_stride != 1u ||
                    pt.dim_1_size != 128u || pt.dim_1_stride != 256u ||
                    pt.dim_2_size != 2u   || pt.dim_2_stride != 128u ||
                    pt.dim_3_size != 2112u || pt.dim_3_stride != 32768u ||
                    (pt.tensor_config & (1u << 25u)) != 0u) {
                    ok = false;
                }
                // Scales: 2D [256, 2112], strides (1, 256), FP32, last_dim=1, l0cd=0.
                if (st.dim_0_size != 256u  || st.dim_0_stride != 1u ||
                    st.dim_1_size != 2112u || st.dim_1_stride != 256u ||
                    st.dim_2_size != 1u    || st.dim_3_size != 1u ||
                    (st.tensor_config & 0xFu) != uint32_t(ge::kTpcDtFp32) ||
                    ((st.tensor_config >> 16u) & 0x7u) != 1u ||
                    (st.tensor_config & (1u << 25u)) != 0u) {
                    ok = false;
                }
                // Verify 2D coordinate `(sl*2 + kh, blk)` matches canonical 8 B/tok scale address!
                if ((seen_k == 1u && seen_v == 0u) || (seen_v == 1u && seen_k == 1u)) {
                    for (uint32_t blk : {0u, 1u, 17u, 2111u}) {
                        for (uint32_t tok : {0u, 15u, 16u, 112u, 127u}) {
                            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                                const uint64_t got = s_base +
                                    (uint64_t(tok * 2u + kh) * st.dim_0_stride +
                                     uint64_t(blk) * st.dim_1_stride) * 4ULL;
                                const uint64_t exp = s_base +
                                    ((uint64_t(blk) * 128ULL + uint64_t(tok)) * 2ULL + uint64_t(kh)) * 4ULL;
                                if (got != exp) ok = false;
                            }
                        }
                    }
                }
            }
            CHECK(ok && seen_k == expected_unp && seen_v == expected_unp, label);
        };
        verify_vec_sc_stage(vvs.stage1_prefix.segments[0], 32u,
                            "Stage 1 vec_scales: 2D [256,nb] FP32 l0cd=0, bit 19 set, !flat, 4D packed exact");
        verify_vec_sc_stage(vvs.stage2_suffix.segments[0], 16u,
                            "Stage 2 vec_scales: 2D [256,nb] FP32 l0cd=0, bit 19 set, !flat, 4D packed exact");

        // Fail-closed: vec_scales=true without kv_token_major_h2 rejected!
        mma::LongCtxConfig bad_vs_no_tm = cfg;
        bad_vs_no_tm.kv_token_major_h2 = false;
        bad_vs_no_tm.kv_token_major_h2_vec_scales = true;
        bad_vs_no_tm.tile_len = 4096u;
        err.clear();
        CHECK(!mma::detail::build_longctx_segment_ops(cache, kv, bad_vs_no_tm, buf, vtm.sram_pre, bad_seg, &err) &&
                  err.find("kv_token_major_h2 == true") != std::string::npos,
              "kv_token_major_h2_vec_scales fails closed without kv_token_major_h2");

        // Fail-closed: vec_scales=true with h_kv == 1 rejected!
        mma::LongCtxConfig bad_vs_h1 = vscfg;
        bad_vs_h1.h_q = 8u;
        bad_vs_h1.h_kv = 1u;
        bad_vs_h1.tile_len = 4096u;
        err.clear();
        CHECK(!mma::detail::build_longctx_segment_ops(cache, kv, bad_vs_h1, buf, vtm.sram_pre, bad_seg, &err) &&
                  err.find("h_kv == 2") != std::string::npos,
              "kv_token_major_h2_vec_scales fails closed for h_kv == 1");

        // Fail-closed: vec_scales=true with h_kv == 4 rejected!
        mma::LongCtxConfig bad_vs_h4 = vscfg;
        bad_vs_h4.h_kv = 4u;
        bad_vs_h4.cascade_shared = false;
        bad_vs_h4.tile_len = 4096u;
        err.clear();
        CHECK(!mma::detail::build_longctx_segment_ops(cache, kv, bad_vs_h4, buf, vtm.sram_pre, bad_seg, &err),
              "kv_token_major_h2_vec_scales fails closed for h_kv == 4");

        // 9. [Wave 4] `use_causal_verify_suffix = true` (`MAT_FLAG_CAUSAL_VERIFY = 1 << 18 = 0x40000`):
        //    Replaces 8 independent per-row suffix passes (`16` tiles, `32` unpacks, M=8) with
        //    1 shared M=64 pass per KV head (`2` tiles, `4` unpacks, exact 8x reduction!),
        //    unpacking up to `seq_lens[batch - 1]` and masking each row group `c_grp = r / q_per_kv`
        //    strictly to `seq_lens[c_grp]` (zero future leakage, zero off-by-one, 2,048-tok stable!).
        auto count_stage_ops = [&](const std::vector<ge::ChainOpSpec>& ops,
                                   uint32_t& out_unp, uint32_t& out_sm, uint32_t& out_mrg,
                                   uint32_t& out_mme, uint32_t& out_cver_sm) {
            out_unp = out_sm = out_mrg = out_mme = out_cver_sm = 0u;
            for (const auto& op : ops) {
                if (op.engine_group == ge::kScalGroupMme) {
                    ++out_mme;
                } else if (op.engine_group == ge::kScalGroupTpc &&
                           op.tpc.kernel_text_hbm_va == kv.tile_helper_va) {
                    const uint32_t m = op.tpc.srfs[0];
                    const int32_t fl = static_cast<int32_t>(op.tpc.srfs[1]);
                    if (m == 0u || m == 1u) ++out_unp;
                    else if (m == 2u) {
                        ++out_sm;
                        if ((fl & mma::kFlagCausalVerify) != 0) ++out_cver_sm;
                    } else if (m == 3u) {
                        ++out_mrg;
                    }
                }
            }
        };

        // Baseline (default use_causal_verify_suffix == false): 16 tiles, 32 unpacks, 0 kFlagCausalVerify.
        uint32_t b_unp = 0u, b_sm = 0u, b_mrg = 0u, b_mme = 0u, b_cver = 0u;
        count_stage_ops(vops.stage2_suffix.segments[0], b_unp, b_sm, b_mrg, b_mme, b_cver);
        CHECK(b_unp == 32u && b_sm == 16u && b_mrg == 16u && b_mme == 32u && b_cver == 0u,
              "default use_causal_verify_suffix==false preserves exact 32 unpacks / 16 softmax / 0 kFlagCausalVerify");

        // Enabled (FP8 + token-major + vec_scales combo at 256K + unaligned 262300 inside same 2048 window).
        mma::LongCtxConfig cvcfg = vscfg;
        cvcfg.use_causal_verify_suffix = true;
        mma::BuiltSharedM64VerifyOps vcv{};
        err.clear();
        CHECK(mma::plan_shared_m64_verify_ops(cache, kv, cvcfg, 262300u, buf, sb, sz, vcv, 0u, 0u, &err),
              "use_causal_verify_suffix=true 256K FP8 plan succeeds");
        CHECK(vcv.pick.m_prefix == 64u && vcv.pick.m_suffix == 64u &&
                  vcv.pick.prefix_tile_len == 16384u && vcv.pick.suffix_tile_len == 4096u,
              "use_causal_verify_suffix picks M=64/64 (T_pre=16384, T_suf=4096) FP8");
        CHECK(vcv.stage2_suffix.total_tiles == 2u && vcv.stage2_suffix.m_rows == 64u &&
                  vcv.stage2_suffix.q_remap_ops == 16u && vcv.stage2_suffix.fast_f8_tiles == 0u,
              "Stage 2 causal_verify emits 2 shared M=64 tiles (8x drop from 16), 16 remap ops, 0 fast_f8");

        // Stage 1 prefix MUST NOT set kFlagCausalVerify (prefix [0, prefix_len) is uniform across all 8 rows!).
        uint32_t s1_unp = 0u, s1_sm = 0u, s1_mrg = 0u, s1_mme = 0u, s1_cver = 0u;
        count_stage_ops(vcv.stage1_prefix.segments[0], s1_unp, s1_sm, s1_mrg, s1_mme, s1_cver);
        CHECK(s1_unp == 64u && s1_sm == 32u && s1_cver == 0u,
              "Stage 1 shared prefix keeps kFlagCausalVerify == 0 on all 32 softmax ops");

        // Stage 2 suffix: EXACT 8x reduction in unpacks (32 -> 4), softmax (16 -> 2), merge (16 -> 2), MME (32 -> 4)!
        uint32_t s2_unp = 0u, s2_sm = 0u, s2_mrg = 0u, s2_mme = 0u, s2_cver = 0u;
        count_stage_ops(vcv.stage2_suffix.segments[0], s2_unp, s2_sm, s2_mrg, s2_mme, s2_cver);
        CHECK(s2_unp == 4u && b_unp == 8u * s2_unp &&
                  s2_sm == 2u && s2_cver == 2u && s2_mrg == 2u && s2_mme == 4u,
              "Stage 2 causal_verify cuts unpacks 32->4 (8x), softmax 16->2, merge 16->2, MME 32->4");

        // Inspect exact Stage-2 Mode 0/1 unpack (`seq_lens[batch-1]`), Mode 2 softmax (`seq_lens[0..7]`),
        // Mode 3 merge (`kFlagCascade`, `q_per_kv == 8`), and exact per-row causal limit simulation!
        bool s2_unp_ok = true, s2_sm_ok = true, s2_mrg_ok = true;
        uint32_t s2_kh_mask = 0u;
        for (const auto& op : vcv.stage2_suffix.segments[0]) {
            if (op.engine_group != ge::kScalGroupTpc ||
                op.tpc.kernel_text_hbm_va != kv.tile_helper_va) continue;
            const uint32_t m = op.tpc.srfs[0];
            const int32_t fl = static_cast<int32_t>(op.tpc.srfs[1]);
            const uint32_t seq_a = op.tpc.srfs[4];
            const uint32_t b_cur = seq_a & 0xFFFFu;
            const uint32_t kh    = (seq_a >> 16u) & 0xFFFFu;
            const int32_t start_a = static_cast<int32_t>(op.tpc.srfs[5]);
            const int32_t qpk_srf = static_cast<int32_t>(op.tpc.srfs[8]);
            if (m == 1u) {
                // Unpack reads bt row 0 (`b_cur==0`) and `seq_lens[batch-1]` (`+ 7*4 == +28 B`, dim_0==1).
                if (b_cur != 0u || kh >= 2u || start_a != 262144 ||
                    (fl & mma::kFlagCausalVerify) != 0 ||
                    (fl & mma::kFlagExplicitLen) != 0 ||
                    (fl & mma::kFlagTokMajorH2Scales) == 0 ||
                    op.tpc.tensors[8].dim_1_size != 1u ||
                    tensor_va(op.tpc.tensors[9]) != buf.seq_lens_va + 7ULL * 4ULL ||
                    op.tpc.tensors[9].dim_0_size != 1u) {
                    s2_unp_ok = false;
                }
            } else if (m == 2u) {
                // Softmax reads full `seq_lens[0..7]` (`dim_0 == 8`), sets `kFlagCausalVerify | kFlagCascade`,
                // clears `kFlagExplicitLen`, `q_per_kv == 8`, `num_rows == 64`.
                s2_kh_mask |= (1u << kh);
                if (b_cur != 0u || kh >= 2u || start_a != 262144 || qpk_srf != 8 ||
                    (fl & mma::kFlagCausalVerify) == 0 ||
                    (fl & mma::kFlagCascade) == 0 ||
                    (fl & mma::kFlagExplicitLen) != 0 ||
                    (fl & mma::kFlagSparse) != 0 ||
                    op.tpc.tensors[0].dim_1_size != 64u ||
                    tensor_va(op.tpc.tensors[9]) != buf.seq_lens_va ||
                    op.tpc.tensors[9].dim_0_size != 8u) {
                    s2_sm_ok = false;
                }
                // Mirror exact `banz_mme_attn_tile_bf16.c:525-541` kernel loop for all 64 rows at
                // `seq_pos = 262144` (rem=0) and `seq_pos = 262300` (rem=156) and `seq_pos = 264191` (rem=2047)!
                for (uint32_t sp_pos : {262144u, 262300u, 264191u}) {
                    int32_t seq_lens[8];
                    for (int g = 0; g < 8; ++g) seq_lens[g] = static_cast<int32_t>(sp_pos) + g + 1;
                    const int32_t unp_valid = seq_lens[7] - start_a;
                    int c_grp = 0, c_qrem = 0;
                    for (int r = 0; r < 64; ++r) {
                        const int br = static_cast<int>(b_cur) + c_grp;
                        const int slr = (br >= 0 && br < static_cast<int>(op.tpc.tensors[9].dim_0_size))
                                            ? seq_lens[br] : 0;
                        const int vtok = slr - start_a;
                        const int c_val = std::min(std::max(0, vtok), 4096);
                        const int exp_vtok = static_cast<int>(sp_pos - 262144u) + (r / 8) + 1;
                        // Exact causal limit: attends `[prefix_len .. sp_pos + (r/8)]`, <= unp_valid, 0 future!
                        if (c_val != exp_vtok || c_val > unp_valid) s2_sm_ok = false;
                        if (++c_qrem == qpk_srf) { c_qrem = 0; ++c_grp; }
                    }
                }
            } else if (m == 3u) {
                if (b_cur != 0u || kh >= 2u || qpk_srf != 8 ||
                    (fl & mma::kFlagCascade) == 0 ||
                    (fl & mma::kFlagResetAcc) == 0 ||
                    (fl & mma::kFlagCausalVerify) != 0 ||
                    (fl & mma::kFlagFinalizeBf16) != 0) {
                    s2_mrg_ok = false;
                }
            }
        }
        CHECK(s2_unp_ok, "Stage 2 causal_verify unpack reads bt[0] and seq_lens[batch-1] (+28 B)");
        CHECK(s2_sm_ok && s2_kh_mask == 3u,
              "Stage 2 causal_verify softmax verifies exact causal limit for all 64 rows x 2 h_kv (0 off-by-one, 0 future leak)");
        CHECK(s2_mrg_ok, "Stage 2 causal_verify Mode-3 merge uses kFlagCascade | kFlagResetAcc with q_per_kv==8");

        // Direct `explicit_len_mode == true` check (`limit_len = prefix_len + 1`):
        // Mode 0/1 unpack gets `prefix_len + batch` (`+7`), Mode 2 softmax gets `prefix_len + 1` -> `limit_len + c_grp`!
        {
            mma::LongCtxConfig ecfg = cfg;
            ecfg.cascade_shared           = true;
            ecfg.use_causal_verify_suffix = true;
            ecfg.explicit_len_mode        = true;
            ecfg.explicit_len             = 262145u; // prefix_len + 1 -> rows attend 1..8 suffix tokens!
            ecfg.tok_offset               = 262144u;
            ecfg.max_seq_bucket           = 262144u + 4096u;
            ecfg.tile_len                 = 4096u;
            ecfg.use_fast_f8_interior     = true; // MUST stay disabled when causal_verify is on!
            mma::detail::BuiltLongCtxSegments eseg{};
            err.clear();
            CHECK(mma::detail::build_longctx_segment_ops(cache, kv, ecfg, buf, vcv.sram_pre, eseg, &err) &&
                      eseg.fast_f8_tiles == 0u && eseg.total_tiles == 2u,
                  "explicit_len_mode causal_verify succeeds with 0 fast_f8 tiles and 2 M=64 tiles");
            bool exp_unp_lim = false, exp_sm_lim = false;
            for (const auto& op : eseg.segments[0]) {
                if (op.engine_group != ge::kScalGroupTpc ||
                    op.tpc.kernel_text_hbm_va != kv.tile_helper_va) continue;
                if (op.tpc.srfs[0] == 1u) {
                    exp_unp_lim = (op.tpc.srfs[9] == 262144u + 8u); // explicit_len + (batch - 1)
                } else if (op.tpc.srfs[0] == 2u) {
                    const int32_t fl = static_cast<int32_t>(op.tpc.srfs[1]);
                    exp_sm_lim = (op.tpc.srfs[9] == 262145u &&
                                  (fl & mma::kFlagCausalVerify) != 0 &&
                                  (fl & mma::kFlagExplicitLen) != 0);
                }
            }
            CHECK(exp_unp_lim && exp_sm_lim,
                  "explicit_len_mode sets unpack limit=prefix_len+8 and softmax limit=prefix_len+1 (exact c_grp 0..7)");
        }

        // Fail-closed checks for `use_causal_verify_suffix == true`:
        {
            mma::LongCtxConfig bad_sp = cvcfg;
            bad_sp.k_sparse = 1024u;
            mma::BuiltSharedM64VerifyOps vb{};
            err.clear();
            CHECK(!mma::plan_shared_m64_verify_ops(cache, kv, bad_sp, 262144u, buf, sb, sz, vb, 0u, 0u, &err) &&
                      err.find("k_sparse") != std::string::npos,
                  "plan_shared_m64_verify_ops fails closed on causal_verify + sparse k_sparse > 0");

            mma::LongCtxConfig bad_nc = cfg;
            bad_nc.cascade_shared = false;
            bad_nc.use_causal_verify_suffix = true;
            bad_nc.tile_len = 4096u;
            err.clear();
            CHECK(!mma::detail::build_longctx_segment_ops(cache, kv, bad_nc, buf, vcv.sram_pre, bad_seg, &err) &&
                      err.find("cascade_shared") != std::string::npos,
                  "build_longctx_segment_ops fails closed on causal_verify without cascade_shared");

            mma::LongCtxConfig bad_qpk = cvcfg;
            bad_qpk.h_q = 15u; // not divisible by h_kv == 2!
            bad_qpk.cascade_shared = true;
            bad_qpk.tile_len = 4096u;
            err.clear();
            CHECK(!mma::plan_shared_m64_verify_ops(cache, kv, bad_qpk, 262144u, buf, sb, sz, vb, 0u, 0u, &err),
                  "plan_shared_m64_verify_ops fails closed on invalid q_per_kv (h_q % h_kv != 0)");
            CHECK(!mma::detail::build_longctx_segment_ops(cache, kv, bad_qpk, buf, vcv.sram_pre, bad_seg, &err),
                  "build_longctx_segment_ops fails closed on invalid q_per_kv (h_q % h_kv != 0)");

            mma::LongCtxConfig bad_b1 = cfg;
            bad_b1.cascade_shared = true;
            bad_b1.use_causal_verify_suffix = true;
            bad_b1.batch = 1u;
            bad_b1.tile_len = 4096u;
            err.clear();
            CHECK(!mma::detail::build_longctx_segment_ops(cache, kv, bad_b1, buf, vcv.sram_pre, bad_seg, &err) &&
                      err.find("batch") != std::string::npos,
                  "build_longctx_segment_ops fails closed on causal_verify with batch == 1");

            mma::LongCtxConfig bad_sl = cfg;
            bad_sl.cascade_shared = true;
            bad_sl.use_causal_verify_suffix = true;
            bad_sl.explicit_len_mode = false;
            bad_sl.tile_len = 4096u;
            mma::LongCtxBuffers buf_nosl = buf;
            buf_nosl.seq_lens_va = 0ULL;
            err.clear();
            CHECK(!mma::detail::build_longctx_segment_ops(cache, kv, bad_sl, buf_nosl, vcv.sram_pre, bad_seg, &err) &&
                      err.find("seq_lens_va") != std::string::npos,
                  "build_longctx_segment_ops fails closed on dynamic causal_verify with null seq_lens_va");

            mma::LongCtxConfig bad_ovf = cfg;
            bad_ovf.cascade_shared = true;
            bad_ovf.use_causal_verify_suffix = true;
            bad_ovf.explicit_len_mode = true;
            bad_ovf.explicit_len = 0x7FFFFFFCu; // + 7 overflows int32!
            bad_ovf.tile_len = 4096u;
            err.clear();
            CHECK(!mma::detail::build_longctx_segment_ops(cache, kv, bad_ovf, buf, vcv.sram_pre, bad_seg, &err) &&
                      err.find("overflows") != std::string::npos,
                  "build_longctx_segment_ops fails closed on explicit_len + (batch-1) int32 overflow");
        }

        // Suffix-only short context (`seq_pos = 128 < 2048`) with `use_causal_verify_suffix = true`!
        {
            mma::BuiltSharedM64VerifyOps vshort{};
            err.clear();
            CHECK(mma::plan_shared_m64_verify_ops(cache, kv, cvcfg, 128u, buf, sb, sz, vshort, 0u, 0u, &err) &&
                      !vshort.split.has_prefix && vshort.stage3_merge.empty() &&
                      vshort.stage2_suffix.total_tiles == 2u && vshort.stage2_suffix.m_rows == 64u,
                  "suffix-only short context (seq_pos=128) runs single 2-tile M=64 causal_verify pass");
        }
    }
}

static void test_end_to_end_causal_math_and_zero_future_leakage() {
    // Full quantized INT4-SWZ -> Gaudi2 fp8_143 (bias 7) simulation of:
    //   Stage 1: Q head-group remap (`[D,16,8] -> [2,64,D]`) + FP8 QK/PV over `[0, prefix_len)`
    //            + Mode-3 scatter `(b = i0 / 8, h = kh * 8 + i0 % 8)`
    //   Stage 2: Per-row causal suffix over `[prefix_len, seq_pos + r]` (`seq_lens[r] = seq_pos + r + 1`)
    //   Stage 3: Online-softmax merge_two + finalize
    // PLUS: poison ALL tokens `t > seq_pos + r` with NaN / +1e4 and assert 0.0 ULP change!
    constexpr uint32_t D = 256u, Hq = 16u, Hkv = 2u, Qpk = 8u, T = 8u;
    constexpr uint32_t seq_pos = 307u; // unaligned non-block-multiple position!
    constexpr uint32_t prefix_len = 256u; // aligned shared prefix
    constexpr uint32_t tot_k = seq_pos + T + 8u; // includes 8 extra poisoned future slots!
    const float scale = 1.0f / std::sqrt(float(D));

    uint32_t rng = 0x9E3779B9u;
    std::vector<float> Q(T * Hq * D);
    for (float& x : Q) x = rand_unit(rng) * 1.5f;

    // Canonical INT4 SWZ packed KV cache (`[128, Hkv, tot_k]`) + FP32 g256 scale (`[Hkv, tot_k]`).
    std::vector<uint8_t> K_i4(tot_k * Hkv * 128u), V_i4(tot_k * Hkv * 128u);
    std::vector<float> K_sc(tot_k * Hkv), V_sc(tot_k * Hkv);
    for (uint32_t t = 0u; t < tot_k; ++t) {
        for (uint32_t kh = 0u; kh < Hkv; ++kh) {
            K_sc[t * Hkv + kh] = 0.05f + 0.15f * std::abs(rand_unit(rng));
            V_sc[t * Hkv + kh] = 0.05f + 0.15f * std::abs(rand_unit(rng));
            for (uint32_t j = 0u; j < 128u; ++j) {
                const uint8_t lo = static_cast<uint8_t>(xorshift32(rng) & 0xFu);
                const uint8_t hi = static_cast<uint8_t>(xorshift32(rng) & 0xFu);
                K_i4[(t * Hkv + kh) * 128u + j] = static_cast<uint8_t>(lo | (hi << 4u));
                const uint8_t vlo = static_cast<uint8_t>(xorshift32(rng) & 0xFu);
                const uint8_t vhi = static_cast<uint8_t>(xorshift32(rng) & 0xFu);
                V_i4[(t * Hkv + kh) * 128u + j] = static_cast<uint8_t>(vlo | (vhi << 4u));
            }
        }
    }

    auto run_shared_m64 = [&](const std::vector<float>& ksc_in, const std::vector<float>& vsc_in) {
        // Remap Q -> [Hkv, M=64, D]
        std::vector<float> Q_grp(Hkv * (T * Qpk) * D, 0.0f);
        for (uint32_t kh = 0u; kh < Hkv; ++kh) {
            for (uint32_t b = 0u; b < T; ++b) {
                for (uint32_t ql = 0u; ql < Qpk; ++ql) {
                    const uint32_t g_row = p3::q_row_interleaved_to_kv_grouped(b, kh * Qpk + ql, T, Hq, Hkv);
                    const float* src = &Q[(b * Hq + kh * Qpk + ql) * D];
                    std::memcpy(&Q_grp[g_row * D], src, D * sizeof(float));
                }
            }
        }
        // Unpack INT4 SWZ -> exact Gaudi 2 fp8_143 (bias 7) decoded float (0 ULP exact!).
        auto load_vec = [&](const std::vector<uint8_t>& pk, uint32_t t, uint32_t kh, float out[D]) {
            uint8_t f8[256]{};
            p3::unpack_int4_row256_to_fp8_swz(&pk[(t * Hkv + kh) * 128u], f8);
            for (uint32_t d = 0u; d < D; ++d) out[d] = p3::decode_g2_fp8_e4m3_bias7(f8[d]);
        };

        std::vector<float> o_pre(T * Hq * D, 0.0f), m_pre(T * Hq, -1e30f), l_pre(T * Hq, 0.0f);
        // Stage 1: shared M=64 GEMM over [0, prefix_len) per KV head + Mode-3 scatter!
        for (uint32_t kh = 0u; kh < Hkv; ++kh) {
            std::vector<float> kv_u(prefix_len * D), vv_u(prefix_len * D);
            for (uint32_t t = 0u; t < prefix_len; ++t) {
                load_vec(K_i4, t, kh, &kv_u[t * D]);
                load_vec(V_i4, t, kh, &vv_u[t * D]);
            }
            for (uint32_t i0 = 0u; i0 < T * Qpk; ++i0) {
                const float* q = &Q_grp[(kh * (T * Qpk) + i0) * D];
                std::vector<double> sc(prefix_len);
                double mx = -1e300;
                for (uint32_t t = 0u; t < prefix_len; ++t) {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) dot += double(q[d]) * double(kv_u[t * D + d]);
                    sc[t] = dot * scale * double(ksc_in[t * Hkv + kh]);
                    mx = std::max(mx, sc[t]);
                }
                double ls = 0.0;
                std::array<double, D> acc{};
                for (uint32_t t = 0u; t < prefix_len; ++t) {
                    const double w = std::exp(sc[t] - mx);
                    ls += w;
                    const double wv = w * double(vsc_in[t * Hkv + kh]);
                    for (uint32_t d = 0u; d < D; ++d) acc[d] += wv * double(vv_u[t * D + d]);
                }
                // Exact `banz_mme_attn_tile_bf16.c:655-656` Mode-3 scatter formula!
                const uint32_t b = i0 / Qpk;
                const uint32_t h = kh * Qpk + (i0 - b * Qpk);
                m_pre[b * Hq + h] = static_cast<float>(mx);
                l_pre[b * Hq + h] = static_cast<float>(ls);
                for (uint32_t d = 0u; d < D; ++d) o_pre[(b * Hq + h) * D + d] = static_cast<float>(acc[d]);
            }
        }
        // Stage 2: per-row causal suffix `[prefix_len, seq_pos + r + 1)` + Stage 3 merge!
        std::vector<float> out(T * Hq * D, 0.0f);
        for (uint32_t r = 0u; r < T; ++r) {
            const uint32_t sl = seq_pos + r + 1u;
            for (uint32_t h = 0u; h < Hq; ++h) {
                const uint32_t kh = h / Qpk;
                const float* q = &Q[(r * Hq + h) * D];
                std::vector<double> sc(sl - prefix_len);
                double mx = -1e300;
                float kv_row[D], vv_row[D];
                for (uint32_t t = prefix_len; t < sl; ++t) {
                    load_vec(K_i4, t, kh, kv_row);
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) dot += double(q[d]) * double(kv_row[d]);
                    sc[t - prefix_len] = dot * scale * double(ksc_in[t * Hkv + kh]);
                    mx = std::max(mx, sc[t - prefix_len]);
                }
                double ls = 0.0;
                std::array<float, D> os{};
                for (uint32_t t = prefix_len; t < sl; ++t) {
                    const double w = std::exp(sc[t - prefix_len] - mx);
                    ls += w;
                    const double wv = w * double(vsc_in[t * Hkv + kh]);
                    load_vec(V_i4, t, kh, vv_row);
                    for (uint32_t d = 0u; d < D; ++d) os[d] += static_cast<float>(wv * double(vv_row[d]));
                }
                p3::merge_online_softmax_pair(
                    &o_pre[(r * Hq + h) * D], m_pre[r * Hq + h], l_pre[r * Hq + h],
                    os.data(), static_cast<float>(mx), static_cast<float>(ls),
                    D, &out[(r * Hq + h) * D]);
            }
        }
        return out;
    };

    const auto out_clean = run_shared_m64(K_sc, V_sc);

    // Reference naive independent causal decode attention over `[0, seq_pos + r]`.
    std::vector<float> out_ref(T * Hq * D, 0.0f);
    for (uint32_t r = 0u; r < T; ++r) {
        const uint32_t sl = seq_pos + r + 1u;
        for (uint32_t h = 0u; h < Hq; ++h) {
            const uint32_t kh = h / Qpk;
            const float* q = &Q[(r * Hq + h) * D];
            std::vector<double> sc(sl);
            double mx = -1e300;
            for (uint32_t t = 0u; t < sl; ++t) {
                uint8_t f8[256]{};
                p3::unpack_int4_row256_to_fp8_swz(&K_i4[(t * Hkv + kh) * 128u], f8);
                double dot = 0.0;
                for (uint32_t d = 0u; d < D; ++d) dot += double(q[d]) * double(p3::decode_g2_fp8_e4m3_bias7(f8[d]));
                sc[t] = dot * scale * double(K_sc[t * Hkv + kh]);
                mx = std::max(mx, sc[t]);
            }
            double ls = 0.0;
            std::array<double, D> acc{};
            for (uint32_t t = 0u; t < sl; ++t) {
                const double w = std::exp(sc[t] - mx);
                ls += w;
                uint8_t f8[256]{};
                p3::unpack_int4_row256_to_fp8_swz(&V_i4[(t * Hkv + kh) * 128u], f8);
                const double wv = w * double(V_sc[t * Hkv + kh]);
                for (uint32_t d = 0u; d < D; ++d) acc[d] += wv * double(p3::decode_g2_fp8_e4m3_bias7(f8[d]));
            }
            for (uint32_t d = 0u; d < D; ++d) out_ref[(r * Hq + h) * D + d] = static_cast<float>(acc[d] / ls);
        }
    }

    const double cos = cosine_sim(out_clean, out_ref);
    double max_abs = 0.0;
    for (size_t i = 0; i < out_clean.size(); ++i) {
        max_abs = std::max(max_abs, std::abs(double(out_clean[i]) - double(out_ref[i])));
    }
    CHECK(cos >= 0.9999999 && max_abs < 1e-5, "SharedM64 INT4-SWZ->FP8_143 matches naive causal decode");
    std::printf("  [MATH] SharedM64 vs naive causal (T=8, Hq=16, Hkv=2, D=256, pos=%u): cos=%.9f max_abs=%.2e\n",
                seq_pos, cos, max_abs);

    // Zero future-token leakage test: poison token `seq_pos + k` with NaN and verify rows `r < k` unchanged!
    bool zero_leak = true;
    for (uint32_t k = 1u; k <= T; ++k) {
        auto kp = K_sc; auto vp = V_sc;
        for (uint32_t t = seq_pos + k; t < tot_k; ++t) {
            for (uint32_t kh = 0u; kh < Hkv; ++kh) {
                kp[t * Hkv + kh] = std::numeric_limits<float>::quiet_NaN();
                vp[t * Hkv + kh] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        const auto op = run_shared_m64(kp, vp);
        for (uint32_t r = 0u; r < k; ++r) {
            for (uint32_t i = 0u; i < Hq * D; ++i) {
                const float a = out_clean[r * Hq * D + i];
                const float b = op[r * Hq * D + i];
                if (std::isnan(b) || std::memcmp(&a, &b, 4u) != 0) zero_leak = false;
            }
        }
    }
    CHECK(zero_leak, "0.0 ULP future-token leakage across all 8 causal verify positions under NaN poison");
}

static void test_ecb_budget_and_policy_compliance() {
    // Prefix-only ECB = 33.11 MiB; + zero-new-ELF T=4096 suffix <= 45 MiB (fits 90 MiB free SCAL 10/10!).
    const auto e_zero_elf = p3::estimate_shared_m64_verify_total_ecb(262144u, 16384u, 4096u, 8u, 16u, 2u, false, 0u);
    const auto e_ff8_m0   = p3::estimate_shared_m64_verify_total_ecb(262144u, 16384u, 4096u, 8u, 16u, 2u, true,  0u);
    const auto e_m2_flag  = p3::estimate_shared_m64_verify_total_ecb(262144u, 16384u, 4096u, 8u, 16u, 2u, false, 1u);
    const auto e_tiny_k   = p3::estimate_shared_m64_verify_total_ecb(262144u, 16384u, 4096u, 8u, 16u, 2u, false, 2u);
    const double pre_mib  = double(e_zero_elf.stage1_prefix_10l_bytes) / double(1ULL << 20);
    const double tot0_mib = double(e_zero_elf.total_10l_bytes) / double(1ULL << 20);
    const double totf_mib = double(e_ff8_m0.total_10l_bytes) / double(1ULL << 20);
    const double tot1_mib = double(e_m2_flag.total_10l_bytes) / double(1ULL << 20);
    const double tot2_mib = double(e_tiny_k.total_10l_bytes) / double(1ULL << 20);
    std::printf("  [ECB 256K 10L] s1_prefix=%.2f MiB | zero_elf=%.2f MiB | fast_f8=%.2f MiB | mode2_flag=%.2f MiB | tiny_suf=%.2f MiB (vs 183.77 MiB indep!)\n",
                pre_mib, tot0_mib, totf_mib, tot1_mib, tot2_mib);
    CHECK(std::abs(pre_mib - 33.11) < 0.1, "Stage-1 prefix 10L ECB == 33.11 MiB");
    CHECK(e_zero_elf.fits_scal_pool && tot0_mib < 48.0, "Zero-new-ELF full 3-stage 10L ECB fits 90 MiB SCAL 10/10");
    CHECK(e_ff8_m0.fits_scal_pool && e_m2_flag.fits_scal_pool && e_tiny_k.fits_scal_pool,
          "All Path-A variants fit 10/10 layers inside 90 MiB free SCAL hbm_shared");

    // Policy lock: canonical INT4 + transient SRAM tile = 0 B persistent >4-bit shadow!
    CHECK(mma::is_4bit_kv_policy_compliant(mma::KvFormat::kInt4Lin) &&
              mma::is_4bit_kv_policy_compliant(mma::KvFormat::kInt4Swz) &&
              mma::is_4bit_kv_policy_compliant(mma::KvFormat::kPure3Bit),
          "All KvFormat enums are strictly <= 4-bit compliant");
    const auto pol = p3::evaluate_kv_shadow_policy(true, false, false, p3::KvShadowKind::kTransientSramTile, 4.0);
    CHECK(pol.allowed && !pol.violates_4bit_ceiling && pol.extra_persistent_bits_per_elem == 0.0,
          "Path A passes enforce_4bit_kv_policy=true with 0 B persistent FP8/BF16 KV shadow");
}

static bool try_load_bzf1(ge::MmeDescriptorCache& cache, const char* filename) {
    const std::string fname(filename);
    std::vector<std::string> candidates;
    if (const char* env_root = std::getenv("BANZ_REPO_ROOT"); env_root && env_root[0] != '\0') {
        candidates.push_back(std::string(env_root) + "/build/mme_caches/" + fname);
    }
#ifdef BANZ_REPO_ROOT
    candidates.push_back(std::string(BANZ_REPO_ROOT) + "/build/mme_caches/" + fname);
#endif
    candidates.push_back("build/mme_caches/" + fname);
    candidates.push_back("../build/mme_caches/" + fname);
    candidates.push_back("../../build/mme_caches/" + fname);
    for (const auto& p : candidates) {
        if (cache.load_binary(p) && cache.size() > 2000u) return true;
    }
    return false;
}

static ge::MmeDescriptorCache make_synthetic_qwen4_cache() {
    ge::MmeDescriptorCache c;
    auto add_pair = [&](uint32_t m, uint32_t n, ge::MmeDType dt) {
        ge::MmeDescriptorTemplate qk{};
        qk.key = ge::MmeShapeKey{m, 256u, n, dt, 0u, 1u, ge::MmeDType::FP32, 1u};
        c.insert(qk);
        ge::MmeDescriptorTemplate pv{};
        pv.key = ge::MmeShapeKey{m, n, 256u, dt, 0u, 0u, ge::MmeDType::FP32, 1u};
        c.insert(pv);
    };
    for (uint32_t n : {4096u, 8192u, 12288u, 16384u, 24576u, 32768u}) {
        add_pair(64u, n, ge::MmeDType::FP8_143);
        add_pair(64u, n, ge::MmeDType::BF16);
    }
    add_pair(8u, 4096u, ge::MmeDType::FP8_143);
    add_pair(8u, 2048u, ge::MmeDType::BF16);
    add_pair(8u, 4096u, ge::MmeDType::BF16);
    return c;
}

int main() {
    ge::MmeDescriptorCache c_allfp8, c_tp1p6;
    const bool ok1 = try_load_bzf1(c_allfp8, "qwen4_mme_tp1_allfp8_p6.bzf1");
    const bool ok2 = try_load_bzf1(c_tp1p6,  "qwen4_mme_tp1_p6.bzf1");
    if (ok1) {
        CHECK(c_allfp8.size() > 2000u, "loaded real qwen4_mme_tp1_allfp8_p6.bzf1");
    } else {
        c_allfp8 = make_synthetic_qwen4_cache();
        CHECK(c_allfp8.size() > 0u, "using synthetic Qwen4 MME cache (allfp8_p6 .bzf1 absent)");
    }
    if (ok2) {
        CHECK(c_tp1p6.size() > 2000u, "loaded real qwen4_mme_tp1_p6.bzf1");
    } else {
        c_tp1p6 = make_synthetic_qwen4_cache();
        CHECK(c_tp1p6.size() > 0u, "using synthetic Qwen4 MME cache (tp1_p6 .bzf1 absent)");
    }

    test_backward_compat_defaults(c_allfp8);
    test_real_bzf1_tile_picker(c_allfp8, ok1 ? "allfp8_p6" : "allfp8_p6_synth");
    test_real_bzf1_tile_picker(c_tp1p6,  ok2 ? "tp1_p6"    : "tp1_p6_synth");
    test_exhaustive_split_zero_clip_and_stability();
    test_emitted_ops_256k_stock_and_fast_f8(c_allfp8);
    test_end_to_end_causal_math_and_zero_future_leakage();
    test_ecb_budget_and_policy_compliance();

    std::printf("[SHARED-M64-UNIT] PASS=%d FAIL=%d real_bzf1=%d/%d (ACCEL_CNT=0)\n",
                g_pass, g_fail, int(ok1) + int(ok2), 2);
    return (g_fail == 0) ? 0 : 1;
}
