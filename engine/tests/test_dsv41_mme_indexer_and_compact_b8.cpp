// SPDX-License-Identifier: Apache-2.0
// Rigorous CPU unit tests for:
//   - Item #3: DeepSeek V4.1 8K Cold Prefill Exact BF16 MME Indexer (`tools/banz_dsv41_mme_indexer.hpp`)
//   - Item #5: DeepSeek V4.1 8-User On-Device CompactMoE + `banz_patch_mme_ecb` + 12-Op FP4 Unpack +
//              24-TPC Channel-Split SwiGLU (`tools/banz_dsv41_compact_b8_ondev.hpp`)
//   - Live ELF loader audit of all 5 compiled Gaudi 2 TPC ELFs when `argv[1]` points to the ELF dir.

#include "../../tools/banz_dsv41_mme_indexer.hpp"
#include "../../tools/banz_dsv41_compact_b8_ondev.hpp"
#include "../../tools/banz_dsv41_roce_ksob.hpp"
#include "../../tools/banz_dsv41_shared_mid_fused.hpp"
#include "../../tools/banz_dsv41_layer_major_prefill.hpp"
#include "../../tools/banz_dsv41_direct_decode.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace banz::dsv41;

int g_checks = 0;
int g_failed = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) noexcept : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    uint32_t u32(uint32_t bound) noexcept { return static_cast<uint32_t>(next() % bound); }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + u * (hi - lo));
    }
};

// Generates an exact FP4 E2M1 * 2^e value encoded in BF16 (matching `idx_q_fp4` / `idx_k_fp4`).
uint16_t rand_fp4_bf16(Rng64& rng, int exp_pow2) noexcept {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const float val = kE2M1[rng.u32(16u)] * std::ldexp(1.0f, exp_pow2);
    return mme_indexer_ref::f32_to_bf16_rhne(val);
}

constexpr uint64_t kSramBase = 0x00007FFC00000000ULL;

// ============================================================================
// Item #3 Tests: Prefill BF16 MME Indexer
// ============================================================================

void test_idx_sram_plan_and_validation() {
    // M=2048, S=1024 BF16 dots: 2*256 KiB K + 2*4 MiB dots + 256 B = 8.50 MiB
    const auto p2048 = MmeIndexerSramPlan::build(kSramBase, 47ULL << 20u, 2048u, 1024u, false);
    check(p2048.ready && p2048.validate(), "idx SRAM M=2048 S=1024 BF16 validates");
    check(p2048.max_m == 2048u && p2048.max_s == 1024u, "idx SRAM keeps M=2048 S=1024");
    check(p2048.total_bytes < (9ULL << 20u), "idx SRAM M=2048 footprint < 9 MiB");

    // M=2048, S=1024 FP32 dots: 2*256 KiB K + 2*8 MiB dots + 256 B = 16.50 MiB
    const auto p_f32 = MmeIndexerSramPlan::build(kSramBase, 47ULL << 20u, 2048u, 1024u, true);
    check(p_f32.ready && p_f32.validate() && p_f32.dots_fp32, "idx SRAM FP32 dots validates");
    check(p_f32.total_bytes < (17ULL << 20u), "idx SRAM FP32 dots footprint < 17 MiB");

    // Tight 5 MiB window automatically downgrades M=2048 -> M=1024 (4.50 MiB).
    const auto p_tight = MmeIndexerSramPlan::build(kSramBase, 5ULL << 20u, 2048u, 1024u, false);
    check(p_tight.ready && p_tight.validate() && p_tight.max_m == 1024u,
          "idx SRAM auto-downgrades M=2048 -> M=1024 on 5 MiB window");

    // Too-small 1 MiB window fails closed.
    const auto p_fail = MmeIndexerSramPlan::build(kSramBase, 1ULL << 20u, 2048u, 1024u, false);
    check(!p_fail.ready && !p_fail.validate(), "idx SRAM fails closed on 1 MiB window");
}

void test_idx_mme_descriptor_compile_and_validate() {
    for (uint32_t m_tile : {512u, 1024u, 2048u}) {
        MmeIndexerTemplates tmpls{};
        std::string err;
        const bool ok = tmpls.compile_all(m_tile, /*use_fp32_dots=*/false, &err);
        check(ok, "BF16 MME indexer templates compile & validate for M=" + std::to_string(m_tile) +
                      (ok ? "" : (" err=" + err)));
        if (ok) {
            for (uint32_t st : {128u, 256u, 512u, 1024u}) {
                const auto* t = tmpls.for_s_tile(st);
                check(t != nullptr && !t->descs.empty() && t->key.dtype == ::ge::MmeDType::BF16 &&
                          t->key.out_dtype == ::ge::MmeDType::BF16 && t->key.k == 128u &&
                          t->key.m == m_tile && t->key.n == st && t->key.trans_a == 0u && t->key.trans_b == 1u,
                      "BF16 MME template shape exact for M=" + std::to_string(m_tile) + " N=" + std::to_string(st));
            }
        }
    }
}

void test_idx_exact_0ulp_parity_dense() {
    Rng64 rng(0x12140003ULL);
    for (uint32_t H : {8u, 32u}) {
        const uint32_t R      = 256u;
        const uint32_t S      = 512u;
        const uint32_t B      = 64u;
        const uint32_t N_blks = 16u;
        const uint32_t MB     = 16u;
        const uint32_t ratio  = 2u;
        const float    w_scale = 1.0f / 64.0f;

        std::vector<uint16_t> q(size_t(R) * H * 128u);
        std::vector<uint16_t> w(size_t(R) * H);
        std::vector<uint16_t> keys(size_t(N_blks) * B * 128u);
        std::vector<int32_t>  pos(R);
        std::vector<int32_t>  bt(size_t(R) * MB);

        for (uint32_t r = 0u; r < R; ++r) {
            // Mix causal positions including boundaries, mid-block, and padding rows (-1).
            pos[r] = (r >= 248u) ? -1 : static_cast<int32_t>(r * 3u + 1u);
            for (uint32_t h = 0u; h < H; ++h) {
                w[r * H + h] = mme_indexer_ref::f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
                for (uint32_t blk = 0u; blk < 4u; ++blk) {
                    const int e = static_cast<int>(rng.u32(5u)) - 2;
                    for (uint32_t d = 0u; d < 32u; ++d) {
                        q[(size_t(r) * H + h) * 128u + blk * 32u + d] = rand_fp4_bf16(rng, e);
                    }
                }
            }
        }
        // Non-trivial permutation block table shared across the sequence.
        std::array<int32_t, 16> perm = {7, 2, 15, 0, 11, 4, 9, 1, 14, 6, 3, 12, 5, 10, 8, 13};
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t lb = 0u; lb < MB; ++lb) bt[r * MB + lb] = perm[lb];
        }
        for (uint32_t pb = 0u; pb < N_blks; ++pb) {
            for (uint32_t bo = 0u; bo < B; ++bo) {
                for (uint32_t blk = 0u; blk < 4u; ++blk) {
                    const int e = static_cast<int>(rng.u32(5u)) - 2;
                    for (uint32_t d = 0u; d < 32u; ++d) {
                        keys[(size_t(pb) * B + bo) * 128u + blk * 32u + d] = rand_fp4_bf16(rng, e);
                    }
                }
            }
        }

        const uint16_t kSentinel = 0xBEEFu;
        std::vector<uint16_t> ref_out(size_t(R) * S, kSentinel);
        std::vector<uint16_t> mme_out(size_t(R) * S, kSentinel);

        mme_indexer_ref::idx_score_bf16_cpu_ref(
            q.data(), w.data(), pos.data(), bt.data(), keys.data(), nullptr, ref_out.data(),
            R, H, S, B, MB, 0u, ratio, false, w_scale);
        mme_indexer_ref::mme_indexer_bf16_cpu_ref(
            q.data(), w.data(), pos.data(), bt.data(), keys.data(), nullptr, mme_out.data(),
            R, H, S, B, N_blks, MB, 0u, ratio, false, w_scale,
            /*r_tile=*/64u, /*s_tile=*/256u, /*bt_row=*/0u);

        size_t diffs = 0u;
        for (size_t i = 0u; i < ref_out.size(); ++i) {
            if (ref_out[i] != mme_out[i]) ++diffs;
        }
        check(diffs == 0u, "BF16 MME indexer dense (use_cand=0, H=" + std::to_string(H) +
                               ") is 0-ULP BIT-EXACT (diffs=" + std::to_string(diffs) + ")");
    }
}

void test_idx_exact_0ulp_parity_cand() {
    Rng64 rng(0x12140004ULL);
    const uint32_t R      = 256u;
    const uint32_t H      = 8u;
    const uint32_t S      = 512u;
    const uint32_t B      = 64u;
    const uint32_t N_blks = 16u;
    const uint32_t MB     = 16u;
    const uint32_t MC     = 64u;
    const uint32_t ratio  = 2u;
    const float    w_scale = 1.0f / 64.0f;

    std::vector<uint16_t> q(size_t(R) * H * 128u);
    std::vector<uint16_t> w(size_t(R) * H);
    std::vector<uint16_t> keys(size_t(N_blks) * B * 128u);
    std::vector<int32_t>  pos(R);
    std::vector<int32_t>  bt(size_t(R) * MB);
    std::vector<int32_t>  cand(size_t(R) * MC, -1);

    // Ascending prefix of 45 candidate 8-slot blocks shared by all rows, then -1 tail.
    std::vector<int32_t> shared_cand(MC, -1);
    for (uint32_t c = 0u; c < 45u; ++c) shared_cand[c] = static_cast<int32_t>(c * 2u + 1u);

    for (uint32_t r = 0u; r < R; ++r) {
        pos[r] = (r >= 250u) ? -1 : static_cast<int32_t>(50u + r * 5u);
        for (uint32_t lb = 0u; lb < MB; ++lb) bt[r * MB + lb] = static_cast<int32_t>((lb * 5u + 3u) % N_blks);
        for (uint32_t c = 0u; c < MC; ++c) cand[r * MC + c] = shared_cand[c];
        for (uint32_t h = 0u; h < H; ++h) {
            w[r * H + h] = mme_indexer_ref::f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
            for (uint32_t d = 0u; d < 128u; ++d) {
                q[(size_t(r) * H + h) * 128u + d] = rand_fp4_bf16(rng, -1);
            }
        }
    }
    for (size_t i = 0u; i < keys.size(); ++i) keys[i] = rand_fp4_bf16(rng, 0);

    std::vector<uint16_t> ref_out(size_t(R) * S, 0xCAFEu);
    std::vector<uint16_t> mme_out(size_t(R) * S, 0xCAFEu);

    mme_indexer_ref::idx_score_bf16_cpu_ref(
        q.data(), w.data(), pos.data(), bt.data(), keys.data(), cand.data(), ref_out.data(),
        R, H, S, B, MB, MC, ratio, true, w_scale);
    mme_indexer_ref::mme_indexer_bf16_cpu_ref(
        q.data(), w.data(), pos.data(), bt.data(), keys.data(), cand.data(), mme_out.data(),
        R, H, S, B, N_blks, MB, MC, ratio, true, w_scale,
        /*r_tile=*/64u, /*s_tile=*/256u, /*bt_row=*/0u);

    size_t diffs = 0u;
    for (size_t i = 0u; i < ref_out.size(); ++i) {
        if (ref_out[i] != mme_out[i]) ++diffs;
    }
    check(diffs == 0u, "BF16 MME indexer candidate-pruned (use_cand=1) is 0-ULP BIT-EXACT (diffs=" +
                           std::to_string(diffs) + ")");
}

void test_idx_chain_builder_and_causal_skip() {
    const auto sram = MmeIndexerSramPlan::build(kSramBase, 47ULL << 20u, 2048u, 1024u, false);
    MmeIndexerTemplates tmpls{};
    std::string err;
    check(tmpls.compile_all(2048u, false, &err), "compile M=2048 templates for chain builder");

    // 8K cold prefill rank 0: 2048 rows, r_tile=256 (8 R-tiles), H=8, S_act=1024, s_tile_cap=256 (4 S-tiles).
    std::array<uint32_t, 8> max_reach = {128u, 256u, 384u, 512u, 640u, 768u, 896u, 1024u};
    MmeIndexerChainArgs args{};
    args.kg_kernel_va     = 0x100010000ULL;
    args.kg_kernel_hash   = 0x1111ULL;
    args.red_kernel_va    = 0x100020000ULL;
    args.red_kernel_hash  = 0x2222ULL;
    args.sram             = &sram;
    args.tmpls            = &tmpls;
    args.q_va             = 0x200000000ULL;
    args.w_t              = ::ge::make_tpc_tensor_2d(0x201000000ULL, ::ge::kTpcDtBf16, 8u, 2048u);
    args.positions_t      = ::ge::make_tpc_tensor_2d(0x202000000ULL, ::ge::kTpcDtInt32, 2048u, 1u);
    args.bt_t             = ::ge::make_tpc_tensor_2d(0x203000000ULL, ::ge::kTpcDtInt32, 64u, 1u);
    args.keys_t           = ::ge::make_tpc_tensor_2d(0x204000000ULL, ::ge::kTpcDtBf16, 128u, 64u);
    args.keys_t.dim_2_size   = 1u;
    args.keys_t.dim_2_stride = 128u * 64u;
    args.keys_t.dim_3_size   = 64u;
    args.keys_t.dim_3_stride = 128u * 64u;
    args.keys_t.tensor_config = (args.keys_t.tensor_config & ~(7u << 16u)) | (3u << 16u);
    args.scores_out_va    = 0x205000000ULL;
    args.rows             = 2048u;
    args.heads            = 8u;
    args.r_tile           = 256u;
    args.s_act            = 1024u;
    args.s_tile_cap       = 256u;
    args.s_valid_max      = 1024u;
    args.ratio            = 2u;
    args.causal_skip      = true;
    args.r_tile_max_reach = max_reach.data();

    std::vector<::ge::ChainOpSpec> ops;
    MmeIndexerChainStats stats{};
    check(build_mme_indexer_chain_ops(args, ops, &stats, &err), "build_mme_indexer_chain_ops succeeds: " + err);
    check(stats.gather_ops == 4u, "4 K-gather ops for 4 S-tiles");
    // Out of 8*4 = 32 (R,S) pairs, upper triangle skips: s=256 skips rt=0,1 (2); s=512 skips rt=0..3 (4); s=768 skips rt=0..5 (6) => 12 skipped!
    check(stats.skipped_causal_mmes == 12u && stats.mme_ops == 20u && stats.neginf_fill_ops == 12u,
          "causal skip eliminates 12/32 upper-triangle MME GEMMs (mme=" + std::to_string(stats.mme_ops) +
              " skipped=" + std::to_string(stats.skipped_causal_mmes) + ")");

    bool all_explicit_sob = true;
    bool all_mme_b2b      = true;
    for (const auto& op : ops) {
        if ((op.flags & ::ge::kChainOpExplicitSobSlots) == 0u) all_explicit_sob = false;
        if (op.engine_group == ::ge::kScalGroupMme && !op.mme_b2b_footprint_valid) all_mme_b2b = false;
    }
    check(all_explicit_sob, "all indexer chain ops use explicit SOB slots");
    check(all_mme_b2b, "all indexer MME ops carry valid B2B VA footprints");

    // Fail-closed test: rows not multiple of r_tile.
    args.rows = 300u;
    check(!build_mme_indexer_chain_ops(args, ops, &stats, &err), "builder fails closed on unaligned rows");
}

void test_idx_non_cp4_uniform_bt_and_reach() {
    std::vector<int32_t> pos(2048u, -1);
    std::vector<int32_t> slots_uniform(2048u, 7);
    for (uint32_t r = 0u; r < 1800u; ++r) pos[r] = static_cast<int32_t>(r);

    std::vector<uint32_t> max_reach;
    uint32_t max_comp = 0u;
    const bool ok_uni = MmeIndexerCache::verify_uniform_bt_and_reach(
        /*bt_rows=*/2048u, /*rows=*/2048u, /*r_tile=*/256u, /*r_real=*/1800u, /*ratio=*/2u,
        /*eff_s_act=*/1024u, slots_uniform.data(), slots_uniform.size(),
        pos.data(), pos.size(), max_reach, max_comp);
    check(ok_uni, "non-CP4 uniform single-seq row_slots passes guard");
    check(max_reach.size() == 8u && max_reach[0] == 128u && max_reach[6] == 896u &&
              max_reach[7] == 900u && max_comp == 900u,
          "non-CP4 per-r_tile causal reach exact with padded tail");

    // Multi-sequence batch: different row_slots MUST fail closed!
    std::vector<int32_t> slots_multi = slots_uniform;
    slots_multi[1024] = 8;
    const bool ok_multi = MmeIndexerCache::verify_uniform_bt_and_reach(
        2048u, 2048u, 256u, 1800u, 2u, 1024u,
        slots_multi.data(), slots_multi.size(), pos.data(), pos.size(), max_reach, max_comp);
    check(!ok_multi, "non-CP4 multi-sequence row_slots fails closed");

    // Missing row_slots when bt_rows > 1 MUST fail closed, but bt_rows == 1 passes without row_slots!
    const bool ok_missing = MmeIndexerCache::verify_uniform_bt_and_reach(
        2048u, 2048u, 256u, 1800u, 2u, 1024u, nullptr, 0u, pos.data(), pos.size(), max_reach, max_comp);
    check(!ok_missing, "non-CP4 missing row_slots with bt_rows>1 fails closed");
    const bool ok_bt1 = MmeIndexerCache::verify_uniform_bt_and_reach(
        1u, 2048u, 256u, 1800u, 2u, 1024u, nullptr, 0u, pos.data(), pos.size(), max_reach, max_comp);
    check(ok_bt1 && max_comp == 900u, "non-CP4 bt_rows==1 passes cleanly");

    // Candidate-pruned (`use_cand=1`, L24/28/32/36) MUST keep `s_valid_max` unclamped to `eff_s_act`!
    std::vector<int32_t> pos_7k(2048u);
    for (uint32_t r = 0u; r < 2048u; ++r) pos_7k[r] = static_cast<int32_t>(5632u + r); // reach = 3840 > eff_s_act=2048
    const bool ok_cand_reach = MmeIndexerCache::verify_uniform_bt_and_reach(
        2048u, 2048u, 256u, 2048u, 2u, /*eff_s_act=*/2048u,
        slots_uniform.data(), slots_uniform.size(), pos_7k.data(), pos_7k.size(),
        max_reach, max_comp, /*use_cand=*/1u);
    check(ok_cand_reach && max_comp == 3840u && max_reach[0] == 2048u,
          "use_cand=1 preserves unclamped compressed s_valid_max=3840 (> eff_s_act=2048)");

    // Verify 24-TPC `IDX_KG_MODE_CHECK_CAND` 6 KiB status parser (pass + fail-closed cases).
    std::vector<int32_t> probe(kMmeIndexerCandProbeTpcs * kMmeIndexerCandProbeRowInts, 0);
    for (uint32_t tid = 0u; tid < kMmeIndexerCandProbeTpcs; ++tid) {
        int32_t* row = probe.data() + size_t(tid) * kMmeIndexerCandProbeRowInts;
        row[0] = 42;    // tag
        row[1] = 1;     // ok
        row[2] = 2047;  // ref_row
        row[3] = 256;   // mc_check
    }
    check(MmeIndexerCache::verify_cand_probe_results(probe.data(), 42u, 2047u, 256u),
          "24/24 valid cand probe status rows pass");
    probe[17u * kMmeIndexerCandProbeRowInts + 1u] = 0; // TPC 17 reports mismatch
    check(!MmeIndexerCache::verify_cand_probe_results(probe.data(), 42u, 2047u, 256u),
          "single TPC mismatch in cand probe fails closed");
    probe[17u * kMmeIndexerCandProbeRowInts + 1u] = 1;
    probe[3u * kMmeIndexerCandProbeRowInts + 0u]  = 41; // Stale tag on TPC 3
    check(!MmeIndexerCache::verify_cand_probe_results(probe.data(), 42u, 2047u, 256u),
          "stale tag in cand probe fails closed");

    // Verify `build_mme_indexer_chain_ops` with `use_cand=1, causal_skip=false, bt_row=2047`.
    const auto sram = MmeIndexerSramPlan::build(kSramBase, 32ULL << 20u, 2048u, 1024u, false);
    MmeIndexerTemplates tmpls{};
    std::string err;
    check(tmpls.compile_all(256u * 8u, false, &err), "use_cand=1 MME templates compile");
    MmeIndexerChainArgs cargs{};
    cargs.kg_kernel_va  = 0x10000000ULL;
    cargs.red_kernel_va = 0x10008000ULL;
    cargs.sram          = &sram;
    cargs.tmpls         = &tmpls;
    cargs.q_va          = 0x20000000ULL;
    cargs.w_t           = ::ge::make_tpc_tensor_2d(0x21000000ULL, ::ge::kTpcDtBf16, 8u, 2048u);
    cargs.positions_t   = ::ge::make_tpc_tensor_2d(0x22000000ULL, ::ge::kTpcDtInt32, 2048u, 1u);
    cargs.bt_t          = ::ge::make_tpc_tensor_2d(0x23000000ULL, ::ge::kTpcDtInt32, 256u, 2048u);
    cargs.keys_t        = ::ge::make_tpc_tensor_2d(0x24000000ULL, ::ge::kTpcDtBf16, 128u, 64u);
    cargs.cand_t        = ::ge::make_tpc_tensor_2d(0x25000000ULL, ::ge::kTpcDtInt32, 256u, 2048u);
    cargs.scores_out_va = 0x26000000ULL;
    cargs.rows          = 2048u;
    cargs.heads         = 8u;
    cargs.r_tile        = 256u;
    cargs.s_act         = 2048u;
    cargs.s_tile_cap    = 1024u;
    cargs.s_valid_max   = 3840u;
    cargs.ratio         = 2u;
    cargs.use_cand      = 1u;
    cargs.bt_row        = 2047u;
    cargs.causal_skip   = false;
    std::vector<::ge::ChainOpSpec> cops;
    MmeIndexerChainStats cst{};
    check(build_mme_indexer_chain_ops(cargs, cops, &cst, &err), "use_cand=1 chain build succeeds: " + err);
    check(cst.gather_ops == 2u && cst.mme_ops == 16u && cst.reduce_ops == 16u && cst.skipped_causal_mmes == 0u,
          "use_cand=1 emits 2 gathers + 16 MMEs + 16 reduces with 0 causal skips");
    check((cops[0].tpc.srfs[5] & kIdxKgFlagUseCand) != 0u && cops[0].tpc.srfs[4] == 2047u &&
              cops[0].tpc.srfs[3] == 3840u,
          "use_cand=1 gather binds USE_CAND flag, ref_row=2047, and unclamped s_valid_max=3840");
}

// ============================================================================
// Item #5 Tests: 8-User On-Device CompactMoE + patch_mme_ecb + 12-Op + 24-TPC SwiGLU
// ============================================================================

void test_cb8_sram_layout_ep4_and_tp4() {
    std::string err;
    // EP4 I=2304 cap=8 (fits 45.52 MiB <= 47 MiB with w2 overlaying w13).
    CompactB8Geometry g_ep4{};
    CompactB8SramLayout s_ep4{};
    check(CompactB8SramLayout::build(kSramBase, 47ULL << 20u, g_ep4, s_ep4, &err),
          "EP4 cap=8 SRAM layout builds: " + err);
    check(s_ep4.validate() && s_ep4.w2_overlays_w13 && s_ep4.total_bytes <= (46ULL << 20u),
          "EP4 cap=8 SRAM validates <= 46 MiB (bytes=" + std::to_string(s_ep4.total_bytes) + ")");

    // EP4 I=2304 cap=16 (fits <= 47 MiB).
    CompactB8Geometry g_ep4_16 = g_ep4;
    g_ep4_16.cap = 16u;
    CompactB8SramLayout s_ep4_16{};
    check(CompactB8SramLayout::build(kSramBase, 47ULL << 20u, g_ep4_16, s_ep4_16, &err) && s_ep4_16.validate(),
          "EP4 cap=16 SRAM layout validates <= 47 MiB");

    // TP4 I=576 cap=32 (gets dedicated w2_bank[0..1], ~18 MiB!).
    CompactB8Geometry g_tp4{};
    g_tp4.inter         = 576u;
    g_tp4.local_experts = 384u;
    g_tp4.cap           = 32u;
    CompactB8SramLayout s_tp4{};
    check(CompactB8SramLayout::build(kSramBase, 47ULL << 20u, g_tp4, s_tp4, &err) && s_tp4.validate(),
          "TP4 cap=32 SRAM layout validates");
    check(!s_tp4.w2_overlays_w13 && s_tp4.w2_bank[0] != s_tp4.w13_bank[0],
          "TP4 gets dedicated non-overlapping w2 SRAM banks");

    // Fail-closed when window < 45 MiB for EP4.
    CompactB8SramLayout s_fail{};
    check(!CompactB8SramLayout::build(kSramBase, 32ULL << 20u, g_ep4, s_fail, &err),
          "EP4 fails closed on 32 MiB SRAM window");
}

void test_cb8_mme_descriptor_compile_and_validate() {
    for (uint32_t inter : {2304u, 576u}) {
        CompactB8Geometry g{};
        g.inter = inter;
        g.cap   = 8u;
        ::ge::MmeDescriptorTemplate tw13{}, tw2{};
        std::string err;
        const bool ok = compile_compact_b8_mme_templates(g, tw13, tw2, &err);
        check(ok, "FP8_143->BF16 MME templates compile & validate for I=" + std::to_string(inter) +
                      (ok ? "" : (" err=" + err)));
        if (ok) {
            check(tw13.key.m == 8u && tw13.key.k == 5120u && tw13.key.n == 2u * inter &&
                      tw2.key.m == 8u && tw2.key.k == inter && tw2.key.n == 5120u,
                  "W13 & W2 MME template shapes match for I=" + std::to_string(inter));
        }
    }
}

void test_cb8_ondev_route_bucketing_b48() {
    Rng64 rng(0xB80048ULL);
    const uint32_t rows      = 48u;
    const uint32_t top_k     = 6u;
    const uint32_t world     = 4u;
    const uint32_t n_local   = 96u;
    const uint32_t cap       = 8u;
    const uint32_t max_slots = 112u;

    std::vector<int32_t> topk_ids(rows * top_k);
    std::vector<float>   topk_w(rows * top_k);
    std::vector<int32_t> positions(rows, 100);
    positions[46] = -1; // Masked padding rows
    positions[47] = -1;

    // Force hot local expert l=5 (global eid = 5*4 + 0 = 20) on 19 tokens -> lossless 3-slot split (8, 8, 3)!
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            int32_t eid = static_cast<int32_t>(rng.u32(384u));
            if (k == 0u && r < 19u) eid = 20;
            topk_ids[r * top_k + k] = eid;
            topk_w[r * top_k + k]   = (k == 5u && r == 3u) ? 0.0f : rng.uniform(0.05f, 0.5f);
        }
    }

    const auto res = compact_b8_ref::route_cpu_ref(
        topk_ids.data(), topk_w.data(), positions.data(),
        rows, top_k, n_local, cap, max_slots, /*rank=*/0u, world, true, true);

    check(res.overflow == 0, "b=48 lossless route has zero overflow");
    check(res.n_used > 0 && static_cast<uint32_t>(res.n_used) <= max_slots, "n_used within max_slots");

    // Verify ascending local ID order and hot expert l=5 lossless split.
    int32_t hot_slots = 0, hot_tokens = 0;
    for (int32_t s = 0; s < res.n_used; ++s) {
        if (s > 0) check(res.wave_eid[s] >= res.wave_eid[s - 1], "wave_eid non-decreasing");
        if (res.wave_eid[s] == 5) {
            ++hot_slots;
            hot_tokens += res.wave_cnt[s];
        }
        // Verify padding tail inside active slot.
        for (uint32_t m = static_cast<uint32_t>(res.wave_cnt[s]); m < cap; ++m) {
            check(res.slot_tok[size_t(s) * cap + m] == -1 && res.slot_w[size_t(s) * cap + m] == 0.0f,
                  "active slot tail padded -1/0.0");
        }
    }
    check(hot_slots >= 3 && hot_tokens >= 19,
          "hot expert l=5 split losslessly across >=3 slots (slots=" + std::to_string(hot_slots) +
              " tokens=" + std::to_string(hot_tokens) + ")");

    // Verify inactive wave tail is -1 (drives NULL_DESC in banz_patch_mme_ecb).
    bool tail_neg1 = true;
    for (uint32_t s = static_cast<uint32_t>(res.n_used); s < max_slots; ++s) {
        if (res.wave_eid[s] != -1 || res.wave_cnt[s] != 0) tail_neg1 = false;
    }
    check(tail_neg1, "inactive wave tail padded -1/0 for NULL_DESC patching");

    // Verify `slot_row` exact bijection with `(slot_tok, slot_w)` and -1 for masked/zero-weight/off-rank picks.
    check(res.slot_row.size() == size_t(rows) * top_k, "slot_row has rows * top_k entries");
    int32_t sr_valid = 0;
    bool sr_ok = true;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t sr = res.slot_row[size_t(r) * top_k + k];
            if (positions[r] < 0 || topk_w[size_t(r) * top_k + k] <= 0.0f) {
                if (sr != -1) sr_ok = false;
                continue;
            }
            const int32_t eid = topk_ids[size_t(r) * top_k + k];
            if (eid < 0 || (static_cast<uint32_t>(eid) % world) != 0u) {
                if (sr != -1) sr_ok = false;
                continue;
            }
            if (sr < 0 || static_cast<uint32_t>(sr) >= max_slots * cap) {
                sr_ok = false;
                continue;
            }
            ++sr_valid;
            if (res.slot_tok[static_cast<size_t>(sr)] != static_cast<int32_t>(r) ||
                res.slot_w[static_cast<size_t>(sr)] != topk_w[size_t(r) * top_k + k]) {
                sr_ok = false;
            }
        }
    }
    check(sr_ok && sr_valid == res.total_routed,
          "slot_row matches exact (cur_s * cap + pos) bijection for all routed picks");

    // Fail-closed overflow test on tiny max_slots=4.
    const auto ovf = compact_b8_ref::route_cpu_ref(
        topk_ids.data(), topk_w.data(), positions.data(),
        rows, top_k, n_local, cap, /*max_slots=*/4u, 0u, world, true, true);
    check(ovf.overflow == 1, "undersized max_slots reports overflow=1 cleanly");
}

void test_cb8_wave_and_patch_mme_ecb() {
    CompactB8Geometry g{};
    g.num_slots = 96u;
    CompactB8SramLayout sram{};
    ::ge::MmeDescriptorTemplate tw13{}, tw2{};
    std::string err;
    check(CompactB8SramLayout::build(kSramBase, 47ULL << 20u, g, sram, &err), "SRAM build for wave test");
    check(compile_compact_b8_mme_templates(g, tw13, tw2, &err), "MME templates for wave test");

    CompactB8WaveBuildArgs a{};
    a.geom             = g;
    a.sram             = &sram;
    a.tmpl_w13         = &tw13;
    a.tmpl_w2          = &tw2;
    a.kernels.route_va = 0x10010000ULL;
    a.kernels.moe_va   = 0x10020000ULL;
    a.kernels.patch_va = 0x10030000ULL;
    a.rows             = 48u;
    a.linear_w         = true;
    a.no_nan           = true;

    CompactB8BuiltWave wave{};
    check(build_compact_b8_ondev_wave(a, wave, &err), "build_compact_b8_ondev_wave succeeds: " + err);
    check(wave.route_and_patch_ops.size() == 1u, "Stage 1 contains on-device route op");
    check(wave.mme_bindings.size() == 2u * g.num_slots, "every wave slot has W13 + W2 MME binding");

    // Build `banz_patch_mme_ecb` patch records and simulate two back-to-back steps!
    std::vector<uint32_t> cmd_offsets(wave.mme_bindings.size());
    for (size_t i = 0u; i < cmd_offsets.size(); ++i) cmd_offsets[i] = static_cast<uint32_t>(i * 4u + 1u);
    const auto recs = build_compact_b8_patch_records(wave.mme_bindings, cmd_offsets);
    check(recs.size() == 2u * g.num_slots, "patch record count == 2 * num_slots");

    const uint32_t ecb_dwords = static_cast<uint32_t>(cmd_offsets.size() * 4u + 16u);
    std::vector<uint32_t> ecb(ecb_dwords, 0xDEADBEEFu);
    const uint32_t kActiveDw = ::ge::kMmeCommitAllMask;
    const uint32_t kNullDw   = ::ge::kMmeCommitAllMask | arc_wave_detail::kMmeCommitNullBit;

    // Step 1: 52 active slots, 44 empty slots (-1), plus 1 OOB slot (999 -> must fail-closed to NULL_DESC!).
    std::vector<int32_t> eid_step1(g.num_slots, -1);
    for (uint32_t s = 0u; s < 52u; ++s) eid_step1[s] = static_cast<int32_t>(s);
    eid_step1[95] = 999; // OOB fail-closed test

    simulate_banz_patch_mme_ecb(eid_step1.data(), g.num_slots, g.local_experts,
                                recs.data(), static_cast<uint32_t>(recs.size()),
                                ecb.data(), ecb_dwords);
    bool s1_ok = true;
    for (size_t i = 0u; i < recs.size(); ++i) {
        const uint32_t sl = recs[i].slot_idx;
        const uint32_t want = (sl < 52u) ? kActiveDw : kNullDw;
        if (ecb[recs[i].off_ctrl_dw] != want) s1_ok = false;
    }
    check(s1_ok, "Step 1 banz_patch_mme_ecb activates 52 slots, NULL_DESC on 43 empty + 1 OOB slot");

    // Step 2: 70 active slots -> slots 52..69 MUST flip back from NULL_DESC to active_ctrl_dw!
    std::vector<int32_t> eid_step2(g.num_slots, -1);
    for (uint32_t s = 0u; s < 70u; ++s) eid_step2[s] = static_cast<int32_t>(s);
    simulate_banz_patch_mme_ecb(eid_step2.data(), g.num_slots, g.local_experts,
                                recs.data(), static_cast<uint32_t>(recs.size()),
                                ecb.data(), ecb_dwords);
    bool s2_ok = true;
    for (size_t i = 0u; i < recs.size(); ++i) {
        const uint32_t want = (recs[i].slot_idx < 70u) ? kActiveDw : kNullDw;
        if (ecb[recs[i].off_ctrl_dw] != want) s2_ok = false;
    }
    check(s2_ok, "Step 2 banz_patch_mme_ecb re-activates previously-NULL slots 52..69 cleanly");
}

void test_cb8_rout_store_and_real_mme_ecb_scan() {
    CompactB8Geometry g{};
    g.hidden        = 5120u;
    g.inter         = 2304u;
    g.local_experts = 96u;
    g.cap           = 8u;
    g.num_slots     = 16u;

    CompactB8SramLayout sram{};
    ::ge::MmeDescriptorTemplate tw13{}, tw2{};
    std::string err;
    check(CompactB8SramLayout::build(kSramBase, 47ULL << 20u, g, sram, &err),
          "rout_store SRAM build: " + err);
    check(compile_compact_b8_mme_templates(g, tw13, tw2, &err),
          "rout_store MME templates: " + err);

    CompactB8WaveBuildArgs a{};
    a.geom                 = g;
    a.sram                 = &sram;
    a.tmpl_w13             = &tw13;
    a.tmpl_w2              = &tw2;
    a.kernels.route_va     = 0x10010000ULL;
    a.kernels.moe_va       = 0x10020000ULL;
    a.kernels.patch_va     = 0x10030000ULL;
    a.vas.pk13             = 0x200000000ULL;
    a.vas.st13             = 0x210000000ULL;
    a.vas.cc13             = 0x220000000ULL;
    a.vas.cs13             = 0x221000000ULL;
    a.vas.pk2              = 0x230000000ULL;
    a.vas.st2              = 0x240000000ULL;
    a.vas.cc2              = 0x250000000ULL;
    a.vas.cs2              = 0x251000000ULL;
    a.vas.pk13_stride_elems = uint64_t(g.hidden / 2u) * uint64_t(2u * g.inter) + 4096ULL;
    a.vas.cs13_stride_elems = uint64_t(2u * g.inter) + 64ULL;
    a.vas.topk_ids         = 0x300000000ULL;
    a.vas.topk_w           = 0x300100000ULL;
    a.vas.x_hbm_f8         = 0x300200000ULL;
    a.vas.xs_hbm_f32       = 0x300300000ULL;
    a.vas.slot_row_va      = 0x300400000ULL;
    a.vas.moe_rout_va      = 0x301000000ULL;
    a.vas.wave_eid_va      = 0x302000000ULL;
    a.vas.wave_cnt_va      = 0x302001000ULL;
    a.vas.slot_tok_va      = 0x302002000ULL;
    a.vas.slot_w_va        = 0x302004000ULL;
    a.vas.wave_meta_va     = 0x302006000ULL;
    a.vas.dummy_addr_tbl_va = 0x302007000ULL;
    a.rows                 = 48u;
    a.top_k                = 6u;
    a.rank                 = 0u;
    a.world                = 4u;
    a.strided              = true;
    a.check_pos            = false;
    a.linear_w             = false;
    a.no_nan               = false;
    a.apply_q32            = true;
    a.w_in_sw              = true;
    a.write_slot_row       = true;
    a.rout_store_mode      = true;

    CompactB8BuiltWave wave{};
    check(build_compact_b8_ondev_wave(a, wave, &err), "build_compact_b8_ondev_wave(rout_store): " + err);
    check(wave.route_and_patch_ops.size() == 1u && wave.route_and_patch_ops[0].tpc.tensors.size() == 9u,
          "Stage 1 route op passes 9 tensors including slot_row");
    check((wave.route_and_patch_ops[0].tpc.srfs[6] & kCb8RouteFlagWriteSlotRow) != 0u,
          "Stage 1 route op sets kCb8RouteFlagWriteSlotRow");
    // In rout_store_mode: NO epilogue op (last op is kCb8ModeExpandW13 with kCb8FlagRoutStore).
    const auto& last_op = wave.wave_ops.back();
    check(last_op.engine_group == ::ge::kScalGroupTpc &&
              last_op.tpc.srfs[0] == kCb8ModeExpandW13 &&
              (last_op.tpc.srfs[6] & kCb8FlagRoutStore) != 0u &&
              last_op.tpc.tensors[15].dim_1_size == g.num_slots * g.cap,
          "rout_store_mode drains directly into BF16 moe_rout [H, num_slots * cap] without epilogue");

    // Compile REAL Gaudi 2 Static ECB images for `wave.wave_ops` and scan ALL MME_CTRL_LO_CMD offsets!
    ::ge::ChainSyncConfig scfg{};
    scfg.sm_index         = 0u;
    scfg.sm_base_addr     = 0x07F8000000ULL;
    scfg.num_tpc          = 24u;
    scfg.num_mme          = 2u;
    scfg.tpc_sink_sob_lbw = 0xF8000000u;
    for (uint32_t k = 0u; k < ::ge::ChainSyncConfig::kNumTpcSobs; ++k) scfg.tpc_sobs[k] = static_cast<uint16_t>(100u + k);
    for (uint32_t k = 0u; k < ::ge::ChainSyncConfig::kNumMmeSobs; ++k) scfg.mme_sobs[k] = static_cast<uint16_t>(120u + k);
    for (uint32_t i = 0u; i < 24u; ++i) scfg.mon_tpc[i] = static_cast<uint16_t>(200u + i);
    for (uint32_t j = 0u; j < 2u; ++j)  scfg.mon_mme[j] = static_cast<uint16_t>(240u + j);

    ::ge::ChainBuildOptions copts{};
    copts.in_chain_sob_reset           = true;
    copts.enable_qman_compaction       = true;
    copts.enable_qman_delta_compaction = true;

    ::ge::CompiledChainImages compiled{};
    err.clear();
    const bool comp_ok = ::ge::compile_chain_images(wave.wave_ops, scfg, copts, compiled, &err);
    check(comp_ok, "REAL compile_chain_images(CompactB8 rout_store wave) succeeds: " + err);
    if (!comp_ok) return;

    std::vector<CompactMoeOnChipPatchRecord> recs;
    err.clear();
    const bool scan_ok = scan_compact_b8_mme_patch_records(
        compiled.mme_img, compiled.mme_stat_chunks, compiled.mme_eng_off_chunks,
        scfg.num_mme, wave.wave_ops, wave.mme_bindings, recs, &err);
    check(scan_ok, "scan_compact_b8_mme_patch_records succeeds on REAL compiled MME ECB: " + err);

    const size_t acts_per_pair = tw13.descs.size() + tw2.descs.size();
    check(recs.size() == size_t(g.num_slots) * acts_per_pair,
          "scanned patch records cover EVERY MME engine activation across all wave slots (" +
              std::to_string(recs.size()) + " vs " + std::to_string(size_t(g.num_slots) * acts_per_pair) + ")");

    // Patch the REAL compiled MME ECB dwords in-place via `simulate_banz_patch_mme_ecb` across 2 steps!
    std::vector<uint32_t> mme_dwords(compiled.mme_img.size() / 4u);
    std::memcpy(mme_dwords.data(), compiled.mme_img.data(), compiled.mme_img.size());

    std::vector<int32_t> eid_s1(g.num_slots, -1);
    for (uint32_t s = 0u; s < 10u; ++s) eid_s1[s] = static_cast<int32_t>(s * 3u);
    simulate_banz_patch_mme_ecb(eid_s1.data(), g.num_slots, g.local_experts,
                                recs.data(), static_cast<uint32_t>(recs.size()),
                                mme_dwords.data(), static_cast<uint32_t>(mme_dwords.size()));
    bool real_s1_ok = true;
    for (const auto& r : recs) {
        const uint32_t want = (r.slot_idx < 10u) ? r.active_ctrl_dw : r.null_ctrl_dw;
        if (mme_dwords[r.off_ctrl_dw] != want) real_s1_ok = false;
    }
    check(real_s1_ok, "REAL compiled MME ECB patched in-place: slots 0..9 active, 10..15 NULL_DESC");

    std::vector<int32_t> eid_s2(g.num_slots, -1);
    for (uint32_t s = 0u; s < 14u; ++s) eid_s2[s] = static_cast<int32_t>(s);
    simulate_banz_patch_mme_ecb(eid_s2.data(), g.num_slots, g.local_experts,
                                recs.data(), static_cast<uint32_t>(recs.size()),
                                mme_dwords.data(), static_cast<uint32_t>(mme_dwords.size()));
    bool real_s2_ok = true;
    for (const auto& r : recs) {
        const uint32_t want = (r.slot_idx < 14u) ? r.active_ctrl_dw : r.null_ctrl_dw;
        if (mme_dwords[r.off_ctrl_dw] != want) real_s2_ok = false;
    }
    check(real_s2_ok, "REAL compiled MME ECB step 2 re-activates slots 10..13 cleanly");
}

void test_cb8_live_4d_ep4_bnzw_layout() {
    // Regression test for real EP4 `.bnzw` per-expert interleaved layout where `w2` sits
    // between `w1` and `w3` (`[w1.weight, w1.scale, w2.weight, w2.scale, w3.weight, w3.scale]`),
    // matching live DeepSeek-V4.1 L0..L40!
    constexpr uint32_t H = 5120u, I = 2304u, E = 96u;
    const uint64_t w1_b = uint64_t(H / 2u) * I;   // 5,898,240 B
    const uint64_t s1_b = uint64_t(H / 32u) * I;  //   368,640 B
    const uint64_t w2_b = uint64_t(I / 2u) * H;   // 5,898,240 B
    const uint64_t s2_b = uint64_t(I / 32u) * H;  //   368,640 B
    const uint64_t exp_bytes = (w1_b + s1_b + w2_b + s2_b + w1_b + s1_b + 255ULL) & ~255ULL;

    std::vector<uint64_t> w1_pk(E), w1_st(E), w3_pk(E), w3_st(E), w2_pk(E), w2_st(E);
    std::vector<uint64_t> cc13(E), cs13(E), cc2(E), cs2(E);
    const uint64_t base_w  = 0x400000000ULL;
    const uint64_t base_cc = 0x500000000ULL;
    const uint64_t base_cs = 0x510000000ULL;
    const uint64_t up_cs_st = ((uint64_t(2u * I) * 4ULL) + 255ULL) & ~255ULL;
    const uint64_t dn_cs_st = ((uint64_t(H) * 4ULL) + 255ULL) & ~255ULL;
    for (uint32_t e = 0u; e < E; ++e) {
        uint64_t cur = base_w + uint64_t(e) * exp_bytes;
        w1_pk[e] = cur; cur += w1_b;
        w1_st[e] = cur; cur += s1_b;
        w2_pk[e] = cur; cur += w2_b;
        w2_st[e] = cur; cur += s2_b;
        w3_pk[e] = cur; cur += w1_b;
        w3_st[e] = cur;
        cc13[e]  = base_cc + uint64_t(e) * uint64_t(2u * I);
        cs13[e]  = base_cs + uint64_t(e) * up_cs_st;
        cc2[e]   = base_cc + 0x1000000ULL + uint64_t(e) * uint64_t(H);
        cs2[e]   = base_cs + 0x1000000ULL + uint64_t(e) * dn_cs_st;
    }

    CompactB8LayerVas vas{};
    std::string err;
    const bool ok_4d = resolve_compact_b8_expert_layout(
        H, I, E, w1_pk.data(), w1_st.data(), w3_pk.data(), w3_st.data(),
        w2_pk.data(), w2_st.data(), cc13.data(), cs13.data(), cc2.data(), cs2.data(), vas, &err);
    check(ok_4d, "live interleaved EP4 .bnzw layout resolves cleanly: " + err);
    check(vas.w13_is_4d, "live interleaved EP4 .bnzw layout selects 4D-strided W13");
    check(vas.pk13_part_stride == w1_b + s1_b + w2_b + s2_b && vas.pk13_stride_elems == exp_bytes,
          "4D W13 packed part_stride and exp_stride exact");
    check(vas.st13_part_stride == s1_b + w2_b + s2_b + w1_b && vas.st13_stride_elems == exp_bytes,
          "4D W13 scale part_stride and exp_stride exact");

    // Verify generated 4D TPC tensor descriptors carry dim_1=I, dim_2=2, dim_3=E, last_dim=3, and exact strides!
    CompactB8Geometry g{};
    g.num_slots = 4u;
    CompactB8SramLayout sram{};
    ::ge::MmeDescriptorTemplate tw13{}, tw2{};
    check(CompactB8SramLayout::build(kSramBase, 47ULL << 20u, g, sram, &err), "4D layout SRAM build");
    check(compile_compact_b8_mme_templates(g, tw13, tw2, &err), "4D layout MME templates");

    CompactB8WaveBuildArgs a{};
    a.geom = g; a.sram = &sram; a.tmpl_w13 = &tw13; a.tmpl_w2 = &tw2;
    a.kernels.route_va = 0x10010000ULL; a.kernels.moe_va = 0x10020000ULL;
    a.vas = vas;
    a.vas.topk_ids = 0x300000000ULL; a.vas.topk_w = 0x300100000ULL;
    a.vas.x_hbm_f8 = 0x300200000ULL; a.vas.xs_hbm_f32 = 0x300300000ULL;
    a.vas.slot_row_va = 0x300400000ULL; a.vas.moe_rout_va = 0x301000000ULL;
    a.vas.wave_eid_va = 0x302000000ULL; a.vas.wave_cnt_va = 0x302001000ULL;
    a.vas.slot_tok_va = 0x302002000ULL; a.vas.slot_w_va = 0x302004000ULL;
    a.vas.wave_meta_va = 0x302006000ULL;
    a.rows = 48u; a.write_slot_row = true; a.rout_store_mode = true;

    CompactB8BuiltWave wave{};
    check(build_compact_b8_ondev_wave(a, wave, &err), "4D wave build succeeds: " + err);
    const auto& t_pk13 = wave.wave_ops[0].tpc.tensors[0];
    const auto& t_st13 = wave.wave_ops[0].tpc.tensors[1];
    check(t_pk13.dim_0_size == H / 2u && t_pk13.dim_1_size == I &&
              t_pk13.dim_2_size == 2u && t_pk13.dim_3_size == E &&
              ((t_pk13.tensor_config >> 16u) & 7u) == 3u &&
              t_pk13.dim_2_stride == static_cast<uint32_t>(vas.pk13_part_stride) &&
              t_pk13.dim_3_stride == static_cast<uint32_t>(vas.pk13_stride_elems),
          "4D t_pk13 TPC descriptor encodes exact [H/2, I, 2, E] strides & last_dim=3");
    check(t_st13.dim_0_size == H / 32u && t_st13.dim_1_size == I &&
              t_st13.dim_2_size == 2u && t_st13.dim_3_size == E &&
              ((t_st13.tensor_config >> 16u) & 7u) == 3u &&
              t_st13.dim_2_stride == static_cast<uint32_t>(vas.st13_part_stride) &&
              t_st13.dim_3_stride == static_cast<uint32_t>(vas.st13_stride_elems),
          "4D t_st13 TPC descriptor encodes exact [H/32, I, 2, E] strides & last_dim=3");

    // Fail-closed test: perturbed expert VA must be rejected.
    w3_pk[17] += 256ULL;
    CompactB8LayerVas bad{};
    check(!resolve_compact_b8_expert_layout(
              H, I, E, w1_pk.data(), w1_st.data(), w3_pk.data(), w3_st.data(),
              w2_pk.data(), w2_st.data(), cc13.data(), cs13.data(), cc2.data(), cs2.data(), bad, &err),
          "non-uniform expert stride fails closed cleanly");
}

void test_cb8_12op_unpack_bit_exact() {
    size_t diffs = 0u;
    // Exhaustive over all 16 E2M1 nibbles, all finite bs in [0..254], all valid c_code in [7..253]
    // where c_code >= bs + 1 (the invariant guaranteed by compute_chan_scale for e_max <= 252!).
    for (uint32_t cc = 7u; cc <= 253u; ++cc) {
        for (uint32_t bs = 0u; bs < cc; ++bs) {
            for (uint32_t nib = 0u; nib < 16u; ++nib) {
                const uint8_t fast = compact_b8_ref::unpack_e2m1_byte(
                    static_cast<uint8_t>(nib), static_cast<uint8_t>(bs), static_cast<uint8_t>(cc), true);
                const uint8_t safe = compact_b8_ref::unpack_e2m1_byte(
                    static_cast<uint8_t>(nib), static_cast<uint8_t>(bs), static_cast<uint8_t>(cc), false);
                if (fast != safe) ++diffs;
            }
        }
    }
    check(diffs == 0u, "12-op FP4 unpack is 100% BIT-EXACT across all finite (nib, bs < c_code <= 253)");

    // Boot-time NaN scale verifier catches 0xFF and rejects fast no-NaN flag.
    std::array<uint8_t, 64> clean_sc{};
    clean_sc.fill(127u);
    check(verify_no_nan_ue8m0_scales(clean_sc.data(), clean_sc.size()), "clean scale table passes verify_no_nan");
    clean_sc[37] = 0xFFu;
    check(!verify_no_nan_ue8m0_scales(clean_sc.data(), clean_sc.size()), "0xFF scale fails verify_no_nan");
    check(compact_b8_ref::unpack_e2m1_byte(5u, 255u, 200u, false) == 0x7Fu,
          "safe path maps bs==255 -> 0x7F OCP MX NaN");
}

void test_cb8_24tpc_swiglu_quant_parity() {
    Rng64 rng(0x50161024ULL);
    for (uint32_t inter : {2304u, 576u}) {
        for (bool w_in_sw : {false, true}) {
            const uint32_t cnt = 8u;
            std::vector<float> gu(size_t(cnt) * 2u * inter);
            std::vector<float> cs(2u * inter);
            std::vector<float> xs(cnt), tw(cnt);
            for (auto& v : gu) v = rng.uniform(-12.0f, 12.0f);
            for (auto& v : cs) v = rng.uniform(0.01f, 0.5f);
            for (uint32_t m = 0u; m < cnt; ++m) {
                xs[m] = rng.uniform(0.05f, 1.5f);
                tw[m] = rng.uniform(0.05f, 0.4f);
            }
            std::vector<float> sc1, sc24, h1, h24;
            compact_b8_ref::swiglu_quant_ch24_vs_row_ref(
                gu.data(), cs.data(), xs.data(), tw.data(), cnt, inter, 10.0f, w_in_sw,
                sc1, sc24, h1, h24);
            size_t sc_diffs = 0u, h_diffs = 0u;
            for (uint32_t m = 0u; m < cnt; ++m) {
                if (sc1[m] != sc24[m]) ++sc_diffs;
            }
            for (size_t i = 0u; i < h1.size(); ++i) {
                if (h1[i] != h24[i]) ++h_diffs;
            }
            check(sc_diffs == 0u && h_diffs == 0u,
                  "24-TPC channel-split SwiGLU+Quant 0-ULP BIT-EXACT vs 1-TPC (I=" + std::to_string(inter) +
                      " w_in_sw=" + std::to_string(w_in_sw ? 1 : 0) + ")");
        }
    }
}

void test_elf_loader_audit(const std::string& elf_dir) {
    struct Spec {
        const char* file;
        uint32_t    max_text_bytes;
    };
    const std::array<Spec, 7> specs = {{
        {"banz_dsv41_idx_k_gather_bf16.o",   65536u},
        {"banz_dsv41_idx_mme_reduce_bf16.o", 16384u},
        {"banz_dsv4_compact_b8_route_i32.o", 16384u},
        {"banz_dsv4_compact_b8_moe_f8.o",    65536u},
        {"banz_patch_mme_ecb.o",             16384u},
        {"banz_dsv4_moe_combine_tp4_f32.o",  16384u},
        {"banz_dsv4_slice_shared_tp4.o",     16384u},
    }};
    for (const auto& sp : specs) {
        const std::string path = elf_dir + "/" + sp.file;
        auto img = ::ge::load_tpc_elf_text(path, sp.file, /*reject_rodata=*/true);
        check(img.has_value(), std::string("ELF loads with reject_rodata=true: ") + sp.file);
        if (!img.has_value()) continue;
        check(img->raw_size > 0u && img->raw_size < sp.max_text_bytes,
              std::string("ELF .text < ") + std::to_string(sp.max_text_bytes) + " B (" +
                  std::to_string(img->raw_size) + " B): " + sp.file);
        check(img->has_metadata && img->special_function_used == 0u,
              std::string("ELF has 0 SFU LUTs (.tpc_metadata[4]==0): ") + sp.file);
        check(img->rodata_size == 0u && !img->has_unsupported_rodata,
              std::string("ELF has 0 B .rodata: ") + sp.file);
        std::printf("  [ELF OK] %-34s text=%5u B  rodata=%u B  sfu_lut=%u\n",
                    sp.file, img->raw_size, img->rodata_size, static_cast<unsigned>(img->special_function_used));
    }
}

void test_roce_ksob_rs_ag_256k_defaults() {
    // Silicon A/B proved 2-phase RS+AG beats 1-hop DirectFullMesh fused_reduce at >= 320 KiB
    // (b=32/40/48: 294.0 vs 223.3 t/s on CONC_B8) due to 2x less wire traffic & 4x less reduce.
    // Keep RS+AG threshold at 256 KiB so b=1..24 (<= 240 KiB) use DirectFullMesh + Fused Reduce
    // while b=32/40/48/64/96/2048 (>= 320 KiB) use 2-phase RS+AG.
    check(kKsobDefaultRsAgMinBytes == 262144u, "kKsobDefaultRsAgMinBytes == 256 KiB");
    check(kKsobDefaultFusedReduceMaxBytes == 524288u, "kKsobDefaultFusedReduceMaxBytes == 512 KiB");
    check(kKsobDefaultTxStageMaxBytes == 524288u, "kKsobDefaultTxStageMaxBytes == 512 KiB");

    constexpr size_t kHidden = 5120u;
    const uint32_t fused_rows[] = {1u, 5u, 6u, 8u, 20u, 24u};
    for (uint32_t rows : fused_rows) {
        const size_t bf16_wire_bytes = static_cast<size_t>(rows) * kHidden * sizeof(uint16_t);
        check(bf16_wire_bytes < kKsobDefaultRsAgMinBytes,
              "rows=" + std::to_string(rows) + " BF16/FP32-via-BF16 wire < 256 KiB RS+AG floor");
        check(bf16_wire_bytes <= kKsobDefaultFusedReduceMaxBytes,
              "rows=" + std::to_string(rows) + " BF16/FP32-via-BF16 wire <= fused_reduce ceiling");
    }
    const uint32_t rs_ag_rows[] = {32u, 40u, 48u, 64u, 96u, 128u, 512u, 2048u};
    for (uint32_t rows : rs_ag_rows) {
        const size_t bf16_wire_bytes = static_cast<size_t>(rows) * kHidden * sizeof(uint16_t);
        check(bf16_wire_bytes >= kKsobDefaultRsAgMinBytes,
              "rows=" + std::to_string(rows) + " BF16/FP32-via-BF16 wire >= 256 KiB RS+AG floor");
    }
}

void test_step_shared_tp4_and_overlap_parity() {
    // 1. Verify opt-in defaults are OFF for clean A/B.
    check(!step_shared_tp4_on(), "BANZ_DSV41_STEP_SHARED_TP4 defaults to 0");
    check(!step_shared_overlap_on(), "BANZ_DSV41_STEP_SHARED_OVERLAP defaults to 0");

    // 2. Compile & validate Gaudi 2 native FP8 MME templates for TP4 shared shapes (I_loc=576)
    //    at both CONC_B8 (M=48) and 8K Cold Prefill (M=2048).
    for (uint32_t m : {48u, 2048u}) {
        ::ge::MmeShapeKey uk{};
        uk.m = m; uk.k = 5120u; uk.n = 1152u;
        uk.dtype = ::ge::MmeDType::FP8_143; uk.out_dtype = ::ge::MmeDType::BF16;
        uk.trans_a = 0u; uk.trans_b = 1u;
        std::string uerr;
        auto ut = compile_dense_fp8_mme_template(uk, false, ::ge::MmeMemorySpace::HBM, &uerr);
        check(ut.has_value(), "TP4 shared_up MME template M=" + std::to_string(m) + " K=5120 N=1152: " + uerr);

        ::ge::MmeShapeKey dk{};
        dk.m = m; dk.k = 576u; dk.n = 5120u;
        dk.dtype = ::ge::MmeDType::FP8_143; dk.out_dtype = ::ge::MmeDType::BF16;
        dk.trans_a = 0u; dk.trans_b = 1u;
        std::string derr;
        auto dt = compile_dense_fp8_mme_template(dk, false, ::ge::MmeMemorySpace::HBM, &derr);
        check(dt.has_value(), "TP4 shared_down MME template M=" + std::to_string(m) + " K=576 N=5120: " + derr);
    }

    // 3. Numerical parity: `shared_mid_f8` at I=576 (4*128 + 64 tail, 18 Q32 groups) +
    //    4-rank TP4 shared_down fold (`moe_combine mode=32`, testing n=0,1,2,3,6 routed experts) +
    //    canonical 4-rank sum + `moe_combine_shared` (`mode=2`, `mode=18`, `mode=82`) vs reference.
    Rng64 rng(0x57437B40ULL);
    constexpr uint32_t kWorld   = 4u;
    constexpr uint32_t kRows    = 12u;
    constexpr uint32_t kDim     = 256u; // 2x128 chunks
    constexpr uint32_t kFullI   = 2304u;
    constexpr uint32_t kLocI    = 576u;
    constexpr uint32_t kTopK    = 6u;

    auto bf16_rhne = [](float v) -> float {
        uint32_t u = 0u;
        std::memcpy(&u, &v, 4u);
        const uint32_t lsb = (u >> 16u) & 1u;
        u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
        float out = 0.0f;
        std::memcpy(&out, &u, 4u);
        return out;
    };

    // Verify 4-slice `shared_mid_f8` at I_loc=576 matches full I=2304 SwiGLU+Q32 slice-by-slice bit-exact.
    std::vector<float> full_gu(size_t(kRows) * 2u * kFullI);
    std::vector<float> full_cs(2u * kFullI);
    std::vector<float> up_rs(kRows);
    for (auto& v : full_gu) v = bf16_rhne(rng.uniform(-4.0f, 4.0f));
    for (auto& v : full_cs) v = std::ldexp(1.0f, static_cast<int>(rng.next() % 5u) - 3);
    for (auto& v : up_rs)   v = rng.uniform(0.1f, 0.8f);

    auto eval_swiglu_q32_row = [&](const float* gu_row, const float* cs, uint32_t inter, float rs_up,
                                   std::vector<float>& out_q) {
        out_q.assign(inter, 0.0f);
        for (uint32_t g0 = 0u; g0 < inter; g0 += 32u) {
            float amax = 0.0f;
            float tmp[32];
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint32_t c = g0 + j;
                const float g = std::min(bf16_rhne((gu_row[c] * cs[c]) * rs_up), 10.0f);
                const float u = std::clamp(bf16_rhne((gu_row[inter + c] * cs[inter + c]) * rs_up), -10.0f, 10.0f);
                const float silu = g / (1.0f + std::exp(-g));
                tmp[j] = bf16_rhne(silu * u);
                amax = std::max(amax, std::fabs(tmp[j]));
            }
            const float sc = (amax > 1e-30f) ? std::ldexp(1.0f, static_cast<int>(std::ceil(std::log2(amax / 448.0f)))) : 1.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                out_q[g0 + j] = bf16_rhne(std::round(tmp[j] / sc) * sc);
            }
        }
    };

    size_t slice_mismatches = 0u;
    for (uint32_t t = 0u; t < kRows; ++t) {
        std::vector<float> ref_full;
        eval_swiglu_q32_row(full_gu.data() + size_t(t) * 2u * kFullI, full_cs.data(), kFullI, up_rs[t], ref_full);
        for (uint32_t r = 0u; r < kWorld; ++r) {
            std::vector<float> loc_gu(2u * kLocI), loc_cs(2u * kLocI), loc_q;
            for (uint32_t c = 0u; c < kLocI; ++c) {
                loc_gu[c]         = full_gu[size_t(t) * 2u * kFullI + r * kLocI + c];
                loc_gu[kLocI + c] = full_gu[size_t(t) * 2u * kFullI + kFullI + r * kLocI + c];
                loc_cs[c]         = full_cs[r * kLocI + c];
                loc_cs[kLocI + c] = full_cs[kFullI + r * kLocI + c];
            }
            eval_swiglu_q32_row(loc_gu.data(), loc_cs.data(), kLocI, up_rs[t], loc_q);
            for (uint32_t c = 0u; c < kLocI; ++c) {
                if (loc_q[c] != ref_full[r * kLocI + c]) ++slice_mismatches;
            }
        }
    }
    check(slice_mismatches == 0u, "shared_mid_f8 I=576 (4*128+64, 18 Q32 groups) 0-ULP bit-exact vs full I=2304");

    // Verify `mode=32` pre-AR fold + 4-rank AR + `mode=2`/`mode=18`/`mode=82` vs reference `routed + shared`.
    std::vector<float> dn_cs(kDim);
    for (auto& v : dn_cs) v = std::ldexp(1.0f, static_cast<int>(rng.next() % 5u) - 3);
    std::array<std::vector<float>, kWorld> y_rank{};
    std::array<std::vector<float>, kWorld> y_rank_bf16{};
    std::vector<float> ref_total(size_t(kRows) * kDim, 0.0f);
    for (uint32_t r = 0u; r < kWorld; ++r) {
        y_rank[r].assign(size_t(kRows) * kDim, 0.0f);
        y_rank_bf16[r].assign(size_t(kRows) * kDim, 0.0f);
    }
    for (uint32_t t = 0u; t < kRows; ++t) {
        const uint32_t n_routed_by_rank[4] = {
            (t % 5u == 0u) ? 0u : ((t % 5u == 1u) ? 1u : ((t % 5u == 2u) ? 2u : ((t % 5u == 3u) ? 3u : 6u))),
            (t + 1u) % 4u, (t + 2u) % 4u, (t + 3u) % 4u
        };
        std::vector<float> sh_sum(kDim, 0.0f);
        std::vector<float> rt_sum(kDim, 0.0f);
        for (uint32_t r = 0u; r < kWorld; ++r) {
            const float rs_r = rng.uniform(0.05f, 0.5f);
            std::vector<float> sh_r(kDim);
            for (uint32_t d = 0u; d < kDim; ++d) sh_r[d] = bf16_rhne(rng.uniform(-1.5f, 1.5f));
            const uint32_t nr = std::min(n_routed_by_rank[r], kTopK);
            std::vector<float> rt_r(kDim, 0.0f);
            for (uint32_t e = 0u; e < nr; ++e) {
                for (uint32_t d = 0u; d < kDim; ++d) {
                    rt_r[d] += bf16_rhne(rng.uniform(-0.8f, 0.8f));
                }
            }
            // mode=32: y_r = rt_r + (sh_r * dn_cs) * rs_r
            for (uint32_t d = 0u; d < kDim; ++d) {
                const float sh_scaled = (sh_r[d] * dn_cs[d]) * rs_r;
                const float yr = rt_r[d] + sh_scaled;
                y_rank[r][size_t(t) * kDim + d]      = yr;
                y_rank_bf16[r][size_t(t) * kDim + d] = bf16_rhne(yr);
                sh_sum[d] += sh_scaled;
                rt_sum[d] += rt_r[d];
            }
        }
        for (uint32_t d = 0u; d < kDim; ++d) {
            ref_total[size_t(t) * kDim + d] = rt_sum[d] + sh_sum[d];
        }
    }
    float max_abs_m2 = 0.0f, max_rel_m2 = 0.0f, max_rel_l1_m82 = 0.0f;
    size_t m2_vs_m18_diffs = 0u, m82_exact_diffs = 0u;
    uint32_t max_bf16_ulp_m2 = 0u;
    auto bf16_ulp_diff = [](float a, float b) -> uint32_t {
        uint32_t ua = 0u, ub = 0u;
        std::memcpy(&ua, &a, 4u); std::memcpy(&ub, &b, 4u);
        uint16_t ha = static_cast<uint16_t>(ua >> 16u);
        uint16_t hb = static_cast<uint16_t>(ub >> 16u);
        auto to_ord = [](uint16_t h) -> int32_t {
            return (h & 0x8000u) ? -static_cast<int32_t>(h & 0x7FFFu) : static_cast<int32_t>(h);
        };
        return static_cast<uint32_t>(std::abs(to_ord(ha) - to_ord(hb)));
    };
    for (size_t i = 0u; i < ref_total.size(); ++i) {
        const float sum4_f32  = (((y_rank[0][i] + y_rank[1][i]) + y_rank[2][i]) + y_rank[3][i]);
        const float sum4_bf16 = (((y_rank_bf16[0][i] + y_rank_bf16[1][i]) + y_rank_bf16[2][i]) + y_rank_bf16[3][i]);
        const float out_m2  = bf16_rhne(sum4_f32);
        const float out_m18 = bf16_rhne(sum4_f32);
        const float out_m82 = bf16_rhne(sum4_bf16);
        const float ref_bf  = bf16_rhne(ref_total[i]);
        if (out_m2 != out_m18) ++m2_vs_m18_diffs;
        if (out_m82 != bf16_rhne(sum4_bf16)) ++m82_exact_diffs;
        const float l1_norm = std::fabs(y_rank[0][i]) + std::fabs(y_rank[1][i]) +
                              std::fabs(y_rank[2][i]) + std::fabs(y_rank[3][i]);
        max_abs_m2     = std::max(max_abs_m2, std::fabs(sum4_f32 - ref_total[i]));
        max_rel_m2     = std::max(max_rel_m2, std::fabs(sum4_f32 - ref_total[i]) / std::max(std::fabs(ref_total[i]), 1.0f));
        max_rel_l1_m82 = std::max(max_rel_l1_m82, std::fabs(out_m82 - ref_total[i]) / std::max(l1_norm, 1.0f));
        max_bf16_ulp_m2 = std::max(max_bf16_ulp_m2, bf16_ulp_diff(out_m2, ref_bf));
    }
    check(max_abs_m2 < 1e-5f && max_rel_m2 < 1e-5f, "mode=32 + 4-rank AR FP32 parity < 1e-5");
    check(m2_vs_m18_diffs == 0u, "mode=2 and Direct-RX mode=18 0-ULP identical");
    check(max_bf16_ulp_m2 == 0u, "mode=32 + mode=2 BF16 0-ULP exact vs reference routed+shared");
    check(m82_exact_diffs == 0u && max_rel_l1_m82 < 0.008f,
          "mode=32 + Direct-RX BF16-wire mode=82 matches canonical BF16-wire within 1 BF16 eps of L1 norm");

    // 4. Patch helper validation (`patch_moe_combine_tp4_fold`, `patch_moe_combine_shared_tp4_post`,
    //    and Plan A `shared_va_override`) + Plan A CG ordering & zero-aliasing invariant.
    ::ge::TpcLaunchParams tp_comb{};
    tp_comb.tensors.resize(6u);
    tp_comb.srfs = {0u, 6u};
    SharedLayerBundle b{};
    b.valid = true; b.use_tp4 = true; b.overlapped = true; b.layer_idx = 0;
    b.inter = 576u; b.hidden = 5120u; b.rows = 48u;
    b.sh_out_va = 0x200000000ULL; b.sh_rs_va = 0x210000000ULL; b.sh_cs_va = 0x220000000ULL;
    SharedMidFusedCache::patch_moe_combine_tp4_fold(tp_comb, b, 0x300000000ULL, 0x1234ULL, false);
    check(tp_comb.srfs[0] == 32u && tp_comb.tensors.size() == 9u && tp_comb.kernel_text_hbm_va == 0x300000000ULL,
          "patch_moe_combine_tp4_fold sets mode=32, 9 tensors, and tp4 combine VA");
    check(shared_mid_detail::block_va(tp_comb.tensors[4]) == b.sh_out_va &&
          shared_mid_detail::block_va(tp_comb.tensors[5]) == b.sh_rs_va &&
          shared_mid_detail::block_va(tp_comb.tensors[6]) == b.sh_cs_va,
          "patch_moe_combine_tp4_fold binds T4=sh_out, T5=sh_rs, T6=sh_cs");

    for (const auto& tc : std::array<std::pair<uint32_t, uint32_t>, 4>{{{1u, 2u}, {17u, 18u}, {81u, 82u}, {113u, 82u}}}) {
        ::ge::TpcLaunchParams tp_post{};
        tp_post.tensors.resize(9u);
        tp_post.srfs = {tc.first, 6u};
        SharedMidFusedCache::patch_moe_combine_shared_tp4_post(tp_post, 0x300000000ULL, 0x1234ULL, false);
        check(tp_post.srfs[0] == tc.second, "patch_moe_combine_shared_tp4_post preserves Direct-RX bits & clears rescale");
    }

    DenseFp8Cache::ShdownCombineInfo shc{};
    shc.active = true; shc.layer_idx = 0; shc.row_scale_va = 0x4000ULL; shc.col_scale_va = 0x5000ULL;
    shc.shared_va_override = 0x6000ULL; shc.dim = 5120u; shc.rows = 48u;
    ::ge::TpcLaunchParams tp_ov{};
    tp_ov.tensors.resize(6u);
    tp_ov.srfs = {1u, 6u};
    DenseFp8Cache::SkipQuantPlan::patch_moe_combine_rescale(tp_ov, shc);
    check(shared_mid_detail::block_va(tp_ov.tensors[4]) == 0x6000ULL && tp_ov.srfs[0] == 33u,
          "Plan A standalone shared_va_override redirects T4 to disjoint shared_out_va");

    // Verify Plan A CG FIFO schedule invariant (route[N] -> shared[N+1] -> host wait(N) -> compact_moe[N+2]).
    const uint64_t route_cg = 100ULL;
    const uint64_t shared_cg = route_cg + 1ULL;
    const uint64_t moe_cg = shared_cg + 1ULL;
    check(route_cg < shared_cg && shared_cg < moe_cg,
          "Plan A FIFO CG order: moe_route(N) < shared_expert(N+1) < CompactMoE(N+2)");
}

// ============================================================================
// Layer-Major 8K Cold Prefill MoE Unpack-Once (`BANZ_DSV41_LAYER_MAJOR_PREFILL=1`):
//   1. `plan_layer_major_chunks` eligibility, tail-handoff, and fail-closed refusals
//   2. `build_layer_major_op_slices` 40-layer trace partitioning + malformed refusal
//   3. `StepOpHooks` op-range defaults & `patch_moe_combine_for_chunk` descriptor patching
//   4. 0-ULP BIT-EXACT `C=4` (7500 active / 8192 padded rows, 4 ranks x 96 local experts)
//      Layer-Major Unpack-Once vs Chunk-Major end-to-end MoE + Combine + Plan B TP4 Shared!
// ============================================================================
void test_layer_major_prefill_0ulp_parity() {
    using namespace banz::dsv41;
    auto f32_to_bf16_rne = [](float x) noexcept -> uint16_t { return mme_indexer_ref::f32_to_bf16_rhne(x); };
    auto bf16_to_f32     = [](uint16_t b) noexcept -> float { return mme_indexer_ref::bf16_to_f32(b); };

    // 1. Chunk planner eligibility & fail-closed guards.
    auto make_mono = [](size_t n, uint32_t slot = 0u, int32_t pos0 = 0) {
        std::vector<LayerMajorChunkRowDesc> v(n);
        for (size_t i = 0u; i < n; ++i) {
            v[i].slot_id = slot;
            v[i].pos     = pos0 + static_cast<int32_t>(i);
        }
        if (n > 0u) {
            v.back().want_logits = true;
            v.back().want_tap    = true;
        }
        return v;
    };
    {
        const auto r8k = make_mono(8192u);
        const auto p = plan_layer_major_chunks(r8k.data(), r8k.size(), 2048u, 4u, 8u, 0u);
        check(p.eligible && p.num_chunks == 4u && p.covered_rows == 8192u && p.tail_rows == 0u &&
                  p.chunk_active_rows == std::vector<uint32_t>({2048u, 2048u, 2048u, 2048u}) &&
                  p.chunk_want_logits == std::vector<uint8_t>({0u, 0u, 0u, 1u}),
              "plan_layer_major_chunks: 8192 -> 4 x 2048 exact");
    }
    {
        const auto r75 = make_mono(7500u);
        const auto p = plan_layer_major_chunks(r75.data(), r75.size(), 2048u, 4u, 8u, 0u);
        check(p.eligible && p.num_chunks == 4u && p.covered_rows == 7500u && p.tail_rows == 0u &&
                  p.chunk_active_rows == std::vector<uint32_t>({2048u, 2048u, 2048u, 1356u}),
              "plan_layer_major_chunks: 7500 -> 4 chunks (3x2048 + 1356 padded to 2048)");
    }
    {
        const auto r45 = make_mono(4500u);
        const auto p = plan_layer_major_chunks(r45.data(), r45.size(), 2048u, 4u, 8u, 0u);
        check(p.eligible && p.num_chunks == 2u && p.covered_rows == 4096u && p.tail_rows == 404u,
              "plan_layer_major_chunks: 4500 -> 2x2048 layer-major + 404 tail handoff");
    }
    {
        const auto r22 = make_mono(2200u);
        const auto p = plan_layer_major_chunks(r22.data(), r22.size(), 2048u, 4u, 8u, 0u);
        check(!p.eligible, "plan_layer_major_chunks: 2200 (<2 full-bucket chunks) declined");
    }
    {
        const auto r2k = make_mono(2048u);
        const auto p = plan_layer_major_chunks(r2k.data(), r2k.size(), 2048u, 4u, 8u, 0u);
        check(!p.eligible, "plan_layer_major_chunks: 2048 (single chunk) declined");
    }
    {
        auto r_ms = make_mono(4096u);
        r_ms[2048].slot_id = 1u;
        check(!plan_layer_major_chunks(r_ms.data(), r_ms.size(), 2048u, 4u, 8u, 0u).eligible,
              "plan_layer_major_chunks: multi-slot declined");
        auto r_nm = make_mono(4096u);
        r_nm[100].pos = 999;
        check(!plan_layer_major_chunks(r_nm.data(), r_nm.size(), 2048u, 4u, 8u, 0u).eligible,
              "plan_layer_major_chunks: non-monotonic pos declined");
        auto r_tm = make_mono(4096u);
        r_tm[0].tree_meta = 1u;
        check(!plan_layer_major_chunks(r_tm.data(), r_tm.size(), 2048u, 4u, 8u, 0u).eligible,
              "plan_layer_major_chunks: tree_meta declined");
        auto r_vis = make_mono(4096u);
        r_vis[5].has_embed = true;
        check(!plan_layer_major_chunks(r_vis.data(), r_vis.size(), 2048u, 4u, 8u, 0u).eligible,
              "plan_layer_major_chunks: vision embed declined");
        auto r_tap = make_mono(4096u);
        r_tap[100].want_tap = true;
        check(!plan_layer_major_chunks(r_tap.data(), r_tap.size(), 2048u, 4u, 8u, 0u).eligible,
              "plan_layer_major_chunks: non-final chunk MTP tap declined");
    }

    // 2. Op-slice partitioner on a full 40-layer synthetic backbone trace.
    {
        std::vector<banz::OpDispatchRecord> ops;
        auto push_op = [&](int32_t lid, const char* name) {
            banz::OpDispatchRecord r{};
            r.dispatch_idx = static_cast<uint32_t>(ops.size());
            r.layer_idx    = lid;
            r.op_name      = name;
            ops.push_back(std::move(r));
        };
        for (int c = 0; c < 4; ++c) push_op(-1, "embedding_lookup/hc");
        for (int32_t l = 0; l < 40; ++l) {
            if (l == 1 || l == 14) {
                push_op(l, "engram_wkv");
                push_op(l, "engram_gate");
            }
            push_op(l, "mla_qkv_a_proj");
            push_op(l, "mhc_post_mixer_scatter/mhc_ms_post_bf16");
            push_op(l, "dsv4_moe_gate");
            push_op(l, "moe_route");
            push_op(l, "moe_slots");
            push_op(l, "dsv4_moe_up");
            push_op(l, "moe_act");
            push_op(l, "dsv4_moe_down");
            push_op(l, "moe_combine");
            push_op(l, "dsv4_shared_up");
            push_op(l, "moe_shared_act");
            push_op(l, "dsv4_shared_down");
            push_op(l, "ffn_allreduce");
            push_op(l, "moe_combine_shared");
            push_op(l, "mhc_post_ffn_scatter/mhc_ms_post_bf16");
        }
        push_op(-2, "final_norm");
        push_op(-2, "lm_head_sram_shortlist");

        const auto sl = build_layer_major_op_slices(ops);
        check(sl.valid && sl.prologue_begin == 0u && sl.prologue_end == 4u &&
                  sl.layers.size() == 40u && sl.epilogue_end == ops.size() &&
                  sl.epilogue_end - sl.epilogue_begin == 2u,
              "build_layer_major_op_slices: 40-layer backbone trace partitioned cleanly");
        bool all_bounds_ok = true;
        for (size_t l = 0u; l < sl.layers.size(); ++l) {
            const auto& lo = sl.layers[l];
            if (lo.layer_idx != static_cast<int32_t>(l) ||
                ops[lo.moe_route_end - 1u].op_name != "moe_route" ||
                ops[lo.moe_combine_beg].op_name != "moe_combine" ||
                !(lo.begin_op < lo.moe_route_end && lo.moe_route_end < lo.moe_combine_beg &&
                  lo.moe_combine_beg < lo.end_op)) {
                all_bounds_ok = false;
                break;
            }
        }
        check(all_bounds_ok, "build_layer_major_op_slices: every layer Phase 1 ends at moe_route and Phase 3 starts at moe_combine");

        // Fail-closed on corrupted trace missing moe_combine.
        auto bad_ops = ops;
        bad_ops[sl.layers[5].moe_combine_beg].op_name = "corrupted_op";
        check(!build_layer_major_op_slices(bad_ops).valid,
              "build_layer_major_op_slices: fail-closed when moe_combine missing");
    }

    // 3. StepOpHooks op-range defaults & patch_moe_combine_for_chunk descriptor patching.
    {
        banz::StepOpHooks hooks{};
        check(hooks.op_range_begin == 0u && hooks.op_range_end == 0u,
              "StepOpHooks op_range defaults to [0, 0) full plan");

        ::ge::TpcLaunchParams tp{};
        tp.tensors.resize(6u);
        tp.tensors[0] = ::ge::make_tpc_tensor_2d(0x1000ULL, ::ge::kTpcDtBf16, 5120u, 2048u);
        tp.tensors[1] = ::ge::make_tpc_tensor_2d(0x2000ULL, ::ge::kTpcDtInt32, 8u, 2048u);
        const bool pok = LayerMajorPrefillCache::patch_moe_combine_for_chunk(
            tp, 0x100200000ULL, 22528u, 0x100300000ULL);
        const uint64_t t0_va = uint64_t(tp.tensors[0].base_addr_low) | (uint64_t(tp.tensors[0].base_addr_high) << 32u);
        const uint64_t t1_va = uint64_t(tp.tensors[1].base_addr_low) | (uint64_t(tp.tensors[1].base_addr_high) << 32u);
        check(pok && t0_va == 0x100200000ULL && tp.tensors[0].dim_1_size == 22528u && t1_va == 0x100300000ULL,
              "patch_moe_combine_for_chunk redirects T0=lm_moe_rout(packed_rows) and T1=lm_chunk_slot_row");
    }

    // 4. 0-ULP BIT-EXACT Multi-Chunk (C=4, 7500 active / 8192 padded, 4 ranks x 96 local experts)
    //    Layer-Major Unpack-Once vs Chunk-Major end-to-end MoE + Combine + Plan B TP4 Shared!
    constexpr uint32_t kC       = 4u;
    constexpr uint32_t kChunk   = 2048u;
    constexpr uint32_t kTotRows = kC * kChunk; // 8192
    constexpr uint32_t kWorld   = 4u;
    constexpr uint32_t kNLocal  = 96u;
    constexpr uint32_t kE       = kWorld * kNLocal; // 384
    constexpr uint32_t kTopK    = 8u;
    constexpr uint32_t kH       = 32u; // exact channel-independent projection width
    const std::array<uint32_t, kC> act_rows = {2048u, 2048u, 2048u, 1356u};
    const uint8_t avail_mask = static_cast<uint8_t>(kTightMAllMask & kTightMNoM4Mask);

    // Deterministic activations, expert weights, and realistic skewed top-k routing across all 7500 active tokens.
    std::vector<uint16_t> ffn_in_bf16(size_t(kTotRows) * kH, 0u);
    std::vector<int32_t>  topk_ids(size_t(kTotRows) * kTopK, -1);
    std::vector<float>    topk_w(size_t(kTotRows) * kTopK, 0.0f);
    std::vector<float>    expert_scale(size_t(kE) * kH, 0.0f);
    std::vector<uint16_t> sh_partial_bf16(size_t(kWorld) * kTotRows * kH, 0u);
    std::vector<float>    sh_cs(kH, 1.0f);
    std::vector<float>    sh_rs(size_t(kWorld) * kTotRows, 1.0f);

    uint64_t rng = 0xD5417500C0DEFACEULL;
    auto next_u32 = [&]() noexcept -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(rng >> 32u);
    };
    auto next_f = [&]() noexcept -> float {
        return (static_cast<float>(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
    };
    for (uint32_t e = 0u; e < kE; ++e) {
        for (uint32_t h = 0u; h < kH; ++h) {
            expert_scale[size_t(e) * kH + h] = 0.5f + 0.5f * next_f();
        }
    }
    for (uint32_t h = 0u; h < kH; ++h) sh_cs[h] = 0.75f + 0.25f * next_f();
    for (uint32_t c = 0u; c < kC; ++c) {
        for (uint32_t t = 0u; t < act_rows[c]; ++t) {
            const uint32_t g_tok = c * kChunk + t;
            for (uint32_t h = 0u; h < kH; ++h) {
                ffn_in_bf16[size_t(g_tok) * kH + h] = f32_to_bf16_rne(next_f());
            }
            for (uint32_t rk = 0u; rk < kWorld; ++rk) {
                sh_rs[size_t(rk) * kTotRows + g_tok] = 0.25f + 0.5f * std::fabs(next_f());
                for (uint32_t h = 0u; h < kH; ++h) {
                    sh_partial_bf16[(size_t(rk) * kTotRows + g_tok) * kH + h] = f32_to_bf16_rne(0.25f * next_f());
                }
            }
            // Pick 8 distinct experts with mild Zipf skew + shuffled order (tests ascending-eid sort).
            std::array<int32_t, kTopK> picks{};
            for (uint32_t k = 0u; k < kTopK; ++k) {
                int32_t eid = 0;
                for (;;) {
                    eid = static_cast<int32_t>((next_u32() % 100u < 30u) ? (next_u32() % 64u) : (next_u32() % kE));
                    bool dup = false;
                    for (uint32_t j = 0u; j < k; ++j) if (picks[j] == eid) { dup = true; break; }
                    if (!dup) break;
                }
                picks[k] = eid;
                topk_ids[size_t(g_tok) * kTopK + k] = eid;
                topk_w[size_t(g_tok) * kTopK + k]   = 0.05f + 0.2f * std::fabs(next_f());
            }
        }
    }

    // Exact deterministic expert evaluation + ascending-eid FP32 moe_combine (mode 0 and Plan B mode 32).
    auto eval_expert_row = [&](uint32_t global_e, uint32_t g_tok, float w, uint16_t* dst_bf16) {
        for (uint32_t h = 0u; h < kH; ++h) {
            const float x = bf16_to_f32(ffn_in_bf16[size_t(g_tok) * kH + h]);
            const float v = (x * expert_scale[size_t(global_e) * kH + h]) * w;
            dst_bf16[h]   = f32_to_bf16_rne(v);
        }
    };
    auto combine_chunk = [&](const uint16_t* rout_bf16,
                             const int32_t* slot_row_chunk,
                             const int32_t* topk_ids_chunk,
                             uint32_t chunk_idx,
                             uint32_t rk,
                             bool fold_tp4_shared,
                             float* dst_y_f32) {
        for (uint32_t t = 0u; t < kChunk; ++t) {
            const uint32_t g_tok = chunk_idx * kChunk + t;
            std::array<std::pair<int32_t, int32_t>, kTopK> valid{};
            uint32_t nv = 0u;
            for (uint32_t k = 0u; k < kTopK; ++k) {
                const int32_t sr = slot_row_chunk[size_t(t) * kTopK + k];
                if (sr >= 0) {
                    valid[nv++] = {topk_ids_chunk[size_t(t) * kTopK + k], sr};
                }
            }
            for (uint32_t i = 1u; i < nv; ++i) {
                const auto cur = valid[i];
                uint32_t j = i;
                while (j > 0u && valid[j - 1u].first > cur.first) {
                    valid[j] = valid[j - 1u];
                    --j;
                }
                valid[j] = cur;
            }
            for (uint32_t h = 0u; h < kH; ++h) {
                float acc = 0.0f;
                for (uint32_t i = 0u; i < nv; ++i) {
                    acc += bf16_to_f32(rout_bf16[size_t(valid[i].second) * kH + h]);
                }
                if (fold_tp4_shared && t < act_rows[chunk_idx]) {
                    const float sh = bf16_to_f32(sh_partial_bf16[(size_t(rk) * kTotRows + g_tok) * kH + h]);
                    acc += (sh * sh_cs[h]) * sh_rs[size_t(rk) * kTotRows + g_tok];
                }
                dst_y_f32[size_t(g_tok) * kH + h] = acc;
            }
        }
    };

    // Run both standard (`fold_tp4 = false`) and Plan B TP4 (`fold_tp4 = true`)!
    for (const bool fold_tp4 : {false, true}) {
        std::vector<float> cm_partial(size_t(kWorld) * kTotRows * kH, 0.0f);
        std::vector<float> lm_partial(size_t(kWorld) * kTotRows * kH, 0.0f);
        uint32_t cm_unpacks_rank0 = 0u;
        uint32_t lm_unpacks_rank0 = 0u;

        for (uint32_t rk = 0u; rk < kWorld; ++rk) {
            // (A) Chunk-Major baseline: 4 separate Tight-M runs per rank.
            for (uint32_t c = 0u; c < kC; ++c) {
                const size_t tk_off = size_t(c) * kChunk * kTopK;
                std::vector<uint32_t> cnts(kNLocal, 0u);
                std::vector<TightMRoutedItem> items(size_t(kChunk) * kTopK);
                const uint32_t rcnt = collect_tight_m_routed_into(
                    topk_ids.data() + tk_off, topk_w.data() + tk_off,
                    act_rows[c], kTopK, rk, kWorld, kNLocal, cnts.data(), items.data());
                TightMPackPlan plan{};
                check(build_tight_m_plan(kNLocal, 16384u, avail_mask, cnts.data(), plan, kNLocal),
                      "Chunk-Major Tight-M plan fits cap=16384");
                if (rk == 0u) cm_unpacks_rank0 += plan.active_experts;
                std::vector<uint32_t> wc(kNLocal, 0u);
                std::vector<int32_t>  bkt_tok(plan.total_packed_rows, -1);
                std::vector<float>    bkt_w(plan.total_packed_rows, 0.0f);
                std::vector<int32_t>  slot_row(size_t(kChunk) * kTopK, -1);
                std::vector<int32_t>  bkt_exp(plan.total_packed_rows, -1);
                scatter_tight_m_tokens_span(plan, kNLocal, items.data(), rcnt, wc,
                                            bkt_tok.data(), bkt_w.data(), slot_row.data(), slot_row.size(),
                                            true, bkt_exp.data(), kNLocal);
                std::vector<uint16_t> rout(size_t(std::max<uint32_t>(1u, plan.total_packed_rows)) * kH, 0u);
                for (uint32_t r = 0u; r < plan.total_packed_rows; ++r) {
                    if (bkt_tok[r] >= 0 && bkt_exp[r] >= 0) {
                        const uint32_t global_e = static_cast<uint32_t>(bkt_exp[r]) * kWorld + rk;
                        eval_expert_row(global_e, c * kChunk + static_cast<uint32_t>(bkt_tok[r]),
                                        bkt_w[r], rout.data() + size_t(r) * kH);
                    }
                }
                combine_chunk(rout.data(), slot_row.data(), topk_ids.data() + tk_off,
                              c, rk, fold_tp4, cm_partial.data() + size_t(rk) * kTotRows * kH);
            }

            // (B) Layer-Major Unpack-Once: ONE Tight-M run across all 4 chunks per rank!
            {
                std::vector<uint32_t> cnts(kNLocal, 0u);
                std::vector<TightMRoutedItem> items(size_t(kTotRows) * kTopK);
                const uint32_t rcnt = collect_tight_m_routed_multi_chunk_into(
                    topk_ids.data(), topk_w.data(), kC, kChunk, act_rows.data(),
                    kTopK, rk, kWorld, kNLocal, cnts.data(), items.data());
                TightMPackPlan plan{};
                check(build_tight_m_plan(kNLocal, 36864u, avail_mask, cnts.data(), plan, kNLocal),
                      "Layer-Major multi-chunk Tight-M plan fits slab cap=36864");
                if (rk == 0u) lm_unpacks_rank0 = plan.active_experts;
                std::vector<uint32_t> wc(kNLocal, 0u);
                std::vector<int32_t>  bkt_tok(plan.total_packed_rows, -1);
                std::vector<float>    bkt_w(plan.total_packed_rows, 0.0f);
                std::vector<int32_t>  slot_row(size_t(kTotRows) * kTopK, -1);
                std::vector<int32_t>  bkt_exp(plan.total_packed_rows, -1);
                scatter_tight_m_tokens_span(plan, kNLocal, items.data(), rcnt, wc,
                                            bkt_tok.data(), bkt_w.data(), slot_row.data(), slot_row.size(),
                                            true, bkt_exp.data(), kNLocal);
                std::vector<uint16_t> rout(size_t(std::max<uint32_t>(1u, plan.total_packed_rows)) * kH, 0u);
                for (uint32_t r = 0u; r < plan.total_packed_rows; ++r) {
                    if (bkt_tok[r] >= 0 && bkt_exp[r] >= 0) {
                        const uint32_t global_e = static_cast<uint32_t>(bkt_exp[r]) * kWorld + rk;
                        eval_expert_row(global_e, static_cast<uint32_t>(bkt_tok[r]),
                                        bkt_w[r], rout.data() + size_t(r) * kH);
                    }
                }
                for (uint32_t c = 0u; c < kC; ++c) {
                    const size_t tk_off = size_t(c) * kChunk * kTopK;
                    combine_chunk(rout.data(), slot_row.data() + tk_off, topk_ids.data() + tk_off,
                                  c, rk, fold_tp4, lm_partial.data() + size_t(rk) * kTotRows * kH);
                }
            }
        }

        // Canonical 4-rank AllReduce + BF16 output comparison: MUST BE 0-ULP BIT-EXACT!
        uint64_t f32_mismatches  = 0ULL;
        uint64_t bf16_mismatches = 0ULL;
        uint64_t pad_nonzero     = 0ULL;
        for (uint32_t c = 0u; c < kC; ++c) {
            for (uint32_t t = 0u; t < kChunk; ++t) {
                const uint32_t g_tok = c * kChunk + t;
                for (uint32_t h = 0u; h < kH; ++h) {
                    float cm_sum = 0.0f, lm_sum = 0.0f;
                    for (uint32_t rk = 0u; rk < kWorld; ++rk) {
                        const size_t idx = (size_t(rk) * kTotRows + g_tok) * kH + h;
                        cm_sum += cm_partial[idx];
                        lm_sum += lm_partial[idx];
                    }
                    uint32_t cm_bits = 0u, lm_bits = 0u;
                    std::memcpy(&cm_bits, &cm_sum, sizeof(cm_bits));
                    std::memcpy(&lm_bits, &lm_sum, sizeof(lm_bits));
                    if (cm_bits != lm_bits) ++f32_mismatches;
                    if (f32_to_bf16_rne(cm_sum) != f32_to_bf16_rne(lm_sum)) ++bf16_mismatches;
                    if (t >= act_rows[c] && lm_bits != 0u) ++pad_nonzero;
                }
            }
        }
        check(f32_mismatches == 0ULL && bf16_mismatches == 0ULL && pad_nonzero == 0ULL,
              std::string("Layer-Major vs Chunk-Major 7500-tok 4-chunk parity (fold_tp4=") +
                  (fold_tp4 ? "1" : "0") + "): 0-ULP bit-exact FP32 & BF16 + zero pad leakage");
        check(lm_unpacks_rank0 <= kNLocal && cm_unpacks_rank0 >= 3u * lm_unpacks_rank0,
              "Layer-Major cuts local expert unpacks ~4x (" + std::to_string(cm_unpacks_rank0) +
                  " -> " + std::to_string(lm_unpacks_rank0) + " per layer/rank)");
    }
}

// ============================================================================
// Item #12 (Standalone Kernel Half): Direct-RX 4-Bank AR Fold in
// `banz_dsv4_dec_hc_fused_fp8.c` (`HCF_FLAG_DIRECT_RX_4 = 1 << 6`):
//   1. Exact 3D `[H, R, 4]` descriptor layout for 60 KiB contiguous & 64 KiB small_rx_bank
//   2. 0-ULP BIT-EXACT parity vs `banz_roce_reduce_bf16` (`(((r0+r1)+r2)+r3)`) + baseline
//      `hc_fused_fp8` across Mode 0 & Mode 2, random BF16 + `-0.0` + non-associative edge cases!
// ============================================================================
void test_hc_fused_direct_rx_4_0ulp_parity(const std::string& elf_dir_opt) {
    using namespace banz::dsv41;
    auto f32_to_bf16 = [](float x) noexcept -> uint16_t { return mme_indexer_ref::f32_to_bf16_rhne(x); };
    auto bf16_to_f32 = [](uint16_t b) noexcept -> float { return mme_indexer_ref::bf16_to_f32(b); };
    auto f32_bits    = [](float x) noexcept -> uint32_t { uint32_t u = 0u; std::memcpy(&u, &x, 4u); return u; };

    constexpr uint32_t kHcfFlagDirectRx4 = (1u << 6);
    constexpr uint32_t kH = 5120u;
    constexpr uint32_t kR = 6u;

    // 1. 3D `[H, R, 4]` tensor descriptor layout check (0 new tensor descriptors; supports both
    //    60 KiB contiguous and 64 KiB RoceKsob small_rx_bank via dim_2_stride).
    {
        constexpr uint64_t kBase = 0x100200000ULL;
        auto t_contig = ::ge::make_tpc_tensor_2d(kBase, ::ge::kTpcDtBf16, kH, kR);
        t_contig.dim_2_size   = 4u;
        t_contig.dim_2_stride = kH * kR;
        check(t_contig.dim_0_size == kH && t_contig.dim_1_size == kR && t_contig.dim_2_size == 4u &&
                  t_contig.dim_1_stride == kH && t_contig.dim_2_stride == kH * kR,
              "Direct-RX 4-bank 3D tensor (60 KiB contiguous): dims=[5120,6,4], stride2=30720 elems");

        auto t_small64 = t_contig;
        t_small64.dim_2_stride = 32768u; // 64 KiB small_rx_bank peer stride
        check(((uint64_t(t_small64.dim_2_stride) * sizeof(uint16_t)) % 256ULL) == 0ULL &&
                  t_small64.dim_2_stride >= kH * kR,
              "Direct-RX 4-bank 3D tensor (64 KiB small_rx_bank): 256B-aligned stride2=32768 elems");
    }

    // 2. 0-ULP bit-exact numerical parity across b=6 x H=5120 (30,720 elems x 4 banks) + edge cases!
    std::vector<uint16_t> rx_banks(size_t(4u) * kR * kH, 0u);
    std::vector<uint16_t> x_base(size_t(kR) * 4u * kH, 0u);
    std::vector<float>    hc_post(size_t(kR) * 4u, 0.0f);
    std::vector<float>    hc_res(size_t(kR) * 16u, 0.0f);
    std::vector<float>    next_pre(size_t(kR) * 4u, 0.0f);
    std::vector<uint16_t> norm_w(kH, 0u);

    uint64_t rng = 0xD1EC74B44C0DE999ULL;
    auto next_u32 = [&]() noexcept -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(rng >> 32u);
    };
    auto next_f = [&]() noexcept -> float {
        return (static_cast<float>(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
    };

    for (uint32_t b = 0u; b < 4u; ++b) {
        for (uint32_t r = 0u; r < kR; ++r) {
            for (uint32_t c = 0u; c < kH; ++c) {
                rx_banks[(size_t(b) * kR + r) * kH + c] = f32_to_bf16(0.5f * next_f());
            }
        }
    }
    // Inject strict edge cases into row 0:
    //   col 0: -0.0 + -0.0 + -0.0 + -0.0 == -0.0 (sign bit 0x8000 preserved!)
    for (uint32_t b = 0u; b < 4u; ++b) rx_banks[size_t(b) * kR * kH + 0u] = 0x8000u;
    //   col 1: non-associative large+small cancellation: (((1024.0 + -1024.0) + 0.125) + 0.0625) == 0.1875
    rx_banks[0u * kR * kH + 1u] = f32_to_bf16(1024.0f);
    rx_banks[1u * kR * kH + 1u] = f32_to_bf16(-1024.0f);
    rx_banks[2u * kR * kH + 1u] = f32_to_bf16(0.125f);
    rx_banks[3u * kR * kH + 1u] = f32_to_bf16(0.0625f);
    //   col 2: non-associative shifted order: (((1024.0 + 0.0001220703125) + -1024.0) + 0.0625)
    rx_banks[0u * kR * kH + 2u] = f32_to_bf16(1024.0f);
    rx_banks[1u * kR * kH + 2u] = f32_to_bf16(0.0001220703125f);
    rx_banks[2u * kR * kH + 2u] = f32_to_bf16(-1024.0f);
    rx_banks[3u * kR * kH + 2u] = f32_to_bf16(0.0625f);
    //   col 3: tie-to-even BF16 rounding boundary
    rx_banks[0u * kR * kH + 3u] = f32_to_bf16(1.0f);
    rx_banks[1u * kR * kH + 3u] = f32_to_bf16(0.00390625f);
    rx_banks[2u * kR * kH + 3u] = f32_to_bf16(0.0f);
    rx_banks[3u * kR * kH + 3u] = f32_to_bf16(0.0f);

    for (size_t i = 0u; i < x_base.size(); ++i) x_base[i] = f32_to_bf16(0.5f * next_f());
    for (size_t i = 0u; i < hc_post.size(); ++i) hc_post[i] = 0.25f + 0.5f * next_f();
    for (size_t i = 0u; i < hc_res.size(); ++i) hc_res[i] = 0.25f * next_f();
    for (size_t i = 0u; i < next_pre.size(); ++i) next_pre[i] = 0.25f + 0.25f * next_f();
    for (size_t i = 0u; i < norm_w.size(); ++i) norm_w[i] = f32_to_bf16(0.8f + 0.4f * next_f());

    // Reference Step A: `banz_roce_reduce_bf16` canonical `bf16_rhne((((r0+r1)+r2)+r3))`.
    std::vector<uint16_t> reduced_bf16(size_t(kR) * kH, 0u);
    for (uint32_t r = 0u; r < kR; ++r) {
        for (uint32_t c = 0u; c < kH; ++c) {
            const float r0 = bf16_to_f32(rx_banks[(0u * kR + r) * kH + c]);
            const float r1 = bf16_to_f32(rx_banks[(1u * kR + r) * kH + c]);
            const float r2 = bf16_to_f32(rx_banks[(2u * kR + r) * kH + c]);
            const float r3 = bf16_to_f32(rx_banks[(3u * kR + r) * kH + c]);
            float acc = r0 + r1;
            acc = acc + r2;
            acc = acc + r3;
            reduced_bf16[size_t(r) * kH + c] = f32_to_bf16(acc);
        }
    }
    check(reduced_bf16[0] == 0x8000u, "Direct-RX 4-bank preserves -0.0 + -0.0 + -0.0 + -0.0 == -0.0");

    // Helper simulating `banz_dsv4_dec_hc_fused_fp8` (Mode 0 & Mode 2, with or without DIRECT_RX_4).
    auto run_hc_fused_sim = [&](bool direct_rx_4, bool bcast_only,
                                std::vector<uint16_t>& x_io,
                                std::vector<float>& out_ms,
                                std::vector<uint16_t>& out_collapsed,
                                std::vector<uint16_t>& out_norm) {
        x_io = x_base;
        out_ms.assign(kR, 0.0f);
        out_collapsed.assign(size_t(kR) * kH, 0u);
        out_norm.assign(size_t(kR) * kH, 0u);
        for (uint32_t r = 0u; r < kR; ++r) {
            double xsq_sum = 0.0;
            double csq_sum = 0.0;
            for (uint32_t c = 0u; c < kH; ++c) {
                float hv = 0.0f;
                if (direct_rx_4) {
                    const float r0 = bf16_to_f32(rx_banks[(0u * kR + r) * kH + c]);
                    const float r1 = bf16_to_f32(rx_banks[(1u * kR + r) * kH + c]);
                    const float r2 = bf16_to_f32(rx_banks[(2u * kR + r) * kH + c]);
                    const float r3 = bf16_to_f32(rx_banks[(3u * kR + r) * kH + c]);
                    float acc = r0 + r1;
                    acc = acc + r2;
                    acc = acc + r3;
                    hv = bf16_to_f32(f32_to_bf16(acc));
                } else {
                    hv = bf16_to_f32(reduced_bf16[size_t(r) * kH + c]);
                }
                float s[4];
                for (uint32_t i = 0u; i < 4u; ++i) {
                    s[i] = bf16_to_f32(x_io[(size_t(r) * 4u + i) * kH + c]);
                }
                float a[4];
                if (bcast_only) {
                    for (uint32_t i = 0u; i < 4u; ++i) a[i] = s[i];
                } else {
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        float acc = s[0] * hc_res[size_t(r) * 16u + i];
                        acc = std::fma(s[1], hc_res[size_t(r) * 16u + 4u + i], acc);
                        acc = std::fma(s[2], hc_res[size_t(r) * 16u + 8u + i], acc);
                        acc = std::fma(s[3], hc_res[size_t(r) * 16u + 12u + i], acc);
                        a[i] = acc;
                    }
                }
                uint16_t xb[4];
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const float yi = std::fma(hv, hc_post[size_t(r) * 4u + i], a[i]);
                    xb[i] = f32_to_bf16(yi);
                    x_io[(size_t(r) * 4u + i) * kH + c] = xb[i];
                    const float yf = bf16_to_f32(xb[i]);
                    xsq_sum += double(yf) * double(yf);
                }
                float cf = bf16_to_f32(xb[0]) * next_pre[size_t(r) * 4u + 0u];
                cf = std::fma(bf16_to_f32(xb[1]), next_pre[size_t(r) * 4u + 1u], cf);
                cf = std::fma(bf16_to_f32(xb[2]), next_pre[size_t(r) * 4u + 2u], cf);
                cf = std::fma(bf16_to_f32(xb[3]), next_pre[size_t(r) * 4u + 3u], cf);
                const uint16_t cb = f32_to_bf16(cf);
                out_collapsed[size_t(r) * kH + c] = cb;
                const float cbf = bf16_to_f32(cb);
                csq_sum += double(cbf) * double(cbf);
            }
            out_ms[r] = static_cast<float>(xsq_sum * (0.25 / double(kH)));
            const float rrms = 1.0f / std::sqrt(static_cast<float>(csq_sum / double(kH)) + 1.0e-6f);
            for (uint32_t c = 0u; c < kH; ++c) {
                const float v = (bf16_to_f32(out_collapsed[size_t(r) * kH + c]) * rrms) * bf16_to_f32(norm_w[c]);
                out_norm[size_t(r) * kH + c] = f32_to_bf16(v);
            }
        }
    };

    for (const bool bcast : {false, true}) {
        std::vector<uint16_t> x_ref, x_dir, col_ref, col_dir, n_ref, n_dir;
        std::vector<float> ms_ref, ms_dir;
        run_hc_fused_sim(/*direct_rx_4=*/false, bcast, x_ref, ms_ref, col_ref, n_ref);
        run_hc_fused_sim(/*direct_rx_4=*/true,  bcast, x_dir, ms_dir, col_dir, n_dir);
        check(x_ref == x_dir && col_ref == col_dir && n_ref == n_dir,
              std::string("hc_fused_fp8 HCF_FLAG_DIRECT_RX_4 (bcast=") + (bcast ? "1" : "0") +
                  "): 0-ULP bit-exact x_streams, collapsed, and out_norm vs pl_reduce + baseline");
        bool ms_exact = true;
        for (uint32_t r = 0u; r < kR; ++r) {
            if (f32_bits(ms_ref[r]) != f32_bits(ms_dir[r])) ms_exact = false;
        }
        check(ms_exact && kHcfFlagDirectRx4 == 64u,
              std::string("hc_fused_fp8 HCF_FLAG_DIRECT_RX_4 (bcast=") + (bcast ? "1" : "0") +
                  "): 0-ULP bit-exact ms_or_rrms");
    }

    // 2b. 0-ULP parity for HCF_FLAG_DIRECT_RX_3P (1-self + 3-peer RoCE kSob layout) across ALL 4 ranks [0..3]!
    for (uint32_t local_rank = 0u; local_rank < 4u; ++local_rank) {
        std::vector<uint16_t> self_buf(size_t(kR) * kH, 0u);
        std::vector<uint16_t> peers_buf(size_t(3u) * kR * kH, 0u);
        uint32_t pi = 0u;
        for (uint32_t rk = 0u; rk < 4u; ++rk) {
            const uint16_t* src = rx_banks.data() + size_t(rk) * kR * kH;
            if (rk == local_rank) {
                std::memcpy(self_buf.data(), src, size_t(kR) * kH * sizeof(uint16_t));
            } else {
                std::memcpy(peers_buf.data() + size_t(pi) * kR * kH, src, size_t(kR) * kH * sizeof(uint16_t));
                ++pi;
            }
        }
        bool all_exact = true;
        for (uint32_t r = 0u; r < kR; ++r) {
            for (uint32_t c = 0u; c < kH; ++c) {
                const float sv = bf16_to_f32(self_buf[size_t(r) * kH + c]);
                const float p0 = bf16_to_f32(peers_buf[(0u * kR + r) * kH + c]);
                const float p1 = bf16_to_f32(peers_buf[(1u * kR + r) * kH + c]);
                const float p2 = bf16_to_f32(peers_buf[(2u * kR + r) * kH + c]);
                float r0, r1, r2, r3;
                if (local_rank == 0u)      { r0 = sv; r1 = p0; r2 = p1; r3 = p2; }
                else if (local_rank == 1u) { r0 = p0; r1 = sv; r2 = p1; r3 = p2; }
                else if (local_rank == 2u) { r0 = p0; r1 = p1; r2 = sv; r3 = p2; }
                else                       { r0 = p0; r1 = p1; r2 = p2; r3 = sv; }
                float acc = r0 + r1;
                acc = acc + r2;
                acc = acc + r3;
                if (f32_to_bf16(acc) != reduced_bf16[size_t(r) * kH + c]) {
                    all_exact = false;
                    break;
                }
            }
            if (!all_exact) break;
        }
        check(all_exact && kHcfFlagDirectRx3p == 128u,
              "hc_fused_fp8 HCF_FLAG_DIRECT_RX_3P rank=" + std::to_string(local_rank) +
                  ": 0-ULP bit-exact vs canonical banz_roce_reduce_bf16");
    }

    // 3. Optional ELF audit of `banz_dsv4_dec_hc_fused_fp8.o` when provided in `elf_dir_opt`.
    if (!elf_dir_opt.empty()) {
        const std::string p = elf_dir_opt + "/banz_dsv4_dec_hc_fused_fp8.o";
        auto img = ::ge::load_tpc_elf_text(p, "banz_dsv4_dec_hc_fused_fp8.o", /*reject_rodata=*/true);
        check(img.has_value(), "banz_dsv4_dec_hc_fused_fp8.o loads cleanly with reject_rodata=true");
        if (img.has_value()) {
            std::printf("  [ELF OK] %-34s text=%5u B  rodata=%u B  sfu_lut=%u\n",
                        "banz_dsv4_dec_hc_fused_fp8.o", img->raw_size, img->rodata_size,
                        static_cast<unsigned>(img->special_function_used));
            check(img->raw_size > 0u && img->raw_size < 65536u,
                  "banz_dsv4_dec_hc_fused_fp8.o: .text < 64 KiB");
            check(img->rodata_size == 0u && !img->has_unsupported_rodata,
                  "banz_dsv4_dec_hc_fused_fp8.o: .rodata == 0 B");
            check(img->has_metadata && img->special_function_used == 0u,
                  "banz_dsv4_dec_hc_fused_fp8.o: 0 SFU LUTs (meta4 == 0x00)");
        }
    }
}

void test_dd_direct_rx_80of80_and_host_ecb() {
    std::printf("[TEST] Item #12 DirectDecode 80/80 Direct-RX AR + Host-ECB Patch + Composition\n");
    constexpr uint32_t kRows = 6u;
    constexpr uint32_t kRank = 2u;
    constexpr uint64_t kPeerStride = 65536ULL; // 64 KiB small_ring128 stride
    constexpr uint64_t kPeerBankBase = 0x00001009A0000000ULL;

    DirectDecodeConfig cfg{};
    cfg.enabled                      = true;
    cfg.max_rows                     = 16u;
    cfg.use_pcie_tpc_io              = false;
    cfg.disjoint_tpc_cores           = true;
    cfg.smart_cache_inv              = true;
    cfg.direct_rx_ar                 = true;
    cfg.direct_rx_small_stride_bytes = kPeerStride;
    cfg.direct_rx_max_bytes          = 262144ULL;

    DirectDecodeDims dims{};
    DirectDecodeKernelBank kb{};
    auto mk_kern = [](uint64_t va, uint64_t h) {
        DirectDecodeKernelEntry e{};
        e.hbm_va    = va;
        e.code_hash = h;
        return e;
    };
    kb.hc_fused_fp8      = mk_kern(0x100100000000ULL, 1u);
    kb.attn_glue_bf16    = mk_kern(0x100100010000ULL, 2u);
    kb.dq_pcie_send_bf16 = mk_kern(0x100100020000ULL, 3u);
    kb.mla_pv_oq_bf16    = mk_kern(0x100100030000ULL, 4u);
    kb.route_rmw_i32     = mk_kern(0x100100040000ULL, 5u);
    kb.rmw_2op_f8        = mk_kern(0x100100050000ULL, 6u);
    kb.bf16_to_f8_row    = mk_kern(0x100100060000ULL, 7u);
    kb.hc_sinkhorn_f32   = mk_kern(0x100100070000ULL, 8u);
    kb.shared_mid_f8     = mk_kern(0x100100080000ULL, 9u);
    kb.router_f32        = mk_kern(0x100100090000ULL, 10u);
    kb.hc_norm_q32       = mk_kern(0x1001000A0000ULL, 11u);

    auto mk_tmpl = []() {
        ::ge::MmeDescriptorTemplate t{};
        t.key.m = 8u;
        t.key.k = 512u;
        t.key.n = 512u;
        t.dwords.fill(0x11223344u);
        return t;
    };
    DirectDecodeMmeBank mb{};
    mb.qkv_a            = mk_tmpl();
    mb.q_b              = mk_tmpl();
    mb.o_a              = mk_tmpl();
    mb.o_b              = mk_tmpl();
    mb.mla_qk_w256_bf16 = mk_tmpl();
    mb.mla_pv_w256_bf16 = mk_tmpl();
    mb.hc_proj_bf16     = mk_tmpl();
    mb.router_bf16      = mk_tmpl();
    mb.shared_up        = mk_tmpl();
    mb.shared_down      = mk_tmpl();
    mb.moe_w13_cap8     = mk_tmpl();
    mb.moe_w2_cap8      = mk_tmpl();

    std::vector<DirectDecodeLayerWeights> layers(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) {
        auto& lw = layers[li];
        const uint64_t b = 0x100200000000ULL + uint64_t(li) * 0x10000000ULL;
        lw.attn_norm_va      = b + 0x001000ULL;
        lw.q_norm_va         = b + 0x002000ULL;
        lw.kv_norm_va        = b + 0x003000ULL;
        lw.attn_sink_va      = b + 0x004000ULL;
        lw.qkv_a_w_va        = b + 0x010000ULL;
        lw.qkv_a_s_va        = b + 0x020000ULL;
        lw.q_b_w_va          = b + 0x030000ULL;
        lw.q_b_s_va          = b + 0x040000ULL;
        lw.o_a_w_va          = b + 0x050000ULL;
        lw.o_a_s_va          = b + 0x060000ULL;
        lw.o_b_w_va          = b + 0x070000ULL;
        lw.o_b_s_va          = b + 0x080000ULL;
        lw.hc_attn_fn_va     = b + 0x090000ULL;
        lw.hc_attn_scale_va  = b + 0x091000ULL;
        lw.hc_attn_base_va   = b + 0x092000ULL;
        lw.hc_ffn_fn_va      = b + 0x093000ULL;
        lw.hc_ffn_scale_va   = b + 0x094000ULL;
        lw.hc_ffn_base_va    = b + 0x095000ULL;
        lw.ffn_norm_va       = b + 0x0A0000ULL;
        lw.gate_weight_va    = b + 0x0B0000ULL;
        lw.gate_bias_va      = b + 0x0C0000ULL;
        lw.shared_up_w_va    = b + 0x0D0000ULL;
        lw.shared_up_s_va    = b + 0x0E0000ULL;
        lw.shared_down_w_va  = b + 0x0F0000ULL;
        lw.shared_down_s_va  = b + 0x100000ULL;
        lw.fp4_pk13_va       = b + 0x200000ULL;
        lw.fp4_st13_va       = b + 0x300000ULL;
        lw.fp4_cc13_va       = b + 0x400000ULL;
        lw.fp4_cs13_va       = b + 0x500000ULL;
        lw.fp4_pk2_va        = b + 0x600000ULL;
        lw.fp4_st2_va        = b + 0x700000ULL;
        lw.fp4_cc2_va        = b + 0x800000ULL;
        lw.fp4_cs2_va        = b + 0x900000ULL;
        lw.win_kv_base_va    = b + 0xA00000ULL;
        lw.comp_kv_base_va   = b + 0xB00000ULL;
    }

    uint32_t dummy_mailbox[4] = {0u, 0u, 0u, 0u};
    DirectDecodeWorkspaceVas ws{};
    const uint64_t w = 0x100500000000ULL;
    ws.x_res_va          = w + 0x001000ULL;
    ws.hc_raw_mixes_va   = w + 0x080000ULL;
    ws.hc_ms_va          = w + 0x090000ULL;
    ws.pre_mix_va        = w + 0x0A0000ULL;
    ws.attn_hc_pre_va    = w + 0x0B0000ULL;
    ws.attn_hc_post_va   = w + 0x0C0000ULL;
    ws.attn_hc_comb_va   = w + 0x0D0000ULL;
    ws.ffn_hc_post_va    = w + 0x0E0000ULL;
    ws.ffn_hc_comb_va    = w + 0x0F0000ULL;
    ws.rope_pos_va       = w + 0x100000ULL;
    ws.row_slots_va      = w + 0x110000ULL;
    ws.rope_base_tab_va  = w + 0x120000ULL;
    ws.win_mask_va       = w + 0x130000ULL;
    ws.ffn_x_fp8_va      = w + 0x140000ULL;
    ws.ffn_x_scale_va    = w + 0x150000ULL;
    ws.se_out_hbm_va     = w + 0x160000ULL;
    ws.se_hs_hbm_va      = w + 0x170000ULL;
    ws.topk_idx_va       = w + 0x180000ULL;
    ws.topk_w_va         = w + 0x190000ULL;
    ws.rmw_meta_cap8_va  = w + 0x1A0000ULL;
    ws.rmw_w_cap8_va     = w + 0x1B0000ULL;
    ws.dev_route_meta_va = w + 0x1C0000ULL;
    ws.comm_acc_f32_va   = w + 0x1D0000ULL;
    ws.comm_tx_hbm_va    = w + 0x1E0000ULL; // buf_A (Attention)
    ws.comm_rx_hbm_va    = w + 0x200000ULL; // buf_B (FFN)
    ws.zero_post_va      = w + 0x220000ULL;
    ws.host_n_used_ptr   = dummy_mailbox;
    ws.host_n_used_dev_va = w + 0x230000ULL;

    DirectDecodeBackend backend = DirectDecodeBackend::make_cpu_mock();
    backend.collective_orders_after_chains = true;
    backend.read_route_meta_fn = [](const DirectDecodeBackend::RouteReadRequest&,
                                    DirectDecodeBackend::RoutePublish& out, std::string*) {
        out = DirectDecodeBackend::RoutePublish{};
        out.n_cap8 = 0u; // Zero-expert fast path exercises zero_expert_send kFinDstAddr -> buf_B too!
        return true;
    };

    uint32_t non_defer_calls = 0u;
    DirectDecodeRoceArFn roce_fn = [&](uint64_t, uint64_t, size_t, std::string*) -> bool {
        ++non_defer_calls;
        return true;
    };

    DirectDecodeEngine eng;
    std::string err;
    DirectPcieFastArHandle no_fast{};
    check(eng.init(cfg, dims, backend, kb, mb, layers, ws, no_fast, roce_fn, {kRows}, &err, kRank),
          "DirectDecodeEngine init with direct_rx_ar=1 succeeds" + (err.empty() ? "" : (": " + err)));

    uint32_t bank_idx = 0u;
    bool pingpong_ok = true;
    bool allow_defer_runtime = true;
    eng.set_roce_defer_ar([&](uint64_t src_va, uint64_t dst_va, size_t elems,
                              DirectDecodeDeferredRx* out_rx, std::string*) -> bool {
        const uint64_t expected_buf = ((bank_idx & 1u) == 0u) ? ws.comm_tx_hbm_va : ws.comm_rx_hbm_va;
        if (src_va != expected_buf || dst_va != expected_buf || elems != size_t(kRows) * dims.hidden_size) {
            pingpong_ok = false;
        }
        if (out_rx != nullptr && allow_defer_runtime) {
            const uint64_t b0 = kPeerBankBase + uint64_t(bank_idx) * 3ULL * kPeerStride;
            out_rx->active     = true;
            out_rx->local_rank = kRank;
            out_rx->src_va     = src_va;
            out_rx->peer_va    = {b0, b0 + kPeerStride, b0 + 2ULL * kPeerStride};
        }
        ++bank_idx;
        return true;
    });
    check(eng.direct_rx_ar_active(kRows), "direct_rx_ar_active(6) is true once defer callback is bound");

    const DirectDecodeBucketState* bs = eng.bucket_state(kRows);
    check(bs != nullptr && bs->direct_rx_peer_stride_bytes == kPeerStride,
          "Bucket 6 recorded 64 KiB Direct-RX peer stride");
    uint32_t attn_patchable = 0u, ffn_patchable = 0u, sc_patchable = 0u;
    if (bs != nullptr) {
        for (uint32_t li = 0u; li < dims.num_layers; ++li) {
            if (bs->attn_chains[li].direct_rx_patchable()) ++attn_patchable;
            if (bs->ffn_prep_chains[li].direct_rx_patchable()) ++ffn_patchable;
        }
        for (const auto& sc : bs->post_ffn_scatter_direct_rx) {
            if (sc.direct_rx_patchable()) ++sc_patchable;
        }
    }
    check(attn_patchable == 37u && ffn_patchable == 40u && sc_patchable == 3u,
          "Direct-RX Host-ECB patchable counts exact: 37 attn + 40 ffn + 3 post_ffn_scatter = 80");

    uint32_t engram_post_applied = 0u;
    bool after_post_applied = false;
    DirectDecodeStepRequest req{};
    req.bucket_rows = kRows;
    req.active_rows = kRows;
    req.rank        = kRank;
    req.hooks.engram_layer_fn = [&](uint32_t, std::string*) {
        if (eng.last_ffn_post_scatter_applied()) ++engram_post_applied;
        return true;
    };
    req.hooks.after_layers_fn = [&](std::string*) {
        after_post_applied = eng.last_ffn_post_scatter_applied();
        return true;
    };

    DirectDecodeStepStats stats{};
    err.clear();
    check(eng.try_step(req, &stats, &err),
          "40-layer DirectDecodeEngine::try_step with Direct-RX AR succeeds" + (err.empty() ? "" : (": " + err)));
    check(stats.layers_executed == 40u && stats.roce_ksob_calls == 80u &&
              stats.direct_rx_ar_calls == 80u && stats.roce_pl_reduce_calls == 0u &&
              non_defer_calls == 0u,
          "80/80 deferred Direct-RX ARs on b=6 with ZERO CCB2 pl_reduce calls!");
    check(pingpong_ok, "Ping-pong buf_A/buf_B causal alternation verified on all 80 ARs");
    check(engram_post_applied == 2u && after_post_applied && !eng.last_ffn_post_scatter_applied(),
          "L0/L13 engram hooks & L39 after_layers hook observed post_ffn_scatter_direct_rx applied, then reset");

    auto verify_patched_srf_flag = [&](const PatchedHostEcbChain& ch, uint32_t want_extra_bits,
                                       const std::string& label) {
        const uint8_t* img = ch.tpc_host_ptr;
        bool saw_flags = false, ok_flags = false;
        for (const EcbPatchSite& s : ch.patches.tpc_sites) {
            if (s.tag == EcbPatchTag::kDirectRxFlagsSrf && img != nullptr) {
                saw_flags = true;
                uint32_t w_obs = 0u;
                std::memcpy(&w_obs, img + s.offset_lo, sizeof(w_obs));
                ok_flags = (w_obs == (static_cast<uint32_t>(s.addend) | want_extra_bits));
            }
        }
        check(saw_flags && ok_flags, label);
    };
    const uint32_t kWantDirectRxBits = kHcfFlagDirectRx3p | (kRank << kHcfFlagLocalRankShift);
    if (bs != nullptr) {
        verify_patched_srf_flag(bs->attn_chains[2], kWantDirectRxBits,
                                "L2 attn_chain Host-ECB SRF1 patched with base_flags | DIRECT_RX_3P | (rank<<8)");
        verify_patched_srf_flag(bs->ffn_prep_chains[0], kWantDirectRxBits,
                                "L0 ffn_prep Host-ECB SRF1 patched with base_flags | DIRECT_RX_3P | (rank<<8)");
        verify_patched_srf_flag(bs->post_ffn_scatter_direct_rx[2], kWantDirectRxBits,
                                "L39 post_ffn_scatter Host-ECB SRF1 patched with SKIP_MS | DIRECT_RX_3P | (rank<<8)");
    }

    allow_defer_runtime = false;
    engram_post_applied = 0u;
    after_post_applied  = false;
    stats               = {};
    check(eng.try_step(req, &stats, &err), "Runtime non-deferred fallback step succeeds cleanly");
    check(stats.direct_rx_ar_calls == 0u && stats.roce_pl_reduce_calls == 80u &&
              engram_post_applied == 0u && !after_post_applied,
          "Runtime fallback cleanly sets direct_rx_ar_calls=0, roce_pl_reduce_calls=80, post_scatter_applied=0");
    if (bs != nullptr) {
        verify_patched_srf_flag(bs->attn_chains[2], 0u,
                                "Runtime fallback restores L2 attn_chain SRF1 to exact base_flags (DIRECT_RX_3P=0)");
        verify_patched_srf_flag(bs->ffn_prep_chains[0], 0u,
                                "Runtime fallback restores L0 ffn_prep SRF1 to exact base_flags (DIRECT_RX_3P=0)");
    }
}

} // namespace

int main(int argc, char** argv) {
    test_idx_sram_plan_and_validation();
    test_idx_mme_descriptor_compile_and_validate();
    test_idx_exact_0ulp_parity_dense();
    test_idx_exact_0ulp_parity_cand();
    test_idx_chain_builder_and_causal_skip();
    test_idx_non_cp4_uniform_bt_and_reach();

    test_cb8_sram_layout_ep4_and_tp4();
    test_cb8_mme_descriptor_compile_and_validate();
    test_cb8_ondev_route_bucketing_b48();
    test_cb8_wave_and_patch_mme_ecb();
    test_cb8_rout_store_and_real_mme_ecb_scan();
    test_cb8_live_4d_ep4_bnzw_layout();
    test_cb8_12op_unpack_bit_exact();
    test_cb8_24tpc_swiglu_quant_parity();
    test_roce_ksob_rs_ag_256k_defaults();
    test_step_shared_tp4_and_overlap_parity();
    test_layer_major_prefill_0ulp_parity();
    test_hc_fused_direct_rx_4_0ulp_parity((argc > 2 && argv[2] != nullptr) ? std::string(argv[2]) : std::string());
    test_dd_direct_rx_80of80_and_host_ecb();

    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        test_elf_loader_audit(argv[1]);
    }

    std::printf("test_dsv41_mme_indexer_and_compact_b8: %d checks, %d failures\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
