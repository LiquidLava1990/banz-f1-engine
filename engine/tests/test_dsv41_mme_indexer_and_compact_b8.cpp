// SPDX-License-Identifier: Apache-2.0
// Rigorous CPU unit tests for:
//   - Item #3: DeepSeek V4.1 8K Cold Prefill Exact BF16 MME Indexer (`tools/banz_dsv41_mme_indexer.hpp`)
//   - Item #5: DeepSeek V4.1 8-User On-Device CompactMoE + `banz_patch_mme_ecb` + 12-Op FP4 Unpack +
//              24-TPC Channel-Split SwiGLU (`tools/banz_dsv41_compact_b8_ondev.hpp`)
//   - Live ELF loader audit of all 5 compiled Gaudi 2 TPC ELFs when `argv[1]` points to the ELF dir.

#include "../../tools/banz_dsv41_mme_indexer.hpp"
#include "../../tools/banz_dsv41_compact_b8_ondev.hpp"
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
    const std::array<Spec, 5> specs = {{
        {"banz_dsv41_idx_k_gather_bf16.o",   65536u},
        {"banz_dsv41_idx_mme_reduce_bf16.o", 16384u},
        {"banz_dsv4_compact_b8_route_i32.o", 16384u},
        {"banz_dsv4_compact_b8_moe_f8.o",    65536u},
        {"banz_patch_mme_ecb.o",             16384u},
    }};
    for (const auto& sp : specs) {
        const std::string path = elf_dir + "/" + sp.file;
        auto img = ::ge::load_tpc_elf_text(path, sp.file, /*reject_rodata=*/true);
        check(img.has_value(), std::string("ELF loads with reject_rodata=true: ") + sp.file);
        if (!img.has_value()) continue;
        check(img->raw_size > 0u && img->raw_size < sp.max_text_bytes,
              std::string("ELF .text < ") + std::to_string(sp.max_text_bytes) + " B (" +
                  std::to_string(img->raw_size) + " B): " + sp.file);
        check(img->has_metadata && img->special_function_used == 0u && !img->small_vlm,
              std::string("ELF has 0 SFU LUTs (.tpc_metadata[4]==0): ") + sp.file);
        check(img->rodata_size == 0u && !img->has_unsupported_rodata,
              std::string("ELF has 0 B .rodata: ") + sp.file);
        std::printf("  [ELF OK] %-34s text=%5u B  rodata=%u B  sfu_lut=%u\n",
                    sp.file, img->raw_size, img->rodata_size, static_cast<unsigned>(img->special_function_used));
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

    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        test_elf_loader_audit(argv[1]);
    }

    std::printf("test_dsv41_mme_indexer_and_compact_b8: %d checks, %d failures\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
