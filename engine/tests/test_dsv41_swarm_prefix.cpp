// SPDX-License-Identifier: Apache-2.0
// Unit tests for DeepSeek V4.1 Shared-Prefix Swarm KV Batching & Cascade Prefix Attention:
//   1. Reference-counted zero-copy sharing + automatic CoW tail split across 24 concurrent slots
//      (verifying 1x shared-prefix physical block footprint).
//   2. Shared-prefix group detector accuracy across homogeneous, mixed (16 prefix A + 8 prefix B),
//      hierarchical, and sub-threshold batches.
//   3. Exact FP32/BF16 LSE cascade merge vs full unsplit attention (D=512, with & without attn_sink,
//      base-e and base-2 LSE, plus empty-prefix / empty-suffix edge cases; max_abs_diff < 1e-4).
//   4. Multithreaded SwarmPrefixTable stress test (0 leaks on release).

#include "../../tools/banz_dsv41_swarm_prefix.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failed;                                                                            \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define RUN_TEST(fn)                                                                               \
    do {                                                                                           \
        const int before_fail = g_failed;                                                          \
        fn();                                                                                      \
        if (g_failed == before_fail) {                                                             \
            ++g_passed;                                                                            \
            std::printf("PASS: %s\n", #fn);                                                        \
        }                                                                                          \
    } while (0)

void test_swarm_24_slots_zero_copy_and_cow_tail() {
    using namespace banz::dsv41;
    constexpr uint32_t kBlockTokens  = 64u;
    constexpr uint32_t kPrefixBlocks = 64u; // 4,096-token shared system/repo prompt
    constexpr uint32_t kPrefixTokens = kPrefixBlocks * kBlockTokens;
    constexpr uint32_t kNumSlots     = 24u;
    constexpr uint32_t kPoolBlocks   = 256u; // Far below 24 * 64 = 1,536 naive blocks!

    SwarmPrefixTable tbl(kPoolBlocks, kBlockTokens);

    std::vector<int32_t> shared_prefix(kPrefixTokens);
    for (uint32_t i = 0u; i < kPrefixTokens; ++i) {
        shared_prefix[i] = static_cast<int32_t>(1000u + i);
    }

    // Attach 24 concurrent agents: identical 4K prefix + unique 20-token suffix per agent.
    std::vector<std::vector<int32_t>> slot_bts(kNumSlots);
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
        std::vector<int32_t> prompt = shared_prefix;
        for (uint32_t j = 0u; j < 20u; ++j) {
            prompt.push_back(static_cast<int32_t>(500000u + s * 1000u + j));
        }
        auto res = tbl.attach_slot(static_cast<int32_t>(s), prompt);
        CHECK(res.ok, "attach_slot must succeed within 256-block pool");
        CHECK(res.block_table.size() == kPrefixBlocks + 1u, "64 prefix blocks + 1 private tail block");
        if (s == 0u) {
            CHECK(res.shared_blocks == 0u, "slot 0 populates prefix blocks");
            CHECK(res.newly_allocated_blocks == kPrefixBlocks + 1u, "slot 0 allocates 65 blocks");
        } else {
            CHECK(res.shared_blocks == kPrefixBlocks, "slots 1..23 share all 64 prefix blocks zero-copy");
            CHECK(res.shared_tokens == kPrefixTokens, "shared_tokens == 4096");
            CHECK(res.newly_allocated_blocks == 1u, "each additional agent allocates ONLY 1 tail block");
        }
        slot_bts[s] = res.block_table;
    }

    // Verify 1x block count for shared prefix across all 24 slots!
    const SwarmPrefixStats st = tbl.stats();
    CHECK(st.allocated_blocks == kPrefixBlocks + kNumSlots,
          "total physical blocks == 64 (1x prefix!) + 24 (private tails) == 88 (vs 1560 naive)");
    CHECK(st.shared_blocks == kPrefixBlocks, "exactly 64 shared physical blocks with refcount > 1");
    CHECK(st.zero_copy_hits == uint64_t(kNumSlots - 1u) * kPrefixBlocks, "23 * 64 zero-copy hits");
    for (uint32_t b = 0u; b < kPrefixBlocks; ++b) {
        const int32_t pb = slot_bts[0][b];
        CHECK(tbl.block_refcount(pb) == kNumSlots, "each shared prefix block has refcount == 24");
        for (uint32_t s = 1u; s < kNumSlots; ++s) {
            CHECK(slot_bts[s][b] == pb, "all 24 slots point to identical physical prefix block");
        }
    }

    // Test partial-tail fork + automatic Copy-on-Write when forked slot diverges!
    constexpr uint32_t kPartialForkToks = kPrefixTokens + 17u;
    auto fork_res = tbl.fork_slot_prefix(100, 0, kPartialForkToks);
    CHECK(fork_res.ok, "fork_slot_prefix must succeed");
    CHECK(fork_res.shared_blocks == kPrefixBlocks + 1u, "partial tail block shared before write");
    const int32_t shared_tail_blk = fork_res.block_table.back();
    CHECK(shared_tail_blk == slot_bts[0].back(), "forked slot shares slot 0 partial tail block");
    CHECK(tbl.block_refcount(shared_tail_blk) == 2u, "shared partial tail block refcount == 2");

    // Appending a divergent token on slot 100 MUST automatically CoW-split ONLY the partial tail block!
    auto cow = tbl.append_token(100, 999999);
    CHECK(cow.ok, "append_token after fork must succeed");
    CHECK(cow.performed_cow, "diverging on shared partial tail must perform CoW");
    CHECK(cow.old_block == shared_tail_blk, "CoW old_block matches shared partial tail");
    CHECK(cow.new_block != shared_tail_blk && cow.new_block >= 0, "CoW allocates fresh private tail block");
    CHECK(cow.copy_tokens == 17u, "CoW reports exact 17 prefix tokens to copy inside tail block");
    CHECK(tbl.block_refcount(shared_tail_blk) == 1u, "slot 0 tail refcount returns to 1");
    CHECK(tbl.block_refcount(cow.new_block) == 1u, "slot 100 private tail refcount == 1");

    // Prefix blocks [0..63] remain untouched and shared (now refcount == 25 with slot 100)!
    auto bt100 = tbl.slot_block_table(100);
    CHECK(bt100.size() == kPrefixBlocks + 1u, "slot 100 has 65 blocks");
    for (uint32_t b = 0u; b < kPrefixBlocks; ++b) {
        CHECK(bt100[b] == slot_bts[0][b], "prefix blocks remain zero-copy shared after tail CoW");
        CHECK(tbl.block_refcount(bt100[b]) == kNumSlots + 1u, "prefix refcount == 25");
    }

    // Releasing all slots returns every physical block back to free_list (zero leaks).
    tbl.release_slot(100);
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
        tbl.release_slot(static_cast<int32_t>(s));
    }
    const SwarmPrefixStats end_st = tbl.stats();
    CHECK(end_st.allocated_blocks == 0u, "0 blocks leaked after releasing all slots");
    CHECK(end_st.free_blocks == kPoolBlocks, "all blocks returned to free list");
    CHECK(end_st.active_slots == 0u, "0 active slots remain");
}

void test_mixed_and_hierarchical_group_detector() {
    using namespace banz::dsv41;
    constexpr uint32_t kBlockTokens = 64u;

    // Case 1: Mixed batch — 16 agents sharing 4K prefix A (64 blocks) + 8 agents sharing 2K prefix B (32 blocks)
    //         + 2 unrelated agents.
    std::vector<std::vector<int32_t>> bts(26);
    std::vector<SlotPrefixView> views;
    std::vector<int32_t> row_slots;
    for (int32_t s = 0; s < 16; ++s) {
        bts[static_cast<size_t>(s)].resize(66u);
        for (uint32_t b = 0u; b < 64u; ++b) bts[static_cast<size_t>(s)][b] = static_cast<int32_t>(100u + b);
        bts[static_cast<size_t>(s)][64] = 5000 + s * 2;
        bts[static_cast<size_t>(s)][65] = 5001 + s * 2;
        views.push_back(SlotPrefixView{s, bts[static_cast<size_t>(s)].data(), 66u});
        row_slots.push_back(s);
        row_slots.push_back(s); // 2 decode/verify rows per agent
    }
    for (int32_t s = 16; s < 24; ++s) {
        bts[static_cast<size_t>(s)].resize(34u);
        for (uint32_t b = 0u; b < 32u; ++b) bts[static_cast<size_t>(s)][b] = static_cast<int32_t>(300u + b);
        bts[static_cast<size_t>(s)][32] = 6000 + s * 2;
        bts[static_cast<size_t>(s)][33] = 6001 + s * 2;
        views.push_back(SlotPrefixView{s, bts[static_cast<size_t>(s)].data(), 34u});
        row_slots.push_back(s);
        row_slots.push_back(s);
    }
    for (int32_t s = 24; s < 26; ++s) {
        bts[static_cast<size_t>(s)] = {9000 + s * 10, 9001 + s * 10, 9002 + s * 10};
        views.push_back(SlotPrefixView{s, bts[static_cast<size_t>(s)].data(), 3u});
        row_slots.push_back(s);
    }

    const CascadeBatchPlan plan =
        detect_shared_prefix_groups(views, kBlockTokens, 4u, 128u, row_slots.data(),
                                    static_cast<uint32_t>(row_slots.size()));
    CHECK(plan.has_cascade(), "mixed batch must detect shared-prefix groups");
    CHECK(plan.groups.size() == 2u, "exact 2 groups detected (16 prefix A + 8 prefix B)");
    CHECK(plan.groups[0].slot_ids.size() == 16u, "group 0 is the 16-agent prefix A group");
    CHECK(plan.groups[0].shared_blocks == 64u, "group 0 shares 64 blocks");
    CHECK(plan.groups[0].shared_tokens == 4096u, "group 0 shares 4096 tokens");
    CHECK(plan.groups[0].saved_kv_tokens == 15ULL * 4096ULL, "group 0 saves 15 * 4096 KV tokens");
    CHECK(plan.groups[0].row_indices.size() == 32u, "group 0 maps all 32 query rows");
    CHECK(plan.groups[1].slot_ids.size() == 8u, "group 1 is the 8-agent prefix B group");
    CHECK(plan.groups[1].shared_blocks == 32u, "group 1 shares 32 blocks");
    CHECK(plan.groups[1].shared_tokens == 2048u, "group 1 shares 2048 tokens");
    CHECK(plan.groups[1].saved_kv_tokens == 7ULL * 2048ULL, "group 1 saves 7 * 2048 KV tokens");
    CHECK(plan.groups[1].row_indices.size() == 16u, "group 1 maps all 16 query rows");
    CHECK(plan.row_to_group[48] == -1 && plan.row_to_group[49] == -1,
          "unrelated slots remain ungrouped (-1)");

    // Case 2: Hierarchical prefixes — all 24 share 8-block (512-tok) base system prompt,
    //         16 branch into 64-block (4096-tok) repo A, 8 branch into 32-block (2048-tok) repo B.
    //         DP must choose the two deeper branch groups (75,776 saved > 23 * 512 = 11,776).
    std::vector<std::vector<int32_t>> hbts(24);
    std::vector<SlotPrefixView> hviews;
    for (int32_t s = 0; s < 24; ++s) {
        const bool is_a = (s < 16);
        const uint32_t len = is_a ? 65u : 33u;
        hbts[static_cast<size_t>(s)].resize(len);
        for (uint32_t b = 0u; b < 8u; ++b) hbts[static_cast<size_t>(s)][b] = static_cast<int32_t>(10u + b);
        for (uint32_t b = 8u; b < len - 1u; ++b) {
            hbts[static_cast<size_t>(s)][b] = static_cast<int32_t>((is_a ? 1000u : 2000u) + b);
        }
        hbts[static_cast<size_t>(s)][len - 1u] = 8000 + s;
        hviews.push_back(SlotPrefixView{s, hbts[static_cast<size_t>(s)].data(), len});
    }
    const CascadeBatchPlan hplan = detect_shared_prefix_groups(hviews, kBlockTokens, 4u, 128u);
    CHECK(hplan.groups.size() == 2u, "hierarchical DP picks the two deeper repo groups");
    CHECK(hplan.total_saved_kv_tokens == (15ULL * 4096ULL + 7ULL * 2048ULL),
          "hierarchical DP maximizes total saved KV tokens");

    // Case 3: Sub-threshold (< 128 shared tokens or < 4 slots) returns empty plan (zero cascade overhead).
    std::vector<std::vector<int32_t>> sbts(8, std::vector<int32_t>{42, 0});
    std::vector<SlotPrefixView> sviews;
    for (int32_t s = 0; s < 8; ++s) {
        sbts[static_cast<size_t>(s)][1] = 100 + s;
        sviews.push_back(SlotPrefixView{s, sbts[static_cast<size_t>(s)].data(), 2u});
    }
    const CascadeBatchPlan splan = detect_shared_prefix_groups(sviews, kBlockTokens, 4u, 128u);
    CHECK(!splan.has_cascade(), "64 shared tokens (< 128 threshold) must NOT trigger cascade");
}

void test_exact_lse_cascade_merge_vs_full_attention() {
    using namespace banz::dsv41;
    constexpr uint32_t kDim       = 512u; // DeepSeek V4.1 head dim
    constexpr uint32_t kHeads     = 16u;
    constexpr uint32_t kPrefixLen = 256u;
    constexpr uint32_t kSuffixLen = 64u;
    constexpr uint32_t kTotalLen  = kPrefixLen + kSuffixLen;
    const float scale             = 1.0f / std::sqrt(static_cast<float>(kDim));
    constexpr float kLn2          = 0.6931471805599453f;

    // Deterministic pseudo-random generator (xorshift32).
    uint32_t rng = 0x12345678u;
    auto next_f = [&]() -> float {
        rng ^= rng << 13u;
        rng ^= rng >> 17u;
        rng ^= rng << 5u;
        return (static_cast<float>(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.6f;
    };

    std::vector<float> K(size_t(kTotalLen) * kDim);
    std::vector<float> V(size_t(kTotalLen) * kDim);
    for (size_t i = 0u; i < K.size(); ++i) {
        K[i] = bf16_to_float(float_to_bf16_rne(next_f()));
        V[i] = bf16_to_float(float_to_bf16_rne(next_f()));
    }

    auto run_attention_span = [&](const float* q, uint32_t t0, uint32_t t1, bool use_sink, float sink_val,
                                  std::vector<float>& out_o, float& out_lse) {
        out_o.assign(kDim, 0.0f);
        if (t0 >= t1) {
            out_lse = -1.0e30f;
            return;
        }
        std::vector<float> scores(t1 - t0);
        float m = -1.0e30f;
        for (uint32_t t = t0; t < t1; ++t) {
            float dot = 0.0f;
            const float* kt = K.data() + size_t(t) * kDim;
            for (uint32_t d = 0u; d < kDim; ++d) dot += q[d] * kt[d];
            const float s = dot * scale;
            scores[t - t0] = s;
            if (s > m) m = s;
        }
        if (use_sink && sink_val > m) m = sink_val;
        float l = use_sink ? std::exp(sink_val - m) : 0.0f;
        for (uint32_t t = t0; t < t1; ++t) {
            const float p = std::exp(scores[t - t0] - m);
            l += p;
            const float* vt = V.data() + size_t(t) * kDim;
            for (uint32_t d = 0u; d < kDim; ++d) out_o[d] += p * vt[d];
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (uint32_t d = 0u; d < kDim; ++d) out_o[d] *= inv_l;
        out_lse = m + std::log(l);
    };

    float max_diff_f32_nosink = 0.0f;
    float max_diff_bf16_nosink = 0.0f;
    float max_diff_f32_sink   = 0.0f;
    float max_diff_f32_log2   = 0.0f;

    for (uint32_t h = 0u; h < kHeads; ++h) {
        std::vector<float> q(kDim);
        for (uint32_t d = 0u; d < kDim; ++d) q[d] = bf16_to_float(float_to_bf16_rne(next_f()));
        const float sink_h = -0.75f + 0.12f * static_cast<float>(h);

        // 1) No-sink exact LSE merge vs full unsplit attention
        std::vector<float> o_full, o_pre, o_suf;
        float lse_full = 0.0f, lse_pre = 0.0f, lse_suf = 0.0f;
        run_attention_span(q.data(), 0u, kTotalLen, false, 0.0f, o_full, lse_full);
        run_attention_span(q.data(), 0u, kPrefixLen, false, 0.0f, o_pre, lse_pre);
        run_attention_span(q.data(), kPrefixLen, kTotalLen, false, 0.0f, o_suf, lse_suf);

        std::vector<uint16_t> merged_bf16(kDim);
        std::vector<float> merged_f32(kDim);
        float merged_lse = 0.0f;
        cascade_lse_merge_ref(o_pre.data(), lse_pre, o_suf.data(), lse_suf, kDim,
                              merged_bf16.data(), merged_f32.data(), &merged_lse, false, 0.0f, 1.0f);
        CHECK(std::fabs(merged_lse - lse_full) < 1e-5f, "merged LSE matches full LSE");
        for (uint32_t d = 0u; d < kDim; ++d) {
            const float df = std::fabs(merged_f32[d] - o_full[d]);
            if (df > max_diff_f32_nosink) max_diff_f32_nosink = df;
            const float ref_bf = bf16_to_float(float_to_bf16_rne(o_full[d]));
            const float dbf    = std::fabs(bf16_to_float(merged_bf16[d]) - ref_bf);
            if (dbf > max_diff_bf16_nosink) max_diff_bf16_nosink = dbf;
        }

        // 2) With DSV4.1 attn_sink folded at LSE merge vs full unsplit attention with sink
        std::vector<float> o_full_sink;
        float lse_full_sink = 0.0f;
        run_attention_span(q.data(), 0u, kTotalLen, true, sink_h, o_full_sink, lse_full_sink);
        cascade_lse_merge_ref(o_pre.data(), lse_pre, o_suf.data(), lse_suf, kDim,
                              merged_bf16.data(), merged_f32.data(), &merged_lse, true, sink_h, 1.0f);
        CHECK(std::fabs(merged_lse - lse_full_sink) < 1e-5f, "sink-aware merged LSE matches full sink LSE");
        for (uint32_t d = 0u; d < kDim; ++d) {
            const float df = std::fabs(merged_f32[d] - o_full_sink[d]);
            if (df > max_diff_f32_sink) max_diff_f32_sink = df;
        }

        // 3) Base-2 LSE input (`lse_scale = ln(2)`) equivalence
        cascade_lse_merge_ref(o_pre.data(), lse_pre / kLn2, o_suf.data(), lse_suf / kLn2, kDim,
                              merged_bf16.data(), merged_f32.data(), &merged_lse, true, sink_h, kLn2);
        CHECK(std::fabs(merged_lse * kLn2 - lse_full_sink) < 1e-5f, "log2 merged LSE matches full sink LSE");
        for (uint32_t d = 0u; d < kDim; ++d) {
            const float df = std::fabs(merged_f32[d] - o_full_sink[d]);
            if (df > max_diff_f32_log2) max_diff_f32_log2 = df;
        }
    }

    CHECK(max_diff_f32_nosink < 1e-5f, "FP32 cascade LSE merge max_abs_diff < 1e-5");
    CHECK(max_diff_bf16_nosink < 1e-4f, "BF16 cascade LSE merge max_abs_diff < 1e-4");
    CHECK(max_diff_f32_sink < 1e-5f, "sink-aware cascade LSE merge max_abs_diff < 1e-5");
    CHECK(max_diff_f32_log2 < 1e-5f, "log2-base cascade LSE merge max_abs_diff < 1e-5");

    // 4) Edge cases: empty prefix, empty suffix, and both empty (zero NaNs!).
    std::vector<float> dummy(kDim, 0.25f);
    std::vector<uint16_t> out_bf(kDim);
    std::vector<float> out_f(kDim);
    float out_l = 0.0f;
    cascade_lse_merge_ref(dummy.data(), -1.0e30f, dummy.data(), 1.5f, kDim, out_bf.data(), out_f.data(), &out_l);
    CHECK(std::fabs(out_f[0] - 0.25f) < 1e-6f && std::fabs(out_l - 1.5f) < 1e-5f, "empty prefix passes suffix cleanly");
    cascade_lse_merge_ref(dummy.data(), 2.25f, dummy.data(), -1.0e30f, kDim, out_bf.data(), out_f.data(), &out_l);
    CHECK(std::fabs(out_f[0] - 0.25f) < 1e-6f && std::fabs(out_l - 2.25f) < 1e-5f, "empty suffix passes prefix cleanly");
    cascade_lse_merge_ref(dummy.data(), -1.0e30f, dummy.data(), -1.0e30f, kDim, out_bf.data(), out_f.data(), &out_l);
    CHECK(!std::isnan(out_f[0]) && out_f[0] == 0.0f && out_l <= -1.0e29f, "both empty produces 0 with zero NaNs");

    std::printf("  [LSE metrics] f32_nosink=%.2e bf16_nosink=%.2e f32_sink=%.2e f32_log2=%.2e\n",
                max_diff_f32_nosink, max_diff_bf16_nosink, max_diff_f32_sink, max_diff_f32_log2);
}

void test_swarm_table_multithreaded_and_detector_microbench() {
    using namespace banz::dsv41;
    constexpr uint32_t kBlockTokens = 64u;
    SwarmPrefixTable tbl(512u, kBlockTokens);

    std::vector<int32_t> base_prefix(512u); // 8 blocks
    for (uint32_t i = 0u; i < 512u; ++i) base_prefix[i] = static_cast<int32_t>(100 + i);

    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t]() {
            for (int iter = 0; iter < 16; ++iter) {
                const int32_t sid = t * 4 + (iter & 3);
                std::vector<int32_t> toks = base_prefix;
                toks.push_back(10000 + t * 100 + iter);
                auto ar = tbl.attach_slot(sid, toks);
                if (ar.ok) {
                    (void)tbl.append_token(sid, 20000 + iter);
                    tbl.release_slot(sid);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    const SwarmPrefixStats st = tbl.stats();
    CHECK(st.allocated_blocks == 0u && st.free_blocks == 512u && st.active_slots == 0u,
          "multithreaded attach/append/release leaves zero leaked blocks");

    // Microbench: 24 agents x 16K shared prefix (256 blocks) detection latency.
    std::vector<std::vector<int32_t>> bts(24, std::vector<int32_t>(260u));
    std::vector<SlotPrefixView> views;
    for (int32_t s = 0; s < 24; ++s) {
        for (uint32_t b = 0u; b < 256u; ++b) bts[static_cast<size_t>(s)][b] = static_cast<int32_t>(b);
        for (uint32_t b = 256u; b < 260u; ++b) bts[static_cast<size_t>(s)][b] = static_cast<int32_t>(1000u + s * 4 + b);
        views.push_back(SlotPrefixView{s, bts[static_cast<size_t>(s)].data(), 260u});
    }
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 1000;
    uint64_t total_saved = 0ULL;
    for (int i = 0; i < kIters; ++i) {
        auto p = detect_shared_prefix_groups(views, kBlockTokens, 4u, 128u);
        total_saved += p.total_saved_kv_tokens;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_call =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kIters);
    CHECK(total_saved == uint64_t(kIters) * 23ULL * 16384ULL, "16K x 24 swarm saves 23 * 16384 KV tokens");
    std::printf("  [Detector microbench] 24 agents x 16K prefix: %.2f us/call (24x -> 1x prefix KV)\n", us_per_call);
}

} // namespace

int main() {
    RUN_TEST(test_swarm_24_slots_zero_copy_and_cow_tail);
    RUN_TEST(test_mixed_and_hierarchical_group_detector);
    RUN_TEST(test_exact_lse_cascade_merge_vs_full_attention);
    RUN_TEST(test_swarm_table_multithreaded_and_detector_microbench);
    std::printf("SUMMARY: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
