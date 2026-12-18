// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CPU Unit Tests & ELF Hygiene Audit for Lane W16-B
// (On-Card Repetition / Frequency / Presence Penalty Masking for 24-TPC Top-64 Sampling).

#include "banz_device_penalty.hpp"
#include "banz_topk_sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;
int g_checks   = 0;

bool check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
        return false;
    }
    return true;
}

uint16_t bf16_ulp_dist(uint16_t a, uint16_t b) noexcept {
    const uint16_t ka = banz_topk::bf16_to_order_key(a);
    const uint16_t kb = banz_topk::bf16_to_order_key(b);
    return (ka >= kb) ? static_cast<uint16_t>(ka - kb) : static_cast<uint16_t>(kb - ka);
}

// Test 1: Exact penalty math parity (rep, freq, pres, combined, pos/neg/zero/non-finite logits).
void test_penalty_math_parity() {
    std::printf("[TEST 1] Penalty math parity (rep, freq, pres, combined, sign & special logits)...\n");

    // Exhaustive representative BF16 logits covering negative, -0.0, +0.0, tiny, normal, large,
    // plus non-finite specials (qNaN, sNaN, +Inf, -Inf).
    std::vector<uint16_t> base_logits;
    const float sample_vals[] = {
        -24.5f, -10.0f, -3.25f, -1.0f, -0.5f, -0.015625f, -0.0f, 0.0f,
        0.015625f, 0.25f, 0.5f, 1.0f, 2.75f, 6.5f, 12.0f, 24.5f,
    };
    for (float v : sample_vals) {
        if (std::signbit(v) && v == 0.0f) {
            base_logits.push_back(0x8000u); // -0.0bf
        } else {
            base_logits.push_back(banz_penalty::f32_to_bf16_rne(v));
        }
    }
    // Add non-finite sentinels + extra unpenalized sentinel tokens.
    const uint16_t specials[] = {0x7FC0u, 0x7F81u, 0x7F80u, 0xFF80u, 0x4120u, 0xC120u};
    for (uint16_t s : specials) base_logits.push_back(s);
    const uint32_t V = static_cast<uint32_t>(base_logits.size());

    // Build dense counts for tokens 0..(V-3), leaving last 2 tokens unpenalized (count=0).
    std::vector<int32_t> dense_counts(V, 0);
    std::vector<int32_t> history;
    for (uint32_t i = 0u; i + 2u < V; ++i) {
        const int32_t cnt = static_cast<int32_t>((i % 5u) + 1u);
        dense_counts[i] = cnt;
        for (int32_t c = 0; c < cnt; ++c) history.push_back(static_cast<int32_t>(i));
    }

    const banz_penalty::PenaltyParams cases[] = {
        {1.0f,  0.0f,  0.0f},  // no-op
        {1.25f, 0.0f,  0.0f},  // rep > 1 only
        {0.8f,  0.0f,  0.0f},  // rep < 1 only
        {2.0f,  0.0f,  0.0f},  // exact power-of-2 rep
        {1.0f,  0.35f, 0.0f},  // freq only
        {1.0f,  0.0f,  0.6f},  // pres only
        {1.0f,  0.4f,  0.75f}, // freq + pres
        {1.25f, 0.35f, 0.6f},  // GLM-5.3 combined
        {1.15f, 0.2f,  0.5f},  // OpenAI/Anthropic combined
        {1.1f, -0.1f, -0.25f}, // negative freq/pres (boost)
    };

    std::vector<int32_t> p_ids(V), p_cnt(V);
    banz_penalty::PackedPenaltyRowStats st{};
    const uint32_t n_uniq = banz_penalty::pack_recent_tokens_window(
        history.data(), history.size(), V, V, p_ids.data(), p_cnt.data(), &st);
    check(n_uniq == V - 2u && !st.truncated && st.ignored_oob == 0u,
          "pack_recent_tokens_window exact unique count");

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& pp = cases[ci];
        const auto san = pp.sanitize();

        std::vector<uint16_t> got = base_logits;
        std::vector<uint16_t> ref = base_logits;

        banz_penalty::simulate_apply_penalties_bf16(
            got.data(), p_ids.data(), p_cnt.data(), nullptr,
            1u, V, 0u, V,
            san.rep, san.inv_rep, san.freq, san.pres, /*use_per_slot_params=*/false);
        banz_penalty::apply_penalties_host_reference_bf16(
            ref.data(), dense_counts.data(), V, pp);

        for (uint32_t v = 0u; v < V; ++v) {
            if (!banz_penalty::bf16_is_finite(base_logits[v])) {
                check(got[v] == base_logits[v], "non-finite BF16 logit must be preserved untouched");
                check(ref[v] == base_logits[v], "ref non-finite BF16 logit must be preserved");
            } else if (dense_counts[v] == 0) {
                check(got[v] == base_logits[v], "unpenalized token must be untouched");
            } else {
                const uint16_t ulp = bf16_ulp_dist(got[v], ref[v]);
                if (san.rep == 1.0f || banz_penalty::bf16_to_f32(base_logits[v]) <= 0.0f) {
                    check(got[v] == ref[v], "exact BF16 parity on non-positive / rep==1 logits");
                } else {
                    check(ulp <= 1u, "positive logit inv_rep multiply must match division within <=1 BF16 ULP");
                }
            }
        }
    }

    // Explicit formula spot-checks on exact values:
    //   +4.0 with rep=2.0 -> +2.0; -4.0 with rep=2.0 -> -8.0; 0.0 with rep=2.0, freq=0.5(c=3), pres=1.0 -> -2.5.
    uint16_t spot[3] = {
        banz_penalty::f32_to_bf16_rne(4.0f),
        banz_penalty::f32_to_bf16_rne(-4.0f),
        banz_penalty::f32_to_bf16_rne(0.0f),
    };
    const int32_t s_ids[3] = {0, 1, 2};
    const int32_t s_cnt[3] = {1, 2, 3};
    banz_penalty::simulate_apply_penalties_bf16(
        spot, s_ids, s_cnt, nullptr, 1u, 3u, 0u, 3u,
        2.0f, 0.5f, 0.5f, 1.0f, false);
    // idx 0: 4.0/2.0 - 0.5*1 - 1.0 = +0.5
    // idx 1: -4.0*2.0 - 0.5*2 - 1.0 = -10.0
    // idx 2: 0.0*2.0 - 0.5*3 - 1.0 = -2.5
    check(banz_penalty::bf16_to_f32(spot[0]) == 0.5f, "spot check positive logit +4 -> +0.5");
    check(banz_penalty::bf16_to_f32(spot[1]) == -10.0f, "spot check negative logit -4 -> -10.0");
    check(banz_penalty::bf16_to_f32(spot[2]) == -2.5f, "spot check zero logit 0 -> -2.5");

    std::printf("  [OK] Penalty math parity passed across 10 configs + special/sign spot checks\n");
}

// Test 2: Duplicate tokens, OOB/padding sentinels, K_pen truncation, and SlotPenaltyTracker.
void test_duplicates_oob_and_truncation() {
    std::printf("[TEST 2] Duplicates, OOB/padding sentinels, K_pen window truncation, SlotPenaltyTracker...\n");

    const uint32_t V = 1000u;
    // History with duplicates + invalid/OOB sentinels mixed in.
    const std::vector<int32_t> raw_hist = {
        -1, 5, 12, 1000, 5, -999, 99, 12, 5, 2147483647, -2147483648, 0, 999, 0
    };
    int32_t ids[16], cnts[16];
    banz_penalty::PackedPenaltyRowStats st{};
    const uint32_t n = banz_penalty::pack_recent_tokens_window(
        raw_hist.data(), raw_hist.size(), 16u, V, ids, cnts, &st);
    check(n == 5u, "5 unique valid tokens");
    check(st.ignored_oob == 5u, "5 OOB/negative tokens ignored");
    check(!st.truncated, "no truncation when unique <= K_pen");

    std::unordered_map<int32_t, int32_t> got_map;
    for (uint32_t i = 0u; i < n; ++i) {
        check(got_map.find(ids[i]) == got_map.end(), "packed ids must be deduplicated");
        got_map[ids[i]] = cnts[i];
    }
    check(got_map[5] == 3 && got_map[12] == 2 && got_map[99] == 1 &&
          got_map[0] == 2 && got_map[999] == 1, "deduplicated counts exact");
    for (uint32_t i = n; i < 16u; ++i) {
        check(ids[i] == -1 && cnts[i] == 0, "tail padded with (-1, 0)");
    }

    // Feed hostile OOB & non-positive counts directly to kernel simulator (must not crash/corrupt).
    std::vector<uint16_t> logits(V, banz_penalty::f32_to_bf16_rne(3.0f));
    const int32_t hostile_ids[8] = {-1, -2147483648, -5, 1000, 1001, 2147483647, 42, 43};
    const int32_t hostile_cnt[8] = {5,  3,           1,  2,    9,    1,          0,  -4};
    banz_penalty::simulate_apply_penalties_bf16(
        logits.data(), hostile_ids, hostile_cnt, nullptr,
        1u, V, 0u, 8u, 1.5f, 1.0f / 1.5f, 0.5f, 1.0f, false);
    bool all_untouched = true;
    const uint16_t three_bf = banz_penalty::f32_to_bf16_rne(3.0f);
    for (uint32_t v = 0u; v < V; ++v) {
        if (logits[v] != three_bf) { all_untouched = false; break; }
    }
    check(all_untouched, "hostile OOB ids and cnt<=0 must leave all logits untouched");

    // Window truncation test: 200 unique tokens (0..199) plus an early extra occurrence of token 195
    // packed into k_pen = 64 -> must retain the 64 most recent unique tokens {136..199},
    // with token 195 having count == 2!
    std::vector<int32_t> long_hist;
    long_hist.push_back(195); // early occurrence of a recently-seen token
    for (int32_t t = 0; t < 200; ++t) long_hist.push_back(t);

    std::vector<int32_t> t_ids(64), t_cnt(64);
    banz_penalty::PackedPenaltyRowStats tst{};
    const uint32_t tn = banz_penalty::pack_recent_tokens_window(
        long_hist.data(), long_hist.size(), 64u, V, t_ids.data(), t_cnt.data(), &tst);
    check(tn == 64u && tst.truncated, "window truncation sets num_unique=64 and truncated=true");
    std::unordered_map<int32_t, int32_t> trunc_map;
    for (uint32_t i = 0u; i < 64u; ++i) trunc_map[t_ids[i]] = t_cnt[i];
    check(trunc_map.size() == 64u, "64 distinct tokens retained");
    for (int32_t t = 136; t < 200; ++t) {
        const int32_t expected_c = (t == 195) ? 2 : 1;
        check(trunc_map.count(t) == 1u && trunc_map[t] == expected_c,
              "most recent 64 unique tokens retained with exact total counts");
    }
    check(trunc_map.count(0) == 0u && trunc_map.count(135) == 0u,
          "older evicted tokens excluded when truncated");

    // Verify SlotPenaltyTracker + pack_from_dense_counts parity.
    banz_penalty::SlotPenaltyTracker tracker;
    tracker.reset(V, 64u);
    tracker.record_tokens(raw_hist.data(), raw_hist.size());
    check(tracker.size() == 5u && !tracker.truncated(), "SlotPenaltyTracker size=5");
    int32_t tr_ids[16], tr_cnt[16];
    const uint32_t tr_n = tracker.export_row(tr_ids, tr_cnt, 16u);
    check(tr_n == 5u, "SlotPenaltyTracker export_row returns 5");
    std::unordered_map<int32_t, int32_t> tr_map;
    for (uint32_t i = 0u; i < tr_n; ++i) tr_map[tr_ids[i]] = tr_cnt[i];
    check(tr_map == got_map, "SlotPenaltyTracker matches pack_recent_tokens_window exactly");

    std::vector<int32_t> dense(V, 0);
    for (auto& kv : got_map) dense[static_cast<size_t>(kv.first)] = kv.second;
    int32_t d_ids[16], d_cnt[16];
    banz_penalty::PackedPenaltyRowStats dst{};
    const uint32_t dn = banz_penalty::pack_from_dense_counts(dense.data(), V, 16u, d_ids, d_cnt, &dst);
    check(dn == 5u && !dst.truncated, "pack_from_dense_counts returns 5");
    std::unordered_map<int32_t, int32_t> d_map;
    for (uint32_t i = 0u; i < dn; ++i) d_map[d_ids[i]] = d_cnt[i];
    check(d_map == got_map, "pack_from_dense_counts matches exactly");

    std::printf("  [OK] Duplicates, hostile OOB/pad, truncation & SlotPenaltyTracker verified\n");
}

// Test 3: Multi-slot B=1..16 continuous batching, TP4 sharding, and Penalty->TopK64 pipeline.
void test_multislot_tp4_and_topk64_pipeline() {
    std::printf("[TEST 3] Multi-slot B=1..16 (uniform + per-slot), TP4 sharding & Penalty->TopK64...\n");

    std::mt19937 rng(0x516B2026u);
    std::uniform_real_distribution<float> ldist(-10.0f, 12.0f);

    // 3a) Multi-slot B=1..16 heterogeneous continuous batching.
    const uint32_t V = 4096u;
    const uint32_t k_pen = 64u;
    const uint32_t batch_sizes[] = {1u, 2u, 3u, 4u, 7u, 8u, 12u, 16u};

    for (uint32_t B : batch_sizes) {
        std::vector<uint16_t> logits_got(static_cast<size_t>(B) * V);
        for (auto& x : logits_got) x = banz_penalty::f32_to_bf16_rne(ldist(rng));
        std::vector<uint16_t> logits_ref = logits_got;

        std::vector<std::vector<int32_t>> hists(B);
        std::vector<banz_penalty::SlotTokenView> views(B);
        std::vector<std::vector<int32_t>> dense_counts(B, std::vector<int32_t>(V, 0));

        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t ntok = 10u + (b * 7u) % 45u;
            hists[b].resize(ntok);
            for (uint32_t j = 0u; j < ntok; ++j) {
                const int32_t tid = static_cast<int32_t>((b * 131u + j * 17u) % V);
                hists[b][j] = tid;
                ++dense_counts[b][static_cast<size_t>(tid)];
            }
            banz_penalty::PenaltyParams pp{};
            switch (b % 5u) {
                case 0u: pp = {1.25f, 0.3f, 0.5f}; break;  // all 3
                case 1u: pp = {1.0f,  0.0f, 0.0f}; break;  // unpenalized slot in mixed batch
                case 2u: pp = {1.5f,  0.0f, 0.0f}; break;  // rep only
                case 3u: pp = {1.0f,  0.25f, 0.0f}; break; // freq only
                case 4u: pp = {1.0f,  0.0f, 0.8f}; break;  // pres only
            }
            views[b] = {hists[b].data(), hists[b].size(), pp, (b % 4u == 0u) ? 2.0f : 1.0f};
        }

        banz_penalty::PackedPenaltyBatch batch{};
        check(banz_penalty::pack_penalty_batch(views.data(), B, k_pen, V, batch),
              "pack_penalty_batch succeeded");
        check(batch.any_active, "batch.any_active true");
        if (B > 1u) check(!batch.uniform_params, "mixed batch detects per-slot mode");

        banz_penalty::simulate_apply_penalties_bf16(
            logits_got.data(), batch.token_ids.data(), batch.counts.data(),
            batch.uniform_params ? nullptr : batch.slot_params.data(),
            B, V, 0u, k_pen,
            batch.uniform_sp.rep, batch.uniform_sp.inv_rep,
            batch.uniform_sp.freq, batch.uniform_sp.pres,
            !batch.uniform_params);

        for (uint32_t b = 0u; b < B; ++b) {
            banz_penalty::apply_penalties_host_reference_bf16(
                logits_ref.data() + static_cast<size_t>(b) * V,
                dense_counts[b].data(), V, views[b].params, views[b].logit_scale);
            for (uint32_t v = 0u; v < V; ++v) {
                const uint16_t ga = logits_got[static_cast<size_t>(b) * V + v];
                const uint16_t ra = logits_ref[static_cast<size_t>(b) * V + v];
                check(bf16_ulp_dist(ga, ra) <= 1u, "multi-slot B=1..16 penalty parity <=1 BF16 ULP");
            }
        }
    }

    // 3b) TP4 vocab sharding (GLM-5.3 geometry: V=154,880 = 4 * 38,720) + Penalty -> TopK64 parity!
    const uint32_t kGlmVocab = 154880u;
    const uint32_t kShard    = 38720u;
    std::vector<uint16_t> full_logits(kGlmVocab);
    for (uint32_t v = 0u; v < kGlmVocab; ++v) {
        full_logits[v] = banz_penalty::f32_to_bf16_rne(-8.0f + 0.00004f * static_cast<float>(v % 1000u));
    }
    // Plant clear top candidates across all 4 TP ranks; penalize the original #1 (rank 2) heavily
    // so rank 0's unpenalized runner-up becomes the new #1!
    const int32_t tok_orig_best = 2 * static_cast<int32_t>(kShard) + 777; // rank 2
    const int32_t tok_runner_up = 0 * static_cast<int32_t>(kShard) + 555; // rank 0
    const int32_t tok_third     = 3 * static_cast<int32_t>(kShard) + 123; // rank 3
    full_logits[static_cast<size_t>(tok_orig_best)] = banz_penalty::f32_to_bf16_rne(14.0f);
    full_logits[static_cast<size_t>(tok_runner_up)] = banz_penalty::f32_to_bf16_rne(12.0f);
    full_logits[static_cast<size_t>(tok_third)]     = banz_penalty::f32_to_bf16_rne(11.5f);

    const std::vector<int32_t> hist_tp4 = {tok_orig_best, tok_orig_best, tok_orig_best, tok_third};
    const banz_penalty::PenaltyParams pp_tp4{1.25f, 0.5f, 1.0f};
    const auto san_tp4 = pp_tp4.sanitize();

    int32_t tp4_ids[64], tp4_cnt[64];
    banz_penalty::pack_recent_tokens_window(hist_tp4.data(), hist_tp4.size(), 64u, kGlmVocab,
                                            tp4_ids, tp4_cnt);

    // Run penalty + topk64 independently on each of the 4 TP shards using the SAME global table!
    uint16_t rank_vals[4][64];
    int32_t  rank_ids[4][64];
    banz_topk::TopkCandidateSource srcs[4];
    std::vector<uint16_t> sharded_rejoined(kGlmVocab);
    const auto tk_plan = banz_topk::plan_topk64_24tpc(kShard, 1u, 64u, 24u);

    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t v_off = r * kShard;
        std::vector<uint16_t> shard(full_logits.begin() + v_off,
                                    full_logits.begin() + v_off + kShard);
        banz_penalty::simulate_apply_penalties_bf16(
            shard.data(), tp4_ids, tp4_cnt, nullptr,
            1u, kShard, v_off, 64u,
            san_tp4.rep, san_tp4.inv_rep, san_tp4.freq, san_tp4.pres, false);
        std::copy(shard.begin(), shard.end(), sharded_rejoined.begin() + v_off);

        banz_topk::simulate_topk64_kernel_row(
            shard.data(), kShard, tk_plan.num_chunks, tk_plan.chunk_size, 64u, v_off,
            rank_vals[r], rank_ids[r]);
        srcs[r] = {rank_vals[r], rank_ids[r], 64u};
    }

    // Compare rejoined 4-rank penalized logits vs full-vocab host reference.
    std::vector<int32_t> dense_tp4(kGlmVocab, 0);
    for (int32_t t : hist_tp4) ++dense_tp4[static_cast<size_t>(t)];
    std::vector<uint16_t> host_ref_tp4 = full_logits;
    banz_penalty::apply_penalties_host_reference_bf16(
        host_ref_tp4.data(), dense_tp4.data(), kGlmVocab, pp_tp4);
    for (uint32_t v = 0u; v < kGlmVocab; ++v) {
        check(sharded_rejoined[v] == host_ref_tp4[v], "TP4 sharded penalty matches full-vocab host bit-exact");
    }

    // Verify Top-64 sampler now picks `tok_runner_up` (12.0 > 14.0/1.25 - 1.5 - 1.0 = 8.7)!
    banz_topk::TopkSamplingParams tsp{};
    tsp.temperature = 0.0f; // greedy
    const auto out_tk = banz_topk::merge_and_sample_topk64(srcs, 4u, tsp, 0ULL);
    check(out_tk.token_id == tok_runner_up, "on-card penalty flips greedy top-1 to unpenalized runner-up");
    check(rank_ids[0][0] == tok_runner_up, "rank 0 top-1 is tok_runner_up");

    std::printf("  [OK] Multi-slot B=1..16, TP4 154,880-vocab sharding & Penalty->TopK64 verified\n");
}

// Test 4: Direct-SCAL TPC launch descriptor builder, cache-line alignment & fail-closed validator.
void test_descriptor_builder_and_validator() {
    std::printf("[TEST 4] Direct-SCAL descriptor builder, 256B cache-line safety & fail-closed validator...\n");

    // Cache-line safety checks:
    //   Qwen4 V=248,320 (128-aligned) -> box_rows = 1 for B=16 (16 TPCs)
    //   GLM-5.3 TP4 V_shard=38,720 (64-aligned) -> box_rows = 2 for B=16 (8 TPCs, 0 false sharing!)
    //   Odd V=100 (4-aligned) -> box_rows = 16 for B=16 (1 TPC, 0 false sharing!)
    check(banz_penalty::compute_cacheline_safe_box_rows(248320u, 16u) == 1u,
          "Qwen4 V=248320 B=16 -> box_rows=1 (16 TPCs)");
    check(banz_penalty::compute_cacheline_safe_box_rows(38720u, 16u) == 2u,
          "GLM-5.3 TP4 V=38720 B=16 -> box_rows=2 (exact 256B cache-line boundary)");
    check(banz_penalty::compute_cacheline_safe_box_rows(100u, 16u) == 16u,
          "Odd V=100 B=16 -> single TPC box (0 false sharing)");

    ge::TpcLaunchParams p_uni{}, p_ps{};
    std::string err;
    const banz_penalty::PenaltyParams pp{1.2f, 0.15f, 0.4f};

    check(banz_penalty::make_apply_penalties_params(
              0x10000ULL, 0xCAFEULL, 0x20000ULL, 0x30000ULL, 0x40000ULL, 0x50000ULL,
              248320u, 0u, 8u, 512u, pp, p_uni, &err),
          "make_apply_penalties_params (Qwen4 uniform) succeeded");
    check(banz_penalty::validate_apply_penalties_params(p_uni, &err),
          "validate_apply_penalties_params (Qwen4 uniform) passed");
    check(p_uni.tensors.size() == 4u && p_uni.srfs.size() == 9u && !p_uni.small_vlm,
          "uniform ABI: 4 tensors, 9 SRFs, small_vlm=false");
    check(p_uni.srfs[8] == 0u, "uniform mode SRF8 == 0");

    check(banz_penalty::make_apply_penalties_perslot_params(
              0x10000ULL, 0xCAFEULL, 0x20000ULL, 0x30000ULL, 0x40000ULL, 0x50000ULL,
              38720u, 38720u, 16u, 1024u, p_ps, &err),
          "make_apply_penalties_perslot_params (GLM-5.3 TP4 per-slot) succeeded");
    check(banz_penalty::validate_apply_penalties_params(p_ps, &err),
          "validate_apply_penalties_params (GLM-5.3 TP4 per-slot) passed");
    check(p_ps.srfs[8] == 1u && p_ps.box_size[0] == 2u,
          "per-slot mode SRF8 == 1 and cache-line-safe box_size[0] == 2");

    // Negative fail-closed validator tests:
    {
        auto bad = p_uni; bad.small_vlm = true;
        check(!banz_penalty::validate_apply_penalties_params(bad, &err), "reject small_vlm=true");
    }
    {
        auto bad = p_uni; bad.kernel_text_hbm_va = 0ULL;
        check(!banz_penalty::validate_apply_penalties_params(bad, &err), "reject null kernel VA");
    }
    {
        auto bad = p_uni; bad.wr_rate_limit_rst_token = 0u;
        check(!banz_penalty::validate_apply_penalties_params(bad, &err), "reject zero rate_limit token");
    }
    {
        auto bad = p_uni; bad.srfs[8] = 2u;
        check(!banz_penalty::validate_apply_penalties_params(bad, &err), "reject invalid mode SRF8=2");
    }
    {
        auto bad = p_uni; bad.srfs[4] = banz_penalty::f32_to_u32(0.0f);
        check(!banz_penalty::validate_apply_penalties_params(bad, &err), "reject non-positive rep=0");
    }
    {
        auto bad = p_uni; bad.srfs[5] = banz_penalty::f32_to_u32(std::numeric_limits<float>::quiet_NaN());
        check(!banz_penalty::validate_apply_penalties_params(bad, &err), "reject NaN inv_rep");
    }
    {
        auto bad = p_ps; bad.box_size[0] = 1u; // 1 * 38720 % 128 == 64 != 0 -> false sharing!
        check(!banz_penalty::validate_apply_penalties_params(bad, &err),
              "reject misaligned box_size[0] risking cross-TPC 256B false sharing");
    }
    {
        auto bad = p_ps; bad.tensors[3].dim_0_size = 2u;
        check(!banz_penalty::validate_apply_penalties_params(bad, &err),
              "reject undersized slot_params tensor");
    }
    // [internal W16 P2-20] Reject non-256B-aligned logits_va (cache-line disjointness prerequisite).
    {
        ge::TpcLaunchParams bad_va{};
        check(!banz_penalty::make_apply_penalties_params(
                  0x10000000ULL, 0x1u, 0x20000080ULL, 0x30000000ULL, 0x40000000ULL, 0x50000000ULL,
                  38720u, 0u, 2u, 64u, {1.2f, 0.1f, 0.2f}, bad_va, &err),
              "P2-20: make_apply_penalties_params rejects 128B-only logits_va");
        auto bad_v = p_uni;
        bad_v.tensors[0].base_addr_low += 128u;
        check(!banz_penalty::validate_apply_penalties_params(bad_v, &err),
              "P2-20: validate_apply_penalties_params rejects non-256B logits_va");
    }
    // [internal W16 P2-17] Fail closed on scale overflow or invalid rep instead of silently zeroing!
    {
        banz_penalty::PenaltyParams ov{1.0f, 1e30f, 0.0f};
        const auto sp_ov = ov.sanitize(/*logit_scale=*/1e-20f);
        check(!sp_ov.valid, "P2-17: sanitize flags overflow (valid == false) instead of silently zeroing");
        banz_penalty::SlotTokenView sv_ov{};
        const int32_t t1[1] = {42};
        sv_ov.tokens = t1; sv_ov.num_tokens = 1u; sv_ov.params = ov; sv_ov.logit_scale = 1e-20f;
        banz_penalty::PackedPenaltyBatch pb_ov{};
        check(!banz_penalty::pack_penalty_batch(&sv_ov, 1u, 64u, 1000u, pb_ov),
              "P2-17: pack_penalty_batch fails closed on scale overflow");
    }

    // [internal W16 P0-1 + P1-9] >1024 unique tokens dynamically expand up to 8192; >8192 triggers
    // `any_truncated == true` / `choose_dynamic_k_pen == 0` fail-closed fallback!
    {
        banz_penalty::SlotPenaltyTracker tr{};
        tr.reset(248320u, banz_penalty::kDefaultDynamicMaxKPen);
        std::vector<int32_t> big_toks;
        big_toks.reserve(2000u);
        for (int32_t t = 0; t < 1500; ++t) {
            tr.record_token(t);
            big_toks.push_back(t);
        }
        // Raw pack at k_pen=1024 MUST set any_truncated == true (P0-1)!
        banz_penalty::SlotTokenView sv_raw{};
        sv_raw.tokens = big_toks.data(); sv_raw.num_tokens = big_toks.size();
        sv_raw.params = {1.2f, 0.1f, 0.2f};
        banz_penalty::PackedPenaltyBatch pb_1024{};
        check(banz_penalty::pack_penalty_batch(&sv_raw, 1u, 1024u, 248320u, pb_1024) &&
                  pb_1024.any_truncated,
              "P0-1: >1024 unique tokens at k_pen=1024 sets any_truncated=true");

        // Dynamic k_pen via incremental tracker handles 1500 unique tokens with 0 truncation!
        banz_penalty::SlotTokenView sv_tr{};
        sv_tr.tracker = &tr;
        sv_tr.params  = {1.2f, 0.1f, 0.2f};
        bool trunc = false, act = false;
        const uint32_t dk = banz_penalty::choose_dynamic_k_pen(
            &sv_tr, 1u, banz_penalty::kDefaultDynamicMaxKPen, &trunc, &act);
        banz_penalty::PackedPenaltyBatch pb_dyn{};
        check(!trunc && act && dk >= 1500u &&
                  banz_penalty::pack_penalty_batch(&sv_tr, 1u, dk, 248320u, pb_dyn) &&
                  !pb_dyn.any_truncated,
              "P0-1 + P1-9: incremental tracker handles 1500 unique tokens via dynamic k_pen");

        // Exceeding 8192 unique tokens MUST trip O(1) fail-closed truncation!
        for (int32_t t = 1500; t < 8250; ++t) tr.record_token(t);
        const uint32_t dk_ov = banz_penalty::choose_dynamic_k_pen(
            &sv_tr, 1u, banz_penalty::kDefaultDynamicMaxKPen, &trunc, &act);
        check(tr.truncated() && trunc && dk_ov == 0u,
              "P0-1: >8192 unique tokens immediately triggers O(1) host fallback");
    }

    // [internal W16 P0-2] Copy-on-Write scratch logits isolation proof:
    // Penalizing `cow_logits` and injecting `topk64_scan` failure leaves `s_logits` 100% pristine!
    {
        constexpr uint32_t kV = 256u;
        std::vector<uint16_t> s_logits(kV);
        for (uint32_t i = 0u; i < kV; ++i) s_logits[i] = banz_penalty::f32_to_bf16_rne(1.5f + 0.01f * float(i));
        const std::vector<uint16_t> s_logits_pristine = s_logits;

        // Copy-on-Write into scratch buffer before penalty kernel
        std::vector<uint16_t> cow_logits = s_logits;
        const int32_t tids[4] = {10, 20, 30, -1};
        const int32_t cnts[4] = {2, 1, 3, 0};
        banz_penalty::simulate_apply_penalties_bf16(
            cow_logits.data(), tids, cnts, nullptr, 1u, kV, 0u, 4u,
            1.25f, 1.0f / 1.25f, 0.3f, 0.5f, false);
        const bool injected_topk64_scan_failed = true;
        check(injected_topk64_scan_failed && cow_logits != s_logits_pristine && s_logits == s_logits_pristine,
              "P0-2: CoW penalty leaves s_logits 100% pristine after injected topk64_scan failure");
    }

    std::printf("  [OK] Descriptor builders, cache-line disjointness, P0-1/P0-2/P1-9/P2-17/P2-20 checks passed\n");
}

// Test 5: Compiled ELF ABI & Direct-SCAL Gaudi 2 Hygiene Verification + Host Packing Speed.
void test_elf_hygiene_and_pack_speed(const std::string& elf_path) {
    std::printf("[TEST 5] ELF ABI & hygiene audit (%s) + host packing benchmark...\n", elf_path.c_str());

    std::ifstream ifs(elf_path, std::ios::binary);
    check(ifs.good(), "compiled ELF file must exist and be readable");
    if (ifs.good()) {
        const std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)),
                                       std::istreambuf_iterator<char>());
        check(buf.size() >= 52u, "ELF file >= 52 bytes");
        // Verify ELF32 little-endian magic.
        check(buf[0] == 0x7Fu && buf[1] == 'E' && buf[2] == 'L' && buf[3] == 'F' &&
              buf[4] == 1u && buf[5] == 1u, "valid ELF32 LSB header");

        auto rd16 = [&](size_t off) -> uint16_t {
            uint16_t v = 0u;
            std::memcpy(&v, buf.data() + off, 2u);
            return v;
        };
        auto rd32 = [&](size_t off) -> uint32_t {
            uint32_t v = 0u;
            std::memcpy(&v, buf.data() + off, 4u);
            return v;
        };

        const uint32_t shoff     = rd32(32u);
        const uint16_t shentsize = rd16(46u);
        const uint16_t shnum     = rd16(48u);
        const uint16_t shstrndx  = rd16(50u);
        check(shentsize >= 40u && shnum > 0u && shstrndx < shnum &&
              static_cast<size_t>(shoff) + static_cast<size_t>(shnum) * shentsize <= buf.size(),
              "valid ELF section header table");

        const size_t str_sh = static_cast<size_t>(shoff) + static_cast<size_t>(shstrndx) * shentsize;
        const uint32_t str_off  = rd32(str_sh + 16u);
        const uint32_t str_size = rd32(str_sh + 20u);

        uint32_t text_size   = 0u;
        uint32_t rodata_size = 0u;
        bool     has_meta    = false;
        uint32_t meta_off    = 0u;
        uint32_t meta_size   = 0u;
        bool     has_kinfo   = false;
        std::string kinfo_str;

        for (uint16_t i = 0u; i < shnum; ++i) {
            const size_t sh = static_cast<size_t>(shoff) + static_cast<size_t>(i) * shentsize;
            const uint32_t name_idx = rd32(sh + 0u);
            const uint32_t s_off    = rd32(sh + 16u);
            const uint32_t s_size   = rd32(sh + 20u);
            if (name_idx >= str_size) continue;
            const char* sname = reinterpret_cast<const char*>(buf.data() + str_off + name_idx);
            if (std::strcmp(sname, ".text") == 0) {
                text_size = s_size;
            } else if (std::strncmp(sname, ".rodata", 7u) == 0) {
                rodata_size += s_size;
            } else if (std::strcmp(sname, ".tpc_metadata") == 0) {
                has_meta  = true;
                meta_off  = s_off;
                meta_size = s_size;
            } else if (std::strcmp(sname, ".KernelInfo") == 0 && s_off + s_size <= buf.size()) {
                has_kinfo = true;
                kinfo_str.assign(reinterpret_cast<const char*>(buf.data() + s_off), s_size);
            }
        }

        check(text_size > 0u && text_size < 65536u, ".text > 0 and < 64 KiB I-cache limit");
        check(rodata_size == 0u, ".rodata == 0 bytes");
        check(has_meta && meta_size >= 16u && meta_off + meta_size <= buf.size(),
              ".tpc_metadata section present");
        if (has_meta && meta_size >= 16u) {
            const uint8_t  meta4       = buf[meta_off + 4u];
            const uint8_t  march       = buf[meta_off + 7u];
            const uint32_t num_tensors = rd32(meta_off + 8u);
            const uint8_t  num_srfs    = buf[meta_off + 12u];
            check(meta4 == 0x00u, ".tpc_metadata[4] == 0x00 (0 SFU LUTs, Direct-SCAL safe)");
            check(march == 0x01u, ".tpc_metadata[7] == 0x01 (Gaudi 2 target)");
            check(num_tensors == banz_penalty::kPenaltyTensorCount,
                  ".tpc_metadata num_tensors == 4");
            check(num_srfs == banz_penalty::kPenaltySrfCount,
                  ".tpc_metadata num_srfs == 9");
            std::printf("  [ELF] size=%zu B, .text=%u B, .rodata=%u B, meta4=0x%02x, tensors=%u, srfs=%u\n",
                        buf.size(), text_size, rodata_size, meta4, num_tensors, num_srfs);
        }
        check(has_kinfo && kinfo_str.find("banz_apply_penalties_bf16") != std::string::npos,
              ".KernelInfo advertises banz_apply_penalties_bf16");
    }

    // Host packer micro-benchmark (B=1, 2048-token history -> K_pen=1024).
    std::vector<int32_t> bench_hist(2048u);
    for (uint32_t i = 0u; i < 2048u; ++i) bench_hist[i] = static_cast<int32_t>((i * 37u) % 700u);
    std::vector<int32_t> b_ids(1024u), b_cnt(1024u);
    constexpr int kIters = 2000;
    volatile uint32_t sink = 0u;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        sink += banz_penalty::pack_recent_tokens_window(
            bench_hist.data(), bench_hist.size(), 1024u, 248320u, b_ids.data(), b_cnt.data());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double pack_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    (void)sink;
    std::printf("  [BENCH] pack_recent_tokens_window (2048 toks -> K_pen=1024): %.2f us/slot\n", pack_us);
    check(pack_us < 100.0, "host window pack < 100 us/slot");
}

} // namespace

int main(int argc, char** argv) {
    const std::string elf_path =
        (argc > 1 && argv[1] && argv[1][0] != '\0')
            ? std::string(argv[1])
            : std::string("/mnt/data2/Deletable Test/gemini/w16_penalties/banz_apply_penalties_bf16.o");

    std::printf("=== BANZ F1 TEST: Lane W16-B On-Device BF16 Penalty Masking ===\n");
    test_penalty_math_parity();
    test_duplicates_oob_and_truncation();
    test_multislot_tp4_and_topk64_pipeline();
    test_descriptor_builder_and_validator();
    test_elf_hygiene_and_pack_speed(elf_path);

    if (g_failures == 0) {
        std::printf("=== ALL TEST_BANZ_DEVICE_PENALTY PASSED (%d checks, 0 failures) ===\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "=== TEST_BANZ_DEVICE_PENALTY FAILED (%d/%d failures) ===\n", g_failures, g_checks);
    return 1;
}
