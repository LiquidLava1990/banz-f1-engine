// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CPU Unit Tests & Speed Benchmark for Item #9 (24-TPC Top-64 BF16 Sampler).

#include "banz_topk_sampler.hpp"
#include "banz/spec_verify.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <random>
#include <span>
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

// Independent full-vocab oracle matching `banz_glm53_p3::sample_logits_host_bf16`
// (for exact sampling parity verification without pulling heavy runner headers).
banz_topk::TopkSampleOutcome full_vocab_sample_oracle(const uint16_t* logits_bf16,
                                                      size_t vocab_size,
                                                      const banz_topk::TopkSamplingParams& sp,
                                                      uint64_t step_idx) {
    banz_topk::TopkSampleOutcome res{};
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float inv_t = sp.effective_inv_temp();
    const bool scale_inv = (inv_t > 0.0f && inv_t != 1.0f);
    const bool use_softcap = std::isfinite(sp.final_softcap) && sp.final_softcap > 0.0f;

    std::vector<float> z(vocab_size, neg_inf);
    float z_max = neg_inf;
    int32_t best_id = -1;
    bool any_valid = false;
    for (size_t v = 0u; v < vocab_size; ++v) {
        float val = banz_topk::bf16_to_f32(logits_bf16[v]);
        if (std::isnan(val) || val == neg_inf) continue;
        if (use_softcap) val = sp.final_softcap * std::tanh(val / sp.final_softcap);
        if (scale_inv) val *= inv_t;
        if (std::isnan(val) || val == neg_inf) continue;
        z[v] = val;
        if (!any_valid || val > z_max) {
            z_max = val;
            best_id = static_cast<int32_t>(v);
            any_valid = true;
        }
    }
    if (!any_valid) {
        res.token_id = -1;
        res.prob = 0.0;
        res.score_nan = true;
        return res;
    }
    constexpr float kExpUnderflowCut = -87.0f;
    if (inv_t <= 0.0f) {
        double sum_e = 0.0;
        if (std::isfinite(z_max)) {
            for (size_t v = 0u; v < vocab_size; ++v) {
                if (z[v] > neg_inf) {
                    const float d = z[v] - z_max;
                    if (d >= kExpUnderflowCut) sum_e += static_cast<double>(std::exp(d));
                }
            }
        }
        res.token_id = best_id;
        res.prob = (sum_e > 0.0 && std::isfinite(sum_e)) ? (1.0 / sum_e) : 1.0;
        res.logprob = std::log(res.prob);
        return res;
    }

    const double u = banz_topk::splitmix64_uniform(sp.seed, step_idx);
    const bool use_min_p = std::isfinite(z_max) && std::isfinite(sp.min_p) && sp.min_p > 0.0f;
    const float mp_thresh = use_min_p ? (z_max + std::log(std::min(sp.min_p, 1.0f))) : neg_inf;
    const bool use_top_k = (sp.top_k > 0) && (static_cast<size_t>(sp.top_k) < vocab_size);
    const bool use_top_p = std::isfinite(sp.top_p) && sp.top_p > 0.0f && sp.top_p < 1.0f;

    std::vector<uint32_t> kept;
    kept.reserve(vocab_size);
    for (size_t v = 0u; v < vocab_size; ++v) {
        if (use_min_p ? (z[v] >= mp_thresh) : (z[v] > neg_inf)) {
            kept.push_back(static_cast<uint32_t>(v));
        }
    }
    if (use_top_k && static_cast<size_t>(sp.top_k) < kept.size()) {
        std::sort(kept.begin(), kept.end(), [&](uint32_t a, uint32_t b) {
            return (z[a] != z[b]) ? (z[a] > z[b]) : (a < b);
        });
        const float tau_k = z[kept[static_cast<size_t>(sp.top_k) - 1u]];
        size_t cut_k = static_cast<size_t>(sp.top_k);
        while (cut_k < kept.size() && z[kept[cut_k]] >= tau_k) ++cut_k;
        kept.resize(cut_k);
    }

    float top_z = neg_inf;
    for (uint32_t id : kept) if (z[id] > top_z) top_z = z[id];
    std::vector<float> w(vocab_size, 0.0f);
    double sum_w = 0.0;
    for (uint32_t id : kept) {
        const float wi = std::isfinite(top_z)
            ? ((z[id] - top_z >= kExpUnderflowCut) ? std::exp(z[id] - top_z) : 0.0f)
            : ((z[id] == top_z) ? 1.0f : 0.0f);
        w[id] = wi;
        sum_w += static_cast<double>(wi);
    }

    if (use_top_p && sum_w > 0.0) {
        std::sort(kept.begin(), kept.end(), [&](uint32_t a, uint32_t b) {
            return (z[a] != z[b]) ? (z[a] > z[b]) : (a < b);
        });
        const double need_mass = static_cast<double>(sp.top_p) * sum_w;
        double cum = 0.0;
        size_t cut = kept.size();
        for (size_t i = 0u; i < kept.size(); ++i) {
            cum += static_cast<double>(w[kept[i]]);
            if (cum >= need_mass) { cut = i + 1u; break; }
        }
        cut = std::max<size_t>(1u, cut);
        double cut_sum = 0.0;
        for (size_t i = 0u; i < cut; ++i) cut_sum += static_cast<double>(w[kept[i]]);
        const double target = u * cut_sum;
        double acc = 0.0;
        uint32_t pick = kept[cut - 1u];
        for (size_t i = 0u; i < cut; ++i) {
            acc += static_cast<double>(w[kept[i]]);
            if (acc >= target) { pick = kept[i]; break; }
        }
        res.token_id = static_cast<int32_t>(pick);
        res.prob = static_cast<double>(w[pick]) / cut_sum;
        res.logprob = std::log(res.prob);
        return res;
    }

    if (!use_top_k) {
        std::sort(kept.begin(), kept.end());
    }
    const double target = u * sum_w;
    double acc = 0.0;
    uint32_t pick = kept.back();
    for (uint32_t id : kept) {
        if (w[id] > 0.0f) {
            acc += static_cast<double>(w[id]);
            pick = id;
            if (acc >= target) break;
        }
    }
    res.token_id = static_cast<int32_t>(pick);
    res.prob = static_cast<double>(w[pick]) / sum_w;
    res.logprob = std::log(res.prob);
    return res;
}

// Exact reference top-K using full std::sort over (order_key desc, token_id asc).
std::vector<banz_topk::TopkCandidate> reference_topk_sort(const std::vector<uint16_t>& logits,
                                                         uint32_t top_k,
                                                         uint32_t vocab_offset = 0u) {
    std::vector<banz_topk::TopkCandidate> valid;
    valid.reserve(logits.size());
    for (size_t i = 0u; i < logits.size(); ++i) {
        const uint16_t k = banz_topk::bf16_to_order_key(logits[i]);
        if (k != 0u) {
            valid.push_back(banz_topk::TopkCandidate{
                banz_topk::order_key_to_bf16(k),
                static_cast<int32_t>(vocab_offset + static_cast<uint32_t>(i))
            });
        }
    }
    std::sort(valid.begin(), valid.end(), [](const banz_topk::TopkCandidate& a,
                                             const banz_topk::TopkCandidate& b) {
        const uint16_t ka = a.order_key();
        const uint16_t kb = b.order_key();
        return (ka != kb) ? (ka > kb) : (a.token_id < b.token_id);
    });
    std::vector<banz_topk::TopkCandidate> out(top_k);
    for (uint32_t i = 0u; i < top_k; ++i) {
        if (i < valid.size()) {
            out[i] = valid[i];
        } else {
            out[i] = banz_topk::TopkCandidate{banz_topk::kBf16NegInfBits, -1};
        }
    }
    return out;
}

void test_bf16_order_key_exhaustive() {
    std::printf("[TEST 1] Exhaustive 65,536 BF16 order-key bijection & monotonicity...\n");
    for (uint32_t b = 0u; b < 65536u; ++b) {
        const uint16_t bits = static_cast<uint16_t>(b);
        const float f = banz_topk::bf16_to_f32(bits);
        const uint16_t key = banz_topk::bf16_to_order_key(bits);
        if (std::isnan(f) || bits == banz_topk::kBf16NegInfBits) {
            check(key == 0x0000u, "NaN/-Inf must map to order key 0");
            check(banz_topk::order_key_to_bf16(key) == banz_topk::kBf16NegInfBits,
                  "key 0 must invert to -Inf");
        } else {
            check(key >= 0x0080u, "finite/+Inf order key must be >= 0x0080");
            const uint16_t inv = banz_topk::order_key_to_bf16(key);
            const uint16_t expected = (bits == 0x8000u) ? 0x0000u : bits;
            check(inv == expected, "order_key_to_bf16 must invert exactly");
        }
    }
    // Verify monotonicity across sample pairs including -0.0 / +0.0 / subnormals / +Inf.
    const uint16_t ordered[] = {
        0xFF7Fu, // -3.389e38
        0xC2C8u, // -100.0
        0xBF80u, // -1.0
        0x8001u, // -min_subnormal
        0x0000u, // +0.0
        0x0001u, // +min_subnormal
        0x3F80u, // +1.0
        0x42C8u, // +100.0
        0x7F7Fu, // +3.389e38
        0x7F80u, // +Inf
    };
    check(banz_topk::bf16_to_order_key(0x8000u) == banz_topk::bf16_to_order_key(0x0000u),
          "-0.0bf and +0.0bf must share identical order key");
    for (size_t i = 1u; i < sizeof(ordered) / sizeof(ordered[0]); ++i) {
        check(banz_topk::bf16_to_order_key(ordered[i - 1u]) <
              banz_topk::bf16_to_order_key(ordered[i]),
              "order key must be strictly increasing");
    }
    std::printf("  [OK] 65,536/65,536 BF16 codes verified\n");
}

void test_exact_topk64_and_edge_cases() {
    std::printf("[TEST 2] Exact Top-64 VRF bitonic match, ties, NaN/-Inf, odd shapes, TP4 merge...\n");
    std::mt19937 rng(0xB412F109u);

    // 2a. Various vocab sizes including GLM-5.3 shard (38,720) & odd non-128-aligned sizes.
    const uint32_t sizes[] = {1u, 17u, 63u, 64u, 65u, 127u, 128u, 129u, 1000u, 38720u};
    for (uint32_t vs : sizes) {
        std::vector<uint16_t> logits(vs);
        std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
        for (uint32_t i = 0u; i < vs; ++i) {
            logits[i] = banz_topk::f32_to_bf16_rne(dist(rng));
        }
        // Inject NaNs, -Inf, -0.0, +0.0.
        if (vs >= 5u) {
            logits[0] = 0x7FC0u; // qNaN
            logits[1] = 0xFFC1u; // -sNaN
            logits[2] = 0xFF80u; // -Inf
            logits[3] = 0x8000u; // -0.0
            logits[4] = 0x0000u; // +0.0
        }
        const auto plan = banz_topk::plan_topk64_24tpc(vs, 1u, 64u, 24u);
        uint16_t got_vals[64];
        int32_t  got_ids[64];
        banz_topk::simulate_topk64_kernel_row(
            logits.data(), vs, plan.num_chunks, plan.chunk_size, 64u, 1000u, got_vals, got_ids);
        const auto ref = reference_topk_sort(logits, 64u, 1000u);
        for (uint32_t k = 0u; k < 64u; ++k) {
            check(got_vals[k] == ref[k].bf16_bits && got_ids[k] == ref[k].token_id,
                  "simulate_topk64_kernel_row mismatch vs reference_topk_sort");
        }
    }

    // 2b. Adversarial deterministic tie-breaks across 24 chunks (all-equal + -0.0/+0.0 ties).
    {
        const uint32_t vs = 4096u;
        std::vector<uint16_t> ties(vs, 0x3F80u); // all +1.0bf
        // Make 100 tokens tie at +2.0bf scattered across chunks.
        for (uint32_t i = 0u; i < 100u; ++i) {
            ties[i * 37u + 13u] = 0x4000u; // +2.0bf
        }
        const auto plan = banz_topk::plan_topk64_24tpc(vs, 1u, 64u, 24u);
        uint16_t got_vals[64];
        int32_t  got_ids[64];
        banz_topk::simulate_topk64_kernel_row(
            ties.data(), vs, plan.num_chunks, plan.chunk_size, 64u, 0u, got_vals, got_ids);
        for (uint32_t k = 0u; k < 64u; ++k) {
            const int32_t exp_id = static_cast<int32_t>(k * 37u + 13u);
            check(got_vals[k] == 0x4000u && got_ids[k] == exp_id,
                  "deterministic lowest-token-id tie-break failed");
        }
    }

    // 2c. All-NaN / All-(-Inf) row -> all 64 slots padded (-Inf, -1), sampler reports score_nan.
    {
        std::vector<uint16_t> bad(512u, 0x7FC0u);
        for (uint32_t i = 0u; i < 256u; ++i) bad[i] = 0xFF80u;
        uint16_t got_vals[64];
        int32_t  got_ids[64];
        banz_topk::simulate_topk64_kernel_row(bad.data(), 512u, 4u, 128u, 64u, 0u, got_vals, got_ids);
        for (uint32_t k = 0u; k < 64u; ++k) {
            check(got_vals[k] == banz_topk::kBf16NegInfBits && got_ids[k] == -1,
                  "all-NaN/-Inf row must pad with (-Inf, -1)");
        }
        banz_topk::TopkCandidateSource src{got_vals, got_ids, 64u};
        banz_topk::TopkSamplingParams sp{};
        sp.temperature = 0.8f;
        const auto out = banz_topk::merge_and_sample_topk64(&src, 1u, sp, 0ULL);
        check(out.token_id == -1 && out.score_nan && out.valid_candidates == 0u,
              "all-NaN/-Inf sampler must return token_id=-1, score_nan=true");
    }

    // 2d. Full GLM-5.3 TP4 (4 ranks x 38,720 = 154,880) -> per-rank 24-TPC top-64 -> host merge == global top-64!
    {
        const uint32_t v_global = 154880u;
        const uint32_t v_shard  = v_global / 4u;
        std::vector<uint16_t> full_logits(v_global);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (uint32_t i = 0u; i < v_global; ++i) {
            full_logits[i] = banz_topk::f32_to_bf16_rne(nd(rng));
        }
        // Plant distinct high logits + ties across all 4 ranks.
        full_logits[123]    = banz_topk::f32_to_bf16_rne(18.5f);
        full_logits[40000]  = banz_topk::f32_to_bf16_rne(18.5f);
        full_logits[90000]  = banz_topk::f32_to_bf16_rne(19.25f);
        full_logits[154879] = banz_topk::f32_to_bf16_rne(17.75f);

        uint16_t r_vals[4][64];
        int32_t  r_ids[4][64];
        banz_topk::TopkCandidateSource srcs[4];
        const auto plan = banz_topk::plan_topk64_24tpc(v_shard, 1u, 64u, 24u);
        for (uint32_t r = 0u; r < 4u; ++r) {
            banz_topk::simulate_topk64_kernel_row(
                full_logits.data() + size_t(r) * v_shard,
                v_shard, plan.num_chunks, plan.chunk_size, 64u, r * v_shard,
                r_vals[r], r_ids[r]);
            srcs[r] = banz_topk::TopkCandidateSource{r_vals[r], r_ids[r], 64u};
        }
        banz_topk::TopkCandidate merged[64];
        const uint32_t n_valid = banz_topk::merge_topk64_sources(srcs, 4u, merged, 64u);
        const auto ref = reference_topk_sort(full_logits, 64u, 0u);
        check(n_valid == 64u, "TP4 merge must return 64 valid candidates");
        for (uint32_t k = 0u; k < 64u; ++k) {
            check(merged[k].bf16_bits == ref[k].bf16_bits && merged[k].token_id == ref[k].token_id,
                  "TP4 4-rank top-64 merge must exactly match global 154,880 top-64");
        }
        // Check D2H reduction math on full 154,880 vocab.
        const auto full_plan = banz_topk::plan_topk64_24tpc(v_global, 1u, 64u, 24u);
        check(full_plan.d2h_bytes_per_row_merged == 384u, "K=64 merged D2H must be 384 B/token");
        check(full_plan.d2h_reduction_ratio > 800.0, "D2H reduction must exceed 800x vs 309 KiB");
        std::printf("  [OK] 154,880 vocab D2H: 309,760 B -> %u B (%.1fx reduction, %u chunks x %u)\n",
                    full_plan.d2h_bytes_per_row_merged, full_plan.d2h_reduction_ratio,
                    full_plan.num_chunks, full_plan.chunk_size);
    }
}

void test_descriptor_builder_and_validator() {
    std::printf("[TEST 3] TPC launch descriptor builder & fail-closed validator...\n");
    std::string err;
    ge::TpcLaunchParams lp{};
    const auto plan = banz_topk::plan_topk64_24tpc(154880u, 1u, 64u, 24u);

    check(banz_topk::make_topk64_scan_params(
              0x10000ULL, 0xABCDULL, 0x20000ULL, 0x30000ULL, 0x40000ULL, 0x50000ULL,
              154880u, 1u, plan.num_chunks, plan.chunk_size, 64u, 0u, lp, &err),
          "make_topk64_scan_params valid build");
    check(banz_topk::validate_topk64_params(lp, &err), "validate_topk64_params scan valid");

    // Negative fail-closed tests.
    auto bad = lp; bad.small_vlm = true;
    check(!banz_topk::validate_topk64_params(bad, &err), "reject small_vlm=true");
    bad = lp; bad.srfs.pop_back();
    check(!banz_topk::validate_topk64_params(bad, &err), "reject wrong SRF count");
    bad = lp; bad.srfs[0] = 2u;
    check(!banz_topk::validate_topk64_params(bad, &err), "reject mode=2");
    bad = lp; bad.srfs[5] = 65u;
    check(!banz_topk::validate_topk64_params(bad, &err), "reject top_k=65");
    bad = lp; bad.wr_rate_limit_rst_token = 0u;
    check(!banz_topk::validate_topk64_params(bad, &err), "reject zero rate limit");
    bad = lp; bad.tensors[0].dim_0_size = 100u;
    check(!banz_topk::validate_topk64_params(bad, &err), "reject undersized in_logits");

    ge::TpcLaunchParams mp{};
    check(banz_topk::make_topk64_merge_params(
              0x10000ULL, 0xABCDULL, 0x40000ULL, 0x50000ULL, 0x60000ULL, 0x70000ULL,
              1u, plan.num_chunks, 64u, mp, &err),
          "make_topk64_merge_params valid build");
    check(banz_topk::validate_topk64_params(mp, &err), "validate_topk64_params merge valid");
    auto bad_m = mp; bad_m.tensors[2].dim_1_size = 0u;
    check(!banz_topk::validate_topk64_params(bad_m, &err), "reject undersized merge output");
    std::printf("  [OK] Scan & merge TPC descriptors validated\n");
}

void test_sampling_parity_vs_full_vocab() {
    std::printf("[TEST 4] Sampling parity (greedy, temp, top_k, top_p, min_p) vs full-vocab oracle...\n");
    std::mt19937 rng(0x5A1191E0u);
    const uint32_t V = 16384u;
    std::vector<uint16_t> logits(V);
    std::uniform_real_distribution<float> bg(-14.0f, -6.0f);
    for (uint32_t i = 0u; i < V; ++i) {
        logits[i] = banz_topk::f32_to_bf16_rne(bg(rng));
    }
    // Realistic peaked LLM head: top 32 tokens carry >99.9999% of probability mass.
    for (uint32_t j = 0u; j < 32u; ++j) {
        const uint32_t idx = (j * 499u + 71u) % V;
        const float val = 16.0f - 0.35f * static_cast<float>(j);
        logits[idx] = banz_topk::f32_to_bf16_rne(val);
    }

    const auto plan = banz_topk::plan_topk64_24tpc(V, 1u, 64u, 24u);
    uint16_t t_vals[64];
    int32_t  t_ids[64];
    banz_topk::simulate_topk64_kernel_row(
        logits.data(), V, plan.num_chunks, plan.chunk_size, 64u, 0u, t_vals, t_ids);
    banz_topk::TopkCandidateSource src{t_vals, t_ids, 64u};

    const banz_topk::TopkSamplingParams configs[] = {
        {0.0f, 0,  1.0f, 0.0f, 42ULL, 0.0f},   // greedy
        {0.7f, 0,  1.0f, 0.0f, 42ULL, 0.0f},   // pure temperature
        {0.8f, 40, 1.0f, 0.0f, 99ULL, 0.0f},   // top_k = 40 (exact match!)
        {0.9f, 50, 0.92f, 0.0f, 77ULL, 0.0f},  // top_k + top_p nucleus (exact match!)
        {1.0f, 0,  0.95f, 0.05f, 123ULL, 0.0f},// top_p + min_p
        {0.8f, 32, 0.90f, 0.02f, 555ULL, 30.0f}// softcap + top_k + top_p + min_p
    };

    for (size_t ci = 0u; ci < sizeof(configs) / sizeof(configs[0]); ++ci) {
        const auto& sp = configs[ci];
        for (uint64_t step = 0ULL; step < 32ULL; ++step) {
            const auto got = banz_topk::merge_and_sample_topk64(&src, 1u, sp, step);
            const auto ref = full_vocab_sample_oracle(logits.data(), V, sp, step);
            check(got.token_id == ref.token_id, "sampled token_id mismatch vs full-vocab oracle");
            check(std::abs(got.prob - ref.prob) < 1e-4, "sampled prob mismatch vs full-vocab oracle");
        }
    }
    std::printf("  [OK] 192/192 seeded draws matched full-vocab oracle (token_id exact, |dp|<1e-4)\n");
}

void test_host_merge_speed_benchmark() {
    std::printf("[TEST 5] Host merge + sample speed benchmark (< 0.05 ms/tok gate)...\n");
    std::mt19937 rng(0xBEEF2424u);
    std::uniform_real_distribution<float> dist(-10.0f, 15.0f);

    // Prepare 4 TP ranks x 64 AND 24 chunks x 64.
    uint16_t vals24[24][64];
    int32_t  ids24[24][64];
    banz_topk::TopkCandidateSource srcs24[24];
    for (uint32_t c = 0u; c < 24u; ++c) {
        std::vector<banz_topk::TopkCandidate> tmp(64u);
        for (uint32_t i = 0u; i < 64u; ++i) {
            tmp[i] = {banz_topk::f32_to_bf16_rne(dist(rng)), static_cast<int32_t>(c * 6454u + i)};
        }
        std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) {
            return a.order_key() > b.order_key();
        });
        for (uint32_t i = 0u; i < 64u; ++i) {
            vals24[c][i] = tmp[i].bf16_bits;
            ids24[c][i]  = tmp[i].token_id;
        }
        srcs24[c] = {vals24[c], ids24[c], 64u};
    }

    banz_topk::TopkSamplingParams sp{};
    sp.temperature = 0.8f;
    sp.top_k = 50;
    sp.top_p = 0.95f;
    sp.seed  = 0x12345678ULL;

    constexpr int kIters = 10000;
    volatile int64_t sink = 0;

    // Benchmark 4-rank TP4 merge + sample.
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        const auto o = banz_topk::merge_and_sample_topk64(srcs24, 4u, sp, static_cast<uint64_t>(it));
        sink += o.token_id;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double tp4_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;

    // Benchmark 24-chunk raw merge + sample.
    const auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        const auto o = banz_topk::merge_and_sample_topk64(srcs24, 24u, sp, static_cast<uint64_t>(it));
        sink += o.token_id;
    }
    const auto t3 = std::chrono::steady_clock::now();
    const double c24_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / kIters;

    (void)sink;
    std::printf("  [BENCH] TP4 (4x64) merge+sample: %.5f ms/tok (%.2f us/tok)\n", tp4_ms, tp4_ms * 1000.0);
    std::printf("  [BENCH] 24-chunk (24x64) merge+sample: %.5f ms/tok (%.2f us/tok)\n", c24_ms, c24_ms * 1000.0);
    check(tp4_ms < 0.05, "TP4 host merge+sample must be < 0.05 ms/tok");
    check(c24_ms < 0.05, "24-chunk host merge+sample must be < 0.05 ms/tok");
}

// The distribution behind the plain sampler (`merge_and_distribution_topk64`, two TP sources over 128 tokens) is the
// one the sampler draws from, and first tokens written through pair walk guesses and the lossless verify
// (banz/spec_verify.hpp, the GLM p/q hook's path) follow it. Chi-square at p = 0.001 over 200,000 draws.
double chi2_crit_001(double dof) {
    const double z = 3.090, h = 2.0 / (9.0 * dof);
    return dof * std::pow(1.0 - h + z * std::sqrt(h), 3.0);
}

bool follows(const banz::spec::SparseDist& p, const std::map<int32_t, uint64_t>& counts, uint64_t n) {
    double chi = 0.0, seen = 0.0;
    uint32_t cells = 0u;
    for (size_t i = 0u; i < p.ids.size(); ++i) {
        const auto it = counts.find(p.ids[i]);
        const double got = (it == counts.end()) ? 0.0 : double(it->second), want = double(n) * p.probs[i];
        seen += got;
        chi += (got - want) * (got - want) / want;
        ++cells;
    }
    return seen == double(n) && cells >= 2u && chi < chi2_crit_001(double(cells - 1u));
}

banz::spec::SparseDist merged_row_dist(const std::vector<uint16_t>& lg, const std::vector<int32_t>& ids,
                                       const banz_topk::TopkSamplingParams& sp) {
    const banz_topk::TopkCandidateSource src[2] = {{lg.data(), ids.data(), 64u}, {lg.data() + 64, ids.data() + 64, 64u}};
    int32_t di[banz_topk::kMaxTopK];
    double dp[banz_topk::kMaxTopK];
    const uint32_t n = banz_topk::merge_and_distribution_topk64(src, 2u, sp, di, dp);
    return {{di, di + n}, {dp, dp + n}};
}

void test_distribution_behind_sampler() {
    std::mt19937_64 gen(2026u);
    std::normal_distribution<float> z(0.0f, 2.0f), w(0.0f, 0.7f);
    std::vector<int32_t> ids(128);
    std::vector<uint16_t> lg0(128), lg1(128);
    for (uint32_t i = 0u; i < 128u; ++i) {
        ids[i] = int32_t(i);
        lg0[i] = banz_topk::f32_to_bf16_rne(z(gen));
        lg1[i] = banz_topk::f32_to_bf16_rne(z(gen));
    }
    banz_topk::TopkSamplingParams sp{};
    sp.temperature = 0.8f;
    sp.top_p = 0.95f;
    sp.seed = 99u;
    const std::vector<banz::spec::SparseDist> p{merged_row_dist(lg0, ids, sp), merged_row_dist(lg1, ids, sp),
                                                merged_row_dist(lg1, ids, sp)};
    std::vector<float> pred(128 * 4), succ(128 * 4), proj(2 * 4), unary(32);
    for (auto* v : {&pred, &succ, &proj, &unary}) {
        for (auto& x : *v) x = w(gen);
    }
    std::vector<int32_t> cand(32);
    for (auto& c : cand) c = int32_t(gen() % 128u);
    const banz::spec::PairTables t{pred.data(), succ.data(), 4u, 128u};
    const banz::spec::WalkRows rows{cand.data(), unary.data(), proj.data(), 16u};
    const banz::spec::SampleShape shape{sp.temperature, 0, sp.top_p};
    const banz_topk::TopkCandidateSource src0[2] = {{lg0.data(), ids.data(), 64u}, {lg0.data() + 64, ids.data() + 64, 64u}};
    std::map<int32_t, uint64_t> spec_first, plain_first;
    const uint64_t n = 200000u;
    std::vector<banz::spec::SparseDist> q;
    int32_t g[2]{};
    for (uint64_t k = 0u; k < n; ++k) {
        const banz::spec::DrawKey key{sp.seed, 7u};
        const uint32_t m = banz::spec::draw_walk(t, rows, 2u, 7, shape, key, k * 4u, g, q);
        const auto r = banz::spec::verify_chain(std::span(p).first(m + 1u), q, std::span(g, m), key, k * 4u);
        ++spec_first[r.kept >= 1u ? g[0] : r.next];
        ++plain_first[banz_topk::merge_and_sample_topk64(src0, 2u, sp, k).token_id];
    }
    check(follows(p[0], plain_first, n), "the distribution behind the sampler is the one the sampler draws from");
    check(follows(p[0], spec_first, n), "first tokens through walk guesses and the p/q verify follow it");
}

} // namespace

int main() {
    std::printf("=== BANZ F1 TEST: Item #9 24-TPC Top-64 BF16 Sampler ===\n");
    test_bf16_order_key_exhaustive();
    test_exact_topk64_and_edge_cases();
    test_descriptor_builder_and_validator();
    test_sampling_parity_vs_full_vocab();
    test_host_merge_speed_benchmark();
    test_distribution_behind_sampler();
    if (g_failures == 0) {
        std::printf("=== ALL TEST_BANZ_TOPK64 PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== TEST_BANZ_TOPK64 FAILED (%d failures) ===\n", g_failures);
    return 1;
}
