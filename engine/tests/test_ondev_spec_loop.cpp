// SPDX-License-Identifier: Apache-2.0
// Standalone CPU unit tests for On-Device Speculative Verification & Lock-Free PCIe Ring
// (`tools/banz_ondev_spec_loop.hpp`, matching `kernels/src/banz_ondev_spec_verify_i32.c`).

#include "banz_ondev_spec_loop.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace sp = banz::spec;

static int g_failures = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

// Chi-square critical value at p = 0.001 (Wilson-Hilferty approximation).
static double chi2_crit_001(double dof) {
    const double z = 3.090;
    const double h = 2.0 / (9.0 * dof);
    return dof * std::pow(1.0 - h + z * std::sqrt(h), 3.0);
}

// ============================================================================
// 1. Greedy Verification Parity Across B=1..24, K=0..7, Reject/Accept/EOS/Inactive
// ============================================================================

static void test_greedy_exhaustive_parity() {
    std::mt19937 rng(0x51EC2026u);

    alignas(256) std::array<uint8_t, sp::OnDevSpecHostRing::total_ring_bytes(sp::kOnDevSpecHostPktWordsWide)> ring_buf{};
    sp::OnDevSpecLoop loop(/*enable_override=*/true);
    std::string       err;
    check(loop.attach_ring(ring_buf.data(), 0x20000000ULL, ring_buf.size(),
                           sp::kOnDevSpecHostPktWordsWide, &err),
          "greedy: attach extended ring");

    int32_t seq = 1;
    for (uint32_t B = 1u; B <= sp::kOnDevSpecMaxSlots; ++B) {
        for (uint32_t K = 0u; K <= sp::kOnDevSpecMaxDraftK; ++K) {
            const uint32_t d_dim0 = std::max(1u, K);
            const uint32_t t_dim0 = K + 1u;

            std::vector<int32_t>            draft_ids(static_cast<size_t>(B) * d_dim0, -1);
            std::vector<int32_t>            target_ids(static_cast<size_t>(B) * t_dim0, 0);
            std::vector<int32_t>            slot_meta(static_cast<size_t>(B) * 4u, 0);
            std::vector<sp::OnDevSpecSlotInput> slot_inputs(B);

            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t scenario = (b + K + B) % 7u;
                const bool     active   = (scenario != 0u);
                const uint32_t dlen     = (K == 0u) ? 0u
                                                    : ((scenario == 6u) ? 0u : (1u + ((b + K) % K)));
                const int32_t  eos_id   = (scenario == 4u || scenario == 5u) ? 999 : -1;
                const int32_t  cur_pos  = 10 + static_cast<int32_t>(b * 17u + K);

                slot_inputs[b] = sp::OnDevSpecSlotInput{
                    static_cast<int32_t>(b), cur_pos, dlen, eos_id, active, false};

                for (uint32_t j = 0u; j < K; ++j) {
                    const int32_t tok = 100 + static_cast<int32_t>((rng() % 500u));
                    draft_ids[static_cast<size_t>(b) * d_dim0 + j]  = tok;
                    target_ids[static_cast<size_t>(b) * t_dim0 + j] = tok;
                }
                target_ids[static_cast<size_t>(b) * t_dim0 + K] = 700 + static_cast<int32_t>(b);

                if (dlen > 0u) {
                    if (scenario == 1u) {
                        // Full accept + bonus
                        target_ids[static_cast<size_t>(b) * t_dim0 + dlen] = 777;
                    } else if (scenario == 2u) {
                        // 0-accept (reject at j=0)
                        target_ids[static_cast<size_t>(b) * t_dim0 + 0u] =
                            draft_ids[static_cast<size_t>(b) * d_dim0 + 0u] + 1;
                    } else if (scenario == 3u) {
                        // Mid-reject at j = dlen / 2
                        const uint32_t mid = dlen / 2u;
                        target_ids[static_cast<size_t>(b) * t_dim0 + mid] =
                            draft_ids[static_cast<size_t>(b) * d_dim0 + mid] + 3;
                    } else if (scenario == 4u) {
                        // EOS mid-block on accepted draft
                        const uint32_t ep = dlen / 2u;
                        draft_ids[static_cast<size_t>(b) * d_dim0 + ep]  = eos_id;
                        target_ids[static_cast<size_t>(b) * t_dim0 + ep] = eos_id;
                    } else if (scenario == 5u) {
                        // EOS on rejected draft must NOT trigger EOS; bonus/reject EOS DOES trigger EOS
                        draft_ids[static_cast<size_t>(b) * d_dim0 + 0u]  = eos_id;
                        target_ids[static_cast<size_t>(b) * t_dim0 + 0u] = (b % 2u == 0u) ? 555 : eos_id;
                    }
                } else if (scenario == 5u) {
                    target_ids[static_cast<size_t>(b) * t_dim0 + 0u] = eos_id;
                }
            }

            check(sp::OnDevSpecLoop::pack_slot_meta(slot_inputs, slot_meta.data(), &err),
                  "greedy: pack_slot_meta");

            sp::OnDevSpecVerifyRequest req{};
            req.batch_size            = B;
            req.max_k                 = K;
            req.mode                  = sp::OnDevSpecVerifyMode::kGreedy;
            req.step_seq              = seq;
            req.bufs.draft_ids_va     = (K > 0u) ? 0x10001000ULL : 0ULL;
            req.bufs.target_ids_va    = 0x10002000ULL;
            req.bufs.slot_meta_va     = 0x10003000ULL;
            req.bufs.out_slot_meta_va = 0x10004000ULL;
            req.bufs.out_emitted_va   = 0x10005000ULL;

            sp::OnDevSpecVerifyLaunchDesc desc{};
            check(loop.build_verify_launch(req, desc, &err), "greedy: build_verify_launch");
            check(desc.srfs[0] == B && desc.srfs[1] == K && desc.srfs[2] == 0u &&
                      desc.srfs[3] == static_cast<uint32_t>(seq),
                  "greedy: launch SRF match");

            std::vector<int32_t> out_meta(static_cast<size_t>(B) * 4u, -99);
            std::vector<int32_t> out_emit(static_cast<size_t>(B) * t_dim0, -99);

            sp::OnDevSpecCpuRefInput ref_in{};
            ref_in.batch_size    = B;
            ref_in.max_k         = K;
            ref_in.mode          = sp::OnDevSpecVerifyMode::kGreedy;
            ref_in.step_seq      = seq;
            ref_in.draft_ids     = (K > 0u) ? draft_ids.data() : nullptr;
            ref_in.target_ids    = target_ids.data();
            ref_in.slot_meta     = slot_meta.data();
            ref_in.draft_dim0    = d_dim0;
            ref_in.target_dim0   = t_dim0;
            ref_in.emit_dim0     = t_dim0;
            ref_in.host_pkt_dim0 = sp::kOnDevSpecHostPktWordsWide;

            sp::OnDevSpecCpuRefOutput ref_out{};
            ref_out.out_slot_meta = out_meta.data();
            ref_out.out_emitted   = out_emit.data();
            ref_out.host_pkt      = loop.ring().slot_host_ptr(seq);

            check(sp::cpu_verify_reference(ref_in, ref_out, &err), "greedy: cpu_verify_reference");

            sp::OnDevSpecStepResult polled{};
            check(loop.poll_step_packet(seq, slot_inputs, polled, 1000ULL, &err),
                  "greedy: poll_step_packet");

            // Independent naive SpecDecoder::accept_greedy check per slot.
            for (uint32_t b = 0u; b < B; ++b) {
                const sp::OnDevSpecSlotInput&  si  = slot_inputs[b];
                const sp::OnDevSpecSlotOutcome& po = polled.slots[b];
                const int32_t*                 om  = out_meta.data() + static_cast<size_t>(b) * 4u;
                const int32_t*                 oe  = out_emit.data() + static_cast<size_t>(b) * t_dim0;

                if (!si.active) {
                    check(om[0] == si.cur_pos && om[1] == 0 && om[2] == -1 && om[3] == 0,
                          "greedy inactive out_slot_meta");
                    check(po.accept_cnt == 0u && po.new_pos == si.cur_pos && !po.needs_rollback && !po.hit_eos,
                          "greedy inactive polled");
                    for (uint32_t i = 0u; i < t_dim0; ++i) check(oe[i] == -1, "greedy inactive out_emitted");
                    continue;
                }

                std::vector<int32_t> expected_emit;
                bool                 expected_eos   = false;
                int32_t              expected_bonus = -1;
                uint32_t             acc_drafts     = 0u;
                while (acc_drafts < si.draft_len) {
                    const int32_t d = draft_ids[static_cast<size_t>(b) * d_dim0 + acc_drafts];
                    const int32_t t = target_ids[static_cast<size_t>(b) * t_dim0 + acc_drafts];
                    if (d < 0 || t < 0 || d != t) break;
                    expected_emit.push_back(d);
                    ++acc_drafts;
                    if (si.eos_id >= 0 && d == si.eos_id) {
                        expected_eos = true;
                        break;
                    }
                }
                if (!expected_eos) {
                    const int32_t fin = target_ids[static_cast<size_t>(b) * t_dim0 + acc_drafts];
                    expected_emit.push_back(fin);
                    expected_bonus = fin;
                    if (si.eos_id >= 0 && fin == si.eos_id) expected_eos = true;
                }

                const int32_t exp_cnt = static_cast<int32_t>(expected_emit.size());
                check(om[0] == si.cur_pos + exp_cnt, "greedy new_pos parity");
                check(om[1] == exp_cnt, "greedy accept_cnt parity");
                check(om[2] == expected_bonus, "greedy bonus_or_reject parity");
                check(om[3] == (expected_eos ? 1 : 0), "greedy hit_eos parity");

                check(po.new_pos == si.cur_pos + exp_cnt, "greedy polled new_pos");
                check(po.accept_cnt == static_cast<uint32_t>(exp_cnt), "greedy polled accept_cnt");
                check(po.hit_eos == expected_eos, "greedy polled hit_eos");
                check(!po.needs_bonus_fallback, "greedy ext ring no bonus fallback");
                check(po.rollback_kv_rows == (si.draft_len + 1u - static_cast<uint32_t>(exp_cnt)),
                      "greedy polled rollback_kv_rows");

                for (uint32_t i = 0u; i < t_dim0; ++i) {
                    const int32_t want = (i < expected_emit.size()) ? expected_emit[i] : -1;
                    check(oe[i] == want, "greedy out_emitted exact match");
                    check(po.emitted[i] == want, "greedy polled emitted exact match");
                }
            }
            ++seq;
        }
    }
}

// ============================================================================
// 2. Stochastic Rejection Sampling: Exact Boundaries + Lossless Chi-Square Law
// ============================================================================

static void test_stochastic_boundaries_and_lossless_law() {
    const float eps_below_1 = std::nextafter(1.0f, 0.0f);
    const float subnorm_lo  = std::numeric_limits<float>::denorm_min();
    const float subnorm_hi  = subnorm_lo * 4.0f;
    const float qnan        = std::numeric_limits<float>::quiet_NaN();
    const float pinf        = std::numeric_limits<float>::infinity();

    // Boundary predicate tests (exact match with TPC `spec_stochastic_accept`).
    check(sp::detail::stochastic_accept_f32(0.8f, 0.5f, 0.0f), "stoch: pt > pd, u=0");
    check(sp::detail::stochastic_accept_f32(0.8f, 0.5f, eps_below_1), "stoch: pt > pd, u=1-eps");
    check(sp::detail::stochastic_accept_f32(0.5f, 0.5f, eps_below_1), "stoch: pt == pd, u=1-eps");
    check(sp::detail::stochastic_accept_f32(subnorm_hi, subnorm_lo, eps_below_1), "stoch: subnorm pt > pd");
    check(sp::detail::stochastic_accept_f32(subnorm_lo, subnorm_lo, eps_below_1), "stoch: subnorm pt == pd");
    check(sp::detail::stochastic_accept_f32(0.25f, 0.8f, 0.0f), "stoch: pt < pd, u=+0.0f");
    check(sp::detail::stochastic_accept_f32(0.25f, 0.8f, -0.0f), "stoch: pt < pd, u=-0.0f");
    check(!sp::detail::stochastic_accept_f32(0.25f, 0.8f, eps_below_1), "stoch: pt < pd, u=1-eps rejects");
    check(sp::detail::stochastic_accept_f32(0.25f, 0.5f, 0.49999f), "stoch: u*pd < pt accepts");
    check(!sp::detail::stochastic_accept_f32(0.25f, 0.5f, 0.5f), "stoch: u*pd == pt rejects");
    check(!sp::detail::stochastic_accept_f32(0.5f, 0.0f, 0.0f), "stoch: pd == 0 rejects");
    check(!sp::detail::stochastic_accept_f32(0.0f, 0.5f, 0.0f), "stoch: pt == 0 rejects");
    check(!sp::detail::stochastic_accept_f32(0.5f, -0.1f, 0.0f), "stoch: pd < 0 rejects");
    check(!sp::detail::stochastic_accept_f32(-0.1f, 0.5f, 0.0f), "stoch: pt < 0 rejects");
    check(!sp::detail::stochastic_accept_f32(0.5f, 0.5f, 1.0f), "stoch: u == 1.0 rejects");
    check(!sp::detail::stochastic_accept_f32(0.5f, 0.5f, -0.01f), "stoch: u < 0 rejects");
    check(!sp::detail::stochastic_accept_f32(qnan, 0.5f, 0.1f), "stoch: NaN pt rejects");
    check(!sp::detail::stochastic_accept_f32(0.5f, qnan, 0.1f), "stoch: NaN pd rejects");
    check(!sp::detail::stochastic_accept_f32(0.5f, 0.5f, qnan), "stoch: NaN u rejects");
    check(!sp::detail::stochastic_accept_f32(pinf, 0.5f, 0.1f), "stoch: +Inf pt rejects");
    check(!sp::detail::stochastic_accept_f32(0.5f, pinf, 0.1f), "stoch: +Inf pd rejects");

    // Lossless speculative distribution check (chi-square at p = 0.001 over 200,000 trials):
    // Target p over V=6 tokens vs heavily mismatched draft q (including q[5]=0 where p[5]>0).
    constexpr int32_t          V = 6;
    const std::array<float, V> p = {0.30f, 0.25f, 0.20f, 0.12f, 0.08f, 0.05f};
    const std::array<float, V> q = {0.10f, 0.45f, 0.20f, 0.15f, 0.10f, 0.00f};

    std::array<double, V> res_w{};
    double                res_sum = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        res_w[static_cast<size_t>(v)] = std::max(0.0, static_cast<double>(p[static_cast<size_t>(v)]) -
                                                          static_cast<double>(q[static_cast<size_t>(v)]));
        res_sum += res_w[static_cast<size_t>(v)];
    }

    auto sample_from = [](const auto& weights, double total, double u) -> int32_t {
        const double target = u * total;
        double       acc    = 0.0;
        int32_t      last   = 0;
        for (size_t i = 0u; i < weights.size(); ++i) {
            if (weights[i] <= 0.0) continue;
            acc += static_cast<double>(weights[i]);
            last = static_cast<int32_t>(i);
            if (target < acc) return last;
        }
        return last;
    };

    std::mt19937_64                     rng(0xD5A0B123456789ABULL);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::array<uint64_t, V>             counts{};
    constexpr uint64_t                  kTrials = 200'000ULL;

    int32_t draft_id  = 0;
    int32_t target[2] = {0, 0};
    float   pt_buf    = 0.0f;
    float   pd_buf    = 0.0f;
    float   u_buf     = 0.0f;
    int32_t sm[4]     = {0, 1, -1, static_cast<int32_t>(sp::kOnDevSpecSlotFlagActive | sp::kOnDevSpecSlotFlagStochastic)};
    int32_t osm[4]    = {0, 0, 0, 0};
    int32_t oem[2]    = {-1, -1};

    sp::OnDevSpecCpuRefInput in{};
    in.batch_size   = 1u;
    in.max_k        = 1u;
    in.mode         = sp::OnDevSpecVerifyMode::kStochastic;
    in.step_seq     = 1;
    in.kernel_flags = sp::kOnDevSpecKernelFlagSkipHost;
    in.draft_ids    = &draft_id;
    in.target_ids   = target;
    in.target_probs = &pt_buf;
    in.draft_probs  = &pd_buf;
    in.rand_u       = &u_buf;
    in.slot_meta    = sm;

    sp::OnDevSpecCpuRefOutput out{};
    out.out_slot_meta = osm;
    out.out_emitted   = oem;

    for (uint64_t t = 0u; t < kTrials; ++t) {
        draft_id  = sample_from(q, 1.0, uni(rng));
        pt_buf    = p[static_cast<size_t>(draft_id)];
        pd_buf    = q[static_cast<size_t>(draft_id)];
        u_buf     = static_cast<float>(uni(rng));
        if (u_buf >= 1.0f) u_buf = eps_below_1;
        target[0] = sample_from(res_w, res_sum, uni(rng)); // residual draw if rejected
        target[1] = sample_from(p, 1.0, uni(rng));         // bonus draw if accepted

        sp::cpu_verify_reference(in, out);
        const int32_t tok0 = oem[0];
        check(tok0 >= 0 && tok0 < V, "stoch chi2: valid tok0");
        ++counts[static_cast<size_t>(tok0)];
    }

    double chi2 = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        const double exp_c = static_cast<double>(kTrials) * static_cast<double>(p[static_cast<size_t>(v)]);
        const double diff  = static_cast<double>(counts[static_cast<size_t>(v)]) - exp_c;
        chi2 += (diff * diff) / exp_c;
    }
    const double crit = chi2_crit_001(static_cast<double>(V - 1));
    check(chi2 < crit, "stoch chi2: emitted distribution matches exact target law p");

    // Mixed per-slot mode (mode == 2): slot 0 greedy, slot 1 stochastic, slot 2 inactive.
    const int32_t m_draft[6]   = {10, 20, 30, 40, 50, 60};
    const int32_t m_target[9]  = {10, 99, 88, 77, 66, 55, 44, 33, 22};
    const float   m_pt[6]      = {0.0f, 0.0f, 0.9f, 0.2f, 0.0f, 0.0f};
    const float   m_pd[6]      = {0.0f, 0.0f, 0.5f, 0.8f, 0.0f, 0.0f};
    const float   m_u[6]       = {0.0f, 0.0f, 0.9f, 0.9f, 0.0f, 0.0f};
    const int32_t m_sm[12]     = {
        5, 2, -1, static_cast<int32_t>(sp::kOnDevSpecSlotFlagActive),
        8, 2, -1, static_cast<int32_t>(sp::kOnDevSpecSlotFlagActive | sp::kOnDevSpecSlotFlagStochastic),
        12, 2, -1, 0,
    };
    int32_t m_osm[12]{};
    int32_t m_oem[9]{};

    sp::OnDevSpecCpuRefInput min{};
    min.batch_size   = 3u;
    min.max_k        = 2u;
    min.mode         = sp::OnDevSpecVerifyMode::kPerSlot;
    min.kernel_flags = sp::kOnDevSpecKernelFlagSkipHost;
    min.draft_ids    = m_draft;
    min.target_ids   = m_target;
    min.target_probs = m_pt;
    min.draft_probs  = m_pd;
    min.rand_u       = m_u;
    min.slot_meta    = m_sm;

    sp::OnDevSpecCpuRefOutput mout{m_osm, m_oem, nullptr};
    check(sp::cpu_verify_reference(min, mout), "mixed per-slot cpu_verify_reference");
    // Slot 0 (greedy): draft 0 (10) == target 0 (10), draft 1 (20) != target 1 (99) -> emit {10, 99}, pos=7
    check(m_osm[0] == 7 && m_osm[1] == 2 && m_osm[2] == 99 && m_oem[0] == 10 && m_oem[1] == 99 && m_oem[2] == -1,
          "mixed per-slot slot0 greedy");
    // Slot 1 (stoch): draft 0 (pt=0.9>=pd=0.5 -> accept 30), draft 1 (u*pd=0.72>=pt=0.2 -> reject, emit target 66)
    check(m_osm[4] == 10 && m_osm[5] == 2 && m_osm[6] == 66 && m_oem[3] == 30 && m_oem[4] == 66 && m_oem[5] == -1,
          "mixed per-slot slot1 stochastic");
    // Slot 2 (inactive)
    check(m_osm[8] == 12 && m_osm[9] == 0 && m_osm[10] == -1 && m_oem[6] == -1,
          "mixed per-slot slot2 inactive");
}

// ============================================================================
// 3. PCIe Host Ring Wraparound, Standard/Ext Packets & Concurrent Lock-Free Order
// ============================================================================

static void test_ring_wraparound_and_lockfree_ordering() {
    alignas(256) std::array<uint8_t, sp::OnDevSpecHostRing::total_ring_bytes(sp::kOnDevSpecHostPktWords)> std_buf{};
    sp::OnDevSpecLoop loop(true);
    std::string       err;

    // Alignment and size validation must fail closed.
    check(!loop.attach_ring(std_buf.data() + 4, 0x30000000ULL, std_buf.size() - 4, sp::kOnDevSpecHostPktWords, &err),
          "ring: reject unaligned host ptr");
    check(!loop.attach_ring(std_buf.data(), 0x30000080ULL, std_buf.size(), sp::kOnDevSpecHostPktWords, &err),
          "ring: reject unaligned dev_va");
    check(!loop.attach_ring(std_buf.data(), 0x30000000ULL, std_buf.size() - 1, sp::kOnDevSpecHostPktWords, &err),
          "ring: reject undersized buffer");
    check(!loop.attach_ring(std_buf.data(), 0x30000000ULL, std_buf.size(), 9u, &err),
          "ring: reject unsupported pkt_words");
    check(!loop.ring().valid(), "ring: remains invalid after rejected attach");

    check(loop.attach_ring(std_buf.data(), 0x30000000ULL, std_buf.size(), sp::kOnDevSpecHostPktWords, &err),
          "ring: attach standard 8-word 4-slot ring");

    // Wrap around the 4-slot ring 25 steps (>6 full revolutions).
    constexpr uint32_t B = 4u;
    constexpr uint32_t K = 5u;
    for (int32_t step = 1; step <= 25; ++step) {
        std::array<sp::OnDevSpecSlotInput, B> sin{};
        std::array<int32_t, B * 4u>           sm{};
        std::array<int32_t, B * K>            draft{};
        std::array<int32_t, B * (K + 1u)>     target{};

        for (uint32_t b = 0u; b < B; ++b) {
            sin[b] = sp::OnDevSpecSlotInput{static_cast<int32_t>(10 + b), step * 10, K, 9999, true, false};
            for (uint32_t j = 0u; j < K; ++j) {
                const int32_t tok         = step * 100 + static_cast<int32_t>(b * 10u + j);
                draft[b * K + j]          = tok;
                target[b * (K + 1u) + j]  = tok;
            }
            // Reject slot b at index (step + b) % (K + 1)
            const uint32_t rej_at = static_cast<uint32_t>(step + static_cast<int32_t>(b)) % (K + 1u);
            target[b * (K + 1u) + rej_at] = 50000 + step * 10 + static_cast<int32_t>(b);
            if (rej_at < K) target[b * (K + 1u) + K] = 60000;
        }
        check(sp::OnDevSpecLoop::pack_slot_meta(sin, sm.data()), "ring wrap: pack_slot_meta");

        sp::OnDevSpecVerifyRequest req{};
        req.batch_size            = B;
        req.max_k                 = K;
        req.mode                  = sp::OnDevSpecVerifyMode::kGreedy;
        req.step_seq              = 0; // auto-allocate monotonic step_seq
        req.bufs.draft_ids_va     = 0x40001000ULL;
        req.bufs.target_ids_va    = 0x40002000ULL;
        req.bufs.slot_meta_va     = 0x40003000ULL;
        req.bufs.out_slot_meta_va = 0x40004000ULL;
        req.bufs.out_emitted_va   = 0x40005000ULL;

        sp::OnDevSpecVerifyLaunchDesc desc{};
        check(loop.build_verify_launch(req, desc, &err), "ring wrap: build_verify_launch");
        check(desc.step_seq == step, "ring wrap: auto step_seq monotonic");
        check(desc.ring_slot == static_cast<uint32_t>((step - 1) & 3), "ring wrap: slot index");
        check(desc.host_pkt_dev_va == 0x30000000ULL + desc.ring_slot * sp::kOnDevSpecRingSlotBytes,
              "ring wrap: 256B-aligned slot dev_va");
        // After arm_slot, packet must NOT be ready yet (even after wraparound!).
        check(!loop.ring().is_packet_ready(step, B), "ring wrap: armed slot not prematurely ready");

        std::array<int32_t, B * 4u>       osm{};
        std::array<int32_t, B * (K + 1u)> oem{};
        sp::OnDevSpecCpuRefInput          cin{};
        cin.batch_size   = B;
        cin.max_k        = K;
        cin.mode         = sp::OnDevSpecVerifyMode::kGreedy;
        cin.step_seq     = desc.step_seq;
        cin.draft_ids    = draft.data();
        cin.target_ids   = target.data();
        cin.slot_meta    = sm.data();
        cin.host_pkt_dim0 = sp::kOnDevSpecHostPktWords;
        sp::OnDevSpecCpuRefOutput cout{osm.data(), oem.data(), loop.ring().slot_host_ptr(desc.step_seq)};
        check(sp::cpu_verify_reference(cin, cout), "ring wrap: cpu_verify_reference");

        sp::OnDevSpecStepResult res{};
        check(loop.poll_step_packet(desc.step_seq, sin, res, 1000ULL, &err), "ring wrap: poll_step_packet");

        std::vector<sp::OnDevSpecKvRollbackEntry> rb;
        std::vector<sp::OnDevSpecTokenEvent>      ev;
        sp::OnDevSpecLoop::build_kv_rollback_plan(res, rb);
        sp::OnDevSpecLoop::drain_token_stream(res, ev);

        uint32_t want_rb = 0u;
        uint32_t want_ev = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t rej_at = static_cast<uint32_t>(step + static_cast<int32_t>(b)) % (K + 1u);
            const uint32_t exp_cnt = rej_at + 1u;
            check(res.slots[b].accept_cnt == exp_cnt, "ring wrap: accept_cnt");
            check(res.slots[b].rollback_kv_rows == (K + 1u - exp_cnt), "ring wrap: rollback_kv_rows");
            check(!res.slots[b].needs_bonus_fallback, "ring wrap K=5: no bonus fallback");
            if (exp_cnt < K + 1u) ++want_rb;
            want_ev += exp_cnt;
        }
        check(rb.size() == want_rb, "ring wrap: rollback plan count");
        check(ev.size() == want_ev, "ring wrap: drained token count");
    }

    // Standard 8-word ring with K=6 full accept must flag needs_bonus_fallback cleanly.
    {
        const int32_t seq6 = loop.allocate_step_seq();
        loop.ring().arm_slot(seq6, 1u);
        const std::array<int32_t, 6> d6  = {1, 2, 3, 4, 5, 6};
        const std::array<int32_t, 7> t6  = {1, 2, 3, 4, 5, 6, 7};
        const std::array<int32_t, 4> sm6 = {20, 6, -1, static_cast<int32_t>(sp::kOnDevSpecSlotFlagActive)};
        std::array<int32_t, 4>       osm6{};
        std::array<int32_t, 7>       oem6{};
        sp::OnDevSpecCpuRefInput     in6{};
        in6.batch_size    = 1u;
        in6.max_k         = 6u;
        in6.step_seq      = seq6;
        in6.draft_ids     = d6.data();
        in6.target_ids    = t6.data();
        in6.slot_meta     = sm6.data();
        in6.host_pkt_dim0 = sp::kOnDevSpecHostPktWords;
        sp::OnDevSpecCpuRefOutput out6{osm6.data(), oem6.data(), loop.ring().slot_host_ptr(seq6)};
        check(sp::cpu_verify_reference(in6, out6), "std ring K=6 full accept ref");
        check(oem6[6] == 7 && osm6[1] == 7 && osm6[2] == 7, "std ring K=6 device out_emitted[6] exact");

        const std::array<sp::OnDevSpecSlotInput, 1> sin6 = {
            sp::OnDevSpecSlotInput{0, 20, 6u, -1, true, false}};
        sp::OnDevSpecStepResult res6{};
        check(loop.poll_step_packet(seq6, sin6, res6, 1000ULL), "std ring K=6 poll");
        check(res6.slots[0].accept_cnt == 7u && res6.slots[0].needs_bonus_fallback,
              "std ring K=6 full accept flags needs_bonus_fallback");
    }

    // A full block carries eight tokens. Neither legacy packet may emit a padding token.
    for (auto words : {8u, 10u, 11u}) {
        alignas(256) std::array<uint8_t, sp::OnDevSpecHostRing::total_ring_bytes(11)> buf{};
        sp::OnDevSpecLoop wide(true);
        check(wide.attach_ring(buf.data(), 0x60000000ULL, buf.size(), words), "attach full block ring");
        const int32_t seq = wide.allocate_step_seq();
        wide.ring().arm_slot(seq, 1);
        const int32_t ids[] = {10, 11, 12, 13, 14, 15, 16, 17};
        int32_t meta[] = {20, 7, -1, int32_t(sp::kOnDevSpecSlotFlagActive)};
        int32_t osm[4]{}, emitted[8]{};
        sp::OnDevSpecCpuRefInput in{};
        in.batch_size = 1; in.max_k = 7; in.step_seq = seq; in.host_pkt_dim0 = words;
        in.draft_ids = in.target_ids = ids; in.slot_meta = meta;
        sp::OnDevSpecCpuRefOutput out{osm, emitted, wide.ring().slot_host_ptr(seq)};
        check(sp::cpu_verify_reference(in, out) && std::equal(ids, ids + 8, emitted), "full block output");
        const std::array<sp::OnDevSpecSlotInput, 1> inputs = {sp::OnDevSpecSlotInput{0, 20, 7, -1, true, false}};
        sp::OnDevSpecStepResult got{};
        check(wide.poll_step_packet(seq, inputs, got, 1000), "poll full block");
        const auto& slot = got.slots[0];
        check(slot.accept_cnt == 8 && slot.new_pos == 28 && slot.accepted_drafts == 7 &&
              slot.needs_bonus_fallback == (words != 11) && slot.next_anchor == (words == 11 ? 17 : -1),
              "full block anchor and legacy fallback");
        std::vector<sp::OnDevSpecTokenEvent> events;
        sp::OnDevSpecLoop::drain_token_stream(got, events);
        check(events.size() == (words == 11 ? 8u : words == 10 ? 7u : 6u), "inline token count");
    }

    // Multi-threaded lock-free sentinel ordering stress test (producer vs spin-polling consumer).
    {
        loop.reset_sequence(1);
        constexpr int32_t  kSteps = 200;
        constexpr uint32_t kB     = 8u;
        constexpr uint32_t kK     = 4u;

        std::atomic<int32_t> consumer_done_seq{0};
        std::atomic<bool>    mt_ok{true};

        std::thread producer([&]() {
            for (int32_t s = 1; s <= kSteps; ++s) {
                // Keep <= 3 steps ahead of consumer so 4-slot ring never laps unread slot.
                while (s - consumer_done_seq.load(std::memory_order_acquire) >=
                       static_cast<int32_t>(sp::kOnDevSpecRingDepth)) {
                    std::this_thread::yield();
                }
                loop.ring().arm_slot(s, kB);

                std::array<int32_t, kB * kK>        dr{};
                std::array<int32_t, kB * (kK + 1u)> tg{};
                std::array<int32_t, kB * 4u>        sm{};
                std::array<int32_t, kB * 4u>        osm{};
                std::array<int32_t, kB * (kK + 1u)> oem{};
                for (uint32_t b = 0u; b < kB; ++b) {
                    sm[b * 4u + 0u] = s * 5;
                    sm[b * 4u + 1u] = static_cast<int32_t>(kK);
                    sm[b * 4u + 2u] = -1;
                    sm[b * 4u + 3u] = static_cast<int32_t>(sp::kOnDevSpecSlotFlagActive);
                    for (uint32_t j = 0u; j < kK; ++j) {
                        const int32_t tok      = s * 1000 + static_cast<int32_t>(b * 10u + j);
                        dr[b * kK + j]         = tok;
                        tg[b * (kK + 1u) + j]  = tok;
                    }
                    tg[b * (kK + 1u) + kK] = s * 1000 + static_cast<int32_t>(b * 10u + kK);
                }

                sp::OnDevSpecCpuRefInput cin{};
                cin.batch_size    = kB;
                cin.max_k         = kK;
                cin.step_seq      = s;
                cin.draft_ids     = dr.data();
                cin.target_ids    = tg.data();
                cin.slot_meta     = sm.data();
                cin.host_pkt_dim0 = sp::kOnDevSpecHostPktWords;
                sp::OnDevSpecCpuRefOutput cout{osm.data(), oem.data(), loop.ring().slot_host_ptr(s)};
                sp::cpu_verify_reference(cin, cout);
            }
        });

        for (int32_t s = 1; s <= kSteps; ++s) {
            std::array<sp::OnDevSpecSlotInput, kB> sin{};
            for (uint32_t b = 0u; b < kB; ++b) {
                sin[b] = sp::OnDevSpecSlotInput{static_cast<int32_t>(b), s * 5, kK, -1, true, false};
            }
            sp::OnDevSpecStepResult res{};
            if (!loop.poll_step_packet(s, sin, res, 50'000'000ULL)) {
                mt_ok.store(false, std::memory_order_relaxed);
                break;
            }
            for (uint32_t b = 0u; b < kB; ++b) {
                if (res.slots[b].accept_cnt != kK + 1u) mt_ok.store(false, std::memory_order_relaxed);
                for (uint32_t j = 0u; j <= kK; ++j) {
                    const int32_t want = s * 1000 + static_cast<int32_t>(b * 10u + j);
                    if (res.slots[b].emitted[j] != want) mt_ok.store(false, std::memory_order_relaxed);
                }
            }
            consumer_done_seq.store(s, std::memory_order_release);
        }
        producer.join();
        check(mt_ok.load(std::memory_order_relaxed), "lock-free MT sentinel ordering zero torn reads");
    }
}

// ============================================================================
// 4. Fail-Closed Fallback Checks (Env Off, Missing Ring, Tree Spec, Bounds, Timeout)
// ============================================================================

static void test_fail_closed_fallbacks() {
    // Strict opt-in env parser
    check(!sp::parse_ondev_spec_loop_env(nullptr), "env: nullptr -> off");
    check(!sp::parse_ondev_spec_loop_env(""), "env: empty -> off");
    check(!sp::parse_ondev_spec_loop_env("0"), "env: 0 -> off");
    check(!sp::parse_ondev_spec_loop_env("false"), "env: false -> off");
    check(!sp::parse_ondev_spec_loop_env("true"), "env: true -> off (strict 1)");
    check(!sp::parse_ondev_spec_loop_env("2"), "env: 2 -> off");
    check(sp::parse_ondev_spec_loop_env("1"), "env: 1 -> on");

    alignas(256) std::array<uint8_t, sp::OnDevSpecHostRing::total_ring_bytes()> ring_buf{};
    std::string err;

    sp::OnDevSpecVerifyRequest req{};
    req.batch_size            = 4u;
    req.max_k                 = 3u;
    req.mode                  = sp::OnDevSpecVerifyMode::kGreedy;
    req.bufs.draft_ids_va     = 0x50001000ULL;
    req.bufs.target_ids_va    = 0x50002000ULL;
    req.bufs.slot_meta_va     = 0x50003000ULL;
    req.bufs.out_slot_meta_va = 0x50004000ULL;
    req.bufs.out_emitted_va   = 0x50005000ULL;

    sp::OnDevSpecVerifyLaunchDesc desc{};

    // Case A: Disabled (BANZ_ONDEV_SPEC_LOOP=0)
    {
        sp::OnDevSpecLoop disabled_loop(false);
        check(disabled_loop.attach_ring(ring_buf.data(), 0x60000000ULL, ring_buf.size()), "fail-closed: attach");
        check(!disabled_loop.is_eligible(false, 4u, 3u), "fail-closed: disabled ineligible");
        check(!disabled_loop.build_verify_launch(req, desc, &err), "fail-closed: disabled launch refused");
    }

    // Case B: Enabled, but ring not attached
    {
        sp::OnDevSpecLoop no_ring_loop(true);
        check(!no_ring_loop.is_eligible(false, 4u, 3u), "fail-closed: no ring ineligible");
        check(!no_ring_loop.build_verify_launch(req, desc, &err), "fail-closed: no ring launch refused");
    }

    // Case C: Enabled + ring attached, but tree-spec mode active
    {
        sp::OnDevSpecLoop loop(true);
        check(loop.attach_ring(ring_buf.data(), 0x60000000ULL, ring_buf.size()), "fail-closed: attach tree");
        check(loop.is_eligible(false, 4u, 3u), "fail-closed: linear spec eligible");
        check(!loop.is_eligible(true, 4u, 3u), "fail-closed: tree spec ineligible");

        sp::OnDevSpecVerifyRequest tree_req = req;
        tree_req.tree_spec_active           = true;
        check(!loop.build_verify_launch(tree_req, desc, &err), "fail-closed: tree spec launch refused");

        // Bounds & missing VA checks
        sp::OnDevSpecVerifyRequest bad_b = req;
        bad_b.batch_size                 = 25u;
        check(!loop.build_verify_launch(bad_b, desc, &err), "fail-closed: B=25 refused");

        sp::OnDevSpecVerifyRequest bad_k = req;
        bad_k.max_k                      = 7u;
        check(loop.build_verify_launch(bad_k, desc, &err) && desc.srfs[1] == 7u &&
              desc.tensors[0].dim_0_size == 7u && desc.tensors[1].dim_0_size == 8u &&
              desc.tensors[7].dim_0_size == 8u, "seven drafts, eight target and output rows");
        bad_k.max_k = 8u;
        check(!loop.build_verify_launch(bad_k, desc, &err), "fail-closed: K=8 refused");

        sp::OnDevSpecVerifyRequest bad_stoch = req;
        bad_stoch.mode                       = sp::OnDevSpecVerifyMode::kStochastic;
        check(!loop.build_verify_launch(bad_stoch, desc, &err), "fail-closed: stochastic without prob VAs refused");

        // Timeout check on armed, unwritten slot
        check(loop.build_verify_launch(req, desc, &err), "fail-closed: valid launch arms slot");
        const std::array<sp::OnDevSpecSlotInput, 4> sin = {{
            {0, 1, 3u, -1, true, false},
            {1, 1, 3u, -1, true, false},
            {2, 1, 3u, -1, true, false},
            {3, 1, 3u, -1, true, false},
        }};
        sp::OnDevSpecStepResult timed_out{};
        check(!loop.poll_step_packet(desc.step_seq, sin, timed_out, 64ULL, &err),
              "fail-closed: poll times out cleanly on unwritten sentinel");
    }
}

int main() {
    test_greedy_exhaustive_parity();
    test_stochastic_boundaries_and_lossless_law();
    test_ring_wraparound_and_lockfree_ordering();
    test_fail_closed_fallbacks();

    if (g_failures == 0) {
        std::printf("PASS: test_ondev_spec_loop (all checks green)\n");
        return 0;
    }
    std::printf("FAIL: test_ondev_spec_loop (%d failure(s))\n", g_failures);
    return 1;
}
