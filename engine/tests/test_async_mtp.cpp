// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Standalone C++20 Test Suite for Async MTP, Depth-2 Ring,
// Dual-Step Chunked Prefill / MicroBatch A/B / Split-K MME / 24-TPC Wavefront,
// and Gaudi 2 Sysfs Power & Clock Telemetry.

#include "banz/async_mtp.hpp"
#include "banz/kv_ring_window.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace {

int g_tests_passed = 0;

#define REQUIRE(cond)                                                              \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

void pass(const char* name) {
    ++g_tests_passed;
    std::printf("[PASS %02d] %s\n", g_tests_passed, name);
}

void test_mtp_state_abi_layout() {
    REQUIRE(sizeof(banz::MtpState) == 128u);
    REQUIRE(alignof(banz::MtpState) == 128u);

    banz::MtpState st{};
    st.accepted_count    = 101;
    st.bonus_token_id    = 202;
    st.last_accepted_idx = 303;
    st.kv_write_pos_prev = 404;
    st.kv_write_pos_next = 505;
    st.eos_hit_flag      = 1;
    st.step_seq_id       = 707;
    st.num_draft_k       = 8;
    for (int32_t i = 0; i < 16; ++i) {
        st.accepted_tokens[i] = 1000 + i;
    }
    for (int32_t i = 0; i < 8; ++i) {
        st.reserved[i] = 2000 + i;
    }

    int32_t words[32]{};
    std::memcpy(words, &st, sizeof(words));
    REQUIRE(words[0] == 101);
    REQUIRE(words[1] == 202);
    REQUIRE(words[2] == 303);
    REQUIRE(words[3] == 404);
    REQUIRE(words[4] == 505);
    REQUIRE(words[5] == 1);
    REQUIRE(words[6] == 707);
    REQUIRE(words[7] == 8);
    for (int32_t i = 0; i < 16; ++i) {
        REQUIRE(words[8 + i] == 1000 + i);
    }
    for (int32_t i = 0; i < 8; ++i) {
        REQUIRE(words[24 + i] == 2000 + i);
    }

    pass("MtpState 128-byte ABI layout & exact 32-word TPC-C field offsets");
}

void test_verify_mtp_cpu_all_k_cases() {
    const int32_t ks[4] = {1, 4, 8, 16};
    const int32_t hidden_dims[2] = {515, 1024}; // tests both partial-tail and full-tile dims

    for (int32_t hdim : hidden_dims) {
        for (int32_t k : ks) {
            std::vector<uint16_t> hidden(static_cast<size_t>(k + 1) * static_cast<size_t>(hdim));
            for (int32_t r = 0; r <= k; ++r) {
                for (int32_t c = 0; c < hdim; ++c) {
                    hidden[static_cast<size_t>(r) * static_cast<size_t>(hdim) + static_cast<size_t>(c)] =
                        static_cast<uint16_t>((r * 997 + c * 13 + k) & 0xFFFF);
                }
            }

            // 1. All-reject (accepted_count == 1)
            {
                std::vector<int32_t> target(static_cast<size_t>(k + 1));
                std::vector<int32_t> draft(static_cast<size_t>(k));
                for (int32_t i = 0; i < k; ++i) {
                    draft[static_cast<size_t>(i)]  = 100 + i;
                    target[static_cast<size_t>(i)] = 200 + i;
                }
                target[static_cast<size_t>(k)] = 999;

                banz::MtpState st{};
                st.kv_write_pos_prev = 50;
                std::vector<uint16_t> out_h(static_cast<size_t>(hdim), 0u);
                int32_t next_tok = -1;

                banz::MtpVerifyCpuParams p{};
                p.target_argmax_ids  = target.data();
                p.draft_token_ids    = draft.data();
                p.hidden_states_bf16 = hidden.data();
                p.num_draft_k        = k;
                p.hidden_dim         = hdim;
                p.eos_token_id       = 2;
                p.eos_token_id_2     = 3;
                p.max_seq_len        = 4096;

                REQUIRE(banz::verify_mtp_step_cpu(p, st, out_h.data(), &next_tok));
                REQUIRE(st.accepted_count == 1);
                REQUIRE(st.last_accepted_idx == 0);
                REQUIRE(st.bonus_token_id == target[0]);
                REQUIRE(next_tok == target[0]);
                REQUIRE(st.kv_write_pos_prev == 50);
                REQUIRE(st.kv_write_pos_next == 51);
                REQUIRE(st.eos_hit_flag == 0);
                REQUIRE(st.step_seq_id == 1);
                REQUIRE(st.num_draft_k == k);
                REQUIRE(st.accepted_tokens[0] == target[0]);
                for (int32_t i = 1; i < 16; ++i) {
                    REQUIRE(st.accepted_tokens[i] == -1);
                }
                for (int32_t i = 0; i < 8; ++i) {
                    REQUIRE(st.reserved[i] == 0);
                }
                REQUIRE(std::memcmp(out_h.data(), hidden.data(),
                                    static_cast<size_t>(hdim) * sizeof(uint16_t)) == 0);
            }

            // 2. Partial accept (accepted_count == 3 for k >= 4)
            if (k >= 4) {
                std::vector<int32_t> target(static_cast<size_t>(k + 1));
                std::vector<int32_t> draft(static_cast<size_t>(k));
                for (int32_t i = 0; i < k; ++i) {
                    draft[static_cast<size_t>(i)]  = 300 + i;
                    target[static_cast<size_t>(i)] = 300 + i;
                }
                target[2] = 777; // mismatch at index 2 -> accepted_count = 3 (indices 0, 1, 2)
                target[static_cast<size_t>(k)] = 888;

                banz::MtpState st{};
                st.kv_write_pos_prev = 100;
                st.kv_write_pos_next = 120; // chained advance must pick max(100, 120) = 120
                st.step_seq_id       = 5;
                std::vector<uint16_t> out_h(static_cast<size_t>(hdim), 0u);
                int32_t next_tok = -1;

                banz::MtpVerifyCpuParams p{};
                p.target_argmax_ids  = target.data();
                p.draft_token_ids    = draft.data();
                p.hidden_states_bf16 = hidden.data();
                p.num_draft_k        = k;
                p.hidden_dim         = hdim;
                p.eos_token_id       = 2;
                p.eos_token_id_2     = 3;
                p.max_seq_len        = 4096;

                REQUIRE(banz::verify_mtp_step_cpu(p, st, out_h.data(), &next_tok));
                REQUIRE(st.accepted_count == 3);
                REQUIRE(st.last_accepted_idx == 2);
                REQUIRE(st.bonus_token_id == 777);
                REQUIRE(next_tok == 777);
                REQUIRE(st.kv_write_pos_prev == 120);
                REQUIRE(st.kv_write_pos_next == 123);
                REQUIRE(st.eos_hit_flag == 0);
                REQUIRE(st.step_seq_id == 6);
                REQUIRE(st.accepted_tokens[0] == 300);
                REQUIRE(st.accepted_tokens[1] == 301);
                REQUIRE(st.accepted_tokens[2] == 777);
                for (int32_t i = 3; i < 16; ++i) {
                    REQUIRE(st.accepted_tokens[i] == -1);
                }
                const uint16_t* expected_row =
                    hidden.data() + 2u * static_cast<size_t>(hdim);
                REQUIRE(std::memcmp(out_h.data(), expected_row,
                                    static_cast<size_t>(hdim) * sizeof(uint16_t)) == 0);
            }

            // 3. Full accept (accepted_count == K + 1, including K=16 -> 17 lossless tokens)
            {
                std::vector<int32_t> target(static_cast<size_t>(k + 1));
                std::vector<int32_t> draft(static_cast<size_t>(k));
                for (int32_t i = 0; i < k; ++i) {
                    draft[static_cast<size_t>(i)]  = 500 + i;
                    target[static_cast<size_t>(i)] = 500 + i;
                }
                target[static_cast<size_t>(k)] = 900 + k;

                banz::MtpState st{};
                st.kv_write_pos_prev = 10;
                st.kv_write_pos_next = 10;
                std::vector<uint16_t> out_h(static_cast<size_t>(hdim), 0u);
                int32_t next_tok = -1;

                banz::MtpVerifyCpuParams p{};
                p.target_argmax_ids  = target.data();
                p.draft_token_ids    = draft.data();
                p.hidden_states_bf16 = hidden.data();
                p.num_draft_k        = k;
                p.hidden_dim         = hdim;
                p.eos_token_id       = 2;
                p.eos_token_id_2     = 3;
                p.max_seq_len        = 8192;

                REQUIRE(banz::verify_mtp_step_cpu(p, st, out_h.data(), &next_tok));
                REQUIRE(st.accepted_count == k + 1);
                REQUIRE(st.last_accepted_idx == k);
                REQUIRE(st.bonus_token_id == 900 + k);
                REQUIRE(next_tok == 900 + k);
                REQUIRE(st.kv_write_pos_prev == 10);
                REQUIRE(st.kv_write_pos_next == 10 + k + 1);
                REQUIRE(st.eos_hit_flag == 0);

                std::vector<int32_t> extracted;
                const size_t n_ext = banz::extract_accepted_tokens(st, extracted);
                REQUIRE(n_ext == static_cast<size_t>(k + 1));
                REQUIRE(extracted.size() == static_cast<size_t>(k + 1));
                for (int32_t i = 0; i <= k; ++i) {
                    REQUIRE(extracted[static_cast<size_t>(i)] == target[static_cast<size_t>(i)]);
                }

                const uint16_t* expected_row =
                    hidden.data() + static_cast<size_t>(k) * static_cast<size_t>(hdim);
                REQUIRE(std::memcmp(out_h.data(), expected_row,
                                    static_cast<size_t>(hdim) * sizeof(uint16_t)) == 0);
            }
        }
    }

    pass("verify_mtp_step_cpu across K={1,4,8,16} (all-reject, partial, full, hidden gather)");
}

void test_verify_mtp_eos_and_max_seq_len_clamp() {
    // EOS hit mid-draft (primary EOS at index 2 of K=8 -> truncates at accepted_count=3)
    {
        const int32_t k = 8;
        int32_t draft[8]  = {10, 11, 2, 13, 14, 15, 16, 17};
        int32_t target[9] = {10, 11, 2, 13, 14, 15, 16, 17, 18};
        banz::MtpState st{};
        st.kv_write_pos_prev = 200;
        st.kv_write_pos_next = 200;
        int32_t next_tok = -1;

        banz::MtpVerifyCpuParams p{};
        p.target_argmax_ids = target;
        p.draft_token_ids   = draft;
        p.num_draft_k       = k;
        p.eos_token_id      = 2;
        p.eos_token_id_2    = 99;
        p.max_seq_len       = 4096;

        REQUIRE(banz::verify_mtp_step_cpu(p, st, nullptr, &next_tok));
        REQUIRE(st.accepted_count == 3);
        REQUIRE(st.last_accepted_idx == 2);
        REQUIRE(st.bonus_token_id == 2);
        REQUIRE(next_tok == 2);
        REQUIRE(st.eos_hit_flag == 1);
        REQUIRE(st.accepted_tokens[0] == 10);
        REQUIRE(st.accepted_tokens[1] == 11);
        REQUIRE(st.accepted_tokens[2] == 2);
        REQUIRE(st.accepted_tokens[3] == -1);
    }

    // Secondary EOS hit mid-draft (eos_token_id_2 == 99 at index 1 of K=4)
    {
        const int32_t k = 4;
        int32_t draft[4]  = {40, 99, 42, 43};
        int32_t target[5] = {40, 99, 42, 43, 44};
        banz::MtpState st{};

        banz::MtpVerifyCpuParams p{};
        p.target_argmax_ids = target;
        p.draft_token_ids   = draft;
        p.num_draft_k       = k;
        p.eos_token_id      = 2;
        p.eos_token_id_2    = 99;
        p.max_seq_len       = 4096;

        REQUIRE(banz::verify_mtp_step_cpu(p, st, nullptr, nullptr));
        REQUIRE(st.accepted_count == 2);
        REQUIRE(st.eos_hit_flag == 1);
        REQUIRE(st.bonus_token_id == 99);
        REQUIRE(st.accepted_tokens[2] == -1);
    }

    // max_seq_len clamp
    {
        const int32_t k = 4;
        int32_t draft[4]  = {10, 11, 12, 13};
        int32_t target[5] = {10, 11, 12, 13, 14};
        banz::MtpState st{};
        st.kv_write_pos_prev = 1020;
        st.kv_write_pos_next = 1022;

        banz::MtpVerifyCpuParams p{};
        p.target_argmax_ids = target;
        p.draft_token_ids   = draft;
        p.num_draft_k       = k;
        p.eos_token_id      = 2;
        p.eos_token_id_2    = 3;
        p.max_seq_len       = 1024;

        REQUIRE(banz::verify_mtp_step_cpu(p, st, nullptr, nullptr));
        REQUIRE(st.accepted_count == 5);
        REQUIRE(st.kv_write_pos_prev == 1022);
        REQUIRE(st.kv_write_pos_next == 1024); // clamped cleanly at max_seq_len!
    }

    pass("verify_mtp_step_cpu EOS mid-draft truncation (eos1 & eos2) + max_seq_len clamp");
}

void test_depth2_mtp_ring_100_step_async() {
    banz::Depth2MtpRing ring;
    // Reject unaligned or colliding HBM slot addresses
    REQUIRE(!ring.init(0x1000000040ULL, 0x1000000080ULL, 0, 10000));
    REQUIRE(!ring.init(0x1000000080ULL, 0x1000000080ULL, 0, 10000));
    REQUIRE(ring.init(0x1000000000ULL, 0x1000000080ULL, 64, 500));

    constexpr uint64_t kTotalSteps = 100ULL;
    const int32_t k_cycle[4]       = {1, 4, 8, 16};

    std::vector<int32_t> expected_stream;
    std::vector<int32_t> drained_stream;

    // Simulate persistent device MtpState cursor (zero-host-sync on-device state)
    banz::MtpState device_running_state{};
    device_running_state.kv_write_pos_prev = 64;
    device_running_state.kv_write_pos_next = 64;

    auto run_device_step = [&](uint64_t step_id, int32_t k, banz::MtpState& out_snapshot) {
        std::vector<int32_t> draft(static_cast<size_t>(k));
        std::vector<int32_t> target(static_cast<size_t>(k + 1));

        // Deterministic varying acceptance pattern:
        // match_len cycles across 0 (all-reject), partial, and k (full accept)
        const int32_t match_len = static_cast<int32_t>(step_id % static_cast<uint64_t>(k + 1));
        for (int32_t i = 0; i < k; ++i) {
            const int32_t base_tok = static_cast<int32_t>(10000 + step_id * 32 + static_cast<uint64_t>(i));
            draft[static_cast<size_t>(i)]  = base_tok;
            target[static_cast<size_t>(i)] = (i < match_len) ? base_tok : (base_tok + 500000);
        }
        target[static_cast<size_t>(k)] = static_cast<int32_t>(900000 + step_id);

        banz::MtpVerifyCpuParams p{};
        p.target_argmax_ids = target.data();
        p.draft_token_ids   = draft.data();
        p.num_draft_k       = k;
        p.eos_token_id      = 2;
        p.eos_token_id_2    = 3;
        p.max_seq_len       = 500;

        REQUIRE(banz::verify_mtp_step_cpu(p, device_running_state, nullptr, nullptr));
        out_snapshot = device_running_state;

        const int32_t expected_accept = match_len + 1;
        REQUIRE(out_snapshot.accepted_count == expected_accept);
        for (int32_t i = 0; i < expected_accept; ++i) {
            expected_stream.push_back(target[static_cast<size_t>(i)]);
        }
    };

    // Prime step 0 into slot 0
    uint32_t slot0 = 99u;
    REQUIRE(ring.enqueue_step(0ULL, k_cycle[0], &slot0));
    REQUIRE(slot0 == 0u);
    REQUIRE(ring.in_flight_count() == 1u);

    banz::MtpState prev_snapshot{};
    run_device_step(0ULL, k_cycle[0], prev_snapshot);

    uint64_t max_in_flight_seen = 0ULL;

    // Continuous 100-step depth-2 pipeline:
    // Queue step N+1 into alternating slot BEFORE draining step N!
    for (uint64_t step = 1ULL; step < kTotalSteps; ++step) {
        const int32_t k = k_cycle[step % 4ULL];
        uint32_t slot   = 99u;
        // Step N+1 MUST enqueue while step N is still in-flight (zero host sync!)
        REQUIRE(ring.can_enqueue(step));
        REQUIRE(ring.enqueue_step(step, k, &slot));
        REQUIRE(slot == (step & 1ULL));

        if (ring.in_flight_count() > max_in_flight_seen) {
            max_in_flight_seen = ring.in_flight_count();
        }
        // Depth-2 invariant: both slots are in flight simultaneously!
        REQUIRE(ring.in_flight_count() == 2u);
        // Attempting to enqueue step+1 before draining step-1 must be rejected cleanly
        REQUIRE(!ring.can_enqueue(step + 1ULL));

        // Now step N-1 completes on device and drains on host while step N is in flight
        const uint32_t prev_slot = banz::Depth2MtpRing::slot_for_step(step - 1ULL);
        REQUIRE(ring.complete_slot(prev_slot, prev_snapshot));
        REQUIRE(ring.has_drainable_step());

        uint64_t drained_step_id = 0ULL;
        banz::MtpState drained_state{};
        REQUIRE(ring.drain_next_completed(drained_stream, &drained_state, &drained_step_id));
        REQUIRE(drained_step_id == step - 1ULL);
        REQUIRE(ring.in_flight_count() == 1u);

        // Execute step on device (ready for next iteration's completion)
        run_device_step(step, k, prev_snapshot);
    }

    // Complete & drain final step (99)
    const uint32_t last_slot = banz::Depth2MtpRing::slot_for_step(kTotalSteps - 1ULL);
    REQUIRE(ring.complete_slot(last_slot, prev_snapshot));
    uint64_t final_step_id = 0ULL;
    REQUIRE(ring.drain_next_completed(drained_stream, nullptr, &final_step_id));
    REQUIRE(final_step_id == kTotalSteps - 1ULL);
    REQUIRE(ring.in_flight_count() == 0u);
    REQUIRE(ring.completed_steps() == kTotalSteps);
    REQUIRE(max_in_flight_seen == 2ULL);

    // Exact token stream parity: zero dropped, zero duplicated, exact order!
    REQUIRE(drained_stream.size() == expected_stream.size());
    REQUIRE(drained_stream == expected_stream);

    // Safe KV overflow clamp against max_seq_len = 500
    REQUIRE(ring.current_kv_pos() == 500);
    REQUIRE(ring.total_accepted_tokens() == expected_stream.size());
    const double expected_mean =
        static_cast<double>(expected_stream.size()) / static_cast<double>(kTotalSteps);
    REQUIRE(std::fabs(ring.mean_accepted_tokens() - expected_mean) < 1e-9);

    pass("Depth2MtpRing 100-step async simulation (depth=2 overlap, lossless stream, KV clamp)");
}

void test_dual_step_planner_prefill_overlap_splitk_wavefront() {
    // 1. 15K prefill (15360 tokens) + C4 decode (4 decode tokens)
    const uint32_t kTotalPrefill = 15360u;
    const uint32_t kDecodeC4     = 4u;

    for (uint32_t max_ridge : {1024u, 2048u}) {
        const auto schedule = banz::DualStepPlanner::plan_chunked_prefill_schedule(
            kDecodeC4, kTotalPrefill, max_ridge, 8192u, 4096u);
        REQUIRE(!schedule.empty());

        uint32_t sum_prefill = 0u;
        for (size_t i = 0; i < schedule.size(); ++i) {
            const auto& s = schedule[i];
            REQUIRE(s.step_index == static_cast<uint32_t>(i));
            REQUIRE(s.decode_tokens == kDecodeC4); // Zero decode stall on every single step!
            REQUIRE(s.prefill_chunk > 0u);
            REQUIRE(s.total_active_tokens == s.decode_tokens + s.prefill_chunk);

            // Every ridge target must be one of {256, 512, 1024, 2048}
            bool in_sweet_spots = false;
            for (uint32_t spot : banz::kGaudi2MmeRidgeSweetSpots) {
                if (s.ridge_target_tokens == spot) {
                    in_sweet_spots = true;
                }
            }
            REQUIRE(in_sweet_spots);

            // All non-final steps hit exact MME ridge alignment!
            if (i + 1u < schedule.size()) {
                REQUIRE(s.is_exact_ridge_aligned);
                REQUIRE(s.total_active_tokens == s.ridge_target_tokens);
            }

            // Dual-Step MicroBatch A/B overlap assignment
            REQUIRE(s.dual_step_overlap_enabled);
            REQUIRE(s.microbatch_a_tokens > 0u);
            REQUIRE(s.microbatch_b_tokens > 0u);
            REQUIRE(s.microbatch_a_tokens + s.microbatch_b_tokens == s.total_active_tokens);
            REQUIRE(s.stream_a_phase0 == banz::StreamEnginePhase::kMme);
            REQUIRE(s.stream_b_phase0 == banz::StreamEnginePhase::kTpcEdmaNic);
            REQUIRE(s.stream_a_phase1 == banz::StreamEnginePhase::kTpcEdmaNic);
            REQUIRE(s.stream_b_phase1 == banz::StreamEnginePhase::kMme);

            sum_prefill += s.prefill_chunk;
        }
        REQUIRE(sum_prefill == kTotalPrefill);
    }

    // 2. Split-K MME activation on skinny decode GEMMs (M=1..16, K=4096..16384)
    for (uint32_t m : {1u, 4u, 8u, 16u}) {
        const auto p4k = banz::DualStepPlanner::plan_split_k_mme(m, 4096u, 4096u);
        REQUIRE(p4k.split_k == 2u);
        REQUIRE(p4k.k_per_slice == 2048u);
        REQUIRE(p4k.rmw_bf16_add);
        REQUIRE(p4k.mme_user_data == 0x03F0340Du);

        const auto p8k = banz::DualStepPlanner::plan_split_k_mme(m, 8192u, 4096u);
        REQUIRE(p8k.split_k == 4u);
        REQUIRE(p8k.k_per_slice == 2048u);
        REQUIRE(p8k.rmw_bf16_add);
        REQUIRE(p8k.mme_user_data == 0x03F0340Du);

        const auto p16k = banz::DualStepPlanner::plan_split_k_mme(m, 16384u, 4096u);
        REQUIRE(p16k.split_k == 4u);
        REQUIRE(p16k.k_per_slice == 4096u);
        REQUIRE(p16k.rmw_bf16_add);
        REQUIRE(p16k.mme_user_data == 0x03F0340Du);
    }

    // Split-K must NOT activate when M > 16 or K < 4096
    const auto p_fat = banz::DualStepPlanner::plan_split_k_mme(32u, 8192u, 4096u);
    REQUIRE(p_fat.split_k == 1u);
    REQUIRE(!p_fat.rmw_bf16_add);
    REQUIRE(p_fat.mme_user_data == 0u);

    const auto p_small_k = banz::DualStepPlanner::plan_split_k_mme(4u, 2048u, 4096u);
    REQUIRE(p_small_k.split_k == 1u);
    REQUIRE(!p_small_k.rmw_bf16_add);
    REQUIRE(p_small_k.mme_user_data == 0u);

    // 3. 24-TPC Wavefront Alignment (eliminating 25-workgroup tail waves!)
    REQUIRE(banz::DualStepPlanner::align_tpc_grid_24(0u) == 0u);
    REQUIRE(banz::DualStepPlanner::align_tpc_grid_24(1u) == 1u);
    REQUIRE(banz::DualStepPlanner::align_tpc_grid_24(16u) == 16u);
    REQUIRE(banz::DualStepPlanner::align_tpc_grid_24(24u) == 24u);
    REQUIRE(banz::DualStepPlanner::align_tpc_grid_24(25u) == 24u); // tail wave eliminated!
    REQUIRE(banz::DualStepPlanner::align_tpc_grid_24(30u) == 24u);
    REQUIRE(banz::DualStepPlanner::align_tpc_grid_24(36u) == 24u);
    REQUIRE(banz::DualStepPlanner::align_tpc_grid_24(37u) == 48u);
    REQUIRE(banz::DualStepPlanner::align_tpc_grid_24(48u) == 48u);
    REQUIRE(banz::DualStepPlanner::align_tpc_grid_24(49u) == 48u); // tail wave eliminated!
    REQUIRE(banz::DualStepPlanner::align_tpc_grid_24(72u) == 72u);

    const auto wf25 = banz::DualStepPlanner::plan_tpc_wavefront_24(25u);
    REQUIRE(wf25.grid_size == 24u);
    REQUIRE(wf25.waves == 1u);
    REQUIRE(wf25.items_per_wg == 2u);
    REQUIRE(wf25.folded_tail);

    pass("DualStepPlanner (15K prefill + C4 decode, MicroBatch A/B, Split-K MME, 24-TPC wavefront)");
}

void test_gaudi2_power_and_clock_telemetry() {
    namespace fs = std::filesystem;

    // Use R47-compliant temporary test root from env or current working directory (never /tmp)
    std::string base_root = "./sysfs_mock_worker12";
    if (const char* env_tmp = std::getenv("BANZ_TEST_TMP_DIR"); env_tmp != nullptr && env_tmp[0] != '\0') {
        base_root = std::string(env_tmp) + "/sysfs_mock_worker12";
    }

    auto write_file_str = [](const fs::path& p, const std::string& content) {
        std::ofstream ofs(p);
        REQUIRE(ofs.is_open());
        ofs << content;
    };

    const fs::path root(base_root);
    std::error_code ec;
    fs::remove_all(root, ec);

    // Card 0: Healthy 600W TDP ceiling, full 1700 MHz clock
    const fs::path dev0 = root / "accel0" / "device";
    fs::create_directories(dev0, ec);
    REQUIRE(!ec);
    write_file_str(dev0 / "power1_cap", "600000000\n");
    write_file_str(dev0 / "power1_cap_max", "600000000\n");
    write_file_str(dev0 / "clk_max_freq", "1700 MHz\n");
    write_file_str(dev0 / "clk_cur_freq", "1700 MHz\n");

    const auto r0 = banz::check_gaudi2_power_and_clocks_from_root(0u, base_root);
    REQUIRE(r0.sysfs_available);
    REQUIRE(r0.power_cap_uw == 600000000ULL);
    REQUIRE(r0.clk_max_freq_mhz == 1700ULL);
    REQUIRE(r0.clk_cur_freq_mhz == 1700ULL);
    REQUIRE(!r0.below_tdp_ceiling);
    REQUIRE(!r0.thermally_throttled);
    REQUIRE(r0.healthy);

    // Card 1: Power-capped below 600W (450W)
    const fs::path dev1 = root / "accel1" / "device";
    fs::create_directories(dev1, ec);
    REQUIRE(!ec);
    write_file_str(dev1 / "power1_cap", "450000000\n");
    write_file_str(dev1 / "power1_cap_max", "600000000\n");
    write_file_str(dev1 / "clk_max_freq", "1700\n");
    write_file_str(dev1 / "clk_cur_freq", "1700\n");

    const auto r1 = banz::check_gaudi2_power_and_clocks_from_root(1u, base_root);
    REQUIRE(r1.sysfs_available);
    REQUIRE(r1.below_tdp_ceiling);
    REQUIRE(!r1.thermally_throttled);
    REQUIRE(!r1.healthy);

    // Card 2: Thermally throttled (1200 MHz < 1700 MHz)
    const fs::path dev2 = root / "accel2" / "device";
    fs::create_directories(dev2, ec);
    REQUIRE(!ec);
    write_file_str(dev2 / "power1_cap", "600000000\n");
    write_file_str(dev2 / "power1_cap_max", "600000000\n");
    write_file_str(dev2 / "clk_max_freq", "1700\n");
    write_file_str(dev2 / "clk_cur_freq", "1200\n");

    const auto r2 = banz::check_gaudi2_power_and_clocks_from_root(2u, base_root);
    REQUIRE(r2.sysfs_available);
    REQUIRE(!r2.below_tdp_ceiling);
    REQUIRE(r2.thermally_throttled);
    REQUIRE(!r2.healthy);

    // Card 99: Missing sysfs -> graceful unavailable report
    const auto r99 = banz::check_gaudi2_power_and_clocks_from_root(99u, base_root);
    REQUIRE(!r99.sysfs_available);
    REQUIRE(!r99.healthy);

    fs::remove_all(root, ec);

    // Also exercise platform wrapper safely without crashing
    (void)banz::check_gaudi2_power_and_clocks(999u);

    pass("check_gaudi2_power_and_clocks (600W TDP ceiling, thermal throttle, graceful fallback)");
}

void test_hybrid_spec_state_bank_glm53_and_qwen4() {
    // Verify exact per-slot byte calculations matching model configs
    const uint64_t glm_rec_tp4  = banz::HybridSpecStateBank::glm53_flash_recurrent_slot_bytes(4u);
    const uint64_t glm_conv_tp4 = banz::HybridSpecStateBank::glm53_flash_conv_slot_bytes(4u);
    REQUIRE(glm_rec_tp4 == 34ULL * 16ULL * 128ULL * 128ULL * 4ULL);
    REQUIRE(glm_conv_tp4 == 34ULL * 16ULL * 128ULL * 3ULL * 2ULL);

    const uint64_t qw_rec_tp4  = banz::HybridSpecStateBank::qwen4_35b_a3b_recurrent_slot_bytes(4u);
    const uint64_t qw_conv_tp4 = banz::HybridSpecStateBank::qwen4_35b_a3b_conv_slot_bytes(4u);
    REQUIRE(qw_rec_tp4 == 30ULL * 8ULL * 128ULL * 128ULL * 4ULL);
    REQUIRE(qw_conv_tp4 == 30ULL * 8ULL * 128ULL * 3ULL * 2ULL);

    banz::HybridSpecStateBank bank;
    // Reject invalid alignment, zero sizes, overlapping VA ranges, or K > 16
    REQUIRE(!bank.init(4u, 3u, 0x100040ULL, 1024ULL, 0x200000ULL, 256ULL));
    REQUIRE(!bank.init(4u, 3u, 0x100000ULL, 1024ULL, 0x100800ULL, 256ULL)); // overlap!
    REQUIRE(!bank.init(4u, 17u, 0x100000ULL, 1024ULL, 0x200000ULL, 256ULL));

    // GLM-5.3-Flash TP4: 8 sequences, K=3 -> (1 + 3) = 4 slots/seq (32 total slots)
    REQUIRE(bank.init_synthetic(8u, 3u, glm_rec_tp4, glm_conv_tp4));
    REQUIRE(bank.valid());
    REQUIRE(bank.slots_per_seq() == 4u);
    REQUIRE(bank.total_slots() == 32u);
    REQUIRE(bank.total_state_copies() == 0ULL);

    // Simulate physical FP32 recurrent state & BF16 conv state in host arrays (1 scalar signature/slot)
    std::vector<int64_t> rec_mem(bank.total_slots(), 0);
    std::vector<int64_t> conv_mem(bank.total_slots(), 0);

    auto init_seq_sig = [&](uint32_t seq, int64_t seed) {
        const uint32_t cslot = bank.canonical_slot(seq);
        rec_mem[cslot]  = seed;
        conv_mem[cslot] = seed * 100;
    };
    init_seq_sig(0u, 10);
    init_seq_sig(5u, 50);

    // Run 20 speculative steps on seq 0 mixing all-reject (acc=1), partial (acc=2,3), full (acc=4)
    int64_t expected_canonical_rec = 10;
    for (int step = 0; step < 20; ++step) {
        const uint32_t dk = static_cast<uint32_t>((step % 3) + 1); // K in {1, 2, 3}
        banz::HybridVerifySlotPlan plan{};
        REQUIRE(bank.begin_verify_step(0u, dk, plan));
        REQUIRE(plan.valid);
        REQUIRE(plan.num_slots == 1u + dk);
        REQUIRE(bank.has_pending_verify(0u));
        // Double-begin before commit must fail
        banz::HybridVerifySlotPlan dup{};
        REQUIRE(!bank.begin_verify_step(0u, dk, dup));

        // Verify all (1 + dk) draft slots are strictly distinct within seq 0's [0..3] range
        std::set<uint32_t> uniq;
        for (uint32_t p = 0u; p <= dk; ++p) {
            REQUIRE(plan.draft_slots[p] < 4u);
            REQUIRE(uniq.insert(plan.draft_slots[p]).second);
            REQUIRE(plan.recurrent_vas[p] == bank.recurrent_slot_va(plan.draft_slots[p]));
            REQUIRE(plan.conv_vas[p] == bank.conv_slot_va(plan.draft_slots[p]));
        }

        // Simulate recurrent/conv scan: read input canonical, write distinct candidate state per pos
        const int64_t base_r = rec_mem[plan.input_canonical_slot];
        const int64_t base_c = conv_mem[plan.input_canonical_slot];
        REQUIRE(base_r == expected_canonical_rec);
        REQUIRE(base_c == expected_canonical_rec * 100);

        std::vector<int64_t> cand_r(dk + 1u);
        for (uint32_t p = 0u; p <= dk; ++p) {
            cand_r[p] = base_r + static_cast<int64_t>(step * 100 + static_cast<int>(p) + 1);
            rec_mem[plan.draft_slots[p]]  = cand_r[p];
            conv_mem[plan.draft_slots[p]] = cand_r[p] * 100;
        }

        // Guard O_GDN_SPEC_BUG_UPSTREAM_1202: reject accepted_count == 0 or > dk + 1 cleanly!
        REQUIRE(!bank.commit_accepted(0u, 0));
        REQUIRE(!bank.commit_accepted(0u, static_cast<int32_t>(dk + 2u)));
        REQUIRE(bank.has_pending_verify(0u));

        const int32_t acc = (step % static_cast<int>(dk + 1u)) + 1; // 1 .. dk+1
        banz::MtpState mtp{};
        mtp.accepted_count = acc;
        uint32_t new_canon = 999u;
        REQUIRE(bank.commit_from_mtp_state(0u, mtp, &new_canon));
        REQUIRE(!bank.has_pending_verify(0u));
        REQUIRE(new_canon == plan.draft_slots[static_cast<uint32_t>(acc - 1)]);
        REQUIRE(bank.canonical_slot(0u) == new_canon);
        REQUIRE(bank.canonical_recurrent_va(0u) == plan.recurrent_vas[static_cast<uint32_t>(acc - 1)]);
        REQUIRE(bank.canonical_conv_va(0u) == plan.conv_vas[static_cast<uint32_t>(acc - 1)]);

        // Exact zero corruption from rejected draft slots!
        expected_canonical_rec = cand_r[static_cast<uint32_t>(acc - 1)];
        REQUIRE(rec_mem[new_canon] == expected_canonical_rec);
        REQUIRE(conv_mem[new_canon] == expected_canonical_rec * 100);
    }

    // Seq 5 was completely untouched while seq 0 committed 20 times
    REQUIRE(rec_mem[bank.canonical_slot(5u)] == 50);
    REQUIRE(conv_mem[bank.canonical_slot(5u)] == 5000);
    REQUIRE(bank.total_commits() == 20ULL);
    REQUIRE(bank.total_pointer_swaps() > 0ULL);
    REQUIRE(bank.total_state_copies() == 0ULL);

    // Abort verify step leaves canonical slot untouched
    const uint32_t seq5_before = bank.canonical_slot(5u);
    banz::HybridVerifySlotPlan p5{};
    REQUIRE(bank.begin_verify_step(5u, 2u, p5));
    REQUIRE(bank.abort_verify_step(5u));
    REQUIRE(!bank.has_pending_verify(5u));
    REQUIRE(bank.canonical_slot(5u) == seq5_before);

    // Qwen4-35B-A3B bank with K=16 (17 slots/seq) also validates cleanly
    banz::HybridSpecStateBank qw_bank;
    REQUIRE(qw_bank.init_synthetic(4u, 16u, qw_rec_tp4, qw_conv_tp4));
    REQUIRE(qw_bank.slots_per_seq() == 17u);

    pass("HybridSpecStateBank ((1+K) slots, O(1) pointer-swap commit, 0 copies, GLM-5.3F & Qwen4)");
}

void test_mtp_concurrency_policy() {
    const auto glm = banz::MtpConcurrencyPolicy::glm53_flash();
    const auto qw  = banz::MtpConcurrencyPolicy::qwen4_35b_a3b();

    REQUIRE(glm.model_name() == "glm53_flash");
    REQUIRE(qw.model_name() == "qwen4_35b_a3b");

    // GLM-5.3-Flash: smooth step-down K=3 -> 2 -> 1 -> 0 with high accept rate (0.85)
    REQUIRE(glm.recommended_draft_k(0u, 0.85f) == 0u);
    REQUIRE(glm.recommended_draft_k(1u, 0.85f) == 3u);
    REQUIRE(glm.recommended_draft_k(4u, 0.85f) == 3u);
    REQUIRE(glm.recommended_draft_k(5u, 0.85f) == 2u);
    REQUIRE(glm.recommended_draft_k(12u, 0.85f) == 2u);
    REQUIRE(glm.recommended_draft_k(13u, 0.85f) == 1u);
    REQUIRE(glm.recommended_draft_k(31u, 0.85f) == 1u);
    REQUIRE(glm.recommended_draft_k(32u, 0.85f) == 0u);
    REQUIRE(glm.recommended_draft_k(64u, 0.99f) == 0u);
    REQUIRE(!glm.should_speculate(32u, 0.99f));

    // Smooth step-down on mean_accept_rate at low batch (B=2)
    REQUIRE(glm.recommended_draft_k(2u, 0.80f) == 3u);
    REQUIRE(glm.recommended_draft_k(2u, 0.55f) == 2u);
    REQUIRE(glm.recommended_draft_k(2u, 0.35f) == 1u);
    REQUIRE(glm.recommended_draft_k(2u, 0.249f) == 0u);
    REQUIRE(glm.recommended_draft_k(2u, 0.0f) == 0u);
    REQUIRE(glm.recommended_draft_k(2u, std::numeric_limits<float>::quiet_NaN()) == 0u);

    // Qwen4-35B-A3B: wider low-batch ridge (K=3 to B=8, K=2 to B=16, K=1 to B=31, K=0 at B>=32)
    REQUIRE(qw.recommended_draft_k(8u, 0.80f) == 3u);
    REQUIRE(qw.recommended_draft_k(9u, 0.80f) == 2u);
    REQUIRE(qw.recommended_draft_k(16u, 0.80f) == 2u);
    REQUIRE(qw.recommended_draft_k(17u, 0.80f) == 1u);
    REQUIRE(qw.recommended_draft_k(31u, 0.80f) == 1u);
    REQUIRE(qw.recommended_draft_k(32u, 0.80f) == 0u);
    REQUIRE(qw.recommended_draft_k(4u, 0.24f) == 0u);

    // Exhaustive monotonicity check across batches 1..64 and accept rates 0.00..1.00
    for (const auto* pol : {&glm, &qw}) {
        for (int a = 0; a <= 100; a += 5) {
            const float rate = static_cast<float>(a) * 0.01f;
            uint32_t prev_k  = pol->recommended_draft_k(1u, rate);
            for (uint32_t b = 2u; b <= 64u; ++b) {
                const uint32_t cur_k = pol->recommended_draft_k(b, rate);
                REQUIRE(cur_k <= prev_k);
                prev_k = cur_k;
            }
        }
        for (uint32_t b = 1u; b <= 64u; ++b) {
            uint32_t prev_k = pol->recommended_draft_k(b, 0.0f);
            for (int a = 5; a <= 100; a += 5) {
                const float rate     = static_cast<float>(a) * 0.01f;
                const uint32_t cur_k = pol->recommended_draft_k(b, rate);
                REQUIRE(cur_k >= prev_k);
                prev_k = cur_k;
            }
        }
    }

    pass("MtpConcurrencyPolicy (K=3->2->1->0 ridge cutoffs, monotonicity, GLM-5.3F & Qwen4)");
}

void test_sliding_window_ring_pool() {
    constexpr uint64_t kBase   = 0x4000000000ULL;
    constexpr uint64_t kKvBpt  = 512ULL;
    constexpr uint32_t kMaxSeq = 4u;
    constexpr uint32_t kWin    = 8u;

    banz::SlidingWindowRingPool pool;
    // Reject unaligned base VA or zero dims
    REQUIRE(!pool.init(kBase + 64ULL, kMaxSeq, kWin, kKvBpt));
    REQUIRE(!pool.init(kBase, 0u, kWin, kKvBpt));
    REQUIRE(!pool.init(kBase, kMaxSeq, 0u, kKvBpt));
    REQUIRE(!pool.init(kBase, kMaxSeq, kWin, 0ULL));

    REQUIRE(pool.init(kBase, kMaxSeq, kWin, kKvBpt));
    REQUIRE(pool.seq_stride_bytes() == kWin * kKvBpt);
    REQUIRE(pool.total_pool_bytes() == kMaxSeq * kWin * kKvBpt);
    REQUIRE(pool.seq_base_va(2u) == kBase + 2ULL * kWin * kKvBpt);

    // 1. Pre-wrap contiguous single span
    banz::KvRingSpanPair wsp{}, rsp{};
    REQUIRE(pool.append_tokens(0u, 5u, &wsp));
    REQUIRE(wsp.count == 1u && !wsp.wrapped);
    REQUIRE(wsp.spans[0].va == kBase);
    REQUIRE(wsp.spans[0].len_bytes == 5ULL * kKvBpt);

    REQUIRE(pool.read_spans(0u, rsp));
    REQUIRE(rsp.count == 1u && !rsp.wrapped && rsp.total_tokens == 5u);
    REQUIRE(rsp.spans[0].va == kBase);
    REQUIRE(rsp.spans[0].logical_offset == 0ULL);

    // Pre-wrap spec-decode rollback (5 -> 3, zero clobbered tokens)
    uint32_t clobbered = 99u;
    REQUIRE(pool.rollback_to(0u, 3u, &clobbered));
    REQUIRE(clobbered == 0u);
    REQUIRE(pool.state(0u)->logical_len == 3ULL);
    REQUIRE(pool.state(0u)->valid_tokens == 3u);
    REQUIRE(pool.state(0u)->write_slot == 3u);

    // 2. Wrap-around write spanning ring boundary (slot 3 + 7 tokens -> [3..8) + [0..2))
    REQUIRE(pool.append_tokens(0u, 7u, &wsp));
    REQUIRE(wsp.count == 2u && wsp.wrapped && wsp.total_tokens == 7u);
    REQUIRE(wsp.spans[0].start_slot == 3u && wsp.spans[0].token_count == 5u);
    REQUIRE(wsp.spans[0].va == kBase + 3ULL * kKvBpt);
    REQUIRE(wsp.spans[0].len_bytes == 5ULL * kKvBpt);
    REQUIRE(wsp.spans[1].start_slot == 0u && wsp.spans[1].token_count == 2u);
    REQUIRE(wsp.spans[1].va == kBase);
    REQUIRE(wsp.spans[1].len_bytes == 2ULL * kKvBpt);

    // Chronological read spans after logical_len=10 (retains logical [2..10): slots [2..8) + [0..2))
    REQUIRE(pool.read_spans(0u, rsp));
    REQUIRE(rsp.count == 2u && rsp.wrapped && rsp.total_tokens == 8u);
    REQUIRE(rsp.spans[0].start_slot == 2u && rsp.spans[0].token_count == 6u);
    REQUIRE(rsp.spans[0].logical_offset == 2ULL);
    REQUIRE(rsp.spans[1].start_slot == 0u && rsp.spans[1].token_count == 2u);
    REQUIRE(rsp.spans[1].logical_offset == 8ULL);

    // Token VA lookup rejects evicted pos 1 and maps resident pos 9 -> slot 1
    uint64_t tva = 0ULL;
    REQUIRE(!pool.token_va(0u, 1ULL, tva));
    REQUIRE(pool.token_va(0u, 9ULL, tva));
    REQUIRE(tva == kBase + 1ULL * kKvBpt);

    // 3. Wrapped rollback without guard slots NEVER exposes overwritten rejected draft slots!
    REQUIRE(pool.append_tokens(0u, 3u, &wsp)); // logical_len=13, high_water=13, slots 2,3,4 clobbered
    REQUIRE(pool.rollback_to(0u, 10ULL, &clobbered));
    REQUIRE(clobbered == 3u);
    REQUIRE(pool.state(0u)->window_start == 5ULL);
    REQUIRE(pool.state(0u)->valid_tokens == 5u); // only intact tokens [5..10) exposed!
    REQUIRE(!pool.rollback_to(0u, 4ULL));        // evicted past high_water - window_size
    REQUIRE(!pool.rollback_to(0u, 11ULL));       // cannot roll forward

    // 4. Spec-safe ring (`attn_window + max_draft_k` = 8 + 3 = 11) keeps ALL 8 attn tokens intact!
    banz::SlidingWindowRingPool safe_pool;
    const uint32_t safe_w = banz::SlidingWindowRingPool::spec_safe_window_size(8u, 3u);
    REQUIRE(safe_w == 11u);
    REQUIRE(safe_pool.init(kBase, 2u, safe_w, kKvBpt));
    REQUIRE(safe_pool.append_prefill_window(1u, 100ULL, &wsp));
    REQUIRE(safe_pool.commit_to(1u, 100ULL));
    REQUIRE(safe_pool.append_tokens(1u, 3u)); // write K=3 drafts -> logical_len=103
    REQUIRE(safe_pool.rollback_to(1u, 100ULL, &clobbered));
    REQUIRE(safe_pool.state(1u)->valid_tokens == 8u); // Full 8-token attn window [92..100) preserved!
    REQUIRE(safe_pool.read_range_spans(1u, 92ULL, 100ULL, rsp));
    REQUIRE(rsp.total_tokens == 8u);

    pass("SlidingWindowRingPool (1/2-span zero-copy wrap, prefill tail, wrap-safe spec rollback)");
}

void test_token_cyclic_kv_plan() {
    // 1. Static invariants: 128-token grain and cyclic ownership
    REQUIRE(banz::kPrefixGrainTokens == 128u);
    REQUIRE(banz::TokenCyclicKvPlan::is_prefix_reuse_aligned(0ULL));
    REQUIRE(banz::TokenCyclicKvPlan::is_prefix_reuse_aligned(128ULL));
    REQUIRE(banz::TokenCyclicKvPlan::is_prefix_reuse_aligned(131072ULL));
    REQUIRE(!banz::TokenCyclicKvPlan::is_prefix_reuse_aligned(129ULL));
    REQUIRE(banz::TokenCyclicKvPlan::align_down_prefix_grain(255ULL) == 128ULL);
    REQUIRE(banz::TokenCyclicKvPlan::align_up_prefix_grain(129ULL) == 256ULL);

    // owner_rank(token_idx) = (token_idx / 128) % world_size
    for (uint64_t t = 0ULL; t < 1024ULL; ++t) {
        REQUIRE(banz::TokenCyclicKvPlan::owner_rank(t, 4u) == static_cast<uint32_t>((t / 128ULL) % 4ULL));
        REQUIRE(banz::TokenCyclicKvPlan::owner_rank(t, 8u) == static_cast<uint32_t>((t / 128ULL) % 8ULL));
    }

    // 2. Config guards: MUST reject non-128 grain, per-entry STATE pin (W9 thrash), invalid TP
    {
        banz::TokenCyclicKvConfig bad{};
        banz::TokenCyclicKvPlan out{};
        bad.prefix_grain_tokens = 64u;
        REQUIRE(!banz::TokenCyclicKvPlan::build(bad, out));

        bad = banz::TokenCyclicKvConfig{};
        bad.allow_per_entry_state_pin = true;
        REQUIRE(!banz::TokenCyclicKvPlan::build(bad, out));

        bad = banz::TokenCyclicKvConfig{};
        bad.world_size = 3u;
        REQUIRE(!banz::TokenCyclicKvPlan::build(bad, out));
    }

    // 3. GLM-5.3-Flash TP4 on 4x96 GiB Gaudi 2: 1,287 B/tok/card, >= 3.5M-6.5M slots!
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    const auto p_45 = banz::TokenCyclicKvPlan::glm53_flash_tp4(4831838208ULL); // 4.5 GiB/card
    REQUIRE(p_45.valid());
    REQUIRE(p_45.is_tp4_or_tp8_sharded());
    REQUIRE(p_45.no_per_entry_state_pin());
    REQUIRE(p_45.prefix_grain_tokens() == 128u);
    REQUIRE(p_45.total_cluster_hbm_bytes() == 4ULL * 96ULL * kGiB);
    REQUIRE(p_45.bytes_per_layer_per_token() == 468ULL);
    REQUIRE(p_45.cluster_bytes_per_token() == 5148ULL);
    REQUIRE(std::fabs(p_45.bytes_per_token_per_card() - 1287.0) < 1e-9);
    REQUIRE(p_45.total_token_slots() >= 3500000ULL);
    REQUIRE(p_45.total_token_slots() == 3753984ULL);

    const auto p_78 = banz::TokenCyclicKvPlan::glm53_flash_tp4(8375186227ULL); // ~7.8 GiB/card
    REQUIRE(p_78.valid());
    REQUIRE(p_78.total_token_slots() >= 6500000ULL);

    // Cyclic block balance check on 131,072-token (128K) context across TP4: exact 256 blocks/rank
    for (uint32_t r = 0u; r < 4u; ++r) {
        REQUIRE(p_45.count_blocks_owned_by_rank(131072ULL, r) == 256ULL);
    }

    // 4. GLM-5.3-Flash TP8 & Qwen4-35B-A3B TP4 presets
    const auto p_tp8 = banz::TokenCyclicKvPlan::glm53_flash_tp8(4831838208ULL);
    REQUIRE(p_tp8.valid());
    REQUIRE(std::fabs(p_tp8.bytes_per_token_per_card() - 643.5) < 1e-9);
    REQUIRE(p_tp8.total_token_slots() == 2ULL * p_45.total_token_slots());

    const auto p_qw = banz::TokenCyclicKvPlan::qwen4_35b_a3b_tp4(6ULL * kGiB);
    REQUIRE(p_qw.valid());
    REQUIRE(p_qw.bytes_per_layer_per_token() == 576ULL);
    REQUIRE(p_qw.cluster_bytes_per_token() == 5760ULL);
    REQUIRE(std::fabs(p_qw.bytes_per_token_per_card() - 1440.0) < 1e-9);
    REQUIRE(p_qw.total_token_slots() >= 4400000ULL);

    pass("TokenCyclicKvPlan (128-tok grain, no STATE pin thrash, 1287 B/tok/card, 3.75M-6.5M+ slots)");
}

} // namespace

int main() {
    test_mtp_state_abi_layout();
    test_verify_mtp_cpu_all_k_cases();
    test_verify_mtp_eos_and_max_seq_len_clamp();
    test_depth2_mtp_ring_100_step_async();
    test_dual_step_planner_prefill_overlap_splitk_wavefront();
    test_gaudi2_power_and_clock_telemetry();
    test_hybrid_spec_state_bank_glm53_and_qwen4();
    test_mtp_concurrency_policy();
    test_sliding_window_ring_pool();
    test_token_cyclic_kv_plan();

    std::printf("ALL %d ASYNC MTP, HYBRID SPEC & KV RING/CYCLIC TESTS PASSED\n", g_tests_passed);
    return 0;
}
