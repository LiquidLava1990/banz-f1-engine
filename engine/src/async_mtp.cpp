// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Zero-Host-Sync Async MTP, Depth-2 Ring, Dual-Step Chunked
// Prefill + MicroBatch A/B Overlap, Split-K MME, 24-TPC Wavefront Alignment,
// and Gaudi 2 Sysfs Power/Clock Telemetry.

#include "banz/async_mtp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <utility>

namespace banz {

namespace {

inline bool read_sysfs_u64(const std::string& path, uint64_t& out_val) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return false;
    }
    std::string line;
    if (!std::getline(ifs, line)) {
        return false;
    }
    const char* start = line.c_str();
    char* end         = nullptr;
    const unsigned long long parsed = std::strtoull(start, &end, 10);
    if (end == start) {
        return false;
    }
    out_val = static_cast<uint64_t>(parsed);
    return true;
}

inline int32_t clamp_kv_next(int32_t kv_base, int32_t delta, int32_t max_seq_len) noexcept {
    if (kv_base < 0) {
        kv_base = 0;
    }
    if (delta < 0) {
        delta = 0;
    }
    if (max_seq_len > 0) {
        if (kv_base >= max_seq_len) {
            return max_seq_len;
        }
        if (delta > max_seq_len - kv_base) {
            return max_seq_len;
        }
        return kv_base + delta;
    }
    if (delta > std::numeric_limits<int32_t>::max() - kv_base) {
        return std::numeric_limits<int32_t>::max();
    }
    return kv_base + delta;
}

inline uint32_t floor_ridge_cap(uint32_t max_ridge_tokens) noexcept {
    uint32_t cap = kGaudi2MmeRidgeSweetSpots.front();
    for (uint32_t spot : kGaudi2MmeRidgeSweetSpots) {
        if (spot <= max_ridge_tokens) {
            cap = spot;
        }
    }
    return cap;
}

} // namespace

// ============================================================================
// CPU Reference Verifier (Bit-Exact with mtp_verify_advance_bf16.c)
// ============================================================================

bool verify_mtp_step_cpu(const MtpVerifyCpuParams& params,
                         MtpState& state_io,
                         uint16_t* selected_hidden_out,
                         int32_t*  next_step_input_token_out) noexcept {
    if (params.target_argmax_ids == nullptr || params.draft_token_ids == nullptr) {
        return false;
    }

    int32_t k = params.num_draft_k;
    if (k < kMtpMinDraftK) {
        k = kMtpMinDraftK;
    } else if (k > kMtpMaxDraftK) {
        k = kMtpMaxDraftK;
    }

    int32_t accepted_count = 0;
    int32_t bonus_token_id = 0;
    int32_t eos_hit        = 0;
    bool    matched_all    = true;

    for (int32_t i = 0; i < k; ++i) {
        const int32_t t_tok  = params.target_argmax_ids[i];
        const int32_t d_tok  = params.draft_token_ids[i];
        const bool    is_eos = (params.eos_token_id >= 0 && t_tok == params.eos_token_id) ||
                               (params.eos_token_id_2 >= 0 && t_tok == params.eos_token_id_2);

        if (t_tok != d_tok) {
            accepted_count = i + 1;
            bonus_token_id = t_tok;
            eos_hit        = is_eos ? 1 : 0;
            matched_all    = false;
            break;
        }

        if (is_eos) {
            accepted_count = i + 1;
            bonus_token_id = t_tok;
            eos_hit        = 1;
            matched_all    = false;
            break;
        }
    }

    if (matched_all) {
        const int32_t b_tok = params.target_argmax_ids[k];
        accepted_count      = k + 1;
        bonus_token_id      = b_tok;
        if ((params.eos_token_id >= 0 && b_tok == params.eos_token_id) ||
            (params.eos_token_id_2 >= 0 && b_tok == params.eos_token_id_2)) {
            eos_hit = 1;
        }
    }

    const int32_t last_accepted_idx = accepted_count - 1;

    int32_t kv_base = std::max(state_io.kv_write_pos_prev, state_io.kv_write_pos_next);
    if (kv_base < 0) {
        kv_base = 0;
    }
    const int32_t kv_next = clamp_kv_next(kv_base, accepted_count, params.max_seq_len);

    state_io.accepted_count    = accepted_count;
    state_io.bonus_token_id    = bonus_token_id;
    state_io.last_accepted_idx = last_accepted_idx;
    state_io.kv_write_pos_prev = kv_base;
    state_io.kv_write_pos_next = kv_next;
    state_io.eos_hit_flag      = eos_hit;
    state_io.step_seq_id       = state_io.step_seq_id + 1;
    state_io.num_draft_k       = k;

    const int32_t n_write = std::min(accepted_count, 16);
    for (int32_t i = 0; i < 16; ++i) {
        state_io.accepted_tokens[i] = (i < n_write) ? params.target_argmax_ids[i] : -1;
    }
    for (int32_t r = 0; r < 8; ++r) {
        state_io.reserved[r] = 0;
    }

    if (next_step_input_token_out != nullptr) {
        *next_step_input_token_out = bonus_token_id;
    }

    if (params.hidden_dim > 0 && params.hidden_states_bf16 != nullptr &&
        selected_hidden_out != nullptr) {
        const size_t row_elems = static_cast<size_t>(params.hidden_dim);
        const uint16_t* src_row =
            params.hidden_states_bf16 + static_cast<size_t>(last_accepted_idx) * row_elems;
        std::memcpy(selected_hidden_out, src_row, row_elems * sizeof(uint16_t));
    }

    return true;
}

size_t extract_accepted_tokens(const MtpState& state, std::vector<int32_t>& out_tokens) {
    if (state.accepted_count <= 0) {
        return 0u;
    }
    const int32_t clamped_count = std::min(state.accepted_count, kMtpMaxDraftK + 1);
    const int32_t direct_count  = std::min(clamped_count, 16);
    for (int32_t i = 0; i < direct_count; ++i) {
        out_tokens.push_back(state.accepted_tokens[i]);
    }
    if (clamped_count == 17) {
        // K=16 full accept: 16 draft tokens in accepted_tokens[0..15] + bonus token in word[1].
        out_tokens.push_back(state.bonus_token_id);
    }
    return static_cast<size_t>(clamped_count);
}

// ============================================================================
// Depth2MtpRing
// ============================================================================

Depth2MtpRing::Depth2MtpRing() noexcept {
    reset(0, 0);
}

bool Depth2MtpRing::init(uint64_t hbm_slot0_va,
                         uint64_t hbm_slot1_va,
                         int32_t  initial_kv_pos,
                         int32_t  max_seq_len) noexcept {
    if ((hbm_slot0_va & (kMtpStateBytes - 1u)) != 0ULL ||
        (hbm_slot1_va & (kMtpStateBytes - 1u)) != 0ULL ||
        hbm_slot0_va == hbm_slot1_va) {
        return false;
    }

    current_kv_pos_        = std::max<int32_t>(initial_kv_pos, 0);
    max_seq_len_           = std::max<int32_t>(max_seq_len, 0);
    if (max_seq_len_ > 0 && current_kv_pos_ > max_seq_len_) {
        current_kv_pos_ = max_seq_len_;
    }

    total_accepted_tokens_ = 0ULL;
    completed_steps_       = 0ULL;
    next_drain_step_       = 0ULL;
    in_flight_count_       = 0u;
    eos_reached_           = false;
    diverged_              = false;

    for (uint32_t s = 0; s < kMtpRingDepth; ++s) {
        slots_[s] = MtpRingSlot{};
        slots_[s].hbm_va = (s == 0u) ? hbm_slot0_va : hbm_slot1_va;
        slots_[s].host_mirror.kv_write_pos_prev = current_kv_pos_;
        slots_[s].host_mirror.kv_write_pos_next = current_kv_pos_;
        for (int32_t i = 0; i < 16; ++i) {
            slots_[s].host_mirror.accepted_tokens[i] = -1;
        }
    }
    return true;
}

void Depth2MtpRing::reset(int32_t initial_kv_pos, int32_t max_seq_len) noexcept {
    (void)init(0x1000000000ULL, 0x1000000080ULL, initial_kv_pos, max_seq_len);
}

bool Depth2MtpRing::can_enqueue(uint64_t step_id) const noexcept {
    const uint32_t s = slot_for_step(step_id);
    return !slots_[s].in_flight && !slots_[s].completed;
}

bool Depth2MtpRing::enqueue_step(uint64_t  step_id,
                                 int32_t   num_draft_k,
                                 uint32_t* out_slot) noexcept {
    const uint32_t s = slot_for_step(step_id);
    if (!can_enqueue(step_id)) {
        return false;
    }

    int32_t clamped_k = num_draft_k;
    if (clamped_k < kMtpMinDraftK) {
        clamped_k = kMtpMinDraftK;
    } else if (clamped_k > kMtpMaxDraftK) {
        clamped_k = kMtpMaxDraftK;
    }

    slots_[s].queued_step_id = step_id;
    slots_[s].num_draft_k    = clamped_k;
    slots_[s].in_flight      = true;
    slots_[s].completed      = false;
    ++in_flight_count_;

    if (out_slot != nullptr) {
        *out_slot = s;
    }
    return true;
}

bool Depth2MtpRing::complete_slot(uint32_t slot_idx, const MtpState& device_state) noexcept {
    const uint32_t s = slot_idx & 1u;
    if (!slots_[s].in_flight) {
        return false;
    }

    // Opus A P1-9 (stale D2H guard): `mtp_verify_advance_bf16.c` increments `step_seq_id`
    // by 1 on-device starting from 0, so queued `step_id` N must report `step_seq_id == N + 1`.
    const int32_t expected_seq_id =
        static_cast<int32_t>(static_cast<uint32_t>(slots_[s].queued_step_id + 1ULL));
    if (device_state.step_seq_id != expected_seq_id) {
        diverged_ = true;
        return false;
    }

    // Fail closed on corrupt/out-of-range accepted_count instead of silently clamping.
    if (device_state.accepted_count < 1 ||
        device_state.accepted_count > slots_[s].num_draft_k + 1) {
        diverged_ = true;
        return false;
    }

    // Verify self-consistent device KV advance against `max_seq_len_`.
    if (device_state.kv_write_pos_prev < 0 ||
        (max_seq_len_ > 0 && device_state.kv_write_pos_prev > max_seq_len_)) {
        diverged_ = true;
        return false;
    }
    const int32_t self_expected_next =
        clamp_kv_next(device_state.kv_write_pos_prev, device_state.accepted_count, max_seq_len_);
    if (device_state.kv_write_pos_next != self_expected_next) {
        diverged_ = true;
        return false;
    }

    // Fail closed on host/device KV cursor divergence (never silently resolve with std::max).
    if (slots_[s].queued_step_id == next_drain_step_) {
        if (device_state.kv_write_pos_prev != current_kv_pos_) {
            diverged_ = true;
            return false;
        }
    } else if (slots_[s].queued_step_id > next_drain_step_) {
        const uint32_t prev_s = slot_for_step(slots_[s].queued_step_id - 1ULL);
        if (slots_[prev_s].completed &&
            slots_[prev_s].queued_step_id == slots_[s].queued_step_id - 1ULL) {
            if (device_state.kv_write_pos_prev != slots_[prev_s].host_mirror.kv_write_pos_next) {
                diverged_ = true;
                return false;
            }
        } else if (device_state.kv_write_pos_prev < current_kv_pos_) {
            diverged_ = true;
            return false;
        }
    } else {
        diverged_ = true;
        return false;
    }

    slots_[s].host_mirror = device_state;
    slots_[s].in_flight   = false;
    slots_[s].completed   = true;
    if (in_flight_count_ > 0u) {
        --in_flight_count_;
    }
    return true;
}

bool Depth2MtpRing::has_drainable_step() const noexcept {
    const uint32_t s = slot_for_step(next_drain_step_);
    return slots_[s].completed && slots_[s].queued_step_id == next_drain_step_;
}

bool Depth2MtpRing::drain_next_completed(std::vector<int32_t>& out_tokens,
                                         MtpState*             out_state,
                                         uint64_t*             out_step_id) {
    if (!has_drainable_step()) {
        return false;
    }

    const uint32_t  s  = slot_for_step(next_drain_step_);
    const MtpState& st = slots_[s].host_mirror;

    // Strict fail-closed host/device KV position parity check at in-order drain time
    // (covers steps that completed out-of-order while the preceding step was still in flight).
    const int32_t expected_next_pos =
        clamp_kv_next(current_kv_pos_, st.accepted_count, max_seq_len_);
    if (st.kv_write_pos_prev != current_kv_pos_ ||
        st.kv_write_pos_next != expected_next_pos) {
        diverged_ = true;
        return false;
    }

    const size_t emitted = extract_accepted_tokens(st, out_tokens);
    total_accepted_tokens_ += static_cast<uint64_t>(emitted);
    ++completed_steps_;

    current_kv_pos_ = expected_next_pos;

    if (st.eos_hit_flag != 0) {
        eos_reached_ = true;
    }

    if (out_state != nullptr) {
        *out_state = st;
    }
    if (out_step_id != nullptr) {
        *out_step_id = next_drain_step_;
    }

    slots_[s].completed = false;
    ++next_drain_step_;
    return true;
}

double Depth2MtpRing::mean_accepted_tokens() const noexcept {
    if (completed_steps_ == 0ULL) {
        return 0.0;
    }
    return static_cast<double>(total_accepted_tokens_) / static_cast<double>(completed_steps_);
}

// ============================================================================
// DualStepPlanner
// ============================================================================

uint32_t DualStepPlanner::snap_to_ridge_sweet_spot(uint32_t tokens) noexcept {
    for (uint32_t spot : kGaudi2MmeRidgeSweetSpots) {
        if (tokens <= spot) {
            return spot;
        }
    }
    return kGaudi2MmeRidgeSweetSpots.back();
}

SplitKMmePlan DualStepPlanner::plan_split_k_mme(uint32_t m, uint32_t k, uint32_t n) noexcept {
    SplitKMmePlan plan{};
    plan.m = m;
    plan.k = k;
    plan.n = n;

    uint32_t split_k = 1u;
    if (m >= 1u && m <= 16u && k >= 4096u) {
        if (k >= 8192u && (k % 512u == 0u)) {
            split_k = 4u;
        } else if (k % 256u == 0u) {
            split_k = 2u;
        }
    }

    plan.split_k       = split_k;
    plan.k_per_slice   = (split_k > 0u) ? (k / split_k) : 0u;
    plan.rmw_bf16_add  = (split_k > 1u);
    plan.mme_user_data = plan.rmw_bf16_add ? kMmeSplitKRmwBf16AddUserData : 0u;
    return plan;
}

uint32_t DualStepPlanner::align_tpc_grid_24(uint32_t work_units) noexcept {
    if (work_units == 0u) {
        return 0u;
    }
    if (work_units <= kGaudi2TpcCount) {
        return work_units;
    }

    const uint32_t waves = work_units / kGaudi2TpcCount;
    const uint32_t rem   = work_units % kGaudi2TpcCount;
    if (rem == 0u) {
        return work_units;
    }
    // Fold small tail waves (<= 12 workgroups, i.e., >= 50% idle TPCs, including the
    // classic 25-workgroup tail wave cliff) into the existing full 24-TPC waves.
    if (rem <= (kGaudi2TpcCount / 2u)) {
        return waves * kGaudi2TpcCount;
    }
    // Pad larger tails to the next exact multiple of 24 TPCs.
    return (waves + 1u) * kGaudi2TpcCount;
}

TpcWavefrontGrid DualStepPlanner::plan_tpc_wavefront_24(uint32_t work_units) noexcept {
    TpcWavefrontGrid wf{};
    wf.work_units = work_units;
    wf.grid_size  = align_tpc_grid_24(work_units);
    if (wf.grid_size == 0u) {
        return wf;
    }
    wf.items_per_wg = (work_units + wf.grid_size - 1u) / wf.grid_size;
    wf.waves        = (wf.grid_size + kGaudi2TpcCount - 1u) / kGaudi2TpcCount;
    wf.folded_tail  = (wf.grid_size < work_units);
    return wf;
}

DualStepPlan DualStepPlanner::plan_single_step(uint32_t step_index,
                                               uint32_t decode_tokens,
                                               uint32_t remaining_prefill_tokens,
                                               uint32_t max_ridge_tokens,
                                               uint32_t gemm_k,
                                               uint32_t gemm_n) noexcept {
    DualStepPlan plan{};
    plan.step_index    = step_index;
    plan.decode_tokens = decode_tokens;

    const uint32_t cap_ridge = floor_ridge_cap(max_ridge_tokens);

    if (remaining_prefill_tokens == 0u) {
        plan.prefill_chunk       = 0u;
        plan.total_active_tokens = decode_tokens;
        plan.ridge_target_tokens = snap_to_ridge_sweet_spot(decode_tokens);
    } else if (decode_tokens >= cap_ridge) {
        // Ensure forward progress even if decode_tokens already fills cap_ridge.
        const uint32_t expanded_ridge = snap_to_ridge_sweet_spot(decode_tokens + 1u);
        const uint32_t budget         = (expanded_ridge > decode_tokens)
                                            ? (expanded_ridge - decode_tokens)
                                            : 256u;
        plan.prefill_chunk       = std::min(remaining_prefill_tokens, budget);
        plan.total_active_tokens = decode_tokens + plan.prefill_chunk;
        plan.ridge_target_tokens = snap_to_ridge_sweet_spot(plan.total_active_tokens);
    } else {
        // Pick largest Gaudi 2 MME-ridge sweet spot <= cap_ridge that can be filled completely.
        uint32_t chosen_ridge = 0u;
        for (uint32_t spot : kGaudi2MmeRidgeSweetSpots) {
            if (spot <= cap_ridge && spot > decode_tokens &&
                (decode_tokens + remaining_prefill_tokens) >= spot) {
                chosen_ridge = spot;
            }
        }

        if (chosen_ridge != 0u) {
            plan.prefill_chunk       = chosen_ridge - decode_tokens;
            plan.total_active_tokens = chosen_ridge;
            plan.ridge_target_tokens = chosen_ridge;
        } else {
            // Final tail chunk smaller than the smallest fillable ridge sweet spot.
            plan.prefill_chunk       = remaining_prefill_tokens;
            plan.total_active_tokens = decode_tokens + remaining_prefill_tokens;
            plan.ridge_target_tokens = snap_to_ridge_sweet_spot(plan.total_active_tokens);
        }
    }

    plan.is_exact_ridge_aligned = (plan.total_active_tokens == plan.ridge_target_tokens);

    // Dual-Step MicroBatch A/B overlap assignment:
    // Stream A executes MME while Stream B concurrently executes TPC / EDMA / NIC.
    if (plan.total_active_tokens >= 2u) {
        uint32_t half_a = (plan.total_active_tokens + 1u) / 2u;
        if (plan.total_active_tokens >= 64u) {
            half_a = (half_a / 16u) * 16u;
            if (half_a < 16u) {
                half_a = 16u;
            }
            if (half_a >= plan.total_active_tokens) {
                half_a = plan.total_active_tokens / 2u;
            }
        }
        plan.microbatch_a_tokens       = half_a;
        plan.microbatch_b_tokens       = plan.total_active_tokens - half_a;
        plan.dual_step_overlap_enabled = true;
        plan.stream_a_phase0           = StreamEnginePhase::kMme;
        plan.stream_b_phase0           = StreamEnginePhase::kTpcEdmaNic;
        plan.stream_a_phase1           = StreamEnginePhase::kTpcEdmaNic;
        plan.stream_b_phase1           = StreamEnginePhase::kMme;
    } else {
        plan.microbatch_a_tokens       = plan.total_active_tokens;
        plan.microbatch_b_tokens       = 0u;
        plan.dual_step_overlap_enabled = false;
    }

    plan.split_k_mme = plan_split_k_mme(plan.total_active_tokens, gemm_k, gemm_n);
    return plan;
}

std::vector<DualStepPlan> DualStepPlanner::plan_chunked_prefill_schedule(
    uint32_t decode_tokens,
    uint32_t total_prefill_tokens,
    uint32_t max_ridge_tokens,
    uint32_t gemm_k,
    uint32_t gemm_n) {
    std::vector<DualStepPlan> schedule;
    if (total_prefill_tokens == 0u) {
        schedule.push_back(plan_single_step(0u, decode_tokens, 0u, max_ridge_tokens, gemm_k, gemm_n));
        return schedule;
    }

    uint32_t remaining  = total_prefill_tokens;
    uint32_t step_index = 0u;
    while (remaining > 0u) {
        DualStepPlan step = plan_single_step(
            step_index, decode_tokens, remaining, max_ridge_tokens, gemm_k, gemm_n);
        if (step.prefill_chunk == 0u) {
            break;
        }
        remaining -= step.prefill_chunk;
        schedule.push_back(step);
        ++step_index;
    }
    return schedule;
}

// ============================================================================
// Gaudi 2 Sysfs Power & Clock Ceiling Check
// ============================================================================

CardPowerReport check_gaudi2_power_and_clocks_from_root(uint32_t accel_idx,
                                                        const std::string& sysfs_root) {
    CardPowerReport report{};
    report.accel_idx = accel_idx;

    const std::string dev_dir = sysfs_root + "/accel" + std::to_string(accel_idx) + "/device";
    const bool ok_cap     = read_sysfs_u64(dev_dir + "/power1_cap", report.power_cap_uw);
    const bool ok_cap_max = read_sysfs_u64(dev_dir + "/power1_cap_max", report.power_cap_max_uw);
    const bool ok_clk_max = read_sysfs_u64(dev_dir + "/clk_max_freq", report.clk_max_freq_mhz);
    const bool ok_clk_cur = read_sysfs_u64(dev_dir + "/clk_cur_freq", report.clk_cur_freq_mhz);

    if (!ok_cap && !ok_cap_max && !ok_clk_max && !ok_clk_cur) {
        report.sysfs_available = false;
        report.healthy         = false;
        return report;
    }

    report.sysfs_available = true;

    const uint64_t expected_tdp = (ok_cap_max && report.power_cap_max_uw >= kGaudi2TdpMicroWatts)
                                      ? report.power_cap_max_uw
                                      : kGaudi2TdpMicroWatts;
    report.below_tdp_ceiling = (!ok_cap) || (report.power_cap_uw < expected_tdp);

    report.thermally_throttled =
        (ok_clk_max && ok_clk_cur && report.clk_max_freq_mhz > 0ULL &&
         report.clk_cur_freq_mhz < report.clk_max_freq_mhz);

    report.healthy = !report.below_tdp_ceiling && !report.thermally_throttled;
    return report;
}

CardPowerReport check_gaudi2_power_and_clocks(uint32_t accel_idx) {
#if defined(__linux__)
    return check_gaudi2_power_and_clocks_from_root(accel_idx, "/sys/class/accel");
#else
    CardPowerReport report{};
    report.accel_idx       = accel_idx;
    report.sysfs_available = false;
    report.healthy         = false;
    return report;
#endif
}

// ============================================================================
// HybridSpecStateBank
// ============================================================================

namespace {

inline bool mul_u64_safe(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool add_u64_safe(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool ranges_overlap_u64(uint64_t a_start,
                               uint64_t a_len,
                               uint64_t b_start,
                               uint64_t b_len) noexcept {
    const uint64_t a_end = a_start + a_len;
    const uint64_t b_end = b_start + b_len;
    return (a_start < b_end) && (b_start < a_end);
}

inline uint64_t align_up_128_u64(uint64_t v) noexcept {
    const uint64_t mask = kHybridStateAlignBytes - 1ULL;
    if (v > std::numeric_limits<uint64_t>::max() - mask) {
        return 0ULL;
    }
    return (v + mask) & ~mask;
}

} // namespace

bool HybridSpecStateBank::init(uint32_t max_seqs,
                               uint32_t max_draft_k,
                               uint64_t recurrent_base_va,
                               uint64_t recurrent_slot_bytes,
                               uint64_t conv_base_va,
                               uint64_t conv_slot_bytes) noexcept {
    valid_ = false;
    seqs_.clear();

    if (max_seqs == 0u || max_draft_k > static_cast<uint32_t>(kMtpMaxDraftK)) {
        return false;
    }
    if (recurrent_slot_bytes == 0ULL || conv_slot_bytes == 0ULL) {
        return false;
    }
    if ((recurrent_base_va & (kHybridStateAlignBytes - 1ULL)) != 0ULL ||
        (conv_base_va & (kHybridStateAlignBytes - 1ULL)) != 0ULL) {
        return false;
    }

    const uint32_t slots_per_seq = 1u + max_draft_k;
    uint64_t total_slots_64      = 0ULL;
    if (!mul_u64_safe(static_cast<uint64_t>(max_seqs),
                      static_cast<uint64_t>(slots_per_seq),
                      total_slots_64) ||
        total_slots_64 > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    uint64_t total_rec  = 0ULL;
    uint64_t total_conv = 0ULL;
    uint64_t rec_end    = 0ULL;
    uint64_t conv_end   = 0ULL;
    if (!mul_u64_safe(total_slots_64, recurrent_slot_bytes, total_rec) ||
        !mul_u64_safe(total_slots_64, conv_slot_bytes, total_conv) ||
        !add_u64_safe(recurrent_base_va, total_rec, rec_end) ||
        !add_u64_safe(conv_base_va, total_conv, conv_end)) {
        return false;
    }
    if (ranges_overlap_u64(recurrent_base_va, total_rec, conv_base_va, total_conv)) {
        return false;
    }

    try {
        seqs_.assign(static_cast<size_t>(max_seqs), SeqEntry{});
    } catch (const std::exception&) {
        return false;
    }

    max_seqs_              = max_seqs;
    max_draft_k_           = max_draft_k;
    slots_per_seq_         = slots_per_seq;
    recurrent_base_va_     = recurrent_base_va;
    recurrent_slot_bytes_  = recurrent_slot_bytes;
    total_recurrent_bytes_ = total_rec;
    conv_base_va_          = conv_base_va;
    conv_slot_bytes_       = conv_slot_bytes;
    total_conv_bytes_      = total_conv;
    total_commits_         = 0ULL;
    total_pointer_swaps_   = 0ULL;
    valid_                 = true;
    return true;
}

bool HybridSpecStateBank::init_synthetic(uint32_t max_seqs,
                                         uint32_t max_draft_k,
                                         uint64_t recurrent_slot_bytes,
                                         uint64_t conv_slot_bytes) noexcept {
    if (max_seqs == 0u || max_draft_k > static_cast<uint32_t>(kMtpMaxDraftK) ||
        recurrent_slot_bytes == 0ULL || conv_slot_bytes == 0ULL) {
        return false;
    }
    const uint64_t total_slots_64 =
        static_cast<uint64_t>(max_seqs) * static_cast<uint64_t>(1u + max_draft_k);
    uint64_t total_rec = 0ULL;
    if (!mul_u64_safe(total_slots_64, recurrent_slot_bytes, total_rec)) {
        return false;
    }
    constexpr uint64_t kSynthRecBase = 0x2000000000ULL;
    const uint64_t rec_span_aligned  = align_up_128_u64(total_rec);
    if (rec_span_aligned == 0ULL) {
        return false;
    }
    uint64_t conv_base = 0ULL;
    if (!add_u64_safe(kSynthRecBase, rec_span_aligned, conv_base) ||
        !add_u64_safe(conv_base, 0x1000ULL, conv_base)) {
        return false;
    }
    return init(
        max_seqs, max_draft_k, kSynthRecBase, recurrent_slot_bytes, conv_base, conv_slot_bytes);
}

bool HybridSpecStateBank::reset_seq(uint32_t seq) noexcept {
    if (!valid_ || seq >= max_seqs_) {
        return false;
    }
    seqs_[seq] = SeqEntry{};
    return true;
}

void HybridSpecStateBank::reset_all() noexcept {
    for (auto& s : seqs_) {
        s = SeqEntry{};
    }
    total_commits_       = 0ULL;
    total_pointer_swaps_ = 0ULL;
}

bool HybridSpecStateBank::begin_verify_step(uint32_t              seq,
                                            uint32_t              draft_k,
                                            HybridVerifySlotPlan& out_plan) noexcept {
    out_plan = HybridVerifySlotPlan{};
    if (!valid_ || seq >= max_seqs_ || draft_k > max_draft_k_) {
        return false;
    }
    SeqEntry& st = seqs_[seq];
    if (st.verify_pending) {
        return false;
    }

    const uint32_t seq_base_slot = seq * slots_per_seq_;
    const uint32_t in_global     = seq_base_slot + st.canonical_local;

    out_plan.seq_id               = seq;
    out_plan.draft_k              = draft_k;
    out_plan.num_slots            = 1u + draft_k;
    out_plan.input_canonical_slot = in_global;
    out_plan.input_recurrent_va   = recurrent_slot_va(in_global);
    out_plan.input_conv_va        = conv_slot_va(in_global);

    // Assign `1 + draft_k` strictly distinct local slots in cyclic ring order starting
    // from `canonical_local`. Position 0 advances the already-accepted input/bonus token;
    // positions 1..draft_k hold speculative draft states without touching any earlier slot.
    for (uint32_t p = 0u; p <= draft_k; ++p) {
        const uint32_t local_slot = (st.canonical_local + p) % slots_per_seq_;
        const uint32_t gslot      = seq_base_slot + local_slot;
        st.draft_locals[p]        = local_slot;
        out_plan.draft_slots[p]   = gslot;
        out_plan.recurrent_vas[p] = recurrent_slot_va(gslot);
        out_plan.conv_vas[p]      = conv_slot_va(gslot);
    }

    st.active_draft_k = draft_k;
    st.verify_pending = true;
    out_plan.valid    = true;
    return true;
}

bool HybridSpecStateBank::commit_accepted(uint32_t  seq,
                                          int32_t   accepted_count,
                                          uint32_t* out_new_canonical_slot) noexcept {
    if (!valid_ || seq >= max_seqs_) {
        return false;
    }
    SeqEntry& st = seqs_[seq];
    if (!st.verify_pending) {
        return false;
    }
    if (accepted_count < 1 ||
        static_cast<uint32_t>(accepted_count) > st.active_draft_k + 1u) {
        // Guard against unpropagated/zero or overflow accepted counts without mutating state.
        return false;
    }

    const uint32_t winner_pos = static_cast<uint32_t>(accepted_count - 1);
    const uint32_t new_local  = st.draft_locals[winner_pos];
    if (new_local != st.canonical_local) {
        ++total_pointer_swaps_;
    }
    st.canonical_local = new_local;
    st.active_draft_k  = 0u;
    st.verify_pending  = false;
    ++st.commit_count;
    ++total_commits_;

    if (out_new_canonical_slot != nullptr) {
        *out_new_canonical_slot = seq * slots_per_seq_ + new_local;
    }
    return true;
}

bool HybridSpecStateBank::commit_from_mtp_state(uint32_t        seq,
                                                const MtpState& state,
                                                uint32_t*       out_new_canonical_slot) noexcept {
    return commit_accepted(seq, state.accepted_count, out_new_canonical_slot);
}

bool HybridSpecStateBank::abort_verify_step(uint32_t seq) noexcept {
    if (!valid_ || seq >= max_seqs_ || !seqs_[seq].verify_pending) {
        return false;
    }
    seqs_[seq].verify_pending = false;
    seqs_[seq].active_draft_k = 0u;
    return true;
}

uint32_t HybridSpecStateBank::canonical_slot(uint32_t seq) const noexcept {
    if (!valid_ || seq >= max_seqs_) {
        return 0u;
    }
    return seq * slots_per_seq_ + seqs_[seq].canonical_local;
}

uint64_t HybridSpecStateBank::recurrent_slot_va(uint32_t global_slot) const noexcept {
    if (!valid_ || global_slot >= total_slots()) {
        return 0ULL;
    }
    return recurrent_base_va_ + static_cast<uint64_t>(global_slot) * recurrent_slot_bytes_;
}

uint64_t HybridSpecStateBank::conv_slot_va(uint32_t global_slot) const noexcept {
    if (!valid_ || global_slot >= total_slots()) {
        return 0ULL;
    }
    return conv_base_va_ + static_cast<uint64_t>(global_slot) * conv_slot_bytes_;
}

uint64_t HybridSpecStateBank::canonical_recurrent_va(uint32_t seq) const noexcept {
    if (!valid_ || seq >= max_seqs_) {
        return 0ULL;
    }
    return recurrent_slot_va(canonical_slot(seq));
}

uint64_t HybridSpecStateBank::canonical_conv_va(uint32_t seq) const noexcept {
    if (!valid_ || seq >= max_seqs_) {
        return 0ULL;
    }
    return conv_slot_va(canonical_slot(seq));
}

bool HybridSpecStateBank::has_pending_verify(uint32_t seq) const noexcept {
    if (!valid_ || seq >= max_seqs_) {
        return false;
    }
    return seqs_[seq].verify_pending;
}

uint64_t HybridSpecStateBank::glm53_flash_recurrent_slot_bytes(uint32_t tp_world_size) noexcept {
    // 34 KDA layers, 64 total heads, 128x128 FP32 state per head (`models/glm53_flash.json`).
    if (tp_world_size == 0u || (64u % tp_world_size) != 0u) {
        return 0ULL;
    }
    const uint64_t local_heads = 64ULL / static_cast<uint64_t>(tp_world_size);
    return 34ULL * local_heads * 128ULL * 128ULL * sizeof(float);
}

uint64_t HybridSpecStateBank::glm53_flash_conv_slot_bytes(uint32_t tp_world_size) noexcept {
    // 34 KDA layers, k=4 depthwise conv1d rolling state [local_heads * 128, 3] BF16.
    if (tp_world_size == 0u || (64u % tp_world_size) != 0u) {
        return 0ULL;
    }
    const uint64_t local_heads = 64ULL / static_cast<uint64_t>(tp_world_size);
    return 34ULL * local_heads * 128ULL * 3ULL * sizeof(uint16_t);
}

uint64_t HybridSpecStateBank::qwen4_35b_a3b_recurrent_slot_bytes(uint32_t tp_world_size) noexcept {
    // 30 GDN layers, 32 total heads, 128x128 FP32 state per head (`models/qwen4_35b_a3b.json`).
    if (tp_world_size == 0u || (32u % tp_world_size) != 0u) {
        return 0ULL;
    }
    const uint64_t local_heads = 32ULL / static_cast<uint64_t>(tp_world_size);
    return 30ULL * local_heads * 128ULL * 128ULL * sizeof(float);
}

uint64_t HybridSpecStateBank::qwen4_35b_a3b_conv_slot_bytes(uint32_t tp_world_size) noexcept {
    // 30 GDN layers, k=4 depthwise conv1d rolling state [local_heads * 128, 3] BF16.
    if (tp_world_size == 0u || (32u % tp_world_size) != 0u) {
        return 0ULL;
    }
    const uint64_t local_heads = 32ULL / static_cast<uint64_t>(tp_world_size);
    return 30ULL * local_heads * 128ULL * 3ULL * sizeof(uint16_t);
}

// ============================================================================
// MtpConcurrencyPolicy
// ============================================================================

MtpConcurrencyPolicy::MtpConcurrencyPolicy(std::string                      model_name,
                                           std::vector<MtpBatchCutoffEntry> table,
                                           float                            min_global_accept_rate,
                                           uint32_t                         hard_disable_batch)
    : model_name_(std::move(model_name)),
      table_(std::move(table)),
      min_global_accept_rate_(min_global_accept_rate),
      hard_disable_batch_(hard_disable_batch) {
    std::sort(table_.begin(),
              table_.end(),
              [](const MtpBatchCutoffEntry& a, const MtpBatchCutoffEntry& b) {
                  return a.max_active_batch < b.max_active_batch;
              });
}

uint32_t MtpConcurrencyPolicy::recommended_draft_k(uint32_t active_batch,
                                                   float    mean_accept_rate) const noexcept {
    if (active_batch == 0u || active_batch >= hard_disable_batch_ || table_.empty()) {
        return 0u;
    }
    if (std::isnan(mean_accept_rate) || mean_accept_rate < min_global_accept_rate_) {
        return 0u;
    }

    const float clamped_accept = std::clamp(mean_accept_rate, 0.0f, 1.0f);

    uint32_t batch_cap_k = 0u;
    bool     found_band  = false;
    for (const auto& entry : table_) {
        if (active_batch <= entry.max_active_batch) {
            batch_cap_k = entry.max_draft_k;
            found_band  = true;
            break;
        }
    }
    if (!found_band || batch_cap_k == 0u) {
        return 0u;
    }

    uint32_t best_k = 0u;
    for (const auto& entry : table_) {
        if (entry.max_draft_k > 0u &&
            entry.max_draft_k <= batch_cap_k &&
            clamped_accept >= entry.min_accept_rate &&
            entry.max_draft_k > best_k) {
            best_k = entry.max_draft_k;
        }
    }
    return best_k;
}

MtpConcurrencyPolicy MtpConcurrencyPolicy::glm53_flash() {
    // Calibrated cutoff for 45L hybrid KDA/MLA-DSA MoE on Gaudi 2 TP4/TP8:
    // Smooth step-down K=3 -> 2 -> 1 -> 0 as verify approaches compute ridge at batch 32.
    return MtpConcurrencyPolicy(
        "glm53_flash",
        {
            {4u,  3u, 0.65f},
            {12u, 2u, 0.45f},
            {31u, 1u, 0.25f},
        },
        kDefaultMinAcceptRate,
        kDefaultHardDisableBatch);
}

MtpConcurrencyPolicy MtpConcurrencyPolicy::qwen4_35b_a3b() {
    // Calibrated cutoff for 40L hybrid GDN/SparseGQA 35B-A3B MoE:
    // Lighter active FFN sustains K=3 up to batch 8, K=2 up to 16, K=1 up to 31, K=0 at >=32.
    return MtpConcurrencyPolicy(
        "qwen4_35b_a3b",
        {
            {8u,  3u, 0.60f},
            {16u, 2u, 0.42f},
            {31u, 1u, 0.25f},
        },
        kDefaultMinAcceptRate,
        kDefaultHardDisableBatch);
}

} // namespace banz
