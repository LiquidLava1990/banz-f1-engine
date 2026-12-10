// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Per-Slot EMA Dynamic Speculative Depth Controller (K = 2..7)
// (`tools/banz_perslot_spec_ctrl.hpp`).
//
// Strictly clean-room Apache-2.0 C++20 header (Item #24).
// Key invariants:
//   1. Per-slot EMA tracker of accepted draft tokens (`alpha = 0.25`, warmup = 3 steps).
//   2. Adapts EVERY active slot's speculative draft depth `k` independently in
//      `[min_k = 2, max_k = 7]`:
//        - Code / repetitive / structured slots stay at `K = 7`
//        - Noisy / high-entropy thinking slots shrink to `K = 2..3`, saving 30-50%
//          wasted target verify FLOPs
//   3. NEVER globally disables drafting under high batch (`B > 12`, e.g. B=16..32+):
//      unlike legacy static cutoffs that returned `K = 0` above B = 12, every active
//      slot retains `k >= min_k` whenever its KV/CoW tail budget allows.
//   4. Respects `uniform_tail_verify` batch alignment (including KV capacity caps,
//      DSA context caps, CoW slot limits, and single-tier or two-tier high-K/low-K
//      verify batch alignment).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace banz::perslot_spec {

inline constexpr uint32_t kDefaultMinDraftK     = 2u;
inline constexpr uint32_t kDefaultMaxDraftK     = 7u;
inline constexpr uint32_t kDefaultInitialDraftK = 4u;
inline constexpr uint32_t kDefaultWarmupSteps   = 3u;
inline constexpr float    kDefaultEmaAlpha      = 0.25f;

struct PerSlotSpecConfig {
    uint32_t min_k              = kDefaultMinDraftK;     // 2 (hard floor when slot has budget)
    uint32_t max_k              = kDefaultMaxDraftK;     // 7 (hard ceiling)
    uint32_t initial_k          = kDefaultInitialDraftK; // 4 during warmup
    uint32_t warmup_steps       = kDefaultWarmupSteps;   // 3 observations before adapting
    float    ema_alpha          = kDefaultEmaAlpha;      // 0.25 EMA smoothing factor
    // Acceptance-rate thresholds mapping EMA accept rate -> K in [2..7].
    //   rate >= 0.85 -> K = 7 (code / repetitive boilerplate)
    //   rate >= 0.72 -> K = 6
    //   rate >= 0.58 -> K = 5
    //   rate >= 0.45 -> K = 4
    //   rate >= 0.30 -> K = 3 (medium-high entropy thinking)
    //   rate <  0.30 -> K = 2 (high-entropy noisy thinking)
    float    thresh_k7          = 0.85f;
    float    thresh_k6          = 0.72f;
    float    thresh_k5          = 0.58f;
    float    thresh_k4          = 0.45f;
    float    thresh_k3          = 0.30f;
    // Two-tier grouping split threshold for mixed code + thinking batches.
    uint32_t high_tier_min_k    = 5u;
};

struct SlotSpecState {
    uint64_t slot_id                  = 0ULL;
    bool     active                   = false;
    uint32_t steps_observed           = 0u;
    float    ema_accept_rate          = 0.5f;  // Smoothed accepted / proposed in [0, 1]
    float    ema_accepted_tokens      = 2.0f;  // Smoothed raw accepted tokens in [0, max_k]
    uint32_t recommended_k            = kDefaultInitialDraftK;
    uint64_t total_proposed           = 0ULL;
    uint64_t total_accepted           = 0ULL;
    uint64_t total_verify_tokens_used = 0ULL;  // sum(1 + k_used)
    uint64_t total_static_max_tokens  = 0ULL;  // sum(1 + max_k) baseline
};

// Runtime KV / CoW / remaining-token constraints for one active sequence in a verify batch.
struct ActiveSlotVerifyConstraint {
    uint64_t slot_id            = 0ULL;
    uint32_t rem_gen_tokens     = 128u;   // Remaining generation tokens for this request
    uint32_t cow_slots_per_seq  = 8u;     // Spec-safe CoW slots (1 + max_k)
    bool     needs_dsa          = false;  // True when context > 4K (DSA sparse KV cap applies)
    uint64_t cur_kv_len         = 0ULL;   // Current committed KV length (`old_len`)
    uint64_t daemon_kv_cap      = 65536ULL;
    uint64_t dsa_daemon_ctx_cap = 262144ULL;
    uint64_t dense_max_deq_toks = 4096ULL;
};

struct PlannedSlotDraft {
    uint64_t slot_id           = 0ULL;
    uint32_t raw_adapted_k     = kDefaultInitialDraftK; // Controller's unconstrained K in [min_k..max_k]
    uint32_t hard_cap_k        = kDefaultMaxDraftK;     // Cap from KV/CoW/rem constraints
    uint32_t effective_k       = kDefaultInitialDraftK; // Final draft K assigned to this slot
    uint8_t  verify_tier       = 0u;                    // 0 = low-K thinking, 1 = high-K code, 2 = non-spec (cap_k == 0)
};

struct BatchVerifyPlan {
    uint32_t active_batch_size         = 0u;
    bool     uniform_tail_verify       = true;
    bool     global_draft_disabled     = false; // ALWAYS false whenever any slot has KV/CoW budget!
    // Single-batch uniform aligned K (when running all active slots in one fused verify).
    // Strictly clamped by min_all_hard_cap across ALL slots (0 if any slot has cap_k == 0).
    uint32_t uniform_batch_k           = 0u;
    // Two-tier uniform-aligned verify K (code/repetitive high-K group vs thinking low-K group),
    // plus explicit non-spec list for slots with hard_cap_k == 0 (KV/CoW exhausted).
    uint32_t low_tier_count            = 0u;
    uint32_t low_tier_uniform_k        = 0u;
    uint32_t high_tier_count           = 0u;
    uint32_t high_tier_uniform_k       = 0u;
    uint32_t non_spec_count            = 0u;
    std::vector<uint64_t> non_spec_slot_ids;
    // FLOP accounting vs static K=max_k baseline.
    uint64_t static_max_k_verify_tokens = 0ULL; // B * (1 + max_k)
    uint64_t planned_perslot_tokens     = 0ULL; // sum(1 + effective_k)
    uint64_t planned_twotier_tokens     = 0ULL; // low_cnt*(1+low_k) + high_cnt*(1+high_k)
    double   perslot_flop_savings_frac  = 0.0;  // 1 - planned_perslot / static_max
    double   twotier_flop_savings_frac  = 0.0;  // 1 - planned_twotier / static_max
    std::vector<PlannedSlotDraft> slots;
};

class PerSlotSpecController {
public:
    explicit PerSlotSpecController(const PerSlotSpecConfig& cfg = {}) noexcept : cfg_(cfg) {
        if (cfg_.min_k < 1u) cfg_.min_k = 1u;
        if (cfg_.max_k < cfg_.min_k) cfg_.max_k = cfg_.min_k;
        cfg_.initial_k = std::clamp(cfg_.initial_k, cfg_.min_k, cfg_.max_k);
        if (!std::isfinite(cfg_.ema_alpha)) {
            cfg_.ema_alpha = kDefaultEmaAlpha;
        }
        cfg_.ema_alpha = std::clamp(cfg_.ema_alpha, 0.01f, 1.0f);
    }

    [[nodiscard]] const PerSlotSpecConfig& config() const noexcept { return cfg_; }

    void activate_slot(uint64_t slot_id) {
        SlotSpecState& st = slots_[slot_id];
        st = SlotSpecState{};
        st.slot_id             = slot_id;
        st.active              = true;
        st.ema_accept_rate     = 0.5f;
        st.ema_accepted_tokens = 0.5f * static_cast<float>(cfg_.initial_k);
        st.recommended_k       = cfg_.initial_k;
    }

    void deactivate_slot(uint64_t slot_id) {
        auto it = slots_.find(slot_id);
        if (it != slots_.end()) {
            it->second.active = false;
        }
    }

    void remove_slot(uint64_t slot_id) {
        slots_.erase(slot_id);
    }

    [[nodiscard]] bool has_slot(uint64_t slot_id) const noexcept {
        return slots_.find(slot_id) != slots_.end();
    }

    [[nodiscard]] const SlotSpecState* get_slot(uint64_t slot_id) const noexcept {
        auto it = slots_.find(slot_id);
        return (it != slots_.end()) ? &it->second : nullptr;
    }

    [[nodiscard]] uint32_t recommended_k(uint64_t slot_id) const noexcept {
        auto it = slots_.find(slot_id);
        if (it == slots_.end()) return cfg_.initial_k;
        return std::clamp(it->second.recommended_k, cfg_.min_k, cfg_.max_k);
    }

    // Records one verification outcome for `slot_id`:
    //   `proposed_k`     : draft tokens proposed on this step (>= 1)
    //   `accepted_draft` : number of draft tokens accepted in [0, proposed_k]
    // Updates the slot's EMA (`alpha = 0.25`) and adapts `recommended_k` strictly
    // inside `[min_k, max_k]` once `steps_observed >= warmup_steps` (default 3).
    uint32_t observe_step(uint64_t slot_id, uint32_t proposed_k, uint32_t accepted_draft) {
        auto it = slots_.find(slot_id);
        if (it == slots_.end()) {
            activate_slot(slot_id);
            it = slots_.find(slot_id);
        }
        SlotSpecState& st = it->second;
        st.active = true;

        // Ignore non-speculative steps (proposed_k == 0) so EMA and counters are not poisoned.
        if (proposed_k == 0u) {
            return st.recommended_k;
        }

        const uint32_t prop = proposed_k;
        const uint32_t acc  = std::min<uint32_t>(accepted_draft, prop);
        const float obs_rate = static_cast<float>(acc) / static_cast<float>(prop);
        const float obs_toks = static_cast<float>(acc);

        if (st.steps_observed == 0u) {
            st.ema_accept_rate     = obs_rate;
            st.ema_accepted_tokens = obs_toks;
        } else {
            const float a = cfg_.ema_alpha;
            st.ema_accept_rate     = a * obs_rate + (1.0f - a) * st.ema_accept_rate;
            st.ema_accepted_tokens = a * obs_toks + (1.0f - a) * st.ema_accepted_tokens;
        }

        ++st.steps_observed;
        st.total_proposed           += prop;
        st.total_accepted           += acc;
        st.total_verify_tokens_used += (1ULL + prop);
        st.total_static_max_tokens  += (1ULL + cfg_.max_k);

        if (st.steps_observed < cfg_.warmup_steps) {
            st.recommended_k = cfg_.initial_k;
        } else {
            st.recommended_k = map_ema_to_k(st.ema_accept_rate);
        }
        return st.recommended_k;
    }

    // Computes exact KV + CoW + `uniform_tail_verify` hard draft cap for a single slot
    // (mirroring `banz_glm53_p3::compute_uniform_tail_verify_cap_k`).
    [[nodiscard]] static uint32_t compute_slot_hard_cap_k(
        const ActiveSlotVerifyConstraint& c,
        uint32_t max_draft_k,
        uint32_t batch_size,
        bool uniform_tail_verify) noexcept {
        if (max_draft_k == 0u || c.rem_gen_tokens == 0u || c.cow_slots_per_seq <= 1u) {
            return 0u;
        }
        const uint64_t kv_lim = c.needs_dsa
            ? std::min<uint64_t>(c.daemon_kv_cap, c.dsa_daemon_ctx_cap)
            : std::min<uint64_t>(c.daemon_kv_cap, c.dense_max_deq_toks);
        // Overflow-safe check (avoids `c.cur_kv_len + 1ULL` wraparound when cur_kv_len == UINT64_MAX).
        const uint64_t tail_max_k = (kv_lim > 1ULL && c.cur_kv_len < kv_lim - 1ULL)
            ? (kv_lim - 1ULL - c.cur_kv_len) : 0ULL;

        // When `uniform_tail_verify == true && batch_size >= 2`, allow a finishing slot
        // (`rem_gen_tokens` small) to stay aligned with its batch verify width so long
        // as KV & CoW caps strictly allow it (never OOB!).
        const uint64_t want_k = (uniform_tail_verify && batch_size >= 2u)
            ? std::min<uint64_t>(max_draft_k, tail_max_k)
            : ((c.rem_gen_tokens > 1u)
                   ? std::min<uint64_t>(std::min<uint64_t>(max_draft_k, c.rem_gen_tokens - 1u), tail_max_k)
                   : 0ULL);

        return static_cast<uint32_t>(std::min<uint64_t>(want_k, c.cow_slots_per_seq - 1u));
    }

    // Plans per-slot and uniform-aligned batch verify depths for ANY active batch size B
    // (including B = 16, 24, 32, 64 -> NEVER globally shuts off drafting when B > 12!).
    [[nodiscard]] BatchVerifyPlan plan_batch_verify(
        const std::vector<ActiveSlotVerifyConstraint>& active_slots,
        bool uniform_tail_verify = true) const {
        BatchVerifyPlan plan{};
        const uint32_t B = static_cast<uint32_t>(active_slots.size());
        plan.active_batch_size   = B;
        plan.uniform_tail_verify = uniform_tail_verify;
        if (B == 0u) return plan;

        plan.slots.reserve(B);
        plan.static_max_k_verify_tokens = static_cast<uint64_t>(B) * (1ULL + cfg_.max_k);

        uint32_t min_all_hard_cap = cfg_.max_k;
        uint32_t any_draft_capable = 0u;
        uint64_t sum_effective_k = 0ULL;

        uint32_t low_max_k  = 0u;
        uint32_t high_max_k = 0u;
        uint32_t low_min_cap  = cfg_.max_k;
        uint32_t high_min_cap = cfg_.max_k;

        for (const auto& c : active_slots) {
            const uint32_t raw_k  = recommended_k(c.slot_id);
            const uint32_t cap_k  = compute_slot_hard_cap_k(c, cfg_.max_k, B, uniform_tail_verify);
            uint32_t eff_k = std::min(raw_k, cap_k);
            // Enforce min_k floor whenever hard_cap_k >= min_k (never drops to 0 under high B!).
            if (cap_k >= cfg_.min_k && eff_k < cfg_.min_k) {
                eff_k = cfg_.min_k;
            }

            min_all_hard_cap = std::min(min_all_hard_cap, cap_k);

            uint8_t tier = 0u;
            if (cap_k == 0u) {
                // Split cap_k == 0 slots into explicit non-spec list so they never overflow
                // kv_lim or collapse drafting for other slots in low_tier.
                tier = 2u;
                ++plan.non_spec_count;
                plan.non_spec_slot_ids.push_back(c.slot_id);
            } else {
                ++any_draft_capable;
                tier = (eff_k >= cfg_.high_tier_min_k) ? 1u : 0u;
                if (tier == 1u) {
                    ++plan.high_tier_count;
                    high_max_k   = std::max(high_max_k, eff_k);
                    high_min_cap = std::min(high_min_cap, cap_k);
                } else {
                    ++plan.low_tier_count;
                    low_max_k   = std::max(low_max_k, eff_k);
                    low_min_cap = std::min(low_min_cap, cap_k);
                }
            }

            sum_effective_k += eff_k;
            plan.planned_perslot_tokens += (1ULL + eff_k);

            plan.slots.push_back(PlannedSlotDraft{c.slot_id, raw_k, cap_k, eff_k, tier});
        }

        // Single-batch uniform K: strictly clamped by `min_all_hard_cap` across ALL slots
        // (including cap_k == 0 slots!) so a fused uniform batch can NEVER write past kv_lim!
        if (min_all_hard_cap > 0u) {
            const uint32_t avg_k = static_cast<uint32_t>((sum_effective_k + (B / 2u)) / B);
            const uint32_t floor_k = std::min(cfg_.min_k, min_all_hard_cap);
            plan.uniform_batch_k = std::clamp(avg_k, floor_k, min_all_hard_cap);
        } else {
            plan.uniform_batch_k = 0u;
        }
        plan.global_draft_disabled = (any_draft_capable == 0u);

        // Two-tier uniform alignment: each tier aligns to its own max effective K clamped by
        // that tier's tightest KV/CoW cap so high-K code slots run at K=7 while low-K thinking
        // slots run at K=2..3 with uniform_tail_verify alignment inside each tier!
        if (plan.low_tier_count > 0u) {
            plan.low_tier_uniform_k = std::min(low_max_k, low_min_cap);
            if (low_min_cap >= cfg_.min_k) {
                plan.low_tier_uniform_k = std::max(plan.low_tier_uniform_k, cfg_.min_k);
            }
        }
        if (plan.high_tier_count > 0u) {
            plan.high_tier_uniform_k = std::min(high_max_k, high_min_cap);
            if (high_min_cap >= cfg_.min_k) {
                plan.high_tier_uniform_k = std::max(plan.high_tier_uniform_k, cfg_.min_k);
            }
        }

        plan.planned_twotier_tokens =
            static_cast<uint64_t>(plan.low_tier_count)  * (1ULL + plan.low_tier_uniform_k) +
            static_cast<uint64_t>(plan.high_tier_count) * (1ULL + plan.high_tier_uniform_k) +
            static_cast<uint64_t>(plan.non_spec_count)  * 1ULL;

        if (plan.static_max_k_verify_tokens > 0ULL) {
            plan.perslot_flop_savings_frac =
                1.0 - static_cast<double>(plan.planned_perslot_tokens) /
                          static_cast<double>(plan.static_max_k_verify_tokens);
            plan.twotier_flop_savings_frac =
                1.0 - static_cast<double>(plan.planned_twotier_tokens) /
                          static_cast<double>(plan.static_max_k_verify_tokens);
        }

        return plan;
    }

    // Cumulative verify FLOP savings across all observed steps of a slot vs static K=max_k.
    [[nodiscard]] double slot_verify_flop_savings_frac(uint64_t slot_id) const noexcept {
        auto it = slots_.find(slot_id);
        if (it == slots_.end() || it->second.total_static_max_tokens == 0ULL) return 0.0;
        return 1.0 - static_cast<double>(it->second.total_verify_tokens_used) /
                         static_cast<double>(it->second.total_static_max_tokens);
    }

private:
    [[nodiscard]] uint32_t map_ema_to_k(float rate) const noexcept {
        uint32_t k = cfg_.min_k;
        if (rate >= cfg_.thresh_k7)      k = 7u;
        else if (rate >= cfg_.thresh_k6) k = 6u;
        else if (rate >= cfg_.thresh_k5) k = 5u;
        else if (rate >= cfg_.thresh_k4) k = 4u;
        else if (rate >= cfg_.thresh_k3) k = 3u;
        else                             k = 2u;
        return std::clamp(k, cfg_.min_k, cfg_.max_k);
    }

    PerSlotSpecConfig cfg_{};
    std::unordered_map<uint64_t, SlotSpecState> slots_;
};

} // namespace banz::perslot_spec
