// SPDX-License-Identifier: Apache-2.0
// Continuous batching slot table and chunked-prefill scheduler for DeepSeek V4.1 Flash 1214.
// Pure CPU logic: interleaves active decode slots with budgeted prefill chunks so long prompts
// (44K-100K+) never starve active decoders, while reusing adaptive ZOS, drain-tail bucket, and
// YOCO KV retention helpers.
#pragma once

#include "banz/dsv41_adaptive_zos.hpp"
#include "banz_dsv41_yoco.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace banz::dsv41::sched {

namespace zos  = banz::dsv41_zos;
namespace yoco = banz::dsv41_yoco;

inline constexpr uint32_t kMinSlots                     = 1u;
inline constexpr uint32_t kMaxSlots                     = 32u;
inline constexpr uint32_t kDefaultSlots                 = 24u;
inline constexpr uint32_t kDefaultSoloPrefillBudget     = 2048u;
inline constexpr uint32_t kDefaultConcurrentBudget      = 1024u;
inline constexpr uint32_t kBaseMaxPositions             = 512u;
inline constexpr uint32_t kDefaultAutoIndexedPositions  = 4096u;
inline constexpr uint32_t kDefaultIndexedCapPositions   = 65536u;

inline constexpr uint32_t clamp_slots(uint32_t requested) noexcept {
    if (requested < kMinSlots) return kMinSlots;
    if (requested > kMaxSlots) return kMaxSlots;
    return requested;
}

// Resolves the per-sequence position ceiling from kv_tokens, indexer state, and optional override.
// Without the indexer the sequence stays within the 512-entry top-k bound; with the indexer active
// (or enabled by present ELFs) it lifts to kv_tokens (or override_max_positions when specified).
inline constexpr uint32_t resolve_max_positions(uint32_t kv_tokens,
                                                bool indexer_active,
                                                uint32_t override_max_positions = 0u) noexcept {
    if (!indexer_active) {
        if (kv_tokens == 0u) return kBaseMaxPositions;
        return kv_tokens < kBaseMaxPositions ? kv_tokens : kBaseMaxPositions;
    }
    const uint32_t cap = override_max_positions > 0u
                             ? override_max_positions
                             : (kv_tokens > 0u ? kv_tokens : kDefaultIndexedCapPositions);
    if (kv_tokens == 0u) {
        if (override_max_positions > 0u) return override_max_positions;
        return cap < kDefaultAutoIndexedPositions ? cap : kDefaultAutoIndexedPositions;
    }
    return kv_tokens < cap ? kv_tokens : cap;
}

enum class SlotState : uint8_t {
    kFree    = 0u,
    kPrefill = 1u,
    kDecode  = 2u,
};

enum class AdmitStatus : uint8_t {
    kOk               = 0u,
    kFull             = 1u,
    kDuplicateId      = 2u,
    kInvalidPrompt    = 3u,
    kPromptTooLong    = 4u,
    kInvalidMaxTokens = 5u,
};

enum class FinishKind : uint8_t {
    kNone   = 0u,
    kStop   = 1u,
    kLength = 2u,
};

struct SchedConfig {
    uint32_t               max_slots                 = kDefaultSlots;
    uint32_t               max_positions             = kBaseMaxPositions;
    uint32_t               solo_prefill_budget       = kDefaultSoloPrefillBudget;
    uint32_t               concurrent_prefill_budget = kDefaultConcurrentBudget;
    uint32_t               max_slot_prefill_chunk    = 0u;
    bool                   indexer_active            = false;
    bool                   shortest_remaining_prefill_first = false;
    zos::AdaptiveZosPolicy zos_policy{};
    yoco::YocoLadderConfig yoco_cfg{};
};

struct SlotInfo {
    uint32_t  slot_id             = 0u;
    uint64_t  req_id              = 0u;
    SlotState state               = SlotState::kFree;
    uint32_t  prompt_len          = 0u;
    uint32_t  prefilled           = 0u;
    uint32_t  output_tokens       = 0u;
    uint32_t  max_tokens          = 0u;
    uint32_t  prefill_budget_hint = 0u;
    int32_t   last_pos            = -1;
    bool      needs_reset         = true;
    bool      cancelled           = false;
    bool      eos_pending         = false;
    uint64_t  yoco_retained_kv    = 0u;
};

struct ScheduledDecode {
    uint32_t slot_id  = 0u;
    uint64_t req_id   = 0u;
    int32_t  position = 0;
};

struct ScheduledPrefill {
    uint32_t slot_id        = 0u;
    uint64_t req_id         = 0u;
    uint32_t start_offset   = 0u;
    uint32_t chunk_len      = 0u;
    bool     is_final_chunk = false;
    bool     needs_reset    = false;
};

struct StepPlan {
    std::vector<ScheduledDecode>  decodes;
    std::vector<ScheduledPrefill> prefills;
    uint32_t                      active_decode_count      = 0u;
    uint32_t                      active_prefill_count     = 0u;
    uint32_t                      padded_decode_bucket     = 0u;
    uint32_t                      next_lower_bucket        = 0u;
    uint32_t                      effective_prefill_budget = 0u;
    uint32_t                      scheduled_prefill_tokens = 0u;
    zos::AdaptiveZosDecision      zos{};

    bool empty() const noexcept { return decodes.empty() && prefills.empty(); }
};

class BatchScheduler {
public:
    explicit BatchScheduler(SchedConfig cfg = {}) : cfg_(normalize(cfg)), slots_(cfg_.max_slots) {
        for (uint32_t i = 0u; i < cfg_.max_slots; ++i) {
            slots_[i].slot_id = i;
        }
    }

    AdmitStatus admit(uint64_t req_id,
                      uint32_t prompt_len,
                      uint32_t max_tokens,
                      uint32_t prefill_budget_hint = 0u,
                      int32_t slot_affinity = -1,
                      uint32_t* out_slot = nullptr,
                      uint32_t resume_pos = 0u) noexcept {
        if (prompt_len == 0u) return AdmitStatus::kInvalidPrompt;
        if (max_tokens == 0u) return AdmitStatus::kInvalidMaxTokens;
        if (prompt_len >= cfg_.max_positions) return AdmitStatus::kPromptTooLong;
        if (find_slot(req_id).has_value()) return AdmitStatus::kDuplicateId;
        const std::optional<uint32_t> picked = pick_free_slot(slot_affinity);
        if (!picked.has_value()) return AdmitStatus::kFull;
        if (resume_pos > prompt_len) resume_pos = 0u;
        init_slot(*picked, req_id, prompt_len, max_tokens, prefill_budget_hint, resume_pos);
        if (out_slot != nullptr) *out_slot = *picked;
        return AdmitStatus::kOk;
    }

    bool cancel(uint64_t req_id, uint32_t* out_slot = nullptr) noexcept {
        const std::optional<uint32_t> sid = find_slot(req_id);
        if (!sid.has_value()) return false;
        slots_[*sid].cancelled = true;
        if (out_slot != nullptr) *out_slot = *sid;
        return true;
    }

    bool release(uint32_t slot_id) noexcept {
        if (slot_id >= cfg_.max_slots || slots_[slot_id].state == SlotState::kFree) return false;
        SlotInfo fresh{};
        fresh.slot_id   = slot_id;
        slots_[slot_id] = fresh;
        if (active_count_ > 0u) --active_count_;
        return true;
    }

    // Commits `tokens_done` stepped prompt tokens for `slot_id`; promotes to kDecode at prompt end.
    void commit_prefill(uint32_t slot_id, uint32_t tokens_done) noexcept {
        if (slot_id >= cfg_.max_slots || slots_[slot_id].state != SlotState::kPrefill) return;
        SlotInfo& s   = slots_[slot_id];
        const uint32_t rem = s.prompt_len > s.prefilled ? s.prompt_len - s.prefilled : 0u;
        const uint32_t adv = std::min(rem, tokens_done);
        s.prefilled += adv;
        s.needs_reset = false;
        if (s.prefilled > 0u) s.last_pos = static_cast<int32_t>(s.prefilled - 1u);
        if (s.prefilled >= s.prompt_len) s.state = SlotState::kDecode;
    }

    // Advances `last_pos` after a decode token at `last_pos + 1` has been executed on the device.
    void commit_decode(uint32_t slot_id) noexcept {
        if (slot_id >= cfg_.max_slots || slots_[slot_id].state != SlotState::kDecode) return;
        ++slots_[slot_id].last_pos;
    }

    // Records a newly sampled token (either after the final prefill chunk or after a decode step).
    FinishKind record_token(uint32_t slot_id, bool is_eos) noexcept {
        if (slot_id >= cfg_.max_slots || slots_[slot_id].state == SlotState::kFree) return FinishKind::kNone;
        SlotInfo& s = slots_[slot_id];
        ++s.output_tokens;
        if (is_eos) {
            s.eos_pending = true;
            return FinishKind::kStop;
        }
        const uint32_t next_pos = s.last_pos >= 0 ? static_cast<uint32_t>(s.last_pos) + 1u : 0u;
        if (s.output_tokens >= s.max_tokens || next_pos >= cfg_.max_positions) {
            return FinishKind::kLength;
        }
        return FinishKind::kNone;
    }

    // Builds the next interleaved step: all active decode slots are scheduled first (zero starvation),
    // then remaining prefill budget is distributed round-robin across active prefill slots.
    // When max_launch_rows > 0 and decode slots are active, clamps prefill budget so
    // (reserved_decode_rows + scheduled_prefill_tokens) <= max_launch_rows (avoids 2-launch split).
    StepPlan plan_step(uint32_t reserved_decode_rows = 0u, uint32_t max_launch_rows = 0u) {
        StepPlan plan{};
        uint32_t eos_pending = 0u;
        collect_decodes(plan, eos_pending);
        uint32_t budget = plan.decodes.empty() ? cfg_.solo_prefill_budget : cfg_.concurrent_prefill_budget;
        if (max_launch_rows > 0u && !plan.decodes.empty()) {
            const uint32_t dec_rows = std::max<uint32_t>(reserved_decode_rows, static_cast<uint32_t>(plan.decodes.size()));
            const uint32_t room = max_launch_rows > dec_rows ? (max_launch_rows - dec_rows) : 0u;
            budget = std::min(budget, room);
        }
        plan.effective_prefill_budget = budget;
        schedule_prefills(plan, budget);
        apply_policy(plan, eos_pending);
        return plan;
    }

    std::optional<uint32_t> find_slot(uint64_t req_id) const noexcept {
        for (const SlotInfo& s : slots_) {
            if (s.state != SlotState::kFree && s.req_id == req_id) return s.slot_id;
        }
        return std::nullopt;
    }

    const SlotInfo& slot(uint32_t slot_id) const noexcept { return slots_[slot_id]; }
    const SchedConfig& config() const noexcept { return cfg_; }
    uint32_t max_slots() const noexcept { return cfg_.max_slots; }
    uint32_t max_positions() const noexcept { return cfg_.max_positions; }
    uint32_t active_count() const noexcept { return active_count_; }
    uint32_t free_count() const noexcept { return cfg_.max_slots - active_count_; }
    bool empty() const noexcept { return active_count_ == 0u; }

    uint32_t count_state(SlotState st) const noexcept {
        uint32_t n = 0u;
        for (const SlotInfo& s : slots_) {
            if (s.state == st && !s.cancelled) ++n;
        }
        return n;
    }

    uint64_t total_retained_kv_tokens() const noexcept {
        uint64_t total = 0u;
        for (const SlotInfo& s : slots_) {
            if (s.state != SlotState::kFree) total += s.yoco_retained_kv;
        }
        return total;
    }

private:
    static SchedConfig normalize(SchedConfig cfg) noexcept {
        cfg.max_slots = clamp_slots(cfg.max_slots);
        if (cfg.max_positions < 2u) cfg.max_positions = 2u;
        if (cfg.solo_prefill_budget == 0u) cfg.solo_prefill_budget = kDefaultSoloPrefillBudget;
        if (cfg.concurrent_prefill_budget == 0u) cfg.concurrent_prefill_budget = kDefaultConcurrentBudget;
        return cfg;
    }

    std::optional<uint32_t> pick_free_slot(int32_t affinity) const noexcept {
        if (affinity >= 0 && static_cast<uint32_t>(affinity) < cfg_.max_slots) {
            const uint32_t idx = static_cast<uint32_t>(affinity);
            if (slots_[idx].state == SlotState::kFree) return idx;
        }
        for (uint32_t i = 0u; i < cfg_.max_slots; ++i) {
            if (slots_[i].state == SlotState::kFree) return i;
        }
        return std::nullopt;
    }

    void init_slot(uint32_t sid,
                   uint64_t req_id,
                   uint32_t prompt_len,
                   uint32_t max_tokens,
                   uint32_t prefill_budget_hint,
                   uint32_t resume_pos = 0u) noexcept {
        SlotInfo& s           = slots_[sid];
        s                     = SlotInfo{};
        s.slot_id             = sid;
        s.req_id              = req_id;
        s.state               = (resume_pos >= prompt_len) ? SlotState::kDecode : SlotState::kPrefill;
        s.prompt_len          = prompt_len;
        s.prefilled           = resume_pos;
        s.last_pos            = resume_pos > 0u ? static_cast<int32_t>(resume_pos - 1u) : -1;
        s.needs_reset         = (resume_pos == 0u);
        s.max_tokens          = max_tokens;
        s.prefill_budget_hint = prefill_budget_hint;
        s.yoco_retained_kv    = yoco::total_retained_kv_tokens(prompt_len, cfg_.yoco_cfg);
        ++active_count_;
    }

    void collect_decodes(StepPlan& plan, uint32_t& eos_pending) const {
        for (const SlotInfo& s : slots_) {
            if (s.state == SlotState::kFree || s.cancelled) continue;
            if (s.state == SlotState::kPrefill) {
                ++plan.active_prefill_count;
                continue;
            }
            if (s.eos_pending) {
                ++eos_pending;
                continue;
            }
            ++plan.active_decode_count;
            plan.decodes.push_back(ScheduledDecode{s.slot_id, s.req_id, s.last_pos + 1});
        }
    }

    void schedule_prefills(StepPlan& plan, uint32_t budget) {
        if (plan.active_prefill_count == 0u || budget == 0u) return;
        uint32_t remaining = budget;
        if (cfg_.shortest_remaining_prefill_first && plan.active_prefill_count > 1u) {
            std::vector<uint32_t> order;
            order.reserve(plan.active_prefill_count);
            for (uint32_t idx = 0u; idx < cfg_.max_slots; ++idx) {
                const SlotInfo& s = slots_[idx];
                if (s.state == SlotState::kPrefill && !s.cancelled && s.prefilled < s.prompt_len) {
                    order.push_back(idx);
                }
            }
            std::sort(order.begin(), order.end(), [this](uint32_t a, uint32_t b) noexcept {
                const uint32_t ra = slots_[a].prompt_len - slots_[a].prefilled;
                const uint32_t rb = slots_[b].prompt_len - slots_[b].prefilled;
                return ra != rb ? ra < rb : a < b;
            });
            for (uint32_t idx : order) {
                if (remaining == 0u) break;
                const SlotInfo& s = slots_[idx];
                const uint32_t prompt_rem = s.prompt_len - s.prefilled;
                uint32_t       slot_cap   = remaining;
                if (cfg_.max_slot_prefill_chunk > 0u) slot_cap = std::min(slot_cap, cfg_.max_slot_prefill_chunk);
                if (s.prefill_budget_hint > 0u) slot_cap = std::min(slot_cap, s.prefill_budget_hint);
                const uint32_t chunk = std::min(prompt_rem, slot_cap);
                const bool     final = (s.prefilled + chunk == s.prompt_len);
                plan.prefills.push_back(ScheduledPrefill{s.slot_id, s.req_id, s.prefilled, chunk, final, s.needs_reset});
                remaining -= chunk;
                plan.scheduled_prefill_tokens += chunk;
            }
            return;
        }
        uint32_t last_idx  = prefill_cursor_;
        bool     took_any  = false;
        for (uint32_t step = 0u; step < cfg_.max_slots && remaining > 0u; ++step) {
            const uint32_t idx = (prefill_cursor_ + step) % cfg_.max_slots;
            const SlotInfo& s  = slots_[idx];
            if (s.state != SlotState::kPrefill || s.cancelled || s.prefilled >= s.prompt_len) continue;
            const uint32_t prompt_rem = s.prompt_len - s.prefilled;
            uint32_t       slot_cap   = remaining;
            if (cfg_.max_slot_prefill_chunk > 0u) slot_cap = std::min(slot_cap, cfg_.max_slot_prefill_chunk);
            if (s.prefill_budget_hint > 0u) slot_cap = std::min(slot_cap, s.prefill_budget_hint);
            const uint32_t chunk = std::min(prompt_rem, slot_cap);
            const bool     final = (s.prefilled + chunk == s.prompt_len);
            plan.prefills.push_back(ScheduledPrefill{s.slot_id, s.req_id, s.prefilled, chunk, final, s.needs_reset});
            remaining -= chunk;
            plan.scheduled_prefill_tokens += chunk;
            last_idx = idx;
            took_any = true;
        }
        if (took_any) prefill_cursor_ = (last_idx + 1u) % cfg_.max_slots;
    }

    void apply_policy(StepPlan& plan, uint32_t eos_pending) const noexcept {
        const uint32_t total_dec   = plan.active_decode_count + eos_pending;
        const zos::DrainTailPlan d = zos::plan_drain_tail_buckets(total_dec, eos_pending);
        plan.padded_decode_bucket  = d.active_bucket;
        plan.next_lower_bucket     = d.next_lower_bucket;
        const zos::StepPhase phase = !plan.prefills.empty() ? zos::StepPhase::kPrefill
                                                            : zos::StepPhase::kDecode;
        const uint32_t seqs        = phase == zos::StepPhase::kDecode ? plan.active_decode_count : active_count_;
        plan.zos                   = zos::evaluate_zos(phase, seqs, cfg_.zos_policy);
    }

    SchedConfig           cfg_;
    std::vector<SlotInfo> slots_;
    uint32_t              active_count_   = 0u;
    uint32_t              prefill_cursor_ = 0u;
};

} // namespace banz::dsv41::sched

