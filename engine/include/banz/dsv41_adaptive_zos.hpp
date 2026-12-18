// Adaptive zero-overhead-sync (ZOS) policy and 2-bucket drain-tail pre-warm helper for DeepSeek-V4.1-Flash-1214.
// Inspired by Gaudi-deepinfer's decode concurrency gating (ON for decode C1..C8, OFF for >8 or prefill).
// Pure CPU constexpr logic; never touches device queues or synchronization objects.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace banz::dsv41_zos {

inline constexpr std::uint32_t kDefaultMaxZosDecodeConcurrency = 8u;
inline constexpr std::size_t kDrainBucketCount = 6u;
inline constexpr std::array<std::uint32_t, kDrainBucketCount> kDrainBuckets = {
    1u, 4u, 8u, 16u, 24u, 32u,
};

enum class StepPhase : std::uint8_t {
    kPrefill = 0u,
    kDecode = 1u,
};

enum class ZosReason : std::uint8_t {
    kEnabledDecode = 0u,
    kPolicyDisabled = 1u,
    kPrefillPhase = 2u,
    kEmptyBatch = 3u,
    kHighConcurrency = 4u,
};

struct AdaptiveZosPolicy {
    bool enabled = true;
    std::uint32_t min_decode_concurrency = 1u;
    std::uint32_t max_decode_concurrency = kDefaultMaxZosDecodeConcurrency;
};

struct AdaptiveZosDecision {
    bool zero_overhead_sync = false;
    ZosReason reason = ZosReason::kPolicyDisabled;
};

struct DrainTailPlan {
    std::uint32_t active_bucket = 0u;
    std::uint32_t next_lower_bucket = 0u;
    std::uint32_t effective_sequences = 0u;
    bool is_empty = true;
    bool has_prewarm_pair = false;
};

constexpr AdaptiveZosDecision evaluate_zos(
    StepPhase phase,
    std::uint32_t active_sequences,
    AdaptiveZosPolicy policy = {}) noexcept {
    if (!policy.enabled) {
        return AdaptiveZosDecision{false, ZosReason::kPolicyDisabled};
    }
    if (phase != StepPhase::kDecode) {
        return AdaptiveZosDecision{false, ZosReason::kPrefillPhase};
    }
    if (active_sequences == 0u || active_sequences < policy.min_decode_concurrency) {
        return AdaptiveZosDecision{false, ZosReason::kEmptyBatch};
    }
    if (active_sequences > policy.max_decode_concurrency) {
        return AdaptiveZosDecision{false, ZosReason::kHighConcurrency};
    }
    return AdaptiveZosDecision{true, ZosReason::kEnabledDecode};
}

constexpr bool should_enable_zos(
    StepPhase phase,
    std::uint32_t active_sequences,
    AdaptiveZosPolicy policy = {}) noexcept {
    return evaluate_zos(phase, active_sequences, policy).zero_overhead_sync;
}

constexpr std::uint32_t pad_to_drain_bucket(std::uint32_t live_sequences) noexcept {
    if (live_sequences == 0u) {
        return 0u;
    }
    for (std::uint32_t bucket : kDrainBuckets) {
        if (live_sequences <= bucket) {
            return bucket;
        }
    }
    return kDrainBuckets.back();
}

constexpr std::uint32_t next_lower_drain_bucket(std::uint32_t active_bucket) noexcept {
    std::uint32_t lower = 0u;
    for (std::uint32_t bucket : kDrainBuckets) {
        if (bucket >= active_bucket) {
            break;
        }
        lower = bucket;
    }
    return lower;
}

constexpr DrainTailPlan plan_drain_tail_buckets(
    std::uint32_t active_sequences,
    std::uint32_t eos_finished_sequences = 0u) noexcept {
    if (eos_finished_sequences >= active_sequences) {
        return DrainTailPlan{0u, 0u, 0u, true, false};
    }
    const std::uint32_t effective = active_sequences - eos_finished_sequences;
    const std::uint32_t active = pad_to_drain_bucket(effective);
    const std::uint32_t lower = next_lower_drain_bucket(active);
    return DrainTailPlan{active, lower, effective, false, active > 0u && lower > 0u};
}

constexpr std::array<std::uint32_t, 2u> drain_tail_pair(
    std::uint32_t active_sequences,
    std::uint32_t eos_finished_sequences = 0u) noexcept {
    const DrainTailPlan plan = plan_drain_tail_buckets(active_sequences, eos_finished_sequences);
    return {plan.active_bucket, plan.next_lower_bucket};
}

}  // namespace banz::dsv41_zos
