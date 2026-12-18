#include "banz/dsv41_adaptive_zos.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace {

using namespace banz::dsv41_zos;

int g_failures = 0;

void check_eq_u32(std::uint32_t got, std::uint32_t want, const char* label) {
    if (got != want) {
        std::cerr << "FAIL [" << label << "]: got " << got << ", want " << want << "\n";
        ++g_failures;
    }
}

void check_eq_bool(bool got, bool want, const char* label) {
    if (got != want) {
        std::cerr << "FAIL [" << label << "]: got " << got << ", want " << want << "\n";
        ++g_failures;
    }
}

void test_adaptive_zos_policy() {
    static_assert(!should_enable_zos(StepPhase::kDecode, 0u));
    static_assert(should_enable_zos(StepPhase::kDecode, 1u));
    static_assert(should_enable_zos(StepPhase::kDecode, 8u));
    static_assert(!should_enable_zos(StepPhase::kDecode, 9u));
    static_assert(!should_enable_zos(StepPhase::kPrefill, 4u));

    check_eq_u32(static_cast<std::uint32_t>(evaluate_zos(StepPhase::kDecode, 0u).reason),
                 static_cast<std::uint32_t>(ZosReason::kEmptyBatch), "decode_c0_reason");

    for (std::uint32_t c = 1u; c <= 8u; ++c) {
        const auto dec = evaluate_zos(StepPhase::kDecode, c);
        check_eq_bool(dec.zero_overhead_sync, true, "decode_c1_c8_on");
        check_eq_u32(static_cast<std::uint32_t>(dec.reason),
                     static_cast<std::uint32_t>(ZosReason::kEnabledDecode), "decode_c1_c8_reason");
    }
    for (std::uint32_t c : {9u, 16u, 32u, 64u, 128u}) {
        const auto dec = evaluate_zos(StepPhase::kDecode, c);
        check_eq_bool(dec.zero_overhead_sync, false, "decode_high_c_off");
        check_eq_u32(static_cast<std::uint32_t>(dec.reason),
                     static_cast<std::uint32_t>(ZosReason::kHighConcurrency), "decode_high_c_reason");
    }
    for (std::uint32_t c : {0u, 1u, 4u, 8u, 32u}) {
        const auto dec = evaluate_zos(StepPhase::kPrefill, c);
        check_eq_bool(dec.zero_overhead_sync, false, "prefill_off");
        check_eq_u32(static_cast<std::uint32_t>(dec.reason),
                     static_cast<std::uint32_t>(ZosReason::kPrefillPhase), "prefill_reason");
    }

    AdaptiveZosPolicy disabled{};
    disabled.enabled = false;
    check_eq_bool(should_enable_zos(StepPhase::kDecode, 4u, disabled), false, "policy_disabled");
    check_eq_u32(static_cast<std::uint32_t>(evaluate_zos(StepPhase::kDecode, 4u, disabled).reason),
                 static_cast<std::uint32_t>(ZosReason::kPolicyDisabled), "policy_disabled_reason");
}

void test_drain_tail_bucket_mapping() {
    struct Case {
        std::uint32_t live;
        std::uint32_t active;
        std::uint32_t lower;
        bool has_pair;
    };
    constexpr Case kCases[] = {
        {1u, 1u, 0u, false},
        {2u, 4u, 1u, true},
        {4u, 4u, 1u, true},
        {5u, 8u, 4u, true},
        {8u, 8u, 4u, true},
        {9u, 16u, 8u, true},
        {16u, 16u, 8u, true},
        {17u, 24u, 16u, true},
        {24u, 24u, 16u, true},
        {25u, 32u, 24u, true},
        {32u, 32u, 24u, true},
        {40u, 32u, 24u, true},
    };
    for (const Case& tc : kCases) {
        const auto plan = plan_drain_tail_buckets(tc.live);
        check_eq_bool(plan.is_empty, false, "not_empty");
        check_eq_u32(plan.effective_sequences, tc.live, "effective");
        check_eq_u32(plan.active_bucket, tc.active, "active_bucket");
        check_eq_u32(plan.next_lower_bucket, tc.lower, "next_lower_bucket");
        check_eq_bool(plan.has_prewarm_pair, tc.has_pair, "has_pair");

        const auto pair = drain_tail_pair(tc.live);
        check_eq_u32(pair[0], tc.active, "pair_active");
        check_eq_u32(pair[1], tc.lower, "pair_lower");
    }
}

void test_empty_and_eos_safety() {
    const auto empty = plan_drain_tail_buckets(0u, 0u);
    check_eq_bool(empty.is_empty, true, "empty_flag");
    check_eq_u32(empty.active_bucket, 0u, "empty_active");
    check_eq_u32(empty.next_lower_bucket, 0u, "empty_lower");
    check_eq_bool(empty.has_prewarm_pair, false, "empty_pair");

    const auto all_eos = plan_drain_tail_buckets(8u, 8u);
    check_eq_bool(all_eos.is_empty, true, "all_eos_flag");
    check_eq_u32(all_eos.active_bucket, 0u, "all_eos_active");
    check_eq_u32(all_eos.next_lower_bucket, 0u, "all_eos_lower");

    // Over-reported EOS must not underflow uint32_t.
    const auto over_eos = plan_drain_tail_buckets(4u, 10u);
    check_eq_bool(over_eos.is_empty, true, "over_eos_flag");
    check_eq_u32(over_eos.effective_sequences, 0u, "over_eos_eff");

    // Partial EOS drops bucket from 16 to 8 and pre-warms 4.
    const auto partial = plan_drain_tail_buckets(10u, 3u);
    check_eq_bool(partial.is_empty, false, "partial_not_empty");
    check_eq_u32(partial.effective_sequences, 7u, "partial_eff");
    check_eq_u32(partial.active_bucket, 8u, "partial_active");
    check_eq_u32(partial.next_lower_bucket, 4u, "partial_lower");
    check_eq_bool(partial.has_prewarm_pair, true, "partial_pair");
}

}  // namespace

int main() {
    test_adaptive_zos_policy();
    test_drain_tail_bucket_mapping();
    test_empty_and_eos_safety();
    if (g_failures != 0) {
        std::cerr << "test_dsv41_adaptive_zos: " << g_failures << " failure(s)\n";
        return EXIT_FAILURE;
    }
    std::cout << "test_dsv41_adaptive_zos: PASS (all assertions ok)\n";
    return EXIT_SUCCESS;
}
