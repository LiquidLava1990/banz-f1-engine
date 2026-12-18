#include "banz_dsv41_yoco.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace {

using namespace banz::dsv41_yoco;

int g_failures = 0;

void check_eq_u64(std::uint64_t got, std::uint64_t want, const char* label) {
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

void test_exact_ladder_40_layers() {
    static_assert(exact_layer_window(0u) == 5120u);
    static_assert(exact_layer_window(39u) == 128u);
    static_assert(exact_layer_window(40u) == 0u);

    const auto ladder = default_exact_ladder();
    for (std::uint32_t j = 0u; j < 40u; ++j) {
        const std::uint32_t expected = 128u * (40u - j);
        check_eq_u64(exact_layer_window(j), expected, "exact_layer_window");
        check_eq_u64(ladder[j], expected, "default_exact_ladder");
    }
    check_eq_u64(exact_layer_window(40u), 0u, "oob_40");
    check_eq_u64(exact_layer_window(999u), 0u, "oob_999");
    check_eq_u64(exact_layer_window(0u, 0u, 128u), 0u, "zero_layers");
}

void test_prompt_clamping_and_totals() {
    // Sum of 128 * (40 - j) for j=0..39 is 128 * (40 * 41 / 2) = 128 * 820 = 104960.
    constexpr std::uint64_t kFullLadderSum = 104960u;

    const auto s0 = summarize_kv_ladder(0u);
    check_eq_u64(s0.full_kv_tokens, 0u, "p0_full");
    check_eq_u64(s0.retained_kv_tokens, 0u, "p0_retained");
    check_eq_u64(s0.saved_kv_tokens, 0u, "p0_saved");

    // Prompt <= 128: every layer retains full prompt; zero saved.
    const auto s64 = summarize_kv_ladder(64u);
    check_eq_u64(s64.full_kv_tokens, 40u * 64u, "p64_full");
    check_eq_u64(s64.retained_kv_tokens, 40u * 64u, "p64_retained");
    check_eq_u64(s64.saved_kv_tokens, 0u, "p64_saved");

    // Prompt = 256: layer 39 clamped to 128; layers 0..38 retain 256 -> saved = 128.
    check_eq_u64(retained_layer_tokens(39u, 256u), 128u, "p256_l39");
    check_eq_u64(retained_layer_tokens(38u, 256u), 256u, "p256_l38");
    check_eq_u64(total_saved_kv_tokens(256u), 128u, "p256_saved");

    // Prompt >= 5120: every layer capped by its exact ladder window.
    const auto s8k = summarize_kv_ladder(8192u);
    check_eq_u64(s8k.full_kv_tokens, 40u * 8192u, "p8k_full");
    check_eq_u64(s8k.retained_kv_tokens, kFullLadderSum, "p8k_retained");
    check_eq_u64(s8k.saved_kv_tokens, 40u * 8192u - kFullLadderSum, "p8k_saved");
    check_eq_u64(total_retained_kv_tokens(8192u), kFullLadderSum, "p8k_total_fn");
}

void test_approx_bounded_replay_defaults_off_and_clamps() {
    constexpr ApproxBoundedReplayOptions kDefaultOpts{};
    static_assert(!kDefaultOpts.enable_approximate_replay);

    // Default (OFF) matches exact ladder identically.
    const auto off_dec = resolve_approx_bounded_replay_window(0u, 8192u);
    check_eq_bool(off_dec.used_approximate, false, "off_flag");
    check_eq_u64(off_dec.effective_window_tokens, 5120u, "off_win");
    check_eq_u64(off_dec.retained_tokens, 5120u, "off_retained");
    check_eq_u64(approx_total_retained_kv_tokens(8192u), 104960u, "off_total");

    // Explicit opt-in clamps requested replay bound into [128, 140].
    check_eq_u64(clamp_approx_replay_window(0u), 128u, "clamp_0");
    check_eq_u64(clamp_approx_replay_window(127u), 128u, "clamp_127");
    check_eq_u64(clamp_approx_replay_window(134u), 134u, "clamp_134");
    check_eq_u64(clamp_approx_replay_window(140u), 140u, "clamp_140");
    check_eq_u64(clamp_approx_replay_window(512u), 140u, "clamp_512");

    const ApproxBoundedReplayOptions on_140{true, 140u};
    const auto d0 = resolve_approx_bounded_replay_window(0u, 8192u, on_140);
    check_eq_bool(d0.used_approximate, true, "on140_l0_flag");
    check_eq_u64(d0.effective_window_tokens, 140u, "on140_l0_win");
    check_eq_u64(d0.retained_tokens, 140u, "on140_l0_ret");

    // Layer 39 exact window is 128, so approximate replay never exceeds exact window.
    const auto d39 = resolve_approx_bounded_replay_window(39u, 8192u, on_140);
    check_eq_bool(d39.used_approximate, true, "on140_l39_flag");
    check_eq_u64(d39.effective_window_tokens, 128u, "on140_l39_win");
    check_eq_u64(approx_total_retained_kv_tokens(8192u, on_140), 39u * 140u + 128u, "on140_total");

    // Short prompt clamps retained_tokens even with approximate replay enabled.
    const auto d_short = resolve_approx_bounded_replay_window(0u, 50u, on_140);
    check_eq_u64(d_short.retained_tokens, 50u, "on140_short");

    // Out-of-range layer stays disabled and zero.
    const auto d_oob = resolve_approx_bounded_replay_window(40u, 8192u, on_140);
    check_eq_bool(d_oob.used_approximate, false, "on140_oob_flag");
    check_eq_u64(d_oob.effective_window_tokens, 0u, "on140_oob_win");
}

}  // namespace

int main() {
    test_exact_ladder_40_layers();
    test_prompt_clamping_and_totals();
    test_approx_bounded_replay_defaults_off_and_clamps();
    if (g_failures != 0) {
        std::cerr << "test_dsv41_yoco: " << g_failures << " failure(s)\n";
        return EXIT_FAILURE;
    }
    std::cout << "test_dsv41_yoco: PASS (all assertions ok)\n";
    return EXIT_SUCCESS;
}
