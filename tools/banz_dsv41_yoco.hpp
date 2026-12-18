// Exact YOCO (You Only Cache Once) KV retention ladder and optional approximate bounded replay helper for
// DeepSeek-V4.1-Flash-1214. Pure CPU constexpr arithmetic; never touches device state or runtime handles.
#pragma once

#include <array>
#include <cstdint>
#include <limits>

namespace banz::dsv41_yoco {

inline constexpr std::uint32_t kDefaultLayers = 40u;
inline constexpr std::uint32_t kDefaultWindowStepTokens = 128u;
inline constexpr std::uint32_t kApproxReplayMinTokens = 128u;
inline constexpr std::uint32_t kApproxReplayMaxTokens = 140u;

struct YocoLadderConfig {
    std::uint32_t num_layers = kDefaultLayers;
    std::uint32_t step_tokens = kDefaultWindowStepTokens;
};

struct YocoKvSummary {
    std::uint64_t full_kv_tokens = 0u;
    std::uint64_t retained_kv_tokens = 0u;
    std::uint64_t saved_kv_tokens = 0u;
};

// Optional approximate bounded replay (128..140 tokens). OFF by default; callers must opt in explicitly because
// capping below the exact ladder window drops earlier KV entries beyond the replay bound.
struct ApproxBoundedReplayOptions {
    bool enable_approximate_replay = false;
    std::uint32_t replay_window_tokens = kApproxReplayMinTokens;
};

struct ApproxReplayDecision {
    bool used_approximate = false;
    std::uint32_t effective_window_tokens = 0u;
    std::uint64_t retained_tokens = 0u;
};

constexpr std::uint32_t exact_layer_window(
    std::uint32_t layer_idx,
    std::uint32_t num_layers = kDefaultLayers,
    std::uint32_t step_tokens = kDefaultWindowStepTokens) noexcept {
    if (layer_idx >= num_layers) {
        return 0u;
    }
    const std::uint64_t remaining = static_cast<std::uint64_t>(num_layers - layer_idx);
    const std::uint64_t window = remaining * static_cast<std::uint64_t>(step_tokens);
    constexpr std::uint64_t kMaxU32 = std::numeric_limits<std::uint32_t>::max();
    return static_cast<std::uint32_t>(window > kMaxU32 ? kMaxU32 : window);
}

constexpr std::uint64_t retained_layer_tokens(
    std::uint32_t layer_idx,
    std::uint64_t prompt_len,
    YocoLadderConfig cfg = {}) noexcept {
    const std::uint64_t window = exact_layer_window(layer_idx, cfg.num_layers, cfg.step_tokens);
    return prompt_len < window ? prompt_len : window;
}

constexpr std::uint64_t total_retained_kv_tokens(
    std::uint64_t prompt_len,
    YocoLadderConfig cfg = {}) noexcept {
    std::uint64_t total = 0u;
    for (std::uint32_t layer = 0u; layer < cfg.num_layers; ++layer) {
        total += retained_layer_tokens(layer, prompt_len, cfg);
    }
    return total;
}

constexpr std::uint64_t total_saved_kv_tokens(
    std::uint64_t prompt_len,
    YocoLadderConfig cfg = {}) noexcept {
    const std::uint64_t full = static_cast<std::uint64_t>(cfg.num_layers) * prompt_len;
    const std::uint64_t retained = total_retained_kv_tokens(prompt_len, cfg);
    return full - retained;
}

constexpr YocoKvSummary summarize_kv_ladder(
    std::uint64_t prompt_len,
    YocoLadderConfig cfg = {}) noexcept {
    const std::uint64_t full = static_cast<std::uint64_t>(cfg.num_layers) * prompt_len;
    const std::uint64_t retained = total_retained_kv_tokens(prompt_len, cfg);
    return YocoKvSummary{full, retained, full - retained};
}

constexpr std::array<std::uint32_t, kDefaultLayers> default_exact_ladder() noexcept {
    std::array<std::uint32_t, kDefaultLayers> ladder{};
    for (std::uint32_t layer = 0u; layer < kDefaultLayers; ++layer) {
        ladder[layer] = exact_layer_window(layer, kDefaultLayers, kDefaultWindowStepTokens);
    }
    return ladder;
}

constexpr std::uint32_t clamp_approx_replay_window(std::uint32_t requested_tokens) noexcept {
    if (requested_tokens < kApproxReplayMinTokens) {
        return kApproxReplayMinTokens;
    }
    if (requested_tokens > kApproxReplayMaxTokens) {
        return kApproxReplayMaxTokens;
    }
    return requested_tokens;
}

constexpr ApproxReplayDecision resolve_approx_bounded_replay_window(
    std::uint32_t layer_idx,
    std::uint64_t prompt_len,
    ApproxBoundedReplayOptions opts = {},
    YocoLadderConfig cfg = {}) noexcept {
    const std::uint32_t exact_win = exact_layer_window(layer_idx, cfg.num_layers, cfg.step_tokens);
    if (!opts.enable_approximate_replay || exact_win == 0u) {
        const std::uint64_t retained = prompt_len < exact_win ? prompt_len : exact_win;
        return ApproxReplayDecision{false, exact_win, retained};
    }
    const std::uint32_t approx_bound = clamp_approx_replay_window(opts.replay_window_tokens);
    const std::uint32_t effective = approx_bound < exact_win ? approx_bound : exact_win;
    const std::uint64_t retained = prompt_len < effective ? prompt_len : effective;
    return ApproxReplayDecision{true, effective, retained};
}

constexpr std::uint64_t approx_total_retained_kv_tokens(
    std::uint64_t prompt_len,
    ApproxBoundedReplayOptions opts = {},
    YocoLadderConfig cfg = {}) noexcept {
    std::uint64_t total = 0u;
    for (std::uint32_t layer = 0u; layer < cfg.num_layers; ++layer) {
        total += resolve_approx_bounded_replay_window(layer, prompt_len, opts, cfg).retained_tokens;
    }
    return total;
}

}  // namespace banz::dsv41_yoco
