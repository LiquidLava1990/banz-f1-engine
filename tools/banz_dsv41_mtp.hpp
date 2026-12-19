#pragma once

// Standalone DSpark / MTP (nextn=5) draft walk, adaptive depth policy, and greedy verification helpers for
// DeepSeek-V4.1-Flash-1214. Header-only; delegates low-rank Markov stepping, speculative chain verification, and
// bucketed lane budgeting to the shared primitives in engine/include/banz/spec_verify.hpp.

#include "banz/dsv41_weights.hpp"
#include "banz/spec_verify.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::dsv41::mtp {

inline constexpr std::string_view kEnvNextN       = "BANZ_DSV41_NEXTN";
inline constexpr uint32_t         kDefaultBlock   = 5u;
inline constexpr uint32_t         kMediumBlock    = 3u;
inline constexpr uint32_t         kAutoFullSlots  = 8u;
inline constexpr uint32_t         kAutoMedSlots   = 24u;
inline constexpr int32_t          kDefaultNoiseId = 128799;
inline constexpr uint32_t         kDefaultRank    = 256u;
inline constexpr uint32_t         kDefaultWindow  = 128u;
inline constexpr uint32_t         kNumTargetLayer = 3u;

enum class MtpMode : uint8_t {
    Off = 0u,
    Fixed,
    Auto,
};

struct MtpConfig {
    MtpMode                             mode                 = MtpMode::Off;
    uint32_t                            fixed_nextn          = 0u;
    uint32_t                            block_size           = kDefaultBlock;
    int32_t                             noise_token_id       = kDefaultNoiseId;
    uint32_t                            markov_rank          = kDefaultRank;
    uint32_t                            sliding_window       = kDefaultWindow;
    uint32_t                            num_stages           = kDefaultMtpLayers;
    std::array<uint32_t, kNumTargetLayer> target_layers      = {37u, 38u, 39u};
    float                               confidence_threshold = 0.0f;
};

namespace detail {

inline std::string trim_ascii(const char* raw) {
    if (raw == nullptr) return {};
    const std::string_view sv(raw);
    size_t                 begin = 0u;
    while (begin < sv.size() && std::isspace(static_cast<unsigned char>(sv[begin])) != 0) ++begin;
    size_t end = sv.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(sv[end - 1u])) != 0) --end;
    return std::string(sv.substr(begin, end - begin));
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Greedy argmax over finite entries, lowest index on ties; -1 when no entry is finite.
// Matches banz::spec::shape_dist with SampleShape{temperature = 0}.
inline int32_t greedy_argmax_row(std::span<const float> row) noexcept {
    int32_t best_id  = -1;
    float   best_val = -std::numeric_limits<float>::infinity();
    for (size_t i = 0u; i < row.size(); ++i) {
        const float v = row[i];
        if (!std::isfinite(v)) continue;
        if (best_id < 0 || v > best_val) {
            best_val = v;
            best_id  = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

} // namespace detail

// Parses BANZ_DSV41_NEXTN:
//   nullptr / "" / "0" / "off" (any case, trimmed) -> Off, *ok = true
//   "auto" (any case, trimmed)                     -> Auto, *ok = true
//   "1".."5" (1..kDefaultBlock)                    -> Fixed(val), *ok = true
//   anything else (negative, >5, overflow, text)   -> Off, *ok = false
inline MtpConfig parse_mtp_config(const char* env_val, bool* ok = nullptr) {
    MtpConfig cfg{};
    if (ok != nullptr) *ok = true;
    const std::string trimmed = detail::trim_ascii(env_val);
    if (trimmed.empty()) return cfg;

    const std::string lower = detail::to_lower_ascii(trimmed);
    if (lower == "off") return cfg;
    if (lower == "auto") {
        cfg.mode = MtpMode::Auto;
        return cfg;
    }

    if (std::isdigit(static_cast<unsigned char>(trimmed[0])) == 0) {
        if (ok != nullptr) *ok = false;
        return cfg;
    }

    char*                    tail = nullptr;
    errno                         = 0;
    const unsigned long long val  = std::strtoull(trimmed.c_str(), &tail, 10);
    if (errno == ERANGE || tail == trimmed.c_str() || *tail != '\0') {
        if (ok != nullptr) *ok = false;
        return cfg;
    }
    if (val == 0ull) return cfg;
    if (val > static_cast<unsigned long long>(cfg.block_size)) {
        if (ok != nullptr) *ok = false;
        return cfg;
    }

    cfg.mode        = MtpMode::Fixed;
    cfg.fixed_nextn = static_cast<uint32_t>(val);
    return cfg;
}

// Convenience wrapper reading BANZ_DSV41_NEXTN from the process environment.
inline MtpConfig parse_mtp_config_from_env(bool* ok = nullptr) {
    return parse_mtp_config(std::getenv("BANZ_DSV41_NEXTN"), ok);
}

// Selects per-slot draft depth:
//   Off or active_slots == 0 -> 0
//   Fixed                    -> min(fixed_nextn, block_size)
//   Auto                     -> min(5, block_size) for 1..8 slots,
//                               min(3, block_size) for 9..24 slots,
//                               0 for > 24 slots.
constexpr uint32_t choose_draft_depth(const MtpConfig& cfg, uint32_t active_slots) noexcept {
    if (cfg.mode == MtpMode::Off || active_slots == 0u || cfg.block_size == 0u) return 0u;
    if (cfg.mode == MtpMode::Fixed) return std::min(cfg.fixed_nextn, cfg.block_size);
    if (active_slots <= kAutoFullSlots) return std::min(kDefaultBlock, cfg.block_size);
    if (active_slots <= kAutoMedSlots) return std::min(kMediumBlock, cfg.block_size);
    return 0u;
}

// Delegates per-lane verify-bucket budgeting to banz::spec::plan_lane_budget using choose_draft_depth as each lane cap.
inline spec::LanePlan plan_mtp_lane_budget(const MtpConfig& cfg, const spec::StepTimeLine& line,
                                           std::span<const double> accepts, std::span<const uint32_t> buckets) {
    if (accepts.empty()) return {};
    const uint32_t              cap = choose_draft_depth(cfg, static_cast<uint32_t>(accepts.size()));
    const std::vector<uint32_t> caps(accepts.size(), cap);
    return spec::plan_lane_budget(line, accepts, caps, buckets);
}

// Emits [anchor_token, noise_token_id, ..., noise_token_id] of exact length `depth`.
inline void build_draft_input_tokens(int32_t anchor_token, uint32_t depth, std::vector<int32_t>& out,
                                     int32_t noise_token_id = kDefaultNoiseId) {
    if (depth == 0u) {
        out.clear();
        return;
    }
    out.assign(depth, noise_token_id);
    out[0] = anchor_token;
}

struct MarkovWalkResult {
    std::vector<int32_t>          tokens;
    std::vector<spec::SparseDist> q_rows;
    bool                          stopped_on_confidence = false;
    bool                          stopped_on_eos        = false;
};

// Sequential low-rank Markov walk over per-step candidate rows [depth][k_in], supporting both greedy and
// sampled (`shape.temperature > 0`) draws via banz::spec::draw_walk so the returned q_rows feed verify_chain.
inline MarkovWalkResult sample_markov_walk_candidates(const MtpConfig& cfg, const spec::PairTables& tables,
                                                      const int32_t* cand_ids, const float* unary_logits,
                                                      uint32_t k_in, uint32_t depth, int32_t anchor_token,
                                                      const spec::SampleShape& shape, spec::DrawKey key = {},
                                                      uint64_t base_pos = 0u,
                                                      std::span<const float> confidence_probs = {},
                                                      int32_t eos_token = -1) {
    MarkovWalkResult out{};
    const uint32_t   steps = std::min(depth, cfg.block_size);
    if (steps == 0u || !tables.ready() || k_in == 0u || cand_ids == nullptr || unary_logits == nullptr) return out;

    const std::vector<float> unit_proj(tables.rank, 1.0f);
    const bool               check_conf = std::isfinite(cfg.confidence_threshold) && cfg.confidence_threshold > 0.0f;

    out.tokens.reserve(steps);
    out.q_rows.reserve(steps);
    std::vector<spec::SparseDist> step_q;
    step_q.reserve(1u);
    int32_t prev = anchor_token;

    for (uint32_t s = 0u; s < steps; ++s) {
        if (check_conf && s < confidence_probs.size()) {
            const float prob = confidence_probs[s];
            if (!std::isfinite(prob) || prob < cfg.confidence_threshold) {
                out.stopped_on_confidence = true;
                break;
            }
        }

        const spec::WalkRows row{
            cand_ids + static_cast<size_t>(s) * k_in,
            unary_logits + static_cast<size_t>(s) * k_in,
            unit_proj.data(),
            k_in,
        };
        std::array<int32_t, 1> guess{-1};
        const uint32_t drawn = spec::draw_walk(tables, row, 1u, prev, shape, key, base_pos + s, guess, step_q);
        if (drawn == 0u || guess[0] < 0 || step_q.empty()) break;

        out.tokens.push_back(guess[0]);
        out.q_rows.push_back(std::move(step_q[0]));
        prev = guess[0];

        if (eos_token >= 0 && guess[0] == eos_token) {
            out.stopped_on_eos = true;
            break;
        }
    }
    return out;
}

// Sequential greedy low-rank Markov walk over per-step candidate rows [depth][k_in], reusing banz::spec::draw_walk
// with a unit projection vector so the pair term equals dot(tables.pred[prev], tables.succ[cand]).
// Early-stops before emitting step `s` when cfg.confidence_threshold > 0 and confidence_probs[s] is below threshold
// (or non-finite). Early-stops immediately after emitting step `s` when eos_token >= 0 and draft_tok == eos_token.
inline MarkovWalkResult greedy_markov_walk_candidates(const MtpConfig& cfg, const spec::PairTables& tables,
                                                      const int32_t* cand_ids, const float* unary_logits,
                                                      uint32_t k_in, uint32_t depth, int32_t anchor_token,
                                                      std::span<const float> confidence_probs = {},
                                                      int32_t eos_token = -1, spec::DrawKey key = {},
                                                      uint64_t base_pos = 0u) {
    const spec::SampleShape greedy_shape{};
    return sample_markov_walk_candidates(cfg, tables, cand_ids, unary_logits, k_in, depth, anchor_token, greedy_shape,
                                         key, base_pos, confidence_probs, eos_token);
}

// Sequential greedy low-rank Markov walk over dense unary logits [depth][tables.vocab], reusing banz::spec::draw_walk
// with a unit projection vector. Same early-stop semantics as greedy_markov_walk_candidates.
inline MarkovWalkResult greedy_markov_walk(const MtpConfig& cfg, const spec::PairTables& tables,
                                           std::span<const float> unary_logits, uint32_t depth, int32_t anchor_token,
                                           std::span<const float> confidence_probs = {}, int32_t eos_token = -1,
                                           spec::DrawKey key = {}, uint64_t base_pos = 0u) {
    MarkovWalkResult out{};
    const uint32_t   steps = std::min(depth, cfg.block_size);
    if (steps == 0u || !tables.ready()) return out;
    const size_t vocab = tables.vocab;
    if (unary_logits.size() < static_cast<size_t>(steps) * vocab) return out;

    std::vector<int32_t> cand_ids(static_cast<size_t>(steps) * vocab);
    for (uint32_t s = 0u; s < steps; ++s) {
        int32_t* dst = cand_ids.data() + static_cast<size_t>(s) * vocab;
        for (size_t v = 0u; v < vocab; ++v) dst[v] = static_cast<int32_t>(v);
    }
    return greedy_markov_walk_candidates(cfg, tables, cand_ids.data(), unary_logits.data(), tables.vocab, steps,
                                         anchor_token, confidence_probs, eos_token, key, base_pos);
}

// Result of verifying `depth` draft tokens against `1 + depth` target rows:
//   accepted_tokens: the kept draft tokens draft[0..num_accepted - 1]
//   num_accepted:    count of kept draft tokens (0..depth)
//   bonus_token:     target token at row num_accepted (correction on rejection, extra on full accept; -1 if invalid)
//   rollback_count:  rejected draft tokens (depth - num_accepted)
// The full committed token sequence for the step is `accepted_tokens` followed by `bonus_token` (when >= 0).
struct VerifyResult {
    std::vector<int32_t> accepted_tokens;
    uint32_t             num_accepted   = 0u;
    int32_t              bonus_token    = -1;
    uint32_t             rollback_count = 0u;
};

// Verifies `draft_tokens` (length depth) against `target_logits` of shape [1 + depth][vocab_size] under greedy target
// selection, wrapping banz::spec::verify_chain. Empty `draft_q_rows` selects deterministic one-hot draft rows.
inline VerifyResult verify_draft_greedy(std::span<const int32_t> draft_tokens, std::span<const float> target_logits,
                                        uint32_t vocab_size, std::span<const spec::SparseDist> draft_q_rows = {},
                                        spec::DrawKey key = {}, uint64_t base_pos = 0u) {
    VerifyResult out{};
    const size_t depth = draft_tokens.size();
    const size_t rows  = depth + 1u;
    if (vocab_size == 0u || target_logits.size() < rows * static_cast<size_t>(vocab_size)) return out;
    if (!draft_q_rows.empty() && draft_q_rows.size() != depth) return out;

    const spec::SampleShape       greedy_shape{};
    std::vector<spec::SparseDist> p_rows(rows);
    for (size_t r = 0u; r < rows; ++r) {
        const std::span<const float> row(target_logits.data() + r * static_cast<size_t>(vocab_size), vocab_size);
        const int32_t                best_id = detail::greedy_argmax_row(row);
        if (best_id < 0) continue;
        const std::array<int32_t, 1> id_arr{best_id};
        const std::array<float, 1>   logit_arr{row[static_cast<size_t>(best_id)]};
        spec::shape_dist(id_arr, logit_arr, greedy_shape, p_rows[r]);
    }

    const spec::ChainResult res = spec::verify_chain(p_rows, draft_q_rows, draft_tokens, key, base_pos);
    out.num_accepted            = res.kept;
    out.bonus_token             = res.next;
    out.rollback_count          = static_cast<uint32_t>(depth) - res.kept;
    out.accepted_tokens.assign(draft_tokens.begin(), draft_tokens.begin() + static_cast<ptrdiff_t>(res.kept));
    return out;
}

// Zero-copy overload operating directly on per-row logit vectors starting at `first_row`.
inline VerifyResult verify_draft_greedy_rows(std::span<const int32_t> draft_tokens,
                                             const std::vector<std::vector<float>>& logits,
                                             size_t first_row,
                                             uint32_t vocab_size) {
    VerifyResult out{};
    const size_t depth = draft_tokens.size();
    const size_t rows  = depth + 1u;
    if (vocab_size == 0u || first_row + rows > logits.size()) return out;

    const spec::SampleShape       greedy_shape{};
    std::vector<spec::SparseDist> p_rows(rows);
    for (size_t r = 0u; r < rows; ++r) {
        const std::vector<float>& row_vec = logits[first_row + r];
        if (row_vec.size() != vocab_size) return out;
        const std::span<const float> row(row_vec.data(), vocab_size);
        const int32_t                best_id = detail::greedy_argmax_row(row);
        if (best_id < 0) continue;
        const std::array<int32_t, 1> id_arr{best_id};
        const std::array<float, 1>   logit_arr{row[static_cast<size_t>(best_id)]};
        spec::shape_dist(id_arr, logit_arr, greedy_shape, p_rows[r]);
    }

    const spec::ChainResult res = spec::verify_chain(p_rows, {}, draft_tokens, {}, 0u);
    out.num_accepted            = res.kept;
    out.bonus_token             = res.next;
    out.rollback_count          = static_cast<uint32_t>(depth) - res.kept;
    out.accepted_tokens.assign(draft_tokens.begin(), draft_tokens.begin() + static_cast<ptrdiff_t>(res.kept));
    return out;
}

} // namespace banz::dsv41::mtp
