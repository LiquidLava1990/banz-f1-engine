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
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace banz::dsv41::mtp {

inline constexpr std::string_view kEnvNextN           = "BANZ_DSV41_NEXTN";
inline constexpr std::string_view kEnvMtpTree         = "BANZ_DSV41_MTP_TREE";
inline constexpr std::string_view kEnvMtpTreeSplitP   = "BANZ_DSV41_MTP_TREE_SPLIT_P";
inline constexpr std::string_view kEnvMtpTreeMinP2    = "BANZ_DSV41_MTP_TREE_MIN_P2";
inline constexpr std::string_view kEnvMtpTreeMaxRows  = "BANZ_DSV41_MTP_TREE_MAX_ROWS";
inline constexpr std::string_view kEnvMtpConfGate          = "BANZ_DSV41_MTP_CONF_GATE";
inline constexpr std::string_view kEnvMtpConfMinP          = "BANZ_DSV41_MTP_CONF_MIN_P";
inline constexpr std::string_view kEnvMtpHighBatchBlock    = "BANZ_DSV41_MTP_HIGH_BATCH_BLOCK";
inline constexpr std::string_view kEnvMtpHighBatchMinSlots = "BANZ_DSV41_MTP_HIGH_BATCH_MIN_SLOTS";
inline constexpr uint32_t         kDefaultBlock            = 5u;
inline constexpr uint32_t         kMediumBlock             = 3u;
inline constexpr uint32_t         kDefaultHighBatchBlock    = kMediumBlock;
inline constexpr uint32_t         kDefaultHighBatchMinSlots = 17u;
inline constexpr uint32_t         kMinHighBatchMinSlots     = 2u;
inline constexpr uint32_t         kMaxHighBatchMinSlots     = 64u;
inline constexpr uint32_t         kAutoFullSlots           = 8u;
inline constexpr uint32_t         kAutoMedSlots            = 24u;
inline constexpr int32_t          kDefaultNoiseId     = 128799;
inline constexpr uint32_t         kDefaultRank        = 256u;
inline constexpr uint32_t         kDefaultWindow      = 128u;
inline constexpr uint32_t         kNumTargetLayer     = 3u;
inline constexpr float            kDefaultTreeSplitP  = 0.65f;
inline constexpr float            kDefaultTreeMinP2   = 0.15f;
inline constexpr float            kDefaultTreeMinP2Large = 0.08f;
inline constexpr float            kDefaultConfMinP    = 0.12f;
inline constexpr float            kDefaultConfHighP   = 0.35f;
inline constexpr uint32_t         kDefaultTreeMaxRows = 6u;
inline constexpr uint32_t         kMaxTreeNodes       = 16u;
inline constexpr uint32_t         kMaxTreeDrafts      = kMaxTreeNodes - 1u;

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
    bool                                tree_enabled         = false;
    float                               tree_split_p         = kDefaultTreeSplitP;
    float                               tree_min_p2          = kDefaultTreeMinP2;
    uint32_t                            tree_max_rows        = kDefaultTreeMaxRows;
    bool                                conf_gate            = false;
    float                               conf_min_p           = kDefaultConfMinP;
    float                               conf_high_p          = kDefaultConfHighP;
    uint32_t                            high_batch_block     = kDefaultHighBatchBlock;
    uint32_t                            high_batch_min_slots = kDefaultHighBatchMinSlots;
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

inline float dot_f32_scalar(const float* a, const float* b, uint32_t n) noexcept {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        s0 += a[i + 0u] * b[i + 0u];
        s1 += a[i + 1u] * b[i + 1u];
        s2 += a[i + 2u] * b[i + 2u];
        s3 += a[i + 3u] * b[i + 3u];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,fma")))
inline float dot_f32_avx512(const float* a, const float* b, uint32_t n) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    uint32_t i  = 0u;
    for (; i + 64u <= n; i += 64u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 0u), _mm512_loadu_ps(b + i + 0u), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32u), _mm512_loadu_ps(b + i + 32u), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48u), _mm512_loadu_ps(b + i + 48u), acc3);
    }
    acc0 = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(acc0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx2,fma")))
inline float dot_f32_avx2(const float* a, const float* b, uint32_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    uint32_t i  = 0u;
    for (; i + 32u <= n; i += 32u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0u), _mm256_loadu_ps(b + i + 0u), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16u), _mm256_loadu_ps(b + i + 16u), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24u), _mm256_loadu_ps(b + i + 24u), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    const __m128 lo  = _mm256_castps256_ps128(acc0);
    const __m128 hi  = _mm256_extractf128_ps(acc0, 1);
    __m128       v4  = _mm_add_ps(lo, hi);
    __m128       sh  = _mm_movehdup_ps(v4);
    v4               = _mm_add_ps(v4, sh);
    sh               = _mm_movehl_ps(sh, v4);
    float        sum = _mm_cvtss_f32(_mm_add_ss(v4, sh));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
#endif

using DotF32Fn = float (*)(const float*, const float*, uint32_t) noexcept;

inline DotF32Fn select_dot_f32() noexcept {
    static const DotF32Fn fn = []() noexcept -> DotF32Fn {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) return &dot_f32_avx512;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return &dot_f32_avx2;
#endif
        return &dot_f32_scalar;
    }();
    return fn;
}

inline void prefetch_markov_row(const spec::PairTables& t, int32_t cand) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    if (!t.has(cand)) return;
    const char*  p     = reinterpret_cast<const char*>(t.succ + static_cast<size_t>(cand) * t.rank);
    const size_t bytes = static_cast<size_t>(t.rank) * sizeof(float);
    for (size_t off = 0u; off < bytes; off += 64u) __builtin_prefetch(p + off, 0, 1);
#else
    (void)t;
    (void)cand;
#endif
}

inline bool parse_bool_flag(const char* raw, bool default_val) noexcept {
    const std::string lower = to_lower_ascii(trim_ascii(raw));
    if (lower.empty()) return default_val;
    if (lower == "1" || lower == "true" || lower == "on" || lower == "yes") return true;
    if (lower == "0" || lower == "false" || lower == "off" || lower == "no") return false;
    return default_val;
}

inline float parse_unit_prob(const char* raw, float default_val) noexcept {
    const std::string s = trim_ascii(raw);
    if (s.empty()) return default_val;
    char*       end = nullptr;
    errno           = 0;
    const float val = std::strtof(s.c_str(), &end);
    if (errno == ERANGE || end == s.c_str() || *end != '\0' || !std::isfinite(val)) return default_val;
    if (val <= 0.0f || val >= 1.0f) return default_val;
    return val;
}

// Exact softmax top-1 and top-2 over a candidate row (ignoring non-finite entries and invalid ids).
struct Top2Softmax {
    int32_t id1   = -1;
    int32_t id2   = -1;
    float   z1    = -std::numeric_limits<float>::infinity();
    float   z2    = -std::numeric_limits<float>::infinity();
    float   p1    = 0.0f;
    float   p2    = 0.0f;
    bool    valid = false;
};

inline Top2Softmax compute_top2_softmax(const int32_t* ids, const float* scores, uint32_t k_in,
                                        const spec::PairTables& tables) noexcept {
    Top2Softmax out{};
    for (uint32_t k = 0u; k < k_in; ++k) {
        const int32_t cid = ids[k];
        if (!tables.has(cid)) continue;
        const float z = scores[k];
        if (!std::isfinite(z)) continue;
        if (!out.valid || z > out.z1 || (z == out.z1 && cid < out.id1)) {
            if (out.valid && cid != out.id1) {
                out.id2 = out.id1;
                out.z2  = out.z1;
            }
            out.id1   = cid;
            out.z1    = z;
            out.valid = true;
        } else if (cid != out.id1 && (out.id2 < 0 || z > out.z2 || (z == out.z2 && cid < out.id2))) {
            out.id2 = cid;
            out.z2  = z;
        }
    }
    if (!out.valid) return out;
    double denom = 0.0;
    for (uint32_t k = 0u; k < k_in; ++k) {
        const int32_t cid = ids[k];
        if (!tables.has(cid)) continue;
        const float z = scores[k];
        if (!std::isfinite(z)) continue;
        denom += std::exp(static_cast<double>(z) - static_cast<double>(out.z1));
    }
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        out.p1 = 1.0f;
        out.p2 = 0.0f;
        return out;
    }
    out.p1 = static_cast<float>(1.0 / denom);
    if (out.id2 >= 0) {
        out.p2 = static_cast<float>(std::exp(static_cast<double>(out.z2) - static_cast<double>(out.z1)) / denom);
    }
    return out;
}

// Exact softmax top-K (up to K=4) distinct valid candidates in descending (score, -id) order.
template <uint32_t K>
struct TopKSoftmax {
    std::array<int32_t, K> ids{};
    std::array<float, K>   zs{};
    std::array<float, K>   probs{};
    uint32_t               count = 0u;
};

template <uint32_t K = 4u>
inline TopKSoftmax<K> compute_topk_softmax(const int32_t* ids, const float* scores, uint32_t k_in,
                                           const spec::PairTables& tables) noexcept {
    TopKSoftmax<K> out{};
    out.ids.fill(-1);
    out.zs.fill(-std::numeric_limits<float>::infinity());
    out.probs.fill(0.0f);
    for (uint32_t k = 0u; k < k_in; ++k) {
        const int32_t cid = ids[k];
        if (!tables.has(cid)) continue;
        const float z = scores[k];
        if (!std::isfinite(z)) continue;
        bool dup = false;
        for (uint32_t i = 0u; i < out.count; ++i) {
            if (out.ids[i] == cid) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        uint32_t pos = out.count;
        while (pos > 0u &&
               (z > out.zs[pos - 1u] || (z == out.zs[pos - 1u] && cid < out.ids[pos - 1u]))) {
            if (pos < K) {
                out.ids[pos] = out.ids[pos - 1u];
                out.zs[pos]  = out.zs[pos - 1u];
            }
            --pos;
        }
        if (pos < K) {
            out.ids[pos] = cid;
            out.zs[pos]  = z;
            if (out.count < K) ++out.count;
        }
    }
    if (out.count == 0u) return out;
    const double z_max = static_cast<double>(out.zs[0]);
    double       denom = 0.0;
    for (uint32_t k = 0u; k < k_in; ++k) {
        const int32_t cid = ids[k];
        if (!tables.has(cid)) continue;
        const float z = scores[k];
        if (!std::isfinite(z)) continue;
        denom += std::exp(static_cast<double>(z) - z_max);
    }
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        out.probs[0] = 1.0f;
        return out;
    }
    for (uint32_t i = 0u; i < out.count; ++i) {
        out.probs[i] = static_cast<float>(std::exp(static_cast<double>(out.zs[i]) - z_max) / denom);
    }
    return out;
}

inline void score_markov_row(const spec::PairTables& tables, const int32_t* ids, const float* unary, uint32_t k_in,
                             int32_t prev, DotF32Fn dot_fn, float* score_out) noexcept {
    constexpr uint32_t kPrefetch = 8u;
    const uint32_t     rank      = tables.rank;
    const bool         has_prev  = tables.has(prev);
    const float*       pr        = has_prev ? (tables.pred + static_cast<size_t>(prev) * rank) : nullptr;
    if (has_prev) {
        const uint32_t pre_lim = std::min(k_in, kPrefetch);
        for (uint32_t p = 0u; p < pre_lim; ++p) prefetch_markov_row(tables, ids[p]);
    }
    for (uint32_t k = 0u; k < k_in; ++k) {
        if (has_prev && k + kPrefetch < k_in) prefetch_markov_row(tables, ids[k + kPrefetch]);
        const int32_t cid = ids[k];
        if (!tables.has(cid)) {
            score_out[k] = -std::numeric_limits<float>::infinity();
        } else {
            const float pair = has_prev ? dot_fn(pr, tables.succ + static_cast<size_t>(cid) * rank, rank) : 0.0f;
            score_out[k]     = unary[k] + pair;
        }
    }
}

// Residual renormalization after removing token `drop_tok` (used by lossless multi-child tree verification).
inline void residual_drop_token(spec::SparseDist& d, int32_t drop_tok) noexcept {
    double keep_sum = 0.0;
    for (size_t i = 0u; i < d.ids.size() && i < d.probs.size(); ++i) {
        if (d.ids[i] == drop_tok) {
            d.probs[i] = 0.0;
        } else if (d.probs[i] > 0.0) {
            keep_sum += d.probs[i];
        }
    }
    if (keep_sum > 0.0) {
        const double inv = 1.0 / keep_sum;
        for (double& p : d.probs) p *= inv;
    } else {
        d.clear();
    }
}

inline void residual_sub_dist(const spec::SparseDist& p, const spec::SparseDist& q, spec::SparseDist& out) {
    out.clear();
    double sum = 0.0;
    out.ids.reserve(p.ids.size());
    out.probs.reserve(p.probs.size());
    for (size_t i = 0u; i < p.ids.size() && i < p.probs.size(); ++i) {
        const double rem = p.probs[i] - q.prob_of(p.ids[i]);
        if (rem > 0.0) {
            out.ids.push_back(p.ids[i]);
            out.probs.push_back(rem);
            sum += rem;
        }
    }
    if (sum > 0.0) {
        const double inv = 1.0 / sum;
        for (double& v : out.probs) v *= inv;
    } else {
        out.clear();
    }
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

// Populates tree drafting & confidence-gate policy knobs from process environment variables.
inline void apply_mtp_policy_env(MtpConfig& cfg) noexcept {
    cfg.tree_enabled  = detail::parse_bool_flag(std::getenv(kEnvMtpTree.data()), false);
    cfg.tree_split_p  = detail::parse_unit_prob(std::getenv(kEnvMtpTreeSplitP.data()), kDefaultTreeSplitP);
    cfg.tree_max_rows = kDefaultTreeMaxRows;
    if (const char* raw_rows = std::getenv(kEnvMtpTreeMaxRows.data())) {
        const std::string trimmed = detail::trim_ascii(raw_rows);
        if (!trimmed.empty() && std::isdigit(static_cast<unsigned char>(trimmed[0])) != 0) {
            char*                    end = nullptr;
            errno                        = 0;
            const unsigned long long val = std::strtoull(trimmed.c_str(), &end, 10);
            if (errno != ERANGE && end != trimmed.c_str() && *end == '\0' && val >= 3ull &&
                val <= static_cast<unsigned long long>(kMaxTreeNodes)) {
                cfg.tree_max_rows = static_cast<uint32_t>(val);
            }
        }
    }
    const float default_min_p2 = (cfg.tree_max_rows > 8u) ? kDefaultTreeMinP2Large : kDefaultTreeMinP2;
    cfg.tree_min_p2 = detail::parse_unit_prob(std::getenv(kEnvMtpTreeMinP2.data()), default_min_p2);
    cfg.conf_gate            = detail::parse_bool_flag(std::getenv(kEnvMtpConfGate.data()), false);
    cfg.conf_min_p           = detail::parse_unit_prob(std::getenv(kEnvMtpConfMinP.data()), kDefaultConfMinP);
    cfg.high_batch_block     = kDefaultHighBatchBlock;
    if (const char* raw_hb = std::getenv(kEnvMtpHighBatchBlock.data())) {
        const std::string trimmed = detail::trim_ascii(raw_hb);
        if (!trimmed.empty() && std::isdigit(static_cast<unsigned char>(trimmed[0])) != 0) {
            char*                    end = nullptr;
            errno                        = 0;
            const unsigned long long val = std::strtoull(trimmed.c_str(), &end, 10);
            if (errno != ERANGE && end != trimmed.c_str() && *end == '\0' && val >= 1ull &&
                val <= static_cast<unsigned long long>(kDefaultBlock)) {
                cfg.high_batch_block = static_cast<uint32_t>(val);
            }
        }
    }
    cfg.high_batch_min_slots = kDefaultHighBatchMinSlots;
    if (const char* raw_ms = std::getenv(kEnvMtpHighBatchMinSlots.data())) {
        const std::string trimmed = detail::trim_ascii(raw_ms);
        if (!trimmed.empty() && std::isdigit(static_cast<unsigned char>(trimmed[0])) != 0) {
            char*                    end = nullptr;
            errno                        = 0;
            const unsigned long long val = std::strtoull(trimmed.c_str(), &end, 10);
            if (errno != ERANGE && end != trimmed.c_str() && *end == '\0' &&
                val >= static_cast<unsigned long long>(kMinHighBatchMinSlots) &&
                val <= static_cast<unsigned long long>(kMaxHighBatchMinSlots)) {
                cfg.high_batch_min_slots = static_cast<uint32_t>(val);
            }
        }
    }
}

// Convenience wrapper reading BANZ_DSV41_NEXTN and optional tree/confidence env vars from the process environment.
inline MtpConfig parse_mtp_config_from_env(bool* ok = nullptr) {
    MtpConfig cfg = parse_mtp_config(std::getenv("BANZ_DSV41_NEXTN"), ok);
    apply_mtp_policy_env(cfg);
    return cfg;
}

// Selects per-slot draft depth:
//   Off or active_slots == 0 -> 0
//   Fixed                    -> min(fixed_nextn, block_size)
//   Auto                     -> 0 for > 24 slots,
//                               min(block_size, high_batch_block) when active_slots >= high_batch_min_slots,
//                               min(5, block_size) for 1..8 slots,
//                               min(3, block_size) for 9..24 slots.
constexpr uint32_t choose_draft_depth(const MtpConfig& cfg, uint32_t active_slots) noexcept {
    if (cfg.mode == MtpMode::Off || active_slots == 0u || cfg.block_size == 0u) return 0u;
    if (cfg.mode == MtpMode::Fixed) return std::min(cfg.fixed_nextn, cfg.block_size);
    if (active_slots > kAutoMedSlots) return 0u;
    if (active_slots >= cfg.high_batch_min_slots && cfg.high_batch_block > 0u) {
        return std::min(cfg.block_size, cfg.high_batch_block);
    }
    if (active_slots <= kAutoFullSlots) return std::min(kDefaultBlock, cfg.block_size);
    return std::min(kMediumBlock, cfg.block_size);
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
    std::vector<float>            step_p1;
    std::vector<float>            step_p2;
    std::vector<int32_t>          step_top2_ids;
    std::vector<float>            cum_probs;
    bool                          stopped_on_confidence = false;
    bool                          stopped_on_eos        = false;
};

// Sequential low-rank Markov walk over per-step candidate rows [depth][k_in], supporting both greedy and
// sampled (`shape.temperature > 0`) draws with runtime-dispatched AVX-512F/AVX2 FMA dot products, deep
// prefetching over `tables.succ`, and exact per-step softmax `(p1, p2)` + cumulative probability tracking.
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

    const bool            check_conf = std::isfinite(cfg.confidence_threshold) && cfg.confidence_threshold > 0.0f;
    const bool            greedy     = shape.greedy();
    const uint32_t        rank       = tables.rank;
    const detail::DotF32Fn dot_fn    = (rank >= 16u) ? detail::select_dot_f32() : &detail::dot_f32_scalar;

    thread_local std::vector<float> score;
    if (score.size() < k_in) score.resize(k_in);

    out.tokens.reserve(steps);
    out.q_rows.reserve(steps);
    out.step_p1.reserve(steps);
    out.step_p2.reserve(steps);
    out.step_top2_ids.reserve(steps);
    out.cum_probs.reserve(steps);
    int32_t prev  = anchor_token;
    double  p_cum = 1.0;

    for (uint32_t s = 0u; s < steps; ++s) {
        if (check_conf && s < confidence_probs.size()) {
            const float prob = confidence_probs[s];
            if (!std::isfinite(prob) || prob < cfg.confidence_threshold) {
                out.stopped_on_confidence = true;
                break;
            }
        }

        const int32_t* ids   = cand_ids + static_cast<size_t>(s) * k_in;
        const float*   unary = unary_logits + static_cast<size_t>(s) * k_in;
        detail::score_markov_row(tables, ids, unary, k_in, prev, dot_fn, score.data());
        const detail::Top2Softmax t2 = detail::compute_top2_softmax(ids, score.data(), k_in, tables);
        if (!t2.valid || t2.id1 < 0) break;

        int32_t          picked = -1;
        spec::SparseDist q;
        double           step_prob = static_cast<double>(t2.p1);
        if (greedy) {
            picked = t2.id1;
            q.ids.push_back(picked);
            q.probs.push_back(1.0);
        } else {
            spec::shape_dist(std::span<const int32_t>(ids, k_in), std::span<const float>(score.data(), k_in), shape, q);
            picked = spec::draw_from(q, spec::lane_uniforms(key, base_pos + s, spec::DrawStream::kDraft).a);
            if (picked < 0) break;
            const double qp = q.prob_of(picked);
            if (qp > 0.0 && std::isfinite(qp)) step_prob = qp;
        }

        const double next_cum = p_cum * step_prob;
        if (cfg.conf_gate && s >= 1u && next_cum < static_cast<double>(cfg.conf_min_p)) {
            out.stopped_on_confidence = true;
            break;
        }
        p_cum = next_cum;

        out.tokens.push_back(picked);
        out.q_rows.push_back(std::move(q));
        out.step_p1.push_back(t2.p1);
        out.step_p2.push_back(t2.p2);
        out.step_top2_ids.push_back(t2.id2);
        out.cum_probs.push_back(static_cast<float>(p_cum));

        prev = picked;
        if (eos_token >= 0 && picked == eos_token) {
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

// ---- Confidence-Guided Speculative Tree Drafting (BANZ_DSV41_MTP_TREE=1) ----

enum class TreeSplitKind : uint8_t {
    Linear = 0u, // High confidence: single linear chain (fits in b=6)
    Depth0,      // Split at root (depth 0): fits in b=6 or b=8
    Depth1,      // Split after node 1 (depth 1): fits in b=6 or b=8
    Priority,    // Multi-split best-first probability-priority DAG tree (up to 16 nodes: b=12 / b=16)
};

struct TreeNode {
    int32_t  token     = -1;  // token ID fed at this verify row (node 0 == anchor)
    int32_t  parent    = -1;  // parent node index (-1 for root node 0)
    uint32_t depth     = 0u;  // logical tree depth (0 for root, 1..5 for drafts)
    uint16_t tree_mask = 0u;  // bit j == 1 iff node j is an ancestor of this node or j == this node (j in 0..15)
};

// Packs 16-node speculative tree metadata into `int32_t seq_meta[2]` (bits [0..19], strictly positive,
// matching `kernels/src/mla_dsa_attn_decode_bf16.c` 16-bit tree mask extraction bit-for-bit).
inline constexpr uint32_t pack_tree_meta(uint32_t node_idx, uint16_t mask16) noexcept {
    return ((node_idx & 0xFu) << 16u) | static_cast<uint32_t>(mask16 & 0xFFFFu);
}

struct DraftTree {
    TreeSplitKind                 kind = TreeSplitKind::Linear;
    std::vector<TreeNode>         nodes;       // nodes[0] is root anchor; size <= kMaxTreeNodes (16)
    std::vector<spec::SparseDist> q_rows;      // aligned with `nodes` (q_rows[0] empty)
    std::vector<uint32_t>         meta_words;  // packed seq_meta[2] word per node
    float                         root_p1 = 0.0f;
    float                         root_p2 = 0.0f;
    float                         d1_p1   = 0.0f;
    float                         d1_p2   = 0.0f;

    bool     branched() const noexcept { return kind != TreeSplitKind::Linear && nodes.size() > 1u; }
    uint32_t num_nodes() const noexcept { return static_cast<uint32_t>(nodes.size()); }
    uint32_t num_drafts() const noexcept { return nodes.size() > 1u ? static_cast<uint32_t>(nodes.size() - 1u) : 0u; }
};

// Recomputes exact 16-bit ancestor masks (bit j == 1 iff j is an ancestor of r or j == r) and packed seq_meta[2] words.
inline void compute_tree_masks(DraftTree& tree) {
    const size_t n = std::min<size_t>(tree.nodes.size(), kMaxTreeNodes);
    tree.meta_words.assign(n, 0u);
    for (size_t r = 0u; r < n; ++r) {
        uint16_t mask = 0u;
        int32_t  cur  = static_cast<int32_t>(r);
        for (uint32_t guard = 0u; cur >= 0 && static_cast<size_t>(cur) < n && guard < kMaxTreeNodes; ++guard) {
            mask = static_cast<uint16_t>(mask | static_cast<uint16_t>(1u << static_cast<uint32_t>(cur)));
            cur  = tree.nodes[static_cast<size_t>(cur)].parent;
        }
        tree.nodes[r].tree_mask = mask;
        tree.meta_words[r]      = pack_tree_meta(static_cast<uint32_t>(r), mask);
    }
}

// Builds either:
//   - a multi-branch best-first probability-priority DAG tree (up to 16 nodes when `cfg.tree_enabled` and
//     `max_draft_nodes > 7u`, e.g. `tree_max_rows = 12..16`),
//   - a legacy single-split 6/8-node speculative tree (`Depth0` or `Depth1` when `max_draft_nodes <= 7u`), or
//   - a high-confidence linear chain (`Linear`, stays in b=6).
inline DraftTree build_draft_tree_candidates(const MtpConfig& cfg, const spec::PairTables& tables,
                                             const int32_t* cand_ids, const float* unary_logits,
                                             uint32_t k_in, uint32_t steps, int32_t anchor_token,
                                             uint32_t max_draft_nodes, uint32_t max_depth,
                                             const spec::SampleShape& shape = {}, spec::DrawKey key = {},
                                             uint64_t base_pos = 0u, int32_t eos_token = -1) {
    DraftTree tree{};
    tree.nodes.push_back(TreeNode{anchor_token, -1, 0u, 0x01u});
    tree.q_rows.emplace_back();
    const uint32_t eff_steps = std::min({steps, cfg.block_size, max_depth});
    if (eff_steps == 0u || max_draft_nodes == 0u || !tables.ready() || k_in == 0u ||
        cand_ids == nullptr || unary_logits == nullptr) {
        compute_tree_masks(tree);
        return tree;
    }

    const uint32_t         rank   = tables.rank;
    const detail::DotF32Fn dot_fn = (rank >= 16u) ? detail::select_dot_f32() : &detail::dot_f32_scalar;
    const bool             greedy = shape.greedy();
    thread_local std::vector<float> score;
    if (score.size() < k_in) score.resize(k_in);

    auto append_branch = [&](int32_t first_tok, int32_t first_parent, uint32_t start_step, uint32_t max_len) {
        if (max_len == 0u || first_tok < 0) return;
        const int32_t first_idx = static_cast<int32_t>(tree.nodes.size());
        tree.nodes.push_back(TreeNode{first_tok, first_parent, start_step + 1u, 0u});
        spec::SparseDist q0;
        if (greedy) {
            q0.ids.push_back(first_tok);
            q0.probs.push_back(1.0);
        }
        tree.q_rows.push_back(std::move(q0));
        if (eos_token >= 0 && first_tok == eos_token) return;
        int32_t prev_tok = first_tok;
        int32_t prev_idx = first_idx;
        for (uint32_t k = 1u; k < max_len; ++k) {
            const uint32_t s = start_step + k;
            if (s >= eff_steps) break;
            if (tree.nodes.size() >= kMaxTreeNodes || tree.num_drafts() >= max_draft_nodes) break;
            const int32_t* ids   = cand_ids + static_cast<size_t>(s) * k_in;
            const float*   unary = unary_logits + static_cast<size_t>(s) * k_in;
            detail::score_markov_row(tables, ids, unary, k_in, prev_tok, dot_fn, score.data());
            const detail::Top2Softmax t2 = detail::compute_top2_softmax(ids, score.data(), k_in, tables);
            if (!t2.valid || t2.id1 < 0) break;
            int32_t          picked = t2.id1;
            spec::SparseDist q;
            if (greedy) {
                q.ids.push_back(picked);
                q.probs.push_back(1.0);
            } else {
                spec::shape_dist(std::span<const int32_t>(ids, k_in),
                                 std::span<const float>(score.data(), k_in), shape, q);
                picked = spec::draw_from(q, spec::lane_uniforms(key, base_pos + s, spec::DrawStream::kDraft).a);
                if (picked < 0) break;
            }
            const int32_t cur_idx = static_cast<int32_t>(tree.nodes.size());
            tree.nodes.push_back(TreeNode{picked, prev_idx, s + 1u, 0u});
            tree.q_rows.push_back(std::move(q));
            prev_tok = picked;
            prev_idx = cur_idx;
            if (eos_token >= 0 && picked == eos_token) break;
        }
    };

    // Step 0 from root anchor.
    detail::score_markov_row(tables, cand_ids, unary_logits, k_in, anchor_token, dot_fn, score.data());
    const detail::Top2Softmax r0 = detail::compute_top2_softmax(cand_ids, score.data(), k_in, tables);
    if (!r0.valid || r0.id1 < 0) {
        compute_tree_masks(tree);
        return tree;
    }
    tree.root_p1 = r0.p1;
    tree.root_p2 = r0.p2;

    const uint32_t cap_drafts = std::min(max_draft_nodes, kMaxTreeDrafts);

    // Best-first probability-priority multi-split tree expansion for R=9..16 (`tree_max_rows` in 9..16).
    // Preserves strict topological ordering (`parent < node_idx`) and exact 16-bit ancestor bitmasks.
    if (cfg.tree_enabled && cap_drafts > 7u) {
        struct CandNode {
            int32_t          parent_idx = 0;
            uint32_t         step       = 0u; // 0-based draft step; child depth = step + 1
            int32_t          token      = -1;
            double           cum_prob   = 0.0;
            bool             is_primary = false;
            spec::SparseDist q_row{};
        };
        auto heap_less = [](const CandNode& a, const CandNode& b) noexcept {
            if (a.is_primary != b.is_primary) return !a.is_primary; // keep primary greedy chain guaranteed
            if (a.cum_prob != b.cum_prob) return a.cum_prob < b.cum_prob;
            if (a.step != b.step) return a.step > b.step;
            return a.token > b.token;
        };

        const double min_branch_p = static_cast<double>(std::min(cfg.tree_min_p2, kDefaultTreeMinP2Large));
        std::vector<CandNode> heap;
        heap.reserve(32u);

        auto push_children = [&](int32_t parent_idx, int32_t parent_tok, uint32_t step,
                                 double parent_cum, bool parent_primary) {
            if (step >= eff_steps) return;
            if (parent_idx > 0 && eos_token >= 0 && parent_tok == eos_token) return;
            const int32_t* ids   = cand_ids + static_cast<size_t>(step) * k_in;
            const float*   unary = unary_logits + static_cast<size_t>(step) * k_in;
            detail::score_markov_row(tables, ids, unary, k_in, parent_tok, dot_fn, score.data());
            const auto tk = detail::compute_topk_softmax<4u>(ids, score.data(), k_in, tables);
            if (tk.count == 0u || tk.ids[0] < 0) return;
            if (parent_idx == 1 && step == 1u) {
                tree.d1_p1 = tk.probs[0];
                tree.d1_p2 = (tk.count >= 2u) ? tk.probs[1] : 0.0f;
            }
            spec::SparseDist shaped_q;
            if (!greedy) {
                spec::shape_dist(std::span<const int32_t>(ids, k_in),
                                 std::span<const float>(score.data(), k_in), shape, shaped_q);
            }
            for (uint32_t ci = 0u; ci < tk.count; ++ci) {
                const int32_t tok = tk.ids[ci];
                if (tok < 0) continue;
                const double cp   = parent_cum * static_cast<double>(tk.probs[ci]);
                const bool   prim = parent_primary && (ci == 0u);
                if (!prim) {
                    if (ci == 0u) {
                        // Greedy continuation of an already-opened branch.
                        if (cp < min_branch_p * 0.25) continue;
                    } else {
                        // New sibling split: require sufficient branch mass and cumulative probability.
                        if (static_cast<double>(tk.probs[ci]) < min_branch_p || cp < min_branch_p) continue;
                        if (tk.probs[0] >= cfg.tree_split_p && cp < static_cast<double>(cfg.tree_min_p2)) continue;
                    }
                }
                CandNode cand{};
                cand.parent_idx = parent_idx;
                cand.step       = step;
                cand.token      = tok;
                cand.cum_prob   = cp;
                cand.is_primary = prim;
                if (greedy) {
                    cand.q_row.ids.push_back(tok);
                    cand.q_row.probs.push_back(1.0);
                } else {
                    cand.q_row = shaped_q;
                }
                heap.push_back(std::move(cand));
                std::push_heap(heap.begin(), heap.end(), heap_less);
            }
        };

        push_children(/*parent_idx=*/0, anchor_token, /*step=*/0u, /*parent_cum=*/1.0, /*parent_primary=*/true);

        const uint32_t max_nodes = std::min<uint32_t>(kMaxTreeNodes, 1u + cap_drafts);
        bool           has_branch = false;
        std::array<uint8_t, kMaxTreeNodes> child_count{};
        while (!heap.empty() && tree.nodes.size() < max_nodes) {
            std::pop_heap(heap.begin(), heap.end(), heap_less);
            CandNode best = std::move(heap.back());
            heap.pop_back();
            // Prevent duplicate sibling tokens under the same parent.
            bool dup_sib = false;
            for (size_t i = 1u; i < tree.nodes.size(); ++i) {
                if (tree.nodes[i].parent == best.parent_idx && tree.nodes[i].token == best.token) {
                    dup_sib = true;
                    break;
                }
            }
            if (dup_sib) continue;

            const int32_t cur_idx = static_cast<int32_t>(tree.nodes.size());
            if (best.parent_idx >= 0 && static_cast<size_t>(best.parent_idx) < kMaxTreeNodes) {
                if (++child_count[static_cast<size_t>(best.parent_idx)] > 1u) has_branch = true;
            }
            tree.nodes.push_back(TreeNode{best.token, best.parent_idx, best.step + 1u, 0u});
            tree.q_rows.push_back(std::move(best.q_row));

            if (tree.nodes.size() < max_nodes) {
                push_children(cur_idx, best.token, best.step + 1u, best.cum_prob, best.is_primary);
            }
        }

        tree.kind = has_branch ? TreeSplitKind::Priority : TreeSplitKind::Linear;
        compute_tree_masks(tree);
        return tree;
    }

    const bool split_d0 =
        cfg.tree_enabled && cap_drafts >= 2u && r0.p1 < cfg.tree_split_p && r0.p2 >= cfg.tree_min_p2 &&
        r0.id2 >= 0 && r0.id2 != r0.id1;

    if (split_d0) {
        tree.kind = TreeSplitKind::Depth0;
        // S=6 in-bucket (cap_drafts=5): 3 Branch-A + 2 Branch-B = 6 rows (stays in b=6!).
        // S=8 opt-in    (cap_drafts=7): 4 Branch-A + 3 Branch-B = 8 rows (b=8).
        const uint32_t a_cap        = std::min<uint32_t>(4u, (cap_drafts + 1u) / 2u);
        const uint32_t branch_a_max = std::min<uint32_t>({a_cap, eff_steps, cap_drafts - 1u});
        append_branch(r0.id1, 0, 0u, branch_a_max);
        const uint32_t rem          = cap_drafts > tree.num_drafts() ? (cap_drafts - tree.num_drafts()) : 0u;
        const uint32_t branch_b_max = std::min<uint32_t>({3u, eff_steps, rem});
        append_branch(r0.id2, 0, 0u, branch_b_max);
        compute_tree_masks(tree);
        return tree;
    }

    // Depth-0 confident: check depth-1 split when room allows.
    if (cfg.tree_enabled && cap_drafts >= 3u && eff_steps >= 2u && !(eos_token >= 0 && r0.id1 == eos_token)) {
        const int32_t* ids1   = cand_ids + static_cast<size_t>(k_in);
        const float*   unary1 = unary_logits + static_cast<size_t>(k_in);
        detail::score_markov_row(tables, ids1, unary1, k_in, r0.id1, dot_fn, score.data());
        const detail::Top2Softmax r1 = detail::compute_top2_softmax(ids1, score.data(), k_in, tables);
        tree.d1_p1 = r1.p1;
        tree.d1_p2 = r1.p2;
        if (r1.valid && r1.id1 >= 0 && r1.p1 < cfg.tree_split_p && r1.p2 >= cfg.tree_min_p2 &&
            r1.id2 >= 0 && r1.id2 != r1.id1) {
            tree.kind = TreeSplitKind::Depth1;
            // Shared depth-1 node 1.
            tree.nodes.push_back(TreeNode{r0.id1, 0, 1u, 0u});
            spec::SparseDist q1;
            if (greedy) {
                q1.ids.push_back(r0.id1);
                q1.probs.push_back(1.0);
            }
            tree.q_rows.push_back(std::move(q1));
            // S=6 in-bucket (cap_drafts=5): 1 shared + 2 Branch-A + 2 Branch-B = 6 rows (stays in b=6!).
            // S=8 opt-in    (cap_drafts=7): 1 shared + 3 Branch-A + 3 Branch-B = 8 rows (b=8).
            const uint32_t avail_after_1 = cap_drafts - 1u;
            const uint32_t a_cap         = std::min<uint32_t>(3u, (avail_after_1 + 1u) / 2u);
            const uint32_t branch_a_max  = std::min<uint32_t>({a_cap, eff_steps - 1u, avail_after_1 - 1u});
            append_branch(r1.id1, 1, 1u, branch_a_max);
            const uint32_t rem          = cap_drafts > tree.num_drafts() ? (cap_drafts - tree.num_drafts()) : 0u;
            const uint32_t branch_b_max = std::min<uint32_t>({3u, eff_steps - 1u, rem});
            append_branch(r1.id2, 1, 1u, branch_b_max);
            compute_tree_masks(tree);
            return tree;
        }
    }

    // High confidence at both depth 0 and depth 1: emit linear chain (stays in b=6).
    tree.kind = TreeSplitKind::Linear;
    MtpConfig lin_cfg = cfg;
    lin_cfg.conf_gate = false;
    const uint32_t lin_steps = std::min({eff_steps, max_draft_nodes, cfg.block_size});
    const MarkovWalkResult walk =
        sample_markov_walk_candidates(lin_cfg, tables, cand_ids, unary_logits, k_in, lin_steps, anchor_token, shape,
                                      key, base_pos, {}, eos_token);
    for (size_t i = 0u; i < walk.tokens.size(); ++i) {
        tree.nodes.push_back(TreeNode{walk.tokens[i], static_cast<int32_t>(i), static_cast<uint32_t>(i + 1u), 0u});
        tree.q_rows.push_back(i < walk.q_rows.size() ? walk.q_rows[i] : spec::SparseDist{});
    }
    compute_tree_masks(tree);
    return tree;
}

// Minimal physical KV row compaction move when a non-contiguous tree branch (e.g. Branch B) wins:
// copies KV (and hidden tap) from physical slot `P + src_node` into contiguous slot `P + dst_slot`.
// Invariant: `dst_slot < src_node` and `dst_slot` strictly increases, so in-place sequential copies are safe.
struct KvCompactMove {
    uint32_t src_node = 0u;
    uint32_t dst_slot = 0u;
};

struct TreeVerifyResult {
    std::vector<int32_t>       accepted_tokens;
    std::vector<uint32_t>      win_nodes;
    std::vector<KvCompactMove> kv_copies;
    uint32_t                   num_accepted   = 0u;
    int32_t                    bonus_token    = -1;
    uint32_t                   rollback_count = 0u;
    bool                       needs_kv_copy  = false;
};

inline void finalize_tree_kv_copies(const DraftTree& tree, TreeVerifyResult& out) {
    out.num_accepted   = static_cast<uint32_t>(out.accepted_tokens.size());
    out.rollback_count = tree.num_drafts() >= out.num_accepted ? (tree.num_drafts() - out.num_accepted) : 0u;
    out.kv_copies.clear();
    out.needs_kv_copy = false;
    for (uint32_t dst = 0u; dst < out.win_nodes.size(); ++dst) {
        if (out.win_nodes[dst] != dst) {
            out.kv_copies.push_back(KvCompactMove{out.win_nodes[dst], dst});
            out.needs_kv_copy = true;
        }
    }
}

// Greedy tree verification against pre-reduced argmax tokens (length >= tree.num_nodes()).
inline TreeVerifyResult verify_draft_tree_greedy_tokens(const DraftTree& tree,
                                                        std::span<const int32_t> target_tokens) {
    TreeVerifyResult out{};
    const size_t     n = tree.nodes.size();
    if (n == 0u || target_tokens.size() < n) return out;
    uint32_t cur = 0u;
    out.win_nodes.push_back(0u);
    for (uint32_t guard = 0u; guard < n; ++guard) {
        const int32_t tok = target_tokens[cur];
        if (tok < 0) {
            out.bonus_token = -1;
            return out;
        }
        int32_t matched_child = -1;
        for (size_t c = cur + 1u; c < n; ++c) {
            if (tree.nodes[c].parent == static_cast<int32_t>(cur) && tree.nodes[c].token == tok) {
                matched_child = static_cast<int32_t>(c);
                break;
            }
        }
        if (matched_child < 0) {
            out.bonus_token = tok;
            break;
        }
        out.accepted_tokens.push_back(tok);
        cur = static_cast<uint32_t>(matched_child);
        out.win_nodes.push_back(cur);
    }
    finalize_tree_kv_copies(tree, out);
    return out;
}

// Greedy tree verification directly against per-row logit vectors starting at `first_row`.
inline TreeVerifyResult verify_draft_tree_greedy_rows(const DraftTree& tree,
                                                      const std::vector<std::vector<float>>& logits,
                                                      size_t first_row, uint32_t vocab_size) {
    TreeVerifyResult out{};
    const size_t     n = tree.nodes.size();
    if (n == 0u || vocab_size == 0u || first_row + n > logits.size()) return out;
    std::vector<int32_t> argmax_ids(n, -1);
    for (size_t r = 0u; r < n; ++r) {
        const std::vector<float>& row_vec = logits[first_row + r];
        if (row_vec.size() != vocab_size) return out;
        argmax_ids[r] = detail::greedy_argmax_row(std::span<const float>(row_vec.data(), vocab_size));
    }
    return verify_draft_tree_greedy_tokens(tree, argmax_ids);
}

// Lossless residual-sampling tree verification for temperature > 0 (reduces identically to greedy when `p_rows`
// are one-hot). Walks from root node 0, testing children in order with exact residual renormalization.
inline TreeVerifyResult verify_draft_tree_sampled(const DraftTree& tree,
                                                  std::span<const spec::SparseDist> p_rows,
                                                  spec::DrawKey key, uint64_t base_pos) {
    TreeVerifyResult out{};
    const size_t     n = tree.nodes.size();
    if (n == 0u || p_rows.size() < n) return out;
    uint32_t cur = 0u;
    out.win_nodes.push_back(0u);
    for (uint32_t depth = 0u; depth < n; ++depth) {
        const spec::SparseDist& p = p_rows[cur];
        if (p.ids.empty()) {
            out.bonus_token = -1;
            return out;
        }
        std::array<uint32_t, kMaxTreeNodes> children{};
        uint32_t                            n_ch = 0u;
        for (size_t c = cur + 1u; c < n && n_ch < kMaxTreeNodes; ++c) {
            if (tree.nodes[c].parent == static_cast<int32_t>(cur)) {
                children[n_ch++] = static_cast<uint32_t>(c);
            }
        }
        const spec::UniformPair u = spec::lane_uniforms(key, base_pos + depth, spec::DrawStream::kVerify);
        if (n_ch == 0u) {
            out.bonus_token = spec::draw_from(p, u.a);
            break;
        }
        if (n_ch == 1u) {
            const uint32_t          c  = children[0];
            const int32_t           x  = tree.nodes[c].token;
            const bool              hq = (c < tree.q_rows.size() && !tree.q_rows[c].ids.empty());
            const double            qx = hq ? tree.q_rows[c].prob_of(x) : 1.0;
            const double            px = p.prob_of(x);
            const double            al = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
            if (u.a < al) {
                out.accepted_tokens.push_back(x);
                cur = c;
                out.win_nodes.push_back(cur);
                continue;
            }
            spec::SparseDist rem;
            if (hq) {
                detail::residual_sub_dist(p, tree.q_rows[c], rem);
            } else {
                rem = p;
                detail::residual_drop_token(rem, x);
            }
            out.bonus_token = spec::draw_from(rem.ids.empty() ? p : rem, u.b);
            break;
        }
        // Multi-child split (2 distinct candidate children): sequential residual test preserves exact target law p.
        spec::SparseDist p_rem    = p;
        int32_t          accepted = -1;
        for (uint32_t ci = 0u; ci < n_ch; ++ci) {
            const uint32_t c  = children[ci];
            const int32_t  x  = tree.nodes[c].token;
            const double   px = p_rem.prob_of(x);
            const double   ui =
                (ci == 0u)
                    ? u.a
                    : (ci == 1u ? u.b
                                : spec::lane_uniforms(key,
                                                      (1ULL << 62u) | ((base_pos + depth) << 4u) |
                                                          static_cast<uint64_t>(ci),
                                                      spec::DrawStream::kVerify)
                                      .a);
            if (px > 0.0 && ui < px) {
                accepted = static_cast<int32_t>(c);
                break;
            }
            detail::residual_drop_token(p_rem, x);
        }
        if (accepted >= 0) {
            cur = static_cast<uint32_t>(accepted);
            out.accepted_tokens.push_back(tree.nodes[cur].token);
            out.win_nodes.push_back(cur);
            continue;
        }
        const double u_bonus =
            spec::lane_uniforms(key,
                                (1ULL << 62u) | ((base_pos + depth) << 4u) | static_cast<uint64_t>(n_ch),
                                spec::DrawStream::kVerify)
                .a;
        out.bonus_token = spec::draw_from(p_rem.ids.empty() ? p : p_rem, u_bonus);
        break;
    }
    finalize_tree_kv_copies(tree, out);
    return out;
}

// ---- Confidence-Gated Adaptive Multi-Slot Draft Budget (BANZ_DSV41_MTP_CONF_GATE=1) ----

struct SlotConfBudgetInput {
    uint32_t               base_depth = 0u; // baseline depth (e.g. 3 for B=9..24, 5 for B<=8)
    uint32_t               max_depth  = 0u; // hard cap = min(block_size, max_verify_depth, room, walked_len)
    std::span<const float> cum_probs{};     // cum_probs[s] = prod_{j=0..s} p_j
};

// Early-stops low-confidence slots at the first step s >= 1 with cum_probs[s] < conf_min_p (min k=1 when
// base_depth >= 1 && max_depth >= 1), then redistributes freed verify rows inside `target_bucket` (e.g. b=48/64/96)
// to high-confidence slots (cum_probs[k] >= conf_high_p, up to max_depth <= 5), keeping sum_i (1 + out[i]) <= target_bucket.
inline std::vector<uint32_t> redistribute_conf_gated_depths(std::span<const SlotConfBudgetInput> slots,
                                                            uint32_t target_bucket,
                                                            float conf_min_p = kDefaultConfMinP,
                                                            float conf_high_p = kDefaultConfHighP) {
    const size_t          n = slots.size();
    std::vector<uint32_t> out(n, 0u);
    if (n == 0u) return out;

    const uint32_t max_total_drafts = target_bucket > static_cast<uint32_t>(n)
                                          ? (target_bucket - static_cast<uint32_t>(n))
                                          : 0u;
    uint32_t       used_drafts      = 0u;

    for (size_t i = 0u; i < n; ++i) {
        const uint32_t cap  = std::min(slots[i].base_depth, slots[i].max_depth);
        const uint32_t lim  = std::min<uint32_t>(cap, static_cast<uint32_t>(slots[i].cum_probs.size()));
        if (cap == 0u) {
            out[i] = 0u;
            continue;
        }
        uint32_t k = 1u; // min k = 1 when drafting is enabled for the slot
        for (uint32_t s = 1u; s < lim; ++s) {
            const float cp = slots[i].cum_probs[s];
            if (!std::isfinite(cp) || cp < conf_min_p) break;
            k = s + 1u;
        }
        // If caller supplied no cum_probs (e.g. suffix draft), preserve base cap.
        if (slots[i].cum_probs.empty()) k = cap;
        out[i] = k;
        used_drafts += k;
    }

    // Clamp down if initial sum somehow exceeded target_bucket (trim lowest-confidence tails first).
    while (used_drafts > max_total_drafts) {
        size_t best_drop = n;
        float  worst_p   = std::numeric_limits<float>::infinity();
        for (size_t i = 0u; i < n; ++i) {
            if (out[i] == 0u) continue;
            const uint32_t idx = out[i] - 1u;
            const float    cp  = idx < slots[i].cum_probs.size() ? slots[i].cum_probs[idx] : 1.0f;
            if (best_drop == n || cp < worst_p) {
                best_drop = i;
                worst_p   = cp;
            }
        }
        if (best_drop >= n) break;
        --out[best_drop];
        --used_drafts;
    }

    // Redistribute unused bucket headroom to high-confidence slots (cum_probs[k] >= conf_high_p, up to max_depth).
    while (used_drafts < max_total_drafts) {
        size_t best_slot = n;
        float  best_p    = -1.0f;
        for (size_t i = 0u; i < n; ++i) {
            const uint32_t next_k = out[i];
            if (slots[i].base_depth == 0u || next_k >= slots[i].max_depth) continue;
            if (next_k >= slots[i].cum_probs.size()) continue;
            const float cp = slots[i].cum_probs[next_k];
            if (!std::isfinite(cp) || cp < conf_high_p) continue;
            if (best_slot == n || cp > best_p) {
                best_slot = i;
                best_p    = cp;
            }
        }
        if (best_slot >= n) break;
        ++out[best_slot];
        ++used_drafts;
    }

    return out;
}

// Plans per-slot `MtpDraft` draft row caps strictly bounded by actual verify-bucket headroom
// (`sum_i out[i] <= target_bucket - active_slots`), eliminating wasted draft rows (e.g. B=24 runs <= 72 draft rows
// instead of 120; B=16 in b=64 runs <= 48 instead of 80). When `conf_gate` is enabled on multi-slot batches, shifts
// draft budget from low-confidence slots (`prior_score < 0.30`) to high-confidence slots (`prior_score >= 0.55`,
// up to `max_depths[i] <= 5`) while staying strictly inside the same `target_bucket - active_slots` cap.
inline std::vector<uint32_t> plan_bucket_capped_draft_depths(std::span<const uint32_t> base_depths,
                                                             std::span<const uint32_t> max_depths,
                                                             std::span<const double> prior_scores,
                                                             uint32_t target_bucket,
                                                             bool conf_gate = false) {
    const size_t          n = base_depths.size();
    std::vector<uint32_t> out(n, 0u);
    if (n == 0u) return out;
    const uint32_t headroom =
        target_bucket > static_cast<uint32_t>(n) ? (target_bucket - static_cast<uint32_t>(n)) : 0u;
    uint32_t used = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t cap = i < max_depths.size() ? max_depths[i] : base_depths[i];
        uint32_t       d   = std::min(base_depths[i], cap);
        if (conf_gate && n >= 4u && d > 1u && i < prior_scores.size() && prior_scores[i] < 0.30) {
            d = (prior_scores[i] < 0.15) ? 1u : std::min<uint32_t>(d, 2u);
        }
        out[i] = d;
        used += d;
    }
    while (used > headroom) {
        size_t drop = n;
        double low  = std::numeric_limits<double>::infinity();
        for (size_t i = 0u; i < n; ++i) {
            if (out[i] == 0u) continue;
            const double sc = i < prior_scores.size() ? prior_scores[i] : 0.5;
            if (drop == n || sc < low) {
                drop = i;
                low  = sc;
            }
        }
        if (drop >= n) break;
        --out[drop];
        --used;
    }
    if (conf_gate && n >= 4u) {
        while (used < headroom) {
            size_t pick = n;
            double best = -1.0;
            for (size_t i = 0u; i < n; ++i) {
                const uint32_t cap = i < max_depths.size() ? max_depths[i] : base_depths[i];
                if (base_depths[i] == 0u || out[i] >= cap) continue;
                const double sc = i < prior_scores.size() ? prior_scores[i] : 0.5;
                if (sc < 0.55) continue;
                const double marginal = std::pow(std::clamp(sc, 0.0, 1.0), static_cast<double>(out[i] + 1u));
                if (pick == n || marginal > best) {
                    pick = i;
                    best = marginal;
                }
            }
            if (pick >= n) break;
            ++out[pick];
            ++used;
        }
    }
    return out;
}

} // namespace banz::dsv41::mtp
