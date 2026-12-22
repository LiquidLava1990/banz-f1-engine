#pragma once
// Per row sampling on the card (lever row_sampler): the eight words a row hands the banz_sampler_rows_bf16 kernel,
// which rows the kernel may take, the job a forward call samples, the accepted count of a verify block from its
// sampled rows (the rule of evaluate_sampled_verify_block), and the host sampler's kept set probabilities with a
// chi-square score for the device oracle.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

namespace banz::rows {

inline constexpr uint32_t kWordsPerRow = 8u;
inline constexpr uint32_t kMaxRows = 16u;                         // a verify block holds at most 16 rows
inline constexpr uint64_t kStepNonceMult = 0x9E3779B97F4A7C15ULL;  // the live sampler's step seed mix
inline constexpr uint32_t kTop64 = 64u;                           // candidates the card picks per row

// Sampling settings of one row after the host sanitize step. `seeded`: the client gave the seed (request key
// seed_explicit); such a row draws only as the host sampler does, so its tokens never depend on its companions.
struct RowSetting {
    float inv_temp = 0.0f;  // <= 0 is greedy
    int32_t top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint64_t seed = 0ULL;
    bool seeded = false;
};

using RowWords = std::array<int32_t, kWordsPerRow>;

// Sanitizes a copy of the request settings exactly as the host sampler does.
template <typename SamplingParamsT>
RowSetting row_setting_from(SamplingParamsT sp) noexcept {
    sp.sanitize();
    bool seeded = false;
    if constexpr (requires { sp.seed_explicit; }) seeded = sp.seed_explicit;
    return RowSetting{sp.inv_temp(), sp.top_k, sp.top_p, sp.min_p, sp.seed, seeded};
}

// A sampled row the Top-64 candidates can hold: top_k 1 to 63 keeps at most 63 tokens plus ties at the k-th value,
// and a tie run reaching candidate 64 is caught at draw time (sample_candidates sets spill).
inline bool top64_eligible(const RowSetting& s) noexcept {
    return s.inv_temp > 0.0f && s.top_k >= 1 && static_cast<uint32_t>(s.top_k) < kTop64;
}

inline int32_t f32_bits(float value) noexcept {
    int32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

inline constexpr int32_t kWordSeeded = 1;  // word 7 bit 0; the card kernel reads words 0 to 6 only

// Words: inv_temp bits, top_k, top_p bits, min_p bits, step seed low and high, Philox row term, flags.
inline RowWords pack_row(const RowSetting& s, uint64_t step_nonce, uint32_t noise_row) noexcept {
    const uint64_t step_seed = s.seed ^ (step_nonce * kStepNonceMult);
    return RowWords{f32_bits(s.inv_temp),
                    s.top_k,
                    f32_bits(s.top_p),
                    f32_bits(s.min_p),
                    static_cast<int32_t>(static_cast<uint32_t>(step_seed & 0xFFFFFFFFULL)),
                    static_cast<int32_t>(static_cast<uint32_t>(step_seed >> 32u)),
                    static_cast<int32_t>(noise_row),
                    s.seeded ? kWordSeeded : 0};
}

inline RowWords greedy_row() noexcept { return pack_row(RowSetting{}, 0ULL, 0u); }

// The kernel has no per row penalties, vocabulary mask or FP8 logit scale; such rows keep the host path.
inline bool row_takes_card(bool do_sample, bool has_penalties, bool has_vocab_mask, bool scaled_logits) noexcept {
    return do_sample && !has_penalties && !has_vocab_mask && !scaled_logits;
}

// Verify block of n rows (1 to kMaxRows): sampled row r is kept while it is a valid token, not end of text, and equal
// to draft r + 1. Returns the count of rows written, bonus row included (1 to n).
template <typename IsEos>
uint32_t accepted_rows(const int32_t* drafts, const int32_t* sampled, uint32_t n, IsEos&& is_eos) noexcept {
    uint32_t acc = 1u;
    for (uint32_t r = 0u; r + 1u < n; ++r) {
        const int32_t tok = sampled[r];
        if (tok < 0 || is_eos(tok) || tok != drafts[r + 1u]) break;
        ++acc;
    }
    return acc;
}

// One card sampling job: the words of rows [0, rows) in; each row's token and probability out once `done`.
struct RowJob {
    uint32_t rows = 0u;
    bool done = false;
    std::array<RowWords, kMaxRows> words{};
    std::array<int32_t, kMaxRows> tok{};
    std::array<double, kMaxRows> prob{};
};

// Starts a job of 1 to kMaxRows rows, every row greedy until a lane sets its words. A refused job holds no rows.
inline bool begin_job(RowJob& job, uint32_t rows) noexcept {
    job = RowJob{};
    if (rows == 0u || rows > kMaxRows) return false;
    job.rows = rows;
    job.words.fill(greedy_row());
    return true;
}

// A drawn row as the host sampler reports one: a negative token (empty or NaN row) or a non finite probability is a
// NaN score with probability 0.
template <typename ResultT>
ResultT card_result(const RowJob& job, uint32_t row) noexcept {
    ResultT res{};
    res.tok = (row < job.rows) ? job.tok[row] : -1;
    const double prob = (row < job.rows) ? static_cast<double>(job.prob[row]) : 0.0;
    if (res.tok < 0 || !std::isfinite(prob)) {
        res.prob = 0.0;
        res.logprob = -1e30;
        res.score_nan = true;
        return res;
    }
    res.prob = std::clamp(prob, 0.0, 1.0);
    res.logprob = std::log(std::max(1e-30, res.prob));
    res.score_nan = false;
    return res;
}

inline float bf16_to_f32(uint16_t bits16) noexcept {
    const uint32_t bits = static_cast<uint32_t>(bits16) << 16u;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline uint16_t bf16_bits(float value) noexcept {  // truncates
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16u);
}

inline uint32_t head_token(uint32_t i, uint32_t vocab) noexcept { return (i * 7919u + 13u) % vocab; }

// Oracle row shaped like a language model's: a flat tail in [-4, 4) and `head` tokens in [10, 12) at spread
// positions, the first two tied. Deterministic in `salt`.
inline std::vector<uint16_t> oracle_row(uint32_t vocab, uint32_t head, uint64_t salt) {
    std::vector<uint16_t> row(vocab);
    uint64_t x = 0x9E3779B97F4A7C15ULL ^ salt;
    auto unit = [&x]() noexcept {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>((x >> 40u) & 0xFFFFFFu) / 16777216.0f;
    };
    for (uint32_t v = 0u; v < vocab; ++v) row[v] = bf16_bits(8.0f * unit() - 4.0f);
    for (uint32_t i = 0u; i < head; ++i) row[head_token(i, vocab)] = bf16_bits(10.0f + 2.0f * unit());
    if (head >= 2u) row[head_token(1u, vocab)] = row[head_token(0u, vocab)];
    return row;
}

// Softmax weight of a scaled logit as the host sampler sums it: float exp, nothing below z_max - 30.
inline double host_mass(float z, float z_max) noexcept {
    return (z >= z_max + -30.0f) ? static_cast<double>(std::exp(z - z_max)) : 0.0;
}

// z = logit * inv_temp per token (non finite logits are -inf); returns the largest z.
inline float scale_row(const uint16_t* logits, uint32_t vocab, float inv_temp, std::vector<float>& z) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    z.assign(vocab, neg_inf);
    float z_max = neg_inf;
    for (uint32_t v = 0u; v < vocab; ++v) {
        const float x = bf16_to_f32(logits[v]);
        if (!std::isfinite(x)) continue;
        z[v] = x * inv_temp;
        z_max = std::max(z_max, z[v]);
    }
    return z_max;
}

// Smallest z of the nucleus: descending cumulative mass first reaches `target` (ties at that z are kept).
inline float nucleus_threshold(const std::vector<float>& kept_desc, float z_max, double target) {
    double cum = 0.0;
    for (const float zv : kept_desc) {
        cum += host_mass(zv, z_max);
        if (cum >= target) return zv;
    }
    return kept_desc.back();
}

// Lowest z the host sampler keeps: min_p, then top_k keeping ties, then top_p over the remaining mass keeping ties.
inline float kept_threshold(const std::vector<float>& z, float z_max, const RowSetting& s) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float min_thr = (s.min_p > 0.0f) ? (z_max + std::log(std::min(s.min_p, 1.0f))) : neg_inf;
    std::vector<float> kept;  // token order, as the host sums the nucleus total
    for (const float zv : z) {
        if (zv > neg_inf && zv >= min_thr) kept.push_back(zv);
    }
    if (kept.empty()) return z_max;
    std::vector<float> desc = kept;
    std::sort(desc.begin(), desc.end(), std::greater<float>());
    float thr = desc.back();
    if (s.top_k > 0 && static_cast<size_t>(s.top_k) < desc.size()) {
        thr = desc[static_cast<size_t>(s.top_k) - 1u];
        while (desc.back() < thr) desc.pop_back();
    }
    if (s.top_p > 0.0f && s.top_p < 1.0f && desc.size() > 1u) {
        double total = 0.0;
        for (const float zv : kept) total += (zv >= thr) ? host_mass(zv, z_max) : 0.0;
        thr = nucleus_threshold(desc, z_max, static_cast<double>(s.top_p) * total);
    }
    return thr;
}

// Probability of every token under the host sampler (0 outside its kept set); all zero for a greedy setting.
inline std::vector<double> kept_probs(const uint16_t* logits, uint32_t vocab, const RowSetting& s) {
    std::vector<double> p(vocab, 0.0);
    if (logits == nullptr || !(s.inv_temp > 0.0f)) return p;
    std::vector<float> z;
    const float z_max = scale_row(logits, vocab, s.inv_temp, z);
    if (!std::isfinite(z_max)) return p;
    const float thr = kept_threshold(z, z_max, s);
    double sum = 0.0;
    for (uint32_t v = 0u; v < vocab; ++v) {
        if (z[v] < thr) continue;
        p[v] = host_mass(z[v], z_max);
        sum += p[v];
    }
    for (double& x : p) x /= sum;
    return p;
}

// Chi-square z of `n` draws (counts per token) against probabilities: tokens expecting at least 5 draws are bins of
// their own, the rest share one bin; z = (chi2 - df) / sqrt(2 df), 0 with a single bin. A draw on a token of
// probability 0 gives +inf.
inline double chi_square_z(const std::vector<uint32_t>& counts, const std::vector<double>& probs, uint32_t n) {
    double chi2 = 0.0;
    double rest_expected = 0.0;
    double rest_observed = 0.0;
    uint32_t bins = 0u;
    for (size_t v = 0u; v < counts.size() && v < probs.size(); ++v) {
        if (!(probs[v] > 0.0)) {
            if (counts[v] != 0u) return std::numeric_limits<double>::infinity();
            continue;
        }
        const double expected = probs[v] * static_cast<double>(n);
        if (expected < 5.0) {
            rest_expected += expected;
            rest_observed += static_cast<double>(counts[v]);
            continue;
        }
        const double d = static_cast<double>(counts[v]) - expected;
        chi2 += d * d / expected;
        ++bins;
    }
    if (rest_expected > 0.0) {
        const double d = rest_observed - rest_expected;
        chi2 += d * d / rest_expected;
        ++bins;
    }
    if (bins < 2u) return 0.0;
    const double df = static_cast<double>(bins - 1u);
    return (chi2 - df) / std::sqrt(2.0 * df);
}

// ---- Top-64 candidate draw: the card picks each row's 64 largest logits, the host draws from them exactly as
// host_sample_bf16_logits draws from the full row (same kept set, sums in the same order, same Gumbel noise).

// A row's settings read back from its words; base_key is the seed mixed with the step nonce.
struct WordSetting {
    float inv_temp = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint64_t base_key = 0ULL;
    bool seeded = false;
};

inline uint64_t f64_bits(double value) noexcept {
    uint64_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

inline float f32_of(int32_t bits) noexcept {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline WordSetting setting_of(const RowWords& w) noexcept {
    const uint64_t lo = static_cast<uint32_t>(w[4]);
    const uint64_t hi = static_cast<uint32_t>(w[5]);
    return WordSetting{f32_of(w[0]), w[1], f32_of(w[2]), f32_of(w[3]), lo | (hi << 32u), (w[7] & kWordSeeded) != 0};
}

inline bool samples(const WordSetting& s) noexcept { return s.inv_temp > 0.0f; }

// A sampled row with a client seed draws only as the host sampler does (candidates or the full row on the host):
// the card kernel's Philox draw would move its tokens whenever its companions or verify depth change the route.
inline bool host_draw_only(const WordSetting& s) noexcept { return samples(s) && s.seeded; }

// A sampled row whose kept set n candidates hold unless a tie reaches the last one: top_k 1 to n - 1.
inline bool candidates_exact(const WordSetting& s, uint32_t n) noexcept {
    return samples(s) && s.top_k >= 1 && static_cast<uint32_t>(s.top_k) < n;
}

inline bool top64_exact(const RowWords& w) noexcept { return candidates_exact(setting_of(w), kTop64); }

// Every sampled row of the job can draw from its 64 largest logits, and at least one row samples.
inline bool job_top64_exact(const RowJob& job) noexcept {
    bool any = false;
    for (uint32_t r = 0u; r < job.rows; ++r) {
        if (!samples(setting_of(job.words[r]))) continue;
        if (!top64_exact(job.words[r])) return false;
        any = true;
    }
    return any;
}

// Sampled rows that need the kernel's radix filters (top_k or top_p); temperature only rows do not.
inline uint32_t radix_rows(const RowJob& job) noexcept {
    uint32_t n = 0u;
    for (uint32_t r = 0u; r < job.rows; ++r) {
        const WordSetting s = setting_of(job.words[r]);
        const bool filtered = s.top_k > 0 || (s.top_p > 0.0f && s.top_p < 1.0f);
        n += (samples(s) && filtered) ? 1u : 0u;
    }
    return n;
}

// Where a job's sampled rows are drawn. Measured on card 7 (12-16): the Top-64 path costs 0.27 to 4.1 ms at 1 to 16
// rows; the full row kernel 7.57 ms with top_k or top_p filters and 1.36 ms without, at any row count; the host about
// 3 ms a filtered row and well under 1 ms a temperature only row.
enum class Route { kHost, kTop64, kFullKernel };

inline bool any_host_draw_only(const RowJob& job) noexcept {
    for (uint32_t r = 0u; r < job.rows; ++r) {
        if (host_draw_only(setting_of(job.words[r]))) return true;
    }
    return false;
}

// Without the Top-64 path: the host when a row has a client seed; else the full row kernel when at least
// `min_full_rows` rows need its filters, else the host (temperature only rows and fewer filtered rows are cheaper).
inline Route route_without_top64(const RowJob& job, uint32_t min_full_rows) noexcept {
    if (any_host_draw_only(job)) return Route::kHost;
    return (radix_rows(job) >= std::max(1u, min_full_rows)) ? Route::kFullKernel : Route::kHost;
}

inline Route route_of(const RowJob& job, uint32_t min_full_rows) noexcept {
    return job_top64_exact(job) ? Route::kTop64 : route_without_top64(job, min_full_rows);
}

struct Cand {
    float z = 0.0f;
    uint32_t id = 0u;
};

inline bool desc_before(const Cand& a, const Cand& b) noexcept { return (a.z != b.z) ? (a.z > b.z) : (a.id < b.id); }

// Candidates as the host sampler scales them (z = logit * inv_temp), by z descending then token. False when a value
// is not finite or a token is negative or repeated.
inline bool candidate_view(const uint16_t* vals, const int32_t* ids, uint32_t n, float inv_temp,
                           std::vector<Cand>& desc) {
    desc.clear();
    if (vals == nullptr || ids == nullptr || n == 0u) return false;
    for (uint32_t i = 0u; i < n; ++i) {
        const float z = bf16_to_f32(vals[i]) * inv_temp;
        if (!std::isfinite(z) || ids[i] < 0) return false;
        desc.push_back(Cand{z, static_cast<uint32_t>(ids[i])});
    }
    std::sort(desc.begin(), desc.end(), desc_before);
    for (size_t i = 1u; i < desc.size(); ++i) {
        if (desc[i].id == desc[i - 1u].id) return false;
    }
    return true;
}

// The host's kept set after min_p and top_k, in token order. False when it may hold tokens past the candidates: every
// candidate passes min_p and the k-th largest ties the smallest candidate.
inline bool kept_from_candidates(const std::vector<Cand>& desc, const WordSetting& s, std::vector<Cand>& kept) {
    const float z_max = desc.front().z;
    const float min_thr = (s.min_p > 0.0f) ? (z_max + std::log(std::min(s.min_p, 1.0f)))
                                           : -std::numeric_limits<float>::infinity();
    size_t passing = 0u;
    while (passing < desc.size() && desc[passing].z >= min_thr) ++passing;
    float floor_z = min_thr;
    if (static_cast<size_t>(s.top_k) < passing) {
        floor_z = desc[static_cast<size_t>(s.top_k) - 1u].z;
        if (passing == desc.size() && floor_z == desc.back().z) return false;
    }
    kept.clear();
    for (const Cand& c : desc) {
        if (c.z >= floor_z) kept.push_back(c);
    }
    std::sort(kept.begin(), kept.end(), [](const Cand& a, const Cand& b) { return a.id < b.id; });
    return true;
}

// The host's top_p step: total over the kept set in token order, then the descending prefix that first reaches
// top_p of it, ties at the boundary kept. Leaves `kept` in that descending order.
inline void nucleus_cut(std::vector<Cand>& kept, float z_max, float top_p) {
    double total = 0.0;
    for (const Cand& c : kept) total += host_mass(c.z, z_max);
    const double target = static_cast<double>(top_p) * total;
    std::sort(kept.begin(), kept.end(), desc_before);
    double cum = 0.0;
    size_t cut = 0u;
    for (size_t i = 0u; i < kept.size(); ++i) {
        cum += host_mass(kept[i].z, z_max);
        cut = i + 1u;
        if (cum >= target) break;
    }
    const float tau_p = kept[cut - 1u].z;
    while (cut < kept.size() && kept[cut].z >= tau_p) ++cut;
    kept.resize(cut);
}

// The host's Gumbel noise of token v under base_key.
template <typename HashFn>
double gumbel_of(uint64_t base_key, uint32_t v, HashFn&& hash) {
    const uint64_t h = hash(base_key ^ (static_cast<uint64_t>(v) + 1ULL));
    const double u = static_cast<double>((h >> 11u) | 1ULL) * (1.0 / 9007199254740992.0);
    return -std::log(-std::log(std::clamp(u, 1e-15, 1.0 - 1e-15)));
}

// The host's draw over the kept set in its order: Gumbel max seeded at the row's largest logit, ties to the lower
// token, probability exp(z - z_max) over the kept mass.
template <typename ResultT, typename HashFn>
ResultT draw_kept(const std::vector<Cand>& kept, float z_max, uint32_t best_id, uint64_t base_key, HashFn&& hash) {
    constexpr double kGumbelUpperBound = 34.54;
    size_t seed_i = 0u;
    for (size_t i = 0u; i < kept.size() && z_max >= kept[0].z; ++i) {
        if (kept[i].id == best_id) { seed_i = i; break; }
    }
    Cand chosen = kept[seed_i];
    double best_g = static_cast<double>(chosen.z) + gumbel_of(base_key, chosen.id, hash);
    double sum_exp = 0.0;
    for (const Cand& c : kept) {
        sum_exp += host_mass(c.z, z_max);
        if (c.id == kept[seed_i].id || static_cast<double>(c.z) + kGumbelUpperBound < best_g) continue;
        const double g = static_cast<double>(c.z) + gumbel_of(base_key, c.id, hash);
        if (g > best_g || (g == best_g && c.id < chosen.id)) {
            best_g = g;
            chosen = c;
        }
    }
    const double p = (sum_exp > 0.0) ? (static_cast<double>(std::exp(chosen.z - z_max)) / sum_exp) : 1.0;
    ResultT res{};
    res.tok = static_cast<int32_t>(chosen.id);
    res.prob = std::clamp(p, 0.0, 1.0);
    res.logprob = std::log(std::max(1e-30, res.prob));
    res.score_nan = false;
    return res;
}

// One row's draw from its n largest logits (vals, ids in any order), equal to host_sample_bf16_logits on the full row
// at logit scale 1 with the step nonce in the words. `spill` is set, and nothing drawn, when the candidates cannot
// hold the host's kept set; the caller then samples the full row.
template <typename ResultT, typename HashFn>
ResultT sample_candidates(const uint16_t* vals, const int32_t* ids, uint32_t n, const RowWords& w, HashFn&& hash,
                          bool& spill) {
    spill = true;
    ResultT res{};
    res.tok = -1;
    const WordSetting s = setting_of(w);
    std::vector<Cand> desc;
    std::vector<Cand> kept;
    if (!candidates_exact(s, n) || !candidate_view(vals, ids, n, s.inv_temp, desc) ||
        !kept_from_candidates(desc, s, kept)) {
        return res;
    }
    const float z_max = desc.front().z;
    if (s.top_p > 0.0f && s.top_p < 1.0f && kept.size() > 1u) nucleus_cut(kept, z_max, s.top_p);
    spill = false;
    return draw_kept<ResultT>(kept, z_max, desc.front().id, s.base_key, hash);
}

// A legacy Top-64 site's draw of one row: the host sampler's words for (settings, step nonce), so the token equals
// host_sample_bf16_logits on the full row whenever `spill` stays false.
template <typename ResultT, typename HashFn>
ResultT sample_top64_row(const uint16_t* vals, const int32_t* ids, const RowSetting& s, uint64_t step_nonce,
                         HashFn&& hash, bool& spill) {
    return sample_candidates<ResultT>(vals, ids, kTop64, pack_row(s, step_nonce, 0u), hash, spill);
}

// True when `row`, the full logits a spilled row is read back from, still holds the n candidates: every candidate
// logit equals its value bit for bit and no other token is larger than the smallest candidate. A row failing this
// was overwritten after the candidates were picked; the caller must not draw from it.
inline bool row_holds_candidates(const uint16_t* row, uint32_t vocab, const uint16_t* vals, const int32_t* ids,
                                 uint32_t n) {
    if (row == nullptr || vals == nullptr || ids == nullptr || n == 0u) return false;
    std::vector<uint8_t> is_cand(vocab, 0u);
    float smallest = std::numeric_limits<float>::infinity();
    for (uint32_t i = 0u; i < n; ++i) {
        if (ids[i] < 0 || static_cast<uint32_t>(ids[i]) >= vocab || row[ids[i]] != vals[i]) return false;
        is_cand[static_cast<uint32_t>(ids[i])] = 1u;
        smallest = std::min(smallest, bf16_to_f32(vals[i]));
    }
    for (uint32_t v = 0u; v < vocab; ++v) {
        if (is_cand[v] == 0u && bf16_to_f32(row[v]) > smallest) return false;
    }
    return true;
}

// FNV-1a over a job's drawn tokens and probabilities, chained across jobs: the startup oracle prints it so two row
// kernel builds compare on card by one line (equal digests, equal draws).
inline constexpr uint64_t kDigestSeed = 0xCBF29CE484222325ULL;

inline uint64_t digest_job(uint64_t h, const RowJob& job) noexcept {
    const auto mix = [&h](uint64_t v) {
        for (uint32_t b = 0u; b < 8u; ++b) {
            h ^= (v >> (8u * b)) & 0xFFULL;
            h *= 0x100000001B3ULL;
        }
    };
    for (uint32_t r = 0u; r < job.rows && r < kMaxRows; ++r) {
        mix(static_cast<uint32_t>(job.tok[r]));
        mix(f64_bits(job.prob[r]));
    }
    return h;
}

}  // namespace banz::rows
