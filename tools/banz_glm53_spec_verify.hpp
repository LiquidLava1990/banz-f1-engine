// Lossless speculative sampling for sampled chats (plan glm-v111-speed.md section 16): a guess d drawn from the
// guesser's distribution q is kept with probability min(1, p(d) / q(d)); on a rejection the next token is drawn from
// renorm(max(0, p - q)); after every guess is kept one more token is drawn from p. The written tokens then follow p
// exactly whatever q is. With an empty q a guess is a point mass (the guesser's best token): kept with p(d), and a
// rejection draws from p without d, the same odds as the seeded match verify.
//
// The guesses come from a host twin of the dflash2 selector walk (kernels/src/dflash2_selector_bf16.c): at each
// position the walk scores the candidates by unary logit plus the bilinear pair score against the previous token, then
// draws from softmax(score / temperature) instead of taking the best, so q is known for every guess.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace banz_glm53_specv {

inline constexpr uint32_t kMaxCandidates = 64u;
inline constexpr uint64_t kDraftSalt = 0x6A09E667F3BCC909ULL;
inline constexpr uint64_t kVerifySalt = 0xBB67AE8584CAA73BULL;

// Probabilities over a candidate set (the merged top-64 after the chat's filters, or the guesser's candidates).
struct SparseDist {
    std::vector<int32_t> ids;
    std::vector<double> probs;

    double prob_of(int32_t tok) const noexcept {
        for (size_t i = 0u; i < ids.size(); ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0;
    }
    void clear() noexcept {
        ids.clear();
        probs.clear();
    }
};

inline uint64_t mix64(uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Counter based uniform draws in [0, 1), so one key repeats its draws.
struct DrawStream {
    uint64_t key = 0u;
    uint64_t ctr = 0u;

    double next() noexcept {
        const uint64_t z = mix64(key + 0x9E3779B97F4A7C15ULL * (++ctr));
        return double(z >> 11) * (1.0 / 9007199254740992.0);
    }
};

// Key of one chat's draws for one step: its seed and written count, salted so the guess draws, the verify draws and
// the plain sampler's draw at the same count never share a value.
inline uint64_t step_key(uint64_t seed, uint64_t written, uint64_t salt) noexcept {
    return mix64(seed ^ salt ^ mix64(written + salt));
}

// One id from weights (any positive scale); -1 when no weight is positive.
inline int32_t draw_weighted(const std::vector<int32_t>& ids, const std::vector<double>& w, double u) noexcept {
    double total = 0.0;
    for (double x : w) total += (x > 0.0) ? x : 0.0;
    if (!(total > 0.0) || ids.size() != w.size()) return -1;
    const double target = u * total;
    double run = 0.0;
    int32_t last = -1;
    for (size_t i = 0u; i < ids.size(); ++i) {
        if (!(w[i] > 0.0)) continue;
        run += w[i];
        last = ids[i];
        if (target < run) return ids[i];
    }
    return last; // rounding at the top end
}

inline int32_t draw_from(const SparseDist& p, double u) noexcept { return draw_weighted(p.ids, p.probs, u); }

// Rejection draw from renorm(max(0, p - q)) over p's candidates (tokens only q holds have p = 0). A point mass q
// (null) removes the guess. Falls back to p when rounding leaves nothing (p equal to q never rejects).
inline int32_t draw_residual(const SparseDist& p, const SparseDist* q, int32_t guess, double u) noexcept {
    std::vector<double> w(p.ids.size(), 0.0);
    for (size_t i = 0u; i < p.ids.size(); ++i) {
        const double qx = q ? q->prob_of(p.ids[i]) : (p.ids[i] == guess ? 1.0 : 0.0);
        w[i] = std::max(0.0, p.probs[i] - qx);
    }
    const int32_t tok = draw_weighted(p.ids, w, u);
    return tok >= 0 ? tok : draw_from(p, u);
}

struct VerifyOut {
    uint32_t kept = 0u;    // guesses kept, in order
    int32_t next = -1;     // the token after them (rejection or extra draw); -1 when stopped or refused
    bool stopped = false;  // the last kept guess ends the reply
};

// `p_at(j)` is the target row after j kept guesses (j in [0, n]); `q` is empty (point mass guesses) or holds a row per
// guess. A kept guess for which `is_stop` holds ends the step without an extra draw.
template <typename PRowFn, typename StopFn>
VerifyOut verify_pq(PRowFn&& p_at, const std::vector<SparseDist>& q, const int32_t* guesses, uint32_t n,
                    DrawStream& rng, StopFn&& is_stop) {
    VerifyOut out{};
    if ((n > 0u && guesses == nullptr) || (!q.empty() && q.size() < n)) return out;
    for (uint32_t j = 0u; j < n; ++j) {
        const SparseDist& pj = p_at(j);
        const SparseDist* qj = q.empty() ? nullptr : &q[j];
        const double pd = pj.prob_of(guesses[j]);
        const double qd = qj ? qj->prob_of(guesses[j]) : 1.0;
        if (qd > 0.0 && rng.next() * qd < pd) {
            ++out.kept;
            if (is_stop(guesses[j])) {
                out.stopped = true;
                return out;
            }
            continue;
        }
        out.next = draw_residual(pj, qj, guesses[j], rng.next());
        return out;
    }
    out.next = draw_from(p_at(n), rng.next());
    return out;
}

// Shape of the proposal: scores are scaled by `inv_temp` (the chat's inverse temperature times a sharpness), then a
// nucleus cut at `top_p` as the chat's sampler does.
struct ProposalShape {
    float inv_temp = 1.0f;
    float top_p = 1.0f;
};

// softmax(score * inv_temp) over the valid candidates (id >= 0, finite score), best first, cut at top_p.
inline void proposal_dist(const int32_t* ids, const float* scores, uint32_t n, const ProposalShape& shape,
                          SparseDist& q) {
    q.clear();
    std::array<std::pair<float, int32_t>, kMaxCandidates> live{};
    uint32_t m = 0u;
    for (uint32_t i = 0u; i < std::min(n, kMaxCandidates); ++i) {
        if (ids[i] >= 0 && std::isfinite(scores[i])) live[m++] = {scores[i] * shape.inv_temp, ids[i]};
    }
    if (m == 0u) return;
    std::sort(live.begin(), live.begin() + m, [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    std::array<double, kMaxCandidates> w{};
    double sum = 0.0;
    for (uint32_t i = 0u; i < m; ++i) sum += (w[i] = std::exp(double(live[i].first) - double(live[0].first)));
    uint32_t cut = m;
    if (shape.top_p > 0.0f && shape.top_p < 1.0f) {
        double cum = 0.0;
        for (uint32_t i = 0u; i < m && cut == m; ++i) {
            cum += w[i];
            if (cum >= double(shape.top_p) * sum) cut = i + 1u;
        }
    }
    double kept = 0.0;
    for (uint32_t i = 0u; i < cut; ++i) kept += w[i];
    for (uint32_t i = 0u; i < cut; ++i) {
        q.ids.push_back(live[i].second);
        q.probs.push_back(w[i] / kept);
    }
}

// Float twins of the selector codebooks, token major ([vocab][rank]), as the card holds them.
struct SelectorTables {
    const float* pred = nullptr;
    const float* succ = nullptr;
    uint32_t rank = 0u;
    uint32_t vocab = 0u;

    bool ready() const noexcept { return pred && succ && rank > 0u && vocab > 0u; }
    bool valid_token(int32_t t) const noexcept { return t >= 0 && uint32_t(t) < vocab; }
};

// Pair score of candidate `cand` after `prev` for one guess row: (pred[prev] * hproj_row) . succ[cand]; 0 when prev
// is not a token (the card's unary only fallback).
inline float pair_score(const SelectorTables& t, const float* hp_row, int32_t prev, int32_t cand) noexcept {
    if (!t.valid_token(prev) || !t.valid_token(cand)) return 0.0f;
    const float* pr = t.pred + size_t(prev) * t.rank;
    const float* sc = t.succ + size_t(cand) * t.rank;
    float dot = 0.0f;
    for (uint32_t r = 0u; r < t.rank; ++r) dot += pr[r] * hp_row[r] * sc[r];
    return dot;
}

// One lane's guess rows: row s holds `k_in` candidate ids and unary logits and one hproj row of `rank` values.
struct WalkRows {
    const int32_t* ids = nullptr;
    const float* unary = nullptr;
    const float* hp = nullptr;
    uint32_t k_in = 0u;
};

// Draws up to `steps` guesses after `anchor`, each from its proposal given the guess before it, and keeps every q.
// Returns the count drawn (it stops at a row with no valid candidate).
inline uint32_t draw_walk(const SelectorTables& t, const WalkRows& rows, uint32_t steps, int32_t anchor,
                          const ProposalShape& shape, DrawStream& rng, int32_t* guesses, std::vector<SparseDist>& q) {
    q.resize(steps);
    if (!t.ready() || rows.k_in == 0u || rows.k_in > kMaxCandidates) {
        q.clear();
        return 0u;
    }
    std::array<float, kMaxCandidates> score{};
    int32_t prev = anchor;
    for (uint32_t s = 0u; s < steps; ++s) {
        const int32_t* ids = rows.ids + size_t(s) * rows.k_in;
        const float* un = rows.unary + size_t(s) * rows.k_in;
        const float* hp = rows.hp + size_t(s) * t.rank;
        for (uint32_t k = 0u; k < rows.k_in; ++k) {
            score[k] = t.valid_token(ids[k]) ? un[k] + pair_score(t, hp, prev, ids[k]) : -INFINITY;
        }
        proposal_dist(ids, score.data(), rows.k_in, shape, q[s]);
        const int32_t g = draw_from(q[s], rng.next());
        if (g < 0) {
            q.resize(s);
            return s;
        }
        guesses[s] = g;
        prev = g;
    }
    return steps;
}

} // namespace banz_glm53_specv
