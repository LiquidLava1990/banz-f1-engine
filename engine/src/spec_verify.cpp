// Lossless speculative verify and the per-lane guess budget; see engine/include/banz/spec_verify.hpp.
#include "banz/spec_verify.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <utility>

namespace banz::spec {

namespace {

constexpr double kTwoPow53Inv = 1.0 / 9007199254740992.0;

struct Scored {
    float   z  = 0.0f;
    int32_t id = -1;
};

// Finite candidates scaled by 1 / temperature, best first, lowest id on ties.
std::vector<Scored> sorted_scores(std::span<const int32_t> ids, std::span<const float> logits, float inv_temp) {
    std::vector<Scored> live;
    live.reserve(ids.size());
    for (size_t i = 0u; i < ids.size(); ++i) {
        if (ids[i] >= 0 && std::isfinite(logits[i])) live.push_back({logits[i] * inv_temp, ids[i]});
    }
    std::sort(live.begin(), live.end(),
              [](const Scored& a, const Scored& b) { return (a.z != b.z) ? (a.z > b.z) : (a.id < b.id); });
    return live;
}

// Count kept by the nucleus cut over softmax weights `w` (best first) at `top_p`.
size_t nucleus_count(const std::vector<double>& w, float top_p) {
    if (!(top_p > 0.0f && top_p < 1.0f)) return w.size();
    const double total = std::accumulate(w.begin(), w.end(), 0.0);
    double cum = 0.0;
    for (size_t i = 0u; i < w.size(); ++i) {
        cum += w[i];
        if (cum >= double(top_p) * total) return i + 1u;
    }
    return w.size();
}

// One id from non-negative weights `w` over `ids` with uniform `u`; -1 when no weight is positive.
int32_t draw_weighted(const std::vector<int32_t>& ids, const std::vector<double>& w, double u) noexcept {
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

// Rejection draw from renorm(max(0, p - q)) over p's candidates; a null q is one-hot on `guess`. Falls back to p
// when rounding leaves no mass (p equal to q up to rounding).
int32_t draw_residual(const SparseDist& p, const SparseDist* q, int32_t guess, double u) {
    std::vector<double> w(p.ids.size(), 0.0);
    for (size_t i = 0u; i < p.ids.size(); ++i) {
        const double qx = q ? q->prob_of(p.ids[i]) : (p.ids[i] == guess ? 1.0 : 0.0);
        w[i] = std::max(0.0, p.probs[i] - qx);
    }
    const int32_t tok = draw_weighted(p.ids, w, u);
    return tok >= 0 ? tok : draw_from(p, u);
}

uint32_t mulhilo(uint32_t a, uint32_t b, uint32_t& hi) noexcept {
    const uint64_t prod = uint64_t(a) * uint64_t(b);
    hi = uint32_t(prod >> 32u);
    return uint32_t(prod);
}

double unit_from(uint32_t hi_word, uint32_t lo_word) noexcept {
    const uint64_t bits = (uint64_t(hi_word) << 32u) | uint64_t(lo_word);
    return double(bits >> 11u) * kTwoPow53Inv;
}

// Guess counts filling up to `extra` rows, each to the likeliest lane below its cap.
std::vector<uint32_t> fill_guesses(std::span<const double> accepts, std::span<const uint32_t> caps, uint32_t extra) {
    std::vector<uint32_t> ks(accepts.size(), 0u);
    for (uint32_t r = 0u; r < extra; ++r) {
        const size_t i = likeliest_lane(ks, accepts, caps);
        if (i >= ks.size()) break;
        ++ks[i];
    }
    return ks;
}

double plan_tokens(std::span<const double> accepts, const std::vector<uint32_t>& ks) noexcept {
    double tokens = 0.0;
    for (size_t i = 0u; i < ks.size(); ++i) tokens += expected_tokens(accepts[i], ks[i]);
    return tokens;
}

// Every lane at its cap, rows padded to the smallest bucket that holds them (unpadded when none does).
// The rate is unknown there, so `tokens_per_ms` stays 0.
LanePlan capped_plan(std::span<const uint32_t> caps, std::span<const uint32_t> buckets) {
    LanePlan plan;
    plan.ks.assign(caps.begin(), caps.end());
    const uint32_t rows = uint32_t(caps.size()) + std::accumulate(caps.begin(), caps.end(), 0u);
    const auto it = std::find_if(buckets.begin(), buckets.end(), [rows](uint32_t b) { return b >= rows; });
    plan.rows = (it == buckets.end()) ? rows : *it;
    return plan;
}

} // namespace

bool SampleShape::greedy() const noexcept { return !std::isfinite(temperature) || temperature <= 1e-6f; }

double SparseDist::prob_of(int32_t tok) const noexcept {
    for (size_t i = 0u; i < ids.size(); ++i) {
        if (ids[i] == tok) return probs[i];
    }
    return 0.0;
}

void SparseDist::clear() noexcept {
    ids.clear();
    probs.clear();
}

void shape_dist(std::span<const int32_t> ids, std::span<const float> logits, const SampleShape& shape,
                SparseDist& out) {
    out.clear();
    if (ids.size() != logits.size()) return;
    const bool greedy = shape.greedy();
    std::vector<Scored> live = sorted_scores(ids, logits, greedy ? 1.0f : 1.0f / shape.temperature);
    if (live.empty()) return;
    size_t keep = greedy ? 1u : live.size();
    if (shape.top_k > 0) keep = std::min(keep, size_t(shape.top_k));
    std::vector<double> w(keep);
    for (size_t i = 0u; i < keep; ++i) w[i] = std::exp(double(live[i].z) - double(live[0].z));
    w.resize(nucleus_count(w, shape.top_p));
    const double total = std::accumulate(w.begin(), w.end(), 0.0);
    for (size_t i = 0u; i < w.size(); ++i) {
        out.ids.push_back(live[i].id);
        out.probs.push_back(w[i] / total);
    }
}

int32_t draw_from(const SparseDist& d, double u) noexcept { return draw_weighted(d.ids, d.probs, u); }

std::array<uint32_t, 4> philox4x32_10(std::array<uint32_t, 4> ctr, std::array<uint32_t, 2> key) noexcept {
    for (int round = 0; round < 10; ++round) {
        uint32_t hi0 = 0u, hi1 = 0u;
        const uint32_t lo0 = mulhilo(0xD2511F53u, ctr[0], hi0);
        const uint32_t lo1 = mulhilo(0xCD9E8D57u, ctr[2], hi1);
        ctr = {hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0};
        key[0] += 0x9E3779B9u;
        key[1] += 0xBB67AE85u;
    }
    return ctr;
}

UniformPair lane_uniforms(const DrawKey& key, uint64_t position, DrawStream stream) noexcept {
    const std::array<uint32_t, 4> r = philox4x32_10(
        {uint32_t(position), uint32_t(position >> 32u), static_cast<uint32_t>(stream), key.lane},
        {uint32_t(key.seed), uint32_t(key.seed >> 32u)});
    return {unit_from(r[0], r[1]), unit_from(r[2], r[3])};
}

ChainResult verify_chain(std::span<const SparseDist> p_rows, std::span<const SparseDist> q_rows,
                         std::span<const int32_t> drafts, const DrawKey& key, uint64_t base_pos) noexcept {
    ChainResult out{};
    const size_t n = drafts.size();
    if (p_rows.size() != n + 1u || (!q_rows.empty() && q_rows.size() != n)) return out;
    for (size_t j = 0u; j < n; ++j) {
        const UniformPair u = lane_uniforms(key, base_pos + j, DrawStream::kVerify);
        const SparseDist* q = q_rows.empty() ? nullptr : &q_rows[j];
        const double qd = q ? q->prob_of(drafts[j]) : 1.0;
        if (!(qd > 0.0)) {
            out.next = draw_from(p_rows[j], u.b); // the guesser gave this guess no mass: drop it, draw from p
            return out;
        }
        if (u.a * qd < p_rows[j].prob_of(drafts[j])) {
            ++out.kept;
            continue;
        }
        out.next = draw_residual(p_rows[j], q, drafts[j], u.b);
        return out;
    }
    out.next = draw_from(p_rows[n], lane_uniforms(key, base_pos + n, DrawStream::kVerify).b);
    return out;
}

namespace {

// (pred[prev] * proj) . succ[cand]; 0 when either side is not a token (the card's unary only fallback).
float pair_score(const PairTables& t, const float* proj, int32_t prev, int32_t cand) noexcept {
    if (!t.has(prev) || !t.has(cand)) return 0.0f;
    const float* pr = t.pred + size_t(prev) * t.rank;
    const float* sc = t.succ + size_t(cand) * t.rank;
    float dot = 0.0f;
    for (uint32_t r = 0u; r < t.rank; ++r) dot += pr[r] * proj[r] * sc[r];
    return dot;
}

} // namespace

uint32_t draw_walk(const PairTables& t, const WalkRows& rows, uint32_t steps, int32_t anchor, const SampleShape& shape,
                   const DrawKey& key, uint64_t base_pos, std::span<int32_t> guesses, std::vector<SparseDist>& q_rows) {
    q_rows.clear();
    if (!t.ready() || rows.k_in == 0u || !rows.ids || !rows.unary || !rows.proj) return 0u;
    const size_t n = std::min<size_t>(steps, guesses.size());
    std::vector<float> score(rows.k_in);
    int32_t prev = anchor;
    for (size_t s = 0u; s < n; ++s) {
        const std::span<const int32_t> ids(rows.ids + s * rows.k_in, rows.k_in);
        const float* unary = rows.unary + s * rows.k_in;
        const float* proj = rows.proj + s * t.rank;
        for (uint32_t k = 0u; k < rows.k_in; ++k) {
            score[k] = t.has(ids[k]) ? unary[k] + pair_score(t, proj, prev, ids[k]) : -INFINITY;
        }
        SparseDist q;
        shape_dist(ids, score, shape, q);
        const int32_t g = draw_from(q, lane_uniforms(key, base_pos + s, DrawStream::kDraft).a);
        if (g < 0) break;
        guesses[s] = g;
        q_rows.push_back(std::move(q));
        prev = g;
    }
    return uint32_t(q_rows.size());
}

std::vector<uint32_t> parse_row_buckets(const char* text) {
    std::vector<uint32_t> out;
    if (text == nullptr || *text == '\0') return out;
    const char* p = text;
    while (*p != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(p, &end, 10);
        if (end == p || v == 0ul || v > 0xFFFFul || (*end != ',' && *end != '\0')) return {};
        out.push_back(uint32_t(v));
        p = (*end == ',') ? end + 1 : end;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::vector<uint32_t> default_row_buckets() { return {8u, 16u, 24u, 32u, 48u, 64u, 96u, 128u}; }

LanePlan plan_lane_budget(const StepTimeLine& line, std::span<const double> accepts,
                          std::span<const uint32_t> caps, std::span<const uint32_t> buckets) {
    const auto lanes = static_cast<uint32_t>(accepts.size());
    if (lanes == 0u || caps.size() != accepts.size()) return {};
    if (!line.known() || !(line.predict(0.0) > 0.0)) return capped_plan(caps, buckets);
    LanePlan best{std::vector<uint32_t>(lanes, 0u), lanes, double(lanes) / line.predict(0.0)};
    for (uint32_t rows : buckets) {
        if (rows <= lanes) continue;
        std::vector<uint32_t> ks = fill_guesses(accepts, caps, rows - lanes);
        const double rate = plan_tokens(accepts, ks) / line.predict(double(rows - lanes));
        if (rate > best.tokens_per_ms * (1.0 + 1e-9)) best = {std::move(ks), rows, rate};
    }
    return best;
}

} // namespace banz::spec
