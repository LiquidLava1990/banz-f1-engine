// Lossless speculative verify and the per-lane guess budget (engine/include/banz/spec_verify.hpp). Distribution checks
// are chi-square at p = 0.001 over 200,000 seeds per case: the tokens a guess step writes must follow plain sampling
// from p whatever the guesser proposes.
#include "banz/spec_verify.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <vector>

namespace sv = banz::spec;

static int g_failures = 0;
static constexpr uint32_t kSeeds = 200000u;
static constexpr int32_t kVocab = 6;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

// Chi-square critical value at p = 0.001 (Wilson and Hilferty).
static double chi2_crit(double dof) {
    const double z = 3.090, h = 2.0 / (9.0 * dof);
    return dof * std::pow(1.0 - h + z * std::sqrt(h), 3.0);
}

using Counts = std::map<int64_t, uint64_t>;
using Expected = std::map<int64_t, double>;

// Goodness of fit of `counts` (n draws) to `want` (probabilities by key); a draw outside `want` fails outright.
static bool fits(const Expected& want, const Counts& counts, uint64_t n) {
    double chi = 0.0;
    uint32_t cells = 0u;
    for (const auto& [key, got] : counts) {
        if (want.find(key) == want.end() && got > 0u) return false;
    }
    for (const auto& [key, prob] : want) {
        const auto it = counts.find(key);
        const double got = (it == counts.end()) ? 0.0 : double(it->second), exp = double(n) * prob;
        if (exp <= 0.0) continue;
        chi += (got - exp) * (got - exp) / exp;
        ++cells;
    }
    return cells < 2u || chi < chi2_crit(double(cells - 1u));
}

// A toy model: the logits of the row after token `prev` (a different row per previous token).
using LogitFn = std::function<std::vector<float>(int32_t prev)>;

static std::vector<int32_t> vocab_ids() {
    std::vector<int32_t> ids(kVocab);
    std::iota(ids.begin(), ids.end(), 0);
    return ids;
}

static sv::SparseDist row_of(const LogitFn& f, int32_t prev, const sv::SampleShape& shape) {
    sv::SparseDist d;
    const std::vector<float> lg = f(prev);
    const std::vector<int32_t> ids = vocab_ids();
    sv::shape_dist(ids, lg, shape, d);
    return d;
}

struct Case {
    const char*     name;
    LogitFn         p_logits;
    LogitFn         q_logits;
    sv::SampleShape shape;
    uint32_t        n_guess;
    bool            point_mass; // deterministic guesser: guess = best token of q, q rows not passed
};

// Guesses for one step after `prev`, drawn from q on the draft stream (or q's best token for a point mass guesser).
static void draft_step(const Case& c, int32_t prev, const sv::DrawKey& key, uint64_t pos,
                       std::vector<int32_t>& drafts, std::vector<sv::SparseDist>& q_rows) {
    drafts.clear();
    q_rows.clear();
    for (uint32_t j = 0u; j < c.n_guess; ++j) {
        sv::SparseDist q = row_of(c.q_logits, prev, c.shape);
        const int32_t d = c.point_mass ? q.ids[0] : sv::draw_from(q, sv::lane_uniforms(key, pos + j, sv::DrawStream::kDraft).a);
        drafts.push_back(d);
        if (!c.point_mass) q_rows.push_back(std::move(q));
        prev = d;
    }
}

// Writes `len` tokens after `anchor` with guess steps; returns them.
static std::vector<int32_t> write_tokens(const Case& c, int32_t anchor, uint64_t seed, uint32_t len) {
    std::vector<int32_t> out, drafts;
    std::vector<sv::SparseDist> q_rows, p_rows;
    const sv::DrawKey key{seed, 7u};
    while (out.size() < len) {
        const int32_t prev = out.empty() ? anchor : out.back();
        draft_step(c, prev, key, out.size(), drafts, q_rows);
        p_rows.clear();
        for (uint32_t j = 0u; j <= c.n_guess; ++j) p_rows.push_back(row_of(c.p_logits, j ? drafts[j - 1u] : prev, c.shape));
        const sv::ChainResult r = sv::verify_chain(p_rows, q_rows, drafts, key, out.size());
        for (uint32_t j = 0u; j < r.kept; ++j) out.push_back(drafts[j]);
        if (r.next < 0) break;
        out.push_back(r.next);
    }
    out.resize(len, -1);
    return out;
}

// Joint law of the first three written tokens under plain sampling from p.
static Expected triple_law(const Case& c, int32_t anchor) {
    Expected e;
    const sv::SparseDist p0 = row_of(c.p_logits, anchor, c.shape);
    for (size_t a = 0u; a < p0.ids.size(); ++a) {
        const sv::SparseDist p1 = row_of(c.p_logits, p0.ids[a], c.shape);
        for (size_t b = 0u; b < p1.ids.size(); ++b) {
            const sv::SparseDist p2 = row_of(c.p_logits, p1.ids[b], c.shape);
            for (size_t k = 0u; k < p2.ids.size(); ++k) {
                const int64_t key = (int64_t(p0.ids[a]) * kVocab + p1.ids[b]) * kVocab + p2.ids[k];
                e[key] += p0.probs[a] * p1.probs[b] * p2.probs[k];
            }
        }
    }
    return e;
}

static void check_case(const Case& c) {
    Counts counts;
    for (uint32_t s = 0u; s < kSeeds; ++s) {
        const std::vector<int32_t> t = write_tokens(c, 1, 0x1000u + s, 3u);
        ++counts[(int64_t(t[0]) * kVocab + t[1]) * kVocab + t[2]];
    }
    check(fits(triple_law(c, 1), counts, kSeeds), c.name);
}

// Logit tables: row after `prev` shifts with prev so p depends on context.
static std::vector<float> peaked(int32_t prev) {
    std::vector<float> l(kVocab);
    for (int32_t i = 0; i < kVocab; ++i) l[size_t(i)] = float(((i + prev) % kVocab) == 0 ? 2.5 : 0.3 * i);
    return l;
}
static std::vector<float> flat(int32_t prev) {
    std::vector<float> l(kVocab);
    for (int32_t i = 0; i < kVocab; ++i) l[size_t(i)] = float(0.1 * ((i * 3 + prev) % kVocab));
    return l;
}
static std::vector<float> far_q(int32_t prev) {
    std::vector<float> l(kVocab);
    for (int32_t i = 0; i < kVocab; ++i) l[size_t(i)] = float(-1.5 * ((i + 2 * prev) % kVocab));
    return l;
}
static std::vector<float> low_half(int32_t) { return {0.0f, 0.0f, 0.0f, -INFINITY, -INFINITY, -INFINITY}; }
static std::vector<float> high_half(int32_t) { return {-INFINITY, -INFINITY, -INFINITY, 0.5f, 0.0f, 1.0f}; }

static void test_distribution_cases() {
    const sv::SampleShape t1{1.0f, 0, 1.0f}, t07p09{0.7f, 0, 0.9f}, t15k3{1.5f, 3, 1.0f}, t1p05k4{1.0f, 4, 0.5f};
    const Case cases[] = {
        {"chain 4: T=1, q far from p", peaked, far_q, t1, 4u, false},
        {"chain 4: T=0.7 top_p 0.9, flat q", peaked, flat, t07p09, 4u, false},
        {"chain 2: T=1.5 top_k 3, q far", flat, far_q, t15k3, 2u, false},
        {"chain 3: T=1 top_k 4 top_p 0.5", peaked, flat, t1p05k4, 3u, false},
        {"chain 1: T=1 single guess", flat, peaked, t1, 1u, false},
        {"chain 4: deterministic guesser (point mass q)", peaked, far_q, t1, 4u, true},
        {"chain 3: p equals q", peaked, peaked, t07p09, 3u, false},
        {"chain 2: disjoint supports (all rejected)", low_half, high_half, t1, 2u, false},
    };
    for (const Case& c : cases) check_case(c);
}

// Kept-first-guess rate equals sum min(p, q) within 5 standard errors.
static void test_acceptance_rate() {
    const sv::SampleShape shape{1.0f, 0, 1.0f};
    const sv::SparseDist p = row_of(peaked, 1, shape), q = row_of(far_q, 1, shape);
    double want = 0.0;
    for (size_t i = 0u; i < p.ids.size(); ++i) want += std::min(p.probs[i], q.prob_of(p.ids[i]));
    uint64_t kept = 0u;
    for (uint32_t s = 0u; s < kSeeds; ++s) {
        const sv::DrawKey key{s, 3u};
        const int32_t d = sv::draw_from(q, sv::lane_uniforms(key, 0u, sv::DrawStream::kDraft).a);
        const sv::SparseDist prow[2] = {p, p}, qrow[1] = {q};
        const int32_t drafts[1] = {d};
        kept += sv::verify_chain(prow, qrow, drafts, key, 0u).kept;
    }
    const double got = double(kept) / kSeeds, se = std::sqrt(want * (1.0 - want) / kSeeds);
    check(std::fabs(got - want) < 5.0 * se, "acceptance rate equals sum min(p, q)");
}

// A guess q gave no mass is dropped and the token follows p.
static void test_q_zero() {
    const sv::SampleShape shape{1.0f, 0, 1.0f};
    const sv::SparseDist p = row_of(peaked, 0, shape), q = row_of(low_half, 0, shape);
    Counts counts;
    bool all_dropped = true;
    for (uint32_t s = 0u; s < kSeeds; ++s) {
        const sv::SparseDist prow[2] = {p, p}, qrow[1] = {q};
        const int32_t drafts[1] = {5}; // q(5) = 0
        const sv::ChainResult r = sv::verify_chain(prow, qrow, drafts, sv::DrawKey{s, 1u}, 9u);
        all_dropped = all_dropped && r.kept == 0u;
        ++counts[r.next];
    }
    Expected e;
    for (size_t i = 0u; i < p.ids.size(); ++i) e[p.ids[i]] = p.probs[i];
    check(all_dropped, "q(x) = 0: guess never kept");
    check(fits(e, counts, kSeeds), "q(x) = 0: token follows p");
}

static void test_all_kept_and_all_rejected() {
    const sv::SampleShape shape{1.0f, 0, 1.0f};
    bool all_kept = true, none_kept = true;
    for (uint32_t s = 0u; s < 20000u; ++s) {
        const sv::DrawKey key{s, 2u};
        const sv::SparseDist p = row_of(flat, 2, shape), lo = row_of(low_half, 0, shape), hi = row_of(high_half, 0, shape);
        const int32_t d = sv::draw_from(p, sv::lane_uniforms(key, 0u, sv::DrawStream::kDraft).a);
        const sv::SparseDist same_p[3] = {p, p, p}, same_q[2] = {p, p};
        const int32_t same_d[2] = {d, d};
        all_kept = all_kept && sv::verify_chain(same_p, same_q, same_d, key, 0u).kept == 2u;
        const int32_t dh = sv::draw_from(hi, sv::lane_uniforms(key, 0u, sv::DrawStream::kDraft).a);
        const sv::SparseDist lo_p[2] = {lo, lo}, hi_q[1] = {hi};
        const int32_t hi_d[1] = {dh};
        const sv::ChainResult r = sv::verify_chain(lo_p, hi_q, hi_d, key, 0u);
        none_kept = none_kept && r.kept == 0u && r.next >= 0 && r.next < 3;
    }
    check(all_kept, "p = q: every guess kept");
    check(none_kept, "disjoint p and q: every guess rejected, next from p");
}

// Temperature 0: the written chain is the greedy chain bit for bit, with any q and any draws.
static void test_greedy_bit_identical() {
    std::mt19937_64 rng(42u);
    std::uniform_real_distribution<float> lg(-4.0f, 4.0f);
    const std::vector<int32_t> ids = vocab_ids();
    const sv::SampleShape greedy{0.0f, 0, 1.0f}, warm{1.0f, 0, 1.0f};
    bool same = true;
    for (uint32_t t = 0u; t < 20000u; ++t) {
        std::vector<sv::SparseDist> p(5), q(4);
        std::vector<int32_t> argmax(5), drafts(4);
        for (uint32_t j = 0u; j < 5u; ++j) {
            std::vector<float> row(kVocab);
            for (float& x : row) x = (rng() % 7u == 0u) ? 1.0f : lg(rng); // ties on purpose
            sv::shape_dist(ids, row, greedy, p[j]);
            argmax[j] = int32_t(std::max_element(row.begin(), row.end()) - row.begin());
            if (j < 4u) sv::shape_dist(ids, row, warm, q[j]);
        }
        for (uint32_t j = 0u; j < 4u; ++j) drafts[j] = (rng() % 3u == 0u) ? int32_t(rng() % kVocab) : argmax[j];
        const sv::ChainResult r = sv::verify_chain(p, (t % 2u) ? std::span<const sv::SparseDist>{} : q, drafts,
                                                   sv::DrawKey{t, t}, t);
        uint32_t want = 0u;
        while (want < 4u && drafts[want] == argmax[want]) ++want;
        same = same && r.kept == want && r.next == argmax[want];
    }
    check(same, "temperature 0 equals greedy argmax chain");
}

// Known answers from the Philox-4x32-10 reference (Random123 kat_vectors).
static void test_philox_known_answers() {
    using A4 = std::array<uint32_t, 4>;
    check(sv::philox4x32_10(A4{0u, 0u, 0u, 0u}, {0u, 0u}) == A4{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u},
          "philox zero vector");
    check(sv::philox4x32_10(A4{~0u, ~0u, ~0u, ~0u}, {~0u, ~0u}) ==
              A4{0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu},
          "philox all ones vector");
    check(sv::philox4x32_10(A4{0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}, {0xa4093822u, 0x299f31d0u}) ==
              A4{0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u},
          "philox pi vector");
    const sv::UniformPair u = sv::lane_uniforms({5u, 1u}, 3u, sv::DrawStream::kVerify);
    const sv::UniformPair v = sv::lane_uniforms({5u, 1u}, 3u, sv::DrawStream::kDraft);
    check(u.a >= 0.0 && u.a < 1.0 && u.b >= 0.0 && u.b < 1.0 && u.a != v.a, "lane uniforms in range, streams differ");
}

static void test_shape_dist() {
    const std::vector<int32_t> ids = {10, 11, 12, 13};
    const std::vector<float> lg = {1.0f, 3.0f, 2.0f, -INFINITY};
    sv::SparseDist d;
    sv::shape_dist(ids, lg, {1.0f, 2, 1.0f}, d);
    check(d.ids.size() == 2u && d.ids[0] == 11 && d.ids[1] == 12, "top_k keeps the two best, best first");
    check(std::fabs(d.probs[0] + d.probs[1] - 1.0) < 1e-12, "shaped row sums to 1");
    sv::shape_dist(ids, lg, {1.0f, 0, 0.5f}, d);
    check(d.ids.size() == 1u && d.ids[0] == 11, "top_p 0.5 keeps the best alone");
    sv::shape_dist(ids, lg, {0.0f, 0, 1.0f}, d);
    check(d.ids.size() == 1u && d.ids[0] == 11 && d.probs[0] == 1.0, "greedy is one-hot");
    sv::shape_dist(ids, std::vector<float>{1.0f}, {1.0f, 0, 1.0f}, d);
    check(d.ids.empty(), "length mismatch gives an empty row");
}

static sv::StepTimeLine line_of(double base_ms, double per_row_ms) {
    sv::StepTimeLine line;
    line.seed(base_ms, per_row_ms);
    return line;
}

static uint32_t sum(const std::vector<uint32_t>& v) { return std::accumulate(v.begin(), v.end(), 0u); }

static void test_budget() {
    const std::vector<uint32_t> buckets = {16u, 32u, 64u};
    const std::vector<uint32_t> caps(8u, 7u);
    const sv::LanePlan none = sv::plan_lane_budget(line_of(50.0, 2.0), std::vector<double>(8u, 0.05), caps, buckets);
    check(sum(none.ks) == 0u && none.rows == 8u, "low acceptance: no guesses, plain rows");
    const sv::LanePlan full = sv::plan_lane_budget(line_of(50.0, 0.05), std::vector<double>(8u, 0.9), caps, buckets);
    check(full.rows == 64u && sum(full.ks) == 56u, "high acceptance, cheap rows: largest bucket filled");
    const std::vector<double> mixed = {0.95, 0.9, 0.1, 0.05, 0.9, 0.1, 0.05, 0.0};
    const sv::LanePlan mix = sv::plan_lane_budget(line_of(50.0, 0.6), mixed, caps, buckets);
    check(mix.rows == 8u + sum(mix.ks) && std::find(buckets.begin(), buckets.end(), mix.rows) != buckets.end(),
          "mixed: rows land on a bucket");
    check(mix.ks[0] >= mix.ks[2] && mix.ks[1] >= mix.ks[7] && mix.ks[7] == 0u, "mixed: likely lanes guess more");
    const std::vector<uint32_t> small_caps = {1u, 0u, 2u, 1u};
    const sv::LanePlan capped = sv::plan_lane_budget(line_of(10.0, 0.01), std::vector<double>(4u, 0.9), small_caps, buckets);
    check(capped.ks == small_caps && capped.rows == 16u, "caps honored, rows padded to the bucket");
    const std::vector<uint32_t> caps4(4u, 7u);
    const sv::LanePlan unknown = sv::plan_lane_budget(sv::StepTimeLine{}, std::vector<double>(4u, 0.2), caps4, buckets);
    check(sum(unknown.ks) == 28u && unknown.rows == 32u, "unknown step time: every lane at its cap, smallest bucket");
    check(sv::plan_lane_budget(line_of(10.0, 1.0), {}, {}, buckets).ks.empty(), "no lanes: empty plan");
    check(sv::plan_lane_budget(line_of(10.0, 1.0), std::vector<double>(4u, 0.5), caps, buckets).ks.empty(),
          "caps and lanes differ: empty plan");
}

static void test_parse_buckets() {
    check(sv::parse_row_buckets("32,8,16,16") == std::vector<uint32_t>{8u, 16u, 32u}, "buckets sorted, unique");
    check(sv::parse_row_buckets("8,x").empty() && sv::parse_row_buckets("8,0").empty() &&
              sv::parse_row_buckets("").empty() && sv::parse_row_buckets(nullptr).empty(),
          "malformed buckets give none");
    check(!sv::default_row_buckets().empty(), "default buckets exist");
}

// The guesser's pair walk (DFlash2 selector twin), 8 tokens at rank 2, three identical guess rows: the pair score moves
// q, the guesses follow the q rows the walk reports (pairs included) and a greedy shape is the card's argmax walk.
struct WalkFixture {
    std::vector<float>   pred = std::vector<float>(16, 0.0f), succ = std::vector<float>(16, 0.0f);
    std::vector<float>   proj = std::vector<float>(6, 1.0f), unary = std::vector<float>(12, 0.0f);
    std::vector<int32_t> ids  = {4, 5, 6, -1, 4, 5, 6, -1, 4, 5, 6, -1};

    WalkFixture() {
        pred[3 * 2] = 2.0f; // after token 3 ...
        succ[5 * 2] = 2.0f; // ... token 5 gains a pair score of 4
        pred[5 * 2] = 1.0f; // after token 5, token 5 again gains 2
    }
    sv::PairTables tables() const { return {pred.data(), succ.data(), 2u, 8u}; }
    sv::WalkRows   rows() const { return {ids.data(), unary.data(), proj.data(), 4u}; }
};

static void test_pair_walk() {
    const WalkFixture f;
    const sv::SampleShape t1{1.0f, 0, 1.0f};
    std::vector<sv::SparseDist> q;
    int32_t g[3]{};
    check(sv::draw_walk(f.tables(), f.rows(), 3u, 3, t1, {5u, 1u}, 0u, g, q) == 3u && q.size() == 3u &&
              q[0].ids.size() == 3u,
          "the walk draws one guess per row over the valid candidates");
    check(std::fabs(q[0].prob_of(5) - std::exp(4.0) / (2.0 + std::exp(4.0))) < 1e-6 &&
              std::fabs(q[0].prob_of(4) - q[0].prob_of(6)) < 1e-12,
          "q after the anchor carries the pair score");
    Counts pairs;
    for (uint32_t s = 0u; s < kSeeds; ++s) {
        sv::draw_walk(f.tables(), f.rows(), 2u, 3, t1, {0x2000u + s, 1u}, 40u, g, q);
        ++pairs[int64_t(g[0]) * 8 + g[1]];
    }
    Expected want;
    std::vector<sv::SparseDist> q0, q1;
    int32_t h[1]{};
    sv::draw_walk(f.tables(), f.rows(), 1u, 3, t1, {1u, 1u}, 0u, h, q0);
    for (size_t a = 0u; a < q0[0].ids.size(); ++a) {
        sv::draw_walk(f.tables(), f.rows(), 1u, q0[0].ids[a], t1, {1u, 1u}, 0u, h, q1);
        for (size_t b = 0u; b < q1[0].ids.size(); ++b)
            want[int64_t(q0[0].ids[a]) * 8 + q1[0].ids[b]] = q0[0].probs[a] * q1[0].probs[b];
    }
    check(fits(want, pairs, kSeeds), "the walk's guess pairs follow the q rows it reports");
    check(sv::draw_walk(f.tables(), f.rows(), 3u, 3, sv::SampleShape{}, {5u, 1u}, 0u, g, q) == 3u && g[0] == 5 &&
              q[0].probs[0] == 1.0,
          "a greedy shape walks the best score (the card's argmax walk)");
    check(sv::draw_walk(sv::PairTables{}, f.rows(), 3u, 3, t1, {5u, 1u}, 0u, g, q) == 0u && q.empty(),
          "no pair tables: no guesses");
}

int main() {
    test_philox_known_answers();
    test_shape_dist();
    test_parse_buckets();
    test_budget();
    test_greedy_bit_identical();
    test_all_kept_and_all_rejected();
    test_q_zero();
    test_acceptance_rate();
    test_distribution_cases();
    test_pair_walk();
    if (g_failures == 0) std::printf("test_spec_verify: all checks passed\n");
    return g_failures == 0 ? 0 : 1;
}
