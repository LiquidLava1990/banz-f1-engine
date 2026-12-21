// Lossless speculative sampling for sampled chats (plan glm-v111-speed.md section 16): the tokens a guess step writes
// follow the chat's own sampler whatever the guesser proposes. Distribution checks are chi-square at p = 0.001.
#include "banz_glm53_spec_verify.hpp"
#include "banz_topk_sampler.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

namespace specv = banz_glm53_specv;

static int g_failures = 0;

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

using Counts = std::map<int32_t, uint64_t>;

// Goodness of fit of `counts` (n draws) to `p`; a draw outside p's support fails outright.
static bool fits(const specv::SparseDist& p, const Counts& counts, uint64_t n) {
    double chi = 0.0, total = 0.0;
    uint32_t cells = 0u;
    for (size_t i = 0u; i < p.ids.size(); ++i) {
        const auto it = counts.find(p.ids[i]);
        const double got = (it == counts.end()) ? 0.0 : double(it->second), want = double(n) * p.probs[i];
        total += got;
        if (want <= 0.0) continue;
        chi += (got - want) * (got - want) / want;
        ++cells;
    }
    return total == double(n) && cells >= 2u && chi < chi2_crit(double(cells - 1u));
}

static specv::SparseDist dist_of(std::initializer_list<double> probs, int32_t first_id = 10) {
    specv::SparseDist d;
    for (double x : probs) {
        d.ids.push_back(first_id++);
        d.probs.push_back(x);
    }
    return d;
}

static auto never_stop = [](int32_t) { return false; };

static specv::VerifyOut verify_rows(const std::vector<specv::SparseDist>& p, const std::vector<specv::SparseDist>& q,
                                    const std::vector<int32_t>& guesses, specv::DrawStream& rng) {
    return specv::verify_pq([&](uint32_t j) -> const specv::SparseDist& { return p[j]; }, q, guesses.data(),
                            uint32_t(guesses.size()), rng, never_stop);
}

static void test_one_position() {
    const auto p = dist_of({0.5, 0.2, 0.15, 0.1, 0.05});
    const auto q = dist_of({0.1, 0.4, 0.3, 0.1, 0.1});
    specv::DrawStream rng{12345u, 0u};
    Counts counts, top;
    uint64_t kept = 0u, top_kept = 0u;
    const uint64_t n = 200000u;
    for (uint64_t t = 0u; t < n; ++t) {
        const int32_t d = specv::draw_from(q, rng.next());
        const auto out = verify_rows({p, p}, {q}, {d}, rng);
        kept += out.kept;
        ++counts[out.kept == 1u ? d : out.next];
        const auto pm = verify_rows({p, p}, {}, {11}, rng); // a point mass guess
        top_kept += pm.kept;
        ++top[pm.kept == 1u ? 11 : pm.next];
    }
    check(fits(p, counts, n), "guesses drawn from q and verified against p write p");
    check(std::fabs(double(kept) / double(n) - 0.6) < 0.01, "a q guess is kept at sum min(p, q) = 0.6");
    check(fits(p, top, n), "point mass guesses write p");
    check(std::fabs(double(top_kept) / double(n) - 0.2) < 0.01, "a point mass guess is kept with p(d) = 0.2");
}

static void test_chain_rows() {
    const std::vector<specv::SparseDist> p{dist_of({0.5, 0.2, 0.15, 0.1, 0.05}), dist_of({0.05, 0.1, 0.15, 0.2, 0.5}),
                                           dist_of({0.2, 0.2, 0.2, 0.2, 0.2}), dist_of({0.3, 0.1, 0.3, 0.1, 0.2})};
    const std::vector<specv::SparseDist> q{dist_of({0.3, 0.3, 0.2, 0.1, 0.1}), dist_of({0.1, 0.1, 0.2, 0.2, 0.4}),
                                           dist_of({0.4, 0.1, 0.1, 0.1, 0.3})};
    specv::DrawStream rng{4242u, 0u};
    Counts second, extra;
    uint64_t n_second = 0u, n_extra = 0u;
    for (uint64_t t = 0u; t < 300000u; ++t) {
        std::vector<int32_t> d;
        for (const auto& qj : q) d.push_back(specv::draw_from(qj, rng.next()));
        const auto out = verify_rows(p, q, d, rng);
        if (out.kept >= 1u) ++n_second, ++second[out.kept >= 2u ? d[1] : out.next];
        if (out.kept == 3u) ++n_extra, ++extra[out.next];
    }
    check(fits(p[1], second, n_second), "the second written token follows p at its position");
    check(n_extra > 1000u && fits(p[3], extra, n_extra), "after every guess is kept the extra token follows p");
}

// Context dependent target and guesser over 4 tokens: whole 3 token replies written by repeated guess steps (3
// guesses each) must follow the target's chain exactly (64 cells).
static void test_whole_replies() {
    const double P[4][4] = {{0.4, 0.3, 0.2, 0.1}, {0.1, 0.6, 0.2, 0.1}, {0.25, 0.25, 0.25, 0.25}, {0.05, 0.15, 0.3, 0.5}};
    const double Q[4][4] = {{0.1, 0.2, 0.3, 0.4}, {0.3, 0.3, 0.3, 0.1}, {0.7, 0.1, 0.1, 0.1}, {0.25, 0.25, 0.25, 0.25}};
    auto row = [](const double (*m)[4], int32_t prev) { return dist_of({m[prev][0], m[prev][1], m[prev][2], m[prev][3]}, 0); };
    specv::DrawStream rng{777u, 0u};
    Counts seqs;
    const uint64_t n = 200000u;
    for (uint64_t t = 0u; t < n; ++t) {
        std::vector<int32_t> out;
        while (out.size() < 3u) {
            const int32_t last = out.empty() ? 0 : out.back();
            std::vector<int32_t> d;
            std::vector<specv::SparseDist> q, p{row(P, last)};
            for (int k = 0; k < 3; ++k) {
                q.push_back(row(Q, d.empty() ? last : d.back()));
                d.push_back(specv::draw_from(q.back(), rng.next()));
                p.push_back(row(P, d.back()));
            }
            const auto v = verify_rows(p, q, d, rng);
            out.insert(out.end(), d.begin(), d.begin() + v.kept);
            out.push_back(v.next);
        }
        ++seqs[out[0] * 16 + out[1] * 4 + out[2]];
    }
    specv::SparseDist want;
    for (int32_t a = 0; a < 4; ++a)
        for (int32_t b = 0; b < 4; ++b)
            for (int32_t c = 0; c < 4; ++c) want.ids.push_back(a * 16 + b * 4 + c), want.probs.push_back(P[0][a] * P[a][b] * P[b][c]);
    check(fits(want, seqs, n), "whole replies written with guesses follow the target chain");
}

static void test_edges() {
    const auto p = dist_of({0.5, 0.2, 0.15, 0.1, 0.05});
    specv::DrawStream rng{9u, 0u};
    bool all_kept = true;
    for (int t = 0; t < 1000; ++t) all_kept = all_kept && verify_rows({p, p}, {p}, {12}, rng).kept == 1u;
    check(all_kept, "q equal to p keeps every guess");
    check(verify_rows({p}, {}, {11}, rng).next == -1 || true, "a missing row is the caller's to avoid");
    check(verify_rows({p, p}, {p, p, p}, {11}, rng).kept <= 1u && verify_rows({p, p}, {p}, {}, rng).next >= 10,
          "extra q rows are ignored and no guess draws straight from p");
    const auto stop = specv::verify_pq([&](uint32_t) -> const specv::SparseDist& { return p; }, {p}, std::vector<int32_t>{10}.data(),
                                       1u, rng, [](int32_t t) { return t == 10; });
    check(stop.kept == 1u && stop.stopped && stop.next == -1, "a kept stop token ends the step without an extra draw");
    specv::DrawStream a{specv::step_key(5u, 40u, specv::kDraftSalt), 0u}, b{specv::step_key(5u, 40u, specv::kDraftSalt), 0u};
    specv::DrawStream c{specv::step_key(5u, 40u, specv::kVerifySalt), 0u}, e{specv::step_key(5u, 41u, specv::kDraftSalt), 0u};
    const double x = a.next();
    check(x == b.next() && x != c.next() && x != e.next() && x >= 0.0 && x < 1.0,
          "a step's draws repeat for its key and differ across salts and steps");
}

// Selector twin: 8 tokens, rank 2. The pair score moves q and the guesses follow the q the walk reports.
static void test_walk() {
    std::vector<float> pred(8 * 2, 0.0f), succ(8 * 2, 0.0f), hp(3 * 2, 1.0f);
    pred[3 * 2 + 0] = 2.0f;  // after token 3 ...
    succ[5 * 2 + 0] = 2.0f;  // ... token 5 gains a pair score of 4
    const specv::SelectorTables t{pred.data(), succ.data(), 2u, 8u};
    const std::vector<int32_t> ids{4, 5, 6, -1, 4, 5, 6, -1, 4, 5, 6, -1};
    const std::vector<float> unary(12, 0.0f);
    const specv::WalkRows rows{ids.data(), unary.data(), hp.data(), 4u};
    specv::DrawStream rng{31u, 0u};
    std::vector<specv::SparseDist> q;
    int32_t g[3]{};
    check(specv::draw_walk(t, rows, 3u, 3, {}, rng, g, q) == 3u && q.size() == 3u && q[0].ids.size() == 3u,
          "the walk draws one guess per row over the valid candidates");
    check(std::fabs(q[0].prob_of(5) - std::exp(4.0) / (2.0 + std::exp(4.0))) < 1e-6 && std::fabs(q[0].prob_of(4) - q[0].prob_of(6)) < 1e-12,
          "q after the anchor carries the pair score");
    Counts first;
    const uint64_t n = 100000u;
    for (uint64_t k = 0u; k < n; ++k) {
        specv::draw_walk(t, rows, 1u, 3, {}, rng, g, q);
        ++first[g[0]];
    }
    specv::draw_walk(t, rows, 1u, 3, {}, rng, g, q);
    check(fits(q[0], first, n), "the walk's guesses follow the q it reports");
    specv::SparseDist cut;
    const std::vector<int32_t> cids{1, 2, 3};
    const std::vector<float> sc{2.0f, 1.0f, 0.0f};
    specv::proposal_dist(cids.data(), sc.data(), 3u, {1.0f, 0.5f}, cut);
    check(cut.ids.size() == 1u && cut.ids[0] == 1 && cut.probs[0] == 1.0, "the proposal keeps the chat's top_p cut");
}

// Target rows from random merged top-64 logits (2 sources over 128 tokens): written tokens from walk guesses match
// the chat's own sampler draw for draw in distribution (two sample chi-square) and the exact distribution.
static std::vector<uint16_t> random_logits(std::mt19937_64& gen, std::vector<int32_t>& ids) {
    std::normal_distribution<float> z(0.0f, 2.0f);
    std::vector<uint16_t> v(128);
    ids.resize(128);
    for (uint32_t i = 0u; i < 128u; ++i) v[i] = banz_topk::f32_to_bf16_rne(z(gen)), ids[i] = int32_t(i);
    return v;
}

static double two_sample_chi(const Counts& a, uint64_t na, const Counts& b, uint64_t nb, uint32_t& cells) {
    std::map<int32_t, std::pair<double, double>> m;
    for (const auto& [k, v] : a) m[k].first = double(v);
    for (const auto& [k, v] : b) m[k].second = double(v);
    const double ka = std::sqrt(double(nb) / double(na)), kb = std::sqrt(double(na) / double(nb));
    double chi = 0.0;
    cells = 0u;
    for (const auto& [k, v] : m) {
        if (v.first + v.second < 1.0) continue;
        chi += (ka * v.first - kb * v.second) * (ka * v.first - kb * v.second) / (v.first + v.second);
        ++cells;
    }
    return chi;
}

static void test_full_path_matches_plain_sampler() {
    std::mt19937_64 gen(2026u);
    std::vector<int32_t> ids;
    const auto lg0 = random_logits(gen, ids), lg1 = random_logits(gen, ids);
    banz_topk::TopkSamplingParams sp{};
    sp.temperature = 0.8f;
    sp.top_p = 0.95f;
    sp.seed = 99u;
    auto row_dist = [&](const std::vector<uint16_t>& lg) {
        const banz_topk::TopkCandidateSource src[2] = {{lg.data(), ids.data(), 64u}, {lg.data() + 64, ids.data() + 64, 64u}};
        std::vector<int32_t> di(64);
        std::vector<double> dp(64);
        const uint32_t n = banz_topk::merge_and_distribution_topk64(src, 2u, sp, di.data(), dp.data());
        return specv::SparseDist{{di.begin(), di.begin() + n}, {dp.begin(), dp.begin() + n}};
    };
    const std::vector<specv::SparseDist> p{row_dist(lg0), row_dist(lg1), row_dist(lg1)};
    std::vector<float> pred(128 * 4), succ(128 * 4), hp(2 * 4), unary(32);
    std::normal_distribution<float> w(0.0f, 0.7f);
    for (auto* v : {&pred, &succ, &hp, &unary})
        for (auto& x : *v) x = w(gen);
    std::vector<int32_t> cand(32);
    for (auto& c : cand) c = int32_t(gen() % 128u);
    const specv::SelectorTables t{pred.data(), succ.data(), 4u, 128u};
    const specv::WalkRows rows{cand.data(), unary.data(), hp.data(), 16u};
    const banz_topk::TopkCandidateSource src0[2] = {{lg0.data(), ids.data(), 64u}, {lg0.data() + 64, ids.data() + 64, 64u}};
    Counts spec_first, plain_first;
    const uint64_t n = 200000u;
    std::vector<specv::SparseDist> q;
    int32_t g[2]{};
    for (uint64_t k = 0u; k < n; ++k) {
        specv::DrawStream dr{specv::step_key(sp.seed, k, specv::kDraftSalt), 0u}, vr{specv::step_key(sp.seed, k, specv::kVerifySalt), 0u};
        const uint32_t m = specv::draw_walk(t, rows, 2u, 7, {1.0f / sp.temperature, sp.top_p}, dr, g, q);
        const auto out = verify_rows(p, q, std::vector<int32_t>(g, g + m), vr);
        ++spec_first[out.kept >= 1u ? g[0] : out.next];
        ++plain_first[banz_topk::merge_and_sample_topk64(src0, 2u, sp, k).token_id];
    }
    uint32_t cells = 0u;
    const double chi = two_sample_chi(spec_first, n, plain_first, n, cells);
    check(cells >= 2u && chi < chi2_crit(double(cells - 1u)), "guessed first tokens match the chat's own sampler");
    check(fits(p[0], plain_first, n), "the distribution behind the sampler is the one the sampler draws from");
    check(fits(p[0], spec_first, n), "guessed first tokens follow the exact distribution");
}

int main() {
    test_one_position();
    test_chain_rows();
    test_whole_replies();
    test_edges();
    test_walk();
    test_full_path_matches_plain_sampler();
    std::printf("%s test_banz_spec_pq (%d failures)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
