// Cross-chat suffix drafts (engine/include/banz/suffix_draft.hpp): continuation found across chats, frequency and
// score drive the draft, bounded memory, and sampled proposals stay lossless through verify_chain (chi-square at
// p = 0.001 over 200,000 seeds).
#include "banz/suffix_draft.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

namespace sv = banz::spec;

static int g_failures = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

static double chi2_crit(double dof) {
    const double z = 3.090, h = 2.0 / (9.0 * dof);
    return dof * std::pow(1.0 - h + z * std::sqrt(h), 3.0);
}

static void test_cross_chat_continuation() {
    sv::SuffixDrafter d;
    const std::vector<int32_t> a = {5, 9, 1, 2, 3, 4, 6, 7};
    d.observe(100u, a);
    const std::vector<int32_t> tail = {42, 1, 2};
    const sv::SuffixProposal p = d.propose(tail, nullptr, 0u);
    check(p.drafts == std::vector<int32_t>({3, 4, 6, 7}), "other chat's continuation drafted");
    check(p.q_rows.empty() && std::fabs(p.expected_kept - 4.0) < 1e-12, "greedy: point mass, every share 1");
    check(d.propose(std::vector<int32_t>{42, 43}, nullptr, 0u).drafts.empty(), "no match: no draft");
    check(d.propose(std::vector<int32_t>{3}, nullptr, 0u).drafts.empty(), "tail under min_match: no draft");
}

static void test_frequency_and_score() {
    sv::SuffixConfig cfg;
    cfg.min_score = 0.5;
    sv::SuffixDrafter d(cfg);
    for (uint64_t c = 0u; c < 3u; ++c) d.observe(c, std::vector<int32_t>{1, 2, 3, 8, 9});
    d.observe(7u, std::vector<int32_t>{1, 2, 4, 8, 9});
    const sv::SuffixProposal p = d.propose(std::vector<int32_t>{1, 2}, nullptr, 0u);
    check(!p.drafts.empty() && p.drafts[0] == 3, "most counted child first");
    check(p.drafts.size() == 3u && std::fabs(p.expected_kept - 3 * 0.75) < 1e-12, "path score 0.75 keeps 3 guesses");
    cfg.min_score = 0.8;
    sv::SuffixDrafter strict(cfg);
    for (uint64_t c = 0u; c < 3u; ++c) strict.observe(c, std::vector<int32_t>{1, 2, 3, 8, 9});
    strict.observe(7u, std::vector<int32_t>{1, 2, 4, 8, 9});
    check(strict.propose(std::vector<int32_t>{1, 2}, nullptr, 0u).drafts.empty(), "score under min: no draft");
}

static void test_incremental_and_bounds() {
    sv::SuffixConfig cfg;
    cfg.max_nodes = 64u;
    cfg.max_depth = 4u;
    sv::SuffixDrafter d(cfg);
    d.observe(1u, std::vector<int32_t>{10, 11});
    d.observe(1u, std::vector<int32_t>{12, 13}); // same chat, written later: suffixes continue across calls
    check(d.propose(std::vector<int32_t>{10, 11}, nullptr, 0u).drafts == std::vector<int32_t>({12, 13}),
          "suffixes continue across observe calls");
    d.forget(1u);
    d.observe(1u, std::vector<int32_t>{50});
    check(d.propose(std::vector<int32_t>{13, 50}, nullptr, 0u).drafts.empty(), "forget ends the chat's suffixes");
    for (int32_t t = 0; t < 400; ++t) d.observe(2u, std::vector<int32_t>{t});
    check(d.node_count() <= 64u, "trie stays under max_nodes");
}

// Sampled proposals: the written token after `tail` follows p whatever the trie holds.
static void test_sampled_lossless() {
    sv::SuffixDrafter d;
    for (uint64_t c = 0u; c < 4u; ++c) d.observe(c, std::vector<int32_t>{1, 2, int32_t(3 + c % 2), 6});
    sv::SparseDist p;
    p.ids = {3, 4, 5, 6};
    p.probs = {0.1, 0.2, 0.3, 0.4};
    std::map<int32_t, uint64_t> counts;
    const uint32_t n = 200000u;
    for (uint32_t s = 0u; s < n; ++s) {
        const sv::DrawKey key{s, 9u};
        const sv::SuffixProposal pr = d.propose(std::vector<int32_t>{1, 2}, &key, 0u);
        const std::vector<sv::SparseDist> p_rows(pr.drafts.size() + 1u, p);
        const sv::ChainResult r = sv::verify_chain(p_rows, pr.q_rows, pr.drafts, key, 0u);
        ++counts[r.kept > 0u ? pr.drafts[0] : r.next];
    }
    double chi = 0.0;
    for (size_t i = 0u; i < p.ids.size(); ++i) {
        const double want = n * p.probs[i], got = double(counts[p.ids[i]]);
        chi += (got - want) * (got - want) / want;
    }
    check(counts.size() == 4u && chi < chi2_crit(3.0), "sampled suffix drafts: first token follows p");
}

int main() {
    test_cross_chat_continuation();
    test_frequency_and_score();
    test_incremental_and_bounds();
    test_sampled_lossless();
    if (g_failures == 0) std::printf("test_suffix_draft: all checks passed\n");
    return g_failures == 0 ? 0 : 1;
}
