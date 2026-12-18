// CPU shape test: the v1.10 serving pieces at DeepSeek V4.1 Flash 1214 dims (TP8) next to GLM-5.3 Flash (TP4).
// Dims come from each model's config.json (DeepSeek: /mnt/data2/models/DeepSeek-V4.1-Flash-1214/config.json,
// ledger line 3410). Every check runs for both models, so switch night needs no new work for these pieces.
// Returns 0 on PASS.

#include "banz_glm53_p3_helpers.hpp"
#include "banz_glm53_v110.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace v110 = banz_glm53_v110;
namespace p3 = banz_glm53_p3;

namespace {

int g_failed = 0;

void check(bool ok, const char* model, const char* what) {
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "FAIL [%s]: %s\n", model, what);
}

// What the v1.10 serving pieces need to know about a model at its tensor parallel size.
struct ServeShape {
    const char* name;
    uint32_t cards;            // tensor parallel ranks
    uint32_t heads;            // query heads in the model
    uint32_t index_heads;      // sparse indexer heads
    uint32_t index_dim;        // sparse indexer head width
    uint32_t index_topk;       // index entries each row keeps
    uint32_t tokens_per_entry; // tokens behind one index entry (GLM pools of 4; DeepSeek compress ratios 1 and 2)
    uint32_t guess_depth;      // tokens guessed per lane per write step (GLM DFlash2 block 8; DeepSeek 3 MTP layers)
    uint32_t experts;          // routed experts, sharded over the cards (EP = cards)
};

// TP4 first (owner 2:55 AM: "max out 2 on tp4"), TP8 shapes ready for when card 6 is free (owner 2:50 AM).
constexpr ServeShape kGlm53 {"glm53_flash_tp4", 4u, 64u, 32u, 128u, 512u, 4u, 8u, 288u};
constexpr ServeShape kGlm53Tp8 {"glm53_flash_tp8", 8u, 64u, 32u, 128u, 512u, 4u, 8u, 288u};
constexpr ServeShape kDsv41Tp4 {"dsv41_flash_1214_tp4", 4u, 64u, 32u, 128u, 512u, 2u, 3u, 384u};
constexpr ServeShape kDsv41 {"dsv41_flash_1214_tp8", 8u, 64u, 32u, 128u, 512u, 2u, 3u, 384u};

bool spans_cover(uint32_t rows, uint32_t cards) {
    uint32_t next = 0u;
    for (uint32_t r = 0u; r < cards; ++r) {
        const v110::RowSpan s = v110::index_rows_for_rank(rows, r, cards);
        if (s.size() > 0u && s.begin != next) return false;
        next = s.size() > 0u ? s.end : next;
    }
    return next == rows;
}

void test_index_split(const ServeShape& m) {
    for (uint32_t rows : {2048u, 1024u, 512u, 256u, 1000u, 9u}) {
        check(spans_cover(rows, m.cards), m.name, "the cards split every slice size exactly");
    }
    const uint32_t per_card = 2048u / m.cards;
    for (uint32_t r = 0u; r < m.cards; ++r) {
        const v110::RowSpan s = v110::index_rows_for_rank(2048u, r, m.cards);
        check(s.begin == per_card * r && s.size() == per_card, m.name, "a 2,048 row slice splits evenly");
    }
    const uint32_t entries_100k = 100000u / m.tokens_per_entry;
    check(v110::split_index_pick(true, m.cards, 2048u, entries_100k, m.index_topk, 4096u), m.name,
          "a 100K chat splits its index pick across the cards");
    check(!v110::split_index_pick(true, m.cards, 2048u, m.index_topk, m.index_topk, 4096u), m.name,
          "a chat that keeps every entry scores nothing and does not split");
    check(!v110::split_index_pick(true, m.cards, m.cards - 1u, entries_100k, m.index_topk, 4096u), m.name,
          "fewer rows than cards does not split");
}

// Index scoring per card after the split: rows on this card x entries x heads x width multiply-adds.
void test_index_work_per_card(const ServeShape& m) {
    const uint64_t rows = v110::index_rows_for_rank(2048u, 0u, m.cards).size();
    const uint64_t entries = 100000u / m.tokens_per_entry;
    const uint64_t split_macs = rows * entries * m.index_heads * m.index_dim;
    const uint64_t whole_macs = uint64_t{2048u} * entries * m.index_heads * m.index_dim;
    check(split_macs * m.cards == whole_macs, m.name, "each card scores 1 / cards of the slice");
    check(m.heads % m.cards == 0u, m.name, "query heads divide evenly over the cards");
    check(m.experts % m.cards == 0u, m.name, "routed experts shard evenly over the cards (EP = cards)");
}

void test_sampled_guess_cap(const ServeShape& m) {
    const uint32_t d = m.guess_depth;
    check(v110::sampled_group_block(d, 1u, true, 1u) == d, m.name, "one sampled lane keeps its guesses");
    check(v110::sampled_group_block(d, 2u, true, 1u) == 0u, m.name, "two sampled lanes write without guesses");
    check(v110::sampled_group_block(d, 8u, false, 1u) == d, m.name, "greedy lanes keep their guesses");
    check(v110::sampled_group_block(d, 8u, true, 0u) == d, m.name, "cap 0 keeps every guess depth");
}

// TTFT priority (P20 as built): shortest read first, and a read skipped `max_skips` times goes next. A cold 97K
// read under a stream of warm 7K turns must get at least one slice in every max_skips + 1 picks and never starve.
void test_warm_first_cold_never_starves(const ServeShape& m) {
    constexpr uint32_t kMaxSkips = 32u;
    constexpr size_t kSlice = 1024u;
    std::vector<p3::PrefillWaiter> w {{0u, 97207u, 0u}, {1u, 7000u, 0u}};
    uint32_t cold_picks = 0u;
    uint32_t longest_gap = 0u;
    uint32_t gap = 0u;
    for (uint32_t pass = 0u; pass < 400u && w[0].remaining > 0u; ++pass) {
        const size_t pick = p3::pick_prefill_waiter(w, kMaxSkips);
        if (pass == 0u) check(pick == 1u, m.name, "the warm turn reads first");
        for (auto& x : w) ++x.skipped;
        w[pick].skipped = 0u;
        w[pick].remaining -= std::min(kSlice, w[pick].remaining);
        if (w[1].remaining == 0u) w[1].remaining = 7000u; // the next warm turn arrives at once
        gap = (pick == 0u) ? 0u : gap + 1u;
        longest_gap = std::max(longest_gap, gap);
        cold_picks += (pick == 0u) ? 1u : 0u;
    }
    check(cold_picks >= 400u / (kMaxSkips + 1u), m.name, "the cold read gets its capped share");
    check(longest_gap <= kMaxSkips, m.name, "the cold read never waits more than max_skips slices");
}

} // namespace

int main() {
    for (const ServeShape* m : {&kGlm53, &kGlm53Tp8, &kDsv41Tp4, &kDsv41}) {
        test_index_split(*m);
        test_index_work_per_card(*m);
        test_sampled_guess_cap(*m);
        test_warm_first_cold_never_starves(*m);
    }
    if (g_failed != 0) {
        std::fprintf(stderr, "test_banz_v110_dsv41_shapes: %d FAILED\n", g_failed);
        return 1;
    }
    std::printf("test_banz_v110_dsv41_shapes: PASS\n");
    return 0;
}
