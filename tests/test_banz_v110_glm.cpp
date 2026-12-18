// CPU test for the GLM v1.10 time share between reading prompts and writing replies. Returns 0 on PASS.

#include "banz_glm53_v110.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace v110 = banz_glm53_v110;

static int g_failed = 0;

static void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "FAIL: %s\n", what);
}

static void test_share_off_keeps_old_rhythm() {
    v110::WriteShareGate gate(0u);
    check(!gate.enabled(), "share 0 is off");
    gate.after_read(2500.0, 8u);
    check(gate.may_read(8u), "share 0 reads every pass");
    check(gate.owed_ms() == 0.0, "share 0 owes nothing");
}

static void test_half_share() {
    v110::WriteShareGate gate(50u);
    check(gate.enabled(), "share 50 is on");
    check(gate.may_read(8u), "nothing owed at start");
    gate.after_read(2000.0, 8u);
    check(!gate.may_read(8u), "a slice owes writers its own time at share 50");
    gate.after_write(1200.0);
    check(!gate.may_read(8u), "part of the debt is still owed");
    gate.after_write(800.0);
    check(gate.may_read(8u), "reading resumes once the debt is paid");
    check(gate.owed_ms() == 0.0, "a paid debt is zero, never negative");
}

static void test_no_writers_no_debt() {
    v110::WriteShareGate gate(75u);
    gate.after_read(3000.0, 0u);
    check(gate.may_read(4u), "a slice with nobody writing owes nothing");
    gate.after_read(3000.0, 4u);
    check(!gate.may_read(4u), "a slice with writers owes time");
    check(gate.may_read(0u), "once nobody writes the debt is dropped");
    check(gate.may_read(4u), "a dropped debt stays dropped");
}

static void test_limits() {
    check(std::fabs(v110::WriteShareGate::ratio_for(95u) - 9.0) < 1e-9, "share is capped at 90 percent");
    check(std::fabs(v110::WriteShareGate::ratio_for(25u) - (25.0 / 75.0)) < 1e-9, "share 25 owes a third");
    v110::WriteShareGate gate(90u);
    gate.after_read(1e9, 8u);
    check(gate.owed_ms() <= v110::WriteShareGate::kMaxOwedMs, "a huge slice owes at most the cap");
    gate.after_read(-5.0, 8u);
    gate.after_write(-5.0);
    check(gate.owed_ms() <= v110::WriteShareGate::kMaxOwedMs, "negative times are ignored");
}

// Runs the engine loop on paper: one pass reads a slice when allowed, then always writes one step.
static double write_share_of_time(uint32_t share_pct, double slice_ms, double step_ms) {
    v110::WriteShareGate gate(share_pct);
    double read_ms = 0.0, write_ms = 0.0;
    for (int pass = 0; pass < 20000; ++pass) {
        if (gate.may_read(8u)) {
            gate.after_read(slice_ms, 8u);
            read_ms += slice_ms;
        }
        gate.after_write(step_ms);
        write_ms += step_ms;
    }
    return write_ms / (read_ms + write_ms);
}

static void test_loop_share() {
    check(std::fabs(write_share_of_time(0u, 2500.0, 120.0) - 120.0 / 2620.0) < 1e-6, "share 0 is one step per slice");
    check(std::fabs(write_share_of_time(50u, 2500.0, 120.0) - 0.5) < 0.03, "share 50 gives writers half the time");
    check(std::fabs(write_share_of_time(33u, 2500.0, 120.0) - 0.33) < 0.03, "share 33 gives writers a third");
    check(std::fabs(write_share_of_time(75u, 1200.0, 90.0) - 0.75) < 0.03, "share 75 holds with short slices");
}

static void test_mme_prefill_rule() {
    constexpr uint32_t kShipLimit = 49152u; // last 2,048 row slice whose plan fits the command memory
    check(v110::keep_mme_dsa_prefill(400000u, 0u), "limit 0 keeps the masked kernel at any length");
    check(v110::keep_mme_dsa_prefill(kShipLimit, kShipLimit), "a chat at the limit keeps the masked kernel");
    check(!v110::keep_mme_dsa_prefill(kShipLimit + 1u, kShipLimit), "a longer chat reads with the sparse kernel");
    check(!v110::keep_mme_dsa_prefill(51200u, kShipLimit), "the slice ending at 51,200 keys reads sparse");
    check(v110::keep_mme_dsa_prefill(4096u, kShipLimit), "short chats keep the masked kernel");
}

// Every row of the slice is picked by exactly one card, in order, with no gaps.
static bool spans_cover(uint32_t rows, uint32_t ranks) {
    uint32_t next = 0u;
    for (uint32_t r = 0u; r < ranks; ++r) {
        const v110::RowSpan s = v110::index_rows_for_rank(rows, r, ranks);
        if (s.begin != next || s.end < s.begin || s.end > rows) return false;
        next = s.end;
    }
    return next == rows;
}

static void test_index_pick_split() {
    const uint32_t rows_list[] = {1u, 3u, 4u, 1105u, 2048u, 4096u};
    const uint32_t ranks_list[] = {1u, 2u, 4u, 8u};
    for (uint32_t rows : rows_list) {
        for (uint32_t ranks : ranks_list) check(spans_cover(rows, ranks), "the cards split the rows exactly");
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        const v110::RowSpan s = v110::index_rows_for_rank(2048u, r, 4u);
        check(s.begin == 512u * r && s.size() == 512u, "a 2,048 row slice splits into 256 row aligned quarters");
    }
    check(v110::index_rows_for_rank(2048u, 4u, 4u).size() == 0u, "a card outside the group picks nothing");
    check(v110::index_rows_for_rank(2048u, 0u, 0u).size() == 0u, "no cards pick nothing");
    check(v110::split_index_pick(true, 4u, 2048u, 25000u, 512u, 4096u), "a long chat on 4 cards splits");
    check(!v110::split_index_pick(false, 4u, 2048u, 25000u, 512u, 4096u), "the split is off unless asked");
    check(!v110::split_index_pick(true, 1u, 2048u, 25000u, 512u, 4096u), "one card has nobody to share with");
    check(!v110::split_index_pick(true, 4u, 2048u, 512u, 512u, 4096u), "a chat that picks every pool skips it");
    check(!v110::split_index_pick(true, 4u, 4097u, 25000u, 512u, 4096u), "more rows than the swap table skips it");
    check(!v110::split_index_pick(true, 4u, 3u, 25000u, 512u, 4096u), "fewer rows than cards skips it");
}

static void test_sampled_group_block() {
    check(v110::sampled_group_block(4u, 8u, true, 0u) == 4u, "cap 0 keeps the guess depth");
    check(v110::sampled_group_block(4u, 8u, false, 1u) == 4u, "greedy groups keep the guess depth");
    check(v110::sampled_group_block(8u, 1u, true, 1u) == 8u, "one sampled lane keeps its guesses");
    check(v110::sampled_group_block(4u, 2u, true, 1u) == 0u, "two sampled lanes write without guesses");
    check(v110::sampled_group_block(4u, 8u, true, 4u) == 0u, "more sampled lanes than the cap write without guesses");
    check(v110::sampled_group_block(8u, 4u, true, 4u) == 8u, "sampled lanes up to the cap keep their guesses");
}

// Window 4 (12-16): goodput chose its own block and skipped the sampled cap, so 8 and 12 sampled chats guessed again
// and wrote 134 and 141 t/s instead of 309 and 270. Goodput may only shrink the block the cap allows.
static void test_group_guess_block() {
    check(v110::group_guess_block(8u, false, 3u) == 8u, "goodput off keeps the capped block");
    check(v110::group_guess_block(0u, false, 7u) == 0u, "goodput off keeps a group the cap stopped");
    check(v110::group_guess_block(0u, true, 7u) == 0u, "goodput never turns guesses back on past the sampled cap");
    check(v110::group_guess_block(8u, true, 0u) == 0u, "goodput may stop guessing");
    check(v110::group_guess_block(8u, true, 3u) == 8u, "guessing goodput keeps the capped block and pads inside it");
    check(v110::group_guess_block(4u, true, 7u) == 4u, "goodput never grows the block past the capped block");
}

// Window 12 (12-16): one chat writing alone at 100K with guesses off looped (recall 0 of 4, as past 131K where the
// guesser stops); with guesses (verify rows on the device chain) 4 of 4. A single row step may take the device chain.
static void test_decode_chain_rows() {
    check(!v110::decode_chain_rows_ok(1u, 1u, 64u, false, true, false), "today a single row step takes the host path");
    check(v110::decode_chain_rows_ok(1u, 1u, 64u, false, true, true), "with the fix a single row step takes the chain");
    check(v110::decode_chain_rows_ok(8u, 8u, 64u, false, true, false), "8 chats writing one row each keep the chain");
    check(!v110::decode_chain_rows_ok(8u, 4u, 64u, false, true, true), "plain steps need one row per chat");
    check(v110::decode_chain_rows_ok(8u, 1u, 64u, true, true, true), "a verify step gives every guess its own row");
    check(!v110::decode_chain_rows_ok(8u, 1u, 64u, true, false, true), "the verify chain can be turned off");
    check(!v110::decode_chain_rows_ok(80u, 80u, 64u, false, true, true), "the chain holds at most its row cap");
    check(!v110::decode_chain_rows_ok(0u, 0u, 64u, false, true, true), "no rows, no chain");
}

// Load phases made of separate bursts (1, 2, 8, 16 sampled chats) read their guess counts from one path line each.
static void test_path_idle_line() {
    v110::StepPathStats st;
    check(!st.idle_line_due(0u), "an idle engine that did no work prints no path line");
    st.record(false, true);
    check(!st.idle_line_due(2u), "no idle line while chats are active");
    check(st.idle_line_due(0u), "one path line when the engine falls idle after work");
    check(!st.idle_line_due(0u), "and only one");
    st.record(true, false);
    check(st.idle_line_due(0u), "the next burst prints its own line");
}

// Keys of one read row past the MME cap, straight from the sparse path's rule (kpool 4): the 4 tokens of every
// pick below sl / 4, then the sl % 4 tail tokens; sorted, duplicates dropped.
static std::vector<int32_t> reference_row_keys(const int32_t* row, uint32_t k_pools, uint32_t sl) {
    std::vector<int32_t> keys;
    const uint32_t n_full = sl / 4u;
    for (uint32_t k = 0u; k < k_pools; ++k) {
        if (row[k] < 0 || uint32_t(row[k]) >= n_full) continue;
        for (int32_t t = 0; t < 4; ++t) keys.push_back(row[k] * 4 + t);
    }
    for (uint32_t t = n_full * 4u; t < sl; ++t) keys.push_back(int32_t(t));
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return keys;
}

// The keys a planned row attends to: its mask bits mapped back through the union token ids.
static std::vector<int32_t> planned_row_keys(const v110::UnionAttnPlan& plan, uint32_t r) {
    std::vector<int32_t> keys;
    const uint32_t* bits = plan.mask.data() + size_t(r) * plan.stride;
    for (uint32_t j = 0u; j < plan.padded; ++j) {
        if ((bits[j >> 5] >> (j & 31u)) & 1u) keys.push_back(plan.tok_ids[j]);
    }
    return keys;
}

// Picks shaped like the live top-512: mostly from a shared window of recent pools, some row-specific, with a few
// out-of-range and -1 entries the kernels skip.
static std::vector<int32_t> make_picks(uint32_t rows, uint32_t k_pools, uint32_t first_sl, uint32_t seed) {
    std::vector<int32_t> picks(size_t(rows) * k_pools);
    uint32_t x = seed;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t n_full = (first_sl + r) / 4u;
        for (uint32_t k = 0u; k < k_pools; ++k) {
            x = x * 1664525u + 1013904223u;
            const uint32_t span = (k % 16u == 0u) ? n_full : 2500u;
            int32_t p = int32_t(n_full - 1u - (x >> 8) % span);
            if (k == 7u) p = -1;
            if (k == 11u) p = int32_t(n_full + 3u);
            picks[size_t(r) * k_pools + k] = p;
        }
    }
    return picks;
}

// Every segment holds ascending tokens then -1 padding, segments are whole buckets, and the sizes add up.
static bool union_plan_shape_ok(const v110::UnionAttnPlan& plan) {
    bool ok = plan.groups >= 1u && plan.seg % 4096u == 0u && plan.padded == plan.groups * plan.seg &&
              plan.stride * 32u == plan.padded && plan.toks <= plan.padded && plan.tok_ids.size() == plan.padded &&
              plan.mask.size() == size_t(plan.rows) * plan.stride;
    uint32_t real = 0u;
    for (uint32_t g = 0u; ok && g < plan.groups; ++g) {
        const int32_t* ids = plan.tok_ids.data() + size_t(g) * plan.seg;
        uint32_t n = 0u;
        while (n < plan.seg && ids[n] >= 0) ++n;
        for (uint32_t j = 1u; ok && j < n; ++j) ok = ids[j] > ids[j - 1u];
        for (uint32_t j = n; ok && j < plan.seg; ++j) ok = ids[j] == -1;
        real += n;
    }
    return ok && real == plan.toks;
}

static bool rows_match_sparse_keys(const v110::UnionAttnPlan& plan, const std::vector<int32_t>& picks,
                                   uint32_t first_sl) {
    bool rows_ok = true;
    for (uint32_t r = 0u; rows_ok && r < plan.rows; ++r) {
        rows_ok = planned_row_keys(plan, r) == reference_row_keys(picks.data() + size_t(r) * 512u, 512u, first_sl + r);
    }
    return rows_ok;
}

// A row of group g only sets mask bits inside segment g.
static bool rows_stay_in_their_segment(const v110::UnionAttnPlan& plan) {
    const uint32_t group_rows = plan.rows / plan.groups;
    for (uint32_t r = 0u; r < plan.rows; ++r) {
        const uint32_t g = r / group_rows;
        const uint32_t* bits = plan.mask.data() + size_t(r) * plan.stride;
        for (uint32_t j = 0u; j < plan.padded; ++j) {
            if (((bits[j >> 5] >> (j & 31u)) & 1u) && j / plan.seg != g) return false;
        }
    }
    return true;
}

static constexpr v110::UnionPlanShape kOneGroup{1u, 4096u, 65536u};

// Long union attention: every planned row attends exactly the sparse path's keys, the union is sorted and padded
// to whole 4,096 token buckets, and the planner refuses what the kernels cannot serve.
static void test_union_attn_planner() {
    v110::UnionAttnPlanner planner;
    for (uint32_t first_sl : {100001u, 100004u, 150003u}) {
        const uint32_t rows = (first_sl == 100004u) ? 256u : 64u;
        const auto picks = make_picks(rows, 512u, first_sl, first_sl);
        v110::UnionAttnPlan plan;
        check(planner.plan(picks.data(), rows, 512u, first_sl, kOneGroup, plan), "union plan builds at 100K+");
        check(plan.groups == 1u && union_plan_shape_ok(plan), "union tokens ascending, padded with -1 to whole buckets");
        check(plan.rows == rows && rows_match_sparse_keys(plan, picks, first_sl),
              "every row attends exactly the sparse path's keys");
    }
    v110::UnionAttnPlan plan;
    const auto picks = make_picks(64u, 512u, 100001u, 9u);
    check(!planner.plan(picks.data(), 64u, 512u, 2000u, kOneGroup, plan), "short context rows stay dense");
    check(!planner.plan(picks.data(), 64u, 512u, 262100u, kOneGroup, plan), "past 262,144 keys it refuses");
    check(!planner.plan(picks.data(), 64u, 512u, 100001u, {1u, 4096u, 4096u}, plan), "a union past the cap refuses");
    std::vector<int32_t> empty(size_t(64u) * 512u, -1);
    check(!planner.plan(empty.data(), 64u, 512u, 100000u, kOneGroup, plan), "a row with no keys refuses");
    check(v110::union_long_ctx_ok(49153u, 49152u) && !v110::union_long_ctx_ok(49152u, 49152u) &&
          v110::union_long_ctx_ok(262144u, 49152u) && !v110::union_long_ctx_ok(262145u, 49152u) &&
          !v110::union_long_ctx_ok(100000u, 0u), "long union only between the MME cap and 262,144 keys");
}

// Grouped layouts: each row group reads its own union segment, rows still attend exactly the sparse path's keys,
// the widest group unions shrink as groups grow, the planner falls back to fewer groups when the layout would pass
// the cap, and small or odd microbatches split no further than their 32 row blocks allow.
static void test_union_groups() {
    v110::UnionAttnPlanner planner;
    const auto picks = make_picks(256u, 512u, 100004u, 11u);
    v110::UnionAttnPlan one, four;
    check(planner.plan(picks.data(), 256u, 512u, 100004u, kOneGroup, one), "one group plan");
    check(planner.plan(picks.data(), 256u, 512u, 100004u, {4u, 4096u, 262144u}, four), "four group plan");
    check(four.groups == 4u && union_plan_shape_ok(four) && rows_stay_in_their_segment(four),
          "four segments, each row inside its own");
    check(rows_match_sparse_keys(four, picks, 100004u), "grouped rows attend exactly the sparse path's keys");
    check(one.widest == four.widest && four.widest[0] == one.toks && four.widest[3] <= four.widest[2] &&
          four.widest[2] <= four.widest[1] && four.widest[1] <= four.widest[0] && four.widest[3] > 0u,
          "widest group unions shrink as groups grow");
    check(four.seg == (four.widest[2] + 4095u) / 4096u * 4096u, "segments pad the widest group union");
    v110::UnionAttnPlan fall;
    const uint32_t cap = 2u * ((four.widest[1] + 4095u) / 4096u * 4096u);
    check(planner.plan(picks.data(), 256u, 512u, 100004u, {8u, 4096u, cap}, fall) && fall.groups <= 2u &&
          fall.padded <= cap && rows_match_sparse_keys(fall, picks, 100004u), "falls back to fewer groups past the cap");
    const auto small = make_picks(64u, 512u, 150003u, 3u);
    v110::UnionAttnPlan two;
    check(planner.plan(small.data(), 64u, 512u, 150003u, {8u, 4096u, 262144u}, two) && two.groups == 2u &&
          two.widest[2] == 0u && two.widest[3] == 0u && rows_match_sparse_keys(two, small, 150003u),
          "64 rows split into at most two groups of 32");
    const auto odd = make_picks(96u, 512u, 150003u, 4u);
    v110::UnionAttnPlan whole;
    check(planner.plan(odd.data(), 96u, 512u, 150003u, {4u, 4096u, 262144u}, whole) && whole.groups == 1u &&
          rows_match_sparse_keys(whole, odd, 150003u), "96 rows stay one group");
    v110::UnionAttnPlan three;
    check(planner.plan(picks.data(), 256u, 512u, 100004u, {3u, 4096u, 262144u}, three) && three.groups == 2u,
          "a group count that is not a power of 2 rounds down");
}

// Adjacent microbatches report their joint union (what a 512 row union would read); others report none.
static void test_union_pairs() {
    v110::UnionAttnPlanner planner;
    const auto a = make_picks(256u, 512u, 100004u, 21u);
    const auto b = make_picks(256u, 512u, 100260u, 22u);
    v110::UnionAttnPlan pa, pb, pc;
    check(planner.plan(a.data(), 256u, 512u, 100004u, kOneGroup, pa) && pa.pair_union == 0u && pa.pair_sum == 0u,
          "a first microbatch has no pair");
    check(planner.plan(b.data(), 256u, 512u, 100260u, kOneGroup, pb), "the next microbatch plans");
    check(pb.pair_sum == pa.toks + pb.toks && pb.pair_union >= std::max(pa.toks, pb.toks) &&
          pb.pair_union <= pb.pair_sum, "the joint union lies between the larger union and the sum");
    check(planner.plan(a.data(), 256u, 512u, 100004u, kOneGroup, pc) && pc.pair_union == 0u,
          "rows that do not follow on have no pair");
}

// Query tiles of a grouped flash visit only their own group's key tiles; a query tile across groups visits both.
static void test_union_qt_tile_masks() {
    const auto m = v110::union_qt_tile_masks(256u, 4u, 8192u, 32u, 2048u);
    check(m.rows == 8u && m.words == 1u && m.bits.size() == 8u, "8 query tiles, 16 key tiles in one word");
    check(m.bits[0] == 0xFull && m.bits[1] == 0xFull && m.bits[2] == 0xF0ull && m.bits[7] == 0xF000ull,
          "two query tiles per group, four key tiles per segment");
    const auto wide = v110::union_qt_tile_masks(256u, 4u, 8192u, 128u, 2048u);
    check(wide.rows == 2u && wide.bits[0] == 0xFFull && wide.bits[1] == 0xFF00ull, "a wide query tile spans two groups");
    const auto odd = v110::union_qt_tile_masks(256u, 2u, 12288u, 32u, 8192u);
    check(odd.rows == 8u && odd.bits[0] == 0x3ull && odd.bits[7] == 0x6ull, "a key tile across segments is visited");
    const auto big = v110::union_qt_tile_masks(256u, 8u, 32768u, 32u, 2048u);
    check(big.words == 2u && big.bits[size_t(7u) * 2u + 1u] == 0xFFFF000000000000ull,
          "more than 64 key tiles take two words");
    check(v110::union_qt_tile_masks(256u, 3u, 8192u, 32u, 2048u).rows == 0u &&
          v110::union_qt_tile_masks(256u, 4u, 0u, 32u, 2048u).rows == 0u, "no layout, no masks");
}

static void test_union_run_stats() {
    v110::UnionRunStats st;
    st.tries = 3u;
    st.big = 1u;
    v110::UnionAttnPlan p;
    p.toks = 30000u;
    p.padded = 49152u;
    p.groups = 4u;
    p.widest = {30000u, 22000u, 12000u, 8000u};
    p.pair_union = 41000u;
    p.pair_sum = 60000u;
    st.add_run(p);
    st.add_run(p);
    st.qo.add(1.3, 0.5, 2.0, 1.7);
    st.qo.add(0.5, 0.2, 1.0, 0.5);
    check(st.fields() == " ul_ok=2 ul_tries=3 ul_big=1 ul_toks=60000 ul_pad=98304 ul_g=8 "
                         "ul_w=60000/44000/24000/16000 ul_pair=82000/120000 ul_qo=1.8/0.7/3.0/2.2",
          "the timing line fields, absorbed Q and O host time and the part spent waiting for the card");
}

// The next microbatch's union planned on a helper thread equals the plan made in place, goes only to the rows it was
// made for, keeps refusals as refusals, and is built from the helper's own copy of the picks.
static void test_union_plan_prefetch() {
    const auto picks = make_picks(256u, 512u, 100004u, 5u);
    v110::UnionAttnPlanner planner;
    v110::UnionAttnPlan direct, got;
    const v110::UnionPlanShape grouped{4u, 4096u, 262144u};
    check(planner.plan(picks.data(), 256u, 512u, 100004u, grouped, direct), "direct plan for the prefetch test");
    v110::UnionPlanPrefetch prefetch;
    check(prefetch.take(100004u, 256u, got) == v110::PlanTake::kNone, "nothing prefetched yet");
    prefetch.start(picks.data(), 256u, 512u, 100004u, grouped);
    check(prefetch.take(100005u, 256u, got) == v110::PlanTake::kNone, "a plan for other rows is not handed out");
    prefetch.start(picks.data(), 256u, 512u, 100004u, grouped);
    check(prefetch.take(100004u, 256u, got) == v110::PlanTake::kPlanned && got.tok_ids == direct.tok_ids &&
          got.mask == direct.mask && got.padded == direct.padded && got.toks == direct.toks &&
          got.groups == direct.groups, "the prefetched plan equals the direct plan");
    prefetch.start(picks.data(), 256u, 512u, 100004u, {1u, 4096u, 4096u});
    check(prefetch.take(100004u, 256u, got) == v110::PlanTake::kRefused, "a refusal is handed out as a refusal");
    std::vector<int32_t> scratch(picks);
    prefetch.start(scratch.data(), 256u, 512u, 100004u, grouped);
    std::fill(scratch.begin(), scratch.end(), -1);
    check(prefetch.take(100004u, 256u, got) == v110::PlanTake::kPlanned && got.mask == direct.mask,
          "the helper plans from its own copy of the picks");
    prefetch.start(picks.data(), 256u, 512u, 100004u, grouped);
    prefetch.wait();
    check(prefetch.take(100004u, 256u, got) == v110::PlanTake::kNone, "wait drops a plan nobody took");
}

// Mode 1 gathers at most 4,096 tokens per launch; each chunk's meta carries its padded count.
static void test_union_chunk_metas() {
    check(v110::union_chunk_metas(12288u) ==
          std::vector<int32_t>({4096, 4096, 0, 0, 4096, 4096, 0, 0, 4096, 4096, 0, 0}), "three full chunks");
    check(v110::union_chunk_metas(4224u) == std::vector<int32_t>({4096, 4096, 0, 0, 128, 128, 0, 0}),
          "a short last chunk");
    check(v110::union_chunk_metas(0u).empty(), "no chunks for an empty union");
}

// Check mode compares bf16 rows of the union path against the sparse path.
static void test_compare_bf16() {
    const std::vector<uint16_t> ref = {0x3F80u, 0x4000u, 0xC040u, 0x0000u};   // 1, 2, -3, 0
    const auto same = v110::compare_bf16(ref, ref);
    check(same.l2_rel == 0.0 && same.max_abs == 0.0f && same.max_ref == 3.0f, "identical rows differ by 0");
    std::vector<uint16_t> got = ref;
    got[1] = 0x4040u;                                                          // 3 instead of 2
    const auto diff = v110::compare_bf16(got, ref);
    check(std::fabs(diff.l2_rel - 1.0 / std::sqrt(14.0)) < 1e-9 && diff.max_abs == 1.0f, "one value off by 1");
    check(v110::compare_bf16(got, {0x3F80u}).l2_rel > 1e29, "size mismatch fails loudly");
    check(v110::union_check_line(0u, 2048u, 256u, 100000u, 16384u, diff).rfind(
              "[V110-UL-CHECK] layer=0 row0=2048 rows=256 ctx=100000 union=16384 l2_rel=2.673e-01", 0) == 0,
          "check line");
}

// Goodput counts padded to whole blocks of 8 verify rows, extra guesses where they are most likely kept.
static void test_align_guess_counts() {
    std::vector<uint32_t> ks = {0u, 0u, 0u};
    v110::align_guess_counts(ks, {7u, 7u, 7u}, {0.1, 0.5, 0.3}, 8u);
    check(ks == std::vector<uint32_t>({1u, 3u, 1u}), "3 rows become 8, padding by chance of being kept");
    std::vector<uint32_t> whole = {7u, 7u};
    v110::align_guess_counts(whole, {7u, 7u}, {0.9, 0.9}, 8u);
    check(whole == std::vector<uint32_t>({7u, 7u}), "whole blocks stay as they are");
    std::vector<uint32_t> capped = {0u, 1u, 0u};
    v110::align_guess_counts(capped, {0u, 2u, 1u}, {0.9, 0.9, 0.9}, 8u);
    check(capped == std::vector<uint32_t>({0u, 2u, 1u}), "caps hold; rows stop short only when every reply is capped");
    std::vector<uint32_t> over = {2u, 2u, 2u};
    v110::align_guess_counts(over, {7u, 7u, 7u}, {0.5, 0.5, 0.5}, 8u);
    check(over == std::vector<uint32_t>({5u, 4u, 4u}), "9 rows become 16, ties go to the lower lane");
    std::vector<uint32_t> bad = {1u};
    v110::align_guess_counts(bad, {7u, 7u}, {0.5}, 8u);
    check(bad == std::vector<uint32_t>({1u}), "mismatched inputs change nothing");
}

// First token split for one reply: slot taken at 1,000 ms, prefix restored in 300 ms, own slices 1,500 to 2,500 and
// 4,000 to 5,000, first token out at 5,040.
static void test_first_token_clock() {
    v110::FirstTokenClock c;
    c.admit_ms = 1000.0;
    c.restore_ms = 300.0;
    c.slice(1500.0, 2500.0);
    c.slice(4000.0, 5000.0);
    c.slice(6000.0, 5000.0);
    check(c.slices == 2u && c.read_ms == 2000.0, "own read slices are summed, a backwards slice is ignored");
    check(c.wait_ms() == 200.0, "wait is slot to first slice minus the restore");
    check(c.between_ms() == 1500.0, "between is time inside the read spent on other work");
    check(c.line(7u, 3u, 104000u, 97000u, 5040.0, 250.0) ==
              "[V110-TTFT] req=7 slot=3 new=7000 cached=97000 restore_ms=300 wait_ms=200 read_ms=2000 slices=2 "
              "between_ms=1500 after_ms=40 save_ms=250 first_token_ms=4040",
          "the line splits the first token time");
    v110::FirstTokenClock none;
    none.admit_ms = 10.0;
    check(none.wait_ms() == 0.0 && none.between_ms() == 0.0, "a reply with no slice reports no wait");
}

// A checkpoint copy run: blocks are stored in logical order on the host and at their physical place on the card.
static void test_kv_run_bytes() {
    const auto r = v110::kv_run_bytes(3u, 10u, 4u, 36864u);
    check(r.card_off == 368640u && r.host_off == 110592u && r.bytes == 147456u, "one copy covers the whole run");
    const auto z = v110::kv_run_bytes(0u, 0u, 0u, 36864u);
    check(z.bytes == 0u, "an empty run copies nothing");
}

// Union of picked key pools over blocks of consecutive rows (4 token pools, 8 token tail). Rows see 64, 65, 66, 67
// keys; tails cover pools 14 to 15 and 14 to 16.
static void test_block_union_pools() {
    const int32_t same[8] = {1, 2, 1, 2, 1, 2, 1, 2};
    std::vector<uint64_t> bits;
    check(v110::block_union_pools(same, 4u, 2u, 64u, 4u, 8u, bits) == 5u, "repeated picks count once, tails added");
    const int32_t apart[8] = {1, 2, 3, 4, 5, 6, -1, 7};
    check(v110::block_union_pools(apart, 4u, 2u, 64u, 4u, 8u, bits) == 10u, "distinct picks add up, empty picks skipped");
    v110::UnionStats st;
    st.add_slice(apart, 4u, 2u, 64u, 4u, 8u, 6u);
    check(st.blocks_of(32u) == 1u && st.max_of(32u) == 10u && st.fits_of(32u) == 0u, "a short slice is one block");
    check(st.line(67u, 4u).rfind("[V110-UNION] ctx=67 rows=4 cap=6 b32=10/10/0%", 0) == 0u,
          "the line gives mean, max and the share that fits the cap");
}

static void test_path_stats() {
    v110::StepPathStats st;
    st.record(true, true);
    st.record(false, true);
    st.record(false, true);
    st.record(true, false);
    st.record(false, false);
    check(st.dual == 1u && st.plain_decode == 2u && st.plain_prefill == 1u, "each pass is counted by what it ran");
    check(st.total() == 4u, "an idle pass is not a step");
    check(st.line() == "[V110-PATH] dual=1 plain_decode=2 plain_prefill=1 spec_steps=0 spec_lanes=0 "
                       "verify_rows=0 accepted=0 nospec_steps=0 nospec_lanes=0",
          "the log line names every path and the guess counts");
}

static void test_spec_stats() {
    v110::StepPathStats st;
    st.record_spec(8u, 32u, 9u);
    st.record_spec(4u, 4u, 0u);
    st.record_spec(0u, 0u, 0u);
    check(st.spec_steps == 2u && st.spec_lanes == 12u, "guess steps and their lanes are summed, empty groups skipped");
    check(st.verify_rows == 36u && st.accepted == 9u, "verify rows and kept guesses are summed");
    check(st.total() == 0u, "guess counts do not change the pass counts");
    check(st.line() == "[V110-PATH] dual=0 plain_decode=0 plain_prefill=0 spec_steps=2 spec_lanes=12 "
                       "verify_rows=36 accepted=9 nospec_steps=0 nospec_lanes=0", "the log line carries the guess counts");
}

// Write steps without the guess path (the plain decode batch) count their lanes too, so lanes per write step compares
// sampled and temperature 0 loads.
static void test_nospec_stats() {
    v110::StepPathStats st;
    st.record_nospec(8u);
    st.record_nospec(0u);
    st.record_nospec(3u);
    check(st.nospec_steps == 2u && st.nospec_lanes == 11u, "no-guess write steps and their lanes are summed");
    check(st.total() == 0u && st.line().ends_with(" nospec_steps=2 nospec_lanes=11"),
          "the log line carries the no-guess write steps");
}

static void test_env_numbers() {
    ::setenv("BANZ_V110_TEST_NUM", "40", 1);
    check(v110::read_u32_env("BANZ_V110_TEST_NUM", 7u, 90u) == 40u, "a number is read");
    ::setenv("BANZ_V110_TEST_NUM", "400", 1);
    check(v110::read_u32_env("BANZ_V110_TEST_NUM", 7u, 90u) == 90u, "a large number is clamped");
    ::setenv("BANZ_V110_TEST_NUM", "40x", 1);
    check(v110::read_u32_env("BANZ_V110_TEST_NUM", 7u, 90u) == 7u, "text keeps the default");
    ::setenv("BANZ_V110_TEST_NUM", "-3", 1);
    check(v110::read_u32_env("BANZ_V110_TEST_NUM", 7u, 90u) == 7u, "a negative keeps the default");
    ::unsetenv("BANZ_V110_TEST_NUM");
    check(v110::read_u32_env("BANZ_V110_TEST_NUM", 7u, 90u) == 7u, "unset keeps the default");
}

// How many times `needle` occurs in `s`.
static size_t count_of(const std::string& s, const char* needle) {
    size_t n = 0u;
    for (size_t at = s.find(needle); at != std::string::npos; at = s.find(needle, at + 1u)) ++n;
    return n;
}

// The engine loop must keep its three hook calls, so a base update that drops one fails here.
static void test_hooks_in_engine() {
    std::ifstream src(std::string(BANZ_SOURCE_DIR) + "/tools/banz_glm53_runner.cpp");
    std::stringstream text;
    text << src.rdbuf();
    const std::string s = text.str();
    check(!s.empty(), "engine source is readable");
    check(s.find("#include \"banz_glm53_v110.hpp\"") != std::string::npos, "engine includes the v1.10 module");
    check(s.find("write_gate.may_read(") != std::string::npos, "engine asks the gate before reading");
    check(s.find("write_gate.after_read(") != std::string::npos, "engine reports read time to the gate");
    check(s.find("write_gate.after_write(") != std::string::npos, "engine reports write time to the gate");
    check(s.find("BANZ_GLM_WRITE_SHARE_PCT") != std::string::npos, "the share is set from the environment");
    check(s.find("banz_glm53_v110::keep_mme_dsa_prefill(") != std::string::npos, "long reads ask the length rule");
    check(s.find("BANZ_GLM_DSA_MME_MAX_CTX") != std::string::npos, "the length limit is set from the environment");
    check(s.find("step_paths.record(") != std::string::npos, "every engine pass is counted by path");
    check(s.find("BANZ_GLM_DSA_IDX_SPLIT") != std::string::npos, "the index pick split is set from the environment");
    check(s.find("banz_glm53_v110::split_index_pick(") != std::string::npos, "long reads ask the split rule");
    check(s.find("banz_glm53_v110::index_rows_for_rank(") != std::string::npos, "each card picks its own rows");
    check(s.find("BANZ_GLM_SAMPLED_SPEC_MAX_LANES") != std::string::npos, "the sampled guess cap is set from the environment");
    check(s.find("banz_glm53_v110::sampled_group_block(") != std::string::npos, "guess groups ask the sampled cap");
    check(s.find("banz_glm53_v110::group_guess_block(") != std::string::npos, "goodput works inside the sampled cap");
    check(s.find("banz_glm53_v110::align_guess_counts(") != std::string::npos, "goodput rows fill whole blocks");
    check(s.find("\"BANZ_GLM_DSA_UNION_LONG\"") != std::string::npos &&
          s.find("banz_glm53_v110::union_long_ctx_ok(") != std::string::npos &&
          s.find("union_planner.plan(") != std::string::npos, "long union attention is wired behind its flag");
    check(s.find("auto run_union_flash = [&]") != std::string::npos &&
          s.find("run_union_flash(u_toks_pad, s_dsa_ug_kout") != std::string::npos &&
          s.find("run_union_flash(ul_plan.padded, s_dsa_ul_kout") != std::string::npos,
          "D03 and the long union path share one flash pass");
    check(s.find("ul_prefetch.take(") != std::string::npos && s.find("ul_prefetch.start(") != std::string::npos &&
          s.find("ul_prefetch.wait();") != std::string::npos,
          "the next union is planned while the card runs the current one, and joined before the picks change");
    check(s.find("banz_glm53_v110::union_check_line(") != std::string::npos &&
          s.find("if (!finish_union_check()) return false;") != std::string::npos,
          "check mode compares the union path with the sparse path");
    check(s.find("\"BANZ_GLM_DSA_UNION_LONG_GROUPS\"") != std::string::npos &&
          s.find("banz_glm53_v110::union_qt_tile_masks(") != std::string::npos &&
          s.find("timers.dsa_ul.fields()") != std::string::npos,
          "grouped unions skip other groups' key tiles and the timing line carries the union counters");
    check(s.find("\"BANZ_GLM_DSA_UNION_LONG_ASYNC\"") != std::string::npos &&
          s.find("submit_prepared_chains_on_stream(se.plan.chains, timeout_ms, &maybe_inflight, no_wait)") !=
              std::string::npos &&
          s.find("submit_prepared_chains_on_stream(it->second.plan.chains, timeout_ms, &maybe_inflight, no_wait)") !=
              std::string::npos &&
          s.find("inflight_deq_tgt = std::max(inflight_deq_tgt, tgt);") != std::string::npos &&
          s.find("timed_qo(timers.dsa_ul.qo.q_ms, timers.dsa_ul.qo.q_wait_ms") != std::string::npos,
          "the union flash goes out without a wait, any drain covers it, and the absorbed O step waits for both");
    check(s.find("g_ck[b] = std::min<uint32_t>(g_ck[b], ps_plan.slots[b].effective_k);") != std::string::npos,
          "row padding stays inside the per-slot depth plan");
    check(s.find("sl.ftc.slice(") != std::string::npos, "every read slice feeds the first token clock");
    check(s.find("sl.ftc.line(") != std::string::npos, "the first token split is logged");
    const size_t tok_out = s.find("first token out before the end-of-prompt save");
    const size_t end_save = s.find("try_save_slot_ckpt(sl.req.prompt_ids, /*is_sys_ckpt=*/false)");
    check(tok_out != std::string::npos && end_save != std::string::npos && tok_out < end_save,
          "the first token goes out before the end-of-prompt save");
    check(s.find("save_kv_layer_runs(") != std::string::npos && s.find("restore_kv_layer_runs(") != std::string::npos,
          "checkpoint save and restore copy whole block runs");
    check(s.find("banz_glm53_v110::UnionStats") != std::string::npos, "long reads can log pick unions");
    check(s.find("\"BANZ_GLM_DSA_DEV_CHAIN_T1\"") != std::string::npos &&
              s.find("banz_glm53_v110::decode_chain_rows_ok(") != std::string::npos,
          "single row decode steps can take the device chain behind their flag");
    check(s.find("step_paths.idle_line_due(active_count)") != std::string::npos,
          "the path line is printed whenever the engine falls idle");
    check(s.find("#include \"banz_glm53_index_regions.hpp\"") != std::string::npos &&
              s.find("\"BANZ_GLM_DSA_INDEX_CLASSES\"") != std::string::npos &&
              s.find("pick_admission_slot(rq.slot_affinity, need_ctx)") != std::string::npos,
          "index classes are read at start and admission picks a slot whose region holds the chat");
    check(s.find("* dsa_pools_per_seq * kIdxHeadDim") == std::string::npos &&
              s.find("dsa_alloc_seqs + sid) * dsa_pools_per_seq") == std::string::npos,
          "no index key address multiplies by one region size any more");
    const size_t slot_va_calls = count_of(s, "kpool_slot_va(mi, ");
    const size_t reserve_at = s.find("rk.prereserve_first_use_arenas(rk.active_prefill_chunk, mme_cap, union_cap)");
    const size_t index_size_at = s.find("compute_dsa_fit_ctx(kMinSafetyHeadroomB + (1ULL << 30), max_target)");
    check(s.find("\"BANZ_WORKSPACE_PRERESERVE\"") != std::string::npos && reserve_at != std::string::npos &&
              index_size_at != std::string::npos && reserve_at < index_size_at,
          "G03: first-use arenas are reserved before the index pool takes the rest of HBM");
    check(s.find("census.line(\"idle\")") != std::string::npos &&
              s.find("ensure_single_plan_arena(sp_rows)") != std::string::npos,
          "G03: the idle census line names any arena that grew after boot; reads and the reserve share one sizer");
    const size_t arm_at = s.find("if (spec_pq_en) arm_pq_lanes(spec_sids);");
    const size_t draft_at = s.find("return rk.drafter_propose_batch(spec_sids, g_anchor);");
    check(s.find("\"BANZ_SPEC_VERIFY_PQ\"") != std::string::npos && arm_at != std::string::npos &&
              draft_at != std::string::npos && arm_at < draft_at &&
              s.find("const auto q_rows = comm.pq_rows_for(b, vl_pq);") != std::string::npos &&
              s.find("plan_lane_budget(spec_goodput.line(gB)") != std::string::npos,
          "B1: sampled lanes are armed before the draft call and verify with the q rows their guesses came from");
    check(count_of(s, "return propose_each_lane(sids, anchors, pq);") == 2u &&
              s.find("pq_redraw_batch(pq, B, blk);") != std::string::npos &&
              s.find("saved_vl[b] = vl;") == std::string::npos,
          "B1 S2: both per lane fallbacks share one helper and the batched walk read back redraws armed lanes");
    check(s.find("step_paths.record_nospec(static_cast<uint32_t>(plain_sids.size()));") != std::string::npos,
          "the plain decode batch counts its lanes per write step");
    check(slot_va_calls >= 10u && s.find("slot_pools(sid)") != std::string::npos &&
              s.find("slot_dsa_ctx_cap(sl.sid)") != std::string::npos,
          "index key addresses, slot capacity and the tail verify caps come from the slot's region");
}

int main() {
    test_share_off_keeps_old_rhythm();
    test_half_share();
    test_no_writers_no_debt();
    test_limits();
    test_loop_share();
    test_mme_prefill_rule();
    test_index_pick_split();
    test_sampled_group_block();
    test_group_guess_block();
    test_decode_chain_rows();
    test_path_idle_line();
    test_nospec_stats();
    test_align_guess_counts();
    test_union_attn_planner();
    test_union_groups();
    test_union_pairs();
    test_union_qt_tile_masks();
    test_union_run_stats();
    test_union_plan_prefetch();
    test_union_chunk_metas();
    test_compare_bf16();
    test_first_token_clock();
    test_kv_run_bytes();
    test_block_union_pools();
    test_path_stats();
    test_spec_stats();
    test_env_numbers();
    test_hooks_in_engine();
    std::printf("%s test_banz_v110_glm\n", g_failed == 0 ? "PASS" : "FAIL");
    return g_failed == 0 ? 0 : 1;
}
