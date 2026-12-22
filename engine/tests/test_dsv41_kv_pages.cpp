// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1 chats over shared KV pages: tools/banz_dsv41_kv_pages.hpp, tools/banz_dsv41_serve.hpp, and
// dw::slot_tables' SlotPages. The card is a map of pool block to the chat and token block that last wrote it, so a
// chat that reads another chat's block, or a block it never wrote, is caught without a card.
#include "banz_dsv41_kv_pages.hpp"
#include "banz_dsv41_serve.hpp"
#include "banz/dsv41_views.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace dw = banz::dsv41;
namespace sv = banz::dsv41::serve;

constexpr uint32_t kPositions = 163840u;
constexpr uint32_t kSlots     = 8u;

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failed;
}

// The 1214's four kv sources (2, 8, 14 at ratio 2 and 20 at ratio 1) under the read split, one device address a table.
dw::StepViews source_views(uint32_t slots, uint32_t slice, uint32_t width) {
    dw::StepViews v;
    uint64_t      va = 0x1000u;
    for (const auto& [layer, ratio] : std::vector<std::pair<int32_t, uint32_t>>{{2, 2u}, {8, 2u}, {14, 2u}, {20, 1u}}) {
        dw::DenseKvVa kv;
        kv.layer = kv.kv_source = layer;
        kv.kv_row               = 512u;
        kv.list_width           = 640u;
        kv.window = kv.ring     = 128u;
        kv.ratio = kv.read_ratio = ratio;
        kv.read_split            = true;
        kv.block_va              = va;
        kv.table_va              = va + 0x100u;
        dw::IndexerVa x;
        x.layer = x.key_source = layer;
        x.head_dim             = 128u;
        x.ratio                = ratio;
        x.blocks               = width;
        x.slice_blocks         = slice;
        x.table_va             = va + 0x200u;
        v.kv.push_back(kv);
        v.indexer.push_back(x);
        va += 0x1000u;
    }
    dw::page_slots(v, slots);
    return v;
}

void check_token_room() {
    const std::vector<dw::DenseKvVa> kv = source_views(1u, 1280u, 1280u).kv;
    dw::KvPoolLayout                 rows, tokens;
    std::string                      err;
    check(dw::kv_pool_layout(kv, kPositions, false, rows, &err) &&
              dw::kv_pool_layout(kv, kPositions, false, tokens, &err, dw::KvRoom::Tokens),
          "both layouts: " + err);
    check(rows.rows == 4u * 128u + 4u * kPositions, "counted in rows every source takes 163,840 rows");
    check(tokens.rows == 4u * 128u + 5u * kPositions / 2u, "counted in tokens the ratio 2 sources take half");
    for (const std::vector<int32_t>& t : tokens.write) check(t.size() == 1280u, "one table entry per 128 tokens");
}

// The card: per table (its place in slot_tables' order) and pool block, the chat and token block that wrote it last.
struct FakeCard {
    using Owner = std::pair<uint64_t, uint32_t>;
    dw::StepViews                   views;
    dw::KvPoolLayout                pool;
    std::vector<std::vector<Owner>> rows;

    std::vector<dw::TableWrite> tables(const dw::KvPages& pages, uint32_t slot) {
        std::vector<dw::TableWrite> out;
        std::string                 err;
        const dw::SlotPages         sp{pages.map(slot), pages.slot_pages()};
        check(dw::slot_tables(views, pool, slot, out, &err, &sp) && out.size() == 12u,
              "tables of slot " + std::to_string(slot) + ": " + err);
        for (size_t s = 0u; s < 4u && out.size() == 12u; ++s) {
            check(out[2u * s].values == out[2u * s + 1u].values, "a source reads the blocks it writes");
        }
        rows.resize(std::max(rows.size(), out.size()));
        return out;
    }
    Owner& at(size_t table, int32_t block) {
        if (size_t(block) >= rows[table].size()) rows[table].resize(size_t(block) + 1u);
        return rows[table][size_t(block)];
    }
    void write(const dw::KvPages& pages, uint32_t slot, uint64_t chat, uint32_t from, uint32_t to) {
        const std::vector<dw::TableWrite> t = tables(pages, slot);
        for (size_t i = 0u; i < t.size(); ++i) {
            for (uint32_t b = from / 128u; b < dw::KvPages::pages(to); ++b) {
                if (t[i].values[b] < 0) return check(false, "a fed position has no block");
                at(i, t[i].values[b]) = Owner{chat, b};
            }
        }
    }
    size_t foreign(const dw::KvPages& pages, uint32_t slot, uint64_t chat, uint32_t tokens) {
        const std::vector<dw::TableWrite> t   = tables(pages, slot);
        size_t                            bad = 0u;
        for (size_t i = 0u; i < t.size(); ++i) {
            for (uint32_t b = 0u; b < dw::KvPages::pages(tokens); ++b) {
                bad += t[i].values[b] < 0 || at(i, t[i].values[b]) != Owner{chat, b} ? 1u : 0u;
            }
        }
        return bad;
    }
};

// Eight slots of mixed 2K to 128K chats on a pool of three full chats: random arrivals, growth, warm next turns, trims
// and evictions. After every event each live or idle chat still reads exactly the blocks it wrote.
void check_mixed_soak() {
    dw::KvPages pages;
    std::string err;
    check(pages.init(kSlots, kPositions, 3u * kPositions, &err), "the pool: " + err);
    FakeCard card;
    card.views = source_views(kSlots, pages.slice_pages(), pages.slot_pages());
    check(dw::kv_pool_layout(card.views.kv, pages.slice_pages() * 128u, false, card.pool, &err, dw::KvRoom::Tokens),
          "the slice layout: " + err);
    struct Chat {
        uint64_t id = 0u;
        uint32_t tokens = 0u;
    };
    std::vector<Chat>                       chats(kSlots);
    std::mt19937                            rng(1214u);
    std::uniform_int_distribution<uint32_t> any(0u, 0xFFFFFFFFu);
    uint64_t                                next = 1u, waits = 0u, warm = 0u;
    for (uint32_t event = 0u; event < 1000u && g_failed == 0; ++event) {
        const uint32_t slot   = any(rng) % kSlots;
        Chat&          c      = chats[slot];
        const bool     reuse  = c.tokens > 0u && any(rng) % 2u == 0u;
        const uint32_t keep   = reuse ? c.tokens - any(rng) % std::min(c.tokens, 2048u) : 0u;
        const uint32_t prompt = std::min(kPositions - 4096u, keep + 2048u + any(rng) % 126976u);
        const uint32_t room   = std::min(kPositions, prompt + 4096u);
        for (uint32_t v = 0u; v < kSlots && pages.short_of(room) > 0u; ++v) {
            if (v == slot) continue;
            pages.release(v);
            chats[v] = Chat{};
        }
        if (pages.short_of(room) > 0u && !reuse) pages.release(slot);
        if (!pages.reserve(slot, keep, room, err)) {
            ++waits;
            pages.release(slot);
            c = Chat{};
            continue;
        }
        if (!reuse) c.id = next++;
        warm += reuse ? 1u : 0u;
        card.write(pages, slot, c.id, keep, prompt);
        c.tokens = prompt;
        check(pages.reserve(slot, prompt, prompt, err), "a trim always fits: " + err);
        std::set<int32_t> held;
        size_t            count = 0u;
        for (uint32_t s = 0u; s < kSlots; ++s) {
            held.insert(pages.map(s).begin(), pages.map(s).end());
            count += pages.map(s).size();
            if (chats[s].tokens > 0u) {
                check(card.foreign(pages, s, chats[s].id, chats[s].tokens) == 0u, "slot " + std::to_string(s) + " bled");
            }
        }
        check(held.size() == count, "no page has two owners");
    }
    check(waits == 0u && warm > 100u, "every request fit after evictions, and warm turns ran");
    check(pages.audit(&err), "the pool's books balance: " + err);
}

void check_limits() {
    dw::KvPages pages;
    std::string err;
    check(!pages.init(kSlots, kPositions, kPositions - 1u, &err), "a pool under one full chat is refused");
    check(pages.init(kSlots, kPositions, 2u * kPositions, &err), "two full chats: " + err);
    const uint32_t before = pages.epoch(0u);
    check(!pages.holds(0u, 0) && pages.reserve(0u, 0u, kPositions, err) && pages.epoch(0u) != before, "slot 0 maps");
    check(pages.holds(0u, int32_t(kPositions) - 1) && !pages.holds(0u, int32_t(kPositions)), "exactly its room");
    check(pages.reserve(1u, 0u, kPositions, err) && !pages.reserve(2u, 0u, 128u, err), "the third chat finds no page");
    check(pages.short_of(129u) == 2u, "and is told how many are missing");
    pages.release(0u);
    check(pages.reserve(2u, 0u, 128u, err) && pages.map(0u).empty(), "a released chat's pages serve the next");
}

// Serve-layer fake stepper backed by KvPages and FakeCard so BatchLoop admission, queueing, oldest-idle eviction,
// trim on finish, mid-prefill cancel, and secret isolation across all 12 block tables are verified end to end.
constexpr size_t kServeVocab = 200000u;

class FakePagedBatchStepper final : public sv::BatchStepper {
public:
    dw::KvPages                           pages;
    FakeCard                              card;
    uint32_t                              slots = 0u;
    std::vector<uint64_t>                 slot_secret;
    std::vector<uint32_t>                 slot_len;
    std::vector<uint32_t>                 released_slots;
    std::unordered_map<uint64_t, int32_t> eos_at_pos;
    uint64_t                              resume_hits = 0u;

    bool init(uint32_t num_slots, uint32_t max_pos, uint64_t pool_tokens, std::string& err) {
        slots = num_slots;
        if (!pages.init(num_slots, max_pos, pool_tokens, &err)) return false;
        card.views = source_views(num_slots, pages.slice_pages(), pages.slot_pages());
        if (!dw::kv_pool_layout(card.views.kv, pages.slice_pages() * dw::KvPages::kPageTokens, false, card.pool, &err,
                                dw::KvRoom::Tokens)) {
            return false;
        }
        slot_secret.assign(num_slots, 0u);
        slot_len.assign(num_slots, 0u);
        return true;
    }

    uint32_t kv_pages_short(uint32_t tokens) const override { return pages.short_of(tokens); }

    bool kv_reserve(uint32_t slot_id, uint32_t keep, uint32_t tokens, std::string& err) override {
        if (!pages.reserve(slot_id, keep, tokens, err)) return false;
        if (slot_id < slots) {
            if (keep == 0u) {
                slot_secret[slot_id] = 0u;
                slot_len[slot_id]    = 0u;
            } else if (slot_len[slot_id] > keep) {
                slot_len[slot_id] = keep;
            }
        }
        return true;
    }

    void kv_release(uint32_t slot_id) override {
        released_slots.push_back(slot_id);
        if (slot_id < slots) {
            slot_secret[slot_id] = 0u;
            slot_len[slot_id]    = 0u;
        }
        pages.release(slot_id);
    }

    uint32_t max_prefix_truncate_room() const override { return 128u; }

    bool reset_slot(uint32_t slot_id, std::string&) override {
        if (slot_id < slots) {
            slot_secret[slot_id] = 0u;
            slot_len[slot_id]    = 0u;
        }
        return true;
    }

    bool resume_slot(uint32_t slot_id, std::span<const int32_t>, uint64_t committed, bool, std::string&) override {
        ++resume_hits;
        if (slot_id < slots) slot_len[slot_id] = std::min(slot_len[slot_id], static_cast<uint32_t>(committed));
        return true;
    }

    void audit_isolation(const std::string& stage) {
        std::set<int32_t> held;
        size_t            count = 0u;
        for (uint32_t s = 0u; s < slots; ++s) {
            held.insert(pages.map(s).begin(), pages.map(s).end());
            count += pages.map(s).size();
            if (slot_len[s] > 0u) {
                check(slot_secret[s] != 0u, stage + ": active/idle slot has a secret");
                check(card.foreign(pages, s, slot_secret[s], slot_len[s]) == 0u,
                      stage + ": slot " + std::to_string(s) + " secret isolated across all 12 tables");
            }
        }
        check(held.size() == count, stage + ": no physical page owned by two slots");
        std::string err;
        check(pages.audit(&err), stage + ": pool audit clean: " + err);
    }

    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool,
                    std::vector<std::vector<float>>& logits_out, std::string& err) override {
        logits_out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            const sv::BatchRow& r = rows[i];
            if (!pages.holds(r.slot_id, r.position)) {
                err = "unmapped position " + std::to_string(r.position) + " on slot " + std::to_string(r.slot_id);
                check(false, err);
                return false;
            }
            if (r.position == 0) {
                slot_secret[r.slot_id] = static_cast<uint64_t>(r.token);
            } else {
                check(slot_secret[r.slot_id] != 0u, "step_batch: non-zero position has initialized secret");
            }
            const uint32_t pos = static_cast<uint32_t>(r.position);
            card.write(pages, r.slot_id, slot_secret[r.slot_id], pos, pos + 1u);
            slot_len[r.slot_id] = std::max(slot_len[r.slot_id], pos + 1u);
            if (r.want_logits) {
                logits_out[i].assign(kServeVocab, 0.0f);
                const auto it = eos_at_pos.find(slot_secret[r.slot_id]);
                const size_t tok =
                    (it != eos_at_pos.end() && r.position >= it->second)
                        ? static_cast<size_t>(sv::kEosId)
                        : static_cast<size_t>((r.token + 1) % static_cast<int32_t>(kServeVocab));
                logits_out[i][tok] = 10.0f;
            }
        }
        audit_isolation("step_batch");
        return true;
    }

    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
};

std::vector<int32_t> secret_prompt(int32_t secret_base, size_t len) {
    std::vector<int32_t> p(len);
    for (size_t i = 0u; i < len; ++i) p[i] = secret_base + static_cast<int32_t>(i);
    return p;
}

std::string enqueue_json(uint64_t id, const std::vector<int32_t>& prompt, uint32_t max_tokens) {
    std::string ids;
    for (const int32_t t : prompt) ids += (ids.empty() ? "" : ",") + std::to_string(t);
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + ids +
           "],\"max_tokens\":" + std::to_string(max_tokens) +
           ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0,\"min_p\":0.0,\"stop\":[],"
           "\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}}";
}

bool has_frame(const std::vector<std::string>& frames, const std::string& a, const std::string& b = "") {
    for (const std::string& f : frames) {
        if (f.find(a) != std::string::npos && (b.empty() || f.find(b) != std::string::npos)) return true;
    }
    return false;
}

void drain_serve(sv::BatchLoop& loop, int max_ticks = 128) {
    for (int i = 0; i < max_ticks; ++i) {
        check(loop.tick(), "serve tick ok");
        if (loop.scheduler().empty() && loop.pending_count() == 0u) return;
    }
    check(false, "serve loop drained within tick budget");
}

void check_serve_trim_and_lru_eviction() {
    // 4 slots, 512 max positions (4 pages), 1024 pool tokens (8 pages total).
    constexpr uint32_t kServeSlots = 4u;
    constexpr uint32_t kServePos   = 512u;
    constexpr uint64_t kServePool  = 1024u;

    // 1) Trim on finish: reserve 3 pages (64 + 300 + 16 = 380 tokens), stop via EOS at pos 64 (65 tokens -> 1 page).
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true, false);
        FakePagedBatchStepper    stepper;
        std::string              err;
        check(stepper.init(kServeSlots, kServePos, kServePool, err), "serve trim pool init: " + err);

        dw::sched::SchedConfig cfg{};
        cfg.max_slots                 = kServeSlots;
        cfg.max_positions             = kServePos;
        cfg.solo_prefill_budget       = 256u;
        cfg.concurrent_prefill_budget = 256u;
        cfg.indexer_active            = true;
        sv::BatchLoop loop(stepper, wire, inbox, kServeVocab, cfg);

        stepper.eos_at_pos[1000u] = 64;
        inbox.line(enqueue_json(1u, secret_prompt(1000, 64u), 300u));
        check(loop.tick(), "trim: first tick admits req 1");
        check(stepper.pages.map(0u).size() == 3u && stepper.pages.free_pages() == 5u,
              "trim: req 1 reserves full 3-page reply room at admission");
        drain_serve(loop);
        check(has_frame(frames, "\"event\":\"done\"", "\"req_id\":1"), "trim: req 1 finished cleanly");
        check(stepper.pages.map(0u).size() == 1u && stepper.pages.free_pages() == 7u,
              "trim: req 1 trimmed from 3 pages down to 1 page on finish");
        stepper.audit_isolation("after_trim");
    }

    // 2) Oldest-idle LRU eviction order + shared-prefix protection on a fresh 8-page pool.
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true, false);
        FakePagedBatchStepper    stepper;
        std::string              err;
        check(stepper.init(kServeSlots, kServePos, kServePool, err), "serve lru pool init: " + err);

        dw::sched::SchedConfig cfg{};
        cfg.max_slots                 = kServeSlots;
        cfg.max_positions             = kServePos;
        cfg.solo_prefill_budget       = 512u;
        cfg.concurrent_prefill_budget = 512u;
        cfg.indexer_active            = true;
        sv::BatchLoop loop(stepper, wire, inbox, kServeVocab, cfg);

        // Populate slots 0..3 concurrently (1 + 2 + 2 + 2 = 7 pages <= 8) with staggered finish times: 0 < 1 < 2 < 3.
        inbox.line(enqueue_json(2u, secret_prompt(2000, 64u), 1u));   // slot 0: 1 page, finishes 1st (idle_seq 1)
        inbox.line(enqueue_json(3u, secret_prompt(3000, 130u), 2u));  // slot 1: 2 pages, finishes 2nd (idle_seq 2)
        inbox.line(enqueue_json(4u, secret_prompt(4000, 130u), 4u));  // slot 2: 2 pages, finishes 3rd (idle_seq 3)
        inbox.line(enqueue_json(5u, secret_prompt(5000, 130u), 6u));  // slot 3: 2 pages, finishes 4th (idle_seq 4)
        drain_serve(loop);
        check(stepper.pages.free_pages() == 1u, "lru setup: 7 pages held across 4 idle slots, 1 free");
        check(stepper.pages.map(0u).size() == 1u && stepper.pages.map(1u).size() == 2u &&
                  stepper.pages.map(2u).size() == 2u && stepper.pages.map(3u).size() == 2u,
              "lru setup: per-slot idle page counts match");

        // Req 6 needs 4 pages (260 + 120 + 16 = 396 -> 4p, short by 3). Must evict slot 0 (1p), then slot 1 (2p).
        stepper.released_slots.clear();
        stepper.eos_at_pos[6000u] = 262;  // stops early at 263 tokens -> trims 4p -> 3p
        inbox.line(enqueue_json(6u, secret_prompt(6000, 260u), 120u));
        check(loop.tick(), "lru: tick admits req 6 after evicting oldest idle slots");
        check(stepper.released_slots == std::vector<uint32_t>({0u, 1u}),
              "lru: evicted idle slots in strict oldest-first order [0, 1]");
        check(stepper.pages.map(2u).size() == 2u && stepper.pages.map(3u).size() == 2u,
              "lru: newer idle slots 2 and 3 stayed resident and un-evicted");
        stepper.audit_isolation("after_lru_evict");
        drain_serve(loop);
        check(has_frame(frames, "\"event\":\"done\"", "\"req_id\":6"), "lru: req 6 completed cleanly");
        check(!has_frame(frames, "\"event\":\"error\""), "lru: zero error frames");
        check(stepper.pages.map(0u).size() == 3u && stepper.pages.free_pages() == 1u,
              "lru: req 6 trimmed from 4 pages down to 3 pages on slot 0");

        // 3) Shared-prefix protection: slot 2 (oldest idle, secret 4000) shares 64+ prefix tokens with req 7, while
        // slot 3 (newer, secret 5000) and slot 0 (newest, secret 6000) are unrelated. Req 7 needs 4 pages (short 3)
        // -> must evict unrelated slots [3, 0] in oldest-first order and leave prefix-sharing slot 2 intact!
        stepper.released_slots.clear();
        stepper.eos_at_pos[4000u] = 134;
        auto shared_p = secret_prompt(4000, 130u);
        shared_p.push_back(4999);
        inbox.line(enqueue_json(7u, shared_p, 260u));  // kv_room = 131 + 260 + 16 = 407 -> 4 pages
        check(loop.tick(), "lru prefix: tick admits req 7");
        check(stepper.released_slots == std::vector<uint32_t>({3u, 0u}),
              "lru prefix: unrelated slots [3, 0] evicted before older prefix-sharing slot 2");
        drain_serve(loop);
        check(has_frame(frames, "\"event\":\"done\"", "\"req_id\":7"), "lru prefix: req 7 completed cleanly");
        stepper.audit_isolation("after_lru_prefix");
    }
}

void check_serve_queue_when_full_and_cancel_mid_prefill() {
    constexpr uint32_t kServeSlots = 4u;
    constexpr uint32_t kServePos   = 512u;
    constexpr uint64_t kServePool  = 1024u;  // 8 pages

    // 1) Queue when full (all pages held by active running chats), then admit automatically on finish + trim.
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true, false);
        FakePagedBatchStepper    stepper;
        std::string              err;
        check(stepper.init(kServeSlots, kServePos, kServePool, err), "queue pool init: " + err);

        dw::sched::SchedConfig cfg{};
        cfg.max_slots                 = kServeSlots;
        cfg.max_positions             = kServePos;
        cfg.solo_prefill_budget       = 256u;
        cfg.concurrent_prefill_budget = 256u;
        cfg.indexer_active            = true;
        sv::BatchLoop loop(stepper, wire, inbox, kServeVocab, cfg);

        // Each request needs 3 pages (160 + 180 + 16 = 356 -> 3p). Two fit (6p used, 2p free); 3rd must queue!
        stepper.eos_at_pos[10000u] = 160;  // req 10 stops after 1st decode step -> trims 3p -> 2p (free becomes 3p!)
        stepper.eos_at_pos[11000u] = 162;
        stepper.eos_at_pos[12000u] = 162;
        inbox.line(enqueue_json(10u, secret_prompt(10000, 160u), 180u));
        inbox.line(enqueue_json(11u, secret_prompt(11000, 160u), 180u));
        inbox.line(enqueue_json(12u, secret_prompt(12000, 160u), 180u));

        check(loop.tick(), "queue: initial tick ok");
        check(loop.scheduler().active_count() == 2u && loop.pending_count() == 1u,
              "queue: req 10 and 11 admitted (6 pages), req 12 queued (needs 3, only 2 free)");
        check(stepper.pages.free_pages() == 2u, "queue: 2 free pages left while req 12 waits");

        // Drain: once req 10 finishes and trims from 3p -> 2p (free=3p), req 12 must automatically admit and finish.
        drain_serve(loop);
        check(has_frame(frames, "\"event\":\"done\"", "\"req_id\":10") &&
                  has_frame(frames, "\"event\":\"done\"", "\"req_id\":11") &&
                  has_frame(frames, "\"event\":\"done\"", "\"req_id\":12"),
              "queue: all 3 requests completed cleanly after waiting in queue");
        check(!has_frame(frames, "\"event\":\"error\""), "queue: zero error frames");
        stepper.audit_isolation("after_queue_drain");
    }

    // 2) Cancel mid-prefill immediately releases pages and unblocks a queued request with full secret isolation.
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true, false);
        FakePagedBatchStepper    stepper;
        std::string              err;
        check(stepper.init(kServeSlots, kServePos, kServePool, err), "cancel pool init: " + err);

        dw::sched::SchedConfig cfg{};
        cfg.max_slots                 = kServeSlots;
        cfg.max_positions             = kServePos;
        cfg.solo_prefill_budget       = 64u;
        cfg.concurrent_prefill_budget = 64u;
        cfg.max_slot_prefill_chunk    = 64u;  // 200-token prompt takes 4 prefill chunks (64+64+64+8)
        cfg.indexer_active            = true;
        sv::BatchLoop loop(stepper, wire, inbox, kServeVocab, cfg);

        // Req 20 (4p) + Req 21 (4p) fill 8/8 pages; Req 22 (3p) queues.
        inbox.line(enqueue_json(20u, secret_prompt(20000, 200u), 250u));  // kv_room = 466 -> 4 pages
        inbox.line(enqueue_json(21u, secret_prompt(21000, 200u), 250u));  // kv_room = 466 -> 4 pages
        inbox.line(enqueue_json(22u, secret_prompt(22000, 160u), 160u));  // kv_room = 336 -> 3 pages

        check(loop.tick(), "cancel: tick 1 admits req 20 & 21 and runs first 64-token prefill chunk");
        check(loop.scheduler().active_count() == 2u && loop.pending_count() == 1u,
              "cancel: req 20 & 21 active mid-prefill, req 22 queued");
        check(loop.scheduler().slot(0u).state == dw::sched::SlotState::kPrefill &&
                  loop.scheduler().slot(0u).prefilled < 200u,
              "cancel: req 20 is genuinely mid-prefill before cancel");
        check(stepper.pages.free_pages() == 0u, "cancel: pool 100% full (0 free pages)");

        // Cancel req 20 mid-prefill -> its 4 pages must release immediately so req 22 (3p) admits on the very next tick!
        inbox.line("{\"cmd\":\"cancel\",\"id\":20}");
        check(loop.tick(), "cancel: tick 2 processes mid-prefill cancel and admits queued req 22");
        check(has_frame(frames, "\"event\":\"cancelled\"", "\"req_id\":20"),
              "cancel: req 20 emitted cancelled event");
        check(loop.pending_count() == 0u && loop.scheduler().active_count() == 2u,
              "cancel: queued req 22 immediately admitted onto freed pages while req 21 keeps running");
        check(stepper.pages.free_pages() == 1u,
              "cancel: 4 pages freed from req 20 and 3 reserved by req 22 (1 free)");
        stepper.audit_isolation("after_mid_prefill_cancel");

        // Let req 21 and req 22 finish early via EOS so drain stays fast.
        stepper.eos_at_pos[21000u] = 200;
        stepper.eos_at_pos[22000u] = 160;
        drain_serve(loop);
        check(has_frame(frames, "\"event\":\"done\"", "\"req_id\":21") &&
                  has_frame(frames, "\"event\":\"done\"", "\"req_id\":22"),
              "cancel: req 21 and req 22 both finished cleanly after reusing cancelled pages");
        check(!has_frame(frames, "\"event\":\"error\""), "cancel: zero error frames");
        stepper.audit_isolation("after_cancel_drain");
    }
}

} // namespace

int main() {
    check_token_room();
    check_limits();
    check_mixed_soak();
    check_serve_trim_and_lru_eviction();
    check_serve_queue_when_full_and_cancel_mid_prefill();
    std::printf("%s (%d checks)\n", g_failed == 0 ? "PASS: dsv41 kv pages" : "FAILED", g_checks);
    return g_failed == 0 ? 0 : 1;
}
