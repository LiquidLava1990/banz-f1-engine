// SPDX-License-Identifier: Apache-2.0
// The host RAM tier of DeepSeek V4.1 KV pages (tools/banz_dsv41_kv_host.hpp) over the real page pool, with four fake ranks
// that finish copies late, each at its own pace, and read a page only when its copy completes. Every card page, window and
// host frame carries a tag of the whole prefix behind it, so a chat that gets another chat's rows, or its own stale ones,
// is caught without a card.
#include "../../tools/banz_dsv41_kv_host.hpp"
#include "../../tools/banz_dsv41_kv_pages.hpp"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

namespace dw = banz::dsv41;
namespace kh = banz::dsv41::kvhost;

constexpr uint32_t kRanks = 4u, kSlots = 6u, kChats = 40u, kPage = 128u, kRing = 2176u;
constexpr uint32_t kPositions = 8192u, kWindowFrames = 5u, kFrames = 700u;
constexpr uint64_t kWindowVa = 1ull << 32u;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failed;
}

// Entry k tags the first k * kPage ids; the last entry tags them all.
std::vector<uint64_t> prefix_tags(const std::vector<int32_t>& ids) {
    std::vector<uint64_t> tags;
    uint64_t              h = 1469598103934665603ull;
    for (size_t i = 0u; i < ids.size(); ++i) {
        if (i % kPage == 0u) tags.push_back(h | 1u);
        h = (h ^ uint32_t(ids[i])) * 1099511628211ull;
    }
    tags.push_back(h | 1u);
    return tags;
}

// One rank: a tag a card page, kWindowFrames tags a slot's window, a tag a host frame. A piece moves one tag.
struct FakeCard {
    struct Op {
        kh::Dir   dir;
        kh::Piece piece;
    };
    std::vector<uint64_t>         pages;
    std::vector<uint64_t>         windows = std::vector<uint64_t>(kSlots * kWindowFrames);
    std::vector<uint64_t>         host    = std::vector<uint64_t>(kFrames);
    std::array<std::deque<Op>, 2> ops;
    std::array<uint64_t, 2>       issued{}, finished{};
    std::mt19937                  rng;

    uint64_t& card_tag(uint64_t va) { return va >= kWindowVa ? windows[size_t(va - kWindowVa)] : pages[size_t(va)]; }

    // The copies complete in order, a random few at a time, and read their source only then: the latest a real one may.
    void advance(uint32_t most) {
        for (uint32_t n = rng() % (most + 1u); n > 0u; --n) {
            const uint32_t d = rng() % 2u;
            if (ops[d].empty()) continue;
            const Op op = ops[d].front();
            ops[d].pop_front();
            ++finished[d];
            uint64_t& card = card_tag(op.piece.card_va);
            uint64_t& ram  = host[size_t(op.piece.host_va)];
            op.dir == kh::kSpill ? ram = card : card = ram;
        }
    }

    bool idle() { return rng() % 4u != 0u; }
    void pieces(const kh::Job& j, std::vector<kh::Piece>& out) const {
        if (j.end == 0u) return out.push_back({j.page, j.frames.front(), 1u});
        for (uint32_t k = 0u; k < kWindowFrames; ++k) out.push_back({kWindowVa + j.slot * kWindowFrames + k, j.frames[k], 1u});
    }
    bool submit(kh::Dir d, const kh::Piece& p, uint64_t& target, std::string&) {
        ops[d].push_back({d, p});
        target = ++issued[d];
        return true;
    }
    bool reached(kh::Dir d, uint64_t target) const { return finished[d] >= target; }
    bool wait(kh::Dir d, uint64_t target, std::string&) {
        while (finished[d] < target) advance(8u);
        return true;
    }
};

struct Slot {
    std::vector<int32_t> ids;  // the idle chat it holds
    uint64_t             used = 0u;
};

struct Rig {
    dw::KvPages           pages;
    kh::Store             store;
    std::vector<FakeCard> cards = std::vector<FakeCard>(kRanks);
    std::vector<kh::Lane> lanes = std::vector<kh::Lane>(kRanks);
    std::vector<Slot>     slots = std::vector<Slot>(kSlots);
    std::mt19937          rng{1214u};
    uint64_t              tick = 0u;
    std::string           err;

    Rig() {
        check(pages.init(kSlots, kPositions, 3u * kPositions, &err), "the page pool: " + err);
        store.init(kSlots, kFrames, kWindowFrames, kRing, 1u);
        for (uint32_t r = 0u; r < kRanks; ++r) {
            cards[r].pages.resize(size_t(pages.slice_pages()) * kSlots);
            cards[r].rng.seed(r);
        }
    }

    uint32_t page(uint32_t slot, uint32_t p) const { return uint32_t(pages.map(slot)[p]); }

    // One order of the crew.
    void order(bool alone) {
        for (uint32_t r = 0u; r < kRanks; ++r) {
            cards[r].advance(3u);
            check(lanes[r].pump(cards[r], store.queues(), 4u, alone, err), "a pump: " + err);
        }
        std::array<uint64_t, 2> done{~0ull, ~0ull};
        for (const kh::Lane& l : lanes) {
            for (const kh::Dir d : {kh::kSpill, kh::kRestore}) done[d] = std::min(done[d], l.done(d));
        }
        store.retire(done);
    }

    void evict(uint32_t slot) {
        store.release(slot, 0u);
        pages.release(slot);
        slots[slot].ids.clear();
    }

    // Feeds `ids` from token `from` on: every page it completes or starts, on every rank, and the slot's rings.
    void feed(uint32_t slot, const std::vector<int32_t>& ids, uint32_t from) {
        const std::vector<uint64_t> tags = prefix_tags(ids);
        for (FakeCard& c : cards) {
            for (uint32_t p = from / kPage; p + 1u < tags.size(); ++p) c.pages[page(slot, p)] = tags[p + 1u];
            for (uint32_t k = 0u; k < kWindowFrames; ++k) {
                c.windows[slot * kWindowFrames + k] = tags[ids.size() / kPage] + 2u * k;
            }
        }
    }

    // Card pages, on any rank, of the first `n` tokens that are not `ids`' own.
    uint32_t foreign(uint32_t slot, const std::vector<int32_t>& ids, uint32_t n) {
        const std::vector<uint64_t> tags = prefix_tags(ids);
        uint32_t                    bad  = 0u;
        for (FakeCard& c : cards) {
            for (uint32_t p = 0u; p < n / kPage; ++p) bad += c.pages[page(slot, p)] != tags[p + 1u] ? 1u : 0u;
        }
        return bad;
    }
    uint32_t foreign_window(uint32_t slot, const std::vector<int32_t>& ids, uint32_t end) {
        const uint64_t tag = prefix_tags(ids)[end / kPage];
        uint32_t       bad = 0u;
        for (FakeCard& c : cards) {
            for (uint32_t k = 0u; k < kWindowFrames; ++k) {
                bad += c.windows[slot * kWindowFrames + k] != tag + 2u * k ? 1u : 0u;
            }
        }
        return bad;
    }

    // The slot the turn runs in: its own if it is still resident, else the least recently used that no copy reads.
    uint32_t pick(const std::vector<int32_t>& ids, uint32_t& kept) {
        for (uint32_t s = 0u; s < kSlots; ++s) {
            const std::vector<int32_t>& have = slots[s].ids;
            if (have.size() >= kPage && have.size() <= ids.size() && std::equal(have.begin(), have.end(), ids.begin())) {
                kept = uint32_t(have.size());
                return s;
            }
        }
        for (;; order(true)) {
            uint32_t best = kSlots;
            for (uint32_t s = 0u; s < kSlots; ++s) {
                if (!store.busy(s) && (best == kSlots || slots[s].used < slots[best].used)) best = s;
            }
            if (best < kSlots) return best;
        }
    }

    // Pages for `tokens` tokens in `slot`, idle chats that no copy reads making room.
    void make_room(uint32_t slot, uint32_t keep, uint32_t tokens) {
        while (pages.short_of(tokens) > 0u) {
            uint32_t victim = kSlots;
            for (uint32_t s = 0u; s < kSlots; ++s) {
                const bool open = s != slot && !slots[s].ids.empty() && !store.busy(s);
                if (open && (victim == kSlots || slots[s].used < slots[victim].used)) victim = s;
            }
            victim < kSlots ? evict(victim) : order(true);
        }
        check(pages.reserve(slot, keep, tokens, err), "room for a turn: " + err);
    }

    // One turn of the chat `ids`: resume on the card, or from host RAM, or read it all; then save it. True on a restore.
    bool turn(std::vector<int32_t>& ids) {
        uint32_t       kept = 0u;
        const uint32_t slot = pick(ids, kept);
        if (kept == 0u) evict(slot);
        store.release(slot, kept);
        make_room(slot, kept, uint32_t(ids.size()));
        const kh::Store::Match m = store.find(ids, uint32_t(ids.size()) - 1u);
        const bool             back = m.tokens >= kept + 2u * kPage && kept == 0u;
        if (back) {
            store.restore(slot, m, [&](uint32_t p) { return page(slot, p); });
            while (!store.restored(slot)) order(rng() % 2u == 0u);
            check(foreign(slot, ids, m.tokens) == 0u, "a restored page is the chat's own");
            check(foreign_window(slot, ids, m.tokens) == 0u, "a restored window is the chat's own");
            kept = m.tokens;
        }
        feed(slot, ids, kept);
        slots[slot] = {ids, ++tick};
        store.save_pages(slot, ids, [&](uint32_t p) { return page(slot, p); });
        store.save_window(slot, uint32_t(ids.size()), uint32_t(ids.size()) + 16u);
        for (uint32_t n = rng() % 6u; n > 0u; --n) order(false);
        return back;
    }
};

// Forty chats, some behind one shared system prompt, each with its own secret, on a card pool of three full chats and a
// host tier that also overflows: 4,000 turns, cancels and edits. Every resident chat reads its own rows after each.
void check_secret_soak() {
    Rig                               rig;
    std::vector<std::vector<int32_t>> chats(kChats);
    const std::vector<int32_t>        system(3u * kPage + 17u, 11);
    uint32_t                          restores = 0u;
    for (uint32_t event = 0u; event < 4000u && g_failed == 0; ++event) {
        const uint32_t        id  = rig.rng() % kChats;
        std::vector<int32_t>& ids = chats[id];
        if (ids.empty() || ids.size() > kPositions - 1024u || rig.rng() % 40u == 0u) {
            ids = id % 2u == 0u ? system : std::vector<int32_t>{};
            ids.insert(ids.end(), 64u, int32_t(1000000u + event * 64u));  // the secret
        }
        for (uint32_t n = 1u + rig.rng() % 900u; n > 0u; --n) ids.push_back(int32_t(rig.rng() % 1000u));
        restores += rig.turn(ids) ? 1u : 0u;
        for (uint32_t s = 0u; s < kSlots; ++s) {
            const std::vector<int32_t>& held = rig.slots[s].ids;
            check(rig.foreign(s, held, uint32_t(held.size())) == 0u, "slot " + std::to_string(s) + " holds its own chat");
        }
        if (rig.rng() % 25u == 0u) rig.evict(rig.rng() % kSlots);  // a cancel, copies in flight or not
    }
    check(restores > 500u, "restores ran: " + std::to_string(restores));
    check(rig.store.stats().evicted_pages > 1000u && rig.store.stats().dropped_copies > 0u,
          "the tier overflowed and copies were dropped");
    check(rig.pages.audit(&rig.err), "the page pool's books balance: " + rig.err);
    for (uint32_t s = 0u; s < kSlots; ++s) rig.evict(s);
    while (rig.store.pending()) rig.order(true);
}

// A page is found only behind the very same tokens: one id changed anywhere before it hides it.
void check_exact_match() {
    Rig                  rig;
    std::vector<int32_t> ids(5u * kPage + 9u);
    for (size_t i = 0u; i < ids.size(); ++i) ids[i] = int32_t(i);
    rig.turn(ids);
    while (rig.store.pending()) rig.order(true);
    check(rig.store.find(ids, uint32_t(ids.size())).tokens == 5u * kPage, "the whole chat is found");
    check(rig.store.find(ids, 5u * kPage - 1u).tokens == 0u, "no window, no resume point");
    for (const uint32_t at : {0u, 127u, 128u, 639u}) {
        std::vector<int32_t> other = ids;
        other[at] += 1;
        check(rig.store.find(other, uint32_t(other.size())).tokens == 0u, "one id apart at " + std::to_string(at));
    }
    check(rig.store.kept_bytes(0u, uint32_t(ids.size())) == 5u + kWindowFrames, "all of it can come back");
}

} // namespace

int main() {
    check_exact_match();
    check_secret_soak();
    std::printf("%s\n", g_failed == 0 ? "PASS: dsv41 kv host" : "FAILED");
    return g_failed == 0 ? 0 : 1;
}
