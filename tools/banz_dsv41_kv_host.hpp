// SPDX-License-Identifier: Apache-2.0
#pragma once
// Host RAM tier of the DeepSeek V4.1 KV pages (BANZ_DSV41_HOST_KV_GIB), over the shared pages of banz_dsv41_kv_pages.hpp
// in the FP4 format of banz/dsv41_kv_quant.hpp. Every full page of a chat is copied to pinned host RAM once, as soon as
// its 128 tokens are committed, so evicting the chat later costs no copy; a returning chat gets its pages back instead
// of a prefill.
//   kept      a page of 128 tokens, and at the points where a chat may resume the window: the 128 ring rows of every
//             sink layer before that point. A chat resumes only where a window was kept.
//   lookup    a page is found under its parent page by its 128 ids (image ids are OverrideRows::match_ids content ids).
//             The hash only picks the bucket; ids and parent are compared whole, so no two prefixes ever mix.
//   threads   the loop thread owns Store and changes it between orders. Ranks read the queues inside an order and count
//             what they finished; the crew's gate orders the two, so nothing here locks.
//   copies    Lane::pump keeps at most `cap` bytes in flight a direction and does not wait, so a step's own small copies
//             queue behind at most that much. A copy whose card page is taken back is dropped, never published.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::dsv41::kvhost {

inline constexpr uint32_t kPageTokens = 128u;

enum Dir : uint32_t { kSpill = 0u, kRestore = 1u };

// One copy, the same on every rank; a rank's card gives the addresses.
struct Job {
    uint32_t              slot   = 0u;
    uint32_t              page   = 0u;    // a page job: the card page
    uint32_t              end    = 0u;    // above 0 a window job: the 128 ring rows of `slot` before position `end`
    uint32_t              at     = 0u;    // the chat's page it belongs to (a window: the page it ends)
    uint32_t              stored = 0u;    // Store's entry, still the same one while its id is `id`
    uint64_t              id     = 0u;
    std::vector<uint32_t> frames;         // the host frames its bytes fill in order
    bool                  dead   = false; // dropped: a rank that has not started it skips it
};

struct Queue {
    std::deque<Job> jobs;
    uint64_t        first = 0u;  // the number of jobs.front()
    uint64_t        end() const noexcept { return first + jobs.size(); }
};
using Queues = std::array<Queue, 2>;

struct Piece {
    uint64_t card_va = 0u, host_va = 0u, bytes = 0u;
};

// A rank's progress through the queues, on the rank's own thread. Card gives:
//   bool idle()                                              nothing still computes, so finished rows are in HBM
//   void pieces(const Job&, std::vector<Piece>&)
//   bool submit(Dir, const Piece&, uint64_t& target, std::string& err)
//   bool reached(Dir, uint64_t target)                       never waits
//   bool wait(Dir, uint64_t target, std::string& err)
class Lane {
public:
    uint64_t done(Dir d) const noexcept { return side_[d].done; }

    // Counts finished copies and submits more, restores first. `alone`: no step needs the card, so it waits for what it
    // submitted and the caller sees progress.
    template <class Card>
    bool pump(Card& card, const Queues& queues, uint64_t cap, bool alone, std::string& err) {
        for (const Dir d : {kRestore, kSpill}) {
            retire(card, d);
            const bool ready = side_[d].next < queues[d].end() && (d == kRestore || card.idle());
            if (ready && !submit(card, d, queues[d], cap, err)) return false;
        }
        for (const Dir d : {kRestore, kSpill}) {
            if (!alone || side_[d].flight.empty()) continue;
            if (!card.wait(d, side_[d].flight.back().target, err)) return false;
            retire(card, d);
        }
        return true;
    }

private:
    struct Flight {
        uint64_t target = 0u, bytes = 0u;
        uint64_t done   = 0u;  // jobs finished once this piece is; 0 when it is not a job's last
    };
    struct Side {
        std::deque<Flight> flight;
        std::vector<Piece> pieces;     // of job `next`, submitted up to `at`
        size_t             at        = 0u;
        uint64_t           next      = 0u;
        uint64_t           done      = 0u;
        uint64_t           in_flight = 0u;
    };

    template <class Card>
    bool submit(Card& card, Dir d, const Queue& q, uint64_t cap, std::string& err) {
        Side& s = side_[d];
        while (s.next < q.end() && s.in_flight < cap) {
            const Job& j = q.jobs[size_t(s.next - q.first)];
            if (s.at == 0u) {
                s.pieces.clear();
                if (!j.dead) card.pieces(j, s.pieces);
            }
            if (s.at < s.pieces.size()) {
                const Piece& p = s.pieces[s.at++];
                Flight       f{0u, p.bytes, 0u};
                if (!card.submit(d, p, f.target, err)) return false;
                s.flight.push_back(f);
                s.in_flight += p.bytes;
            }
            if (s.at < s.pieces.size()) continue;
            s.at = 0u;
            ++s.next;
            (s.flight.empty() ? s.done : s.flight.back().done) = s.next;
        }
        return true;
    }

    template <class Card>
    void retire(Card& card, Dir d) {
        Side& s = side_[d];
        while (!s.flight.empty() && card.reached(d, s.flight.front().target)) {
            s.in_flight -= s.flight.front().bytes;
            s.done = std::max(s.done, s.flight.front().done);
            s.flight.pop_front();
        }
    }

    std::array<Side, 2> side_{};
};

// What the host holds, which chat slot reads or writes which part of it, and the copies still to make.
class Store {
public:
    // The longest stored prefix a chat can resume from: `tokens` of it, and its pages in order.
    struct Match {
        uint32_t              tokens = 0u;
        std::vector<uint32_t> path;
    };
    struct Stats {
        uint64_t saved_pages = 0u, restores = 0u, restored_tokens = 0u, evicted_pages = 0u, dropped_copies = 0u;
    };

    // `frames` host frames of one page each, a window taking `window_frames`; rings of `ring` rows a slot; `frame_bytes`
    // over all ranks, for reports.
    void init(uint32_t slots, uint32_t frames, uint32_t window_frames, uint32_t ring, uint64_t frame_bytes) {
        chats_.assign(slots, Chat{});
        free_.resize(frames);
        for (uint32_t f = 0u; f < frames; ++f) free_[f] = frames - 1u - f;
        window_frames_ = window_frames;
        ring_          = ring;
        frame_bytes_   = frame_bytes;
    }

    bool          on() const noexcept { return window_frames_ > 0u; }
    bool          pending() const noexcept { return !queues_[kSpill].jobs.empty() || !queues_[kRestore].jobs.empty(); }
    const Queues& queues() const noexcept { return queues_; }
    const Stats&  stats() const noexcept { return stats_; }
    // True while a copy still reads slot `slot`: its pages and rings must not go to another chat yet.
    bool busy(uint32_t slot) const noexcept { return chats_[slot].spills > 0u; }
    // True once no copy into slot `slot` is left.
    bool restored(uint32_t slot) const noexcept { return chats_[slot].restores == 0u; }

    // Slot `slot` committed `ids`; page_of(p) is the card page of its page p. Queues every full page not stored yet.
    template <class PageOf>
    void save_pages(uint32_t slot, std::span<const int32_t> ids, PageOf&& page_of) {
        std::vector<Ref>& path = chats_[slot].path;
        const uint32_t    full = uint32_t(ids.size()) / kPageTokens;
        if (full <= path.size()) return;
        if (!alive(path)) path.clear();
        for (uint32_t p = uint32_t(path.size()); p < full; ++p) {
            const int32_t* mine   = ids.data() + size_t(p) * kPageTokens;
            const uint64_t parent = p > 0u ? path[p - 1u].id : 0u;
            uint32_t       at     = child(parent, mine);
            if (at == kNone) {
                Job j;
                if (!take(1u, j.frames)) return;  // copies in flight hold every frame: the next call tries again
                at     = add(parent, mine);
                j.slot = slot;
                j.page = page_of(p);
                j.at   = p;
                push(kSpill, std::move(j), at);
            }
            path.push_back({at, entries_[at].id});
        }
        touch(path);
    }

    // Queues the window that ends at the last full page of `tokens`, while the slot's rings, fed up to `fed`, hold it.
    void save_window(uint32_t slot, uint32_t tokens, uint32_t fed) {
        const std::vector<Ref>& path  = chats_[slot].path;
        const uint32_t          pages = tokens / kPageTokens, end = pages * kPageTokens;
        if (pages == 0u || pages > path.size() || fed + kPageTokens > end + ring_) return;
        const Ref ref = path[pages - 1u];
        Entry&    e   = entries_[ref.at];
        if (e.id != ref.id || e.window_busy || !e.window.empty()) return;
        ++e.pins;  // room for the window must not come from its own page
        Job j;
        if (!take(window_frames_, j.frames)) {
            --e.pins;
            return;
        }
        e.window_busy = true;
        j.slot        = slot;
        j.end         = end;
        j.at          = pages - 1u;
        push(kSpill, std::move(j), ref.at);
    }

    // Slot `slot` keeps only its first `keep` tokens and its rings go on: drops the copies that would read what changes.
    void release(uint32_t slot, uint32_t keep) {
        const uint32_t pages = keep / kPageTokens;
        for (Job& j : queues_[kSpill].jobs) {
            if (j.slot == slot && !j.dead && (j.end > 0u || j.at >= pages)) drop(j);
        }
        std::vector<Ref>& path = chats_[slot].path;
        if (path.size() > pages) path.resize(pages);
    }

    // The longest prefix of `ids`, at most `limit` tokens, whose pages are all stored and whose end has a window.
    Match find(std::span<const int32_t> ids, uint32_t limit) const {
        Match          m;
        const uint32_t pages  = uint32_t(std::min<size_t>(ids.size(), limit)) / kPageTokens;
        uint64_t       parent = 0u;
        for (uint32_t p = 0u; p < pages; ++p) {
            const uint32_t at = child(parent, ids.data() + size_t(p) * kPageTokens);
            if (at == kNone || !entries_[at].ready) break;
            m.path.push_back(at);
            parent = entries_[at].id;
            if (!entries_[at].window.empty()) m.tokens = (p + 1u) * kPageTokens;
        }
        m.path.resize(m.tokens / kPageTokens);
        return m;
    }

    // Queues `m` into slot `slot`, whose card pages page_of(p) nothing else uses; restored(slot) tells when it is there.
    template <class PageOf>
    void restore(uint32_t slot, const Match& m, PageOf&& page_of) {
        std::vector<Ref>& path = chats_[slot].path;
        path.clear();
        for (uint32_t p = 0u; p < m.path.size(); ++p) {
            Job j;
            j.slot   = slot;
            j.page   = page_of(p);
            j.at     = p;
            j.frames.assign(1u, entries_[m.path[p]].frame);
            ++entries_[m.path[p]].pins;
            push(kRestore, std::move(j), m.path[p]);
            path.push_back({m.path[p], entries_[m.path[p]].id});
        }
        if (m.path.empty()) return;
        Entry& last = entries_[m.path.back()];
        Job    w;
        w.slot   = slot;
        w.end    = m.tokens;
        w.at     = uint32_t(m.path.size()) - 1u;
        w.frames = last.window;
        ++last.pins;
        push(kRestore, std::move(w), m.path.back());
        touch(path);
        touch(m.path.back(), true);
        ++stats_.restores;
        stats_.restored_tokens += m.tokens;
    }

    // Every rank finished the jobs numbered below done[dir].
    void retire(const std::array<uint64_t, 2>& done) {
        for (const Dir d : {kSpill, kRestore}) {
            Queue& q = queues_[d];
            while (q.first < done[d]) {
                Job j = std::move(q.jobs.front());
                q.jobs.pop_front();
                ++q.first;
                d == kSpill ? settle_spill(j) : settle_restore(j);
            }
        }
    }

    // Host bytes that bring back all full pages of slot `slot`'s `tokens`; 0 while any of it, or its window, is missing.
    uint64_t kept_bytes(uint32_t slot, uint32_t tokens) const {
        const Chat&    c     = chats_[slot];
        const uint32_t pages = tokens / kPageTokens;
        if (pages == 0u || c.spills > 0u || c.path.size() != pages || !alive(c.path)) return 0u;
        for (const Ref& r : c.path) {
            if (!entries_[r.at].ready) return 0u;
        }
        const size_t window = entries_[c.path.back().at].window.size();
        return window == 0u ? 0u : (uint64_t(pages) + window) * frame_bytes_;
    }

private:
    static constexpr uint32_t kNone = ~0u;

    struct Entry {
        uint64_t                         id     = 0u;  // never used twice; 0: the entry is free
        uint64_t                         parent = 0u;  // the id of the page before it, 0 for a first page
        uint64_t                         key    = 0u;
        uint64_t                         seq = 0u, window_seq = 0u;  // places in lru_, 0: not in it
        uint32_t                         pins  = 0u;                 // copies that need the entry to stay
        uint32_t                         frame = 0u;
        bool                             ready = false, window_busy = false;
        std::vector<uint32_t>            window;
        std::array<int32_t, kPageTokens> ids{};
    };
    struct Ref {
        uint32_t at = 0u;
        uint64_t id = 0u;
    };
    struct Chat {
        std::vector<Ref> path;  // the stored pages of its first tokens, in order
        uint32_t         spills = 0u, restores = 0u;
    };

    static uint64_t bucket(uint64_t parent, const int32_t* ids) noexcept {
        uint64_t h = parent * 0x9E3779B97F4A7C15ull + 1u;
        for (uint32_t i = 0u; i < kPageTokens; ++i) {
            h = (h ^ uint32_t(ids[i])) * 0xFF51AFD7ED558CCDull;
            h ^= h >> 32u;
        }
        return h;
    }

    uint32_t child(uint64_t parent, const int32_t* ids) const {
        const auto [lo, hi] = by_key_.equal_range(bucket(parent, ids));
        for (auto it = lo; it != hi; ++it) {
            const Entry& e = entries_[it->second];
            if (e.parent == parent && std::equal(e.ids.begin(), e.ids.end(), ids)) return it->second;
        }
        return kNone;
    }

    bool alive(const std::vector<Ref>& path) const {
        return std::all_of(path.begin(), path.end(), [this](const Ref& r) { return entries_[r.at].id == r.id; });
    }

    uint32_t add(uint64_t parent, const int32_t* ids) {
        if (spare_.empty()) {
            spare_.push_back(uint32_t(entries_.size()));
            entries_.emplace_back();
        }
        const uint32_t at = spare_.back();
        spare_.pop_back();
        Entry& e = entries_[at];
        e.id     = ++last_id_;
        e.parent = parent;
        e.key    = bucket(parent, ids);
        std::copy_n(ids, kPageTokens, e.ids.begin());
        by_key_.emplace(e.key, at);
        return at;
    }

    // The entry out of every index; its page's frame is the caller's to give back.
    void forget(uint32_t at) {
        Entry& e = entries_[at];
        if (!e.window.empty()) drop_window(at);
        const auto [lo, hi] = by_key_.equal_range(e.key);
        by_key_.erase(std::find_if(lo, hi, [at](const auto& kv) { return kv.second == at; }));
        lru_.erase(e.seq);
        e = Entry{};
        spare_.push_back(at);
    }

    void drop_window(uint32_t at) {
        Entry& e = entries_[at];
        lru_.erase(e.window_seq);
        e.window_seq = 0u;
        give(e.window);
    }

    // Marks the entry's page, or its window, the most recently used.
    void touch(uint32_t at, bool window) {
        uint64_t& seq = window ? entries_[at].window_seq : entries_[at].seq;
        lru_.erase(seq);
        seq = ++tick_;
        lru_.emplace(seq, std::pair<uint32_t, bool>{at, window});
    }
    // A chat's pages, its first the newest, so a page never outlives the pages before it.
    void touch(const std::vector<Ref>& path) {
        for (auto r = path.rbegin(); r != path.rend(); ++r) {
            if (entries_[r->at].id == r->id && entries_[r->at].ready) touch(r->at, false);
        }
    }

    void give(std::vector<uint32_t>& frames) {
        free_.insert(free_.end(), frames.begin(), frames.end());
        frames.clear();
    }

    // `n` free frames into `out`, the least recently used pages and windows making room. False when copies in flight hold
    // the rest.
    bool take(uint32_t n, std::vector<uint32_t>& out) {
        while (free_.size() < n) {
            const auto it = std::find_if(lru_.begin(), lru_.end(),
                                         [this](const auto& held) { return entries_[held.second.first].pins == 0u; });
            if (it == lru_.end()) return false;
            const auto [at, window] = it->second;
            if (window) {
                drop_window(at);
                continue;
            }
            free_.push_back(entries_[at].frame);
            forget(at);
            ++stats_.evicted_pages;
        }
        out.assign(free_.end() - std::ptrdiff_t(n), free_.end());
        free_.resize(free_.size() - n);
        return true;
    }

    void push(Dir d, Job j, uint32_t at) {
        j.stored = at;
        j.id     = entries_[at].id;
        ++(d == kSpill ? chats_[j.slot].spills : chats_[j.slot].restores);
        queues_[d].jobs.push_back(std::move(j));
    }

    // Drops a queued spill: nobody finds its page or window again, and its frames come back once no rank writes them.
    void drop(Job& j) {
        j.dead = true;
        --chats_[j.slot].spills;
        ++stats_.dropped_copies;
        Entry& e = entries_[j.stored];
        if (e.id != j.id) return;
        if (j.end == 0u) return forget(j.stored);
        e.window_busy = false;
        --e.pins;
    }

    void settle_spill(Job& j) {
        Entry& e = entries_[j.stored];
        if (!j.dead) --chats_[j.slot].spills;
        if (j.dead || e.id != j.id) return give(j.frames);
        if (j.end == 0u) {
            e.frame = j.frames.front();
            e.ready = true;
            ++stats_.saved_pages;
            return touch(j.stored, false);
        }
        e.window      = std::move(j.frames);
        e.window_busy = false;
        --e.pins;
        touch(j.stored, true);
    }

    void settle_restore(const Job& j) {
        --entries_[j.stored].pins;
        --chats_[j.slot].restores;
    }

    std::vector<Entry>                               entries_;
    std::vector<uint32_t>                            spare_;   // free places in entries_
    std::unordered_multimap<uint64_t, uint32_t>      by_key_;
    std::map<uint64_t, std::pair<uint32_t, bool>>    lru_;     // when last used: the entry, and whether it is its window
    std::vector<uint32_t>                            free_;    // free host frames
    std::vector<Chat>                                chats_;
    Queues                                           queues_{};
    Stats                                            stats_{};
    uint64_t                                         last_id_ = 0u, tick_ = 0u, frame_bytes_ = 0u;
    uint32_t                                         window_frames_ = 0u, ring_ = 0u;
};

} // namespace banz::dsv41::kvhost
