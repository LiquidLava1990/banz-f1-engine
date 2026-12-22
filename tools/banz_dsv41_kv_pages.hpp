// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek V4.1 chat slots over one shared pool of 128 token KV pages (BANZ_UNIFIED_KV_POOL=1). The card layout does
// not move: each slot slice keeps its window rings, and the compressed rows and index keys of all slices are the pool.
// Page p is block p % slice_pages of slice p / slice_pages in each of the 8 pools (4 kv sources, 4 index key pools),
// so one page id holds a chat's 128 tokens everywhere. The kernels read and write those rows through block tables
// already, so only the tables' values change. One object serves every rank: the loop thread writes it between orders
// and the ranks read it inside one (the fan-out gate orders the two).
#include "banz_unified_kv_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace banz::dsv41 {

class KvPages {
public:
    static constexpr uint32_t kPageTokens = 128u;              // ge::kDsv41KvBlockTokens
    static constexpr uint64_t kPageBytes  = 400ull * 1024ull;  // 128 tokens x 3,200 B over the 8 pools

    // `slots` chats of up to `positions` tokens each over at least `pool_tokens` tokens, whole pages a slice. Refuses
    // a pool that one full chat does not fit in: that chat would wait forever.
    bool init(uint32_t slots, uint32_t positions, uint64_t pool_tokens, std::string* err) {
        const uint64_t slice_row = uint64_t(slots) * kPageTokens;
        const uint64_t slice     = slice_row > 0u ? (pool_tokens + slice_row - 1u) / slice_row : 0u;
        if (positions == 0u || pool_tokens < positions || slice * slots > banz::kvpool::kMaxSupportedFrames) {
            if (err != nullptr) {
                *err = "KV pages: a pool of " + std::to_string(pool_tokens) + " tokens for " + std::to_string(slots) +
                       " slots of " + std::to_string(positions) + " (it must hold one full chat)";
            }
            return false;
        }
        slice_pages_ = static_cast<uint32_t>(slice);
        slot_pages_  = pages(positions);
        maps_.assign(slots, {});
        epochs_.assign(slots, 0u);
        banz::kvpool::UnifiedKvPoolConfig c{};
        c.total_frames       = slice_pages_ * slots;
        c.page_tokens        = kPageTokens;
        c.page_bytes         = kPageBytes;
        c.max_slots          = slots;
        c.max_pages_per_slot = slot_pages_;
        return pool_.init(c, err);
    }

    static constexpr uint32_t pages(uint32_t tokens) noexcept {
        return banz::kvpool::pages_for_tokens(tokens, kPageTokens);
    }
    uint32_t slice_pages() const noexcept { return slice_pages_; }  // pool blocks a slot slice adds to each pool
    uint32_t slot_pages() const noexcept { return slot_pages_; }    // table entries a launch row
    uint32_t free_pages() const { return pool_.stats().free_frames; }

    // Slot `slot`'s pages in token order, and a count that moves whenever they do (tables written at another count are
    // stale).
    std::span<const int32_t> map(uint32_t slot) const noexcept {
        return slot < maps_.size() ? std::span<const int32_t>(maps_[slot]) : std::span<const int32_t>{};
    }
    uint32_t epoch(uint32_t slot) const noexcept { return slot < epochs_.size() ? epochs_[slot] : 0u; }

    // True when `slot` may write position `position`. Every fed row must pass: the index scorer reads a table entry
    // below a row's reach without testing it for -1 (banz_dsv41_idx_score_bf16.c idx_tile_groups).
    bool holds(uint32_t slot, int32_t position) const noexcept {
        return position >= 0 && static_cast<uint32_t>(position) / kPageTokens < map(slot).size();
    }

    // Pages missing before a chat of `tokens` tokens fits, whatever slot it takes.
    uint32_t short_of(uint32_t tokens) const {
        const uint32_t need = pages(tokens), free = free_pages();
        return need > free ? need - free : 0u;
    }

    // Slot `slot` keeps the pages of its first `keep` tokens, gives back the rest and holds `tokens` tokens.
    bool reserve(uint32_t slot, uint32_t keep, uint32_t tokens, std::string& err) {
        const uint32_t held = pool_.slot_tokens(slot);
        const auto     cut  = pool_.rollback_slot(slot, std::min({keep, held, tokens}));
        banz::kvpool::AllocateResult got{};
        if (cut.ok) got = pool_.ensure_slot_tokens(slot, tokens);
        refresh(slot);
        if (cut.ok && got.ok) return true;
        err = "KV pages of slot " + std::to_string(slot) + " for " + std::to_string(tokens) + " tokens: " +
              (cut.ok ? got.error : cut.error);
        return false;
    }

    void release(uint32_t slot) {
        (void)pool_.free_slot(slot);
        refresh(slot);
    }

    bool audit(std::string* err) const { return pool_.audit_invariants_full(err); }

private:
    void refresh(uint32_t slot) {
        if (slot >= maps_.size()) return;
        std::vector<int32_t> now(pool_.slot_pages(slot));
        for (uint32_t p = 0u; p < now.size(); ++p) now[p] = pool_.slot_page_frame(slot, p);
        if (now == maps_[slot]) return;
        maps_[slot] = std::move(now);
        ++epochs_[slot];
    }

    banz::kvpool::UnifiedKvPagePool   pool_;
    std::vector<std::vector<int32_t>> maps_;
    std::vector<uint32_t>             epochs_;
    uint32_t                          slice_pages_ = 0u;
    uint32_t                          slot_pages_  = 0u;
};

} // namespace banz::dsv41
