// SPDX-License-Identifier: Apache-2.0
#pragma once
// Shared-Prefix Swarm KV Batching & Cascade Prefix Attention planner for DeepSeek V4.1.
//
// Provides:
//   1. `SwarmPrefixTable` (`BANZ_DSV41_SWARM_PREFIX_SHARE=1`):
//      Thread-safe reference-counted zero-copy physical KV block sharing across concurrent
//      active slots (`refcount > 1` on identical full prefix blocks; automatic copy-on-write
//      on partial tail blocks when a slot diverges).
//   2. `detect_shared_prefix_groups(...)`:
//      Exact physical-block trie + DP detector identifying maximal disjoint shared-prefix
//      slot groups (`>= BANZ_DSV41_CASCADE_MIN_SLOTS`, `shared_tokens >= BANZ_DSV41_CASCADE_MIN_TOKENS`)
//      across homogeneous or mixed concurrent agent batches.
//   3. `cascade_lse_merge_ref(...)`:
//      Exact FP32-accumulator / BF16-output log-sum-exp merge reference matching
//      `kernels/src/cascade_prefix_attn_bf16.c` Modes 4 & 5.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::dsv41 {

inline bool swarm_prefix_share_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_SWARM_PREFIX_SHARE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline bool cascade_prefix_attn_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_CASCADE_PREFIX_ATTN");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline uint32_t cascade_min_slots() noexcept {
    static const uint32_t n = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_CASCADE_MIN_SLOTS"); v != nullptr && v[0] != '\0') {
            char* endp = nullptr;
            const unsigned long parsed = std::strtoul(v, &endp, 10);
            if (endp != v && *endp == '\0' && parsed >= 2ul && parsed <= 256ul) {
                return static_cast<uint32_t>(parsed);
            }
        }
        return 4u;
    }();
    return n;
}

inline uint32_t cascade_min_tokens() noexcept {
    static const uint32_t tok = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_CASCADE_MIN_TOKENS"); v != nullptr && v[0] != '\0') {
            char* endp = nullptr;
            const unsigned long parsed = std::strtoul(v, &endp, 10);
            if (endp != v && *endp == '\0' && parsed >= 64ul && parsed <= 65536ul) {
                return static_cast<uint32_t>(parsed);
            }
        }
        return 128u;
    }();
    return tok;
}

// ---------------------------------------------------------------------------
// 1. Thread-Safe Reference-Counted Zero-Copy Shared-Prefix KV Block Manager
// ---------------------------------------------------------------------------

struct SwarmAttachResult {
    bool                 ok                     = false;
    uint32_t             shared_blocks          = 0u;
    uint32_t             shared_tokens          = 0u;
    uint32_t             newly_allocated_blocks = 0u;
    std::vector<int32_t> block_table;
};

struct SwarmForkResult {
    bool                 ok            = false;
    uint32_t             shared_blocks = 0u;
    uint32_t             shared_tokens = 0u;
    std::vector<int32_t> block_table;
};

struct SwarmCowSplitResult {
    bool     ok            = false;
    bool     performed_cow = false;
    int32_t  old_block     = -1;
    int32_t  new_block     = -1;
    uint32_t copy_tokens   = 0u;
};

struct SwarmPrefixStats {
    uint32_t total_blocks     = 0u;
    uint32_t allocated_blocks = 0u;
    uint32_t free_blocks      = 0u;
    uint32_t shared_blocks    = 0u; // Physical blocks with refcount > 1
    uint64_t total_refcounts  = 0ULL;
    uint64_t zero_copy_hits   = 0ULL;
    uint64_t cow_splits       = 0ULL;
    uint32_t active_slots     = 0u;
};

class SwarmPrefixTable {
public:
    SwarmPrefixTable(uint32_t num_blocks, uint32_t block_tokens)
        : num_blocks_(num_blocks), block_tokens_(block_tokens) {
        blocks_.resize(num_blocks_);
        free_list_.reserve(num_blocks_);
        for (uint32_t i = num_blocks_; i > 0u; --i) {
            free_list_.push_back(static_cast<int32_t>(i - 1u));
        }
    }

    uint32_t num_blocks() const noexcept { return num_blocks_; }
    uint32_t block_tokens() const noexcept { return block_tokens_; }

    // Attaches `slot_id` to `tokens[0..num_tokens)`, sharing all matching full prefix blocks
    // zero-copy (`refcount > 1`) and allocating private blocks only for unshared blocks and
    // any partial tail block. Safe to call when re-attaching an existing slot (releases prior
    // references first).
    SwarmAttachResult attach_slot(int32_t slot_id, const int32_t* tokens, size_t num_tokens) {
        SwarmAttachResult res{};
        if (slot_id < 0 || block_tokens_ == 0u || (num_tokens > 0u && tokens == nullptr)) {
            return res;
        }
        const std::lock_guard<std::mutex> lk(mu_);
        release_slot_locked(slot_id);

        const uint32_t full_blocks = static_cast<uint32_t>(num_tokens / block_tokens_);
        const uint32_t tail_len    = static_cast<uint32_t>(num_tokens % block_tokens_);

        SlotState st{};
        st.blocks.reserve(full_blocks + (tail_len > 0u ? 1u : 0u));
        st.num_tokens = static_cast<uint32_t>(num_tokens);

        int32_t parent_blk = -1;
        bool    prefix_live = true;
        uint32_t newly_alloc = 0u;

        auto rollback_partial = [&]() {
            for (int32_t pb : st.blocks) {
                dec_ref_locked(pb);
            }
            st.blocks.clear();
        };

        for (uint32_t b = 0u; b < full_blocks; ++b) {
            const int32_t* blk_toks = tokens + size_t(b) * block_tokens_;
            int32_t phys = -1;
            if (prefix_live) {
                phys = find_full_block_locked(parent_blk, blk_toks);
                if (phys >= 0) {
                    ++blocks_[static_cast<size_t>(phys)].refcount;
                    ++zero_copy_hits_;
                    ++res.shared_blocks;
                    res.shared_tokens += block_tokens_;
                } else {
                    prefix_live = false;
                }
            }
            if (phys < 0) {
                phys = alloc_block_locked();
                if (phys < 0) {
                    rollback_partial();
                    return res;
                }
                ++newly_alloc;
                publish_full_block_locked(phys, parent_blk, blk_toks);
            }
            st.blocks.push_back(phys);
            parent_blk = phys;
        }

        if (tail_len > 0u) {
            const int32_t tail_phys = alloc_block_locked();
            if (tail_phys < 0) {
                rollback_partial();
                return res;
            }
            ++newly_alloc;
            auto& binfo         = blocks_[static_cast<size_t>(tail_phys)];
            binfo.parent_block  = parent_blk;
            binfo.immutable_full = false;
            st.blocks.push_back(tail_phys);
            st.tail_tokens.assign(tokens + size_t(full_blocks) * block_tokens_,
                                  tokens + num_tokens);
        }

        res.ok                     = true;
        res.newly_allocated_blocks = newly_alloc;
        res.block_table            = st.blocks;
        slots_.emplace(slot_id, std::move(st));
        return res;
    }

    SwarmAttachResult attach_slot(int32_t slot_id, const std::vector<int32_t>& tokens) {
        return attach_slot(slot_id, tokens.data(), tokens.size());
    }

    // Zero-copy forks `prefix_tokens` from `src_slot` into `dst_slot`, sharing EVERY physical
    // block covering `[0, prefix_tokens)` (including a partial tail block if `prefix_tokens` is
    // not block-aligned). Subsequent writes on either slot trigger automatic CoW on the shared
    // partial tail block via `ensure_writable_tail` / `append_token`.
    SwarmForkResult fork_slot_prefix(int32_t dst_slot, int32_t src_slot, uint32_t prefix_tokens) {
        SwarmForkResult res{};
        if (dst_slot < 0 || src_slot < 0 || dst_slot == src_slot || block_tokens_ == 0u) {
            return res;
        }
        const std::lock_guard<std::mutex> lk(mu_);
        auto sit = slots_.find(src_slot);
        if (sit == slots_.end() || prefix_tokens > sit->second.num_tokens) {
            return res;
        }
        release_slot_locked(dst_slot);

        const uint32_t need_blocks = (prefix_tokens + block_tokens_ - 1u) / block_tokens_;
        if (need_blocks > sit->second.blocks.size()) {
            return res;
        }

        SlotState dst{};
        dst.blocks.reserve(need_blocks);
        dst.num_tokens = prefix_tokens;
        for (uint32_t b = 0u; b < need_blocks; ++b) {
            const int32_t pb = sit->second.blocks[b];
            ++blocks_[static_cast<size_t>(pb)].refcount;
            ++zero_copy_hits_;
            dst.blocks.push_back(pb);
        }
        const uint32_t tail_len = prefix_tokens % block_tokens_;
        if (tail_len > 0u) {
            const uint32_t tail_lb = prefix_tokens / block_tokens_;
            if (tail_lb + 1u == sit->second.blocks.size() && sit->second.tail_tokens.size() >= tail_len) {
                dst.tail_tokens.assign(sit->second.tail_tokens.begin(),
                                       sit->second.tail_tokens.begin() + static_cast<std::ptrdiff_t>(tail_len));
            } else if (tail_lb < sit->second.blocks.size()) {
                const auto& binfo = blocks_[static_cast<size_t>(sit->second.blocks[tail_lb])];
                if (binfo.tokens.size() >= tail_len) {
                    dst.tail_tokens.assign(binfo.tokens.begin(),
                                           binfo.tokens.begin() + static_cast<std::ptrdiff_t>(tail_len));
                }
            }
        }

        res.ok            = true;
        res.shared_blocks = need_blocks;
        res.shared_tokens = prefix_tokens;
        res.block_table   = dst.blocks;
        slots_.emplace(dst_slot, std::move(dst));
        return res;
    }

    // Ensures `slot_id` has an exclusively owned (`refcount == 1`) physical block at `token_pos`.
    // If the target block is currently shared (`refcount > 1`), performs Copy-on-Write (allocates
    // a new private block, decrements old refcount, and reports `copy_tokens = token_pos % block_tokens`
    // so the caller copies the live prefix slice of that tail block before writing `token_pos`).
    SwarmCowSplitResult ensure_writable_tail(int32_t slot_id, uint32_t token_pos) {
        const std::lock_guard<std::mutex> lk(mu_);
        return ensure_writable_tail_locked(slot_id, token_pos);
    }

    // Appends one generated/prompt token to `slot_id`: performs automatic CoW if the tail block is
    // shared, allocates a fresh block on block boundaries, and automatically publishes newly completed
    // full blocks into the shared prefix index for zero-copy reuse by future concurrent slots.
    SwarmCowSplitResult append_token(int32_t slot_id, int32_t token_id) {
        const std::lock_guard<std::mutex> lk(mu_);
        auto it = slots_.find(slot_id);
        if (it == slots_.end() || block_tokens_ == 0u) {
            return SwarmCowSplitResult{};
        }
        const uint32_t pos = it->second.num_tokens;
        SwarmCowSplitResult cow = ensure_writable_tail_locked(slot_id, pos);
        if (!cow.ok) {
            return cow;
        }
        auto& st = slots_.at(slot_id);
        st.tail_tokens.push_back(token_id);
        ++st.num_tokens;

        if (st.tail_tokens.size() == block_tokens_) {
            const uint32_t lb         = static_cast<uint32_t>(st.blocks.size()) - 1u;
            const int32_t  cur_phys   = st.blocks[lb];
            const int32_t  parent_blk = (lb > 0u) ? st.blocks[lb - 1u] : -1;
            const int32_t  existing   = find_full_block_locked(parent_blk, st.tail_tokens.data());
            if (existing >= 0 && existing != cur_phys) {
                // Another slot already published this identical full block -> deduplicate!
                ++blocks_[static_cast<size_t>(existing)].refcount;
                ++zero_copy_hits_;
                st.blocks[lb] = existing;
                dec_ref_locked(cur_phys);
            } else if (!blocks_[static_cast<size_t>(cur_phys)].immutable_full) {
                publish_full_block_locked(cur_phys, parent_blk, st.tail_tokens.data());
            }
            st.tail_tokens.clear();
        }
        return cow;
    }

    // Releases all block references owned by `slot_id`; frees blocks whose refcount reaches 0.
    void release_slot(int32_t slot_id) {
        const std::lock_guard<std::mutex> lk(mu_);
        release_slot_locked(slot_id);
    }

    std::vector<int32_t> slot_block_table(int32_t slot_id) const {
        const std::lock_guard<std::mutex> lk(mu_);
        auto it = slots_.find(slot_id);
        return (it != slots_.end()) ? it->second.blocks : std::vector<int32_t>{};
    }

    uint32_t slot_num_tokens(int32_t slot_id) const {
        const std::lock_guard<std::mutex> lk(mu_);
        auto it = slots_.find(slot_id);
        return (it != slots_.end()) ? it->second.num_tokens : 0u;
    }

    uint32_t block_refcount(int32_t phys_blk) const {
        const std::lock_guard<std::mutex> lk(mu_);
        if (phys_blk < 0 || static_cast<uint32_t>(phys_blk) >= num_blocks_) return 0u;
        return blocks_[static_cast<size_t>(phys_blk)].refcount;
    }

    SwarmPrefixStats stats() const {
        const std::lock_guard<std::mutex> lk(mu_);
        SwarmPrefixStats s{};
        s.total_blocks   = num_blocks_;
        s.free_blocks    = static_cast<uint32_t>(free_list_.size());
        s.allocated_blocks = num_blocks_ - s.free_blocks;
        s.zero_copy_hits = zero_copy_hits_;
        s.cow_splits     = cow_splits_;
        s.active_slots   = static_cast<uint32_t>(slots_.size());
        for (const auto& b : blocks_) {
            if (b.refcount > 0u) {
                s.total_refcounts += b.refcount;
                if (b.refcount > 1u) {
                    ++s.shared_blocks;
                }
            }
        }
        return s;
    }

private:
    struct BlockInfo {
        uint32_t             refcount       = 0u;
        int32_t              parent_block   = -1;
        bool                 immutable_full = false;
        uint64_t             key_hash       = 0ULL;
        std::vector<int32_t> tokens;
    };

    struct SlotState {
        std::vector<int32_t> blocks;
        uint32_t             num_tokens = 0u;
        std::vector<int32_t> tail_tokens;
    };

    static uint64_t hash_block_key(int32_t parent_blk, const int32_t* toks, uint32_t len) noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix_u32 = [&](uint32_t v) noexcept {
            h ^= static_cast<uint64_t>(v);
            h *= 1099511628211ULL;
        };
        mix_u32(static_cast<uint32_t>(parent_blk));
        for (uint32_t i = 0u; i < len; ++i) {
            mix_u32(static_cast<uint32_t>(toks[i]));
        }
        return h;
    }

    int32_t alloc_block_locked() {
        if (free_list_.empty()) return -1;
        const int32_t phys = free_list_.back();
        free_list_.pop_back();
        auto& b = blocks_[static_cast<size_t>(phys)];
        b.refcount       = 1u;
        b.parent_block   = -1;
        b.immutable_full = false;
        b.key_hash       = 0ULL;
        b.tokens.clear();
        return phys;
    }

    int32_t find_full_block_locked(int32_t parent_blk, const int32_t* toks) const {
        const uint64_t h = hash_block_key(parent_blk, toks, block_tokens_);
        auto it = hash_buckets_.find(h);
        if (it == hash_buckets_.end()) return -1;
        for (int32_t phys : it->second) {
            const auto& b = blocks_[static_cast<size_t>(phys)];
            if (b.refcount > 0u && b.immutable_full && b.parent_block == parent_blk &&
                b.tokens.size() == block_tokens_ &&
                std::memcmp(b.tokens.data(), toks, size_t(block_tokens_) * sizeof(int32_t)) == 0) {
                return phys;
            }
        }
        return -1;
    }

    void publish_full_block_locked(int32_t phys, int32_t parent_blk, const int32_t* toks) {
        auto& b = blocks_[static_cast<size_t>(phys)];
        b.parent_block   = parent_blk;
        b.immutable_full = true;
        b.tokens.assign(toks, toks + block_tokens_);
        b.key_hash = hash_block_key(parent_blk, toks, block_tokens_);
        hash_buckets_[b.key_hash].push_back(phys);
    }

    void unpublish_block_locked(int32_t phys) {
        auto& b = blocks_[static_cast<size_t>(phys)];
        if (!b.immutable_full) return;
        auto it = hash_buckets_.find(b.key_hash);
        if (it != hash_buckets_.end()) {
            auto& vec = it->second;
            vec.erase(std::remove(vec.begin(), vec.end(), phys), vec.end());
            if (vec.empty()) hash_buckets_.erase(it);
        }
        b.immutable_full = false;
        b.tokens.clear();
        b.key_hash = 0ULL;
    }

    void dec_ref_locked(int32_t phys) {
        if (phys < 0 || static_cast<uint32_t>(phys) >= num_blocks_) return;
        auto& b = blocks_[static_cast<size_t>(phys)];
        if (b.refcount == 0u) return;
        if (--b.refcount == 0u) {
            unpublish_block_locked(phys);
            b.parent_block = -1;
            free_list_.push_back(phys);
        }
    }

    void release_slot_locked(int32_t slot_id) {
        auto it = slots_.find(slot_id);
        if (it == slots_.end()) return;
        for (int32_t pb : it->second.blocks) {
            dec_ref_locked(pb);
        }
        slots_.erase(it);
    }

    SwarmCowSplitResult ensure_writable_tail_locked(int32_t slot_id, uint32_t token_pos) {
        SwarmCowSplitResult res{};
        auto it = slots_.find(slot_id);
        if (it == slots_.end() || block_tokens_ == 0u) return res;
        auto& st = it->second;

        const uint32_t lb     = token_pos / block_tokens_;
        const uint32_t offset = token_pos % block_tokens_;

        if (lb == st.blocks.size()) {
            if (offset != 0u) return res;
            const int32_t nb = alloc_block_locked();
            if (nb < 0) return res;
            blocks_[static_cast<size_t>(nb)].parent_block = st.blocks.empty() ? -1 : st.blocks.back();
            st.blocks.push_back(nb);
            res.ok        = true;
            res.old_block = nb;
            res.new_block = nb;
            return res;
        }
        if (lb > st.blocks.size()) return res;

        const int32_t old_blk = st.blocks[lb];
        if (blocks_[static_cast<size_t>(old_blk)].refcount <= 1u) {
            // Exclusively owned: if it was published full (e.g. overwriting inside tail), unpublish first.
            if (blocks_[static_cast<size_t>(old_blk)].immutable_full) {
                unpublish_block_locked(old_blk);
            }
            res.ok            = true;
            res.performed_cow = false;
            res.old_block     = old_blk;
            res.new_block     = old_blk;
            res.copy_tokens   = 0u;
            return res;
        }

        // Shared block (`refcount > 1`): perform automatic Copy-on-Write!
        const int32_t new_blk = alloc_block_locked();
        if (new_blk < 0) return res;
        blocks_[static_cast<size_t>(new_blk)].parent_block = (lb > 0u) ? st.blocks[lb - 1u] : -1;
        st.blocks[lb] = new_blk;
        dec_ref_locked(old_blk);
        ++cow_splits_;

        res.ok            = true;
        res.performed_cow = true;
        res.old_block     = old_blk;
        res.new_block     = new_blk;
        res.copy_tokens   = offset;
        return res;
    }

    mutable std::mutex                             mu_;
    uint32_t                                       num_blocks_     = 0u;
    uint32_t                                       block_tokens_   = 0u;
    std::vector<BlockInfo>                         blocks_;
    std::vector<int32_t>                           free_list_;
    std::unordered_map<uint64_t, std::vector<int32_t>> hash_buckets_;
    std::unordered_map<int32_t, SlotState>         slots_;
    uint64_t                                       zero_copy_hits_ = 0ULL;
    uint64_t                                       cow_splits_     = 0ULL;
};

// ---------------------------------------------------------------------------
// 2. Shared-Prefix Group Detector (Exact Physical-Block Trie + Savings DP)
// ---------------------------------------------------------------------------

struct SlotPrefixView {
    int32_t        slot_id   = -1;
    const int32_t* bt_row    = nullptr;
    uint32_t       bt_blocks = 0u; // Number of valid physical prefix blocks available in bt_row
};

struct CascadePrefixGroup {
    uint32_t             shared_blocks   = 0u;
    uint32_t             shared_tokens   = 0u;
    uint64_t             saved_kv_tokens = 0ULL; // (slot_ids.size() - 1) * shared_tokens
    std::vector<int32_t> phys_blocks;            // [0 .. shared_blocks - 1]
    std::vector<int32_t> slot_ids;               // Unique active slots in this group
    std::vector<uint32_t> row_indices;           // Query row indices belonging to this group
};

struct CascadeBatchPlan {
    std::vector<CascadePrefixGroup> groups;
    std::vector<int32_t>            row_to_group; // -1 if ungrouped, else index into `groups`
    uint64_t                        total_saved_kv_tokens = 0ULL;

    bool has_cascade() const noexcept { return !groups.empty(); }
};

inline CascadeBatchPlan detect_shared_prefix_groups(const std::vector<SlotPrefixView>& slots,
                                                    uint32_t block_tokens,
                                                    uint32_t min_slots = 4u,
                                                    uint32_t min_tokens = 128u,
                                                    const int32_t* row_slots = nullptr,
                                                    uint32_t num_rows = 0u) {
    CascadeBatchPlan plan{};
    if (num_rows > 0u) {
        plan.row_to_group.assign(num_rows, -1);
    }
    if (block_tokens == 0u || min_slots < 2u || slots.size() < min_slots) {
        return plan;
    }
    const uint32_t min_blocks = std::max<uint32_t>(1u, (min_tokens + block_tokens - 1u) / block_tokens);

    struct TrieNode {
        int32_t                            parent   = -1;
        int32_t                            phys_blk = -1;
        uint32_t                           depth    = 0u;
        std::vector<std::pair<int32_t, uint32_t>> children; // (phys_blk, child_node_idx)
        std::vector<int32_t>               slots_here;      // All slots passing through this node
    };

    std::vector<TrieNode> trie;
    trie.reserve(256u);
    trie.push_back(TrieNode{-1, -1, 0u, {}, {}});

    // Deduplicate slots by slot_id (keep shortest valid prefix if duplicate ever supplied).
    std::unordered_map<int32_t, size_t> seen_slot;
    seen_slot.reserve(slots.size() * 2u);
    std::vector<SlotPrefixView> uniq_slots;
    uniq_slots.reserve(slots.size());
    for (const auto& sv : slots) {
        if (sv.slot_id < 0 || sv.bt_row == nullptr || sv.bt_blocks < min_blocks) continue;
        if (seen_slot.emplace(sv.slot_id, uniq_slots.size()).second) {
            uniq_slots.push_back(sv);
        }
    }
    if (uniq_slots.size() < min_slots) {
        return plan;
    }

    for (const auto& sv : uniq_slots) {
        uint32_t cur = 0u;
        trie[0].slots_here.push_back(sv.slot_id);
        for (uint32_t b = 0u; b < sv.bt_blocks; ++b) {
            const int32_t pb = sv.bt_row[b];
            if (pb < 0) break;
            uint32_t nxt = 0u;
            bool found   = false;
            for (const auto& ch : trie[cur].children) {
                if (ch.first == pb) {
                    nxt   = ch.second;
                    found = true;
                    break;
                }
            }
            if (!found) {
                nxt = static_cast<uint32_t>(trie.size());
                trie[cur].children.emplace_back(pb, nxt);
                trie.push_back(TrieNode{static_cast<int32_t>(cur), pb, b + 1u, {}, {}});
            }
            cur = nxt;
            trie[cur].slots_here.push_back(sv.slot_id);
        }
    }

    // Bottom-up DP on trie nodes (reverse creation order is strictly post-order!).
    struct DpNodeResult {
        uint64_t                            saved_tokens = 0ULL;
        std::vector<std::pair<uint32_t, std::vector<int32_t>>> chosen; // (node_idx, slot_ids)
    };
    std::vector<DpNodeResult> dp(trie.size());

    for (size_t idx = trie.size(); idx > 0u; --idx) {
        const uint32_t u     = static_cast<uint32_t>(idx - 1u);
        const auto&    node  = trie[u];
        if (node.slots_here.size() < min_slots) continue;

        // Fast O(1) path on non-branching prefix chains: all slots at `u` also pass through `only_ch`.
        if (node.children.size() == 1u) {
            const uint32_t ch_idx = node.children[0].second;
            if (trie[ch_idx].slots_here.size() == node.slots_here.size()) {
                if (dp[ch_idx].saved_tokens > 0ULL) {
                    dp[u] = std::move(dp[ch_idx]);
                    continue;
                }
                if (node.depth >= min_blocks) {
                    dp[u].saved_tokens =
                        uint64_t(node.slots_here.size() - 1u) * uint64_t(node.depth) * uint64_t(block_tokens);
                    dp[u].chosen.emplace_back(u, node.slots_here);
                }
                continue;
            }
        }

        // Option 1: Take best disjoint groups from children + optionally form a residual group at `u`.
        uint64_t child_saved = 0ULL;
        std::vector<std::pair<uint32_t, std::vector<int32_t>>> child_chosen;
        size_t covered_cnt = 0u;
        for (const auto& ch : node.children) {
            auto& cd = dp[ch.second];
            if (cd.saved_tokens > 0ULL) {
                child_saved += cd.saved_tokens;
                for (auto& g : cd.chosen) {
                    covered_cnt += g.second.size();
                    child_chosen.push_back(std::move(g));
                }
            }
        }
        if (node.depth >= min_blocks && (node.slots_here.size() - covered_cnt) >= min_slots) {
            std::unordered_map<int32_t, uint8_t> covered;
            covered.reserve(covered_cnt * 2u + 1u);
            for (const auto& g : child_chosen) {
                for (int32_t sid : g.second) covered[sid] = 1u;
            }
            std::vector<int32_t> residual;
            residual.reserve(node.slots_here.size() - covered_cnt);
            for (int32_t sid : node.slots_here) {
                if (covered.find(sid) == covered.end()) residual.push_back(sid);
            }
            if (residual.size() >= min_slots) {
                const uint64_t res_saved =
                    uint64_t(residual.size() - 1u) * uint64_t(node.depth) * uint64_t(block_tokens);
                child_saved += res_saved;
                child_chosen.emplace_back(u, std::move(residual));
            }
        }

        // Option 2: Merge all slots passing through `u` into one single group at depth `node.depth`.
        uint64_t self_saved = 0ULL;
        if (node.depth >= min_blocks && node.slots_here.size() >= min_slots) {
            self_saved =
                uint64_t(node.slots_here.size() - 1u) * uint64_t(node.depth) * uint64_t(block_tokens);
        }

        if (self_saved > child_saved) {
            dp[u].saved_tokens = self_saved;
            dp[u].chosen.clear();
            dp[u].chosen.emplace_back(u, node.slots_here);
        } else {
            dp[u].saved_tokens = child_saved;
            dp[u].chosen       = std::move(child_chosen);
        }
    }

    const auto& root_dp = dp[0];
    if (root_dp.chosen.empty()) {
        return plan;
    }

    plan.groups.reserve(root_dp.chosen.size());
    for (const auto& item : root_dp.chosen) {
        const uint32_t node_idx = item.first;
        CascadePrefixGroup grp{};
        grp.shared_blocks   = trie[node_idx].depth;
        grp.shared_tokens   = grp.shared_blocks * block_tokens;
        grp.slot_ids        = item.second;
        std::sort(grp.slot_ids.begin(), grp.slot_ids.end());
        grp.saved_kv_tokens =
            uint64_t(grp.slot_ids.size() - 1u) * uint64_t(grp.shared_tokens);
        grp.phys_blocks.resize(grp.shared_blocks);
        int32_t walk = static_cast<int32_t>(node_idx);
        for (uint32_t d = grp.shared_blocks; d > 0u; --d) {
            grp.phys_blocks[d - 1u] = trie[static_cast<size_t>(walk)].phys_blk;
            walk                    = trie[static_cast<size_t>(walk)].parent;
        }
        plan.total_saved_kv_tokens += grp.saved_kv_tokens;
        plan.groups.push_back(std::move(grp));
    }

    // Sort groups deterministically by highest KV token savings first (tie-break by shared_tokens, first slot).
    std::sort(plan.groups.begin(), plan.groups.end(),
              [](const CascadePrefixGroup& a, const CascadePrefixGroup& b) {
                  if (a.saved_kv_tokens != b.saved_kv_tokens) return a.saved_kv_tokens > b.saved_kv_tokens;
                  if (a.shared_tokens != b.shared_tokens) return a.shared_tokens > b.shared_tokens;
                  return a.slot_ids.front() < b.slot_ids.front();
              });

    if (row_slots != nullptr && num_rows > 0u) {
        std::unordered_map<int32_t, int32_t> slot_to_grp;
        for (size_t gi = 0u; gi < plan.groups.size(); ++gi) {
            for (int32_t sid : plan.groups[gi].slot_ids) {
                slot_to_grp[sid] = static_cast<int32_t>(gi);
            }
        }
        for (uint32_t q = 0u; q < num_rows; ++q) {
            auto it = slot_to_grp.find(row_slots[q]);
            if (it != slot_to_grp.end()) {
                plan.row_to_group[q] = it->second;
                plan.groups[static_cast<size_t>(it->second)].row_indices.push_back(q);
            }
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------
// 3. Exact FP32/BF16 LSE Cascade Merge Reference (matches TPC kernel Mode 4/5)
// ---------------------------------------------------------------------------

inline uint16_t float_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x00007FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

inline float bf16_to_float(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Merges precomputed normalized prefix `(o_prefix, lse_prefix)` and suffix `(o_suffix, lse_suffix)`
// in FP32 accumulators (`O = w_p * O_p + w_s * O_s`) with optional `attn_sink` (natural-log space),
// writing BF16 `out_bf16` (and optional FP32 `out_f32` / `out_lse`).
inline void cascade_lse_merge_ref(const float* o_prefix,
                                  float lse_prefix,
                                  const float* o_suffix,
                                  float lse_suffix,
                                  uint32_t dim,
                                  uint16_t* out_bf16,
                                  float* out_f32 = nullptr,
                                  float* out_lse = nullptr,
                                  bool use_sink = false,
                                  float attn_sink = 0.0f,
                                  float lse_scale = 1.0f) noexcept {
    constexpr float kNegInf   = -1.0e30f;
    constexpr float kValidThr = -1.0e20f;
    const float sc            = (lse_scale > 0.0f) ? lse_scale : 1.0f;

    const bool vp  = (lse_prefix > kValidThr);
    const bool vs  = (lse_suffix > kValidThr);
    const bool any = vp || vs;

    const float lp_e = lse_prefix * sc;
    const float ls_e = lse_suffix * sc;

    float mx = vp ? lp_e : kNegInf;
    if (vs) mx = std::max(mx, ls_e);
    if (use_sink && any) mx = std::max(mx, attn_sink);

    const float ep    = vp ? std::exp(lp_e - mx) : 0.0f;
    const float es    = vs ? std::exp(ls_e - mx) : 0.0f;
    const float ek    = (use_sink && any) ? std::exp(attn_sink - mx) : 0.0f;
    const float denom = ep + es + ek;
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    const float wp    = ep * inv_d;
    const float ws    = es * inv_d;

    for (uint32_t d = 0u; d < dim; ++d) {
        const float op = (o_prefix != nullptr) ? o_prefix[d] : 0.0f;
        const float os = (o_suffix != nullptr) ? o_suffix[d] : 0.0f;
        const float v  = wp * op + ws * os;
        if (out_f32 != nullptr) out_f32[d] = v;
        if (out_bf16 != nullptr) out_bf16[d] = float_to_bf16_rne(v);
    }
    if (out_lse != nullptr) {
        *out_lse = (denom > 0.0f) ? ((mx + std::log(denom)) / sc) : kNegInf;
    }
}

} // namespace banz::dsv41
