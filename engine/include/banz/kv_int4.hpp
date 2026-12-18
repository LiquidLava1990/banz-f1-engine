#pragma once

#include "banz/contracts.hpp"
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ge {

// Symmetric per-group signed INT4 [-7, +7] quantization with FP32/FP16 group scales.
// Matches our 6.5x KV density advantage (1,111 B/rank/tok on GLM-5.3F TP4) and enforces
// TP8 `lane_or` ownership + Host-RAM preempt-by-swap logical block tables.
struct QuantInt4Block {
    std::vector<uint8_t> packed; // 2 signed nibbles per byte (low nibble = even idx, high = odd)
    std::vector<float>   scales; // 1 scale per group_size elements
};

void quantize_int4_symmetric(const float* src, size_t n, uint32_t group_size, QuantInt4Block& dst);
void dequantize_int4_symmetric(const QuantInt4Block& src, size_t n, uint32_t group_size, float* dst);

// Normalized Fast Walsh-Hadamard Transform (power-of-2 block) with deterministic
// randomized-sign mask + symmetric INT4 quantization to flatten outlier channels.
// (Note: pure FWHT + symmetric INT4 without a separate 1-bit sign residual.)
void fwht_inplace(float* data, size_t pow2_len) noexcept;
void quantize_turboquant_fwht(const float* src, size_t n, uint32_t block_pow2, QuantInt4Block& dst);
void dequantize_turboquant_fwht(const QuantInt4Block& src, size_t n, uint32_t block_pow2, float* dst);

enum class KvTier : uint8_t {
    Unmapped = 0,
    Hbm = 1,
    HostRam = 2,
};

struct KvPageEntry {
    KvTier   tier = KvTier::Unmapped;
    uint32_t phys_id = 0;
    uint64_t last_touch = 0;
    uint32_t pin_count = 0;       // Active in-flight pin refcount (LRU eviction skips while > 0)
    uint8_t  owner_rank_mask = 0; // Bitmask for TP8 `lane_or` ownership validation
};

// Explicit physical-slot movement plan returned by `PagedInt4KvPool::alloc_or_touch`
// so callers can order D2H/H2D PDMA streams safely without slot aliasing races (internal A P1-8).
// When `bounce_required == true` (1-for-1 exchange when both HBM and Host-RAM are full,
// where `victim_new_host == in_old_host` and `victim_old_hbm == in_new_hbm`), callers MUST
// stage D2H(victim -> bounce) -> wait -> H2D(in -> HBM) -> wait -> copy(bounce -> host slot).
struct SwapPlan {
    bool     has_eviction    = false;
    bool     has_swap_in     = false;
    bool     bounce_required = false;
    uint64_t victim_key      = 0ULL;
    uint32_t victim_old_hbm  = 0u;
    uint32_t victim_new_host = 0u;
    uint64_t in_key          = 0ULL;
    uint32_t in_old_host     = 0u;
    uint32_t in_new_hbm      = 0u;
};

// Two-tier {HBM, HostRAM} paged INT4 KV manager with LRU HBM eviction to Host-RAM
// (preempt-by-swap: never discards/recomputes 130K contexts when HBM fills).
class PagedInt4KvPool {
public:
    // Canonical logical block key encoding: upper 32 bits = seq_id, lower 32 bits = block_idx.
    static constexpr uint64_t make_block_key(uint64_t seq_id, uint32_t block_idx) noexcept {
        return (seq_id << 32) | static_cast<uint64_t>(block_idx);
    }
    static constexpr uint64_t key_seq_id(uint64_t key) noexcept { return key >> 32; }
    static constexpr uint32_t key_block_idx(uint64_t key) noexcept {
        return static_cast<uint32_t>(key & 0xFFFFFFFFu);
    }

    PagedInt4KvPool(uint32_t hbm_blocks,
                    uint32_t host_blocks,
                    uint32_t world_size,
                    bool     tp8_lane_or);

    // Allocates an HBM block for logical key `logical_id`; if HBM is full, transparently
    // evicts the oldest unpinned LRU HBM block into Host-RAM (returns evicted logical_id in
    // `out_evicted_to_host` if any). Optionally populates `out_swap_plan` with exact old/new
    // physical slots and `bounce_required` for race-free PDMA ordering.
    // Returns false cleanly if all HBM blocks are pinned or both tiers are exhausted.
    bool alloc_or_touch(uint64_t logical_id,
                        uint32_t rank,
                        uint32_t* out_hbm_block,
                        bool* out_swapped_in,
                        uint64_t* out_evicted_to_host,
                        SwapPlan* out_swap_plan = nullptr);

    // Pins / unpins an HBM-resident logical block so LRU eviction never evicts active in-flight KV.
    bool     pin_block(uint64_t key) noexcept;
    bool     unpin_block(uint64_t key) noexcept;
    uint32_t pin_count(uint64_t key) const noexcept;

    // Releases a single logical block from HBM or Host-RAM back to its tier free list.
    bool free_block(uint64_t key) noexcept;

    // Atomic speculative rollback (internal A P1-8): frees all blocks for `seq_id` with
    // `block_idx >= keep_blocks` across both HBM and Host-RAM tiers. Fails atomically
    // (returns false, frees 0 blocks, records `out_pinned_conflicts`) if ANY block in
    // range has `pin_count > 0`, never silently leaving stale entries valid.
    bool truncate_seq(uint64_t seq_id,
                      uint32_t keep_blocks,
                      uint32_t* out_freed = nullptr,
                      uint32_t* out_pinned_conflicts = nullptr) noexcept;

    // Sequence retirement: frees all blocks belonging to `seq_id` iff none are pinned.
    // Returns number of blocks released (0 on empty sequence or pinned conflict).
    uint32_t free_seq(uint64_t seq_id, uint32_t* out_pinned_conflicts = nullptr) noexcept;

    // Checks TP8 `lane_or` ownership: under TP8, a block is readable by rank `r` iff
    // `tp8_lane_or` merges ownership across the lane group (preventing 47% silent zeroing).
    bool is_owned_for_gather(uint64_t logical_id, uint32_t rank) const noexcept;

    KvTier   tier_of(uint64_t logical_id) const noexcept;
    uint32_t hbm_used() const noexcept { return hbm_cap_ - static_cast<uint32_t>(free_hbm_.size()); }
    uint32_t host_used() const noexcept { return host_cap_ - static_cast<uint32_t>(free_host_.size()); }
    uint64_t swap_out_count() const noexcept { return swap_outs_; }
    uint64_t swap_in_count() const noexcept { return swap_ins_; }

private:
    uint32_t hbm_cap_;
    uint32_t host_cap_;
    uint32_t world_size_;
    bool     tp8_lane_or_;
    uint64_t clock_ = 0;
    uint64_t swap_outs_ = 0;
    uint64_t swap_ins_ = 0;
    std::vector<uint32_t> free_hbm_;
    std::vector<uint32_t> free_host_;
    std::unordered_map<uint64_t, KvPageEntry> pages_;
};

} // namespace ge
