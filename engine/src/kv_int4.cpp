#include "banz/kv_int4.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace ge {

void quantize_int4_symmetric(const float* src, size_t n, uint32_t group_size, QuantInt4Block& dst) {
    if (group_size == 0u) group_size = 32u;
    if (!src || n == 0u) {
        dst.scales.clear();
        dst.packed.clear();
        return;
    }
    const size_t n_groups = (n + group_size - 1u) / group_size;
    dst.scales.assign(n_groups, 0.0f);
    dst.packed.assign((n + 1u) / 2u, 0u);

    for (size_t g = 0; g < n_groups; ++g) {
        const size_t start = g * group_size;
        const size_t end = std::min(start + group_size, n);
        float amax = 0.0f;
        for (size_t i = start; i < end; ++i) {
            amax = std::max(amax, std::fabs(src[i]));
        }
        const float scale = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        dst.scales[g] = scale;
        for (size_t i = start; i < end; ++i) {
            int q = static_cast<int>(std::nearbyint(src[i] * inv));
            q = std::clamp(q, -7, 7);
            const uint8_t nib = static_cast<uint8_t>(q & 0x0F);
            if ((i & 1u) == 0u) {
                dst.packed[i >> 1] = static_cast<uint8_t>((dst.packed[i >> 1] & 0xF0u) | nib);
            } else {
                dst.packed[i >> 1] = static_cast<uint8_t>((dst.packed[i >> 1] & 0x0Fu) | (nib << 4));
            }
        }
    }
}

void dequantize_int4_symmetric(const QuantInt4Block& src, size_t n, uint32_t group_size, float* dst) {
    if (!dst || n == 0u) return;
    if (group_size == 0u) group_size = 32u;
    const size_t req_packed = (n + 1u) / 2u;
    const size_t req_scales = (n + group_size - 1u) / group_size;
    if (src.packed.size() < req_packed || src.scales.size() < req_scales) {
        std::fill(dst, dst + n, 0.0f);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        const uint8_t byte = src.packed[i >> 1];
        const uint8_t raw = ((i & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
        // Sign-extend 4-bit two's complement
        const int8_t signed_q = (raw & 0x08u) ? static_cast<int8_t>(raw | 0xF0u) : static_cast<int8_t>(raw);
        dst[i] = static_cast<float>(signed_q) * src.scales[i / group_size];
    }
}

void fwht_inplace(float* data, size_t pow2_len) noexcept {
    if (!data || pow2_len < 2u || (pow2_len & (pow2_len - 1u)) != 0u) return;
    for (size_t len = 1; len < pow2_len; len <<= 1) {
        for (size_t i = 0; i < pow2_len; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                const float u = data[i + j];
                const float v = data[i + j + len];
                data[i + j]       = u + v;
                data[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(pow2_len));
    for (size_t i = 0; i < pow2_len; ++i) data[i] *= inv_sqrt;
}

void quantize_turboquant_fwht(const float* src, size_t n, uint32_t block_pow2, QuantInt4Block& dst) {
    if (block_pow2 < 2u || (block_pow2 & (block_pow2 - 1u)) != 0u) block_pow2 = 64u;
    std::vector<float> rotated(src, src + n);
    // Apply randomized-sign FWHT per block to flatten outlier channels before INT4 packing
    for (size_t off = 0; off + block_pow2 <= n; off += block_pow2) {
        for (size_t i = 0; i < block_pow2; ++i) {
            if (((i * 2654435761u) >> 31) & 1u) rotated[off + i] = -rotated[off + i];
        }
        fwht_inplace(rotated.data() + off, block_pow2);
    }
    quantize_int4_symmetric(rotated.data(), n, block_pow2, dst);
}

void dequantize_turboquant_fwht(const QuantInt4Block& src, size_t n, uint32_t block_pow2, float* dst) {
    if (block_pow2 < 2u || (block_pow2 & (block_pow2 - 1u)) != 0u) block_pow2 = 64u;
    dequantize_int4_symmetric(src, n, block_pow2, dst);
    // Inverse FWHT (self-inverse orthogonal transform) + un-flip deterministic sign mask
    for (size_t off = 0; off + block_pow2 <= n; off += block_pow2) {
        fwht_inplace(dst + off, block_pow2);
        for (size_t i = 0; i < block_pow2; ++i) {
            if (((i * 2654435761u) >> 31) & 1u) dst[off + i] = -dst[off + i];
        }
    }
}

PagedInt4KvPool::PagedInt4KvPool(uint32_t hbm_blocks,
                                 uint32_t host_blocks,
                                 uint32_t world_size,
                                 bool tp8_lane_or)
    : hbm_cap_(hbm_blocks),
      host_cap_(host_blocks),
      world_size_(world_size),
      tp8_lane_or_(tp8_lane_or) {
    free_hbm_.reserve(hbm_blocks);
    for (uint32_t i = hbm_blocks; i > 0; --i) free_hbm_.push_back(i - 1);
    free_host_.reserve(host_blocks);
    for (uint32_t i = host_blocks; i > 0; --i) free_host_.push_back(i - 1);
}

bool PagedInt4KvPool::alloc_or_touch(uint64_t logical_id,
                                     uint32_t rank,
                                     uint32_t* out_hbm_block,
                                     bool* out_swapped_in,
                                     uint64_t* out_evicted_to_host,
                                     SwapPlan* out_swap_plan) {
    if (out_swapped_in) *out_swapped_in = false;
    if (out_evicted_to_host) *out_evicted_to_host = 0;
    SwapPlan plan{};
    if (out_swap_plan) *out_swap_plan = plan;

    const uint8_t rank_bit = (rank < 8u) ? static_cast<uint8_t>(1u << rank) : 0u;
    const uint8_t eff_mask = (world_size_ >= 8u && tp8_lane_or_) ? static_cast<uint8_t>(0xFFu) : rank_bit;

    auto it = pages_.find(logical_id);
    if (it != pages_.end() && it->second.tier == KvTier::Hbm) {
        it->second.last_touch = ++clock_;
        it->second.owner_rank_mask |= eff_mask;
        if (out_hbm_block) *out_hbm_block = it->second.phys_id;
        return true;
    }

    const bool is_host_swap_in = (it != pages_.end() && it->second.tier == KvTier::HostRam);

    // Need a free HBM block; if full, preempt-by-swap the LRU HBM block into Host-RAM.
    if (free_hbm_.empty()) {
        if (!is_host_swap_in && free_host_.empty()) {
            return false; // Both HBM and Host-RAM tiers full for net-new allocation
        }
        uint64_t victim_key = 0;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        bool found_victim = false;
        for (const auto& kv : pages_) {
            if (kv.second.tier == KvTier::Hbm &&
                kv.second.pin_count == 0u &&
                kv.first != logical_id &&
                kv.second.last_touch < oldest) {
                oldest = kv.second.last_touch;
                victim_key = kv.first;
                found_victim = true;
            }
        }
        if (!found_victim) return false; // All HBM blocks are pinned (never corrupt active KV)

        auto& victim = pages_[victim_key];
        if (is_host_swap_in && free_host_.empty()) {
            // Host-RAM is 100% full: 1-for-1 HBM <-> Host-RAM slot exchange.
            // Both physical slots alias, so caller MUST stage through a bounce buffer!
            const uint32_t exchanged_hbm  = victim.phys_id;
            const uint32_t exchanged_host = it->second.phys_id;

            victim.tier    = KvTier::HostRam;
            victim.phys_id = exchanged_host;
            ++swap_outs_;
            if (out_evicted_to_host) *out_evicted_to_host = victim_key;

            it->second.tier            = KvTier::Hbm;
            it->second.phys_id         = exchanged_hbm;
            it->second.last_touch      = ++clock_;
            it->second.owner_rank_mask |= eff_mask;
            ++swap_ins_;
            if (out_swapped_in) *out_swapped_in = true;
            if (out_hbm_block) *out_hbm_block = exchanged_hbm;
            if (out_swap_plan) {
                plan.has_eviction    = true;
                plan.has_swap_in     = true;
                plan.bounce_required = true;
                plan.victim_key      = victim_key;
                plan.victim_old_hbm  = exchanged_hbm;
                plan.victim_new_host = exchanged_host;
                plan.in_key          = logical_id;
                plan.in_old_host     = exchanged_host;
                plan.in_new_hbm      = exchanged_hbm;
                *out_swap_plan       = plan;
            }
            return true;
        }

        const uint32_t freed_hbm = victim.phys_id;
        const uint32_t host_slot = free_host_.back();
        free_host_.pop_back();
        victim.tier = KvTier::HostRam;
        victim.phys_id = host_slot;
        free_hbm_.push_back(freed_hbm);
        ++swap_outs_;
        if (out_evicted_to_host) *out_evicted_to_host = victim_key;
        plan.has_eviction    = true;
        plan.victim_key      = victim_key;
        plan.victim_old_hbm  = freed_hbm;
        plan.victim_new_host = host_slot;
    }

    const uint32_t hbm_slot = free_hbm_.back();
    free_hbm_.pop_back();

    if (it != pages_.end() && it->second.tier == KvTier::HostRam) {
        // Swap back in from Host-RAM -> HBM via async SCAL PDMA.
        // Note: if `plan.has_eviction` and `hbm_slot == plan.victim_old_hbm`, caller MUST
        // complete D2H(victim_old_hbm -> victim_new_host) before H2D(in_old_host -> in_new_hbm),
        // though no host bounce buffer is needed because `victim_new_host != in_old_host`.
        const uint32_t old_host_slot = it->second.phys_id;
        free_host_.push_back(old_host_slot);
        it->second.tier = KvTier::Hbm;
        it->second.phys_id = hbm_slot;
        it->second.last_touch = ++clock_;
        it->second.owner_rank_mask |= eff_mask;
        ++swap_ins_;
        if (out_swapped_in) *out_swapped_in = true;
        plan.has_swap_in     = true;
        plan.in_key          = logical_id;
        plan.in_old_host     = old_host_slot;
        plan.in_new_hbm      = hbm_slot;
        plan.bounce_required = (plan.has_eviction && plan.victim_new_host == old_host_slot);
    } else {
        KvPageEntry entry;
        entry.tier = KvTier::Hbm;
        entry.phys_id = hbm_slot;
        entry.last_touch = ++clock_;
        entry.owner_rank_mask = eff_mask;
        pages_[logical_id] = entry;
        if (plan.has_eviction) {
            plan.in_key     = logical_id;
            plan.in_new_hbm = hbm_slot;
        }
    }

    if (out_swap_plan) *out_swap_plan = plan;
    if (out_hbm_block) *out_hbm_block = hbm_slot;
    return true;
}

bool PagedInt4KvPool::pin_block(uint64_t key) noexcept {
    auto it = pages_.find(key);
    if (it == pages_.end() || it->second.tier != KvTier::Hbm) return false;
    if (it->second.pin_count == std::numeric_limits<uint32_t>::max()) return false;
    ++it->second.pin_count;
    return true;
}

bool PagedInt4KvPool::unpin_block(uint64_t key) noexcept {
    auto it = pages_.find(key);
    if (it == pages_.end() || it->second.pin_count == 0u) return false;
    --it->second.pin_count;
    return true;
}

uint32_t PagedInt4KvPool::pin_count(uint64_t key) const noexcept {
    auto it = pages_.find(key);
    return (it == pages_.end()) ? 0u : it->second.pin_count;
}

bool PagedInt4KvPool::free_block(uint64_t key) noexcept {
    auto it = pages_.find(key);
    if (it == pages_.end() || it->second.pin_count > 0u) return false;
    if (it->second.tier == KvTier::Hbm) {
        free_hbm_.push_back(it->second.phys_id);
    } else if (it->second.tier == KvTier::HostRam) {
        free_host_.push_back(it->second.phys_id);
    }
    pages_.erase(it);
    return true;
}

bool PagedInt4KvPool::truncate_seq(uint64_t seq_id,
                                   uint32_t keep_blocks,
                                   uint32_t* out_freed,
                                   uint32_t* out_pinned_conflicts) noexcept {
    if (out_freed) *out_freed = 0u;
    if (out_pinned_conflicts) *out_pinned_conflicts = 0u;

    // Pass 1 (atomic fail-closed check): reject entire truncate if ANY block in range is pinned.
    uint32_t pinned = 0u;
    for (const auto& kv : pages_) {
        if (key_seq_id(kv.first) == seq_id &&
            key_block_idx(kv.first) >= keep_blocks &&
            kv.second.pin_count > 0u) {
            ++pinned;
        }
    }
    if (pinned > 0u) {
        if (out_pinned_conflicts) *out_pinned_conflicts = pinned;
        return false;
    }

    // Pass 2: release all matching blocks in range.
    uint32_t freed = 0u;
    for (auto it = pages_.begin(); it != pages_.end(); ) {
        if (key_seq_id(it->first) == seq_id &&
            key_block_idx(it->first) >= keep_blocks) {
            if (it->second.tier == KvTier::Hbm) {
                free_hbm_.push_back(it->second.phys_id);
            } else if (it->second.tier == KvTier::HostRam) {
                free_host_.push_back(it->second.phys_id);
            }
            it = pages_.erase(it);
            ++freed;
        } else {
            ++it;
        }
    }
    if (out_freed) *out_freed = freed;
    return true;
}

uint32_t PagedInt4KvPool::free_seq(uint64_t seq_id, uint32_t* out_pinned_conflicts) noexcept {
    uint32_t freed = 0u;
    if (!truncate_seq(seq_id, 0u, &freed, out_pinned_conflicts)) {
        return 0u;
    }
    return freed;
}

bool PagedInt4KvPool::is_owned_for_gather(uint64_t logical_id, uint32_t rank) const noexcept {
    auto it = pages_.find(logical_id);
    if (it == pages_.end() || it->second.tier != KvTier::Hbm) return false;
    if (rank >= 8u) return false;
    const uint8_t rank_bit = static_cast<uint8_t>(1u << rank);
    return (it->second.owner_rank_mask & rank_bit) != 0u;
}

KvTier PagedInt4KvPool::tier_of(uint64_t logical_id) const noexcept {
    auto it = pages_.find(logical_id);
    return (it == pages_.end()) ? KvTier::Unmapped : it->second.tier;
}

} // namespace ge
