#pragma once

#include <cstdint>
#include <exception>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

namespace ge {

// Hands out chain image memory from a few large SCAL buffers ("slabs") taken once after SCAL init, so building a
// chain never walks SCAL's hole list and chain memory stays set aside for chains. A slab is one SCAL buffer, so it
// never crosses an ARC address window; a block's device and core addresses are its slab's plus the block offset.
// Best fit over free ranges, split from the low end, merged with free neighbours on release. Thread safe.
class ChainSlabAllocator {
public:
    static constexpr uint64_t kAlignBytes = 128ULL;  // same alignment SCAL gives its own buffers
    static constexpr uint32_t kNoSlab     = 0xFFFFFFFFu;

    struct Slab {
        void*    scal_buf  = nullptr;
        uint64_t dev_va    = 0ULL;
        uint32_t core_addr = 0u;
        uint64_t bytes     = 0ULL;
    };

    struct Block {
        uint32_t slab   = kNoSlab;
        uint64_t offset = 0ULL;
        uint64_t bytes  = 0ULL;
        bool valid() const noexcept { return slab != kNoSlab; }
    };

    struct Stats {
        uint64_t slab_bytes   = 0ULL;
        uint64_t used_bytes   = 0ULL;
        uint64_t largest_free = 0ULL;
        uint64_t allocs       = 0ULL;
        uint64_t misses       = 0ULL;
        uint32_t slabs        = 0u;
        uint32_t blocks       = 0u;
    };

    static constexpr uint64_t round_up(uint64_t bytes) noexcept {
        return (bytes + kAlignBytes - 1ULL) & ~(kAlignBytes - 1ULL);
    }

    // Adds a slab whose whole range is free. Refuses an empty, unaligned or address-less slab.
    bool add_slab(const Slab& slab) noexcept {
        if (slab.scal_buf == nullptr || slab.dev_va == 0ULL || slab.bytes < kAlignBytes) return false;
        if ((slab.dev_va % kAlignBytes) != 0ULL || (slab.core_addr % kAlignBytes) != 0u) return false;
        if (uint64_t(slab.core_addr) + slab.bytes > (1ULL << 32)) return false;
        const std::lock_guard<std::mutex> lock(mu_);
        const uint32_t idx = static_cast<uint32_t>(slabs_.size());
        try {
            slabs_.push_back(slab);
            free_.emplace_back();
            insert_free_locked(idx, 0ULL, slab.bytes & ~(kAlignBytes - 1ULL));
        } catch (const std::exception&) {
            slabs_.resize(idx);
            if (free_.size() > idx) free_.resize(idx);
            return false;
        }
        return true;
    }

    // Smallest free range that holds `bytes` (rounded up to the alignment); invalid block when none does.
    Block allocate(uint64_t bytes) noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        const uint64_t need = round_up(bytes);
        const auto it = need == 0ULL ? by_size_.end() : by_size_.lower_bound(Range{need, 0u, 0ULL});
        if (it == by_size_.end()) {
            ++misses_;
            return Block{};
        }
        const auto [size, slab, offset] = *it;
        try {
            erase_free_locked(slab, offset, size);
            if (size > need) insert_free_locked(slab, offset + need, size - need);
        } catch (const std::exception&) {
            ++misses_;
            return Block{};
        }
        used_ += need;
        ++allocs_;
        ++blocks_;
        return Block{slab, offset, need};
    }

    // Gives a block back. Refuses a block that is out of range or overlaps free memory (double release).
    bool release(const Block& block) noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!block_in_range_locked(block) || overlaps_free_locked(block)) return false;
        uint64_t offset = block.offset;
        uint64_t size   = block.bytes;
        try {
            merge_neighbours_locked(block.slab, offset, size);
            insert_free_locked(block.slab, offset, size);
        } catch (const std::exception&) {
            return false;
        }
        used_ -= block.bytes;
        --blocks_;
        return true;
    }

    uint64_t dev_va(const Block& block) const noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        return block.slab < slabs_.size() ? slabs_[block.slab].dev_va + block.offset : 0ULL;
    }

    uint32_t core_addr(const Block& block) const noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        return block.slab < slabs_.size() ? slabs_[block.slab].core_addr + static_cast<uint32_t>(block.offset) : 0u;
    }

    Stats stats() const noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        Stats s{};
        for (const Slab& slab : slabs_) s.slab_bytes += slab.bytes;
        s.used_bytes   = used_;
        s.largest_free = by_size_.empty() ? 0ULL : std::get<0>(*by_size_.rbegin());
        s.allocs       = allocs_;
        s.misses       = misses_;
        s.slabs        = static_cast<uint32_t>(slabs_.size());
        s.blocks       = blocks_;
        return s;
    }

    // Forgets every slab and block and returns the slab buffers so the owner can free them while SCAL is open.
    std::vector<void*> take_slabs() noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        std::vector<void*> bufs;
        try {
            for (const Slab& slab : slabs_) bufs.push_back(slab.scal_buf);
        } catch (const std::exception&) {
            bufs.clear();
        }
        slabs_.clear();
        free_.clear();
        by_size_.clear();
        used_   = 0ULL;
        blocks_ = 0u;
        return bufs;
    }

private:
    using Range = std::tuple<uint64_t, uint32_t, uint64_t>;  // size, slab, offset: best fit order

    void insert_free_locked(uint32_t slab, uint64_t offset, uint64_t size) {
        free_[slab].emplace(offset, size);
        by_size_.emplace(size, slab, offset);
    }

    void erase_free_locked(uint32_t slab, uint64_t offset, uint64_t size) {
        free_[slab].erase(offset);
        by_size_.erase(Range{size, slab, offset});
    }

    bool block_in_range_locked(const Block& block) const noexcept {
        if (block.slab >= slabs_.size() || block.bytes == 0ULL) return false;
        if ((block.offset % kAlignBytes) != 0ULL || (block.bytes % kAlignBytes) != 0ULL) return false;
        return block.offset + block.bytes <= slabs_[block.slab].bytes && block.offset + block.bytes > block.offset;
    }

    bool overlaps_free_locked(const Block& block) const noexcept {
        const auto& ranges = free_[block.slab];
        const auto next = ranges.lower_bound(block.offset);
        if (next != ranges.end() && next->first < block.offset + block.bytes) return true;
        if (next == ranges.begin()) return false;
        const auto prev = std::prev(next);
        return prev->first + prev->second > block.offset;
    }

    // Pulls free ranges that touch [offset, offset + size) out of the index and widens the range over them.
    void merge_neighbours_locked(uint32_t slab, uint64_t& offset, uint64_t& size) {
        auto& ranges = free_[slab];
        const auto next = ranges.find(offset + size);
        if (next != ranges.end()) {
            const uint64_t next_size = next->second;
            erase_free_locked(slab, offset + size, next_size);
            size += next_size;
        }
        const auto after = ranges.lower_bound(offset);
        if (after == ranges.begin()) return;
        const auto prev = std::prev(after);
        if (prev->first + prev->second != offset) return;
        const uint64_t prev_offset = prev->first;
        const uint64_t prev_size   = prev->second;
        erase_free_locked(slab, prev_offset, prev_size);
        offset = prev_offset;
        size += prev_size;
    }

    mutable std::mutex                       mu_;
    std::vector<Slab>                        slabs_;
    std::vector<std::map<uint64_t, uint64_t>> free_;  // per slab: offset -> size
    std::set<Range>                          by_size_;
    uint64_t                                 used_   = 0ULL;
    uint64_t                                 allocs_ = 0ULL;
    uint64_t                                 misses_ = 0ULL;
    uint32_t                                 blocks_ = 0u;
};

}  // namespace ge
