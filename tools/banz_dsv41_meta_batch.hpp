// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace banz::dsv41::meta {

inline constexpr size_t kMetaAlignment = 256u;

struct LayerBytes {
    int32_t layer          = -1;
    size_t  seq_meta_bytes = 16u;
    size_t  mask_bytes     = 0u;
};

struct LayerSlice {
    int32_t layer           = -1;
    size_t  seq_meta_offset = 0u;
    size_t  seq_meta_bytes  = 0u;
    size_t  mask_offset     = 0u;
    size_t  mask_bytes      = 0u;
};

class MetaSlab {
public:
    explicit MetaSlab(std::span<const LayerBytes> layers) {
        slices_.reserve(layers.size());
        size_t cursor = 0u;
        for (const LayerBytes& layer : layers) {
            cursor = align_up(cursor);
            LayerSlice slice{layer.layer, cursor, layer.seq_meta_bytes, 0u, layer.mask_bytes};
            cursor = checked_add(cursor, layer.seq_meta_bytes);
            cursor = align_up(cursor);
            slice.mask_offset = cursor;
            cursor = checked_add(cursor, layer.mask_bytes);
            slices_.push_back(slice);
        }
        size_ = align_up(cursor);
        // Page-align storage base and pad mapped size to 4096 B so DirectScalCard::map_host() can DMA zero-copy.
        constexpr size_t kPageAlign = 4096u;
        mapped_size_ = (checked_add(size_, kPageAlign - 1u) / kPageAlign) * kPageAlign;
        storage_.assign(checked_add(mapped_size_, kPageAlign - 1u), 0u);
        const uintptr_t raw = reinterpret_cast<uintptr_t>(storage_.data());
        base_offset_ = (kPageAlign - (raw % kPageAlign)) % kPageAlign;
    }

    MetaSlab(const MetaSlab&) = delete;
    MetaSlab& operator=(const MetaSlab&) = delete;
    MetaSlab(MetaSlab&&) noexcept = default;
    MetaSlab& operator=(MetaSlab&&) noexcept = default;

    uint8_t* data() noexcept { return storage_.data() + base_offset_; }
    const uint8_t* data() const noexcept { return storage_.data() + base_offset_; }
    size_t size() const noexcept { return size_; }
    size_t mapped_size() const noexcept { return mapped_size_; }
    size_t layers() const noexcept { return slices_.size(); }
    const LayerSlice& slice(size_t index) const { return slices_.at(index); }

    void clear() noexcept {
        std::fill_n(data(), size_, uint8_t{0});
    }

    bool pack(size_t index, std::span<const uint8_t> seq_meta, std::span<const uint8_t> mask) noexcept {
        if (index >= slices_.size()) return false;
        const LayerSlice& dst = slices_[index];
        if (seq_meta.size() > dst.seq_meta_bytes || mask.size() > dst.mask_bytes) return false;
        if (!seq_meta.empty()) std::memcpy(data() + dst.seq_meta_offset, seq_meta.data(), seq_meta.size());
        if (!mask.empty()) std::memcpy(data() + dst.mask_offset, mask.data(), mask.size());
        return true;
    }

private:
    static size_t checked_add(size_t lhs, size_t rhs) {
        if (rhs > std::numeric_limits<size_t>::max() - lhs) {
            throw std::overflow_error("MetaSlab size overflow");
        }
        return lhs + rhs;
    }

    static size_t align_up(size_t value) {
        return checked_add(value, kMetaAlignment - 1u) / kMetaAlignment * kMetaAlignment;
    }

    std::vector<LayerSlice> slices_;
    std::vector<uint8_t>    storage_;
    size_t                  base_offset_ = 0u;
    size_t                  size_        = 0u;
    size_t                  mapped_size_ = 0u;
};

} // namespace banz::dsv41::meta
