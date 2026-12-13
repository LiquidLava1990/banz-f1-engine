#pragma once
#include "banz/mme_cache.hpp"
#include <algorithm>
#include <span>
#include <stdexcept>

namespace ge {
// One FP8 K128 panel per MME partial. Only use with a transposed-B descriptor.
// Keep K-block order and block scales unchanged. A correction kernel can then
// fetch one column as 128 adjacent bytes instead of 128 stride-N loads.
class MoeK128Panel {
    uint32_t n_;
public:
    explicit MoeK128Panel(uint32_t columns) : n_(columns) {
        if (!columns || columns % 128) throw std::invalid_argument("Expected N multiple of 128");
    }
    MmeShapeKey shape(uint32_t rows) const {
        if (!rows) throw std::invalid_argument("Empty MME slot");
        return {rows, 128, n_, MmeDType::FP8_143, 0, 1, MmeDType::FP32, 1};
    }
    size_t bytes() const noexcept { return size_t(n_) * 128; }
    // Convert in a loader-owned staging buffer. No second weight image.
    void pack(std::span<uint8_t> panel, std::span<uint8_t> scratch) const {
        if (panel.size() != bytes() || scratch.size() < bytes())
            throw std::invalid_argument("Invalid K128 panel or scratch size");
        const auto a = reinterpret_cast<uintptr_t>(panel.data());
        const auto b = reinterpret_cast<uintptr_t>(scratch.data());
        if ((a > b ? a-b : b-a) < bytes()) throw std::invalid_argument("Overlapping panel scratch");
        for (size_t c = 0; c < n_; c += 32)
            for (size_t k = 0; k < 128; ++k)
                for (size_t i = c; i < c + 32; ++i)
                    scratch[i * 128 + k] = panel[k * n_ + i];
        std::copy_n(scratch.data(), bytes(), panel.data());
    }
    std::span<const uint8_t> column(std::span<const uint8_t> panel, uint32_t col) const {
        if (panel.size() != bytes() || col >= n_) throw std::invalid_argument("Invalid panel column");
        return panel.subspan(size_t(col) * 128, 128);
    }
};
} // namespace ge
