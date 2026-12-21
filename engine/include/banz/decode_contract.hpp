// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <limits>
#include <vector>

namespace banz::decode {

// Sequence-major blocks. Only the projection and routing axes flatten B and K.
struct Block {
    uint32_t sequences;
    uint32_t tokens;

    constexpr bool fits(uint32_t rows, uint32_t capacity, uint32_t stride) const noexcept {
        return sequences && sequences <= capacity && tokens && tokens <= stride &&
               uint64_t(sequences) * tokens == rows &&
               uint64_t(capacity) * stride <= uint32_t(std::numeric_limits<int32_t>::max());
    }

    constexpr uint32_t slot_stride(uint32_t stride) const noexcept {
        return sequences == 1u ? 0u : stride;
    }
};

// A singleton may keep a physical slot when the rest of the batch drains.
// Ring sequence IDs and wrapped attention pages must move together.
struct RingLayout {
    uint32_t first_slot = 0, sequences = 0, tokens = 0;

    constexpr bool covers(const RingLayout& next) const noexcept {
        return first_slot == next.first_slot && sequences >= next.sequences &&
               (next.sequences == 1u ? tokens >= next.tokens : tokens == next.tokens);
    }
    constexpr uint32_t slot(uint32_t sequence) const noexcept { return first_slot + sequence; }
    constexpr uint32_t page(uint32_t sequence, uint32_t logical, uint32_t pages) const noexcept {
        return slot(sequence) * pages + logical % pages;
    }
};

// Indexed INT4 scatter. A negative row count selects split-half packing.
struct KvScatter {
    uint32_t tiles, rows, capacity, stride, tokens;
    bool swizzled;

    std::vector<uint32_t> srfs() const {
        return {tiles, swizzled ? 0u - rows : rows, capacity, stride, tokens > 1u ? tokens : 1u};
    }
};

// Recurrent state uses sequence indices, independent of flattened projection rows.
struct Recurrent {
    uint32_t sequences, qk_heads, value_heads, scale_bits, cow_mode;
    int32_t conv_init;
    uint32_t epsilon_bits, offset_bits, flags;

    std::vector<uint32_t> srfs() const {
        return {sequences, qk_heads, value_heads, ~0u, scale_bits, sequences, cow_mode,
                static_cast<uint32_t>(conv_init), epsilon_bits, offset_bits, flags};
    }
};

struct CausalConv {
    uint32_t has_history, tokens;
    int32_t commit;

    std::vector<uint32_t> srfs() const {
        return {1u, has_history, tokens, static_cast<uint32_t>(commit)};
    }
};

} // namespace banz::decode
