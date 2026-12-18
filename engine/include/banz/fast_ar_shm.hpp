#pragma once

#include "banz/contracts.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ge {

// Generalized TP2..TP8 (W=1..8) PCIe-SHM Fast AllReduce reducer for BF16 activations.
// Eliminates ~60-250 us HCCL round-trips for decode and batched MTP/DSpine verify steps
// up to R=128 rows (or kFastArMaxBytesPerRank bytes per rank).
// Above kFastArMaxBytesPerRank (e.g., large prefill chunks), callers route to HCCL.
class FastArShmReducer {
public:
    // BF16 TPC producers write one private slot per rank. After the input
    // barrier, host workers sum into the last slot. A second barrier publishes
    // it to consumers. All consumers must finish before the next input barrier.
    struct MappedSlots {
        uint64_t producer = 0;
        uint64_t consumer = 0;
        explicit constexpr operator bool() const noexcept { return producer != 0; }
    };

    static constexpr MappedSlots mapped_slots(uint64_t base, uint64_t arena_bytes,
            uint64_t stride, uint32_t world, uint32_t rank, uint32_t rows,
            uint32_t hidden, uint64_t split_threshold) noexcept {
        if (!base || base > UINT64_MAX - arena_bytes || !stride || ((base | stride) & 255u) ||
            world < 2 || world > kMaxWorldSize || rank >= world ||
            stride > arena_bytes / (world + 1u) || !rows || rows > kFastArMaxRows ||
            !hidden || (hidden % 128u)) return {};
        const uint64_t bytes = uint64_t(rows) * hidden * sizeof(uint16_t);
        if (bytes > stride || bytes > kFastArMaxBytesPerRank || bytes >= split_threshold) return {};
        return {base + rank * stride, base + world * stride};
    }

    // Sums of at most this many elements run on rank 0 alone; larger sums split over the ranks.
    static constexpr size_t kSingleRankElems = 2048u;

    // The elements [begin, end) of a `count` element sum that rank `rank` of `world` reduces: rank 0 alone for
    // small sums, else equal shares rounded up to whole 64 byte lines (32 BF16); the last share ends the buffer.
    struct Share {
        size_t begin = 0u;
        size_t end   = 0u;
    };
    static constexpr Share share(uint32_t rank, uint32_t world, size_t count) noexcept {
        if (world == 0u || rank >= world) return {};
        if (count <= kSingleRankElems) return rank == 0u ? Share{0u, count} : Share{};
        const size_t per   = ((count + world - 1u) / world + 31u) & ~size_t(31u);
        const size_t begin = std::min(count, size_t(rank) * per);
        return {begin, std::min(count, begin + per)};
    }

    static bool eligible(uint32_t world_size, uint32_t rows, uint32_t hidden_dim) noexcept {
        if (world_size < 2u || world_size > kMaxWorldSize) return false;
        if (rows == 0u || rows > kFastArMaxRows || hidden_dim == 0u) return false;
        const uint64_t bytes = static_cast<uint64_t>(rows) * hidden_dim * sizeof(uint16_t);
        return bytes <= kFastArMaxBytesPerRank;
    }

    // Sum `world_size` BF16 partial buffers (each `numel` uint16_t elements) in FP32 with
    // round-to-nearest-even back to BF16 into `out`. Bit-exact across ranks because every
    // rank reduces in canonical rank order [0..world_size-1].
    static void sum_bf16_n(const uint16_t* const* rank_ptrs,
                           uint32_t world_size,
                           size_t numel,
                           uint16_t* out) noexcept;

    // Helpers for unit tests & host-side verification.
    static float    bf16_to_f32(uint16_t b) noexcept;
    static uint16_t f32_to_bf16_rne(float f) noexcept;
};

} // namespace ge
