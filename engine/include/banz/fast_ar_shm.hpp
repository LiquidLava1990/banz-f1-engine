#pragma once

#include "banz/contracts.hpp"
#include <cstddef>
#include <cstdint>

namespace ge {

// Generalized TP2..TP8 (W=1..8) PCIe-SHM Fast AllReduce reducer for BF16 activations.
// Eliminates ~60-250 us HCCL round-trips for decode and batched MTP/DSpine verify steps
// up to R=128 rows (or kFastArMaxBytesPerRank bytes per rank).
// Above kFastArMaxBytesPerRank (e.g., large prefill chunks), callers route to HCCL.
class FastArShmReducer {
public:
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
