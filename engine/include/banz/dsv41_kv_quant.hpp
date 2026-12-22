// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek V4.1 compressed KV in the model's own 4-bit codes (BANZ_DSV41_KV_QUANT=1). The graph already rounds every
// latent row and index key to FP4 E2M1 before it stores them (csa_kv_fp4, idx_k_fp4); the BF16 pools only repackage the
// result. These pages keep the codes and scales, and every reader gets the same BF16 bits: 890 bytes a token, not 3,200.
// kernels/common/banz_dsv41_kv_fp4.h is the card side.
//
// A page holds 128 tokens: for each kv source in layer order a latent block, then an index key block, in lines of 256
// bytes (R = 128 / ratio rows a block).
//   latent block   R lines of codes, then R / 8 of scales. Row r: line r, whose 16-bit lane i holds values i, 128 + i,
//                  256 + i and 384 + i from the low nibble up; 32 scale bytes from byte 32 (r % 8) of line R + r / 8,
//                  byte 8 c + g for values 128 c + 16 g to + 15.
//   key block      R / 4 lines of codes, then R / 64 of scales. Row r: 64 bytes from byte 64 (r % 4) of line r / 4,
//                  whose 16-bit lane k holds values k, 32 + k, 64 + k and 96 + k; 4 scale bytes from byte 4 (r % 64) of
//                  line R / 4 + r / 64, byte d for values 32 d to + 31.
//   code           E2M1, 0 to 7 = 0, 0.5, 1, 1.5, 2, 3, 4, 6, bit 3 the sign; a zero is code 0.
//   scale byte     latent b: the scale's BF16 bits are 0x3600 + 16 b (2^-9 to 448). Key b: the scale is 2^(b - 127).
#include <cstdint>
#include <cstdlib>

namespace banz::dsv41 {

inline bool kv_quant_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_KV_QUANT");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

inline constexpr uint32_t kKvqLine = 256u;

constexpr uint32_t kvq_latent_lines(uint32_t rows) noexcept { return rows + rows / 8u; }
constexpr uint32_t kvq_key_lines(uint32_t rows) noexcept { return rows / 4u + rows / 64u; }

// Rows of a block of `lines` lines, at the model's ratios 1 and 2; 0 for any other count.
constexpr uint32_t kvq_latent_rows(uint32_t lines) noexcept {
    return lines == kvq_latent_lines(128u) ? 128u : (lines == kvq_latent_lines(64u) ? 64u : 0u);
}
constexpr uint32_t kvq_key_rows(uint32_t lines) noexcept {
    return lines == kvq_key_lines(128u) ? 128u : (lines == kvq_key_lines(64u) ? 64u : 0u);
}

// Rows of one latent block of a bound pool view of dims {dim0, dim1, ...}: dim 1, or an FP4 page's, whose dim 0 is a line.
constexpr uint32_t latent_block_rows(uint32_t dim0, uint32_t dim1) noexcept {
    return dim0 == kKvqLine ? kvq_latent_rows(dim1) : dim1;
}

} // namespace banz::dsv41
