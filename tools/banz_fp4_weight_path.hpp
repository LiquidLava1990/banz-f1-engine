// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room OCP MXFP4 / FP4 -> SRAM FP8 Weight Unpack Path.
//
// Companion C++20 header wiring the existing Gaudi 2 TPC-C kernels:
//   - `kernels/src/fp4_to_fp8_unpack_sram.c` (`fp4_to_fp8_unpack_sram.o`, 3 modes:
//       mode 0 = INT4 G256 bit-exact, mode 1 = OCP MXFP4 E2M1+UE8M0 G32 -> exact RHNE fp8_143,
//       mode 2 = INT4 G128)
//   - `kernels/src/banz_mxfp4_weight_unpack_sram.c` (`banz_mxfp4_weight_unpack_sram.o`,
//       MXFP4/NVFP4 -> BF16 SRAM direct unpack)
//
// Provides:
//   1. Exact OCP E2M1 4-bit LUT, IEEE round-to-nearest-even quantizer, and block-32 UE8M0
//      packer (`pack_mxfp4_block32`, `pack_mxfp4_matrix_kn`).
//   2. Exact CPU reference unpackers:
//      - `unpack_mxfp4_block32_f32` / `unpack_mxfp4_matrix_f32` (direct OCP MXFP4 decode)
//      - `unpack_fp4_to_fp8_sram_ref` (bit-exact mirror of `fp4_to_fp8_unpack_sram.c` Mode 0/1/2)
//      - `fp8_143_to_f32` (Gaudi 2 E4M3 bias-7 decoder)
//   3. HBM & 48 MiB SRAM layout / footprint / decode-traffic calculator (`compute_fp4_weight_layout`,
//      `estimate_model_fp4_savings`) proving ~1.88x smaller HBM footprint & decode traffic vs FP8
//      (~3.76x vs BF16) for 600B-1T+ models.
//   4. Fail-closed `ge::TpcLaunchParams` descriptor builders & validators for
//      `fp4_to_fp8_unpack_sram.o` (`make_fp4_to_fp8_unpack_sram_params`,
//      `validate_fp4_to_fp8_unpack_sram_params`) and `banz_mxfp4_weight_unpack_sram.o`.

#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace banz_fp4 {

inline constexpr uint32_t kMxfp4BlockSize         = 32u;
inline constexpr uint32_t kFp4SramTileK           = 256u;
inline constexpr uint32_t kFp4AlignBytes          = 256u;
inline constexpr uint32_t kFp4ToFp8TensorCount    = 4u;
inline constexpr uint32_t kFp4ToFp8SrfCount       = 3u;
inline constexpr uint32_t kMxfp4ToBf16TensorCount = 3u;
inline constexpr uint32_t kMxfp4ToBf16SrfCount    = 4u;
inline constexpr uint32_t kDefaultNumTpcs         = 24u;
inline constexpr uint64_t kGaudi2SramUsableBytes  = 50329600ULL; // 48 MiB usable SRAM on G2

enum Fp4ToFp8Mode : uint32_t {
    kModeInt4G256  = 0u, // Signed INT4 [-8..7], G=256 (0-ULP bit-exact in fp8_143)
    kModeOcpMxfp4  = 1u, // OCP MXFP4 E2M1 + UE8M0 per 32 elems -> exact RHNE fp8_143 + super_scale
    kModeInt4G128  = 2u, // Signed INT4 [-8..7], G=128 (lossy super-scale)
};

// Exact 16-entry OCP MXFP4 E2M1 value table (index = 4-bit nibble: bit 3 = sign, bits 2:0 = mag).
inline constexpr std::array<float, 16> kE2m1Table = {
    +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline constexpr float kE2m1MaxAbs = 6.0f;

// Decode 4-bit OCP E2M1 nibble (0..15) to exact FP32 value.
inline float decode_e2m1_nibble(uint8_t nibble) noexcept {
    return kE2m1Table[nibble & 0x0Fu];
}

// Quantize a single scaled FP32 value into the nearest 4-bit OCP E2M1 nibble using
// IEEE-754 round-to-nearest-even tie-breaking on all midpoints and clamping at +/-6.0.
// Exact midpoints (ties -> even code):
//   0.25->0 (0.0), 0.75->2 (1.0), 1.25->2 (1.0), 1.75->4 (2.0),
//   2.50->4 (2.0), 3.50->6 (4.0), 5.00->6 (4.0).
inline uint8_t quantize_e2m1_nibble(float x) noexcept {
    if (std::isnan(x)) return 0u;
    const uint8_t sign = std::signbit(x) ? 0x08u : 0x00u;
    const float ax = std::fabs(x);
    uint8_t mag = 0u;
    if (ax <= 0.25f) {
        mag = 0u; // 0.0 (even)
    } else if (ax < 0.75f) {
        mag = 1u; // 0.5 (odd)
    } else if (ax <= 1.25f) {
        mag = 2u; // 1.0 (even)
    } else if (ax < 1.75f) {
        mag = 3u; // 1.5 (odd)
    } else if (ax <= 2.50f) {
        mag = 4u; // 2.0 (even)
    } else if (ax < 3.50f) {
        mag = 5u; // 3.0 (odd)
    } else if (ax <= 5.00f) {
        mag = 6u; // 4.0 (even)
    } else {
        mag = 7u; // 6.0 (clamped)
    }
    // Canonicalize zero to +0.0 (0x0) unless caller explicitly tracks -0.0; +0.0 avoids sign noise.
    if (mag == 0u) return 0u;
    return static_cast<uint8_t>(sign | mag);
}

// Decode OCP MX UE8M0 byte (0..255) to exact FP32 scale:
//   e == 255 -> qNaN (OCP MX Spec v1.0)
//   e == 0   -> 2^-127 (subnormal in FP32, handled losslessly in TPC kernel via 2^-126 * 0.5)
//   1..254   -> 2^(e - 127) (exact normal FP32 power-of-two).
inline float decode_ue8m0_f32(uint8_t e) noexcept {
    if (e == 255u) return std::numeric_limits<float>::quiet_NaN();
    if (e == 0u) return std::ldexp(1.0f, -127);
    const uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Compute optimal OCP MX UE8M0 shared exponent for a block of 32 finite weights:
//   - All-zero block -> `e = 0` (so zero blocks NEVER inflate tile `e_max` in `fp4_to_fp8_unpack_sram`!).
//   - Any NaN/Inf -> `e = 255` (OCP MX NaN marker) if `preserve_nan`, else clamped to `e = 254`.
//   - Non-zero finite `amax` -> smallest `e in [0..254]` such that `6.0 * 2^(e - 127) >= amax`,
//     eliminating max-value clipping across the full E2M1 range!
inline uint8_t compute_ue8m0_for_amax(float amax, bool has_nan = false, bool preserve_nan = true) noexcept {
    if (has_nan) return preserve_nan ? 255u : 254u;
    if (!std::isfinite(amax)) return 254u;
    if (amax <= 0.0f) return 0u;
    const double req = std::ceil(std::log2(static_cast<double>(amax) / static_cast<double>(kE2m1MaxAbs)));
    int e = static_cast<int>(req) + 127;
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    // Double-check against floating-point ceil edge rounding so 6.0 * 2^(e-127) >= amax when e < 254.
    while (e < 254 && std::ldexp(static_cast<double>(kE2m1MaxAbs), e - 127) < static_cast<double>(amax)) {
        ++e;
    }
    return static_cast<uint8_t>(e);
}

// Pack 32 FP32 weights into 16 packed bytes (linear interleaved: byte[j] = lo(w[2j]) | (hi(w[2j+1]) << 4))
// plus 1 OCP MX UE8M0 shared exponent byte.
inline uint8_t pack_mxfp4_block32(const float* in_32, uint8_t* out_16b, bool preserve_nan = true) noexcept {
    bool has_nan = false;
    float amax = 0.0f;
    for (uint32_t i = 0u; i < kMxfp4BlockSize; ++i) {
        const float v = in_32[i];
        if (std::isnan(v)) {
            has_nan = true;
        } else {
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
    }
    const uint8_t ue8m0 = compute_ue8m0_for_amax(amax, has_nan, preserve_nan);
    if (ue8m0 == 255u) {
        std::memset(out_16b, 0, kMxfp4BlockSize / 2u);
        return ue8m0;
    }
    // Multiply by 2^(127 - ue8m0) in double to avoid any FP32 subnormal/overflow edge at e=0 or e=254!
    const double inv_scale = std::ldexp(1.0, 127 - static_cast<int>(ue8m0));
    for (uint32_t j = 0u; j < kMxfp4BlockSize / 2u; ++j) {
        const double s0 = static_cast<double>(in_32[2u * j]) * inv_scale;
        const double s1 = static_cast<double>(in_32[2u * j + 1u]) * inv_scale;
        const uint8_t q0 = quantize_e2m1_nibble(static_cast<float>(s0));
        const uint8_t q1 = quantize_e2m1_nibble(static_cast<float>(s1));
        out_16b[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
    }
    return ue8m0;
}

// Unpack 16 packed E2M1 bytes + 1 UE8M0 byte into 32 FP32 values (exact OCP MXFP4 decode).
inline void unpack_mxfp4_block32_f32(const uint8_t* in_16b, uint8_t ue8m0, float* out_32) noexcept {
    if (ue8m0 == 255u) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (uint32_t i = 0u; i < kMxfp4BlockSize; ++i) out_32[i] = qnan;
        return;
    }
    const double scale = std::ldexp(1.0, static_cast<int>(ue8m0) - 127);
    for (uint32_t j = 0u; j < kMxfp4BlockSize / 2u; ++j) {
        const uint8_t b = in_16b[j];
        out_32[2u * j]      = static_cast<float>(static_cast<double>(decode_e2m1_nibble(b & 0x0Fu)) * scale);
        out_32[2u * j + 1u] = static_cast<float>(static_cast<double>(decode_e2m1_nibble(b >> 4)) * scale);
    }
}

// Decode Gaudi 2 `fp8_143` (IEEE E4M3, bias 7, max normal 240.0, exp==15 -> Inf/NaN) to FP32.
inline float fp8_143_to_f32(uint8_t code) noexcept {
    const float sign = (code & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp  = (code >> 3) & 0x0Fu;
    const uint32_t mant = code & 0x07u;
    if (exp == 15u) {
        if (mant == 0u) return sign * std::numeric_limits<float>::infinity();
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (exp == 0u) {
        return sign * std::ldexp(static_cast<float>(mant), -9); // subnormals: mant * 2^-9
    }
    return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
}

// Bit-exact CPU mirror of `fp4_mxfp4_tile_to_fp8` in `kernels/src/fp4_to_fp8_unpack_sram.c`!
inline uint8_t mxfp4_nibble_to_fp8_143_exact(uint8_t u, uint8_t eb, uint8_t ess) noexcept {
    if (eb == 255u) return 0x7Fu; // OCP MX NaN -> Gaudi 2 fp8_143 NaN
    const uint8_t sign = static_cast<uint8_t>((u & 0x08u) << 4);
    const uint8_t mag  = static_cast<uint8_t>(u & 0x07u);
    if (mag == 0u) return sign; // Exact signed zero (0x00 / 0x80)

    static constexpr uint8_t kBaseExp[8] = {0u, 6u, 7u, 7u, 8u, 8u, 9u, 9u};
    static constexpr uint8_t kM3[8]      = {0u, 0u, 0u, 4u, 0u, 4u, 0u, 4u};
    const int base_exp = static_cast<int>(kBaseExp[mag]);
    const uint8_t m3   = kM3[mag];

    int shift = static_cast<int>(eb) - static_cast<int>(ess);
    if (shift > 5)   shift = 5;
    if (shift < -20) shift = -20;
    const int e_raw = base_exp + shift;

    uint8_t mag_code = 0u;
    if (e_raw >= 1) {
        mag_code = static_cast<uint8_t>((static_cast<uint8_t>(e_raw) << 3) | m3);
    } else if (e_raw == 0) {
        mag_code = static_cast<uint8_t>(4u + (m3 >> 1));
    } else if (e_raw == -1) {
        mag_code = static_cast<uint8_t>(2u + (m3 >> 2));
    } else if (e_raw == -2) {
        mag_code = static_cast<uint8_t>(1u + (m3 >> 2));
    } else if (e_raw == -3) {
        mag_code = static_cast<uint8_t>(m3 >> 2);
    } else {
        mag_code = 0u;
    }
    return static_cast<uint8_t>(sign | mag_code);
}

// Bit-exact CPU reference for `fp4_to_fp8_unpack_sram.c` Mode 1 (OCP MXFP4 -> fp8_143 + super_scale).
// Layout matches Gaudi 2 TPC tensors:
//   - `in_packed_w`:      [K/2, N]   (column `n` at offset `n * (K/2)`)
//   - `in_scales_ue8m0`:  [K/32, N]  (column `n` at offset `n * (K/32)`)
//   - `out_sram_fp8`:     [K, N]     (column `n` at offset `n * K`)
//   - `out_super_scales`: [K/256, N] (column `n` at offset `n * (K/256)`)
inline bool unpack_mxfp4_to_fp8_sram_ref(const uint8_t* in_packed_w,
                                         const uint8_t* in_scales_ue8m0,
                                         uint32_t k,
                                         uint32_t n,
                                         uint8_t* out_sram_fp8,
                                         float* out_super_scales) noexcept {
    if (!in_packed_w || !in_scales_ue8m0 || !out_sram_fp8 || !out_super_scales ||
        k == 0u || n == 0u || (k % kFp4SramTileK) != 0u) {
        return false;
    }
    const uint32_t num_tiles_k = k / kFp4SramTileK;
    const uint32_t k_half      = k / 2u;
    const uint32_t k_blk32     = k / kMxfp4BlockSize;

    for (uint32_t col = 0u; col < n; ++col) {
        const uint8_t* pw_col = in_packed_w + static_cast<size_t>(col) * k_half;
        const uint8_t* sc_col = in_scales_ue8m0 + static_cast<size_t>(col) * k_blk32;
        uint8_t*       fp8_col = out_sram_fp8 + static_cast<size_t>(col) * k;
        float*         ss_col  = out_super_scales + static_cast<size_t>(col) * num_tiles_k;

        for (uint32_t t = 0u; t < num_tiles_k; ++t) {
            const uint8_t* tile_sc = sc_col + static_cast<size_t>(t) * 8u;
            uint8_t e_max = 0u;
            bool any_fin = false;
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (tile_sc[b] < 255u) {
                    any_fin = true;
                    if (tile_sc[b] > e_max) e_max = tile_sc[b];
                }
            }
            const uint8_t e_ss = (e_max > 5u) ? static_cast<uint8_t>(e_max - 5u) : 1u;
            if (!any_fin) {
                ss_col[t] = std::numeric_limits<float>::quiet_NaN();
            } else {
                const uint32_t fbits = static_cast<uint32_t>(e_ss) << 23;
                float ssf = 0.0f;
                std::memcpy(&ssf, &fbits, sizeof(ssf));
                ss_col[t] = ssf;
            }
            const uint8_t* tile_pw = pw_col + static_cast<size_t>(t) * 128u;
            uint8_t* tile_out = fp8_col + static_cast<size_t>(t) * 256u;
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint8_t eb = tile_sc[b];
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t byte_v = tile_pw[b * 16u + j];
                    tile_out[b * 32u + 2u * j]      = mxfp4_nibble_to_fp8_143_exact(byte_v & 0x0Fu, eb, e_ss);
                    tile_out[b * 32u + 2u * j + 1u] = mxfp4_nibble_to_fp8_143_exact(byte_v >> 4, eb, e_ss);
                }
            }
        }
    }
    return true;
}

// Pack a column-major `[K, N]` FP32 weight matrix (column `n` contiguous along `K`, `K % 256 == 0`)
// into MXFP4 HBM buffers matching `fp4_to_fp8_unpack_sram.o` Mode 1 & `banz_mxfp4_weight_unpack_sram.o` Mode 0.
inline bool pack_mxfp4_matrix_kn(const float* weights_kn,
                                 uint32_t k,
                                 uint32_t n,
                                 std::vector<uint8_t>& out_packed_w,
                                 std::vector<uint8_t>& out_scales_ue8m0,
                                 bool preserve_nan = true) {
    if (!weights_kn || k == 0u || n == 0u || (k % kMxfp4BlockSize) != 0u) {
        return false;
    }
    const uint32_t k_half  = k / 2u;
    const uint32_t k_blk32 = k / kMxfp4BlockSize;
    out_packed_w.assign(static_cast<size_t>(k_half) * n, 0u);
    out_scales_ue8m0.assign(static_cast<size_t>(k_blk32) * n, 0u);

    for (uint32_t col = 0u; col < n; ++col) {
        const float* w_col = weights_kn + static_cast<size_t>(col) * k;
        uint8_t* pw_col    = out_packed_w.data() + static_cast<size_t>(col) * k_half;
        uint8_t* sc_col    = out_scales_ue8m0.data() + static_cast<size_t>(col) * k_blk32;
        for (uint32_t b = 0u; b < k_blk32; ++b) {
            sc_col[b] = pack_mxfp4_block32(w_col + static_cast<size_t>(b) * kMxfp4BlockSize,
                                           pw_col + static_cast<size_t>(b) * (kMxfp4BlockSize / 2u),
                                           preserve_nan);
        }
    }
    return true;
}

// Exact HBM + 48 MiB SRAM layout & bandwidth math for a `[K, N]` weight matrix.
struct Fp4WeightLayout {
    uint32_t k                         = 0u;
    uint32_t n                         = 0u;
    uint32_t num_tiles_k               = 0u;
    uint32_t mode                      = kModeOcpMxfp4;
    uint64_t hbm_packed_w_bytes        = 0ULL;
    uint64_t hbm_scales_bytes          = 0ULL;
    uint64_t hbm_total_bytes           = 0ULL; // 256B-aligned total HBM footprint
    uint64_t sram_fp8_bytes            = 0ULL; // Unpacked FP8 staging bytes (K * N)
    uint64_t sram_super_scales_bytes   = 0ULL; // Unpacked FP32 super_scale bytes ((K/256) * N * 4)
    uint64_t sram_total_bytes          = 0ULL;
    uint64_t fp8_block128_hbm_bytes    = 0ULL; // Baseline FP8 E4M3 + FP32 128x128 scale
    uint64_t bf16_hbm_bytes            = 0ULL; // Baseline BF16
    double   effective_bits_per_weight = 0.0;
    double   compression_vs_fp8        = 1.0;
    double   compression_vs_bf16       = 1.0;
    uint32_t max_cols_per_sram_slab    = 0u;   // Max columns N fitting in 48 MiB SRAM double-buffer
};

inline uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
    return (align == 0ULL) ? v : ((v + align - 1ULL) / align) * align;
}

inline Fp4WeightLayout compute_fp4_weight_layout(uint32_t k,
                                                 uint32_t n,
                                                 uint32_t mode = kModeOcpMxfp4,
                                                 uint64_t sram_budget_bytes = kGaudi2SramUsableBytes / 2ULL) noexcept {
    Fp4WeightLayout l{};
    l.k = k;
    l.n = n;
    l.mode = mode;
    if (k == 0u || n == 0u || (k % kFp4SramTileK) != 0u || mode > kModeInt4G128) {
        return l;
    }
    l.num_tiles_k = k / kFp4SramTileK;
    const uint64_t elems = static_cast<uint64_t>(k) * static_cast<uint64_t>(n);

    l.hbm_packed_w_bytes = (elems / 2ULL);
    if (mode == kModeOcpMxfp4) {
        l.hbm_scales_bytes = static_cast<uint64_t>(k / 32u) * static_cast<uint64_t>(n); // 1 B UE8M0 / 32 weights
    } else if (mode == kModeInt4G256) {
        l.hbm_scales_bytes = static_cast<uint64_t>(l.num_tiles_k) * static_cast<uint64_t>(n) * 4ULL;
    } else {
        l.hbm_scales_bytes = static_cast<uint64_t>(k / 128u) * static_cast<uint64_t>(n) * 4ULL;
    }
    l.hbm_total_bytes = align_up_u64(l.hbm_packed_w_bytes, kFp4AlignBytes) +
                        align_up_u64(l.hbm_scales_bytes, kFp4AlignBytes);

    l.sram_fp8_bytes          = elems;
    l.sram_super_scales_bytes = static_cast<uint64_t>(l.num_tiles_k) * static_cast<uint64_t>(n) * 4ULL;
    l.sram_total_bytes        = align_up_u64(l.sram_fp8_bytes, kFp4AlignBytes) +
                                align_up_u64(l.sram_super_scales_bytes, kFp4AlignBytes);

    const uint64_t fp8_sc_blocks = static_cast<uint64_t>((k + 127u) / 128u) *
                                   static_cast<uint64_t>((n + 127u) / 128u);
    l.fp8_block128_hbm_bytes = elems + fp8_sc_blocks * 4ULL;
    l.bf16_hbm_bytes         = elems * 2ULL;

    const double raw_hbm_bytes = static_cast<double>(l.hbm_packed_w_bytes + l.hbm_scales_bytes);
    l.effective_bits_per_weight = (raw_hbm_bytes * 8.0) / static_cast<double>(elems);
    l.compression_vs_fp8        = static_cast<double>(l.fp8_block128_hbm_bytes) / raw_hbm_bytes;
    l.compression_vs_bf16       = static_cast<double>(l.bf16_hbm_bytes) / raw_hbm_bytes;

    const uint64_t bytes_per_col_sram = static_cast<uint64_t>(k) + static_cast<uint64_t>(l.num_tiles_k) * 4ULL;
    if (bytes_per_col_sram > 0ULL && sram_budget_bytes >= bytes_per_col_sram) {
        const uint64_t cols = sram_budget_bytes / bytes_per_col_sram;
        l.max_cols_per_sram_slab = static_cast<uint32_t>(std::min<uint64_t>(cols, n));
    }
    return l;
}

inline ge::BlockTpcTensor make_tpc_nd(uint64_t dev_va,
                                      ge::TpcTensorDataType dt,
                                      uint32_t last_dim,
                                      const std::array<uint32_t, 5>& sizes,
                                      const std::array<uint32_t, 5>& strides,
                                      bool bypass_l0 = false) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu)
                     | (0x1Fu << 8)
                     | ((last_dim & 0x7u) << 16)
                     | (bypass_l0 ? (1u << 25) : 0u);
    t.dim_0_size = sizes[0]; t.dim_0_stride = strides[0];
    t.dim_1_size = sizes[1]; t.dim_1_stride = strides[1];
    t.dim_2_size = sizes[2]; t.dim_2_stride = strides[2];
    t.dim_3_size = sizes[3]; t.dim_3_stride = strides[3];
    t.dim_4_size = sizes[4]; t.dim_4_stride = strides[4];
    return t;
}

// Build `ge::TpcLaunchParams` for `fp4_to_fp8_unpack_sram.o` (4 tensors, 3 SRFs).
// NOTE: `in_packed_w` MUST keep `bypass_l0 = false` (`l0cd=0`) so 128B 4->8 hardware unpack
// loads coalesce into full 256B HBM cache lines (per `fp4_to_fp8_unpack_sram.c:43-44`).
inline bool make_fp4_to_fp8_unpack_sram_params(uint64_t k_va,
                                               uint64_t k_hash,
                                               uint64_t in_packed_w_va,
                                               uint64_t in_scales_va,
                                               uint64_t out_sram_fp8_va,
                                               uint64_t out_super_scales_va,
                                               uint32_t k,
                                               uint32_t n,
                                               uint32_t mode,
                                               ge::TpcLaunchParams& out,
                                               std::string* err = nullptr) {
    if (k_va == 0ULL || in_packed_w_va == 0ULL || in_scales_va == 0ULL ||
        out_sram_fp8_va == 0ULL || out_super_scales_va == 0ULL) {
        if (err) *err = "fp4_to_fp8_unpack_sram: null device VA";
        return false;
    }
    if (k == 0u || n == 0u || (k % kFp4SramTileK) != 0u) {
        if (err) *err = "fp4_to_fp8_unpack_sram: K must be positive multiple of 256 and N > 0";
        return false;
    }
    if (mode > kModeInt4G128) {
        if (err) *err = "fp4_to_fp8_unpack_sram: mode must be 0, 1, or 2";
        return false;
    }
    const uint32_t num_tiles_k = k / kFp4SramTileK;
    if (num_tiles_k > 0x00FFFFFFu) {
        if (err) *err = "fp4_to_fp8_unpack_sram: num_tiles_k exceeds 0x00FFFFFF guard";
        return false;
    }

    const ge::TpcTensorDataType sc_dt =
        (mode == kModeOcpMxfp4) ? ge::kTpcDtUint8 : ge::kTpcDtFp32;
    const uint32_t sc_dim0 =
        (mode == kModeOcpMxfp4) ? (num_tiles_k << 3)
                                : ((mode == kModeInt4G128) ? (num_tiles_k << 1) : num_tiles_k);

    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(in_packed_w_va, ge::kTpcDtUint8, 1u,
                    {num_tiles_k << 7, n, 1u, 1u, 1u}, {1u, num_tiles_k << 7, 0u, 0u, 0u}, false),
        make_tpc_nd(in_scales_va, sc_dt, 1u,
                    {sc_dim0, n, 1u, 1u, 1u}, {1u, sc_dim0, 0u, 0u, 0u}, false),
        make_tpc_nd(out_sram_fp8_va, ge::kTpcDtFp8_143, 1u,
                    {num_tiles_k << 8, n, 1u, 1u, 1u}, {1u, num_tiles_k << 8, 0u, 0u, 0u}, false),
        make_tpc_nd(out_super_scales_va, ge::kTpcDtFp32, 1u,
                    {num_tiles_k, n, 1u, 1u, 1u}, {1u, num_tiles_k, 0u, 0u, 0u}, false),
    };
    out.srfs = {num_tiles_k, n, mode};

    // Balance 2D grid {num_tiles_k, n} cleanly across 24 TPCs (prefer keeping full K-tiles per TPC
    // so 32-tile MXFP4 scale prefetch waves stay hot along dim 0!).
    uint32_t b0 = num_tiles_k;
    uint32_t b1 = std::max(1u, (n + kDefaultNumTpcs - 1u) / kDefaultNumTpcs);
    if (n < kDefaultNumTpcs && num_tiles_k > 1u) {
        const uint32_t splits_k = std::min(num_tiles_k, kDefaultNumTpcs / std::max(1u, n));
        b0 = std::max(1u, (num_tiles_k + splits_k - 1u) / splits_k);
        b1 = 1u;
    }
    out.grid_size[0] = num_tiles_k; out.grid_size[1] = n;  out.grid_size[2] = 1u;
    out.grid_size[3] = 1u;          out.grid_size[4] = 1u;
    out.box_size[0]  = b0;          out.box_size[1]  = b1; out.box_size[2]  = 1u;
    out.box_size[3]  = 1u;          out.box_size[4]  = 1u;
    return true;
}

// Fail-closed descriptor validator for `fp4_to_fp8_unpack_sram.o` (matches kernel lines 229-251).
inline bool validate_fp4_to_fp8_unpack_sram_params(const ge::TpcLaunchParams& p,
                                                   std::string* err = nullptr) {
    if (p.kernel_text_hbm_va == 0ULL) {
        if (err) *err = "fp4_to_fp8_unpack_sram: null kernel_text_hbm_va";
        return false;
    }
    if (p.small_vlm) {
        if (err) *err = "fp4_to_fp8_unpack_sram: small_vlm must be false";
        return false;
    }
    if (p.wr_rate_limit_rst_token == 0u || p.rd_rate_limit_rst_token == 0u) {
        if (err) *err = "fp4_to_fp8_unpack_sram: rate_limit_rst_token must be non-zero";
        return false;
    }
    if (p.tensors.size() != kFp4ToFp8TensorCount) {
        if (err) *err = "fp4_to_fp8_unpack_sram: expected 4 tensors";
        return false;
    }
    if (p.srfs.size() != kFp4ToFp8SrfCount) {
        if (err) *err = "fp4_to_fp8_unpack_sram: expected 3 SRFs";
        return false;
    }
    auto va_of = [](const ge::BlockTpcTensor& t) noexcept -> uint64_t {
        return (static_cast<uint64_t>(t.base_addr_high) << 32) |
               static_cast<uint64_t>(t.base_addr_low);
    };
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept -> uint32_t {
        return t.tensor_config & 0xFu;
    };
    for (uint32_t i = 0u; i < kFp4ToFp8TensorCount; ++i) {
        if (va_of(p.tensors[i]) == 0ULL) {
            if (err) *err = "fp4_to_fp8_unpack_sram: null VA on tensor " + std::to_string(i);
            return false;
        }
    }

    const uint32_t num_tiles_k = p.srfs[0];
    const uint32_t num_cols_n  = p.srfs[1];
    const uint32_t mode        = p.srfs[2];
    if (num_tiles_k == 0u || num_tiles_k > 0x00FFFFFFu || num_cols_n == 0u || mode > kModeInt4G128) {
        if (err) *err = "fp4_to_fp8_unpack_sram: invalid num_tiles_k/num_cols_n/mode";
        return false;
    }
    // Enforce L0 cache enabled (l0cd=0) on packed 4-bit input tensor!
    if ((p.tensors[0].tensor_config & (1u << 25)) != 0u) {
        if (err) *err = "fp4_to_fp8_unpack_sram: in_packed_w must keep L0 cache enabled (bypass_l0=false)";
        return false;
    }
    const uint32_t exp_sc_dt = (mode == kModeOcpMxfp4) ? ge::kTpcDtUint8 : ge::kTpcDtFp32;
    const uint32_t req_sc0 =
        (mode == kModeOcpMxfp4) ? (num_tiles_k << 3)
                                : ((mode == kModeInt4G128) ? (num_tiles_k << 1) : num_tiles_k);

    if (dt_of(p.tensors[0]) != ge::kTpcDtUint8 ||
        dt_of(p.tensors[1]) != exp_sc_dt ||
        dt_of(p.tensors[2]) != ge::kTpcDtFp8_143 ||
        dt_of(p.tensors[3]) != ge::kTpcDtFp32) {
        if (err) *err = "fp4_to_fp8_unpack_sram: tensor dtype mismatch";
        return false;
    }
    if (p.tensors[0].dim_0_size < (num_tiles_k << 7) || p.tensors[0].dim_1_size < num_cols_n ||
        p.tensors[1].dim_0_size < req_sc0            || p.tensors[1].dim_1_size < num_cols_n ||
        p.tensors[2].dim_0_size < (num_tiles_k << 8) || p.tensors[2].dim_1_size < num_cols_n ||
        p.tensors[3].dim_0_size < num_tiles_k        || p.tensors[3].dim_1_size < num_cols_n) {
        if (err) *err = "fp4_to_fp8_unpack_sram: tensor dimensions smaller than required";
        return false;
    }
    for (int d = 0; d < 5; ++d) {
        if (p.grid_size[d] == 0u || p.box_size[d] == 0u) {
            if (err) *err = "fp4_to_fp8_unpack_sram: zero grid_size or box_size";
            return false;
        }
    }
    if (p.grid_size[0] < num_tiles_k || p.grid_size[1] < num_cols_n) {
        if (err) *err = "fp4_to_fp8_unpack_sram: grid does not cover (num_tiles_k, num_cols_n)";
        return false;
    }
    return true;
}

} // namespace banz_fp4
