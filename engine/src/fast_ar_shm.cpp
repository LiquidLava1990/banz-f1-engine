#include "banz/fast_ar_shm.hpp"
#include <cstring>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ge {

float FastArShmReducer::bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t FastArShmReducer::f32_to_bf16_rne(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    // Preserve NaN payload cleanly
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    // Round-to-nearest-even bias
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

void FastArShmReducer::sum_bf16_n(const uint16_t* const* rank_ptrs,
                                  uint32_t world_size,
                                  size_t numel,
                                  uint16_t* out) noexcept {
    if (!rank_ptrs || !out || world_size == 0u || numel == 0u) return;

    size_t i = 0;
#if defined(__AVX512F__)
    // Vectorized 16-wide FP32 accumulation in canonical rank order [0..world_size-1]
    const __m512i c_7fff    = _mm512_set1_epi32(0x7FFF);
    const __m512i c_one     = _mm512_set1_epi32(1);
    const __m512i c_abs     = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i c_inf     = _mm512_set1_epi32(0x7F800000);
    const __m512i c_qnan_bf = _mm512_set1_epi32(0x0040);
    for (; i + 16u <= numel; i += 16u) {
        __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rank_ptrs[0] + i));
        __m512 acc = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw0), 16));
        for (uint32_t r = 1u; r < world_size; ++r) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rank_ptrs[r] + i));
            __m512 val = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
            acc = _mm512_add_ps(acc, val);
        }
        __m512i bits = _mm512_castps_si512(acc);
        __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), c_one);
        __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, _mm512_add_epi32(c_7fff, lsb)), 16);
        // Preserve NaN payloads cleanly without 0x7FFFFFFF + 0x8000 wraparound to -0.0.
        __mmask16 is_nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(bits, c_abs), c_inf);
        __m512i nan_bf = _mm512_or_si512(_mm512_srli_epi32(bits, 16), c_qnan_bf);
        __m512i res = _mm512_mask_blend_epi32(is_nan, rounded, nan_bf);
        __m256i packed = _mm512_cvtepi32_epi16(res);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), packed);
    }
#endif
    for (; i < numel; ++i) {
        float acc = bf16_to_f32(rank_ptrs[0][i]);
        for (uint32_t r = 1u; r < world_size; ++r) {
            acc += bf16_to_f32(rank_ptrs[r][i]);
        }
        out[i] = f32_to_bf16_rne(acc);
    }
}

} // namespace ge
