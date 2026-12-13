// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace ge {
// SRAM dequantization reads scales in physical weight order. Keep a separate
// compact view for it so decode can still use the original block indices.
inline void transpose_expert_scales(std::span<const uint32_t> src,
                                    std::span<uint32_t> dst,
                                    uint32_t rows, uint32_t cols) {
    if (!rows || !cols || rows%128 || cols%128)
        throw std::invalid_argument("Expected complete 128 by 128 weight blocks");
    const size_t nr=rows/128, nc=cols/128;
    if (src.size()!=uint64_t(nr)*nc || dst.size()!=src.size())
        throw std::invalid_argument("Wrong FP32 scale extent");
    const auto a=reinterpret_cast<uintptr_t>(src.data());
    const auto b=reinterpret_cast<uintptr_t>(dst.data());
    if ((a>b?a-b:b-a)<src.size_bytes())
        throw std::invalid_argument("Overlapping scale buffers");
    for (size_t r=0;r<nr;++r)
        for (size_t c=0;c<nc;++c)
            dst[c*nr+r]=src[r*nc+c];
}

// Loader staging for one complete FP8 expert matrix. Strides between
// experts and block scales belong to the caller and are never transposed.
// Reverse by exchanging rows and columns. Source and output cannot alias.
inline void transpose_expert_fp8(std::span<const uint8_t> src, std::span<uint8_t> dst,
                                 uint32_t rows, uint32_t cols) {
    const uint64_t bytes=uint64_t(rows)*cols;
    if (!bytes || src.size()!=bytes || dst.size()!=bytes)
        throw std::invalid_argument("Wrong FP8 expert extent");
    const auto a=reinterpret_cast<uintptr_t>(src.data());
    const auto b=reinterpret_cast<uintptr_t>(dst.data());
    if ((a>b?a-b:b-a)<bytes)
        throw std::invalid_argument("Overlapping FP8 expert buffers");
#if defined(__SSE2__) || defined(_M_X64)
    if (rows%16==0 && cols%16==0) {
        // A 16 by 16 butterfly transposes bytes without converting FP8.
        // Write four consecutive chunks per destination cache line.
        for (size_t r=0;r<rows;r+=64)
            for (size_t j=0;j<cols;j+=16)
                for (size_t i=r;i<std::min<size_t>(r+64,rows);i+=16) {
                    __m128i x[16],y[16];
                    for (unsigned k=0;k<16;++k)
                        x[k]=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src.data()+(i+k)*cols+j));
                    for (unsigned k=0;k<16;k+=2) {
                        y[k]=_mm_unpacklo_epi8(x[k],x[k+1]);
                        y[k+1]=_mm_unpackhi_epi8(x[k],x[k+1]);
                    }
                    for (unsigned k=0;k<16;k+=4) for (unsigned a=0;a<2;++a) {
                        x[k+2*a]=_mm_unpacklo_epi16(y[k+a],y[k+a+2]);
                        x[k+2*a+1]=_mm_unpackhi_epi16(y[k+a],y[k+a+2]);
                    }
                    for (unsigned k=0;k<16;k+=8) for (unsigned a=0;a<4;++a) {
                        y[k+2*a]=_mm_unpacklo_epi32(x[k+a],x[k+a+4]);
                        y[k+2*a+1]=_mm_unpackhi_epi32(x[k+a],x[k+a+4]);
                    }
                    for (unsigned k=0;k<8;++k) {
                        auto* out=dst.data()+(j+2*k)*rows+i;
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(out),_mm_unpacklo_epi64(y[k],y[k+8]));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(out+rows),_mm_unpackhi_epi64(y[k],y[k+8]));
                    }
                }
        return;
    }
#endif
    // Stay within a small set of source cache lines for the strided read.
    for (size_t r=0;r<rows;r+=32)
        for (size_t j=0;j<cols;j+=64)
            for (size_t c=j;c<std::min<size_t>(j+64,cols);++c)
                for (size_t i=r;i<std::min<size_t>(r+32,rows);++i)
                    dst[c*rows+i]=src[i*cols+c];
}
} // namespace ge
