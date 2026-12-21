// SPDX-License-Identifier: Apache-2.0
#pragma once
// Fast SIMD-accelerated per-rank logits D2H readback, argmax, and top-K reduction for DeepSeek V4.1 TP4.
//
// Why this exists:
//   1. `banz_dsv41_runner` is compiled without `-march=native` / `-mavx2` / `-mavx512f`, so compile-time
//      `#if defined(__AVX2__)` guards in `scan_topk64_shard` / `scan_argmax_shard` / `extract_rank_mtp_topk_rows`
//      compile out to scalar loops. Runtime ISA dispatch via `__attribute__((target("avx512f")))` and
//      `__attribute__((target("avx2")))` enables full 16-wide AVX-512F ZMM scans regardless of global flags.
//   2. Naive single-pass min-heap top-64 does ~400 `pop_heap` + `push_heap` pairs per row (~38,400 pairs at b=96)
//      and tests `x >= min_val` even though strictly ascending index traversal only admits `x > min_val` once full.
//      Two-pass block-max thresholding computes 256-float block maxima in a branchless AVX-512 pass, derives a
//      mathematically exact lower bound `T` (the k-th largest block max), skips all blocks with `bmax < T` (~50%+
//      of the vocab), and maintains a single-sift-down min-heap with strict `_CMP_GT_OQ` once filled (~25 updates
//      instead of ~400).
//   3. For multi-row decode batches (e.g. b=96 = 11.84 MiB/rank), double-buffered chunked async PDMA
//      (`submit_pdma_async` + `wait_pdma_cg`) over the two halves of `TapWbBuf` streams >= 1 MiB throughput-mode
//      chunks so CPU AVX-512 scanning overlaps 100% with PCIe D2H DMA and never falls back to page-faulting heap
//      buffers even if `total_bytes > tap_wb.bytes`.
//
// Controls:
//   - BANZ_DSV41_FAST_LOGITS_PIPE       : 1 (default) enables double-buffered async PDMA pipelining; 0 disables.
//   - BANZ_DSV41_FAST_LOGITS_CHUNK_ROWS : 0 (default auto, >= 1.5 MiB throughput chunks); 1..128 explicit override.

#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace banz::dsv41::fast_logits {

inline bool fast_logits_pipe_enabled() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_FAST_LOGITS_PIPE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline size_t fast_logits_chunk_rows_override() noexcept {
    static const size_t ov = []() noexcept -> size_t {
        const char* v = std::getenv("BANZ_DSV41_FAST_LOGITS_CHUNK_ROWS");
        if (v == nullptr || v[0] == '\0') return 0u;
        char* endp = nullptr;
        const unsigned long parsed = std::strtoul(v, &endp, 10);
        if (endp == v || *endp != '\0' || parsed == 0ul) return 0u;
        return static_cast<size_t>(std::min<unsigned long>(parsed, 128ul));
    }();
    return ov;
}

namespace detail {

// Min-heap predicate: `a` is strictly better than `b` iff higher val, or equal val with lower id.
// Thus `better(a, b) == true` means `b` belongs closer to the min-heap root (`h[0]` is the worst element).
template <typename CandT>
inline bool cand_worse(const CandT& a, const CandT& b) noexcept {
    return a.val < b.val || (a.val == b.val && a.id > b.id);
}

template <typename CandT>
inline void sift_down(CandT* h, size_t n, size_t idx) noexcept {
    const CandT cur = h[idx];
    const size_t half = n >> 1u;
    while (idx < half) {
        size_t child = (idx << 1u) + 1u;
        const size_t right = child + 1u;
        if (right < n && cand_worse(h[right], h[child])) {
            child = right;
        }
        if (!cand_worse(h[child], cur)) break;
        h[idx] = h[child];
        idx = child;
    }
    h[idx] = cur;
}

template <typename CandT>
inline void make_min_heap(CandT* h, size_t n) noexcept {
    if (n <= 1u) return;
    for (size_t i = n >> 1u; i-- > 0u;) {
        sift_down(h, n, i);
    }
}

template <typename CandT>
inline void heap_replace_root(CandT* h, size_t n, float val, int32_t id) noexcept {
    h[0] = CandT{val, id};
    sift_down(h, n, 0u);
}

inline bool accept_val(float x, bool reject_inf) noexcept {
    return reject_inf ? std::isfinite(x) : !std::isnan(x);
}

// Scalar exact top-K scan over `p[0..n-1]`, preserving exact `(val desc, id asc)` tie-breaking.
template <typename CandT>
inline uint32_t scan_topk_scalar(const float* p, size_t n, uint32_t k, CandT* h, bool reject_inf) noexcept {
    size_t sz = 0u;
    size_t i  = 0u;
    for (; i < n && sz < k; ++i) {
        const float x = p[i];
        if (!accept_val(x, reject_inf)) continue;
        h[sz++] = CandT{x, static_cast<int32_t>(i)};
    }
    if (sz == k && i < n) {
        make_min_heap(h, sz);
        float min_val = h[0].val;
        for (; i < n; ++i) {
            const float x = p[i];
            // Strictly ascending index order guarantees `i > h[0].id`, so only `x > min_val` can enter.
            if (!(x > min_val)) continue;
            if (reject_inf && !std::isfinite(x)) continue;
            heap_replace_root(h, sz, x, static_cast<int32_t>(i));
            min_val = h[0].val;
        }
    }
    return static_cast<uint32_t>(sz);
}

inline void scan_argmax_scalar(const float* p, size_t n, float& out_best_val,
                               int32_t& out_best_local_id, bool& out_any_nan) noexcept {
    float   best    = -std::numeric_limits<float>::infinity();
    int32_t best_id = -1;
    bool    any_nan = false;
    for (size_t i = 0u; i < n; ++i) {
        const float v = p[i];
        if (v <= best) continue;
        if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
            any_nan = true;
            continue;
        }
        if (!std::isfinite(v)) continue;
        best    = v;
        best_id = static_cast<int32_t>(i);
    }
    out_best_val      = best;
    out_best_local_id = best_id;
    out_any_nan       = any_nan;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx512f")))
inline void scan_argmax_avx512(const float* p, size_t n, float& out_best_val,
                               int32_t& out_best_local_id, bool& out_any_nan) noexcept {
    float   best    = -std::numeric_limits<float>::infinity();
    int32_t best_id = -1;
    bool    any_nan = false;
    size_t  i       = 0u;
    __m512  vbest   = _mm512_set1_ps(best);

    for (; i + 64u <= n; i += 64u) {
        const __mmask16 m0 = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + i), vbest, _CMP_LE_OQ);
        const __mmask16 m1 = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 16u), vbest, _CMP_LE_OQ);
        const __mmask16 m2 = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 32u), vbest, _CMP_LE_OQ);
        const __mmask16 m3 = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 48u), vbest, _CMP_LE_OQ);
        if ((m0 & m1 & m2 & m3) == static_cast<__mmask16>(0xFFFFu)) continue;
        const __mmask16 masks[4] = {m0, m1, m2, m3};
        for (size_t g = 0u; g < 4u; ++g) {
            uint32_t bad = static_cast<uint32_t>(~masks[g]) & 0xFFFFu;
            while (bad != 0u) {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(bad));
                bad &= (bad - 1u);
                const size_t idx = i + g * 16u + lane;
                const float  v   = p[idx];
                if (v <= best) continue;
                if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
                    any_nan = true;
                    continue;
                }
                if (!std::isfinite(v)) continue;
                best    = v;
                best_id = static_cast<int32_t>(idx);
                vbest   = _mm512_set1_ps(best);
            }
        }
    }
    for (; i + 16u <= n; i += 16u) {
        const __mmask16 m = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + i), vbest, _CMP_LE_OQ);
        uint32_t bad = static_cast<uint32_t>(~m) & 0xFFFFu;
        while (bad != 0u) {
            const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(bad));
            bad &= (bad - 1u);
            const size_t idx = i + lane;
            const float  v   = p[idx];
            if (v <= best) continue;
            if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
                any_nan = true;
                continue;
            }
            if (!std::isfinite(v)) continue;
            best    = v;
            best_id = static_cast<int32_t>(idx);
            vbest   = _mm512_set1_ps(best);
        }
    }
    for (; i < n; ++i) {
        const float v = p[i];
        if (v <= best) continue;
        if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
            any_nan = true;
            continue;
        }
        if (!std::isfinite(v)) continue;
        best    = v;
        best_id = static_cast<int32_t>(i);
    }
    out_best_val      = best;
    out_best_local_id = best_id;
    out_any_nan       = any_nan;
}

__attribute__((target("avx2")))
inline void scan_argmax_avx2(const float* p, size_t n, float& out_best_val,
                             int32_t& out_best_local_id, bool& out_any_nan) noexcept {
    float   best    = -std::numeric_limits<float>::infinity();
    int32_t best_id = -1;
    bool    any_nan = false;
    size_t  i       = 0u;
    __m256  vbest   = _mm256_set1_ps(best);

    for (; i + 32u <= n; i += 32u) {
        const int m0 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + i), vbest, _CMP_LE_OQ));
        const int m1 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + i + 8u), vbest, _CMP_LE_OQ));
        const int m2 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + i + 16u), vbest, _CMP_LE_OQ));
        const int m3 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + i + 24u), vbest, _CMP_LE_OQ));
        if ((m0 & m1 & m2 & m3) == 0xFF) continue;
        const int masks[4] = {m0, m1, m2, m3};
        for (size_t g = 0u; g < 4u; ++g) {
            uint32_t bad = static_cast<uint32_t>(~masks[g]) & 0xFFu;
            while (bad != 0u) {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(bad));
                bad &= (bad - 1u);
                const size_t idx = i + g * 8u + lane;
                const float  v   = p[idx];
                if (v <= best) continue;
                if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
                    any_nan = true;
                    continue;
                }
                if (!std::isfinite(v)) continue;
                best    = v;
                best_id = static_cast<int32_t>(idx);
                vbest   = _mm256_set1_ps(best);
            }
        }
    }
    for (; i + 8u <= n; i += 8u) {
        const int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + i), vbest, _CMP_LE_OQ));
        uint32_t bad = static_cast<uint32_t>(~m) & 0xFFu;
        while (bad != 0u) {
            const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(bad));
            bad &= (bad - 1u);
            const size_t idx = i + lane;
            const float  v   = p[idx];
            if (v <= best) continue;
            if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
                any_nan = true;
                continue;
            }
            if (!std::isfinite(v)) continue;
            best    = v;
            best_id = static_cast<int32_t>(idx);
            vbest   = _mm256_set1_ps(best);
        }
    }
    for (; i < n; ++i) {
        const float v = p[i];
        if (v <= best) continue;
        if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
            any_nan = true;
            continue;
        }
        if (!std::isfinite(v)) continue;
        best    = v;
        best_id = static_cast<int32_t>(i);
    }
    out_best_val      = best;
    out_best_local_id = best_id;
    out_any_nan       = any_nan;
}

// Single-pass AVX-512F sift-down top-K fallback (for small `n`, large `k`, or degenerate non-finite threshold).
template <typename CandT>
__attribute__((target("avx512f")))
inline uint32_t scan_topk_single_avx512(const float* p, size_t n, uint32_t k, CandT* h, bool reject_inf) noexcept {
    size_t sz = 0u;
    size_t i  = 0u;
    for (; i < n && sz < k; ++i) {
        const float x = p[i];
        if (!accept_val(x, reject_inf)) continue;
        h[sz++] = CandT{x, static_cast<int32_t>(i)};
    }
    if (sz == k && i < n) {
        make_min_heap(h, sz);
        float  min_val = h[0].val;
        __m512 vmin    = _mm512_set1_ps(min_val);
        for (; i + 16u <= n; i += 16u) {
            const __m512 v = _mm512_loadu_ps(p + i);
            uint32_t mask = static_cast<uint32_t>(_mm512_cmp_ps_mask(v, vmin, _CMP_GT_OQ));
            while (mask != 0u) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const size_t idx = i + bit;
                const float  x   = p[idx];
                if (!(x > min_val)) continue;
                if (reject_inf && !std::isfinite(x)) continue;
                heap_replace_root(h, sz, x, static_cast<int32_t>(idx));
                min_val = h[0].val;
                vmin    = _mm512_set1_ps(min_val);
            }
        }
        for (; i < n; ++i) {
            const float x = p[i];
            if (!(x > min_val)) continue;
            if (reject_inf && !std::isfinite(x)) continue;
            heap_replace_root(h, sz, x, static_cast<int32_t>(i));
            min_val = h[0].val;
        }
    }
    return static_cast<uint32_t>(sz);
}

// Exact finite-only AVX-512F block max fallback (only entered if a block actually contains `+inf`).
__attribute__((target("avx512f")))
inline float block_max_finite_slow_avx512(const float* p, size_t len) noexcept {
    const __m512  vneginf   = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    const __m512i vabs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i vinf_bits = _mm512_set1_epi32(0x7F800000);
    __m512        m0        = vneginf;
    __m512        m1        = vneginf;
    __m512        m2        = vneginf;
    __m512        m3        = vneginf;
    size_t        i         = 0u;
    for (; i + 64u <= len; i += 64u) {
        const __m512    x0 = _mm512_loadu_ps(p + i);
        const __m512    x1 = _mm512_loadu_ps(p + i + 16u);
        const __m512    x2 = _mm512_loadu_ps(p + i + 32u);
        const __m512    x3 = _mm512_loadu_ps(p + i + 48u);
        const __mmask16 f0 = _mm512_cmpgt_epi32_mask(vinf_bits, _mm512_and_si512(_mm512_castps_si512(x0), vabs_mask));
        const __mmask16 f1 = _mm512_cmpgt_epi32_mask(vinf_bits, _mm512_and_si512(_mm512_castps_si512(x1), vabs_mask));
        const __mmask16 f2 = _mm512_cmpgt_epi32_mask(vinf_bits, _mm512_and_si512(_mm512_castps_si512(x2), vabs_mask));
        const __mmask16 f3 = _mm512_cmpgt_epi32_mask(vinf_bits, _mm512_and_si512(_mm512_castps_si512(x3), vabs_mask));
        m0                 = _mm512_mask_max_ps(m0, f0, x0, m0);
        m1                 = _mm512_mask_max_ps(m1, f1, x1, m1);
        m2                 = _mm512_mask_max_ps(m2, f2, x2, m2);
        m3                 = _mm512_mask_max_ps(m3, f3, x3, m3);
    }
    m0 = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
    for (; i + 16u <= len; i += 16u) {
        const __m512    x = _mm512_loadu_ps(p + i);
        const __mmask16 f = _mm512_cmpgt_epi32_mask(vinf_bits, _mm512_and_si512(_mm512_castps_si512(x), vabs_mask));
        m0                = _mm512_mask_max_ps(m0, f, x, m0);
    }
    float res = _mm512_reduce_max_ps(m0);
    for (; i < len; ++i) {
        const float x = p[i];
        if (std::isfinite(x) && x > res) res = x;
    }
    return res;
}

// Compute max of non-NaN (and optionally finite-only) elements in `p[0..len-1]`, returning `-inf` if none.
// Relies on x86 VMAXPS(a, b) = (a > b) ? a : b so NaN and -inf in `a` leave `b` untouched; when `reject_inf`
// is true, only a rare block containing `+inf` falls back to `block_max_finite_slow_avx512` (100% bit-exact).
__attribute__((target("avx512f")))
inline float block_max_avx512(const float* p, size_t len, bool reject_inf) noexcept {
    const __m512 vneginf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    __m512 m0 = vneginf;
    __m512 m1 = vneginf;
    __m512 m2 = vneginf;
    __m512 m3 = vneginf;
    size_t i  = 0u;
    for (; i + 64u <= len; i += 64u) {
        m0 = _mm512_max_ps(_mm512_loadu_ps(p + i), m0);
        m1 = _mm512_max_ps(_mm512_loadu_ps(p + i + 16u), m1);
        m2 = _mm512_max_ps(_mm512_loadu_ps(p + i + 32u), m2);
        m3 = _mm512_max_ps(_mm512_loadu_ps(p + i + 48u), m3);
    }
    m0 = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
    for (; i + 16u <= len; i += 16u) {
        m0 = _mm512_max_ps(_mm512_loadu_ps(p + i), m0);
    }
    float res = _mm512_reduce_max_ps(m0);
    if (reject_inf && __builtin_expect(std::isinf(res) && res > 0.0f, 0)) {
        return block_max_finite_slow_avx512(p, len);
    }
    for (; i < len; ++i) {
        const float x = p[i];
        if (accept_val(x, reject_inf) && x > res) res = x;
    }
    return res;
}

// Two-pass block-max thresholded AVX-512F top-K scan (100% mathematically exact).
// Theorem: If at least `k` disjoint blocks have `bmax[b] >= T` with finite `T > -inf`, then at least `k`
// accepted elements in `p` are `>= T`. Therefore no element `< T` can ever appear in top-K, so every block
// with `bmax[b] < T` is provably skippable and visiting surviving blocks in strictly ascending index order
// preserves exact `(val desc, id asc)` tie-breaking with strict `_CMP_GT_OQ` once `sz == k`.
template <typename CandT>
__attribute__((target("avx512f")))
inline uint32_t scan_topk_avx512(const float* p, size_t n, uint32_t k, CandT* h, bool reject_inf) noexcept {
    if (k == 0u || n == 0u) return 0u;
    constexpr size_t kMaxBlocks = 256u;
    // Choose block size yielding ~128 blocks (`blk = 256` at n = 32,320 -> 127 blocks: minimizes
    // horizontal `_mm512_reduce_max_ps` + `nth_element` overhead while skipping ~50%+ of blocks).
    if (n < size_t(k) * 8u || k > 128u) {
        return scan_topk_single_avx512(p, n, k, h, reject_inf);
    }
    size_t blk = 256u;
    while (blk < 1024u && ((n + blk - 1u) / blk) > kMaxBlocks) {
        blk <<= 1u;
    }
    while (blk > 64u && ((n + blk - 1u) / blk) < size_t(k) + 32u) {
        blk >>= 1u;
    }
    const size_t n_blk = (n + blk - 1u) / blk;
    if (n_blk <= size_t(k) || n_blk > kMaxBlocks) {
        return scan_topk_single_avx512(p, n, k, h, reject_inf);
    }

    std::array<float, kMaxBlocks> bmax{};
    std::array<float, kMaxBlocks> bmax_sorted{};
    for (size_t b = 0u; b < n_blk; ++b) {
        const size_t off = b * blk;
        const size_t len = std::min(blk, n - off);
        const float  mx  = block_max_avx512(p + off, len, reject_inf);
        bmax[b]          = mx;
        bmax_sorted[b]   = mx;
    }
    std::nth_element(bmax_sorted.begin(), bmax_sorted.begin() + static_cast<std::ptrdiff_t>(k - 1u),
                     bmax_sorted.begin() + static_cast<std::ptrdiff_t>(n_blk),
                     [](float a, float b) noexcept { return a > b; });
    const float thresh_init = bmax_sorted[k - 1u];
    // Degenerate non-finite threshold (`-inf` or `+inf`): fall back cleanly to single-pass AVX-512.
    if (!std::isfinite(thresh_init)) {
        return scan_topk_single_avx512(p, n, k, h, reject_inf);
    }

    size_t sz        = 0u;
    bool   strict_gt = false;
    float  thresh    = thresh_init;
    __m512 vthresh   = _mm512_set1_ps(thresh);

    for (size_t b = 0u; b < n_blk; ++b) {
        const float bm = bmax[b];
        if (strict_gt) {
            if (!(bm > thresh)) continue;
        } else {
            if (!(bm >= thresh)) continue;
        }
        const size_t off = b * blk;
        const size_t end = std::min(off + blk, n);
        size_t i = off;
        if (strict_gt) {
            for (; i + 64u <= end; i += 64u) {
                const __mmask16 m0 = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + i), vthresh, _CMP_GT_OQ);
                const __mmask16 m1 = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 16u), vthresh, _CMP_GT_OQ);
                const __mmask16 m2 = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 32u), vthresh, _CMP_GT_OQ);
                const __mmask16 m3 = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 48u), vthresh, _CMP_GT_OQ);
                if ((m0 | m1 | m2 | m3) == 0u) continue;
                const __mmask16 ms[4] = {m0, m1, m2, m3};
                for (size_t g = 0u; g < 4u; ++g) {
                    uint32_t mask = static_cast<uint32_t>(ms[g]);
                    while (mask != 0u) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
                        mask &= (mask - 1u);
                        const size_t idx = i + g * 16u + bit;
                        const float  x   = p[idx];
                        if (!(x > thresh)) continue;
                        if (reject_inf && !std::isfinite(x)) continue;
                        heap_replace_root(h, sz, x, static_cast<int32_t>(idx));
                        thresh  = h[0].val;
                        vthresh = _mm512_set1_ps(thresh);
                    }
                }
            }
        }
        for (; i + 16u <= end; i += 16u) {
            const __m512 v = _mm512_loadu_ps(p + i);
            uint32_t mask = strict_gt
                                ? static_cast<uint32_t>(_mm512_cmp_ps_mask(v, vthresh, _CMP_GT_OQ))
                                : static_cast<uint32_t>(_mm512_cmp_ps_mask(v, vthresh, _CMP_GE_OQ));
            while (mask != 0u) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const size_t idx = i + bit;
                const float  x   = p[idx];
                if (reject_inf && !std::isfinite(x)) continue;
                if (!strict_gt) {
                    if (!(x >= thresh)) continue;
                    h[sz++] = CandT{x, static_cast<int32_t>(idx)};
                    if (sz == k) {
                        make_min_heap(h, sz);
                        thresh    = h[0].val;
                        vthresh   = _mm512_set1_ps(thresh);
                        strict_gt = true;
                    }
                } else {
                    if (!(x > thresh)) continue;
                    heap_replace_root(h, sz, x, static_cast<int32_t>(idx));
                    thresh  = h[0].val;
                    vthresh = _mm512_set1_ps(thresh);
                }
            }
        }
        for (; i < end; ++i) {
            const float x = p[i];
            if (reject_inf && !std::isfinite(x)) continue;
            if (!strict_gt) {
                if (!(x >= thresh)) continue;
                h[sz++] = CandT{x, static_cast<int32_t>(i)};
                if (sz == k) {
                    make_min_heap(h, sz);
                    thresh    = h[0].val;
                    vthresh   = _mm512_set1_ps(thresh);
                    strict_gt = true;
                }
            } else {
                if (!(x > thresh)) continue;
                heap_replace_root(h, sz, x, static_cast<int32_t>(i));
                thresh  = h[0].val;
                vthresh = _mm512_set1_ps(thresh);
            }
        }
    }
    return static_cast<uint32_t>(sz);
}

// Single-pass AVX2 sift-down top-K fallback.
template <typename CandT>
__attribute__((target("avx2")))
inline uint32_t scan_topk_single_avx2(const float* p, size_t n, uint32_t k, CandT* h, bool reject_inf) noexcept {
    size_t sz = 0u;
    size_t i  = 0u;
    for (; i < n && sz < k; ++i) {
        const float x = p[i];
        if (!accept_val(x, reject_inf)) continue;
        h[sz++] = CandT{x, static_cast<int32_t>(i)};
    }
    if (sz == k && i < n) {
        make_min_heap(h, sz);
        float  min_val = h[0].val;
        __m256 vmin    = _mm256_set1_ps(min_val);
        for (; i + 8u <= n; i += 8u) {
            const __m256 v = _mm256_loadu_ps(p + i);
            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v, vmin, _CMP_GT_OQ)));
            while (mask != 0u) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const size_t idx = i + bit;
                const float  x   = p[idx];
                if (!(x > min_val)) continue;
                if (reject_inf && !std::isfinite(x)) continue;
                heap_replace_root(h, sz, x, static_cast<int32_t>(idx));
                min_val = h[0].val;
                vmin    = _mm256_set1_ps(min_val);
            }
        }
        for (; i < n; ++i) {
            const float x = p[i];
            if (!(x > min_val)) continue;
            if (reject_inf && !std::isfinite(x)) continue;
            heap_replace_root(h, sz, x, static_cast<int32_t>(i));
            min_val = h[0].val;
        }
    }
    return static_cast<uint32_t>(sz);
}

__attribute__((target("avx2")))
inline float block_max_finite_slow_avx2(const float* p, size_t len) noexcept {
    const __m256  vneginf   = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    const __m256i vabs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i vinf_bits = _mm256_set1_epi32(0x7F800000);
    __m256        m0        = vneginf;
    __m256        m1        = vneginf;
    __m256        m2        = vneginf;
    __m256        m3        = vneginf;
    size_t        i         = 0u;
    for (; i + 32u <= len; i += 32u) {
        const __m256  x0 = _mm256_loadu_ps(p + i);
        const __m256  x1 = _mm256_loadu_ps(p + i + 8u);
        const __m256  x2 = _mm256_loadu_ps(p + i + 16u);
        const __m256  x3 = _mm256_loadu_ps(p + i + 24u);
        const __m256i f0 = _mm256_cmpgt_epi32(vinf_bits, _mm256_and_si256(_mm256_castps_si256(x0), vabs_mask));
        const __m256i f1 = _mm256_cmpgt_epi32(vinf_bits, _mm256_and_si256(_mm256_castps_si256(x1), vabs_mask));
        const __m256i f2 = _mm256_cmpgt_epi32(vinf_bits, _mm256_and_si256(_mm256_castps_si256(x2), vabs_mask));
        const __m256i f3 = _mm256_cmpgt_epi32(vinf_bits, _mm256_and_si256(_mm256_castps_si256(x3), vabs_mask));
        m0               = _mm256_max_ps(_mm256_blendv_ps(vneginf, x0, _mm256_castsi256_ps(f0)), m0);
        m1               = _mm256_max_ps(_mm256_blendv_ps(vneginf, x1, _mm256_castsi256_ps(f1)), m1);
        m2               = _mm256_max_ps(_mm256_blendv_ps(vneginf, x2, _mm256_castsi256_ps(f2)), m2);
        m3               = _mm256_max_ps(_mm256_blendv_ps(vneginf, x3, _mm256_castsi256_ps(f3)), m3);
    }
    m0 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
    for (; i + 8u <= len; i += 8u) {
        const __m256  x   = _mm256_loadu_ps(p + i);
        const __m256i fin = _mm256_cmpgt_epi32(vinf_bits, _mm256_and_si256(_mm256_castps_si256(x), vabs_mask));
        m0                = _mm256_max_ps(_mm256_blendv_ps(vneginf, x, _mm256_castsi256_ps(fin)), m0);
    }
    const __m128 hi = _mm256_extractf128_ps(m0, 1);
    const __m128 lo = _mm256_castps256_ps128(m0);
    __m128       v4 = _mm_max_ps(lo, hi);
    v4              = _mm_max_ps(v4, _mm_movehl_ps(v4, v4));
    v4              = _mm_max_ss(v4, _mm_shuffle_ps(v4, v4, 1));
    float res       = _mm_cvtss_f32(v4);
    for (; i < len; ++i) {
        const float x = p[i];
        if (std::isfinite(x) && x > res) res = x;
    }
    return res;
}

__attribute__((target("avx2")))
inline float block_max_avx2(const float* p, size_t len, bool reject_inf) noexcept {
    const __m256 vneginf = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256 m0 = vneginf;
    __m256 m1 = vneginf;
    __m256 m2 = vneginf;
    __m256 m3 = vneginf;
    size_t i  = 0u;
    for (; i + 32u <= len; i += 32u) {
        m0 = _mm256_max_ps(_mm256_loadu_ps(p + i), m0);
        m1 = _mm256_max_ps(_mm256_loadu_ps(p + i + 8u), m1);
        m2 = _mm256_max_ps(_mm256_loadu_ps(p + i + 16u), m2);
        m3 = _mm256_max_ps(_mm256_loadu_ps(p + i + 24u), m3);
    }
    m0 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
    for (; i + 8u <= len; i += 8u) {
        m0 = _mm256_max_ps(_mm256_loadu_ps(p + i), m0);
    }
    const __m128 hi = _mm256_extractf128_ps(m0, 1);
    const __m128 lo = _mm256_castps256_ps128(m0);
    __m128       v4 = _mm_max_ps(lo, hi);
    v4              = _mm_max_ps(v4, _mm_movehl_ps(v4, v4));
    v4              = _mm_max_ss(v4, _mm_shuffle_ps(v4, v4, 1));
    float res       = _mm_cvtss_f32(v4);
    if (reject_inf && __builtin_expect(std::isinf(res) && res > 0.0f, 0)) {
        return block_max_finite_slow_avx2(p, len);
    }
    for (; i < len; ++i) {
        const float x = p[i];
        if (accept_val(x, reject_inf) && x > res) res = x;
    }
    return res;
}

template <typename CandT>
__attribute__((target("avx2")))
inline uint32_t scan_topk_avx2(const float* p, size_t n, uint32_t k, CandT* h, bool reject_inf) noexcept {
    if (k == 0u || n == 0u) return 0u;
    constexpr size_t kMaxBlocks = 256u;
    if (n < size_t(k) * 8u || k > 128u) {
        return scan_topk_single_avx2(p, n, k, h, reject_inf);
    }
    size_t blk = 256u;
    while (blk < 1024u && ((n + blk - 1u) / blk) > kMaxBlocks) {
        blk <<= 1u;
    }
    while (blk > 64u && ((n + blk - 1u) / blk) < size_t(k) + 32u) {
        blk >>= 1u;
    }
    const size_t n_blk = (n + blk - 1u) / blk;
    if (n_blk <= size_t(k) || n_blk > kMaxBlocks) {
        return scan_topk_single_avx2(p, n, k, h, reject_inf);
    }

    std::array<float, kMaxBlocks> bmax{};
    std::array<float, kMaxBlocks> bmax_sorted{};
    for (size_t b = 0u; b < n_blk; ++b) {
        const size_t off = b * blk;
        const size_t len = std::min(blk, n - off);
        const float  mx  = block_max_avx2(p + off, len, reject_inf);
        bmax[b]          = mx;
        bmax_sorted[b]   = mx;
    }
    std::nth_element(bmax_sorted.begin(), bmax_sorted.begin() + static_cast<std::ptrdiff_t>(k - 1u),
                     bmax_sorted.begin() + static_cast<std::ptrdiff_t>(n_blk),
                     [](float a, float b) noexcept { return a > b; });
    const float thresh_init = bmax_sorted[k - 1u];
    if (!std::isfinite(thresh_init)) {
        return scan_topk_single_avx2(p, n, k, h, reject_inf);
    }

    size_t sz        = 0u;
    bool   strict_gt = false;
    float  thresh    = thresh_init;
    __m256 vthresh   = _mm256_set1_ps(thresh);

    for (size_t b = 0u; b < n_blk; ++b) {
        const float bm = bmax[b];
        if (strict_gt) {
            if (!(bm > thresh)) continue;
        } else {
            if (!(bm >= thresh)) continue;
        }
        const size_t off = b * blk;
        const size_t end = std::min(off + blk, n);
        size_t i = off;
        for (; i + 8u <= end; i += 8u) {
            const __m256 v = _mm256_loadu_ps(p + i);
            uint32_t mask = strict_gt
                                ? static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v, vthresh, _CMP_GT_OQ)))
                                : static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v, vthresh, _CMP_GE_OQ)));
            while (mask != 0u) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const size_t idx = i + bit;
                const float  x   = p[idx];
                if (reject_inf && !std::isfinite(x)) continue;
                if (!strict_gt) {
                    if (!(x >= thresh)) continue;
                    h[sz++] = CandT{x, static_cast<int32_t>(idx)};
                    if (sz == k) {
                        make_min_heap(h, sz);
                        thresh    = h[0].val;
                        vthresh   = _mm256_set1_ps(thresh);
                        strict_gt = true;
                    }
                } else {
                    if (!(x > thresh)) continue;
                    heap_replace_root(h, sz, x, static_cast<int32_t>(idx));
                    thresh  = h[0].val;
                    vthresh = _mm256_set1_ps(thresh);
                }
            }
        }
        for (; i < end; ++i) {
            const float x = p[i];
            if (reject_inf && !std::isfinite(x)) continue;
            if (!strict_gt) {
                if (!(x >= thresh)) continue;
                h[sz++] = CandT{x, static_cast<int32_t>(i)};
                if (sz == k) {
                    make_min_heap(h, sz);
                    thresh    = h[0].val;
                    vthresh   = _mm256_set1_ps(thresh);
                    strict_gt = true;
                }
            } else {
                if (!(x > thresh)) continue;
                heap_replace_root(h, sz, x, static_cast<int32_t>(i));
                thresh  = h[0].val;
                vthresh = _mm256_set1_ps(thresh);
            }
        }
    }
    return static_cast<uint32_t>(sz);
}

inline int detected_isa_level() noexcept {
    static const int lvl = []() noexcept -> int {
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    return lvl;
}

#endif // x86_64 gcc/clang

} // namespace detail

// Runtime-dispatched exact argmax over one vocab shard (lowest local ID on ties, fail-closed on NaN/+inf).
inline void scan_argmax_shard_fast(const float* p, size_t n, float& out_best_val,
                                   int32_t& out_best_local_id, bool& out_any_nan) noexcept {
    if (n == 0u || p == nullptr) {
        out_best_val      = -std::numeric_limits<float>::infinity();
        out_best_local_id = -1;
        out_any_nan       = false;
        return;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const int isa = detail::detected_isa_level();
    if (isa >= 2) {
        detail::scan_argmax_avx512(p, n, out_best_val, out_best_local_id, out_any_nan);
        return;
    }
    if (isa >= 1) {
        detail::scan_argmax_avx2(p, n, out_best_val, out_best_local_id, out_any_nan);
        return;
    }
#endif
    detail::scan_argmax_scalar(p, n, out_best_val, out_best_local_id, out_any_nan);
}

// Runtime-dispatched exact top-K scan over one vocab shard (`out_cands` must have room for `k` entries).
// Exact candidate set match with `scan_topk64_shard` (`reject_inf=false`) and `extract_rank_mtp_topk_rows`
// (`reject_inf=true`) under tie-break `(val desc, id asc)`.
template <typename CandT>
inline uint32_t scan_topk_shard_fast(const float* p, size_t n, uint32_t k, CandT* out_cands,
                                     bool& out_first_is_nan, bool reject_inf = false) noexcept {
    out_first_is_nan = (n > 0u && p != nullptr && std::isnan(p[0]));
    if (n == 0u || k == 0u || p == nullptr || out_cands == nullptr) return 0u;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const int isa = detail::detected_isa_level();
    if (isa >= 2) {
        return detail::scan_topk_avx512(p, n, k, out_cands, reject_inf);
    }
    if (isa >= 1) {
        return detail::scan_topk_avx2(p, n, k, out_cands, reject_inf);
    }
#endif
    return detail::scan_topk_scalar(p, n, k, out_cands, reject_inf);
}

// Convenience wrapper matching `RankTopkRow` layout (`kMaxK`, `cands`, `count`, `shard_elems`, `first_is_nan`).
template <typename RankTopkRowT>
inline RankTopkRowT scan_topk64_row_fast(const float* p, size_t n) noexcept {
    RankTopkRowT out{};
    out.shard_elems = static_cast<uint32_t>(n);
    out.count = scan_topk_shard_fast(p, n, RankTopkRowT::kMaxK, out.cands.data(), out.first_is_nan,
                                     /*reject_inf=*/false);
    return out;
}

// Convenience wrapper matching `RankArgmax` layout (`best_val`, `best_local_id`, `any_nan`, `shard_elems`).
template <typename RankArgmaxT>
inline RankArgmaxT scan_argmax_row_fast(const float* p, size_t n) noexcept {
    RankArgmaxT out{};
    out.shard_elems = static_cast<uint32_t>(n);
    scan_argmax_shard_fast(p, n, out.best_val, out.best_local_id, out.any_nan);
    return out;
}

// Fast drop-in replacement for `extract_rank_mtp_topk_rows` (used by `mtp_draft_batch_topk` / `mtp_draft_topk`).
template <typename RankMtpTopKT>
inline void extract_rank_mtp_topk_rows_fast(const float* logits, uint32_t num_rows, size_t shard_elems,
                                            uint32_t k, RankMtpTopKT& out, const uint8_t* row_mask = nullptr,
                                            uint32_t dst_row_offset = 0u, uint32_t total_out_rows = 0u) {
    using CandT = typename decltype(out.rows)::value_type;
    const uint32_t out_rows = total_out_rows > 0u ? total_out_rows : num_rows;
    if (dst_row_offset == 0u) {
        out.shard_elems = static_cast<uint32_t>(shard_elems);
        out.k           = k;
        out.num_rows    = out_rows;
        out.rows.assign(size_t(out_rows) * k, CandT{});
    }
    if (k == 0u || shard_elems == 0u || num_rows == 0u || dst_row_offset + num_rows > out.num_rows) return;
    for (uint32_t s = 0u; s < num_rows; ++s) {
        if (row_mask != nullptr && row_mask[s] == 0u) continue;
        const float* row = logits + size_t(s) * shard_elems;
        CandT*       dst = out.rows.data() + size_t(dst_row_offset + s) * k;
        bool         unused_first_nan = false;
        const uint32_t cnt = scan_topk_shard_fast(row, shard_elems, k, dst, unused_first_nan, /*reject_inf=*/true);
        for (uint32_t j = cnt; j < k; ++j) dst[j] = CandT{};
    }
}

// Select optimal double-buffer chunk size (rows) for pipelined async PDMA over `half_bytes`.
// Targets >= 1.5 MiB per chunk so Gaudi 2 PDMA selects `kPdmaWorkloadTypeThroughput` (>= 1 MiB)
// while still overlapping >= 87.5% of AVX-512 scanning with PCIe DMA at b=96 (`12` rows = 1.48 MiB).
inline size_t choose_pipe_chunk_rows(size_t count, uint64_t row_bytes, size_t half_bytes) noexcept {
    if (row_bytes == 0ULL || half_bytes < row_bytes || count == 0u) return 0u;
    const size_t max_half_rows = static_cast<size_t>(half_bytes / row_bytes);
    if (max_half_rows == 0u) return 0u;
    const size_t ov = fast_logits_chunk_rows_override();
    if (ov > 0u) {
        return std::min(std::min(ov, max_half_rows), count);
    }
    constexpr uint64_t kTargetChunkBytes = 1536ULL * 1024ULL; // 1.5 MiB (>= 1 MiB throughput PDMA threshold)
    size_t auto_rows = static_cast<size_t>((kTargetChunkBytes + row_bytes - 1ULL) / row_bytes);
    auto_rows        = std::max<size_t>(auto_rows, 4u);
    // Ensure at least 2 chunks so double-buffering overlaps DMA and CPU scan.
    if (auto_rows >= count) {
        auto_rows = std::max<size_t>(1u, count / 2u);
    }
    return std::min(auto_rows, max_half_rows);
}

// Drop-in replacement for `read_batch_logits` in `banz_dsv41_session.hpp`.
// Uses double-buffered chunked async PDMA over `r.tap_wb` (when available) + runtime AVX-512F scanning,
// and eliminates `run_heap` page-fault fallbacks for large batches whenever `r.tap_wb.bytes >= 2 * len`.
template <typename RankT, typename BucketPlanT, typename BatchRowT, typename LaunchT,
          typename RankArgmaxT, typename RankTopkRowT>
inline bool read_batch_logits_fast(RankT& r, const BucketPlanT& b, const BatchRowT* rows, const LaunchT& l,
                                   std::vector<std::vector<float>>& out, std::string& err,
                                   std::vector<RankArgmaxT>* argmax_out = nullptr,
                                   std::vector<RankTopkRowT>* topk_out = nullptr) {
    const auto* buf = b.driver.activation_plan().find("step.logits");
    if (buf == nullptr || l.bucket == 0u || (buf->bytes % (uint64_t(l.bucket) * 4ULL)) != 0ULL) {
        err = "step.logits of " + std::to_string(l.bucket) + " launch rows is not planned a row each";
        return false;
    }
    const uint64_t len         = buf->bytes / uint64_t(l.bucket);
    const size_t   shard_elems = static_cast<size_t>(len / 4ULL);
    for (const size_t i : l.at) {
        out[i].clear();
        if (argmax_out != nullptr && i < argmax_out->size()) (*argmax_out)[i] = RankArgmaxT{};
        if (topk_out != nullptr && i < topk_out->size()) (*topk_out)[i] = RankTopkRowT{};
    }

    const bool include_greedy = (argmax_out != nullptr);
    const bool include_topk   = (topk_out != nullptr);
    std::vector<std::pair<size_t, size_t>> runs;
    for (size_t j = 0u; j < l.at.size(); ++j) {
        const BatchRowT& w = rows[l.at[j]];
        if (!w.want_logits && !(include_greedy && w.want_greedy) && !(include_topk && w.want_topk)) continue;
        if (!runs.empty() && runs.back().first + runs.back().second == j) {
            ++runs.back().second;
        } else {
            runs.emplace_back(j, 1u);
        }
    }
    if (runs.empty()) return true;

    auto process_row = [&](size_t launch_row, const float* row_ptr) {
        const size_t     idx = l.at[launch_row];
        const BatchRowT& w   = rows[idx];
        if (w.want_greedy && argmax_out != nullptr && idx < argmax_out->size()) {
            (*argmax_out)[idx] = scan_argmax_row_fast<RankArgmaxT>(row_ptr, shard_elems);
        }
        if (w.want_topk && topk_out != nullptr && idx < topk_out->size()) {
            (*topk_out)[idx] = scan_topk64_row_fast<RankTopkRowT>(row_ptr, shard_elems);
        }
        if (w.want_logits) {
            auto& dst = out[idx];
            dst.resize(shard_elems);
            if (len > 0ULL) {
                std::memcpy(dst.data(), row_ptr, static_cast<size_t>(len));
            }
        }
    };

    auto& dev            = r.card.dev();
    const bool tap_ready = r.tap_wb.ensure(dev);
    const bool pipe_on   = fast_logits_pipe_enabled();

    for (const auto& [first, count] : runs) {
        const uint64_t total_bytes = uint64_t(count) * len;
        const uint64_t hbm_base    = b.arena + buf->offset + uint64_t(first) * len;
        const size_t   half_bytes  = tap_ready ? ((r.tap_wb.bytes / 2u) & ~size_t(255u)) : 0u;

        // Use double-buffered chunked async PDMA when:
        //   (a) pipelining is enabled AND transfer is large enough to amortize chunks (>= 16 rows & >= 2 MiB), OR
        //   (b) `total_bytes > r.tap_wb.bytes` (streams arbitrarily large batches without page-faulting `run_heap`).
        const bool want_pipe = tap_ready && half_bytes >= len &&
                               ((pipe_on && count >= 16u && total_bytes >= 2ULL * 1024ULL * 1024ULL) ||
                                total_bytes > r.tap_wb.bytes);
        if (want_pipe) {
            const size_t chunk_rows = choose_pipe_chunk_rows(count, len, half_bytes);
            if (chunk_rows > 0u) {
                const uint64_t tap_dev_va[2] = {r.tap_wb.dev_va, r.tap_wb.dev_va + half_bytes};
                const auto*    tap_base      = static_cast<const uint8_t*>(r.tap_wb.host);
                const float*   tap_host[2]   = {reinterpret_cast<const float*>(tap_base),
                                                reinterpret_cast<const float*>(tap_base + half_bytes)};
                uint64_t       tgt[2]        = {0ULL, 0ULL};

                size_t cur_off  = 0u;
                size_t cur_cnt  = std::min(chunk_rows, count);
                int    cur_slot = 0;
                if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, tap_dev_va[0], hbm_base,
                                           uint64_t(cur_cnt) * len, &tgt[0], &err)) {
                    err = "step.logits read back: " + err;
                    return false;
                }
                while (cur_cnt > 0u) {
                    const size_t nxt_off  = cur_off + cur_cnt;
                    const size_t nxt_cnt  = (nxt_off < count) ? std::min(chunk_rows, count - nxt_off) : 0u;
                    const int    nxt_slot = cur_slot ^ 1;
                    if (nxt_cnt > 0u) {
                        if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, tap_dev_va[nxt_slot],
                                                   hbm_base + uint64_t(nxt_off) * len,
                                                   uint64_t(nxt_cnt) * len, &tgt[nxt_slot], &err)) {
                            err = "step.logits read back: " + err;
                            return false;
                        }
                    }
                    if (!dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt[cur_slot], 5000.0, &err)) {
                        err = "step.logits read back: " + err;
                        return false;
                    }
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    const float* chunk_ptr = tap_host[cur_slot];
                    for (size_t k = 0u; k < cur_cnt; ++k) {
                        process_row(first + cur_off + k, chunk_ptr + k * shard_elems);
                    }
                    cur_off  = nxt_off;
                    cur_cnt  = nxt_cnt;
                    cur_slot = nxt_slot;
                }
                continue;
            }
        }

        const float*       run_data = nullptr;
        std::vector<float> run_heap;
        if (tap_ready && total_bytes <= r.tap_wb.bytes) {
            if (!dev.memcpy_d2h(r.tap_wb.dev_va, hbm_base, total_bytes, nullptr, &err)) {
                err = "step.logits read back: " + err;
                return false;
            }
            run_data = reinterpret_cast<const float*>(r.tap_wb.host);
        } else if (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
                   total_bytes <= dev.scratch_bytes()) {
            if (!dev.memcpy_d2h(dev.scratch_dev_va(), hbm_base, total_bytes, nullptr, &err)) {
                err = "step.logits read back: " + err;
                return false;
            }
            run_data = reinterpret_cast<const float*>(dev.scratch_host_ptr());
        } else {
            run_heap.resize(count * shard_elems);
            if (!r.card.get(hbm_base, run_heap.data(), total_bytes, err)) {
                err = "step.logits read back: " + err;
                return false;
            }
            run_data = run_heap.data();
        }
        for (size_t k = 0u; k < count; ++k) {
            process_row(first + k, run_data + k * shard_elems);
        }
    }
    return true;
}

// Fast double-buffered async PDMA + runtime-dispatched AVX-512F/AVX2 top-K readback for MTP draft logits.
// Replaces the blocking synchronous `memcpy_d2h` + post-hoc scan in `mtp_draft_batch_topk` / `mtp_draft_topk`:
// streams >= 1.5 MiB throughput-mode chunks into the two halves of `r.tap_wb` via `submit_pdma_async` so
// chunk `i+1` PCIe D2H overlaps 100% with chunk `i` AVX-512F block-max top-K scanning (`reject_inf=true`),
// trims dead leading/trailing masked rows, and preserves exact `(val desc, id asc)` tie-breaking.
template <typename RankT, typename RankMtpTopKT>
inline bool fast_read_mtp_topk_rows(RankT& r, uint64_t logits_hbm_va, uint32_t active_rows,
                                    size_t shard_elems, uint32_t k, RankMtpTopKT& topk_out,
                                    const uint8_t* row_mask, std::string& err) {
    using CandT = typename decltype(topk_out.rows)::value_type;
    topk_out.shard_elems = static_cast<uint32_t>(shard_elems);
    topk_out.k           = k;
    topk_out.num_rows    = active_rows;
    topk_out.rows.assign(size_t(active_rows) * k, CandT{});
    if (active_rows == 0u || shard_elems == 0u || k == 0u) return true;

    uint32_t first_row = 0u;
    uint32_t end_row   = active_rows;
    if (row_mask != nullptr) {
        while (first_row < end_row && row_mask[first_row] == 0u) ++first_row;
        while (end_row > first_row && row_mask[end_row - 1u] == 0u) --end_row;
        if (first_row >= end_row) return true;
    }
    const uint32_t span_rows   = end_row - first_row;
    const uint64_t row_bytes   = uint64_t(shard_elems) * 4ULL;
    const uint64_t total_bytes = uint64_t(span_rows) * row_bytes;
    const uint64_t hbm_base    = logits_hbm_va + uint64_t(first_row) * row_bytes;

    auto scan_chunk = [&](const float* chunk_logits, uint32_t cnt, uint32_t dst_row_offset) noexcept {
        for (uint32_t s = 0u; s < cnt; ++s) {
            const uint32_t abs_row = dst_row_offset + s;
            if (row_mask != nullptr && row_mask[abs_row] == 0u) continue;
            const float*   row              = chunk_logits + size_t(s) * shard_elems;
            CandT*         dst              = topk_out.rows.data() + size_t(abs_row) * k;
            bool           unused_first_nan = false;
            const uint32_t found = scan_topk_shard_fast(row, shard_elems, k, dst, unused_first_nan,
                                                        /*reject_inf=*/true);
            for (uint32_t j = found; j < k; ++j) dst[j] = CandT{};
        }
    };

    auto&        dev        = r.card.dev();
    const bool   tap_ready  = r.tap_wb.ensure(dev);
    const bool   pipe_on    = fast_logits_pipe_enabled();
    const size_t half_bytes = tap_ready ? ((r.tap_wb.bytes / 2u) & ~size_t(255u)) : 0u;

    // Pipeline with double-buffered async PDMA when:
    //   (a) pipelining is enabled AND transfer is large enough to amortize chunks (>= 12 rows & >= 1.5 MiB), OR
    //   (b) `total_bytes > r.tap_wb.bytes` (streams arbitrarily large draft batches without heap page faults).
    const bool want_pipe = tap_ready && half_bytes >= row_bytes &&
                           ((pipe_on && span_rows >= 12u && total_bytes >= 1536ULL * 1024ULL) ||
                            total_bytes > r.tap_wb.bytes);
    if (want_pipe) {
        const size_t chunk_rows = choose_pipe_chunk_rows(size_t(span_rows), row_bytes, half_bytes);
        if (chunk_rows > 0u) {
            const uint64_t tap_dev_va[2] = {r.tap_wb.dev_va, r.tap_wb.dev_va + half_bytes};
            const auto*    tap_base      = static_cast<const uint8_t*>(r.tap_wb.host);
            const float*   tap_host[2]   = {reinterpret_cast<const float*>(tap_base),
                                            reinterpret_cast<const float*>(tap_base + half_bytes)};
            uint64_t       tgt[2]        = {0ULL, 0ULL};

            size_t cur_off  = 0u;
            size_t cur_cnt  = std::min(chunk_rows, size_t(span_rows));
            int    cur_slot = 0;
            if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, tap_dev_va[0], hbm_base,
                                       uint64_t(cur_cnt) * row_bytes, &tgt[0], &err)) {
                err = "DSpark batch draft logits read back: " + err;
                return false;
            }
            while (cur_cnt > 0u) {
                const size_t nxt_off  = cur_off + cur_cnt;
                const size_t nxt_cnt  = (nxt_off < size_t(span_rows))
                                            ? std::min(chunk_rows, size_t(span_rows) - nxt_off)
                                            : 0u;
                const int    nxt_slot = cur_slot ^ 1;
                if (nxt_cnt > 0u) {
                    if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, tap_dev_va[nxt_slot],
                                               hbm_base + uint64_t(nxt_off) * row_bytes,
                                               uint64_t(nxt_cnt) * row_bytes, &tgt[nxt_slot], &err)) {
                        std::string drain_err;
                        (void)dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt[cur_slot], 5000.0, &drain_err);
                        err = "DSpark batch draft logits read back: " + err;
                        return false;
                    }
                }
                if (!dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt[cur_slot], 5000.0, &err)) {
                    if (nxt_cnt > 0u) {
                        std::string drain_err;
                        (void)dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt[nxt_slot], 5000.0, &drain_err);
                    }
                    err = "DSpark batch draft logits read back: " + err;
                    return false;
                }
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                scan_chunk(tap_host[cur_slot], static_cast<uint32_t>(cur_cnt),
                           first_row + static_cast<uint32_t>(cur_off));
                cur_off  = nxt_off;
                cur_cnt  = nxt_cnt;
                cur_slot = nxt_slot;
            }
            return true;
        }
    }

    if (tap_ready && r.tap_wb.bytes >= row_bytes) {
        const uint32_t max_chunk_rows = std::max<uint32_t>(1u, static_cast<uint32_t>(r.tap_wb.bytes / row_bytes));
        for (uint32_t off = 0u; off < span_rows; off += max_chunk_rows) {
            const uint32_t cnt = std::min<uint32_t>(max_chunk_rows, span_rows - off);
            if (!dev.memcpy_d2h(r.tap_wb.dev_va, hbm_base + uint64_t(off) * row_bytes,
                                uint64_t(cnt) * row_bytes, nullptr, &err)) {
                err = "DSpark batch draft logits read back: " + err;
                return false;
            }
            scan_chunk(reinterpret_cast<const float*>(r.tap_wb.host), cnt, first_row + off);
        }
        return true;
    }

    if (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL && dev.scratch_bytes() >= row_bytes) {
        const uint32_t max_chunk_rows = std::max<uint32_t>(1u, static_cast<uint32_t>(dev.scratch_bytes() / row_bytes));
        for (uint32_t off = 0u; off < span_rows; off += max_chunk_rows) {
            const uint32_t cnt = std::min<uint32_t>(max_chunk_rows, span_rows - off);
            if (!dev.memcpy_d2h(dev.scratch_dev_va(), hbm_base + uint64_t(off) * row_bytes,
                                uint64_t(cnt) * row_bytes, nullptr, &err)) {
                err = "DSpark batch draft logits read back: " + err;
                return false;
            }
            scan_chunk(reinterpret_cast<const float*>(dev.scratch_host_ptr()), cnt, first_row + off);
        }
        return true;
    }

    std::vector<float> tmp(size_t(span_rows) * shard_elems);
    if (!r.card.get(hbm_base, tmp.data(), total_bytes, err)) {
        err = "DSpark batch draft logits read back: " + err;
        return false;
    }
    scan_chunk(tmp.data(), span_rows, first_row);
    return true;
}

} // namespace banz::dsv41::fast_logits
