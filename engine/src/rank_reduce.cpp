// SPDX-License-Identifier: Apache-2.0
// The rank order all-reduce of the DeepSeek 1214 parity runs (rank_reduce.hpp).
#include "banz/rank_reduce.hpp"

#include "banz/runtime_patch.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define BANZ_CPU_PAUSE() _mm_pause()
#else
#define BANZ_CPU_PAUSE() ((void)0)
#endif

namespace banz {
namespace {

constexpr uint32_t kSpinBeforeYield = 65536u;

inline void spin_pause(uint32_t& iters) noexcept {
    if (iters < kSpinBeforeYield) {
        BANZ_CPU_PAUSE();
        ++iters;
    } else {
        std::this_thread::yield();
    }
}

size_t elem_bytes(ReduceDtype dtype) noexcept {
    return dtype == ReduceDtype::Bf16 ? 2u : 4u;
}

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = why;
    return false;
}

inline float load_f32(const void* p, size_t i) noexcept {
    float v = 0.0f;
    std::memcpy(&v, static_cast<const uint8_t*>(p) + 4u * i, 4u);
    return v;
}

inline void store_f32(void* p, size_t i, float v) noexcept {
    std::memcpy(static_cast<uint8_t*>(p) + 4u * i, &v, 4u);
}

inline uint16_t load_u16(const void* p, size_t i) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, static_cast<const uint8_t*>(p) + 2u * i, 2u);
    return v;
}

inline void store_u16(void* p, size_t i, uint16_t v) noexcept {
    std::memcpy(static_cast<uint8_t*>(p) + 2u * i, &v, 2u);
}

void add_fp32(uint8_t* acc, const uint8_t* part, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        store_f32(acc, i, load_f32(acc, i) + load_f32(part, i));
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
inline __m256i f32_to_bf16_rtne_avx512(__m512 x) noexcept {
    const __m512i u        = _mm512_castps_si512(x);
    const __m512i abs_u    = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));
    const __mmask16 is_nan = _mm512_cmpgt_epu32_mask(abs_u, _mm512_set1_epi32(0x7F800000));
    const __m512i lsb      = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i bias     = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
    const __m512i rounded  = _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);
    const __m512i qnan     = _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x0040));
    return _mm512_cvtepi32_epi16(_mm512_mask_mov_epi32(rounded, is_nan, qnan));
}

inline __m512 bf16_to_f32_avx512(__m256i b) noexcept {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16));
}
#endif

void add_bf16(uint8_t* acc, const uint8_t* part, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const uint16_t s = patch::f32_to_bf16_rtne(patch::bf16_to_f32(load_u16(acc, i)) +
                                                   patch::bf16_to_f32(load_u16(part, i)));
        store_u16(acc, i, s);
    }
}

} // namespace

void rank_order_sum(const std::vector<const void*>& parts, void* out, size_t count, ReduceDtype dtype) {
    if (parts.empty() || out == nullptr) return;
    std::vector<uint8_t> acc(count * elem_bytes(dtype));
    std::memcpy(acc.data(), parts[0], acc.size());
    for (size_t r = 1; r < parts.size(); ++r) {
        const auto* p = static_cast<const uint8_t*>(parts[r]);
        if (dtype == ReduceDtype::Bf16) add_bf16(acc.data(), p, count);
        else add_fp32(acc.data(), p, count);
    }
    std::memcpy(out, acc.data(), acc.size());
}

RankOrderReduce::RankOrderReduce(uint32_t world)
    : world_(world), slots_(world > 0u ? std::make_unique<Slot[]>(world) : nullptr) {}

RankOrderReduce::~RankOrderReduce() = default;

void RankOrderReduce::abort() {
    aborted_.store(true, std::memory_order_release);
}

bool RankOrderReduce::all_reduce(uint32_t rank, void* data, size_t bytes, ReduceDtype dtype, std::string* err) {
    if (aborted_.load(std::memory_order_acquire)) return fail(err, "rank reduce: aborted");
    if (rank >= world_ || data == nullptr || bytes % elem_bytes(dtype) != 0u) {
        aborted_.store(true, std::memory_order_release);
        return fail(err, "rank reduce: rank " + std::to_string(rank) + " is outside the world of " +
                             std::to_string(world_) + ", arrived twice or brought no whole values");
    }
    if (world_ == 1u) return true;

    const uint64_t my_gen = gen_.load(std::memory_order_acquire);
    const uint64_t tag    = my_gen + 1u;
    if (slots_[rank].seen_gen.exchange(tag, std::memory_order_acq_rel) == tag) {
        aborted_.store(true, std::memory_order_release);
        return fail(err, "rank reduce: rank " + std::to_string(rank) + " is outside the world of " +
                             std::to_string(world_) + ", arrived twice or brought no whole values");
    }
    slots_[rank].data  = data;
    slots_[rank].bytes = bytes;
    slots_[rank].dtype = dtype;

    // Phase 1: wait for all ranks to publish their slot pointers for my_gen.
    if (arrived_.fetch_add(1u, std::memory_order_acq_rel) + 1u < world_) {
        uint32_t iters = 0u;
        while (arrived_.load(std::memory_order_acquire) < world_) {
            if (aborted_.load(std::memory_order_acquire)) {
                return fail(err, "rank reduce: aborted while rank " + std::to_string(rank) + " waited");
            }
            spin_pause(iters);
        }
    }

    bool ok = true;
    for (uint32_t r = 0u; r < world_; ++r) {
        if (slots_[r].bytes != bytes || slots_[r].dtype != dtype) {
            ok = false;
            break;
        }
    }

    // Reduce disjoint element slice [beg, end) in strict left-to-right rank order directly into every rank's buffer.
    if (ok && bytes > 0u) {
        const size_t count = bytes / elem_bytes(dtype);
        const size_t beg   = (count * rank) / world_;
        const size_t end   = (count * (rank + 1u)) / world_;
        if (beg < end) {
            if (dtype == ReduceDtype::Fp32) {
                if (world_ == 4u) {
                    auto* p0 = static_cast<float*>(slots_[0].data);
                    auto* p1 = static_cast<float*>(slots_[1].data);
                    auto* p2 = static_cast<float*>(slots_[2].data);
                    auto* p3 = static_cast<float*>(slots_[3].data);
                    const bool aligned = (((reinterpret_cast<uintptr_t>(p0) | reinterpret_cast<uintptr_t>(p1) |
                                            reinterpret_cast<uintptr_t>(p2) | reinterpret_cast<uintptr_t>(p3)) &
                                           3u) == 0u);
                    if (aligned) {
                        size_t i = beg;
#if defined(__AVX512F__)
                        for (; i + 16u <= end; i += 16u) {
                            const __m512 v0 = _mm512_loadu_ps(p0 + i);
                            const __m512 v1 = _mm512_loadu_ps(p1 + i);
                            const __m512 v2 = _mm512_loadu_ps(p2 + i);
                            const __m512 v3 = _mm512_loadu_ps(p3 + i);
                            const __m512 s  = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(v0, v1), v2), v3);
                            _mm512_storeu_ps(p0 + i, s);
                            _mm512_storeu_ps(p1 + i, s);
                            _mm512_storeu_ps(p2 + i, s);
                            _mm512_storeu_ps(p3 + i, s);
                        }
#endif
                        for (; i < end; ++i) {
                            const float s = ((p0[i] + p1[i]) + p2[i]) + p3[i];
                            p0[i]         = s;
                            p1[i]         = s;
                            p2[i]         = s;
                            p3[i]         = s;
                        }
                    } else {
                        for (size_t i = beg; i < end; ++i) {
                            const float s = ((load_f32(p0, i) + load_f32(p1, i)) + load_f32(p2, i)) + load_f32(p3, i);
                            store_f32(p0, i, s);
                            store_f32(p1, i, s);
                            store_f32(p2, i, s);
                            store_f32(p3, i, s);
                        }
                    }
                } else {
                    for (size_t i = beg; i < end; ++i) {
                        float acc = load_f32(slots_[0].data, i);
                        for (uint32_t k = 1u; k < world_; ++k) acc = acc + load_f32(slots_[k].data, i);
                        for (uint32_t k = 0u; k < world_; ++k) store_f32(slots_[k].data, i, acc);
                    }
                }
            } else if (world_ == 4u) {
                auto* b0 = static_cast<uint16_t*>(slots_[0].data);
                auto* b1 = static_cast<uint16_t*>(slots_[1].data);
                auto* b2 = static_cast<uint16_t*>(slots_[2].data);
                auto* b3 = static_cast<uint16_t*>(slots_[3].data);
                size_t i = beg;
#if defined(__AVX512F__) && defined(__AVX512BW__)
                for (; i + 16u <= end; i += 16u) {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + i));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + i));
                    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + i));
                    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + i));
                    __m256i a = f32_to_bf16_rtne_avx512(_mm512_add_ps(bf16_to_f32_avx512(v0), bf16_to_f32_avx512(v1)));
                    a         = f32_to_bf16_rtne_avx512(_mm512_add_ps(bf16_to_f32_avx512(a), bf16_to_f32_avx512(v2)));
                    a         = f32_to_bf16_rtne_avx512(_mm512_add_ps(bf16_to_f32_avx512(a), bf16_to_f32_avx512(v3)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b0 + i), a);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b1 + i), a);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + i), a);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b3 + i), a);
                }
#endif
                for (; i < end; ++i) {
                    uint16_t acc = patch::f32_to_bf16_rtne(patch::bf16_to_f32(load_u16(b0, i)) +
                                                           patch::bf16_to_f32(load_u16(b1, i)));
                    acc          = patch::f32_to_bf16_rtne(patch::bf16_to_f32(acc) +
                                                           patch::bf16_to_f32(load_u16(b2, i)));
                    acc          = patch::f32_to_bf16_rtne(patch::bf16_to_f32(acc) +
                                                           patch::bf16_to_f32(load_u16(b3, i)));
                    store_u16(b0, i, acc);
                    store_u16(b1, i, acc);
                    store_u16(b2, i, acc);
                    store_u16(b3, i, acc);
                }
            } else {
                for (size_t i = beg; i < end; ++i) {
                    uint16_t acc = load_u16(slots_[0].data, i);
                    for (uint32_t k = 1u; k < world_; ++k) {
                        acc = patch::f32_to_bf16_rtne(patch::bf16_to_f32(acc) +
                                                      patch::bf16_to_f32(load_u16(slots_[k].data, i)));
                    }
                    for (uint32_t k = 0u; k < world_; ++k) store_u16(slots_[k].data, i, acc);
                }
            }
        }
    }

    // Phase 2: wait for all ranks to finish writing their slices before advancing gen_.
    if (done_.fetch_add(1u, std::memory_order_acq_rel) + 1u == world_) {
        arrived_.store(0u, std::memory_order_relaxed);
        done_.store(0u, std::memory_order_relaxed);
        gen_.store(my_gen + 1u, std::memory_order_release);
    } else {
        uint32_t iters = 0u;
        while (gen_.load(std::memory_order_acquire) == my_gen) {
            if (aborted_.load(std::memory_order_acquire)) {
                return fail(err, "rank reduce: aborted while rank " + std::to_string(rank) + " waited");
            }
            spin_pause(iters);
        }
    }

    return ok || fail(err, "rank reduce: the ranks disagree on the size or dtype");
}

} // namespace banz
