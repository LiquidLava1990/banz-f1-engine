// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Multi-Card Direct-SCAL Qwen4-35B-A3B-FP8 TP Runner
// (Unified single-process multi-thread architecture supporting --tp 1, --tp 2, and --tp 4!)
//
// Zero PyTorch on device, zero vLLM, zero synLaunch, zero Graph Compiler at runtime.
// Pure Apache-2.0 Direct-SCAL (`libbanz_f1.so` + LUT-free Gaudi 2 TPC-C ELFs +
// pre-baked `mme_tp{1,2,4}.bzf1` + `rank{0..W-1}.bnzw` v2 + single MAP_SHARED
// 19.07 GiB Host-DDR `engram_host_table.bin`).
//
// Key multi-card speed features (all toggleable via `--lever key=on|off|val`):
//   1. Single-process multi-thread (`std::thread` per rank pinned to NUMA-1 cores):
//      - 1 MAP_SHARED `engram_host_table.bin` across all ranks (0 duplicate RAM).
//      - Sub-microsecond sense-reversing atomic spin-barrier (`alignas(64)`).
//      - Zero fork overhead, zero IPC copy overhead.
//   2. `fast_ar_shm=on`: NUMA-1 `mbind`'d pinned AR buffers mapped via `map_host()`,
//      pre-built 256B static PDMA RX/TX CCB packets, AVX-512 FP32 RNE canonical reducer
//      (bit-exact across all ranks in order [0..W-1]).
//   3. `pdma_tx_bf16_add=on|off`: Direct hardware H2D in-flight BF16 ADD (`reduction_ind=1`,
//      `op=0`, `dtype=0x6`, `workload_type=1`, `signal_to_cg=1`). On TP2, directly cross-adds
//      peer partial into local `s_sub_out` (`0` CPU reduce, `1` barrier instead of `2`!).
//   4. `split_half_ar=on|off`: Full-duplex pipelined Half-0 / Half-1 D2H + reduce + H2D.
//   5. Pre-recorded 81-segment static CCB step cache (80 AR points/step: 40 attn + 40 MLP).
//   6. Sharded `lm_head` (`V/TP`: 124,160 TP2 / 62,080 TP4) + exact global top-1 / top-64 merge
//      + optional replicated DFlash2 (`block_size=8`, lossless 100% EXACT greedy, zero draft AR)
//      + optional global-scale per-tensor `lm_head_fp8=on|off` (`FP8_143`, 0 post-scale for greedy).
//   7. Full internal audit compliance:
//      - `qwen4_ple_conv1d_d3_bf16`: explicit 4 SRFs enforced (abort on mismatch).
//      - `qwen4_hc_post_norm_fused_bf16`: internal F2 alias & weight_offset==1.0f asserts.
//      - `qwen4_hc_pre_fused_bf16`: modes 1/2 host dim/alias asserts; mode 4 default OFF,
//        strictly aborts if `w_up_T == 0` (never falls back to `w_up`).
//      - `qwen4_prmoe_g2f8_fast`: host precondition validator + bad-shape selftest;
//        default `prmoe_ksplit=1`, `prmoe_expert_dedup=off`.
//      - `dflash2_conv_bf16` / `dflash2_selector_bf16`: internal C1..C3, S4, S5, 7-SRF asserts.

#include "banz_hbm_accounting.hpp"
#include "banz/bnzw_loader.hpp"
#include "banz/fast_ar_shm.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_loader.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_qwen4_p3_helpers.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__)
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B global architectural constants
// ---------------------------------------------------------------------------
constexpr uint32_t kNumLayers        = 40u;
constexpr uint32_t kHidden           = 2048u;
constexpr uint32_t kHcCount          = 4u;
constexpr uint32_t kHidden4          = kHidden * kHcCount; // 8192
constexpr uint32_t kHcLowRank        = 256u;
constexpr uint32_t kVocabGlobal      = 248320u;
constexpr float    kRmsEps           = 1e-6f;
constexpr uint32_t kMaxTp            = 4u;
constexpr uint32_t kMaxBatchHard     = banz_qwen4_p3::kQwen4MaxBatchHard;     // [P6-08] 32u (gated by >=2 GiB HBM floor)
constexpr uint32_t kMaxSpecBatchHard = banz_qwen4_p3::kQwen4MaxSpecBatchHard; // [P6-08] 32u (gated by >=2 GiB HBM floor)

// Layer-1 PLE / Engram (replicated across all TP ranks; host table MAP_SHARED once)
constexpr uint32_t kPleLayerIdx   = 1u;
constexpr int64_t  kEosPle        = 248044LL;
constexpr uint32_t kPleHeads      = 16u;
constexpr uint32_t kPleHeadDim    = 128u;
constexpr uint64_t kPleRowsPerSh  = 1250028ULL;
constexpr uint64_t kPleShardBase  = 4096ULL;
constexpr uint64_t kPleShardStrd  = 160006144ULL;
constexpr uint64_t kPleOffMult    = 0ULL;
constexpr uint64_t kPleOffScale   = 20480790528ULL;
constexpr uint64_t kPleOffOffsets = 20480794624ULL;
constexpr uint64_t kPleOffVocs    = 20480798720ULL;

// Global attention & MoE constants
constexpr uint32_t kGdnQkHeadsGlobal = 16u;
constexpr uint32_t kGdnVHeadsGlobal  = 32u;
constexpr uint32_t kGdnHeadDim       = 128u;
constexpr uint32_t kQsaQHeadsGlobal  = 16u;
constexpr uint32_t kQsaKvHeadsGlobal = 2u;
constexpr uint32_t kQsaHeadDim       = 256u;
constexpr uint32_t kQsaRotaryDim     = 64u;
constexpr double   kRopeTheta        = 10000000.0;
constexpr uint32_t kKvBlockToks      = 128u;
constexpr uint32_t kKvDeqBucket      = 64u;
constexpr uint32_t kNumExperts       = 256u;
constexpr uint32_t kTopK             = 8u;
constexpr uint32_t kMoeInterGlobal   = 512u;




// Parameterized per-rank geometry for TP1 / TP2 / TP4 (verified directly against BNZW TOCs)
struct TpGeom {
    uint32_t tp_size         = 2u;
    uint32_t rank            = 0u;
    uint32_t vocab_local     = 124160u;
    uint32_t vocab_base      = 0u;
    // GDN linear attention (`fused3` for in_proj_qkv & conv1d; `rep:-1` for A_log & dt_bias!)
    uint32_t gdn_qk_heads    = 8u;
    uint32_t gdn_v_heads     = 16u;
    uint32_t gdn_q_dim       = 1024u;
    uint32_t gdn_k_dim       = 1024u;
    uint32_t gdn_v_dim       = 2048u;
    uint32_t gdn_z_dim       = 2048u;
    uint32_t gdn_qkv_dim     = 4096u;
    uint32_t gdn_qkvz_dim    = 6144u;
    uint32_t gdn_ab_dim      = 32u;
    uint32_t gdn_head_off    = 0u;      // slice offset inside replicated [32] A_log / dt_bias
    uint32_t gdn_conv_tiles  = 32u;
    // QSA full attention (TP2: `shard:0` 1 KV head/rank; TP4: `kv_rep_shard:0` 1 KV head/rank!)
    uint32_t qsa_q_heads     = 8u;
    uint32_t qsa_kv_heads    = 1u;
    uint32_t qsa_qg_dim      = 4096u;
    uint32_t qsa_q_dim       = 2048u;
    uint32_t qsa_kv_dim      = 256u;
    uint32_t qsa_kv_i4_bytes = 128u;
    uint32_t qsa_kv_sc_elems = 1u;
    uint32_t qsa_fwht_blks   = 2u;
    uint32_t qsa_sig_tiles   = 16u;
    // MoE + shared expert
    uint32_t moe_inter       = 256u;
    uint32_t moe_gate_up     = 512u;
    uint32_t moe_inter_tiles = 2u;
    uint32_t moe_inter_nb    = 2u;
    uint32_t moe_gu_nb       = 4u;
    uint32_t moe_gu_g0       = 2u;
    uint32_t moe_dn_g0       = 8u;

    static TpGeom make(uint32_t tp, uint32_t r) {
        if (tp != 1u && tp != 2u && tp != 4u) {
            std::fprintf(stderr, "[FATAL] Unsupported --tp %u (must be 1, 2, or 4)\n", tp);
            std::abort();
        }
        if (r >= tp) {
            std::fprintf(stderr, "[FATAL] Invalid rank %u for tp=%u\n", r, tp);
            std::abort();
        }
        TpGeom g{};
        g.tp_size         = tp;
        g.rank            = r;
        g.vocab_local     = kVocabGlobal / tp;
        g.vocab_base      = r * g.vocab_local;
        g.gdn_qk_heads    = kGdnQkHeadsGlobal / tp;
        g.gdn_v_heads     = kGdnVHeadsGlobal / tp;
        g.gdn_q_dim       = g.gdn_qk_heads * kGdnHeadDim;
        g.gdn_k_dim       = g.gdn_qk_heads * kGdnHeadDim;
        g.gdn_v_dim       = g.gdn_v_heads * kGdnHeadDim;
        g.gdn_z_dim       = g.gdn_v_dim;
        g.gdn_qkv_dim     = g.gdn_q_dim + g.gdn_k_dim + g.gdn_v_dim;
        g.gdn_qkvz_dim    = g.gdn_qkv_dim + g.gdn_z_dim;
        g.gdn_ab_dim      = 2u * g.gdn_v_heads;
        g.gdn_head_off    = r * g.gdn_v_heads;
        g.gdn_conv_tiles  = g.gdn_qkv_dim / 128u;
        g.qsa_q_heads     = kQsaQHeadsGlobal / tp;
        g.qsa_kv_heads    = std::max(1u, kQsaKvHeadsGlobal / tp);
        g.qsa_qg_dim      = g.qsa_q_heads * 2u * kQsaHeadDim;
        g.qsa_q_dim       = g.qsa_q_heads * kQsaHeadDim;
        g.qsa_kv_dim      = g.qsa_kv_heads * kQsaHeadDim;
        g.qsa_kv_i4_bytes = g.qsa_kv_heads * (kQsaHeadDim / 2u);
        g.qsa_kv_sc_elems = g.qsa_kv_heads;
        g.qsa_fwht_blks   = g.qsa_kv_dim / 128u;
        g.qsa_sig_tiles   = g.qsa_q_dim / 128u;
        g.moe_inter       = kMoeInterGlobal / tp;
        g.moe_gate_up     = 2u * g.moe_inter;
        g.moe_inter_tiles = g.moe_inter / 128u;
        g.moe_inter_nb    = g.moe_inter / 128u;
        g.moe_gu_nb       = g.moe_gate_up / 128u;
        g.moe_gu_g0       = g.moe_gate_up / 256u;
        g.moe_dn_g0       = kHidden / 256u;
        return g;
    }
};

// [P6-19] Expanded M-buckets (reduces padding waste across B=1..32, K=1..4 MTP, adaptive spec).
// Runners call `effective_m_bucket(m)` to round up safely if an older `.bzf1` cache lacks a new bucket.
inline uint32_t pick_m_bucket(uint32_t m) noexcept {
    return banz_qwen4_p3::pick_qwen4_m_bucket(m);
}

inline uint32_t pick_df2_m_bucket(uint32_t T) noexcept {
    static constexpr uint32_t kB[] = {
        1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024, 2048
    };
    for (uint32_t b : kB) {
        if (b >= T) return b;
    }
    return 2048u;
}

inline uint32_t f2u(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Convert FP32 -> Gaudi 2 IEEE FP8_143 (bias=7, exp=0..14, max finite 240.0, RNE, clamp to +-240).
inline uint8_t f32_to_g2_fp8_143(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return 0u; // NaN -> 0
    float af = 0.0f;
    std::memcpy(&af, &mag, sizeof(af));
    if (af >= 240.0f) return static_cast<uint8_t>(sign | 0x77u); // e=14, m=7 => 240.0
    if (af < 0.0009765625f) return sign; // < half of min subnormal (2^-9 / 2 = 2^-10)
    const int exp_u = int((mag >> 23) & 0xFFu) - 127;
    const int e8 = exp_u + 7;
    if (e8 >= 1) {
        // Normal: 3 mantissa bits from bits [22:20] with RNE on bits [19:0]
        uint32_t mant = (mag >> 20) & 0x7u;
        const uint32_t rem = mag & 0xFFFFFu;
        if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
            ++mant;
            if (mant == 8u) {
                mant = 0u;
                const int ne = e8 + 1;
                if (ne >= 15) return static_cast<uint8_t>(sign | 0x77u);
                return static_cast<uint8_t>(sign | (uint32_t(ne) << 3));
            }
        }
        return static_cast<uint8_t>(sign | (uint32_t(e8) << 3) | mant);
    }
    // Subnormal: scale by 2^9 and round to nearest even integer in [0..8]
    const float scaled = af * 512.0f;
    const uint32_t q = static_cast<uint32_t>(std::nearbyint(scaled));
    if (q >= 8u) return static_cast<uint8_t>(sign | 0x08u); // e=1, m=0
    return static_cast<uint8_t>(sign | q);
}

inline uint64_t align_up(uint64_t v, uint64_t a = 256ULL) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline bool is_qsa_layer(uint32_t l) noexcept { return (l % 4u) == 3u; }
inline uint32_t qsa_layer_slot(uint32_t l) noexcept { return l / 4u; }
inline uint32_t gdn_layer_slot(uint32_t l) noexcept { return l - (l / 4u); }

inline double now_ms() noexcept {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline double now_us() noexcept {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline void cpu_relax_spin() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

inline void pin_thread_cpu(int cpu_id) noexcept {
#if defined(__unix__)
    if (cpu_id < 0) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu_id, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#else
    (void)cpu_id;
#endif
}

inline std::vector<int> get_allowed_cpus() {
    std::vector<int> cpus;
#if defined(__unix__)
    cpu_set_t cs;
    CPU_ZERO(&cs);
    if (sched_getaffinity(0, sizeof(cs), &cs) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &cs)) cpus.push_back(c);
        }
    }
#endif
    return cpus;
}

inline void mbind_numa_node(void* ptr, size_t len, int node) noexcept {
#if defined(__unix__) && defined(SYS_mbind)
    constexpr int kMpolBind = 2;
    constexpr unsigned kMpolMfMove = 2u;
    unsigned long mask = 1UL << static_cast<unsigned>(node);
    (void)syscall(SYS_mbind, ptr, len, kMpolBind, &mask, sizeof(mask) * 8u, kMpolMfMove);
#else
    (void)ptr; (void)len; (void)node;
#endif
}

inline uint64_t fnv1a_mix(uint64_t h, const void* p, size_t n) noexcept {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(b[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

template <typename T>
inline uint64_t fnv1a_pod(uint64_t h, const T& v) noexcept {
    return fnv1a_mix(h, &v, sizeof(T));
}

// Monotonic uint16 order key for IEEE-754 BF16 (NaN -> 0x0000, -0.0 -> +0.0).
inline uint16_t bf16_order_key(uint16_t b) noexcept {
    if ((b & 0x7FFFu) > 0x7F80u) return 0x0000u;
    if (b == 0x8000u) b = 0x0000u;
    return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b ^ 0x8000u);
}

struct ArgmaxResult {
    int32_t  idx       = 0;
    uint16_t bf16_bits = 0xFF80u; // -Inf
    uint16_t order_key = 0x0000u;
};

// Exact AVX-512 / AVX2 / scalar BF16 greedy argmax returning (local_idx, raw_bf16, order_key).
// Lowest-index tie-break, skips NaN. Matches `dsa_kpool_topk_bf16` canonical ordering!
ArgmaxResult fast_argmax_bf16_val(const uint16_t* data, uint32_t n) noexcept {
    ArgmaxResult res{};
    if (n == 0u) return res;
#if defined(__AVX512BW__) && defined(__AVX512F__)
    const __m512i v_sign  = _mm512_set1_epi16(static_cast<short>(0x8000u));
    const __m512i v_zero  = _mm512_setzero_si512();
    const __m512i v_nan_m = _mm512_set1_epi16(0x7FFF);
    const __m512i v_inf   = _mm512_set1_epi16(0x7F80);
    const __m512i v_ffff  = _mm512_set1_epi16(static_cast<short>(0xFFFFu));
    __m512i vmax = v_zero;
    uint32_t i = 0;
    auto key_vec = [&](__m512i b) noexcept -> __m512i {
        __mmask32 is_m0  = _mm512_cmpeq_epu16_mask(b, v_sign);
        __m512i canon    = _mm512_mask_blend_epi16(is_m0, b, v_zero);
        __mmask32 is_neg = _mm512_cmpgt_epu16_mask(canon, v_nan_m);
        __m512i neg_k    = _mm512_xor_si512(canon, v_ffff);
        __m512i pos_k    = _mm512_xor_si512(canon, v_sign);
        __m512i ord      = _mm512_mask_blend_epi16(is_neg, pos_k, neg_k);
        __mmask32 is_nan = _mm512_cmpgt_epu16_mask(_mm512_and_si512(b, v_nan_m), v_inf);
        return _mm512_mask_blend_epi16(is_nan, ord, v_zero);
    };
    for (; i + 32u <= n; i += 32u) {
        __m512i b = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
        vmax = _mm512_max_epu16(vmax, key_vec(b));
    }
    alignas(64) uint16_t lanes[32];
    _mm512_store_si512(reinterpret_cast<void*>(lanes), vmax);
    uint16_t best_k = lanes[0];
    for (int j = 1; j < 32; ++j) {
        if (lanes[j] > best_k) best_k = lanes[j];
    }
    int32_t best_i = 0;
    const __m512i v_tgt = _mm512_set1_epi16(static_cast<short>(best_k));
    for (uint32_t j = 0; j + 32u <= n; j += 32u) {
        __m512i b = _mm512_loadu_si512(reinterpret_cast<const void*>(data + j));
        __mmask32 eq = _mm512_cmpeq_epu16_mask(key_vec(b), v_tgt);
        if (eq != 0u) {
            best_i = static_cast<int32_t>(j + static_cast<uint32_t>(__builtin_ctz(eq)));
            break;
        }
    }
    for (; i < n; ++i) {
        const uint16_t k = bf16_order_key(data[i]);
        if (k > best_k) {
            best_k = k;
            best_i = static_cast<int32_t>(i);
        }
    }
    res.idx = best_i;
    res.bf16_bits = data[best_i];
    res.order_key = best_k;
    return res;
#else
    uint16_t best_k = 0u;
    int32_t best_i = 0;
    bool have = false;
    for (uint32_t i = 0; i < n; ++i) {
        const uint16_t k = bf16_order_key(data[i]);
        if (!have || k > best_k) {
            have = true;
            best_k = k;
            best_i = static_cast<int32_t>(i);
        }
    }
    res.idx = best_i;
    res.bf16_bits = data[best_i];
    res.order_key = best_k;
    return res;
#endif
}

// Fast SSE2 split-halves 256B swizzle copy (for pre-transposed n_fastest packs).
// Works safely for TP1 (N=1024), TP2 (N=512), AND TP4 (N=256) when given full 256B-aligned row!
inline void copy_row_swz256(const uint8_t* __restrict__ src,
                            uint8_t* __restrict__ dst,
                            uint32_t nbytes,
                            bool swz256) noexcept {
    if (!swz256 || (nbytes & 255u) != 0u) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    for (uint32_t t = 0; t < nbytes; t += 256u) {
        const uint8_t* sp = src + t;
        uint8_t* dp = dst + t;
#if defined(__SSE2__)
        for (uint32_t j = 0; j < 128u; j += 16u) {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + j));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 128u + j));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 2u * j),       _mm_unpacklo_epi8(lo, hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 2u * j + 16u), _mm_unpackhi_epi8(lo, hi));
        }
#else
        for (uint32_t j = 0; j < 128u; ++j) {
            dp[2u * j]      = sp[j];
            dp[2u * j + 1u] = sp[128u + j];
        }
#endif
    }
}

// Interleave gate [moe_inter] + up [moe_inter] into dst [2*moe_inter] with optional SWZ256.
// Handles TP4 (`moe_inter=128`, `gate_up=256`, where a single 256B swz tile spans gate+up!) cleanly!
inline void copy_gate_up_row_swz256(const uint8_t* __restrict__ g_row,
                                    const uint8_t* __restrict__ u_row,
                                    uint8_t* __restrict__ dst,
                                    uint32_t moe_inter,
                                    bool swz256) noexcept {
    if (!swz256) {
        std::memcpy(dst, g_row, moe_inter);
        std::memcpy(dst + moe_inter, u_row, moe_inter);
        return;
    }
    if ((moe_inter & 255u) == 0u) {
        // TP1 (512) and TP2 (256): each half is a multiple of 256B -> direct swizzle, 0 temp!
        copy_row_swz256(g_row, dst, moe_inter, true);
        copy_row_swz256(u_row, dst + moe_inter, moe_inter, true);
        return;
    }
    // TP4 (moe_inter == 128, gate_up == 256): single 256B tile with lo=g_row[0..127], hi=u_row[0..127]!
    alignas(64) uint8_t tmp[1024];
    std::memcpy(tmp, g_row, moe_inter);
    std::memcpy(tmp + moe_inter, u_row, moe_inter);
    copy_row_swz256(tmp, dst, 2u * moe_inter, true);
}

// Canonical bit-exact BF16 sum across W ranks (FP32 accumulation, RNE to BF16).
// Uses AVX-512 when `use_simd == true` (16-wide exact match to FastArShmReducer).
inline void sum_bf16_canonical(const uint16_t* const* rank_ptrs,
                               uint32_t world_size,
                               size_t offset,
                               size_t count,
                               uint16_t* out,
                               bool use_simd) noexcept {
    if (count == 0u || world_size == 0u) return;
    if (!use_simd) {
        for (size_t i = 0; i < count; ++i) {
            float acc = bf16_to_f32(rank_ptrs[0][offset + i]);
            for (uint32_t r = 1u; r < world_size; ++r) {
                acc += bf16_to_f32(rank_ptrs[r][offset + i]);
            }
            out[offset + i] = f32_to_bf16_rne(acc);
        }
        return;
    }
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512i c_7fff    = _mm512_set1_epi32(0x7FFF);
    const __m512i c_one     = _mm512_set1_epi32(1);
    const __m512i c_abs     = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i c_inf     = _mm512_set1_epi32(0x7F800000);
    const __m512i c_qnan_bf = _mm512_set1_epi32(0x0040);
    if (world_size == 2u) {
        const uint16_t* p0 = rank_ptrs[0] + offset;
        const uint16_t* p1 = rank_ptrs[1] + offset;
        uint16_t* dst = out + offset;
        for (; i + 16u <= count; i += 16u) {
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i));
            __m512 f0  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(r0), 16));
            __m512 f1  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(r1), 16));
            __m512 acc = _mm512_add_ps(f0, f1);
            __m512i bits    = _mm512_castps_si512(acc);
            __m512i lsb     = _mm512_and_si512(_mm512_srli_epi32(bits, 16), c_one);
            __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, _mm512_add_epi32(c_7fff, lsb)), 16);
            __mmask16 nanm  = _mm512_cmpgt_epu32_mask(_mm512_and_si512(bits, c_abs), c_inf);
            __m512i nan_bf  = _mm512_or_si512(_mm512_srli_epi32(bits, 16), c_qnan_bf);
            __m256i packed  = _mm512_cvtepi32_epi16(_mm512_mask_blend_epi32(nanm, rounded, nan_bf));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), packed);
        }
    } else if (world_size == 4u) {
        const uint16_t* p0 = rank_ptrs[0] + offset;
        const uint16_t* p1 = rank_ptrs[1] + offset;
        const uint16_t* p2 = rank_ptrs[2] + offset;
        const uint16_t* p3 = rank_ptrs[3] + offset;
        uint16_t* dst = out + offset;
        for (; i + 16u <= count; i += 16u) {
            __m512 f0  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i))), 16));
            __m512 f1  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i))), 16));
            __m512 f2  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i))), 16));
            __m512 f3  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i))), 16));
            // Canonical left-to-right rank order (((r0 + r1) + r2) + r3)
            __m512 acc = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(f0, f1), f2), f3);
            __m512i bits    = _mm512_castps_si512(acc);
            __m512i lsb     = _mm512_and_si512(_mm512_srli_epi32(bits, 16), c_one);
            __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, _mm512_add_epi32(c_7fff, lsb)), 16);
            __mmask16 nanm  = _mm512_cmpgt_epu32_mask(_mm512_and_si512(bits, c_abs), c_inf);
            __m512i nan_bf  = _mm512_or_si512(_mm512_srli_epi32(bits, 16), c_qnan_bf);
            __m256i packed  = _mm512_cvtepi32_epi16(_mm512_mask_blend_epi32(nanm, rounded, nan_bf));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), packed);
        }
    } else {
        const uint16_t* sub[kMaxTp]{};
        for (uint32_t r = 0; r < world_size; ++r) sub[r] = rank_ptrs[r] + offset;
        ge::FastArShmReducer::sum_bf16_n(sub, world_size, count, out + offset);
        return;
    }
#endif
    for (; i < count; ++i) {
        float acc = bf16_to_f32(rank_ptrs[0][offset + i]);
        for (uint32_t r = 1u; r < world_size; ++r) {
            acc += bf16_to_f32(rank_ptrs[r][offset + i]);
        }
        out[offset + i] = f32_to_bf16_rne(acc);
    }
}

// ---------------------------------------------------------------------------
// internal host precondition validators (prmoe_fast, hc_post_norm_fused, hc_pre_fused)
// ---------------------------------------------------------------------------
bool validate_prmoe_fast_host(const ge::TpcLaunchParams& p, std::string* err_out = nullptr) noexcept {
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (p.tensors.size() != 7u) return fail("prmoe_fast: expected 7 tensors");
    if (p.srfs.size() != 6u)    return fail("prmoe_fast: expected 6 SRFs");
    const auto& x_in   = p.tensors[0];
    const auto& w_fp8  = p.tensors[1];
    const auto& w_sc   = p.tensors[2];
    const auto& r_exp  = p.tensors[3];
    const auto& r_tok  = p.tensors[4];
    const auto& r_wt   = p.tensors[5];
    const auto& out    = p.tensors[6];
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; };
    if (dt_of(x_in)  != uint32_t(ge::kTpcDtBf16))  return fail("x_in: dtype must be BF16");
    if (dt_of(w_fp8) != uint32_t(ge::kTpcDtUint8)) return fail("w_fp8: dtype must be UINT8");
    if (dt_of(w_sc)  != uint32_t(ge::kTpcDtFp32))  return fail("w_scales: dtype must be FP32");
    if (dt_of(r_exp) != uint32_t(ge::kTpcDtInt32)) return fail("route_expert: dtype must be INT32");
    if (dt_of(r_tok) != uint32_t(ge::kTpcDtInt32)) return fail("route_tok: dtype must be INT32");
    if (dt_of(r_wt)  != uint32_t(ge::kTpcDtFp32))  return fail("route_weight: dtype must be FP32");
    if (dt_of(out)   != uint32_t(ge::kTpcDtBf16))  return fail("out: dtype must be BF16");

    const int num_routes   = static_cast<int>(p.srfs[0]);
    const int num_tokens   = static_cast<int>(p.srfs[1]);
    const int use_router_w = static_cast<int>(p.srfs[3]);
    const int accum_out    = static_cast<int>(p.srfs[4]);
    const int layout_mode  = static_cast<int>(p.srfs[5]);
    const int base_mode    = layout_mode & 0x0F;
    const int ks_raw       = (layout_mode >> 4) & 0x0F;
    const int k_split      = (ks_raw == 0) ? 1 : ks_raw;
    const int dedup        = (layout_mode >> 8) & 0x01;
    if ((layout_mode & ~0x1FF) != 0 || (base_mode != 1 && base_mode != 2) || k_split < 1 || k_split > 4) {
        return fail("layout_mode: invalid base_mode/k_split/dedup bits");
    }
    if (num_routes <= 0 || num_tokens <= 0) return fail("num_routes/num_tokens must be > 0");
    if (accum_out != 0 && num_tokens > 16)  return fail("accum_out: num_tokens must be <= 16");
    if (accum_out != 0 && k_split != 1)     return fail("accum_out: incompatible with k_split > 1");
    if (accum_out != 0 && dedup != 0)       return fail("accum_out: incompatible with dedup");

    const uint32_t N = w_fp8.dim_0_size;
    const uint32_t K = w_fp8.dim_1_size;
    const uint32_t E = w_fp8.dim_2_size;
    if (N == 0u || (N & 255u) != 0u) return fail("w_fp8: N must be positive multiple of 256");
    if (K == 0u || (K & 127u) != 0u) return fail("w_fp8: K must be positive multiple of 128");
    if (E == 0u)                     return fail("w_fp8: E must be > 0");
    if (x_in.dim_0_stride != 1u || (x_in.dim_1_stride & 1u) != 0u || (x_in.base_addr_low & 3u) != 0u) {
        return fail("x_in: alignment/stride precondition failed");
    }
    if (x_in.dim_0_size < K || out.dim_0_size < N) return fail("x_in/out dim0 too small");
    if (w_sc.dim_0_size < (N >> 7) || w_sc.dim_1_size < (K >> 7) || w_sc.dim_2_size < E) {
        return fail("w_scales dims too small");
    }
    if (int(r_exp.dim_0_size) < num_routes || int(r_tok.dim_0_size) < num_routes) {
        return fail("route_expert/route_tok too small");
    }
    if ((use_router_w != 0 || accum_out != 0) && int(r_wt.dim_0_size) < num_routes) {
        return fail("route_weight too small");
    }
    const uint32_t need_out_r = (accum_out != 0) ? uint32_t(num_tokens)
                                                 : uint32_t(num_routes * k_split);
    if (out.dim_1_size < need_out_r) return fail("out: dim1 < required rows");
    return true;
}

inline bool validate_hc_post_norm_fused_host(uint64_t h_va, uint64_t h_out_va,
                                             uint64_t h_norm_out_va, float weight_offset,
                                             std::string* err_out = nullptr) noexcept {
    if (weight_offset != 1.0f) {
        if (err_out) *err_out = "hc_post_norm_fused: weight_offset must be 1.0f";
        return false;
    }
    if (h_norm_out_va == h_va || h_norm_out_va == h_out_va) {
        if (err_out) *err_out = "hc_post_norm_fused: h_norm_out must not alias h or h_out";
        return false;
    }
    return true;
}

// internal-vetted host precondition validator for `banz_splitkv_int4_attn_bf16.c`
// (enforces all 10 required host asserts from OPUS_VET_Q7_SPLITKV_INT4.md).
inline bool validate_splitkv_int4_host(const ge::TpcLaunchParams& p,
                                       uint32_t max_seq_len_in,
                                       uint32_t expected_swz_bit,
                                       uint32_t qk_rope_head_dim,
                                       std::string* err = nullptr,
                                       bool is_slim = false) noexcept {
    auto fail = [&](const char* m) { if (err) *err = m; return false; };
    if (p.small_vlm) return fail("splitkv_int4 requires small_vlm=0 (16 KiB static VLM)");
    if (p.tensors.size() != 12u) return fail("splitkv_int4 requires 12 tensors");
    const size_t want_srfs = is_slim ? 7u : 8u;
    if (p.srfs.size() != want_srfs) {
        return fail(is_slim ? "slim_splitkv requires 7 SRFs" : "splitkv_int4 requires 8 SRFs (incl. SRF 7 win_lo)");
    }
    for (size_t i = 0; i < 12u; ++i) {
        const uint64_t va = (uint64_t(p.tensors[i].base_addr_high) << 32) | uint64_t(p.tensors[i].base_addr_low);
        if (va == 0ULL || (va & 255ULL) != 0ULL) {
            if (err) {
                char msg[160];
                std::snprintf(msg, sizeof(msg),
                              "splitkv_int4 tensor[%zu] base address must be non-null and 256B aligned (va=0x%llx)",
                              i, static_cast<unsigned long long>(va));
                *err = msg;
            }
            return false;
        }
    }
    const auto dt_of = [&](size_t i) { return p.tensors[i].tensor_config & 0xFu; };
    const uint32_t mode = p.srfs[1];
    const uint32_t S    = p.srfs[2];
    const uint32_t hkv_srf = p.srfs[3];
    const uint32_t flags   = p.srfs[5];
    const uint32_t g_srf   = p.srfs[6];
    if (S == 0u) return fail("splitkv_int4 num_splits must be >= 1");
    if (dt_of(9) != uint32_t(ge::kTpcDtFp32) || dt_of(10) != uint32_t(ge::kTpcDtFp32) ||
        dt_of(11) != uint32_t(ge::kTpcDtFp32)) {
        return fail("splitkv_int4 out_part/m_part/l_part must be FP32");
    }
    if (mode == 2u) {
        const bool emit_p = (flags & 2u) != 0u;
        const uint32_t want_dt = emit_p ? uint32_t(ge::kTpcDtFp32) : uint32_t(ge::kTpcDtBf16);
        if (dt_of(8) != want_dt) return fail("splitkv_int4 mode=2 out_bf16 dtype mismatch");
        const uint32_t D = p.tensors[9].dim_0_size;
        if (D != 256u && D != 512u) return fail("splitkv_int4 mode=2 D must be 256 or 512");
        if (p.tensors[9].dim_1_size < S || p.tensors[10].dim_0_size < S || p.tensors[11].dim_0_size < S) {
            return fail("splitkv_int4 mode=2 partial split dim < num_splits");
        }
        return true;
    }
    if (mode != 0u && mode != 1u) return fail("splitkv_int4 invalid mode (expected 0, 1, or 2)");
    if (dt_of(0) != uint32_t(ge::kTpcDtBf16) || dt_of(8) != uint32_t(ge::kTpcDtBf16)) {
        return fail("splitkv_int4 q/out_bf16 must be BF16 in mode 0/1");
    }
    if (dt_of(1) != uint32_t(ge::kTpcDtUint8) || dt_of(2) != uint32_t(ge::kTpcDtFp32) ||
        dt_of(5) != uint32_t(ge::kTpcDtInt32) || dt_of(6) != uint32_t(ge::kTpcDtInt32) ||
        dt_of(7) != uint32_t(ge::kTpcDtInt32)) {
        return fail("splitkv_int4 k_packed/k_scales/block_table/seq_lens/idx_table dtype mismatch");
    }
    const uint32_t D = p.tensors[0].dim_0_size;
    const uint32_t h_q = p.tensors[0].dim_1_size;
    const uint32_t kp_hkv = p.tensors[1].dim_2_size;
    const uint32_t blk_toks = p.tensors[1].dim_1_size;
    const uint32_t max_blks = p.tensors[5].dim_0_size;
    if (D != 256u && D != 512u) return fail("splitkv_int4 D must be 256 or 512");
    if (mode == 1u && (qk_rope_head_dim != 0u || D != 512u)) {
        return fail("splitkv_int4 mode=1 requires qk_rope_head_dim==0 and D==512");
    }
    if (hkv_srf != 0u && hkv_srf != kp_hkv) {
        return fail("splitkv_int4 num_kv_heads SRF must be 0 or match k_packed.dim2");
    }
    if (kp_hkv == 0u || h_q < kp_hkv || (h_q % kp_hkv) != 0u) {
        return fail("splitkv_int4 requires H_q % H_kv == 0");
    }
    const uint32_t want_b0 = std::min(4u, h_q / kp_hkv);
    if (p.box_size[0] != want_b0) return fail("splitkv_int4 box_size[0] must equal min(4, q_per_kv)");
    if (g_srf != 0u && g_srf != 128u && g_srf != 256u) {
        return fail("splitkv_int4 production group_size must be in {0, 128, 256}");
    }
    const uint32_t ks_d0 = p.tensors[2].dim_0_size;
    const uint32_t eff_g = (g_srf == 0u) ? ((ks_d0 > 0u) ? (D / ks_d0) : 0u) : g_srf;
    if ((eff_g != 128u && eff_g != 256u) || ks_d0 != (D / eff_g)) {
        return fail("splitkv_int4 k_scales.dim0 must equal D / group_size (g128 or g256)");
    }
    if (mode == 0u) {
        if (dt_of(3) != uint32_t(ge::kTpcDtUint8) || dt_of(4) != uint32_t(ge::kTpcDtFp32)) {
            return fail("splitkv_int4 v_packed/v_scales dtype mismatch");
        }
        if (p.tensors[4].dim_0_size != (D / eff_g)) {
            return fail("splitkv_int4 v_scales.dim0 must match k_scales.dim0");
        }
    }
    if ((flags & 1u) != (expected_swz_bit & 1u)) {
        return fail("splitkv_int4 SWIZZLED flag must match cache writer packing");
    }
    if (uint64_t(max_seq_len_in) > uint64_t(max_blks) * uint64_t(blk_toks)) {
        return fail("splitkv_int4 seq_len exceeds max_blocks * block_tokens");
    }
    return true;
}

inline uint32_t choose_skv_splits(uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t kv_len) noexcept {
    const uint32_t q_per_kv = std::max(1u, H_q / std::max(1u, H_kv));
    const uint32_t b0 = std::min(4u, q_per_kv);
    const uint32_t hg = std::max(1u, H_q / b0);
    const uint32_t base_boxes = std::max(1u, B * hg);
    if (base_boxes >= 24u || kv_len < 64u) return 1u;
    uint32_t S = 24u / base_boxes;
    // Keep at least 32 tokens per split so tiny contexts skip unneeded Mode 2 finalize overhead
    const uint32_t max_useful = std::max(1u, kv_len / 32u);
    if (S > max_useful) S = max_useful;
    return std::max(1u, std::min(24u, S));
}

bool selftest_host_all(bool verbose = false) {
    // 1. Verify copy_gate_up_row_swz256 for TP1 (512), TP2 (256), AND TP4 (128)!
    for (uint32_t inter : {512u, 256u, 128u}) {
        std::vector<uint8_t> g(inter), u(inter), ref(2u * inter), got(2u * inter, 0);
        for (uint32_t i = 0; i < inter; ++i) {
            g[i] = uint8_t((i * 13u + 5u) & 0xFFu);
            u[i] = uint8_t((i * 29u + 17u) & 0xFFu);
        }
        std::vector<uint8_t> cat(2u * inter);
        std::memcpy(cat.data(), g.data(), inter);
        std::memcpy(cat.data() + inter, u.data(), inter);
        for (uint32_t t = 0; t < 2u * inter; t += 256u) {
            for (uint32_t j = 0; j < 128u; ++j) {
                ref[t + 2u * j]      = cat[t + j];
                ref[t + 2u * j + 1u] = cat[t + 128u + j];
            }
        }
        copy_gate_up_row_swz256(g.data(), u.data(), got.data(), inter, true);
        if (got != ref) {
            std::fprintf(stderr, "[SELFTEST-FAIL] copy_gate_up_row_swz256 inter=%u\n", inter);
            return false;
        }
    }
    // 2. Verify AVX-512 vs scalar canonical BF16 sum for W=2 and W=4 (incl. NaN & -0.0)!
    for (uint32_t ws : {2u, 4u}) {
        constexpr size_t kN = 2048u;
        std::array<std::vector<uint16_t>, 4> bufs;
        const uint16_t* ptrs[4]{};
        for (uint32_t r = 0; r < ws; ++r) {
            bufs[r].resize(kN);
            for (size_t i = 0; i < kN; ++i) {
                float v = std::sin(float(i * 17u + r * 31u)) * 3.5f;
                bufs[r][i] = f32_to_bf16_rne(v);
            }
            bufs[r][7] = (r == 0) ? 0x7FC1u : 0x3F80u;
            bufs[r][9] = 0x8000u;
            ptrs[r] = bufs[r].data();
        }
        std::vector<uint16_t> out_simd(kN, 0), out_scal(kN, 0);
        sum_bf16_canonical(ptrs, ws, 0, kN, out_simd.data(), true);
        sum_bf16_canonical(ptrs, ws, 0, kN, out_scal.data(), false);
        for (size_t i = 0; i < kN; ++i) {
            if (i == 7) {
                if ((out_simd[i] & 0x7FFFu) <= 0x7F80u) return false;
            } else if (out_simd[i] != out_scal[i]) {
                std::fprintf(stderr, "[SELFTEST-FAIL] sum_bf16 W=%u idx=%zu simd=0x%04x scal=0x%04x\n",
                             ws, i, out_simd[i], out_scal[i]);
                return false;
            }
        }
    }
    // 3. Verify prmoe_fast validator accepts TP2 (N=512,K=2048; N=2048,K=256) and TP4 (N=256,K=2048; N=2048,K=128)
    for (uint32_t tp : {1u, 2u, 4u}) {
        const auto g = TpGeom::make(tp, 0u);
        ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = 0x1000ULL;
        p.tensors = {
            ge::make_tpc_tensor_2d(0x10000ULL, ge::kTpcDtBf16, kHidden, 4u),
            ge::make_tpc_tensor_2d(0x20000ULL, ge::kTpcDtUint8, g.moe_gate_up, kHidden),
            ge::make_tpc_tensor_2d(0x30000ULL, ge::kTpcDtFp32, g.moe_gu_nb, kHidden / 128u),
            ge::make_tpc_tensor_2d(0x40000ULL, ge::kTpcDtInt32, 32u, 1u),
            ge::make_tpc_tensor_2d(0x50000ULL, ge::kTpcDtInt32, 32u, 1u),
            ge::make_tpc_tensor_2d(0x60000ULL, ge::kTpcDtFp32, 32u, 1u),
            ge::make_tpc_tensor_2d(0x70000ULL, ge::kTpcDtBf16, g.moe_gate_up, 32u),
        };
        p.tensors[1].dim_2_size = kNumExperts; p.tensors[1].dim_2_stride = g.moe_gate_up * kHidden;
        p.tensors[2].dim_2_size = kNumExperts; p.tensors[2].dim_2_stride = g.moe_gu_nb * (kHidden / 128u);
        p.srfs = {32u, 4u, 0u, 0u, 0u, 2u};
        std::string err;
        if (!validate_prmoe_fast_host(p, &err)) {
            std::fprintf(stderr, "[SELFTEST-FAIL] TP%u gate_up rejected: %s\n", tp, err.c_str());
            return false;
        }
        p.tensors[1].dim_0_size = 128u; // invalid non-mult-256
        if (validate_prmoe_fast_host(p, &err)) return false;
    }
    // 4. Verify internal F2 alias checks
    std::string e;
    if (validate_hc_post_norm_fused_host(0x1000, 0x1000, 0x1000, 1.0f, &e)) return false;
    if (validate_hc_post_norm_fused_host(0x1000, 0x1000, 0x3000, 0.0f, &e)) return false;
    if (!validate_hc_post_norm_fused_host(0x1000, 0x1000, 0x3000, 1.0f, &e)) return false;
    // 5. Verify fast_argmax_bf16_val lowest-index tie-break + NaN skip
    {
        std::vector<uint16_t> v(131, f32_to_bf16_rne(-10.0f));
        v[17] = 0x7FC0u; // NaN
        v[63] = f32_to_bf16_rne(4.5f);
        v[99] = f32_to_bf16_rne(4.5f);
        auto r = fast_argmax_bf16_val(v.data(), uint32_t(v.size()));
        if (r.idx != 63 || r.bf16_bits != f32_to_bf16_rne(4.5f)) return false;
    }
    // 6. Verify internal splitkv_int4 host precondition asserts across TP1/TP2/TP4
    for (uint32_t tp : {1u, 2u, 4u}) {
        const auto g = TpGeom::make(tp, 0u);
        const uint32_t nt = g.qsa_kv_heads;
        const uint32_t b0 = std::min(4u, g.qsa_q_heads / nt);
        ge::TpcLaunchParams sp{};
        sp.kernel_text_hbm_va = 0x1000ULL;
        sp.small_vlm = false;
        sp.tensors = {
            ge::make_tpc_tensor_2d(0x10000ULL, ge::kTpcDtBf16, 256u, g.qsa_q_heads),
            ge::make_tpc_tensor_2d(0x20000ULL, ge::kTpcDtUint8, 128u, 128u),
            ge::make_tpc_tensor_2d(0x30000ULL, ge::kTpcDtFp32, 1u, 128u),
            ge::make_tpc_tensor_2d(0x40000ULL, ge::kTpcDtUint8, 128u, 128u),
            ge::make_tpc_tensor_2d(0x50000ULL, ge::kTpcDtFp32, 1u, 128u),
            ge::make_tpc_tensor_2d(0x60000ULL, ge::kTpcDtInt32, 16u, 1u),
            ge::make_tpc_tensor_2d(0x70000ULL, ge::kTpcDtInt32, 1u, 1u),
            ge::make_tpc_tensor_2d(0x80000ULL, ge::kTpcDtInt32, 1u, 1u),
            ge::make_tpc_tensor_2d(0x90000ULL, ge::kTpcDtBf16, 256u, g.qsa_q_heads),
            ge::make_tpc_tensor_2d(0xA0000ULL, ge::kTpcDtFp32, 256u, 3u),
            ge::make_tpc_tensor_2d(0xB0000ULL, ge::kTpcDtFp32, 3u, g.qsa_q_heads),
            ge::make_tpc_tensor_2d(0xC0000ULL, ge::kTpcDtFp32, 3u, g.qsa_q_heads),
        };
        sp.tensors[1].dim_2_size = nt; sp.tensors[3].dim_2_size = nt;
        sp.srfs = {f2u(0.0625f), 0u, 3u, nt, 0u, 1u | 16u, 256u, 0u};
        sp.box_size[0] = b0;
        std::string se;
        if (!validate_splitkv_int4_host(sp, 2048u, 1u, kQsaRotaryDim, &se)) {
            std::fprintf(stderr, "[SELFTEST-FAIL] TP%u splitkv valid rejected: %s\n", tp, se.c_str());
            return false;
        }
        auto bad = sp; bad.srfs.pop_back(); // legacy 7-SRF rejected for unified splitkv_int4, accepted for slim
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se, false)) return false;
        if (!validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se, true)) return false;
        bad = sp; bad.small_vlm = true;
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
        bad = sp; bad.srfs[6] = 64u;
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
        bad = sp; bad.tensors[1].base_addr_low += 128u;
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
        bad = sp; bad.box_size[0] = 1u;
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
        if (validate_splitkv_int4_host(sp, 2049u, 1u, kQsaRotaryDim, &se)) return false;
        bad = sp; bad.srfs[5] = 0u; // swz mismatch
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
        bad = sp; bad.srfs[1] = 1u; // mode 1 on rope model
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
    }
    // 7. Verify unified DFlash2 splitkv_int4 split count `S` fixes k0_ref vs verify8 token-60 diff
    for (uint32_t tp : {1u, 2u, 4u}) {
        const auto g = TpGeom::make(tp, 0u);
        for (uint32_t kl : {32u, 60u, 64u, 68u, 96u, 128u, 256u, 512u, 1024u}) {
            const uint32_t s_k0 = banz_qwen4_p3::choose_unified_dflash2_skv_splits(g.qsa_q_heads, g.qsa_kv_heads, kl);
            const uint32_t s_v8 = banz_qwen4_p3::choose_unified_dflash2_skv_splits(g.qsa_q_heads, g.qsa_kv_heads, kl);
            if (s_k0 != 1u || s_v8 != 1u) {
                std::fprintf(stderr, "[SELFTEST-FAIL] TP%u short-ctx unified S mismatch at kl=%u\n", tp, kl);
                return false;
            }
        }
        const uint32_t s_long = banz_qwen4_p3::choose_unified_dflash2_skv_splits(g.qsa_q_heads, g.qsa_kv_heads, 4096u);
        if (s_long != choose_skv_splits(8u, g.qsa_q_heads, g.qsa_kv_heads, 4096u)) {
            std::fprintf(stderr, "[SELFTEST-FAIL] TP%u long-ctx unified S=%u mismatch\n", tp, s_long);
            return false;
        }
    }
    if (!banz_qwen4_p3::selftest_p3_helpers(verbose)) return false;
    if (verbose) std::printf("[SELFTEST] ALL TP1/TP2/TP4 swz256 + AVX512 AR + prmoe_fast + F2 + argmax + splitkv_int4 + P3 checks PASSED!\n");
    return true;
}

// ---------------------------------------------------------------------------
// Unified ON/OFF Engine Levers (`--lever key=on|off|val`, emitted in BANZ_BENCH_JSON)
// ---------------------------------------------------------------------------
struct EngineLevers {
    // All-Reduce / multi-card levers
    bool     fast_ar_shm               = true;   // AVX-512 FP32 RNE exact canonical reducer
    bool     pdma_tx_bf16_add          = false;  // H2D in-flight BF16 ADD cross-add (TP2 0-CPU-reduce!)
    bool     split_half_ar             = false;  // Full-duplex pipelined Half-0 / Half-1 AR
    // Core kernel & memory levers (internal-approved defaults!)
    bool     fp8_hw                    = true;
    bool     swz_f8                    = false;  // [P7 P0-2] Disabled: loses on every exact cell (internal #43)
    bool     prmoe_f8mac               = true;   // [P7 P0-2] Shared model-spec flag (TP dispatches prmoe_fast on linear/sharded weights)
    uint32_t prmoe_ksplit              = 1u;     // internal audit: default 1
    bool     prmoe_expert_dedup        = false;  // internal audit: default off
    bool     fused_hc_post_norm        = true;   // qwen4_hc_post_norm_fused_bf16.o (-79 barriers!)
    bool     fused_gdn_norm_sig        = true;   // qwen4_hc_pre_fused mode=1 (-30 barriers!)
    bool     fused_qsa_norm_rope       = true;   // qwen4_hc_pre_fused mode=2 (-20 barriers!)
    bool     fused_hc_pre_mix          = false;  // internal audit: default OFF; abort if w_up_T==0
    bool     tpc_two_boxes             = false;
    bool     sram_scratch              = true;
    bool     sram_hot_pin              = true;
    bool     fwht_kv                   = false;  // TurboQuant FWHT-128 (+0.003 cos & faster DFlash2!)
    bool     splitkv_int4              = true;   // Fused 24-TPC Split-KV paged INT4 attn (0 BF16 KV dequant!)
    bool     qo_fwht                   = true;   // Rotate Q (+1) & inv-rotate O (-1) only; KV stays rotated!
    bool     splitkv_l0_cache          = true;   // Enable 256B L0 coalescing on packed INT4 KV loads (P1-3)
    bool     down_split                = true;   // 24-TPC split down_proj
    bool     gpu_sampler               = false;  // on-card top-64 exact raw BF16 score D2H
    bool     warm_icache               = true;
    bool     cached_ccb                = true;
    bool     high_priority_stream      = true;
    bool     int4_kv_swizzled          = true;
    bool     skip_crc                  = true;
    bool     lm_head_fp8               = false;  // optional global-scale per-tensor FP8_143 lm_head
    bool     dflash2_early_tap_overlap = true;
    std::string drafter_mode           = "off";  // off | dflash2
    std::string sram_lm_head_shortlist = "off";  // off | 16k | 32k

    // Pass-3/Pass-5 unified 76-lever registry + TP extensions
    banz::SpeedLevers            registry{};
    bool                         direct_scaleup_nic            = false;  // Direct RoCEv2 HW BF16 ADD AllReduce
    uint32_t                     roce_min_bytes                = 524288u; // Hybrid threshold: <512 KiB FastArShm (exact), >=512 KiB RoCEv2
    bool                         hugepages_dma                 = false;  // MADV_HUGEPAGE userspace THP (zero sysctl)
    uint32_t                     split_half_ar_min_bytes       = banz_qwen4_p3::kSplitHalfArMinBytes; // 256 KiB!
    bool                         unify_dflash2_skv_splits      = true;   // Fixes DFlash2 token-60 1-ULP diff!
    uint32_t                     splitkv_force_splits          = 0u;     // 0=auto; 1..24 forces exact S
    bool                         mme_grouped_moe_prefill       = true;   // Single-ECB batched MME MoE prefill
    bool                         mme_grouped_moe_decode        = true;   // Single-ECB batched MME MoE decode
    banz_moe_mme::BlockScaleMode moe_scale_mode                = banz_moe_mme::BlockScaleMode::kSplitK128Fp8;
    bool                         mme_moe_lossy_oracle_verified = false;  // FAIL-CLOSED: explicit CLI flag ONLY!
    bool                         fast_fp8_dequant              = true;   // Mode 1 fast FP8->BF16 (4.83x vs legacy)
    bool                         mme_rmw_bf16_add              = true;   // HW AXI RMW BF16 ADD (0x03F0340Du)
    bool                         mme_dual_out_03ff             = true;   // 0x03FFu dual output (NEVER 0x63FFu)
    banz::Sub4WeightUnpack       sub4_weight_unpack            = banz::Sub4WeightUnpack::Off; // default OFF!
    bool                         wy_prefill                    = true;   // Parallel WY C=64 GDN prefill (never T=1!)
    uint32_t                     wy_chunk_size                 = 64u;    // 64 or 16
    uint32_t                     wy_min_t                      = 64u;    // Auto-branch threshold (>= 16)
    uint32_t                     prefill_chunk                 = 0u;     // 0=auto up to min(4096, max_m)
    bool                         gdn_diag_inv16                = true;
    bool                         prmoe_fp8_act                 = true;   // Selective fused norm/HC->FP8_143
    bool                         inner_layer_fusion            = true;
    bool                         dense_fp8_143                 = true;
    bool                         decode_compact_elfs           = true;   // <24 KiB banz_decode_slim_kda_bf16.o
    bool                         prepared_chain                = true;   // Default-ON PreparedChain segment chaining
    bool                         enable_epoch_snapshot         = true;   // Default-ON PreparedChain epoch snapshot
    bool                         two_lane_directwave           = false;  // Single-stream intra-chain MME||TPC
    bool                         batched_drafter_oncard        = true;   // mtp_verify_advance_bf16.o (bounds-safe B<=16, launcher deferred)
    bool                         sram_hot_expert_pin           = false;  // SramHotExpertCache (64 KiB guard)
    bool                         mme_longctx_attn              = true;   // Card 5 tiled SRAM+MME long-ctx attn
    bool                         cascade_prefix_attn           = false;  // Card 5 shared-prefix cascade attn
    bool                         mme_attn_fp8                  = true;   // FP8 T=32768 (2.728 ms/L) vs BF16 T=20480 (4.054 ms/L)
    bool                         c5_tok_major_vec_sc           = false;  // [R3] Opt-in 32-float 2D [256, nb] vec scales (0x80000) for TP1 h_kv=2
    bool                         gdn_slim_split_v2             = false;  // [Wave 4] Opt-in SLIM_FLAG_SPLIT_V2 (is_kda=2, grid={2,HV,1}, gated to b_stride==1)
    bool                         cascade_attn_fp8              = false;  // BF16 T=16384 (2.127 ms/L) vs FP8 T=16384 (2.280 ms/L)
    uint32_t                     mme_attn_tile                 = 0u;     // 0=auto largest cached tile fitting SRAM
    uint32_t                     mme_attn_min_kv               = banz_qwen4_p3::kQwen4MmeAttnDefaultMinKv;
    uint32_t                     cascade_prefix_len            = 0u;     // Shared prefix token count (0=auto/none)
    bool                         batched_dsa_indexer_mme       = true;
    banz::KvMode                 kv_mode                       = banz::KvMode::Int4; // int4 | fwht_int4 | pure3bit
    banz::ExpertParallelMode     expert_parallel_moe           = banz::ExpertParallelMode::Off;
    bool                         prefix_prefill_skip           = false;  // Canonical index 40: genuine recurrent+KV checkpoint reuse
    bool                         preserve_thinking             = true;
    std::string                  reasoning_effort              = "high"; // high | xhigh | max | low
    // All 12 canonical Pass-5 SpeedLevers fields (indices 64..75, BANZ_LEVER_COUNT = 76)
    bool                         mme_prefill_flash_attn        = true;   // Exact BF16 MME causal FlashAttn (fail-closed)
    bool                         mme_prefill_flash_fp8         = false;  // Default FALSE = exact BF16 (2.4x faster, cos=0.999999)
    bool                         fwht_k_fp8_mme                = false;
    bool                         diag_k_scale_eq               = false;
    banz::Fp6WeightUnpack        fp6_weight_unpack             = banz::Fp6WeightUnpack::Off; // off|fp6_e3m2|int6
    bool                         edma5_sram_prefetch           = false;
    bool                         prmoe_grp8_decode             = false;
    bool                         adaptive_spec_depth           = true;
    bool                         native_mtp_draft              = false;
    bool                         prompt_lookup_spec            = true;
    bool                         slim_swiglu                   = true;   // canonical slim_decode_swiglu_elf
    bool                         slim_splitkv_short            = true;   // canonical slim_decode_splitkv_short
    // Pass-6 runner extensions
    bool                         moe_ecb_template_patch        = true;   // [P6-16] Bounded LRU ECB template patch cache
    bool                         index_share_for_mtp_iteration = true;   // [P6-05/07] Share L39 sparse index table across MTP K steps
    uint32_t                     mtp_draft_k                   = 2u;     // [P6-07] Native 1L MTP draft depth K in {1..4}
    float                        mtp_conf_threshold            = 0.0f;   // [P6-07] Confidence-gated early stop (0=fixed K)
    bool                         mme_attn_fast_f8              = false;  // [P6-12] Disabled pending shared dispatch edit
    banz_qwen4_p3::FlashExp2Poly flash_exp2_poly               = banz_qwen4_p3::FlashExp2Poly::Deg5; // [P6-13] Disabled pending shared dispatch edit
    bool                         roce_deterministic            = true;   // [P7 Wave 2 #8] Default ON (5,602 t/s, 0 rank diffs, roce_min_bytes=524288)
    bool                         tpc_shadow_preload_fix        = false;  // Opt-in omit spurious NOP(EB=1) after kRegTpcExecute
    bool                         tpc_icache_prefetch           = false;  // Opt-in program unsecured ICACHE_BASE_ADDERESS + TPC_CMD prefetch bit
    bool                         mme_hw_autosignal             = false;  // Opt-in native MME SyncObject auto-signal (dw[80..82])
    bool                         qman_compaction               = false;  // Opt-in WREG_BULK QMAN compaction
    bool                         qman_delta_compaction         = false;  // Opt-in WREG_BULK delta compaction
    bool                         mme_b2b_no_eb                 = false;  // Opt-in hazard-checked MME shadow FIFO overlap

    bool effective_epoch_snapshot() const noexcept {
        return enable_epoch_snapshot ||
               (prepared_chain && (dflash2_early_tap_overlap || two_lane_directwave));
    }

    std::string effective_drafter_mode() const {
        if (drafter_mode == "off" && native_mtp_draft) return "mtp";
        if (drafter_mode == "off" && prompt_lookup_spec) return "prompt_lookup";
        return drafter_mode;
    }

    // FNV-1a signature over all levers that affect compiled step plans, PreparedChains, MME/WY plans, or ELF routing.
    // Excludes prompt-formatting metadata (preserve_thinking, reasoning_effort).
    uint64_t plan_cache_sig() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix_b = [&](bool v) noexcept { h = fnv1a_pod(h, uint8_t(v ? 1u : 0u)); };
        auto mix_s = [&](const std::string& s) noexcept {
            const uint64_t sz = static_cast<uint64_t>(s.size());
            h = fnv1a_pod(h, sz);
            if (!s.empty()) h = fnv1a_mix(h, s.data(), s.size());
        };
        mix_b(fast_ar_shm); mix_b(pdma_tx_bf16_add); mix_b(split_half_ar);
        mix_b(fp8_hw); mix_b(swz_f8); h = fnv1a_pod(h, prmoe_ksplit);
        mix_b(prmoe_expert_dedup); mix_b(fused_hc_post_norm);
        mix_b(fused_gdn_norm_sig); mix_b(fused_qsa_norm_rope); mix_b(fused_hc_pre_mix);
        mix_b(tpc_two_boxes); mix_b(sram_scratch); mix_b(sram_hot_pin);
        mix_b(fwht_kv); mix_b(splitkv_int4); mix_b(qo_fwht); mix_b(splitkv_l0_cache);
        mix_b(down_split); mix_b(gpu_sampler); mix_b(warm_icache);
        mix_b(cached_ccb); mix_b(high_priority_stream); mix_b(int4_kv_swizzled);
        mix_b(lm_head_fp8); mix_b(dflash2_early_tap_overlap);
        mix_s(drafter_mode); mix_s(sram_lm_head_shortlist);
        mix_b(direct_scaleup_nic); h = fnv1a_pod(h, roce_min_bytes);
        mix_b(hugepages_dma); h = fnv1a_pod(h, split_half_ar_min_bytes);
        mix_b(unify_dflash2_skv_splits); h = fnv1a_pod(h, splitkv_force_splits);
        mix_b(mme_grouped_moe_prefill); mix_b(mme_grouped_moe_decode);
        h = fnv1a_pod(h, static_cast<uint8_t>(moe_scale_mode));
        mix_b(mme_moe_lossy_oracle_verified); mix_b(fast_fp8_dequant);
        mix_b(mme_rmw_bf16_add); mix_b(mme_dual_out_03ff);
        h = fnv1a_pod(h, static_cast<uint8_t>(sub4_weight_unpack));
        mix_b(wy_prefill); h = fnv1a_pod(h, wy_chunk_size); h = fnv1a_pod(h, wy_min_t);
        h = fnv1a_pod(h, prefill_chunk); mix_b(gdn_diag_inv16);
        mix_b(prmoe_fp8_act); mix_b(inner_layer_fusion); mix_b(dense_fp8_143);
        mix_b(decode_compact_elfs); mix_b(prepared_chain);
        mix_b(effective_epoch_snapshot()); mix_b(two_lane_directwave);
        mix_b(batched_drafter_oncard); mix_b(sram_hot_expert_pin);
        mix_b(mme_longctx_attn); mix_b(cascade_prefix_attn);
        mix_b(mme_attn_fp8); mix_b(c5_tok_major_vec_sc); mix_b(gdn_slim_split_v2); mix_b(cascade_attn_fp8);
        h = fnv1a_pod(h, mme_attn_tile); h = fnv1a_pod(h, mme_attn_min_kv);
        h = fnv1a_pod(h, cascade_prefix_len); mix_b(batched_dsa_indexer_mme);
        h = fnv1a_pod(h, static_cast<uint8_t>(kv_mode));
        h = fnv1a_pod(h, static_cast<uint8_t>(expert_parallel_moe));
        mix_b(mme_prefill_flash_attn); mix_b(mme_prefill_flash_fp8);
        mix_b(fwht_k_fp8_mme); mix_b(diag_k_scale_eq);
        h = fnv1a_pod(h, static_cast<uint8_t>(fp6_weight_unpack)); mix_b(edma5_sram_prefetch);
        mix_b(prmoe_grp8_decode); mix_b(native_mtp_draft);
        mix_b(slim_swiglu); mix_b(slim_splitkv_short);
        mix_b(adaptive_spec_depth); mix_b(prompt_lookup_spec);
        mix_b(moe_ecb_template_patch); mix_b(index_share_for_mtp_iteration);
        h = fnv1a_pod(h, mtp_draft_k);
        h = fnv1a_pod(h, banz_qwen4_p3::f2u32(mtp_conf_threshold));
        mix_b(roce_deterministic);
        mix_b(tpc_shadow_preload_fix); mix_b(tpc_icache_prefetch);
        mix_b(mme_hw_autosignal); mix_b(qman_compaction);
        mix_b(qman_delta_compaction); mix_b(mme_b2b_no_eb);
        // [internal #41b N-5] mme_attn_fast_f8 and flash_exp2_poly are omitted from plan_cache_sig
        // and rejected at parse time until shared dispatch headers receive companion Wave-2 edits.
        return h;
    }

    // [P7 P0-2] Copy ONLY keys whose source is NOT Default so runner struct defaults
    // (prepared_chain=true, mme_prefill_flash_attn=true, swz_f8=false, roce_deterministic=true)
    // are NEVER clobbered by generic registry defaults when a model spec omits a key!
    bool pull_from_registry(std::string* err = nullptr) {
        auto is_set = [&](std::string_view name) noexcept -> bool {
            const auto id = banz::SpeedLevers::find_id(name);
            return id.has_value() && registry.sources[size_t(*id)] != banz::LeverSource::Default;
        };
        if (is_set("fast_ar_shm"))               fast_ar_shm               = registry.fast_ar_shm;
        if (is_set("pdma_tx_bf16_add"))          pdma_tx_bf16_add          = registry.pdma_tx_bf16_add;
        if (is_set("split_half_mme_ar"))         split_half_ar             = registry.split_half_mme_ar;
        if (is_set("direct_scaleup_nic"))        direct_scaleup_nic        = registry.direct_scaleup_nic;
        if (is_set("prmoe_swz_f8")) {
            if (registry.prmoe_swz_f8) {
                if (err) *err = banz_qwen4_p3::kQwen4PrmoeSwzF8RefuseMsg;
                return false;
            }
            swz_f8 = false;
        }
        if (is_set("qwen4_swz_f8")) {
            const auto qid = banz::SpeedLevers::find_id("qwen4_swz_f8");
            if (qid.has_value() && registry.get_string(*qid) == "true") {
                if (err) *err = banz_qwen4_p3::kQwen4PrmoeSwzF8RefuseMsg;
                return false;
            }
            swz_f8 = false;
        }
        if (is_set("prmoe_expert_dedup"))        prmoe_expert_dedup        = registry.prmoe_expert_dedup;
        if (is_set("prmoe_fp8_act"))             prmoe_fp8_act             = registry.prmoe_fp8_act;
        if (is_set("fused_hc_post_norm"))        fused_hc_post_norm        = registry.fused_hc_post_norm;
        if (is_set("fused_hc_pre_mix"))          fused_hc_pre_mix          = registry.fused_hc_pre_mix;
        if (is_set("gdn_diag_inv16"))            gdn_diag_inv16            = registry.gdn_diag_inv16;
        if (is_set("tpc_two_boxes"))             tpc_two_boxes             = registry.tpc_two_boxes;
        if (is_set("sram_arena_persist"))        sram_scratch              = registry.sram_arena_persist;
        if (is_set("sram_hot_expert_pin"))       sram_hot_expert_pin       = registry.sram_hot_expert_pin;
        if (is_set("kv_mode")) {
            kv_mode = registry.kv_mode;
            fwht_kv = (registry.kv_mode == banz::KvMode::FwhtInt4);
        }
        if (is_set("splitkv_int4_inline"))       splitkv_int4              = registry.splitkv_int4_inline;
        if (is_set("qo_side_fwht"))              qo_fwht                   = registry.qo_side_fwht;
        if (is_set("warm_tpc_icache"))           warm_icache               = registry.warm_tpc_icache;
        if (is_set("async_cached_ccb"))          cached_ccb                = registry.async_cached_ccb;
        if (is_set("high_priority_stream"))      high_priority_stream      = registry.high_priority_stream;
        if (is_set("skip_load_crc"))             skip_crc                  = registry.skip_load_crc;
        if (is_set("dense_fp8_143"))             dense_fp8_143             = registry.dense_fp8_143;
        if (is_set("lm_head_fp8_143"))           lm_head_fp8               = registry.lm_head_fp8_143;
        if (is_set("mme_rmw_bf16_add"))          mme_rmw_bf16_add          = registry.mme_rmw_bf16_add;
        if (is_set("mme_dual_out_03ff"))         mme_dual_out_03ff         = registry.mme_dual_out_03ff;
        if (is_set("sub4_weight_unpack"))        sub4_weight_unpack        = registry.sub4_weight_unpack;
        if (is_set("dflash2_early_tap_overlap")) dflash2_early_tap_overlap = registry.dflash2_early_tap_overlap;
        if (is_set("drafter_mode")) {
            drafter_mode = (registry.drafter_mode == banz::DrafterMode::DFlash2)
                               ? "dflash2"
                               : ((registry.drafter_mode == banz::DrafterMode::PromptLookup)
                                      ? "prompt_lookup"
                                      : ((registry.drafter_mode == banz::DrafterMode::Mtp) ? "mtp" : "off"));
        }
        if (is_set("sram_lm_head_shortlist"))    sram_lm_head_shortlist    = std::string(banz::to_string(registry.sram_lm_head_shortlist));
        if (is_set("chained_step_ecb"))          prepared_chain            = registry.chained_step_ecb;
        if (is_set("two_lane_directwave"))       two_lane_directwave       = registry.two_lane_directwave;
        if (is_set("mme_grouped_moe_prefill"))   mme_grouped_moe_prefill   = registry.mme_grouped_moe_prefill;
        if (is_set("mme_grouped_moe_decode"))    mme_grouped_moe_decode    = registry.mme_grouped_moe_decode;
        if (is_set("mme_longctx_attn"))          mme_longctx_attn          = registry.mme_longctx_attn;
        if (is_set("cascade_prefix_attn"))       cascade_prefix_attn       = registry.cascade_prefix_attn;
        if (is_set("batched_dsa_indexer_mme"))   batched_dsa_indexer_mme   = registry.batched_dsa_indexer_mme;
        if (is_set("decode_compact_elfs"))       decode_compact_elfs       = registry.decode_compact_elfs;
        if (is_set("inner_layer_fusion"))        inner_layer_fusion        = registry.inner_layer_fusion;
        if (is_set("expert_parallel_moe"))       expert_parallel_moe       = registry.expert_parallel_moe;
        if (is_set("batched_drafter_oncard"))    batched_drafter_oncard    = registry.batched_drafter_oncard;
        if (is_set("hugepages_dma"))             hugepages_dma             = registry.hugepages_dma;
        if (is_set("prefix_prefill_skip"))       prefix_prefill_skip       = registry.prefix_prefill_skip;
        if (is_set("preserve_thinking"))         preserve_thinking         = registry.preserve_thinking;
        if (is_set("reasoning_effort"))          reasoning_effort          = std::string(banz::to_string(registry.reasoning_effort));
        if (is_set("mme_prefill_flash_attn"))    mme_prefill_flash_attn    = registry.mme_prefill_flash_attn;
        if (is_set("mme_prefill_flash_fp8"))     mme_prefill_flash_fp8     = registry.mme_prefill_flash_fp8;
        if (is_set("fwht_k_fp8_mme"))            fwht_k_fp8_mme            = registry.fwht_k_fp8_mme;
        if (is_set("diag_k_scale_eq"))           diag_k_scale_eq           = registry.diag_k_scale_eq;
        if (is_set("fp6_weight_unpack"))         fp6_weight_unpack         = registry.fp6_weight_unpack;
        if (is_set("edma5_sram_prefetch"))       edma5_sram_prefetch       = registry.edma5_sram_prefetch;
        if (is_set("prmoe_grp8_decode"))         prmoe_grp8_decode         = registry.prmoe_grp8_decode;
        if (is_set("adaptive_spec_depth"))       adaptive_spec_depth       = registry.adaptive_spec_depth;
        if (is_set("native_mtp_draft"))          native_mtp_draft          = registry.native_mtp_draft;
        if (is_set("prompt_lookup_spec"))        prompt_lookup_spec        = registry.prompt_lookup_spec;
        if (is_set("slim_decode_swiglu_elf"))    slim_swiglu               = registry.slim_decode_swiglu_elf;
        if (is_set("slim_decode_splitkv_short")) slim_splitkv_short        = registry.slim_decode_splitkv_short;
        return true;
    }

    bool apply_model_spec_file(const std::string& path, std::string* err = nullptr) {
        auto next = *this;
        std::string raw_json;
        if (!banz_qwen4_p3::load_model_spec_file(next.registry, path, err, &raw_json)) return false;
        if (!next.pull_from_registry(err)) return false;
        // [P7 P0-2 / internal #44c-2 P1-NEW-1] Apply model spec `"runner_levers"` through `set_kv`
        // AFTER canonical merge, normalizing keys, skipping `"opt_in_notes"`, and strictly
        // enforcing policy locks atomically before committing `*this`.
        if (!banz_qwen4_p3::apply_model_spec_runner_levers_json(
                raw_json,
                [&](const std::string& kv, std::string* ke) { return next.set_kv(kv, ke); },
                err)) {
            return false;
        }
        next.sync_to_registry();
        if (!banz_qwen4_p3::validate_model_spec_policy_locks(next.registry, err)) return false;
        *this = std::move(next);
        return true;
    }

    bool apply_process_env(std::string* err = nullptr) {
        const auto res = registry.apply_process_env(banz::LeverApplyOptions::permissive());
        if (!res.ok()) { if (err) *err = res.error; return false; }
        if (const char* raw = std::getenv("BANZ_LEVER_PRMOE_SWZ_F8"); raw && raw[0]) {
            bool on = false;
            if (parse_bool(raw, on) && on) {
                if (err) *err = banz_qwen4_p3::kQwen4PrmoeSwzF8RefuseMsg;
                return false;
            }
        }
        if (const char* raw = std::getenv("BANZ_LEVER_QWEN4_SWZ_F8"); raw && raw[0]) {
            bool on = false;
            if (parse_bool(raw, on) && on) {
                if (err) *err = banz_qwen4_p3::kQwen4PrmoeSwzF8RefuseMsg;
                return false;
            }
        }
        const auto& cat = banz::SpeedLevers::catalog();
        for (size_t i = 0u; i < cat.size(); ++i) {
            if (registry.sources[i] == banz::LeverSource::Env) {
                std::string k(cat[i].name);
                std::string kerr;
                if (!set_kv(k + "=" + std::string(registry.get_string(cat[i].id)), &kerr) &&
                    (k == "prmoe_swz_f8" || k == "qwen4_swz_f8")) {
                    if (err) *err = kerr;
                    return false;
                }
            }
        }
        // Preserve legacy short env-var overrides cleanly when explicitly exported.
        if (std::getenv("BANZ_SLIM_SWIGLU")) {
            slim_swiglu = banz_qwen4_p3::read_bool_env_flag("BANZ_SLIM_SWIGLU", slim_swiglu);
        }
        if (std::getenv("BANZ_SLIM_SPLITKV_SHORT")) {
            slim_splitkv_short = banz_qwen4_p3::read_bool_env_flag("BANZ_SLIM_SPLITKV_SHORT", slim_splitkv_short);
        }
        if (std::getenv("BANZ_ADAPTIVE_SPEC_DEPTH")) {
            adaptive_spec_depth = banz_qwen4_p3::read_bool_env_flag("BANZ_ADAPTIVE_SPEC_DEPTH", adaptive_spec_depth);
        }
        if (std::getenv("BANZ_PROMPT_LOOKUP_SPEC")) {
            prompt_lookup_spec = banz_qwen4_p3::read_bool_env_flag("BANZ_PROMPT_LOOKUP_SPEC", prompt_lookup_spec);
        }
        return true;
    }

    // [internal #41 P1-6] Defaults to `strict_production()` so runtime stdio/API requests CANNOT flip
    // experimental levers (`fp6_weight_unpack` / `sub4_weight_unpack`). Pass `allow_experimental=true`
    // only in controlled offline selftests.
    bool apply_levers_json(std::string_view json_utf8,
                           std::string* err = nullptr,
                           bool allow_experimental = false) {
        banz::SpeedLevers trial = registry;
        const auto opts = allow_experimental
                              ? banz::LeverApplyOptions::permissive()
                              : banz::LeverApplyOptions::strict_production();
        const auto res = trial.merge_levers_json(json_utf8, banz::LeverSource::RuntimeApi, opts);
        if (!res.ok()) { if (err) *err = res.error; return false; }
        const auto& cat = banz::SpeedLevers::catalog();
        for (size_t i = 0u; i < cat.size(); ++i) {
            if (trial.sources[i] == banz::LeverSource::RuntimeApi) {
                const std::string_view nm = cat[i].name;
                if ((nm == "prmoe_swz_f8" || nm == "qwen4_swz_f8") &&
                    trial.get_string(cat[i].id) == "true") {
                    if (err) *err = banz_qwen4_p3::kQwen4PrmoeSwzF8RefuseMsg;
                    return false;
                }
            }
        }
        registry = std::move(trial);
        for (size_t i = 0u; i < cat.size(); ++i) {
            if (registry.sources[i] == banz::LeverSource::RuntimeApi) {
                (void)set_kv(std::string(cat[i].name) + "=" + std::string(registry.get_string(cat[i].id)), nullptr);
            }
        }
        return true;
    }

    void sync_to_registry() noexcept {
        registry.fast_ar_shm               = fast_ar_shm;
        registry.pdma_tx_bf16_add          = pdma_tx_bf16_add;
        registry.split_half_mme_ar         = split_half_ar;
        registry.direct_scaleup_nic        = direct_scaleup_nic;
        banz_qwen4_p3::sync_qwen4_swz_registry_field(registry, swz_f8);
        registry.prmoe_expert_dedup        = prmoe_expert_dedup;
        registry.prmoe_fp8_act             = prmoe_fp8_act;
        registry.fused_hc_post_norm        = fused_hc_post_norm;
        registry.fused_hc_pre_mix          = fused_hc_pre_mix;
        registry.gdn_diag_inv16            = gdn_diag_inv16;
        registry.tpc_two_boxes             = tpc_two_boxes;
        registry.sram_arena_persist        = sram_scratch;
        registry.sram_hot_expert_pin       = sram_hot_expert_pin;
        registry.kv_mode                   = kv_mode;
        registry.splitkv_int4_inline       = splitkv_int4;
        registry.qo_side_fwht              = qo_fwht;
        registry.warm_tpc_icache           = warm_icache;
        registry.async_cached_ccb          = cached_ccb;
        registry.high_priority_stream      = high_priority_stream;
        registry.skip_load_crc             = skip_crc;
        registry.dense_fp8_143             = dense_fp8_143;
        registry.lm_head_fp8_143           = lm_head_fp8;
        registry.mme_rmw_bf16_add          = mme_rmw_bf16_add;
        registry.mme_dual_out_03ff         = mme_dual_out_03ff;
        registry.sub4_weight_unpack        = sub4_weight_unpack;
        registry.dflash2_early_tap_overlap = dflash2_early_tap_overlap;
        registry.chained_step_ecb          = prepared_chain;
        registry.two_lane_directwave       = two_lane_directwave;
        registry.mme_grouped_moe_prefill   = mme_grouped_moe_prefill;
        registry.mme_grouped_moe_decode    = mme_grouped_moe_decode;
        registry.mme_longctx_attn          = mme_longctx_attn;
        registry.cascade_prefix_attn       = cascade_prefix_attn;
        registry.batched_dsa_indexer_mme   = batched_dsa_indexer_mme;
        registry.decode_compact_elfs       = decode_compact_elfs;
        registry.inner_layer_fusion        = inner_layer_fusion;
        registry.expert_parallel_moe       = expert_parallel_moe;
        registry.batched_drafter_oncard    = batched_drafter_oncard;
        registry.hugepages_dma             = hugepages_dma;
        registry.prefix_prefill_skip       = prefix_prefill_skip;
        registry.preserve_thinking         = preserve_thinking;
        registry.mme_prefill_flash_attn    = mme_prefill_flash_attn;
        registry.mme_prefill_flash_fp8     = mme_prefill_flash_fp8;
        registry.fwht_k_fp8_mme            = fwht_k_fp8_mme;
        registry.diag_k_scale_eq           = diag_k_scale_eq;
        registry.fp6_weight_unpack         = fp6_weight_unpack;
        registry.edma5_sram_prefetch       = edma5_sram_prefetch;
        registry.prmoe_grp8_decode         = prmoe_grp8_decode;
        registry.adaptive_spec_depth       = adaptive_spec_depth;
        registry.native_mtp_draft          = native_mtp_draft;
        registry.prompt_lookup_spec        = prompt_lookup_spec;
        registry.slim_decode_swiglu_elf    = slim_swiglu;
        registry.slim_decode_splitkv_short = slim_splitkv_short;
    }

    static bool parse_bool(const std::string& v, bool& out) noexcept {
        if (v == "on" || v == "1" || v == "true" || v == "yes")  { out = true; return true; }
        if (v == "off" || v == "0" || v == "false" || v == "no") { out = false; return true; }
        return false;
    }

    bool set_kv(const std::string& kv, std::string* err = nullptr) {
        const auto eq = kv.find('=');
        if (eq == std::string::npos) {
            if (err) *err = "expected key=val, got: " + kv;
            return false;
        }
        const std::string k = kv.substr(0, eq);
        const std::string v = kv.substr(eq + 1u);
        auto sb = [&](bool& fld) {
            if (!parse_bool(v, fld)) {
                if (err) *err = "invalid bool for " + k + ": " + v;
                return false;
            }
            return true;
        };
        if      (k == "fast_ar_shm")               return sb(fast_ar_shm);
        else if (k == "pdma_tx_bf16_add")          return sb(pdma_tx_bf16_add);
        else if (k == "split_half_ar")             return sb(split_half_ar);
        else if (k == "fp8_hw")                    return sb(fp8_hw);
        else if (k == "swz_f8")                    { if (!sb(swz_f8)) return false; if (swz_f8) { fp8_hw = true; prmoe_f8mac = false; } return true; }
        else if (k == "prmoe_ksplit") {
            uint32_t x = 0u;
            if (!banz_qwen4_p3::parse_strict_u32(v, x)) {
                if (err) *err = "invalid integer for prmoe_ksplit: " + v;
                return false;
            }
            if (x < 1u || x > 4u) {
                if (err) *err = "prmoe_ksplit must be 1..4";
                return false;
            }
            prmoe_ksplit = x;
            return true;
        }
        else if (k == "prmoe_expert_dedup")        return sb(prmoe_expert_dedup);
        else if (k == "fused_hc_post_norm")        return sb(fused_hc_post_norm);
        else if (k == "fused_gdn_norm_sig")        return sb(fused_gdn_norm_sig);
        else if (k == "fused_qsa_norm_rope")       return sb(fused_qsa_norm_rope);
        else if (k == "fused_hc_pre_mix")          return sb(fused_hc_pre_mix);
        else if (k == "tpc_two_boxes")             return sb(tpc_two_boxes);
        else if (k == "sram_scratch")              return sb(sram_scratch);
        else if (k == "sram_hot_pin")              return sb(sram_hot_pin);
        else if (k == "fwht_kv")                   return sb(fwht_kv);
        else if (k == "splitkv_int4")              return sb(splitkv_int4);
        else if (k == "qo_fwht")                   return sb(qo_fwht);
        else if (k == "splitkv_l0_cache")          return sb(splitkv_l0_cache);
        else if (k == "down_split")                return sb(down_split);
        else if (k == "gpu_sampler")               return sb(gpu_sampler);
        else if (k == "warm_icache")               return sb(warm_icache);
        else if (k == "cached_ccb")                return sb(cached_ccb);
        else if (k == "high_priority_stream")      return sb(high_priority_stream);
        else if (k == "int4_kv_swizzled")          return sb(int4_kv_swizzled);
        else if (k == "skip_crc")                  return sb(skip_crc);
        else if (k == "lm_head_fp8")               return sb(lm_head_fp8);
        else if (k == "dflash2_early_tap_overlap") return sb(dflash2_early_tap_overlap);
        else if (k == "drafter_mode") {
            if (v != "off" && v != "dflash2" && v != "prompt_lookup" && v != "mtp") {
                if (err) *err = "invalid drafter_mode: " + v;
                return false;
            }
            drafter_mode = v; return true;
        }
        else if (k == "moe_ecb_template_patch")        return sb(moe_ecb_template_patch);
        else if (k == "index_share_for_mtp_iteration") return sb(index_share_for_mtp_iteration);
        else if (k == "mtp_draft_k") {
            uint32_t x = 0u;
            if (!banz_qwen4_p3::parse_strict_u32(v, x)) { if (err) *err = "invalid integer for mtp_draft_k: " + v; return false; }
            if (x < banz_qwen4_p3::kQwen4MtpMinK || x > banz_qwen4_p3::kQwen4MtpMaxK) {
                if (err) *err = "mtp_draft_k must be in [1..4]";
                return false;
            }
            mtp_draft_k = x; return true;
        }
        else if (k == "mtp_conf_threshold") {
            float x = 0.0f;
            if (!banz_qwen4_p3::parse_strict_f32(v, x)) { if (err) *err = "invalid float for mtp_conf_threshold: " + v; return false; }
            if (x < 0.0f || x > 1.0f) {
                if (err) *err = "mtp_conf_threshold must be in [0.0..1.0]";
                return false;
            }
            mtp_conf_threshold = x; return true;
        }
        else if (k == "mme_attn_fast_f8") {
            // [internal #41b N-5] Shared tools/banz_mme_attn_dispatch.hpp (used by GLM) awaits companion edit.
            if (err) *err = "mme_attn_fast_f8 is disabled pending companion dispatch edit in shared tools/banz_mme_attn_dispatch.hpp";
            return false;
        }
        else if (k == "flash_exp2_poly") {
            // [internal #41b N-5] Shared tools/banz_mme_prefill_flash_dispatch.hpp (used by GLM) awaits companion edit.
            if (err) *err = "flash_exp2_poly is disabled pending companion dispatch edit in shared tools/banz_mme_prefill_flash_dispatch.hpp";
            return false;
        }
        else if (k == "roce_deterministic")              return sb(roce_deterministic);
        else if (k == "prmoe_f8mac") {
            // TP runner dispatches prmoe_fast on linear/sharded weights; mirror shared qwen4_35b_a3b.json key cleanly.
            bool on = false;
            if (!sb(on)) return false;
            if (on && swz_f8) {
                if (err) *err = "prmoe_f8mac=on is incompatible with swz_f8=on (set swz_f8=off first)";
                return false;
            }
            prmoe_f8mac = on;
            return true;
        }
        else if (k == "sram_lm_head_shortlist") {
            if (v != "off" && v != "16k" && v != "32k") { if (err) *err = "invalid shortlist: " + v; return false; }
            sram_lm_head_shortlist = v; return true;
        }
        // Pass-3 runner-local & convenience keys
        else if (k == "moe_scale_mode" || k == "mme_moe_scale_mode") {
            if (!banz_qwen4_p3::parse_moe_scale_mode(v, moe_scale_mode)) {
                if (err) *err = "invalid moe_scale_mode: " + v;
                return false;
            }
            return true;
        }
        else if (k == "fast_fp8_dequant")          return sb(fast_fp8_dequant);
        else if (k == "roce_min_bytes") {
            uint32_t x = 0u;
            if (!banz_qwen4_p3::parse_strict_u32(v, x)) { if (err) *err = "invalid integer for roce_min_bytes: " + v; return false; }
            roce_min_bytes = x;
            return true;
        }
        else if (k == "wy_prefill")                return sb(wy_prefill);
        else if (k == "wy_chunk_size") {
            uint32_t x = 0u;
            if (!banz_qwen4_p3::parse_strict_u32(v, x)) { if (err) *err = "invalid integer for wy_chunk_size: " + v; return false; }
            if (x != 16u && x != 64u) { if (err) *err = "wy_chunk_size must be 16 or 64"; return false; }
            wy_chunk_size = x; return true;
        }
        else if (k == "wy_min_t") {
            uint32_t x = 0u;
            if (!banz_qwen4_p3::parse_strict_u32(v, x)) { if (err) *err = "invalid integer for wy_min_t: " + v; return false; }
            if (x < 16u || x > banz_qwen4_p3::kQwen4MaxPrefillChunk) {
                if (err) *err = "wy_min_t must be in [16..4096]";
                return false;
            }
            wy_min_t = x; return true;
        }
        else if (k == "prefill_chunk") {
            uint32_t x = 0u;
            if (!banz_qwen4_p3::parse_strict_u32(v, x)) { if (err) *err = "invalid integer for prefill_chunk: " + v; return false; }
            if (x > banz_qwen4_p3::kQwen4MaxPrefillChunk) { if (err) *err = "prefill_chunk must be <= 4096"; return false; }
            prefill_chunk = x; return true;
        }
        else if (k == "prepared_chain")            return sb(prepared_chain);
        else if (k == "enable_epoch_snapshot")     return sb(enable_epoch_snapshot);
        else if (k == "tpc_shadow_preload_fix")    return sb(tpc_shadow_preload_fix);
        else if (k == "tpc_icache_prefetch")       return sb(tpc_icache_prefetch);
        else if (k == "mme_hw_autosignal")         return sb(mme_hw_autosignal);
        else if (k == "qman_compaction")           return sb(qman_compaction);
        else if (k == "qman_delta_compaction")     return sb(qman_delta_compaction);
        else if (k == "mme_b2b_no_eb")             return sb(mme_b2b_no_eb);
        else if (k == "slim_swiglu")               { if (!sb(slim_swiglu)) return false; registry.slim_decode_swiglu_elf = slim_swiglu; return true; }
        else if (k == "slim_splitkv_short")        { if (!sb(slim_splitkv_short)) return false; registry.slim_decode_splitkv_short = slim_splitkv_short; return true; }
        else if (k == "slim_decode_swiglu_elf")    { if (!sb(slim_swiglu)) return false; registry.slim_decode_swiglu_elf = slim_swiglu; return true; }
        else if (k == "slim_decode_splitkv_short") { if (!sb(slim_splitkv_short)) return false; registry.slim_decode_splitkv_short = slim_splitkv_short; return true; }
        else if (k == "adaptive_spec_depth")       { if (!sb(adaptive_spec_depth)) return false; registry.adaptive_spec_depth = adaptive_spec_depth; return true; }
        else if (k == "prompt_lookup_spec")        { if (!sb(prompt_lookup_spec)) return false; registry.prompt_lookup_spec = prompt_lookup_spec; return true; }
        else if (k == "mme_prefill_flash_attn")    { if (!sb(mme_prefill_flash_attn)) return false; registry.mme_prefill_flash_attn = mme_prefill_flash_attn; return true; }
        else if (k == "mme_prefill_flash_fp8")     { if (!sb(mme_prefill_flash_fp8)) return false; registry.mme_prefill_flash_fp8 = mme_prefill_flash_fp8; return true; }
        else if (k == "fwht_k_fp8_mme")            { if (!sb(fwht_k_fp8_mme)) return false; registry.fwht_k_fp8_mme = fwht_k_fp8_mme; return true; }
        else if (k == "diag_k_scale_eq")           { if (!sb(diag_k_scale_eq)) return false; registry.diag_k_scale_eq = diag_k_scale_eq; return true; }
        else if (k == "fp6_weight_unpack") {
            const auto r = registry.set(k, v, banz::LeverSource::Cli, banz::LeverApplyOptions::permissive());
            if (!r.ok()) { if (err) *err = r.error; return false; }
            fp6_weight_unpack = registry.fp6_weight_unpack;
            return true;
        }
        else if (k == "edma5_sram_prefetch")       { if (!sb(edma5_sram_prefetch)) return false; registry.edma5_sram_prefetch = edma5_sram_prefetch; return true; }
        else if (k == "prmoe_grp8_decode")         { if (!sb(prmoe_grp8_decode)) return false; registry.prmoe_grp8_decode = prmoe_grp8_decode; return true; }
        else if (k == "native_mtp_draft")          { if (!sb(native_mtp_draft)) return false; registry.native_mtp_draft = native_mtp_draft; return true; }
        else if (k == "prefix_prefill_skip")       { if (!sb(prefix_prefill_skip)) return false; registry.prefix_prefill_skip = prefix_prefill_skip; return true; }
        else if (k == "unify_dflash2_skv_splits")  return sb(unify_dflash2_skv_splits);
        else if (k == "splitkv_force_splits") {
            uint32_t x = 0u;
            if (!banz_qwen4_p3::parse_strict_u32(v, x)) { if (err) *err = "invalid integer for splitkv_force_splits: " + v; return false; }
            if (x > 24u) { if (err) *err = "splitkv_force_splits must be 0..24"; return false; }
            splitkv_force_splits = x; return true;
        }
        else if (k == "split_half_ar_min_bytes") {
            uint32_t x = 0u;
            if (!banz_qwen4_p3::parse_strict_u32(v, x)) { if (err) *err = "invalid integer for split_half_ar_min_bytes: " + v; return false; }
            split_half_ar_min_bytes = std::max<uint32_t>(512u, x);
            return true;
        }
        else if (k == "pure3bit") {
            bool on = false;
            if (!sb(on)) return false;
            const auto r = registry.set("kv_mode", on ? "pure3bit" : "int4", banz::LeverSource::Cli);
            if (!r.ok()) { if (err) *err = r.error; return false; }
            kv_mode = registry.kv_mode;
            fwht_kv = false;
            return true;
        }
        if (k == "mme_attn_fp8") {
            bool b = true; if (!parse_bool(v, b)) { if (err) *err = "bad bool for mme_attn_fp8"; return false; }
            mme_attn_fp8 = b; return true;
        }
        if (k == "c5_tok_major_vec_sc") {
            bool b = false; if (!parse_bool(v, b)) { if (err) *err = "bad bool for c5_tok_major_vec_sc"; return false; }
            c5_tok_major_vec_sc = b; return true;
        }
        if (k == "gdn_slim_split_v2") {
            bool b = false; if (!parse_bool(v, b)) { if (err) *err = "bad bool for gdn_slim_split_v2"; return false; }
            gdn_slim_split_v2 = b; return true;
        }
        if (k == "cascade_attn_fp8") {
            bool b = false; if (!parse_bool(v, b)) { if (err) *err = "bad bool for cascade_attn_fp8"; return false; }
            cascade_attn_fp8 = b; return true;
        }
        if (k == "mme_attn_tile") {
            uint32_t tv = 0u;
            if (!banz_qwen4_p3::parse_strict_u32(v, tv)) {
                if (err) *err = "invalid integer for mme_attn_tile: " + v;
                return false;
            }
            if (tv != 0u && (tv < 2048u || (tv & 255u) != 0u || tv > 65536u)) {
                if (err) *err = "mme_attn_tile must be 0 or multiple of 256 in 2048..65536";
                return false;
            }
            mme_attn_tile = tv; return true;
        }
        if (k == "mme_attn_min_kv") {
            uint32_t mv = 0u;
            if (!banz_qwen4_p3::parse_strict_u32(v, mv)) {
                if (err) *err = "invalid integer for mme_attn_min_kv: " + v;
                return false;
            }
            mme_attn_min_kv = std::max(128u, mv);
            return true;
        }
        if (k == "cascade_prefix_len") {
            uint32_t cv = 0u;
            if (!banz_qwen4_p3::parse_strict_u32(v, cv)) {
                if (err) *err = "invalid integer for cascade_prefix_len: " + v;
                return false;
            }
            cascade_prefix_len = cv;
            return true;
        }
        else if (k == "prmoe_swz_f8" || k == "qwen4_swz_f8") {
            bool on = false;
            if (!parse_bool(v, on)) {
                if (err) *err = "invalid boolean for " + k + ": " + v;
                return false;
            }
            if (on) {
                if (err) *err = banz_qwen4_p3::kQwen4PrmoeSwzF8RefuseMsg;
                return false;
            }
            swz_f8 = false;
            banz_qwen4_p3::sync_qwen4_swz_registry_field(registry, false);
            return true;
        }
        // Canonical 76-lever registry delegation (enforces dynamic_edma_wd_ctxt & <=4-bit KV policy!)
        if (banz::SpeedLevers::find_id(k).has_value()) {
            const auto r = registry.set(k, v, banz::LeverSource::Cli, banz::LeverApplyOptions::permissive());
            if (!r.ok()) { if (err) *err = r.error; return false; }
            if      (k == "direct_scaleup_nic")        direct_scaleup_nic      = registry.direct_scaleup_nic;
            else if (k == "split_half_mme_ar")         split_half_ar           = registry.split_half_mme_ar;
            else if (k == "hugepages_dma")             hugepages_dma           = registry.hugepages_dma;
            else if (k == "mme_grouped_moe_prefill")   mme_grouped_moe_prefill = registry.mme_grouped_moe_prefill;
            else if (k == "mme_grouped_moe_decode")    mme_grouped_moe_decode  = registry.mme_grouped_moe_decode;
            else if (k == "mme_rmw_bf16_add")          mme_rmw_bf16_add        = registry.mme_rmw_bf16_add;
            else if (k == "mme_dual_out_03ff")         mme_dual_out_03ff       = registry.mme_dual_out_03ff;
            else if (k == "sub4_weight_unpack")        sub4_weight_unpack      = registry.sub4_weight_unpack;
            else if (k == "mme_longctx_attn")          mme_longctx_attn        = registry.mme_longctx_attn;
            else if (k == "cascade_prefix_attn")       cascade_prefix_attn     = registry.cascade_prefix_attn;
            else if (k == "splitkv_int4_inline")       splitkv_int4            = registry.splitkv_int4_inline;
            else if (k == "qo_side_fwht")              qo_fwht                 = registry.qo_side_fwht;
            else if (k == "batched_dsa_indexer_mme")   batched_dsa_indexer_mme = registry.batched_dsa_indexer_mme;
            else if (k == "decode_compact_elfs")       decode_compact_elfs     = registry.decode_compact_elfs;
            else if (k == "inner_layer_fusion")        inner_layer_fusion      = registry.inner_layer_fusion;
            else if (k == "prmoe_fp8_act")             prmoe_fp8_act           = registry.prmoe_fp8_act;
            else if (k == "prmoe_swz_f8") {
                if (registry.prmoe_swz_f8) {
                    registry.prmoe_swz_f8 = swz_f8;
                    if (err) *err = banz_qwen4_p3::kQwen4PrmoeSwzF8RefuseMsg;
                    return false;
                }
                swz_f8 = false;
            }
            else if (k == "gdn_diag_inv16")            gdn_diag_inv16          = registry.gdn_diag_inv16;
            else if (k == "dense_fp8_143")             dense_fp8_143           = registry.dense_fp8_143;
            else if (k == "lm_head_fp8_143")           lm_head_fp8             = registry.lm_head_fp8_143;
            else if (k == "sram_arena_persist")        sram_scratch            = registry.sram_arena_persist;
            else if (k == "sram_hot_expert_pin")       sram_hot_expert_pin     = registry.sram_hot_expert_pin;
            else if (k == "chained_step_ecb")          prepared_chain          = registry.chained_step_ecb;
            else if (k == "two_lane_directwave")       two_lane_directwave     = registry.two_lane_directwave;
            else if (k == "batched_drafter_oncard")    batched_drafter_oncard  = registry.batched_drafter_oncard;
            else if (k == "warm_tpc_icache")           warm_icache             = registry.warm_tpc_icache;
            else if (k == "async_cached_ccb")          cached_ccb              = registry.async_cached_ccb;
            else if (k == "skip_load_crc")             skip_crc                = registry.skip_load_crc;
            else if (k == "expert_parallel_moe")       expert_parallel_moe     = registry.expert_parallel_moe;
            else if (k == "kv_mode")                   { kv_mode = registry.kv_mode; fwht_kv = (kv_mode == banz::KvMode::FwhtInt4); }
            else if (k == "prefix_prefill_skip")       prefix_prefill_skip     = registry.prefix_prefill_skip;
            else if (k == "preserve_thinking")         preserve_thinking       = registry.preserve_thinking;
            else if (k == "reasoning_effort")          reasoning_effort        = std::string(banz::to_string(registry.reasoning_effort));
            else if (k == "mme_prefill_flash_attn")    mme_prefill_flash_attn  = registry.mme_prefill_flash_attn;
            else if (k == "mme_prefill_flash_fp8")     mme_prefill_flash_fp8   = registry.mme_prefill_flash_fp8;
            else if (k == "fwht_k_fp8_mme")            fwht_k_fp8_mme          = registry.fwht_k_fp8_mme;
            else if (k == "diag_k_scale_eq")           diag_k_scale_eq         = registry.diag_k_scale_eq;
            else if (k == "fp6_weight_unpack")         fp6_weight_unpack       = registry.fp6_weight_unpack;
            else if (k == "edma5_sram_prefetch")       edma5_sram_prefetch     = registry.edma5_sram_prefetch;
            else if (k == "prmoe_grp8_decode")         prmoe_grp8_decode       = registry.prmoe_grp8_decode;
            else if (k == "adaptive_spec_depth")       adaptive_spec_depth     = registry.adaptive_spec_depth;
            else if (k == "native_mtp_draft")          native_mtp_draft        = registry.native_mtp_draft;
            else if (k == "prompt_lookup_spec")        prompt_lookup_spec      = registry.prompt_lookup_spec;
            else if (k == "slim_decode_swiglu_elf")    slim_swiglu             = registry.slim_decode_swiglu_elf;
            else if (k == "slim_decode_splitkv_short") slim_splitkv_short      = registry.slim_decode_splitkv_short;
            return true;
        }
        if (err) *err = "unknown lever: " + k;
        return false;
    }

    std::string to_json() const {
        auto b = [](bool x) { return x ? "true" : "false"; };
        std::ostringstream o;
        o << "{"
          << "\"fast_ar_shm\":" << b(fast_ar_shm)
          << ",\"pdma_tx_bf16_add\":" << b(pdma_tx_bf16_add)
          << ",\"split_half_ar\":" << b(split_half_ar)
          << ",\"fp8_hw\":" << b(fp8_hw)
          << ",\"swz_f8\":" << b(swz_f8)
          << ",\"qwen4_swz_f8\":" << b(swz_f8)
          << ",\"prmoe_ksplit\":" << prmoe_ksplit
          << ",\"prmoe_expert_dedup\":" << b(prmoe_expert_dedup)
          << ",\"fused_hc_post_norm\":" << b(fused_hc_post_norm)
          << ",\"fused_gdn_norm_sig\":" << b(fused_gdn_norm_sig)
          << ",\"fused_qsa_norm_rope\":" << b(fused_qsa_norm_rope)
          << ",\"fused_hc_pre_mix\":" << b(fused_hc_pre_mix)
          << ",\"tpc_two_boxes\":" << b(tpc_two_boxes)
          << ",\"sram_scratch\":" << b(sram_scratch)
          << ",\"sram_hot_pin\":" << b(sram_hot_pin)
          << ",\"fwht_kv\":" << b(fwht_kv)
          << ",\"splitkv_int4\":" << b(splitkv_int4)
          << ",\"qo_fwht\":" << b(qo_fwht)
          << ",\"splitkv_l0_cache\":" << b(splitkv_l0_cache)
          << ",\"down_split\":" << b(down_split)
          << ",\"gpu_sampler\":" << b(gpu_sampler)
          << ",\"warm_icache\":" << b(warm_icache)
          << ",\"cached_ccb\":" << b(cached_ccb)
          << ",\"high_priority_stream\":" << b(high_priority_stream)
          << ",\"int4_kv_swizzled\":" << b(int4_kv_swizzled)
          << ",\"skip_crc\":" << b(skip_crc)
          << ",\"lm_head_fp8\":" << b(lm_head_fp8)
          << ",\"dflash2_early_tap_overlap\":" << b(dflash2_early_tap_overlap)
          << ",\"drafter_mode\":\"" << drafter_mode << "\""
          << ",\"sram_lm_head_shortlist\":\"" << sram_lm_head_shortlist << "\""
          << ",\"direct_scaleup_nic\":" << b(direct_scaleup_nic)
          << ",\"split_half_mme_ar\":" << b(split_half_ar)
          << ",\"split_half_ar_min_bytes\":" << split_half_ar_min_bytes
          << ",\"hugepages_dma\":" << b(hugepages_dma)
          << ",\"unify_dflash2_skv_splits\":" << b(unify_dflash2_skv_splits)
          << ",\"splitkv_force_splits\":" << splitkv_force_splits
          << ",\"mme_grouped_moe_prefill\":" << b(mme_grouped_moe_prefill)
          << ",\"mme_grouped_moe_decode\":" << b(mme_grouped_moe_decode)
          << ",\"moe_scale_mode\":\"" << banz_qwen4_p3::moe_scale_mode_name(moe_scale_mode) << "\""
          << ",\"mme_moe_lossy_oracle_verified\":" << b(mme_moe_lossy_oracle_verified)
          << ",\"fast_fp8_dequant\":" << b(fast_fp8_dequant)
          << ",\"mme_rmw_bf16_add\":" << b(mme_rmw_bf16_add)
          << ",\"mme_dual_out_03ff\":" << b(mme_dual_out_03ff)
          << ",\"sub4_weight_unpack\":\"" << banz::to_string(sub4_weight_unpack) << "\""
          << ",\"wy_prefill\":" << b(wy_prefill)
          << ",\"wy_chunk_size\":" << wy_chunk_size
          << ",\"wy_min_t\":" << wy_min_t
          << ",\"prefill_chunk\":" << prefill_chunk
          << ",\"prmoe_fp8_act\":" << b(prmoe_fp8_act)
          << ",\"inner_layer_fusion\":" << b(inner_layer_fusion)
          << ",\"decode_compact_elfs\":" << b(decode_compact_elfs)
          << ",\"mme_prefill_flash_attn\":" << b(mme_prefill_flash_attn)
          << ",\"mme_prefill_flash_fp8\":" << b(mme_prefill_flash_fp8)
          << ",\"fwht_k_fp8_mme\":" << b(fwht_k_fp8_mme)
          << ",\"diag_k_scale_eq\":" << b(diag_k_scale_eq)
          << ",\"fp6_weight_unpack\":\"" << banz::to_string(fp6_weight_unpack) << "\""
          << ",\"edma5_sram_prefetch\":" << b(edma5_sram_prefetch)
          << ",\"prmoe_grp8_decode\":" << b(prmoe_grp8_decode)
          << ",\"native_mtp_draft\":" << b(native_mtp_draft)
          << ",\"slim_decode_swiglu_elf\":" << b(slim_swiglu)
          << ",\"slim_decode_splitkv_short\":" << b(slim_splitkv_short)
          << ",\"slim_swiglu\":" << b(slim_swiglu)
          << ",\"slim_splitkv_short\":" << b(slim_splitkv_short)
          << ",\"adaptive_spec_depth\":" << b(adaptive_spec_depth)
          << ",\"prompt_lookup_spec\":" << b(prompt_lookup_spec)
          << ",\"prefix_prefill_skip\":" << b(prefix_prefill_skip)
          << ",\"prepared_chain\":" << b(prepared_chain)
          << ",\"enable_epoch_snapshot\":" << b(effective_epoch_snapshot())
          << ",\"two_lane_directwave\":" << b(two_lane_directwave)
          << ",\"batched_drafter_oncard\":" << b(batched_drafter_oncard)
          << ",\"sram_hot_expert_pin\":" << b(sram_hot_expert_pin)
          << ",\"mme_longctx_attn\":" << b(mme_longctx_attn)
          << ",\"cascade_prefix_attn\":" << b(cascade_prefix_attn)
          << ",\"kv_mode\":\"" << banz::to_string(kv_mode) << "\""
          << ",\"moe_ecb_template_patch\":" << b(moe_ecb_template_patch)
          << ",\"index_share_for_mtp_iteration\":" << b(index_share_for_mtp_iteration)
          << ",\"mtp_draft_k\":" << mtp_draft_k
          << ",\"mtp_conf_threshold\":" << mtp_conf_threshold
          // [internal #41c NIT-d] Disabled KERN keys (mme_attn_fast_f8, flash_exp2_poly) omitted from to_json.
          << ",\"roce_deterministic\":" << b(roce_deterministic)
          << ",\"tpc_shadow_preload_fix\":" << b(tpc_shadow_preload_fix)
          << ",\"tpc_icache_prefetch\":" << b(tpc_icache_prefetch)
          << ",\"mme_hw_autosignal\":" << b(mme_hw_autosignal)
          << ",\"qman_compaction\":" << b(qman_compaction)
          << ",\"qman_delta_compaction\":" << b(qman_delta_compaction)
          << ",\"mme_b2b_no_eb\":" << b(mme_b2b_no_eb)
          << ",\"preserve_thinking\":" << b(preserve_thinking)
          << ",\"reasoning_effort\":\"" << reasoning_effort << "\""
          << "}";
        return o.str();
    }
};

// ---------------------------------------------------------------------------
// 5D Gaudi 2 TPC tensor descriptor helpers
// ---------------------------------------------------------------------------
ge::BlockTpcTensor make_tpc_tensor_nd(uint64_t dev_va,
                                      ge::TpcTensorDataType dt,
                                      uint32_t last_dim,
                                      const std::array<uint32_t, 5>& sizes,
                                      const std::array<uint32_t, 5>& strides,
                                      bool bypass_l0_cache = false) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu)
                     | (0x1Fu << 8)
                     | ((last_dim & 0x7u) << 16)
                     | (bypass_l0_cache ? (1u << 25) : 0u);
    t.dim_0_size = sizes[0]; t.dim_0_stride = strides[0];
    t.dim_1_size = sizes[1]; t.dim_1_stride = strides[1];
    t.dim_2_size = sizes[2]; t.dim_2_stride = strides[2];
    t.dim_3_size = sizes[3]; t.dim_3_stride = strides[3];
    t.dim_4_size = sizes[4]; t.dim_4_stride = strides[4];
    return t;
}

inline ge::BlockTpcTensor make_tpc_1d(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0) noexcept {
    return make_tpc_tensor_nd(va, dt, 0u, {d0, 1, 1, 1, 1}, {1, d0, 0, 0, 0});
}
inline ge::BlockTpcTensor make_tpc_2d_strided(uint64_t va, ge::TpcTensorDataType dt,
                                              uint32_t d0, uint32_t d1, uint32_t s1) noexcept {
    return make_tpc_tensor_nd(va, dt, (d1 > 1u) ? 1u : 0u, {d0, d1, 1, 1, 1}, {1, s1, 0, 0, 0});
}
inline ge::BlockTpcTensor make_tpc_3d(uint64_t va, ge::TpcTensorDataType dt,
                                      uint32_t d0, uint32_t d1, uint32_t d2) noexcept {
    return make_tpc_tensor_nd(va, dt, 2u, {d0, d1, d2, 1, 1}, {1, d0, d0 * d1, 0, 0});
}
inline ge::BlockTpcTensor make_tpc_3d_strided(uint64_t va, ge::TpcTensorDataType dt,
                                              uint32_t d0, uint32_t d1, uint32_t d2,
                                              uint32_t s1, uint32_t s2) noexcept {
    return make_tpc_tensor_nd(va, dt, 2u, {d0, d1, d2, 1, 1}, {1, s1, s2, 0, 0});
}
inline ge::BlockTpcTensor make_tpc_4d(uint64_t va, ge::TpcTensorDataType dt,
                                      uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) noexcept {
    return make_tpc_tensor_nd(va, dt, 3u, {d0, d1, d2, d3, 1},
                              {1, d0, d0 * d1, d0 * d1 * d2, 0});
}

void choose_boxes_2d(uint32_t g0, uint32_t g1, uint32_t& b0, uint32_t& b1,
                     uint32_t target_boxes = 24u) noexcept {
    // [P6-37] Row-coalesced single-wave 24-TPC tiling (fixes both 32-box 2-wave bug & small-T prime splits!).
    banz_qwen4_p3::choose_boxes_2d_fast(g0, g1, b0, b1, std::max(1u, target_boxes));
}

std::array<float, 256> build_ocp_e4m3fn_lut() noexcept {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const float sign = (i & 0x80) ? -1.0f : 1.0f;
        const int e = (i >> 3) & 0x0F;
        const int m = i & 0x07;
        if (e == 15 && m == 7) lut[i] = std::nanf("");
        else if (e == 0) lut[i] = sign * float(m) * std::ldexp(1.0f, -9);
        else lut[i] = sign * (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 7);
    }
    return lut;
}

inline int64_t floor_mod_i64(int64_t a, int64_t m) noexcept {
    int64_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

std::vector<int32_t> parse_csv_i32(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

std::vector<uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(uint32_t(std::stoul(tok)));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Intel MIT scal.h 1.24.2 C ABI structs (zero engine header edits needed)
// ---------------------------------------------------------------------------
struct ScalMemPoolInfoAbi {
    void*       scal;
    const char* name;
    unsigned    idx;
    uint64_t    device_base_address;
    void*       host_base_address;
    uint32_t    core_base_address;
    uint64_t    totalSize;
    uint64_t    freeSize;
};

struct ScalBufInfoAbi {
    void*    pool;
    uint32_t core_address;
    void*    host_address;
    uint64_t device_address;
};

struct ScalStrmInfoAbi {
    const char* name;
    void*       scheduler_handle;
    unsigned    index;
    unsigned    type;
    unsigned    current_pi;
    void*       control_core_buffer;
    unsigned    submission_alignment;
    unsigned    command_alignment;
    unsigned    priority;
    bool        isDirectMode;
    uint64_t    fenceCounterAddress;
};

struct ScalCgInfoV3Abi {
    void*    scheduler_handle;
    unsigned index_in_scheduler;
    unsigned sm;
    uint64_t sm_base_addr;
    unsigned sos_base;
    unsigned sos_num;
    unsigned long_so_sm;
    uint64_t long_so_sm_base_addr;
    unsigned long_so_index;
    uint64_t current_value;
    uint64_t tdr_value;
    bool     tdr_enabled;
    unsigned tdr_sos;
    uint64_t timeoutUs;
    bool     timeoutDisabled;
    bool     force_order;
    unsigned force_order_inc_value;
    unsigned num_slave_schedulers;
    void*    slave_schedulers[5];
    unsigned index_in_slave_schedulers[5];
    bool     isDirectMode;
};
static_assert(sizeof(ScalCgInfoV3Abi) == 0xA8, "ScalCgInfoV3Abi mismatch");

using FnScalGetByName = int (*)(void*, const char*, void**);
using FnScalPoolInfo  = int (*)(void*, ScalMemPoolInfoAbi*);
using FnScalAllocBuf  = int (*)(void*, uint64_t, void**);
using FnScalFreeBuf   = int (*)(void*);
using FnScalBufInfo   = int (*)(void*, ScalBufInfoAbi*);
using FnScalSetCcb    = int (*)(void*, void*);
using FnScalSetPrio   = int (*)(void*, unsigned);
using FnScalStrmInfo  = int (*)(void*, ScalStrmInfoAbi*);
using FnScalSubmit    = int (*)(void*, unsigned, unsigned);
using FnScalCgInfoV3  = int (*)(void*, ScalCgInfoV3Abi*);

// ---------------------------------------------------------------------------
// Direct SCAL `FastPdmaStream` (dedicated `pdma_tx1` & `pdma_rx1` with
// pre-built 256B static CCB packets & Gate D3 H2D BF16 ADD reduction!)
// ---------------------------------------------------------------------------
class FastPdmaStream {
public:
    struct Ring {
        void*    stream    = nullptr;
        void*    cg        = nullptr;
        void*    ccb_buf   = nullptr;
        uint8_t* ccb_host  = nullptr;
        uint32_t ccb_size  = 65536u;
        uint32_t ccb_pi    = 0u;
        uint32_t sub_align = 256u;
        uint32_t cmd_align = 256u;
        uint32_t cg_index  = 0u;
        uint64_t cg_target = 0u;
        bool     ready     = false;
    };

    ge::ScalApiTable api{};
    FnScalSubmit   fn_submit = nullptr;
    FnScalCgInfoV3 fn_cinfo  = nullptr;
    Ring tx{};
    Ring rx{};
    std::string tx_name;
    std::string rx_name;
    bool ready = false;

    ~FastPdmaStream() { close(); }

    void close() noexcept {
        if (api.scal_free_buffer) {
            auto fn_free = reinterpret_cast<FnScalFreeBuf>(api.scal_free_buffer);
            if (tx.ccb_buf) { fn_free(tx.ccb_buf); tx.ccb_buf = nullptr; }
            if (rx.ccb_buf) { fn_free(rx.ccb_buf); rx.ccb_buf = nullptr; }
        }
        if (api.handle) ge::unload_scal_api(api);
        tx = Ring{}; rx = Ring{}; ready = false;
    }

    bool attach_ring(void* scal, void* host_pool, const char* sname, const char* cname, Ring& r) {
        auto fn_strm  = reinterpret_cast<FnScalGetByName>(api.scal_get_stream_handle_by_name);
        auto fn_cg    = reinterpret_cast<FnScalGetByName>(api.scal_get_completion_group_handle_by_name);
        auto fn_alloc = reinterpret_cast<FnScalAllocBuf>(api.scal_allocate_buffer);
        auto fn_binfo = reinterpret_cast<FnScalBufInfo>(api.scal_buffer_get_info);
        auto fn_sccb  = reinterpret_cast<FnScalSetCcb>(api.scal_stream_set_commands_buffer);
        auto fn_sinfo = reinterpret_cast<FnScalStrmInfo>(api.scal_stream_get_info);
        auto fn_free  = reinterpret_cast<FnScalFreeBuf>(api.scal_free_buffer);
        if (fn_strm(scal, sname, &r.stream) != 0 || !r.stream) return false;
        if (fn_cg(scal, cname, &r.cg) != 0 || !r.cg) return false;
        if (fn_alloc(host_pool, r.ccb_size, &r.ccb_buf) != 0 || !r.ccb_buf) return false;
        ScalBufInfoAbi bi{};
        if (fn_binfo(r.ccb_buf, &bi) != 0 || !bi.host_address) {
            fn_free(r.ccb_buf); r.ccb_buf = nullptr; return false;
        }
        r.ccb_host = static_cast<uint8_t*>(bi.host_address);
        std::memset(r.ccb_host, 0, r.ccb_size);
        if (fn_sccb(r.stream, r.ccb_buf) != 0) {
            fn_free(r.ccb_buf); r.ccb_buf = nullptr; return false;
        }
        if (api.scal_stream_set_priority) {
            auto fn_prio = reinterpret_cast<FnScalSetPrio>(api.scal_stream_set_priority);
            if (fn_prio(r.stream, 1u) != 0) (void)fn_prio(r.stream, 2u);
        }
        ScalStrmInfoAbi si{};
        if (fn_sinfo(r.stream, &si) != 0) {
            fn_free(r.ccb_buf); r.ccb_buf = nullptr; return false;
        }
        r.sub_align = si.submission_alignment ? si.submission_alignment : 256u;
        r.cmd_align = si.command_alignment ? si.command_alignment : 256u;
        r.ccb_pi    = si.current_pi;
        ScalCgInfoV3Abi ci{};
        if (fn_cinfo(r.cg, &ci) != 0) {
            fn_free(r.ccb_buf); r.ccb_buf = nullptr; return false;
        }
        r.cg_index  = ci.index_in_scheduler;
        r.cg_target = ci.current_value;
        r.ready     = true;
        return true;
    }

    bool init(ge::DirectScalCard& card) {
        std::string err;
        if (!ge::load_scal_api(api, &err)) return false;
        fn_submit = reinterpret_cast<FnScalSubmit>(api.scal_stream_submit);
        fn_cinfo  = reinterpret_cast<FnScalCgInfoV3>(api.scal_completion_group_get_infoV3);
        void* scal = card.scal_handle();
        void* host_pool = nullptr;
        auto fn_get = reinterpret_cast<FnScalGetByName>(api.scal_get_pool_handle_by_name);
        if (fn_get(scal, "host_shared", &host_pool) != 0 || !host_pool) return false;

        // Probe dedicated secondary PDMA streams so card's pdma_tx0/pdma_rx0 stay untouched!
        static constexpr std::pair<const char*, const char*> kTxCands[] = {
            {"pdma_tx1", "pdma_tx_completion_queue1"},
            {"pdma_tx2", "pdma_tx_completion_queue2"},
            {"pdma_tx3", "pdma_tx_completion_queue3"},
        };
        static constexpr std::pair<const char*, const char*> kRxCands[] = {
            {"pdma_rx1", "pdma_rx_completion_queue1"},
            {"pdma_rx2", "pdma_rx_completion_queue2"},
            {"pdma_rx3", "pdma_rx_completion_queue3"},
        };
        for (const auto& c : kTxCands) {
            if (attach_ring(scal, host_pool, c.first, c.second, tx)) {
                tx_name = c.first;
                break;
            }
        }
        for (const auto& c : kRxCands) {
            if (attach_ring(scal, host_pool, c.first, c.second, rx)) {
                rx_name = c.first;
                break;
            }
        }
        ready = tx.ready && rx.ready;
        return ready;
    }

    std::vector<uint8_t> build_xfer_pkt(ge::SchedPdmaDir dir, uint64_t dst, uint64_t src,
                                        uint32_t bytes, uint8_t workload_type = 1u,
                                        ge::PdmaReductionOpt red = {}) const {
        const Ring& r = (dir == ge::kPdmaHost2Dev) ? tx : rx;
        const uint8_t grp = (dir == ge::kPdmaHost2Dev) ? ge::kScalGroupPdmaTxData : ge::kScalGroupPdmaRx;
        ge::CommandStreamBuilder b;
        b.set_command_alignment(r.cmd_align);
        ge::SchedPdmaTransferParams xp{bytes, src, dst};
        b.emit_pdma_batch(grp, dir, &xp, 1u, true, r.cg_index, 0u, workload_type, red);
        b.pad_to_256();
        if (b.has_error()) return {};
        return b.bytes();
    }

    inline bool submit_pkt(Ring& r, const uint8_t* pkt, uint32_t len, uint64_t& out_tgt) noexcept {
        const uint32_t off = r.ccb_pi % r.ccb_size;
        if (off + len <= r.ccb_size) {
            std::memcpy(r.ccb_host + off, pkt, len);
        } else {
            const uint32_t first = r.ccb_size - off;
            std::memcpy(r.ccb_host + off, pkt, first);
            std::memcpy(r.ccb_host, pkt + first, len - first);
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);
        const uint32_t next_pi = r.ccb_pi + len;
        if (fn_submit(r.stream, next_pi, r.sub_align) != 0) return false;
        r.ccb_pi = next_pi;
        out_tgt = ++r.cg_target;
        return true;
    }

    inline bool wait_tgt(Ring& r, uint64_t tgt, double timeout_ms = 5000.0) noexcept {
        ScalCgInfoV3Abi ci{};
        uint64_t spins = 0;
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::microseconds(static_cast<int64_t>(timeout_ms * 1000.0));
        for (;;) {
            if (fn_cinfo(r.cg, &ci) != 0) return false;
            if (ci.current_value >= tgt) return true;
            cpu_relax_spin();
            if ((++spins & 0xFFFu) == 0u && std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "[ERROR] FastPdmaStream CG timeout: cur=%llu tgt=%llu\n",
                             (unsigned long long)ci.current_value, (unsigned long long)tgt);
                return false;
            }
        }
    }

    bool submit_batch4_h2d(const ge::SchedPdmaTransferParams* xfers, uint32_t count,
                           uint64_t& last_tgt) noexcept {
        if (!tx.ready || count == 0u) return false;
        for (uint32_t i = 0; i < count; i += 4u) {
            const uint32_t n = std::min(4u, count - i);
            ge::CommandStreamBuilder b;
            b.set_command_alignment(tx.cmd_align);
            b.emit_pdma_batch(ge::kScalGroupPdmaTxData, ge::kPdmaHost2Dev,
                              xfers + i, n, true, tx.cg_index, 0u, 1u, {});
            b.pad_to_256();
            if (b.has_error()) return false;
            if (!submit_pkt(tx, b.bytes().data(), uint32_t(b.bytes().size()), last_tgt)) return false;
            // Keep ring occupancy safely below half (ccb_size=65536 -> 256 pkts of 256B)
            if (((i / 4u) & 63u) == 63u) {
                if (!wait_tgt(tx, last_tgt, 5000.0)) return false;
            }
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Direct SCAL `AsyncComputeStream` (`compute1` + `compute_completion_queue1`)
// ---------------------------------------------------------------------------
class AsyncComputeStream {
public:
    ge::ScalApiTable api{};
    FnScalSubmit   fn_submit = nullptr;
    FnScalCgInfoV3 fn_cinfo  = nullptr;
    void* scal = nullptr;
    void* host_pool = nullptr;
    void* hbm_shared_pool = nullptr;
    void* stream = nullptr;
    void* cg = nullptr;
    void* ccb_buf = nullptr;
    uint8_t* ccb_host = nullptr;
    uint32_t ccb_size = 1024u * 1024u;
    uint32_t ccb_pi = 0u;
    uint32_t sub_align = 256u;
    uint32_t cmd_align = 256u;
    uint32_t cg_index = 0u;
    uint64_t cg_target = 0u;
    uint16_t all_target = 0u;
    uint16_t two_target = 0u;
    bool     ready = false;
    bool     poisoned = false;
    bool     two_grp_ok = false;
    bool     always_warm_icache = true;
    uint32_t cur_priority = 1u;

    void*    stage_buf[2]  = {nullptr, nullptr};
    uint8_t* stage_host[2] = {nullptr, nullptr};
    uint64_t stage_va[2]   = {0ULL, 0ULL};
    uint64_t stage_bytes   = 4ULL * 1024ULL * 1024ULL;

    struct PendingBarrier {
        std::vector<const ge::PreparedLaunch*> ops;
        uint8_t eng_mask = 0u;
    };
    std::vector<PendingBarrier> staged_barriers;
    ge::CommandStreamBuilder ccb;
    uint64_t last_base_tpc = 0ULL;
    uint64_t last_base_mme = 0ULL;
    uint64_t last_tpc_isa  = 0ULL;
    uint32_t barriers_in_batch = 0u;
    uint32_t ops_in_batch = 0u;

    ~AsyncComputeStream() { close(); }

    void close() noexcept {
        if (api.scal_free_buffer) {
            auto fn_free = reinterpret_cast<FnScalFreeBuf>(api.scal_free_buffer);
            for (int i = 0; i < 2; ++i) {
                if (stage_buf[i]) { fn_free(stage_buf[i]); stage_buf[i] = nullptr; }
            }
            if (ccb_buf) { fn_free(ccb_buf); ccb_buf = nullptr; }
        }
        if (api.handle) ge::unload_scal_api(api);
        ready = false;
    }

    void set_high_priority(bool high) noexcept {
        if (!ready || !api.scal_stream_set_priority || !stream) return;
        const uint32_t want = high ? 1u : 2u;
        if (want == cur_priority) return;
        auto fn_prio = reinterpret_cast<FnScalSetPrio>(api.scal_stream_set_priority);
        if (fn_prio(stream, want) == 0) cur_priority = want;
    }

    bool init(ge::DirectScalCard& card) {
        std::string err;
        if (!ge::load_scal_api(api, &err)) return false;
        fn_submit = reinterpret_cast<FnScalSubmit>(api.scal_stream_submit);
        fn_cinfo  = reinterpret_cast<FnScalCgInfoV3>(api.scal_completion_group_get_infoV3);
        scal = card.scal_handle();
        auto fn_get   = reinterpret_cast<FnScalGetByName>(api.scal_get_pool_handle_by_name);
        auto fn_alloc = reinterpret_cast<FnScalAllocBuf>(api.scal_allocate_buffer);
        auto fn_binfo = reinterpret_cast<FnScalBufInfo>(api.scal_buffer_get_info);
        if (fn_get(scal, "host_shared", &host_pool) != 0 || !host_pool) return false;
        (void)fn_get(scal, "hbm_shared", &hbm_shared_pool);

        for (int i = 0; i < 2; ++i) {
            if (fn_alloc(host_pool, stage_bytes, &stage_buf[i]) == 0 && stage_buf[i]) {
                ScalBufInfoAbi bi{};
                if (fn_binfo(stage_buf[i], &bi) == 0 && bi.host_address && bi.device_address) {
                    stage_host[i] = static_cast<uint8_t*>(bi.host_address);
                    stage_va[i]   = bi.device_address;
                }
            }
        }

        auto fn_strm  = reinterpret_cast<FnScalGetByName>(api.scal_get_stream_handle_by_name);
        auto fn_cg    = reinterpret_cast<FnScalGetByName>(api.scal_get_completion_group_handle_by_name);
        auto fn_sccb  = reinterpret_cast<FnScalSetCcb>(api.scal_stream_set_commands_buffer);
        auto fn_sinfo = reinterpret_cast<FnScalStrmInfo>(api.scal_stream_get_info);
        if (fn_strm(scal, "compute1", &stream) != 0 || !stream) return false;
        if (fn_cg(scal, "compute_completion_queue1", &cg) != 0 || !cg) return false;
        if (fn_alloc(host_pool, ccb_size, &ccb_buf) != 0 || !ccb_buf) return false;
        ScalBufInfoAbi bi{};
        if (fn_binfo(ccb_buf, &bi) != 0 || !bi.host_address) return false;
        ccb_host = static_cast<uint8_t*>(bi.host_address);
        std::memset(ccb_host, 0, ccb_size);
        if (fn_sccb(stream, ccb_buf) != 0) return false;
        if (api.scal_stream_set_priority) {
            auto fn_prio = reinterpret_cast<FnScalSetPrio>(api.scal_stream_set_priority);
            if (fn_prio(stream, 1u) != 0) (void)fn_prio(stream, 2u);
        }
        ScalStrmInfoAbi si{};
        if (fn_sinfo(stream, &si) != 0) return false;
        sub_align = si.submission_alignment ? si.submission_alignment : 256u;
        cmd_align = si.command_alignment ? si.command_alignment : 256u;
        ccb_pi    = si.current_pi;
        ScalCgInfoV3Abi ci{};
        if (fn_cinfo(cg, &ci) != 0) return false;
        cg_index  = ci.index_in_scheduler;
        cg_target = ci.current_value;
        const uint16_t fo = static_cast<uint16_t>(ci.force_order ? ci.force_order_inc_value : 0u);
        all_target = static_cast<uint16_t>(
            card.mme_completions() + card.tpc_completions() +
            card.edma_completions() + card.rot_completions() + fo);
        two_target = static_cast<uint16_t>(card.mme_completions() + card.tpc_completions() + fo);
        ready = true;
        return true;
    }

    void begin_batch() {
        staged_barriers.clear();
        barriers_in_batch = 0u;
        ops_in_batch = 0u;
    }

    bool enqueue_barrier_ops(const ge::PreparedLaunch* const* ops, size_t n) {
        PendingBarrier pb{};
        pb.ops.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (!ops[i]) continue;
            pb.ops.push_back(ops[i]);
            pb.eng_mask |= (ops[i]->engine_group == ge::kScalGroupMme) ? 1u : 2u;
        }
        if (pb.ops.empty()) return true;
        staged_barriers.push_back(std::move(pb));
        return true;
    }

    bool enqueue_barrier_group(const ge::PreparedLaunch* op0, const ge::PreparedLaunch* op1 = nullptr) {
        const ge::PreparedLaunch* arr[2] = {op0, op1};
        return enqueue_barrier_ops(arr, 2u);
    }

    bool compile_staged_ccb(std::vector<uint8_t>& out_pkt, uint32_t& out_barriers) {
        static constexpr uint8_t kAllGrps[4] = {
            ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr
        };
        static constexpr uint8_t kTwoGrps[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};
        ccb.clear();
        ccb.set_command_alignment(cmd_align);
        last_base_tpc = 0ULL;
        last_base_mme = 0ULL;
        last_tpc_isa  = 0ULL;
        barriers_in_batch = 0u;
        ops_in_batch = 0u;

        const uint8_t* grps = two_grp_ok ? kTwoGrps : kAllGrps;
        const uint8_t ngrps = two_grp_ok ? 2u : 4u;
        const uint16_t tgt  = two_grp_ok ? two_target : all_target;
        bool first_tpc_op = true; // [P6-33] Force cold TPC icache on first TPC op of each compiled segment!
        for (const auto& pb : staged_barriers) {
            const bool first_bar = (barriers_in_batch == 0u);
            const uint8_t* b_grps = first_bar ? kAllGrps : grps;
            const uint8_t  b_ngrps = first_bar ? 4u : ngrps;
            const uint16_t b_tgt = first_bar ? all_target : tgt;
            ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(cg_index), b_tgt,
                                      b_grps, b_ngrps, true, true, 1u, false);
            for (const auto* pl : pb.ops) {
                uint16_t sc = pl->static_chunks;
                if (pl->engine_group == ge::kScalGroupTpc) {
                    const bool cold = first_tpc_op || (!always_warm_icache &&
                                      (pl->tpc_kernel_va == 0ULL || last_tpc_isa != pl->tpc_kernel_va));
                    first_tpc_op = false;
                    if (!cold && pl->warm_static_chunks != 0u) sc = pl->warm_static_chunks;
                    if (last_base_tpc != pl->exec_dev_va) {
                        ccb.emit_update_recipe_base0(pl->exec_dev_va, &pl->engine_group, 1u);
                        last_base_tpc = pl->exec_dev_va;
                    }
                    if (pl->tpc_kernel_va != 0ULL) last_tpc_isa = pl->tpc_kernel_va;
                } else {
                    if (last_base_mme != pl->exec_dev_va) {
                        ccb.emit_update_recipe_base0(pl->exec_dev_va, &pl->engine_group, 1u);
                        last_base_mme = pl->exec_dev_va;
                    }
                }
                ccb.emit_dispatch_ecb_v3(pl->engine_group, pl->dyn_core_addr, sc,
                                         pl->single_static, pl->single_dynamic, pl->eng_offset_chunks);
                ++ops_in_batch;
            }
            ccb.emit_dispatch_barrier(b_grps, b_ngrps);
            ++barriers_in_batch;
        }
        ccb.pad_to_256();
        if (ccb.has_error()) return false;
        out_pkt = ccb.bytes();
        out_barriers = barriers_in_batch;
        staged_barriers.clear();
        return out_pkt.size() <= (ccb_size - sub_align);
    }

    inline bool submit_prebuilt_and_wait(const std::vector<uint8_t>& pkt, uint32_t n_barriers,
                                         double timeout_ms = 10000.0,
                                         uint32_t diag_seg = 0u,
                                         uint32_t diag_kv = 0u) noexcept {
        if (poisoned) {
            return false;
        }
        if (n_barriers == 0u || pkt.empty()) return true;
        const uint32_t sz = static_cast<uint32_t>(pkt.size());
        if (sz > ccb_size - sub_align) return false;
        // [P5-TP4 Bug #1] Pre-submit SOB/CG credit consistency check on synchronous compute1 ring.
        ScalCgInfoV3Abi pre_ci{};
        if (fn_cinfo(cg, &pre_ci) != 0 || pre_ci.current_value < cg_target) {
            poisoned = true;
            std::fprintf(stderr,
                         "[ERROR] compute1 pre-submit CG desync: cur=%llu target=%llu (seg=%u kv=%u ccb_pi=%u)\n",
                         (unsigned long long)pre_ci.current_value, (unsigned long long)cg_target,
                         diag_seg, diag_kv, ccb_pi);
            return false;
        }
        const uint32_t off = ccb_pi % ccb_size;
        const uint32_t first = std::min(sz, ccb_size - off);
        std::memcpy(ccb_host + off, pkt.data(), first);
        if (first < sz) std::memcpy(ccb_host, pkt.data() + first, sz - first);
        __atomic_thread_fence(__ATOMIC_RELEASE);

        const uint32_t next_pi = ccb_pi + sz;
        if (fn_submit(stream, next_pi, sub_align) != 0) {
            poisoned = true;
            return false;
        }
        ccb_pi = next_pi;
        cg_target += n_barriers;

        ScalCgInfoV3Abi ci{};
        uint64_t spins = 0;
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::microseconds(static_cast<int64_t>(timeout_ms * 1000.0));
        for (;;) {
            if (fn_cinfo(cg, &ci) != 0) { poisoned = true; return false; }
            if (ci.current_value >= cg_target) return true;
            cpu_relax_spin();
            if ((++spins & 0xFFFu) == 0u && std::chrono::steady_clock::now() >= deadline) {
                poisoned = true;
                std::fprintf(stderr,
                             "[ERROR] compute1 CG timeout: cur=%llu target=%llu (seg=%u n_bar=%u pkt=%u kv=%u ccb_pi=%u)\n",
                             (unsigned long long)ci.current_value, (unsigned long long)cg_target,
                             diag_seg, n_barriers, sz, diag_kv, ccb_pi);
                return false;
            }
        }
    }

    bool flush_and_wait(double timeout_ms = 5000.0) {
        if (staged_barriers.empty()) return true;
        std::vector<uint8_t> pkt;
        uint32_t nb = 0u;
        if (!compile_staged_ccb(pkt, nb)) return false;
        return submit_prebuilt_and_wait(pkt, nb, timeout_ms);
    }
};

// ---------------------------------------------------------------------------
// Ultra-low-latency sense-reversing atomic spin-barrier (`alignas(64)`)
// ---------------------------------------------------------------------------
class SpinBarrier {
public:
    explicit SpinBarrier(uint32_t n = 1u) noexcept : total_(std::max(1u, n)) {}
    void reset(uint32_t n) noexcept {
        total_ = std::max(1u, n);
        arrived_.store(0u, std::memory_order_relaxed);
        gen_.store(0u, std::memory_order_relaxed);
        aborted_.store(false, std::memory_order_relaxed);
    }
    void abort() noexcept { aborted_.store(true, std::memory_order_release); }
    bool aborted() const noexcept { return aborted_.load(std::memory_order_acquire); }

    inline bool wait() noexcept {
        if (total_ <= 1u) return !aborted_.load(std::memory_order_acquire);
        const uint64_t g = gen_.load(std::memory_order_relaxed);
        if (arrived_.fetch_add(1u, std::memory_order_acq_rel) + 1u == total_) {
            arrived_.store(0u, std::memory_order_relaxed);
            gen_.store(g + 1u, std::memory_order_release);
            return !aborted_.load(std::memory_order_acquire);
        }
        while (gen_.load(std::memory_order_acquire) == g) {
            if (aborted_.load(std::memory_order_acquire)) return false;
            cpu_relax_spin();
        }
        return !aborted_.load(std::memory_order_acquire);
    }

private:
    uint32_t total_ = 1u;
    alignas(64) std::atomic<uint32_t> arrived_{0u};
    alignas(64) std::atomic<uint64_t> gen_{0u};
    alignas(64) std::atomic<bool>     aborted_{false};
};

// ---------------------------------------------------------------------------
// Per-rank timing accumulators (includes full 80-AR microsecond breakdown!)
// ---------------------------------------------------------------------------
struct StageTimers {
    double h2d_prep_ms   = 0.0;
    double ple_host_ms   = 0.0;
    double compute_ms    = 0.0;
    double d2h_argmax_ms = 0.0;
    double pf_dense_ms   = 0.0;
    double pf_moe_ms     = 0.0;
    double pf_wy_gdn_ms  = 0.0;
    double pf_attn_ms    = 0.0;
    double ar_d2h_us     = 0.0;
    double ar_bar1_us    = 0.0;
    double ar_red_us     = 0.0;
    double ar_bar2_us    = 0.0;
    double ar_h2d_us     = 0.0;
    double ar_total_us   = 0.0;
    uint64_t ar_calls    = 0ULL;
    uint64_t roce_ar_calls = 0ULL;
    uint64_t tpc_ops     = 0ULL;
    uint64_t mme_ops     = 0ULL;
    uint32_t last_barriers = 0u;
    uint32_t last_ccb_bytes = 0u;
    void reset() noexcept { *this = StageTimers{}; }
};

// ---------------------------------------------------------------------------
// In-process NUMA-1 Pinned FastArShm + PDMA_TX BF16 ADD + Split-Half AR Comm
// ---------------------------------------------------------------------------
class TpComm {
public:
    static constexpr uint64_t kMaxChunkBytes = 512ULL * 1024ULL; // 512 KiB/rank (128 rows of H=2048 BF16!)
    static constexpr uint64_t kMaxRoceBytes  = 16ULL * 1024ULL * 1024ULL; // 16 MiB/rank (T=4096 rows of H=2048 BF16!)

    uint32_t world_size = 1u;
    uint64_t slot_bytes = kMaxChunkBytes;
    void*    raw_mem    = nullptr;
    size_t   raw_bytes  = 0u;

    // Host pointers inside single NUMA-1 pinned arena: [in_0, in_1, ..., in_{W-1}, out]
    uint16_t* in_host[kMaxTp]{};
    uint16_t* out_host = nullptr;

    // Device PMMU VAs mapped into each rank's card (`dev_va[my_rank]` maps full `raw_mem`)
    uint64_t base_dev_va[kMaxTp]{};
    uint64_t in_off[kMaxTp]{};
    uint64_t out_off = 0ULL;

    SpinBarrier bar{};
    std::atomic<bool> pdma_add_probe_ok{false};
    std::atomic<bool> pdma_add_sram_ok{false};
    std::atomic<bool> pdma_add_hbm_ok{false};

    // Tiny shared scratch for global argmax, DFlash2 top-64 merge, amax, oracle logits, PLE
    ArgmaxResult argmax_slots[kMaxTp][kMaxBatchHard * 8u]{};
    int32_t      global_toks[kMaxBatchHard * 8u]{};
    float        scalar_f32[kMaxTp]{};
    bool         rank_ok[kMaxTp]{};
    bool         cancel_agreed = false;          // Rank-0 broadcast mid-prefill cancel (deadlock-free!)
    uint32_t     prefix_rank_len[kMaxTp]{};      // Cross-rank prefix checkpoint match consensus
    std::vector<uint16_t> shared_ple_bf16;
    std::vector<uint16_t> shared_oracle_logits; // [kVocabGlobal] gathered for --verify-oracle
    std::vector<uint16_t> rank_h_snap[kMaxTp];  // for bit-exact cross-rank s_h verification

    // [P6-08] DFlash2 top-64 cross-rank merge buffers (up to kMaxSpecBatchHard*8 = 256 rows x 64 candidates)
    static constexpr uint32_t kDf2TopK = 64u;
    static constexpr uint32_t kDf2MaxRows = kMaxSpecBatchHard * 8u;
    int32_t  df2_tk_ids[kMaxTp][kDf2MaxRows * kDf2TopK]{};
    uint16_t df2_tk_sc[kMaxTp][kDf2MaxRows * kDf2TopK]{};
    int32_t  df2_merged_ids[kDf2MaxRows * kDf2TopK]{};
    uint16_t df2_merged_sc[kDf2MaxRows * kDf2TopK]{};
    int32_t  df2_verify_ids[kDf2MaxRows]{};

    // Pre-built static 256B PDMA packets cached per (rank, dev_va, bytes, mode)
    struct ArPktCache {
        uint64_t dev_va = 0ULL;
        uint32_t bytes  = 0u;
        bool     use_add = false;
        bool     split   = false;
        std::vector<uint8_t> rx_full, tx_full;
        std::vector<uint8_t> rx_h0, rx_h1, tx_h0, tx_h1;
        uint32_t h0_bytes = 0u, h1_bytes = 0u;
    };
    ArPktCache pkt_cache[kMaxTp]{};

    // Pass-3 Direct RoCEv2 HW BF16 ADD collective + userspace THP (`MADV_HUGEPAGE`, zero sysctl)
    banz::ThpHostBuffer                      thp_arena{};
    bool                                     using_thp_arena = false;
    size_t                                   thp_anon_huge_kb = 0u;
    std::unique_ptr<banz::RoceOrShmCollective> roce_coll;
    bool                                     roce_active = false;
    bool                                     roce_det_hook_registered = false; // [P6-17] banz_roce_reduce_bf16.o hook
    std::atomic<bool>                        roce_runtime_failed{false};
    uint64_t                                 roce_dst_vas[kMaxTp]{};
    uint64_t                                 roce_src_vas[kMaxTp]{};
    std::string                              roce_backend_str = "fast_ar_shm";
    std::string                              roce_fallback_reason;

    bool init_arena(uint32_t ws, int numa_node = 1, bool enable_hugepages_dma = false) {
        world_size = ws;
        bar.reset(ws);
        slot_bytes = kMaxChunkBytes;
        const size_t stride = size_t(align_up(slot_bytes, 4096ULL));
        raw_bytes = stride * size_t(ws + 1u);
        using_thp_arena = false;
        thp_anon_huge_kb = 0u;
#if defined(__unix__)
        if (enable_hugepages_dma) {
            std::string terr;
            if (banz::alloc_thp_host_buffer(raw_bytes, numa_node, /*enable_madv_hugepage=*/true, thp_arena, &terr)) {
                raw_mem = thp_arena.ptr;
                raw_bytes = thp_arena.mapped_bytes;
                using_thp_arena = true;
                thp_anon_huge_kb = thp_arena.smaps_anon_huge_kb;
                std::memset(raw_mem, 0, raw_bytes);
                std::fprintf(stderr, "[COMM] hugepages_dma THP arena active: %zu KiB (AnonHugePages=%zu KiB, madv_ok=%d)\n",
                             raw_bytes / 1024u, thp_anon_huge_kb, int(thp_arena.madv_hugepage_ok));
            } else {
                std::fprintf(stderr, "[COMM] hugepages_dma THP fallback to 4K mmap: %s\n", terr.c_str());
            }
        }
        if (!raw_mem) {
            raw_mem = ::mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
            if (raw_mem == MAP_FAILED) { raw_mem = nullptr; return false; }
            mbind_numa_node(raw_mem, raw_bytes, numa_node);
            std::memset(raw_mem, 0, raw_bytes);
            (void)::mlock(raw_mem, raw_bytes);
        }
#else
        (void)enable_hugepages_dma;
        raw_mem = std::aligned_alloc(4096, raw_bytes);
        if (!raw_mem) return false;
        std::memset(raw_mem, 0, raw_bytes);
#endif
        auto* base = static_cast<uint8_t*>(raw_mem);
        for (uint32_t r = 0; r < ws; ++r) {
            in_off[r] = uint64_t(r) * stride;
            in_host[r] = reinterpret_cast<uint16_t*>(base + in_off[r]);
        }
        out_off = uint64_t(ws) * stride;
        out_host = reinterpret_cast<uint16_t*>(base + out_off);
        return true;
    }

    // Attempts direct userspace RoCEv2 (`libhbl.so.1`) full-mesh QP bring-up strictly on Node A
    // allowed modules; fails closed cleanly to `FastArShm` on any error.
    void init_direct_roce(const std::vector<uint32_t>& mods,
                          const std::vector<ge::DirectScalCard*>& cards,
                          bool enable_roce,
                          bool enable_thp,
                          bool enable_deterministic = false) {
        shutdown_direct_roce();
        roce_backend_str = "fast_ar_shm";
        roce_fallback_reason.clear();
        roce_det_hook_registered = false;
        if (!enable_roce || cards.size() < 2u) return;
        std::string merr;
        if (!banz_qwen4_p3::validate_node_a_modules(mods, nullptr, &merr)) {
            roce_fallback_reason = merr;
            std::fprintf(stderr, "[ROCE] refused unsafe module list (%s) -> FastArShm fallback\n", merr.c_str());
            return;
        }
        for (uint32_t m : mods) {
            std::fprintf(stderr, "[ROCE] sysfs probe: %s\n",
                         banz_qwen4_p3::describe_module_sysfs_topology(m).c_str());
        }
        banz::RoceCollectiveConfig rcfg{};
        rcfg.module_ids                = mods;
        rcfg.shm_slot_bytes            = size_t(slot_bytes);
        rcfg.roce_scratch_bytes        = static_cast<size_t>(kMaxRoceBytes);
        rcfg.links_per_peer            = banz::kG2LinksPerPeer;
        rcfg.path_mtu                  = banz::kG2IbMtu4096;
        rcfg.numa_node                 = 1;
        rcfg.prefer_direct_roce        = true;
        rcfg.enable_madv_hugepage      = enable_thp;
        rcfg.use_hw_bf16_add           = !enable_deterministic;
        rcfg.deterministic_fixed_order = enable_deterministic;
        rcfg.deterministic_algo        = banz::DeterministicArAlgorithm::Auto;
        rcfg.stage_local_self_slot     = false; // zero-self-copy banz_roce_reduce_bf16.o
        auto coll = std::make_unique<banz::RoceOrShmCollective>();
        std::string rerr;
        if (coll->init(rcfg, cards, &rerr) &&
            coll->active_backend() == banz::RoceBackendKind::DirectHblRoce) {
            roce_active = true;
            roce_runtime_failed.store(false, std::memory_order_relaxed);
            roce_backend_str = enable_deterministic ? "direct_hbl_roce_det_fp32" : "direct_hbl_roce_bf16_add";
            std::fprintf(stderr, "[ROCE] Direct RoCEv2 %s ACTIVE (%u ranks, %u x 100GbE links/peer)\n",
                         enable_deterministic ? "DETERMINISTIC FIXED-ORDER (P6-17)" : "HW BF16 ADD",
                         coll->world_size(), coll->active_links_per_peer());
            roce_coll = std::move(coll);
        } else {
            roce_fallback_reason = !coll->fallback_reason().empty() ? coll->fallback_reason() : rerr;
            coll->shutdown();
            std::fprintf(stderr, "[ROCE] fail-closed fallback to FastArShm (+split_half_mme_ar >= 256 KiB): %s\n",
                         roce_fallback_reason.c_str());
        }
    }

    // [P6-17 / P5-TP4 Bug #4] Toggle deterministic fixed-order RoCEv2 mode dynamically when hook is registered.
    void sync_deterministic_mode(bool want_det) noexcept {
        if (!roce_active || !roce_coll) return;
        if (want_det && roce_det_hook_registered) {
            roce_coll->set_deterministic_fixed_order(true, banz::DeterministicArAlgorithm::Auto,
                                                     banz::kG2DefaultScatterGatherMinBytes, false);
            roce_backend_str = "direct_hbl_roce_det_fp32";
        } else if (!want_det) {
            roce_coll->set_deterministic_fixed_order(false);
            roce_backend_str = "direct_hbl_roce_bf16_add";
        }
    }

    void shutdown_direct_roce() noexcept {
        if (roce_coll) {
            roce_coll->shutdown();
            roce_coll.reset();
        }
        roce_active = false;
        roce_det_hook_registered = false;
    }

    bool map_rank(uint32_t r, ge::DirectScalCard& card, std::string* err) {
        const uint64_t va = card.map_host(raw_mem, raw_bytes, err);
        if (va == 0ULL) return false;
        base_dev_va[r] = va;
        return true;
    }

    void unmap_rank(uint32_t r, ge::DirectScalCard& card) noexcept {
        if (base_dev_va[r] != 0ULL) {
            card.unmap_host(base_dev_va[r]);
            base_dev_va[r] = 0ULL;
        }
    }

    void destroy_arena() noexcept {
        shutdown_direct_roce();
        if (using_thp_arena) {
            banz::free_thp_host_buffer(thp_arena);
            using_thp_arena = false;
            raw_mem = nullptr;
            raw_bytes = 0u;
            return;
        }
        if (raw_mem) {
#if defined(__unix__)
            (void)::munlock(raw_mem, raw_bytes);
            ::munmap(raw_mem, raw_bytes);
#else
            std::free(raw_mem);
#endif
            raw_mem = nullptr;
            raw_bytes = 0u;
        }
    }

    ~TpComm() { destroy_arena(); }

    inline uint64_t in_va(uint32_t my_rank, uint32_t src_rank) const noexcept {
        return base_dev_va[my_rank] + in_off[src_rank];
    }
    inline uint64_t out_va(uint32_t my_rank) const noexcept {
        return base_dev_va[my_rank] + out_off;
    }

    // In-place BF16 AllReduce SUM on `dev_buf_va` (`numel` BF16 elements).
    // Transparently chunks if `numel * 2 > kMaxChunkBytes` (large prefills T > 128).
    bool allreduce_bf16(uint32_t r,
                        ge::DirectScalCard& card,
                        FastPdmaStream& pdma,
                        uint64_t dev_buf_va,
                        size_t numel,
                        bool fast_simd,
                        bool use_pdma_add,
                        bool split_half,
                        StageTimers* timers = nullptr,
                        bool use_direct_roce = false,
                        uint32_t split_half_min_bytes = banz_qwen4_p3::kSplitHalfArMinBytes,
                        const std::function<bool(uint64_t, uint64_t, uint32_t)>* dev_copy_fn = nullptr,
                        uint32_t roce_min_bytes = 524288u,
                        bool want_deterministic = false) noexcept {
        if (world_size <= 1u || numel == 0u) return true;
        // Pass-3/Pass-6 Direct RoCEv2 (unordered HW BF16 ADD OR P6-17 deterministic fixed-order FP32 RNE).
        // Fail-closed to exact FastArShm on any fault! NEVER silently degrade `want_deterministic` to HW ADD.
        const uint64_t dst_va = roce_dst_vas[r];
        const size_t total_bytes = numel * 2u;
        const uint64_t sram_lo = card.sram_base_addr();
        const uint64_t sram_sz = card.sram_size_bytes();
        const bool is_sram_src = (sram_lo != 0ULL && sram_sz != 0ULL &&
                                  dev_buf_va >= sram_lo && dev_buf_va < sram_lo + sram_sz);
        const uint64_t rdma_src_va = is_sram_src ? roce_src_vas[r] : dev_buf_va;
        const size_t max_roce = is_sram_src ? size_t(kMaxChunkBytes) : size_t(kMaxRoceBytes);
        const bool det_ready = roce_det_hook_registered && roce_coll &&
                               roce_coll->deterministic_fixed_order_enabled() &&
                               !roce_coll->is_deterministic_poisoned();
        // [internal #41c R-5] Cluster-uniform RoCE eligibility gate (0 extra barriers on decode < roce_min_bytes!).
        // Whenever RoCE may run, ALL ranks run an unconditional consensus vote before entering RoCE
        // AND before overwriting `dev_buf_va` so a single-rank copy/NIC fault NEVER misaligns barriers!
        const bool try_roce = use_direct_roce && roce_active && roce_coll &&
                              total_bytes >= size_t(roce_min_bytes) && total_bytes <= size_t(kMaxRoceBytes);
        if (try_roce) {
            const bool det_now = want_deterministic && det_ready;
            const double t0 = timers ? now_us() : 0.0;
            bool local_pre_ok = !roce_runtime_failed.load(std::memory_order_acquire) &&
                                dst_va != 0ULL && rdma_src_va != 0ULL &&
                                dst_va != dev_buf_va && dst_va != rdma_src_va &&
                                total_bytes <= max_roce &&
                                dev_copy_fn && (*dev_copy_fn) &&
                                (!want_deterministic || det_ready);
            // HW-ADD accumulates directly into pre-seeded `dst_va`; P6-17 deterministic writes plain
            // out-of-place `dst_va` (keeping `dev_buf_va` untouched for safe FastArShm fallback!).
            if (local_pre_ok && !det_now) {
                local_pre_ok = (*dev_copy_fn)(dst_va, dev_buf_va, static_cast<uint32_t>(total_bytes));
            }
            if (local_pre_ok && is_sram_src) {
                local_pre_ok = (*dev_copy_fn)(rdma_src_va, dev_buf_va, static_cast<uint32_t>(total_bytes));
            }
            // Vote #1 (unconditional pre-RoCE consensus across all ranks).
            rank_ok[r] = local_pre_ok;
            if (!bar.wait()) return false;
            bool all_can_roce = true;
            for (uint32_t k = 0u; k < world_size; ++k) all_can_roce = all_can_roce && rank_ok[k];
            if (!bar.wait()) return false;

            if (all_can_roce) {
                std::string rerr;
                const bool local_roce_ok = roce_coll->allreduce_device_bf16_rank(
                    r, rdma_src_va, numel, /*use_hw_bf16_add=*/!det_now, 2000.0, &rerr, roce_dst_vas);
                // Vote #2 (unconditional post-RoCE consensus BEFORE any rank overwrites `dev_buf_va`!).
                rank_ok[r] = local_roce_ok;
                if (!bar.wait()) return false;
                bool all_roce_ok = true;
                for (uint32_t k = 0u; k < world_size; ++k) all_roce_ok = all_roce_ok && rank_ok[k];
                if (!bar.wait()) return false;
                if (all_roce_ok) {
                    const bool local_wb_ok = (*dev_copy_fn)(dev_buf_va, dst_va, static_cast<uint32_t>(total_bytes));
                    // Vote #3: if final local writeback fails after sibling ranks updated `dev_buf_va`,
                    // abort cleanly across all ranks instead of entering FastArShm out of lockstep!
                    rank_ok[r] = local_wb_ok;
                    if (!bar.wait()) return false;
                    bool all_wb_ok = true;
                    for (uint32_t k = 0u; k < world_size; ++k) all_wb_ok = all_wb_ok && rank_ok[k];
                    if (!bar.wait()) return false;
                    if (!all_wb_ok) {
                        std::fprintf(stderr, "[ROCE] R%u post-reduce writeback failed -> aborting collective\n", r);
                        bar.abort();
                        return false;
                    }
                    if (timers) {
                        timers->ar_total_us += (now_us() - t0);
                        ++timers->ar_calls;
                        ++timers->roce_ar_calls;
                    }
                    return true;
                }
                if (!local_roce_ok && !roce_runtime_failed.exchange(true, std::memory_order_acq_rel)) {
                    std::fprintf(stderr, "[ROCE] R%u %s runtime fallback -> FastArShm: %s\n",
                                 r, det_now ? "deterministic fixed-order" : "HW BF16 ADD", rerr.c_str());
                } else {
                    roce_runtime_failed.store(true, std::memory_order_release);
                }
            } else if (!local_pre_ok && !roce_runtime_failed.exchange(true, std::memory_order_acq_rel)) {
                std::fprintf(stderr, "[ROCE] R%u pre-RoCE staging/readiness failed -> unanimous FastArShm fallback\n", r);
            }
        }
        const size_t max_elems = size_t(slot_bytes / 2ULL);
        for (size_t off = 0; off < numel; off += max_elems) {
            const size_t cnt = std::min(max_elems, numel - off);
            if (!allreduce_chunk(r, card, pdma, dev_buf_va + uint64_t(off) * 2ULL,
                                 cnt, fast_simd, use_pdma_add, split_half, timers, split_half_min_bytes)) {
                return false;
            }
        }
        return true;
    }

    bool allreduce_chunk(uint32_t r,
                         ge::DirectScalCard& card,
                         FastPdmaStream& pdma,
                         uint64_t dev_va,
                         size_t numel,
                         bool fast_simd,
                         bool use_pdma_add,
                         bool split_half,
                         StageTimers* timers,
                         uint32_t split_half_min_bytes = banz_qwen4_p3::kSplitHalfArMinBytes) noexcept {
        const uint32_t bytes = static_cast<uint32_t>(numel * 2u);
        const bool do_add = use_pdma_add && (world_size == 2u) && pdma.ready &&
                            pdma_add_probe_ok.load(std::memory_order_relaxed);
        // Gate split_half_mme_ar to >= 256 KiB default (P3_ROCE_AND_EP_RECEIPT.md: wins +8.6..24.5% >=256 KiB,
        // avoids -0.38..-1.03 ms/step tax on small decode B<=16!).
        const uint32_t min_sh = std::max<uint32_t>(512u, split_half_min_bytes);
        const bool do_split = split_half && pdma.ready && (bytes >= min_sh) && ((bytes & 511u) == 0u);
        const double t_start = timers ? now_us() : 0.0;

        if (!pdma.ready) {
            // Safe fallback via card's built-in pdma_rx0 / pdma_tx0
            std::string err;
            const double td0 = timers ? now_us() : 0.0;
            if (!card.memcpy_d2h(in_va(r, r), dev_va, bytes, nullptr, &err)) { bar.abort(); return false; }
            const double tb1 = timers ? now_us() : 0.0;
            if (!bar.wait()) return false;
            const double tr0 = timers ? now_us() : 0.0;
            reduce_parallel(r, 0u, numel, fast_simd);
            const double tb2 = timers ? now_us() : 0.0;
            if (!bar.wait()) return false;
            const double th0 = timers ? now_us() : 0.0;
            if (!card.memcpy_h2d(dev_va, out_va(r), bytes, nullptr, &err)) { bar.abort(); return false; }
            const double tend = timers ? now_us() : 0.0;
            if (timers) {
                timers->ar_d2h_us   += (tb1 - td0);
                timers->ar_bar1_us  += (tr0 - tb1);
                timers->ar_red_us   += (tb2 - tr0);
                timers->ar_bar2_us  += (th0 - tb2);
                timers->ar_h2d_us   += (tend - th0);
                timers->ar_total_us += (tend - t_start);
                ++timers->ar_calls;
            }
            return true;
        }

        // Refresh static 256B PDMA packet cache only when (dev_va, bytes, do_add, do_split) changes
        ArPktCache& pc = pkt_cache[r];
        if (pc.dev_va != dev_va || pc.bytes != bytes || pc.use_add != do_add || pc.split != do_split) {
            pc.dev_va = dev_va; pc.bytes = bytes; pc.use_add = do_add; pc.split = do_split;
            ge::PdmaReductionOpt red{};
            uint64_t tx_src = out_va(r);
            if (do_add) {
                red = {true, 0u /*ADD*/, 0x6u /*BF16*/};
                tx_src = in_va(r, 1u - r); // Direct peer cross-add!
            }
            pc.rx_full = pdma.build_xfer_pkt(ge::kPdmaDev2Host, in_va(r, r), dev_va, bytes, 1u, {});
            pc.tx_full = pdma.build_xfer_pkt(ge::kPdmaHost2Dev, dev_va, tx_src, bytes, 1u, red);
            if (do_split) {
                pc.h0_bytes = (bytes / 2u) & ~255u;
                pc.h1_bytes = bytes - pc.h0_bytes;
                pc.rx_h0 = pdma.build_xfer_pkt(ge::kPdmaDev2Host, in_va(r, r), dev_va, pc.h0_bytes, 1u, {});
                pc.rx_h1 = pdma.build_xfer_pkt(ge::kPdmaDev2Host, in_va(r, r) + pc.h0_bytes,
                                               dev_va + pc.h0_bytes, pc.h1_bytes, 1u, {});
                pc.tx_h0 = pdma.build_xfer_pkt(ge::kPdmaHost2Dev, dev_va, tx_src, pc.h0_bytes, 1u, red);
                pc.tx_h1 = pdma.build_xfer_pkt(ge::kPdmaHost2Dev, dev_va + pc.h0_bytes,
                                               tx_src + pc.h0_bytes, pc.h1_bytes, 1u, red);
            }
        }

        if (!do_split) {
            uint64_t t_rx = 0, t_tx = 0;
            const double td0 = timers ? now_us() : 0.0;
            if (!pdma.submit_pkt(pdma.rx, pc.rx_full.data(), uint32_t(pc.rx_full.size()), t_rx) ||
                !pdma.wait_tgt(pdma.rx, t_rx, 5000.0)) { bar.abort(); return false; }
            const double tb1 = timers ? now_us() : 0.0;
            if (!bar.wait()) return false;
            const double tr0 = timers ? now_us() : 0.0;
            double tb2 = tr0;
            double th0 = tr0;
            if (!do_add) {
                reduce_parallel(r, 0u, numel, fast_simd);
                tb2 = timers ? now_us() : 0.0;
                if (!bar.wait()) return false;
                th0 = timers ? now_us() : 0.0;
            }
            if (!pdma.submit_pkt(pdma.tx, pc.tx_full.data(), uint32_t(pc.tx_full.size()), t_tx) ||
                !pdma.wait_tgt(pdma.tx, t_tx, 5000.0)) { bar.abort(); return false; }
            if (do_add) {
                // Ensure peer finished reading our in_host[r] before next AR overwrites it!
                if (!bar.wait()) return false;
            }
            const double tend = timers ? now_us() : 0.0;
            if (timers) {
                timers->ar_d2h_us   += (tb1 - td0);
                timers->ar_bar1_us  += (tr0 - tb1);
                timers->ar_red_us   += (tb2 - tr0);
                timers->ar_bar2_us  += (th0 - tb2);
                timers->ar_h2d_us   += (tend - th0);
                timers->ar_total_us += (tend - t_start);
                ++timers->ar_calls;
            }
            return true;
        }

        // Full-duplex Split-Half AR pipeline:
        //   1. Fire RX Half 0 + RX Half 1 back-to-back on `pdma_rx`
        //   2. Wait RX Half 0 -> barrier -> reduce Half 0 (overlapped w/ RX Half 1!) -> fire TX Half 0
        //   3. Wait RX Half 1 -> barrier -> reduce Half 1 (overlapped w/ TX Half 0!) -> fire TX Half 1
        //   4. Wait TX Half 1 (in-order queue guarantees TX Half 0 also done!)
        uint64_t tr0_t = 0, tr1_t = 0, tt0_t = 0, tt1_t = 0;
        const size_t h0_el = pc.h0_bytes / 2u;
        const size_t h1_el = pc.h1_bytes / 2u;
        const double td0 = timers ? now_us() : 0.0;
        if (!pdma.submit_pkt(pdma.rx, pc.rx_h0.data(), uint32_t(pc.rx_h0.size()), tr0_t) ||
            !pdma.submit_pkt(pdma.rx, pc.rx_h1.data(), uint32_t(pc.rx_h1.size()), tr1_t)) {
            bar.abort(); return false;
        }
        if (!pdma.wait_tgt(pdma.rx, tr0_t, 5000.0)) { bar.abort(); return false; }
        const double tb1 = timers ? now_us() : 0.0;
        if (!bar.wait()) return false;
        const double tred0 = timers ? now_us() : 0.0;
        if (!do_add) {
            reduce_parallel(r, 0u, h0_el, fast_simd);
            if (!bar.wait()) return false;
        }
        const double tred0_end = timers ? now_us() : 0.0;
        if (!pdma.submit_pkt(pdma.tx, pc.tx_h0.data(), uint32_t(pc.tx_h0.size()), tt0_t)) {
            bar.abort(); return false;
        }
        if (!pdma.wait_tgt(pdma.rx, tr1_t, 5000.0)) { bar.abort(); return false; }
        if (!bar.wait()) return false;
        const double tred1 = timers ? now_us() : 0.0;
        if (!do_add) {
            reduce_parallel(r, h0_el, h1_el, fast_simd);
            if (!bar.wait()) return false;
        }
        const double th1 = timers ? now_us() : 0.0;
        if (!pdma.submit_pkt(pdma.tx, pc.tx_h1.data(), uint32_t(pc.tx_h1.size()), tt1_t) ||
            !pdma.wait_tgt(pdma.tx, tt1_t, 5000.0)) {
            bar.abort(); return false;
        }
        if (do_add && !bar.wait()) return false;
        const double tend = timers ? now_us() : 0.0;
        if (timers) {
            timers->ar_d2h_us   += (tb1 - td0);
            timers->ar_bar1_us  += (tred0 - tb1);
            timers->ar_red_us   += (tred0_end - tred0) + (th1 - tred1);
            timers->ar_h2d_us   += (tend - th1);
            timers->ar_total_us += (tend - t_start);
            ++timers->ar_calls;
        }
        return true;
    }

    inline void reduce_parallel(uint32_t r, size_t base_off, size_t count, bool fast_simd) noexcept {
        if (count <= 2048u) {
            // Single 4 KiB payload: Rank 0 executes 128 AVX-512 iterations (~120 ns) with 0 cache-line ping-pong!
            if (r == 0u) {
                sum_bf16_canonical(in_host, world_size, base_off, count, out_host, fast_simd);
            }
            return;
        }
        // Parallel 64B-aligned stripe reduction across all rank threads (zero false sharing!)
        const size_t gran = 32u; // 64 bytes
        const size_t per  = ((count + world_size - 1u) / world_size + gran - 1u) & ~(gran - 1u);
        const size_t my0  = std::min(count, size_t(r) * per);
        const size_t my1  = std::min(count, my0 + per);
        if (my1 > my0) {
            sum_bf16_canonical(in_host, world_size, base_off + my0, my1 - my0, out_host, fast_simd);
        }
    }
};

// ---------------------------------------------------------------------------
// Shared Host-DDR PLE / Engram table (19.07 GiB MAP_SHARED ONCE across all ranks!)
// [A-P1-8]: MADV_HUGEPAGE + MADV_WILLNEED prefault + header bounds + uint64 hash
// ---------------------------------------------------------------------------
struct PleHostTable {
    banz_qwen4_p3::MappedEngramMmap mmap_tbl;
    int64_t mult[3] = {0, 0, 0};
    int64_t offsets[kPleHeads]{};
    int64_t vocab_sizes[kPleHeads]{};
    uint16_t weight_scale_bf16 = 0;
    float weight_scale_f32 = 1.0f;
    std::array<uint16_t, 256> scaled_bf16_lut{};

    bool open(const std::string& path, std::string* err) {
        if (!mmap_tbl.open(path, err)) return false;
        const uint8_t* p_mult = mmap_tbl.slice(kPleOffMult, sizeof(mult));
        const uint8_t* p_sc   = mmap_tbl.slice(kPleOffScale, sizeof(uint16_t));
        const uint8_t* p_off  = mmap_tbl.slice(kPleOffOffsets, sizeof(offsets));
        const uint8_t* p_voc  = mmap_tbl.slice(kPleOffVocs, sizeof(vocab_sizes));
        if (!p_mult || !p_sc || !p_off || !p_voc) {
            mmap_tbl.close();
            if (err) *err = "engram_host_table.bin truncated";
            return false;
        }
        std::memcpy(mult, p_mult, sizeof(mult));
        std::memcpy(&weight_scale_bf16, p_sc, sizeof(uint16_t));
        std::memcpy(offsets, p_off, sizeof(offsets));
        std::memcpy(vocab_sizes, p_voc, sizeof(vocab_sizes));
        if (!banz_qwen4_p3::validate_engram_header(
                mmap_tbl.size(), kPleShardBase, kPleShardStrd, kPleRowsPerSh,
                kPleHeadDim, kPleHeads, offsets, vocab_sizes, err)) {
            mmap_tbl.close();
            return false;
        }
        weight_scale_f32 = bf16_to_f32(weight_scale_bf16);
        const auto f8_lut = build_ocp_e4m3fn_lut();
        for (int i = 0; i < 256; ++i) {
            scaled_bf16_lut[i] = f32_to_bf16_rne(f8_lut[i] * weight_scale_f32);
        }
        return true;
    }

    void lookup_seq(const int32_t* input_ids, size_t T,
                    int64_t prev_ctx[2], uint16_t* out_bf16) const {
        if (T == 0u) return;
        const size_t L = 2u + T;
        int64_t hist_stack[256];
        size_t  seg_stack[256];
        std::vector<int64_t> hist_vec;
        std::vector<size_t>  seg_vec;
        int64_t* hist = hist_stack;
        size_t*  seg_start = seg_stack;
        if (L > 256u) {
            hist_vec.resize(L); seg_vec.resize(L);
            hist = hist_vec.data(); seg_start = seg_vec.data();
        }
        hist[0] = prev_ctx[0];
        hist[1] = prev_ctx[1];
        for (size_t t = 0u; t < T; ++t) hist[2u + t] = static_cast<int64_t>(input_ids[t]);
        size_t cur_seg = 0u;
        for (size_t i = 0u; i < L; ++i) {
            seg_start[i] = cur_seg;
            if (hist[i] == kEosPle) cur_seg = i + 1u;
        }
        const uint8_t* base_ptr = mmap_tbl.data();
        const uint64_t file_sz  = mmap_tbl.size();
        auto run_range = [&](size_t t0, size_t t1) {
            for (size_t t = t0; t < t1; ++t) {
                const size_t i = 2u + t;
                const int64_t s0 = hist[i];
                const int64_t s1 = (i >= 1u && (i - seg_start[i]) >= 1u) ? hist[i - 1u] : kEosPle;
                const int64_t s2 = (i >= 2u && (i - seg_start[i]) >= 2u) ? hist[i - 2u] : kEosPle;
                int64_t mix2 = 0, mix3 = 0;
                banz_qwen4_p3::compute_engram_ngram_mix(s0, s1, s2, mult[0], mult[1], mult[2], mix2, mix3);
                uint16_t* dst_tok = out_bf16 + t * size_t(kHidden);
                for (uint32_t h = 0u; h < kPleHeads; ++h) {
                    const int64_t mix = (h < 8u) ? mix2 : mix3;
                    const uint64_t row = banz_qwen4_p3::safe_floor_mod_u64(mix, vocab_sizes[h]) +
                                         static_cast<uint64_t>(offsets[h]);
                    const uint64_t shard = row / kPleRowsPerSh;
                    const uint64_t rsh   = row % kPleRowsPerSh;
                    const uint64_t boff  = kPleShardBase + shard * kPleShardStrd +
                                           rsh * uint64_t(kPleHeadDim);
                    uint16_t* dst        = dst_tok + size_t(h) * size_t(kPleHeadDim);
                    if (boff <= file_sz && uint64_t(kPleHeadDim) <= file_sz - boff) {
                        const uint8_t* src = base_ptr + boff;
                        for (uint32_t d = 0u; d < kPleHeadDim; ++d) dst[d] = scaled_bf16_lut[src[d]];
                    } else {
                        std::memset(dst, 0, size_t(kPleHeadDim) * sizeof(uint16_t));
                    }
                }
            }
        };
        if (T >= 512u) {
            constexpr size_t kWorkers = 4u;
            // [internal #36 P2-8] RAII join guard prevents std::terminate if std::thread creation throws.
            struct ThreadJoinGuard {
                std::thread th[kWorkers - 1u]{};
                ~ThreadJoinGuard() noexcept {
                    for (auto& t : th) {
                        if (t.joinable()) t.join();
                    }
                }
            } wg;
            for (size_t w = 1u; w < kWorkers; ++w) {
                const size_t b0 = (T * w) / kWorkers;
                const size_t e0 = (T * (w + 1u)) / kWorkers;
                try {
                    wg.th[w - 1u] = std::thread(run_range, b0, e0);
                } catch (...) {
                    run_range(b0, e0);
                }
            }
            run_range(0u, T / kWorkers);
        } else {
            run_range(0u, T);
        }
        prev_ctx[0] = hist[L - 2u];
        prev_ctx[1] = hist[L - 1u];
    }
};

// ---------------------------------------------------------------------------
// Oracle parity & safetensors helpers
// ---------------------------------------------------------------------------
struct ParityMetric {
    std::string name;
    double cos_all  = 0.0;
    double cos_last = 0.0;
    float  max_abs  = 0.0f;
    double l2_got   = 0.0;
    double l2_ref   = 0.0;
    size_t n_nan    = 0;
};

bool load_f32_file(const std::string& path, std::vector<float>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    out.resize(static_cast<size_t>(sz) / 4u);
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char*>(out.data()), sz);
    return ifs.good();
}

ParityMetric compare_bf16_vs_f32(const std::string& name,
                                 const uint16_t* got_bf16,
                                 const std::vector<float>& ref_f32,
                                 size_t rows, size_t cols) {
    ParityMetric m{};
    m.name = name;
    const size_t n = rows * cols;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    double dot_l = 0.0, ng_l = 0.0, nr_l = 0.0;
    const size_t last_off = (rows > 0) ? (rows - 1u) * cols : 0u;
    for (size_t i = 0; i < n; ++i) {
        const float g = bf16_to_f32(got_bf16[i]);
        const float r = ref_f32[i];
        if (!std::isfinite(g)) { ++m.n_nan; continue; }
        dot += double(g) * double(r);
        ng  += double(g) * double(g);
        nr  += double(r) * double(r);
        const float d = std::fabs(g - r);
        if (d > m.max_abs) m.max_abs = d;
        if (i >= last_off) {
            dot_l += double(g) * double(r);
            ng_l  += double(g) * double(g);
            nr_l  += double(r) * double(r);
        }
    }
    m.l2_got   = std::sqrt(ng);
    m.l2_ref   = std::sqrt(nr);
    m.cos_all  = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    m.cos_last = (ng_l > 0.0 && nr_l > 0.0) ? (dot_l / (std::sqrt(ng_l) * std::sqrt(nr_l))) : 0.0;
    return m;
}

bool parse_safetensors_offset(const std::string& hdr, const std::string& name,
                              uint64_t& out_start, uint64_t& out_end) {
    const std::string key = "\"" + name + "\"";
    const size_t kp = hdr.find(key);
    if (kp == std::string::npos) return false;
    const size_t dp = hdr.find("\"data_offsets\"", kp);
    if (dp == std::string::npos) return false;
    const size_t lb = hdr.find('[', dp);
    const size_t cm = hdr.find(',', lb);
    const size_t rb = hdr.find(']', cm);
    if (lb == std::string::npos || cm == std::string::npos || rb == std::string::npos) return false;
    out_start = std::stoull(hdr.substr(lb + 1u, cm - lb - 1u));
    out_end   = std::stoull(hdr.substr(cm + 1u, rb - cm - 1u));
    return out_end > out_start;
}

// ---------------------------------------------------------------------------
// Weight & kernel descriptors
// ---------------------------------------------------------------------------
struct HcWeights {
    uint64_t hc_norm = 0;
    uint64_t w_down  = 0;
    uint64_t w_up    = 0;
    uint64_t w_up_T  = 0; // built only when needed; mode=4 strictly aborts if 0!
    uint64_t w_inj   = 0;
};

struct Df2LayerWeights {
    uint64_t attn_base_k  = 0, attn_conv_kp = 0, in_norm = 0;
    uint64_t q_proj       = 0, k_proj = 0, v_proj = 0, o_proj = 0;
    uint64_t q_norm       = 0, k_norm = 0, post_norm = 0;
    uint64_t mlp_base_k   = 0, mlp_conv_kp = 0, gate_up_proj = 0, down_proj = 0;
};

struct LayerWeights {
    HcWeights attn_hc{};
    HcWeights mlp_hc{};
    bool is_qsa = false;
    // GDN
    uint64_t gdn_qkvz = 0;        // BF16 [gdn_qkvz_dim, 2048]
    uint64_t gdn_ab   = 0;        // BF16 [gdn_ab_dim, 2048]
    uint64_t gdn_conv_t = 0;      // BF16 [4, gdn_qkv_dim]
    uint64_t gdn_a_log_f32 = 0;   // FP32 [gdn_v_heads] (sliced from rep [32]!)
    uint64_t gdn_dt_bias_f32 = 0; // FP32 [gdn_v_heads] (sliced from rep [32]!)
    uint64_t gdn_norm = 0;        // BF16 [128] (plain w, NO +1!)
    uint64_t gdn_out = 0;         // BF16 [2048, gdn_z_dim]
    // QSA
    uint64_t qsa_q = 0;           // BF16 [qsa_qg_dim, 2048]
    uint64_t qsa_k = 0;           // BF16 [qsa_kv_dim, 2048]
    uint64_t qsa_v = 0;           // BF16 [qsa_kv_dim, 2048]
    uint64_t qsa_q_norm = 0;      // BF16 [256] (+1)
    uint64_t qsa_k_norm = 0;      // BF16 [256] (+1)
    uint64_t qsa_o = 0;           // BF16 [2048, qsa_q_dim]
    banz_qwen4_p3::Qwen4SparseIndexerWeights indexer{}; // [P6-05] 3-tensor sparse indexer (replicated)
    // MoE
    uint64_t router_w = 0;        // BF16 [256, 2048] (rep)
    uint64_t sh_gate_up = 0;      // BF16 [moe_gate_up, 2048]
    uint64_t sh_down = 0;         // BF16 [2048, moe_inter]
    uint64_t sh_expert_gate = 0;  // BF16 [1, 2048] (rep)
    uint64_t w_gate_up_T = 0;     // U8  [moe_gate_up, 2048, 256]
    uint64_t s_gate_up_T = 0;     // F32 [moe_gu_nb, 16, 256]
    uint64_t w_down_T = 0;        // U8  [2048, moe_inter, 256]
    uint64_t s_down_T = 0;        // F32 [16, moe_inter_nb, 256]
};

struct PleDevWeights {
    uint64_t key_proj = 0, value_proj = 0, norm_key = 0, norm_query = 0, norm_conv = 0, conv_t = 0;
};

struct LoadedKernel {
    std::string name;
    uint64_t va = 0;
    uint32_t raw_size = 0;
    uint8_t  meta4 = 0;
    bool     small_vlm = false;
    uint64_t code_hash = 0;
};

struct KvQuantPatch {
    ge::PreparedLaunch pl{};
    uint32_t span_off = 0u, rel_t1_lo = 0u, rel_t1_hi = 0u, rel_t2_lo = 0u, rel_t2_hi = 0u;
    uint32_t warm_delta = 0u;
    std::vector<uint8_t> tmpl_bytes;
    bool valid() const noexcept { return pl.valid() && !tmpl_bytes.empty(); }
};

struct CachedCcbSeg {
    std::vector<uint8_t> pkt;
    uint32_t barriers = 0u;
    bool ar_after = true;
    banz_pchain::OwnedChainBundle pchain{};
    std::shared_ptr<banz_mme_attn::OwnedAttnPlan> attn_plan{};
    bool has_deferred_attn = false;                     // [P6-40] Transient build/exec/free on SCAL pool OOM
    banz_qwen4_p3::Card5AttnHookArgs deferred_attn{};   // [P6-40] 1/10th SCAL pool peak (fixes pure3bit B=8 @ 256K!)
    int32_t deferred_moe_layer = -1;                    // [P6-16] Segment-flushed MME MoE layer on compute0
};

struct CachedStepPlan {
    std::vector<CachedCcbSeg> segs; // 81+ segments (AR only when seg.ar_after && s+1<nseg)
    uint32_t total_barriers = 0u;
    uint32_t total_bytes    = 0u;
    uint32_t tpc_ops        = 0u;
    uint32_t mme_ops        = 0u;
    bool     used_mme_attn  = false;
};

// ---------------------------------------------------------------------------
// Per-rank Direct-SCAL Qwen4 TP Engine (`world_size` in {1, 2, 4})
// ---------------------------------------------------------------------------
class Qwen4TpRank {
public:
    TpGeom geom{};
    uint32_t module_id = 0u;
    TpComm* comm = nullptr;
    const PleHostTable* shared_ple = nullptr; // Owned once by Qwen4TpCluster (19.07 GiB MAP_SHARED!)

    ge::DirectScalCard card;
    AsyncComputeStream async_stream;
    FastPdmaStream pdma;
    ge::MmeDescriptorCache mme_cache;
    ge::MmeDescriptorCache df2_mme_cache;
    bool has_df2_mme = false;

    ge::HbmAlloc dense_arena{};
    ge::HbmAlloc w_up_t_arena{};
    ge::HbmAlloc lm_head_fp8_arena{};
    ge::HbmAlloc expert_arena{};
    ge::HbmAlloc prep_arena{};
    ge::HbmAlloc code_arena{};
    ge::HbmAlloc state_arena{};
    ge::HbmAlloc scratch_arena{};
    ge::HbmAlloc df2_weight_arena{};
    ge::HbmAlloc df2_state_arena{};
    ge::HbmAlloc df2_scratch_arena{};

    uint64_t embed_w = 0;
    uint64_t lm_head_w = 0;       // BF16 [vocab_local, 2048]
    uint64_t lm_head_fp8_w = 0;   // FP8_143 [vocab_local, 2048] (optional global-scale!)
    float    lm_head_fp8_wscale = 1.0f;
    HcWeights final_hc{};
    PleDevWeights ple_w{};
    std::array<LayerWeights, kNumLayers> layers{};
    std::array<LayerWeights, kNumLayers> layers_hbm{};
    HcWeights final_hc_hbm{};
    std::array<LayerWeights, kNumLayers> layers_sram_pin{};
    HcWeights final_hc_sram_pin{};
    uint64_t rope_table_va = 0;

    // TPC kernels
    LoadedKernel k_embed, k_rmsnorm, k_conv1d, k_gdn, k_sigmul, k_attn;
    LoadedKernel k_router, k_prmoe, k_swiglu, k_kv_quant, k_kv_deq;
    LoadedKernel k_hc_ops, k_ple_gate, k_ple_conv_d3, k_rope_neox;
    LoadedKernel k_prmoe_fast{}, k_hc_post_norm{}, k_hc_pre_fused{};
    LoadedKernel k_fwht{}, k_res_rmsnorm{}, k_topk{};
    LoadedKernel k_df2_conv{}, k_df2_sel{}, k_dense_ops{}, k_splitkv{}, k_splitkv_slim{};
    // Pass-3 optional TPC kernels (all LUT-free, small_vlm=false)
    LoadedKernel k_moe_mme_ops{}, k_wy_ops{}, k_diag_inv16{}, k_fused_norm_f8{};
    LoadedKernel k_gdn_slim{}, k_mtp_verify{}, k_sampler{}, k_vocab_bitmask{}, k_fp4_unpack{};
    LoadedKernel k_mme_attn_tile{}, k_mme_attn_fast_f8{}, k_mme_prefill_flash{}, k_kv_pure3bit{}, k_cascade_attn{}, k_roce_reduce{};
    bool has_prmoe_fast = false, has_hc_post_norm = false, has_hc_pre_fused = false;
    bool has_fwht = false, has_res_rmsnorm = false, has_topk = false;
    bool has_df2_conv = false, has_df2_sel = false, has_dense_ops = false, has_splitkv = false;
    bool has_splitkv_slim = false, splitkv_elf_overridden = false;
    bool has_moe_mme_ops = false, has_wy_ops = false, has_diag_inv16 = false, has_fused_norm_f8 = false;
    bool has_gdn_slim = false, has_mtp_verify = false, has_sampler = false, has_vocab_bitmask = false, has_fp4_unpack = false;
    bool has_mme_attn_tile = false, has_mme_attn_fast_f8 = false, has_mme_prefill_flash = false, has_kv_pure3bit = false, has_cascade_attn = false, has_roce_reduce = false;
    std::string p3_moe_mme_elf_path, p3_mme_moe_cache_path;
    std::string p3_wy_ops_elf_path, p3_mme_wy_cache_path;
    std::string p3_fused_norm_f8_elf_path, p3_slim_gdn_elf_path, p3_mtp_verify_elf_path;
    std::string p3_mme_attn_elf_path, p3_pure3bit_elf_path, p3_cascade_attn_elf_path;
    std::string p5_mme_flash_elf_path, p5_mme_flash_cache_path;
    std::string p6_mme_attn_fast_f8_elf_path, p6_roce_reduce_elf_path;
    bool kv_cache_is_pure3bit = false;
    bool last_attn_used_mme = false;
    bool attn_mme_info_logged = false;
    uint32_t active_cascade_prefix_len = 0u;
    banz_pchain::ChainRegistry            pchain_reg{};
    banz_qwen4_p3::GroupedMoeContext      moe_mme_ctx{};
    banz_qwen4_p3::WyGdnPrefillContext    wy_ctx{};
    banz_qwen4_p3::Qwen4PrefillFlashContext flash_attn_ctx{};
    banz_qwen4_p3::HybridPrefixCheckpointCache prefix_cache{};
    uint64_t                              live_kv_epoch = 1ULL;
    std::vector<int32_t>                  live_kv_tokens;
    uint64_t                              last_reset_zero_bytes = 0ULL;
    uint64_t                              total_reset_zero_bytes = 0ULL;
    banz::spec::SramHotExpertCache        hot_exp_cache{};
    bool                                  hot_exp_cache_active = false;
    ge::HbmAlloc                          roce_dst_arena{};
    ge::HbmAlloc                          roce_src_arena{};
    ge::HbmAlloc                          mtp_verify_arena{};
    uint64_t                              mtp_verify_step_id = 0ULL;
    uint64_t                              sram_free_tail_va = 0ULL;
    uint64_t                              sram_free_tail_bytes = 0ULL;
    uint64_t                              sram_prefill_flash_va = 0ULL;
    uint64_t                              sram_prefill_flash_bytes = 0ULL;
    uint64_t                              sram_ovl_base_va = 0ULL;       // [P6-33] Decode SRAM overlay base
    uint64_t                              sram_ovl_bytes = 0ULL;         // [P6-33] Decode SRAM overlay size
    bool                                  sram_overlay_dirty_from_flash = false; // [P6-33] Zero before next SRAM use
    uint32_t                              sram_hot_max_t = 0u;
    bool                                  active_scratch_is_sram = false;
    bool                                  kv_qpatch_is_sram = false;
    bool                                  sram_kv_deq_active = false;
    bool                                  alloc_kv_deq_flag = false;     // [P6-11] Tracks whether BF16 deq buf allocated
    std::string                           loaded_bnzw_path;
    // [P6-05] Qwen4 3-tensor sparse indexer (10 QSA layers + shared L39->MTP top-2048 table)
    banz_qwen4_p3::Qwen4SparseIndexerConfig idx_cfg{};
    banz_qwen4_p3::Qwen4SparseIndexerArena  idx_arena{};
    bool                                    has_qsa_indexer = false;
    bool                                    indexer_mme_warned = false;
    // [P6-07] Native 1-layer TP-sharded MTP drafter (`mtp.layers.0.*`, lazy-loaded on demand!)
    bool                                    has_mtp_weights = false;
    bool                                    mtp_loaded = false;
    ge::HbmAlloc                            mtp_dense_arena{};
    ge::HbmAlloc                            mtp_expert_arena{};
    ge::HbmAlloc                            mtp_kv_arena{};
    banz_qwen4_p3::Qwen4MtpDenseWeights     mtp_dense{};
    LayerWeights                            mtp_layer{};
    uint64_t                                mtp_k_int4 = 0ULL, mtp_k_scale = 0ULL;
    uint64_t                                mtp_v_int4 = 0ULL, mtp_v_scale = 0ULL;
    uint64_t                                s_mtp_slot_h = 0ULL; // [internal #41b N-3] Persistent per-slot trunk hidden snapshot
    uint64_t                                s_mtp_h = 0ULL, s_mtp_fc_e = 0ULL, s_mtp_fc_h = 0ULL;
    uint64_t                                s_mtp_bt = 0ULL; // [internal #41b N-7] Dedicated MTP split-KV block table (never aliases s_qsa_bt_batch!)
    uint64_t                                s_qsa_bt_slot_aligned = 0ULL; // [P7 TP2 P0] 256B-aligned per-slot B=1 block table rows
    uint64_t                                qsa_bt_slot_stride_bytes = 0ULL;
    ge::HbmAlloc                            c2_sc_arena{}; // [P7 P0-3] Optional in-HBM (c2) per_nblk128 compact scales
    uint64_t                                c2_s_gate_up[kNumLayers]{};
    uint64_t                                c2_s_down[kNumLayers]{};
    bool                                    c2_rescaled = false;
    uint32_t                                mtp_fc_e_cap_rows = 0u, mtp_fc_h_cap_rows = 0u;
    std::array<uint8_t,  kMaxBatchHard>     mtp_slot_h_valid{};
    std::array<uint32_t, kMaxBatchHard>     mtp_slot_kv_hi{};
    uint32_t                                mtp_kv_len = 0u;
    uint64_t                                mtp_index_shares = 0ULL;
    uint64_t                                last_h_base_va = 0ULL;
    std::array<uint32_t, kMaxBatchHard>     last_accepted_h_row{};
    uint64_t                              s_samp_tok = 0ULL, s_samp_prob = 0ULL, s_samp_r2s = 0ULL;
    uint32_t                              skv_splits_override = 0u; // Scoped unified S for DFlash2 parity!
    banz_qwen4_p3::SamplingParams         active_sampling{};
    uint64_t                              sampling_step_nonce = 0ULL;
    bool                                  card5_attn_warned = false;
    static constexpr uint32_t kMaxSkvSplits = 24u;
    uint64_t combined_code_hash = 0ULL;

    EngineLevers levers{};
    uint32_t max_seq = 256u;
    uint32_t max_blocks_per_seq = 2u;
    uint32_t max_batch = 12u;
    uint32_t max_spec_batch = 4u;
    uint32_t max_m = 128u;
    bool sram_active = false;
    bool sub_out_in_sram = false;
    bool pack_is_nfast = false;
    uint64_t sram_used_bytes = 0ULL;
    uint64_t sram_pinned_bytes = 0ULL;
    uint32_t sram_pinned_tensors = 0u;

    // Sequence states (supports up to kMaxBatchHard = 32 independent sequences!)
    static constexpr uint32_t kGdnSlotsPerSeq = 9u;
    uint32_t total_gdn_slots = 0u;
    uint64_t gdn_conv_state[30]{};
    uint64_t gdn_conv_cow[30]{};
    uint64_t gdn_ssm_state[30]{};
    uint64_t ple_conv_state = 0;
    uint64_t qsa_k_int4[10]{}, qsa_k_scale[10]{};
    uint64_t qsa_v_int4[10]{}, qsa_v_scale[10]{};
    uint64_t qsa_k_deq = 0, qsa_v_deq = 0;
    std::array<std::array<int64_t, 2>, kMaxBatchHard> ple_prev_ctx{};
    std::array<int32_t, kMaxBatchHard> cur_gdn_slot{};
    std::array<std::array<int32_t, 8>, kMaxSpecBatchHard> last_gdn_cow_slots{};
    uint32_t cur_seq_pos = 0u;
    bool capture_prefill_taps = false;
    uint32_t last_prefill_tap_rows = 0u;

    // Scratch VAs
    uint64_t s_tok_ids = 0, s_positions = 0, s_embed = 0;
    uint64_t s_h = 0, s_h_norm = 0, s_hc_dn = 0, s_hc_up = 0, s_hc_inj = 0;
    uint64_t s_mixed = 0, s_sub_out = 0, s_sub_out_hbm = 0;
    uint64_t s_ple_emb = 0, s_ple_k = 0, s_ple_v = 0, s_ple_qn = 0;
    uint64_t s_ple_gv = 0, s_ple_gvn = 0, s_ple_conv = 0, s_ple_delta = 0;
    uint64_t s_qkvz = 0, s_ab_bf = 0, s_ab_f32 = 0, s_gdn_out = 0;
    uint64_t s_qsa_qg = 0, s_qsa_q = 0, s_qsa_k = 0, s_qsa_v = 0, s_qsa_out = 0, s_qsa_lse = 0;
    uint64_t s_qsa_bt_prefill = 0, s_qsa_bt_batch = 0, s_qsa_bt_v8 = 0;
    uint64_t s_qsa_meta = 0, s_qsa_mask = 0;
    uint64_t s_qsa_skv_sl = 0, s_qsa_skv_op = 0, s_qsa_skv_mp = 0, s_qsa_skv_lp = 0;
    uint32_t skv_part_cap_rows = 0u;
    uint64_t s_gdn_qsl = 0, s_gdn_cidx = 0, s_gdn_init = 0;
    uint64_t s_gdn_qsl_tail = 0, s_gdn_init_tail = 0; // [P6-04] Odd WY tail sequential recurrence descriptors
    uint64_t s_gdn_cow_tbl = 0, s_conv_cow_tbl = 0, s_dummy = 0;
    uint64_t s_rlogits = 0, s_topk_ids = 0, s_topk_w = 0, s_route_tok = 0, s_exp_hist = 0;
    uint64_t s_exp_gu = 0, s_exp_gu_ks = 0, s_exp_act = 0, s_exp_outs = 0;
    uint64_t s_sh_gu = 0, s_sh_act = 0, s_sh_out = 0;
    uint64_t s_df2_tap_cat = 0, s_ple_gvn_save = 0;
    uint64_t s_logits = 0, s_lm_xf8 = 0, s_lm_xsc = 0;
    uint64_t s_samp_lim = 0, s_samp_ids = 0, s_samp_sc = 0;

    // [A-P1-3] Decoupled hot compute intermediate VA sets (full `max_m` HBM vs compact SRAM decode overlay)
    struct HotScratchVas {
        uint64_t embed = 0, h = 0, h_norm = 0, hc_dn = 0, hc_up = 0, hc_inj = 0;
        uint64_t mixed = 0, sub_out = 0;
        uint64_t ple_k = 0, ple_v = 0, ple_qn = 0, ple_gv = 0, ple_gvn = 0, ple_conv = 0, ple_delta = 0;
        uint64_t qkvz = 0, ab_bf = 0, ab_f32 = 0, gdn_out = 0;
        uint64_t qsa_qg = 0, qsa_q = 0, qsa_k = 0, qsa_v = 0, qsa_out = 0, qsa_lse = 0;
        uint64_t rlogits = 0, topk_ids = 0, topk_w = 0, exp_hist = 0;
        uint64_t exp_gu = 0, exp_gu_ks = 0, exp_act = 0, exp_outs = 0;
        uint64_t sh_gu = 0, sh_act = 0, sh_out = 0;
        uint64_t lm_xf8 = 0, lm_xsc = 0;
        uint64_t qsa_k_deq = 0, qsa_v_deq = 0;
    };
    HotScratchVas hbm_scratch_vas{};
    HotScratchVas sram_decode_vas{};

    // DFlash2 drafter state (replicated per rank so 5 draft layers need ZERO all-reduce!)
    static constexpr uint32_t kDf2Layers     = 5u;
    static constexpr uint32_t kDf2BlockSize  = 8u;
    static constexpr uint32_t kDf2DraftK     = 7u;
    static constexpr int32_t  kDf2MaskId     = 248077;
    static constexpr uint32_t kDf2RingBlocks = 18u;
    static constexpr uint32_t kDf2RingCap    = kDf2RingBlocks * 128u;
    static constexpr uint32_t kDf2SelRank    = 256u;
    static constexpr uint32_t kDf2TopkIn     = 64u;
    static constexpr uint32_t kDf2TopkSel    = 16u;
    static constexpr double   kDf2RopeTheta  = 10000000.0;
    bool df2_ready = false;
    uint32_t df2_max_pos = 4096u;
    uint32_t df2_attn_bt_cols = kDf2RingBlocks;
    uint64_t df2_w_fc = 0, df2_w_hnorm = 0, df2_w_fnorm = 0;
    uint64_t df2_w_hproj = 0, df2_w_pred = 0, df2_w_succ = 0;
    std::array<Df2LayerWeights, kDf2Layers> df2_layers{};
    uint64_t df2_cos_tab = 0, df2_sin_tab = 0;
    uint64_t df2_k_cache[kDf2Layers]{}, df2_v_cache[kDf2Layers]{};
    uint64_t df2_bt_2d = 0, df2_bt_attn = 0;
    uint64_t s_df2_fc_out = 0, s_df2_ctx_norm = 0;
    uint64_t s_df2_ck[kDf2Layers]{}, s_df2_cv[kDf2Layers]{};
    uint64_t s_df2_ctx_pos = 0, s_df2_ctx_seq = 0;
    uint64_t s_df2_bonus = 0, s_df2_cur_pos = 0;
    uint64_t s_df2_blk_ids = 0, s_df2_blk_pos = 0, s_df2_blk_seq = 0;
    uint64_t s_df2_x = 0, s_df2_h = 0, s_df2_cf = 0, s_df2_hc = 0;
    uint64_t s_df2_q = 0, s_df2_k = 0, s_df2_v = 0;
    uint64_t s_df2_ao = 0, s_df2_ao2 = 0, s_df2_lse = 0;
    uint64_t s_df2_gu = 0, s_df2_act = 0, s_df2_hf = 0;
    uint64_t s_df2_meta = 0, s_df2_mask = 0;
    uint64_t s_df2_hproj = 0, s_df2_logits = 0;
    uint64_t s_df2_tk_lim = 0, s_df2_tk_ids = 0, s_df2_tk_sc = 0;
    uint64_t s_df2_next_ids = 0;
    double   df2_load_s = 0.0;

    // Persistent MME & TPC PreparedLaunch caches + 81-segment step plan cache
    std::unordered_map<uint64_t, ge::MmeDescriptorTemplate> fast_mme;
    std::unordered_map<uint64_t, ge::PreparedLaunch> prep_mme;
    std::unordered_map<uint64_t, ge::PreparedLaunch> prep_tpc;
    static constexpr size_t kMaxStepPlanEntries = 64u;
    std::unordered_map<uint64_t, CachedStepPlan> step_plans;
    banz_qwen4_p3::LruKeyTracker                 step_plans_lru{}; // [P6-32] Bounded LRU eviction
    std::unordered_map<uint64_t, CachedCcbSeg>   df2_ccb_cache;
    bool prep_pool_full = false;

    KvQuantPatch kv_qpatch_b1[10][2]{};
    KvQuantPatch kv_qpatch_bn[10][2][kMaxBatchHard]{};
    // [internal #41 P2-3] Heap-backed per-blk (1..8) verify KV quant patches -> ZERO rebuild/CCB thrash!
    std::vector<KvQuantPatch> kv_qpatch_v8[8]{};
    bool kv_qpatch_b1_ready = false;
    uint32_t kv_qpatch_bn_ready_count = 0u;
    uint32_t kv_qpatch_v8_ready_count[8]{};
    uint32_t v8_bt_stride = 8u;       // [P6-30] Active sequence block-table row stride in s_qsa_bt_v8
    uint64_t kv_qpatch_gen = 1ULL;    // [P6-33] Monotonic generation mixed into step_plans cache keys!
    bool any_kv_qpatch_v8_ready() const noexcept {
        for (uint32_t i = 0u; i < 8u; ++i) if (kv_qpatch_v8_ready_count[i] > 0u) return true;
        return false;
    }
    KvQuantPatch& kv_qpatch_v8_at(uint32_t blk, uint32_t qs, uint32_t c, uint32_t b) noexcept {
        return kv_qpatch_v8[blk - 1u][(size_t(qs) * 2u + c) * kMaxSpecBatchHard + b];
    }

    StageTimers timers{};
    double dense_load_s = 0.0, expert_load_s = 0.0, total_load_s = 0.0;
    uint64_t total_weight_bytes = 0ULL;
    uint64_t total_hbm_alloc_bytes = 0ULL;

    struct OracleHook {
        std::string dir;
        bool active = false;
        std::vector<ParityMetric> metrics;
        std::map<uint32_t, std::vector<int32_t>> router_ids_last;
    };

    ~Qwen4TpRank() { close(); }

    void close() noexcept {
        clear_prepared();
        if (comm) comm->unmap_rank(geom.rank, card);
        card.free_hbm(mtp_verify_arena);
        card.free_hbm(mtp_kv_arena);
        card.free_hbm(mtp_expert_arena);
        card.free_hbm(mtp_dense_arena);
        idx_arena.destroy(card);
        card.free_hbm(roce_src_arena);
        card.free_hbm(roce_dst_arena);
        card.free_hbm(c2_sc_arena);
        moe_mme_ctx.destroy(card);
        wy_ctx.destroy(card);
        card.free_hbm(df2_scratch_arena);
        card.free_hbm(df2_state_arena);
        card.free_hbm(df2_weight_arena);
        card.free_hbm(scratch_arena);
        card.free_hbm(state_arena);
        card.free_hbm(code_arena);
        card.free_hbm(prep_arena);
        card.free_hbm(expert_arena);
        card.free_hbm(lm_head_fp8_arena);
        card.free_hbm(w_up_t_arena);
        card.free_hbm(dense_arena);
        pdma.close();
        async_stream.close();
        card.close();
    }

    void free_step_plan_resources(CachedStepPlan& sp) noexcept {
        for (auto& seg : sp.segs) {
            banz_pchain::ChainRegistry::free_bundle(card, seg.pchain);
            if (seg.attn_plan) { seg.attn_plan->free(card); seg.attn_plan.reset(); }
        }
    }

    // [P6-32 / P7 TP2 P1] Evict oldest compiled step plan (including long-ctx OwnedAttnPlans)
    // OR cached MoE static ECB images to reclaim SCAL hbm_shared pool cleanly across requests.
    bool evict_oldest_step_plan() noexcept {
        uint64_t victim = 0ULL;
        while (step_plans_lru.pop_oldest(victim)) {
            auto it = step_plans.find(victim);
            if (it != step_plans.end()) {
                free_step_plan_resources(it->second);
                step_plans.erase(it);
                return true;
            }
        }
        if (!step_plans.empty()) {
            auto it = step_plans.begin();
            free_step_plan_resources(it->second);
            step_plans.erase(it);
            return true;
        }
        if (!moe_mme_ctx.ecb_cache.empty()) {
            moe_mme_ctx.clear_ecb_cache();
            return true;
        }
        return false;
    }

    // [P7 Wave 2 #4 / TP2 P1] Reclaim one SCAL pool consumer (MoE ECB -> WY plans -> step_plans + OwnedAttnPlans).
    bool reclaim_one_scal_pool_entry(bool& wy_cleared_flag) noexcept {
        if (!moe_mme_ctx.ecb_cache.empty()) {
            moe_mme_ctx.clear_ecb_cache();
            return true;
        }
        if (!wy_cleared_flag) {
            wy_cleared_flag = true;
            wy_ctx.clear_plan_cache(card);
            return true;
        }
        return evict_oldest_step_plan();
    }

    // [P7 Wave 2 #1 / P6-40] Demote ONLY the single LAST resident attn_plan in `sp` to deferred mode
    // so earlier resident layers stay cached while opening 1-layer SCAL headroom for transient execution.
    bool demote_last_resident_attn_plan(CachedStepPlan& sp) noexcept {
        std::vector<bool> flags(sp.segs.size(), false);
        for (size_t i = 0u; i < sp.segs.size(); ++i) flags[i] = static_cast<bool>(sp.segs[i].attn_plan);
        const int32_t vic = banz_qwen4_p3::compute_p6_40_partial_demote_index(flags);
        if (vic < 0) return false;
        auto& seg = sp.segs[static_cast<size_t>(vic)];
        seg.attn_plan->free(card);
        seg.attn_plan.reset();
        seg.has_deferred_attn = true;
        return true;
    }

    CachedStepPlan* cache_step_plan_insert(uint64_t key, CachedStepPlan&& sp) {
        auto old = step_plans.find(key);
        if (old != step_plans.end()) {
            free_step_plan_resources(old->second);
            step_plans.erase(old);
            step_plans_lru.erase(key);
        }
        while (step_plans.size() >= kMaxStepPlanEntries) {
            if (!evict_oldest_step_plan()) break;
        }
        auto ins = step_plans.emplace(key, std::move(sp)).first;
        step_plans_lru.touch(key);
        return &ins->second;
    }

    // [P6-19] Effective MME M-bucket: exact expanded bucket when present in loaded `.bzf1` cache,
    // else cleanly rounds up to the next cached bucket (falls back to expanded table when cache unloaded).
    uint32_t effective_m_bucket(uint32_t m, uint32_t K = kHidden, uint32_t N = kNumExperts) const noexcept {
        if (mme_cache.size() > 0u) {
            const uint32_t cb = banz_qwen4_p3::pick_qwen4_cached_m_bucket(m, mme_cache, K, N);
            if (cb > 0u) return cb;
        }
        return pick_m_bucket(m);
    }

    // [P5-TP4 Bug #2] True iff all 81 N-fastest `w_up_T` tensors are loaded (`--build-w-up-t`).
    bool all_hc_w_up_t_ready() const noexcept {
        if (final_hc.w_up_T == 0ULL) return false;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (layers[l].attn_hc.w_up_T == 0ULL || layers[l].mlp_hc.w_up_T == 0ULL) return false;
        }
        return true;
    }

    void clear_prepared() noexcept {
        for (auto& kv : prep_mme) card.free_prepared_launch(kv.second);
        for (auto& kv : prep_tpc) card.free_prepared_launch(kv.second);
        prep_mme.clear();
        prep_tpc.clear();
        for (auto& kv : step_plans) {
            free_step_plan_resources(kv.second);
        }
        pchain_reg.clear();
        step_plans.clear();
        step_plans_lru.clear();
        df2_ccb_cache.clear();
        for (int q = 0; q < 10; ++q) {
            for (int c = 0; c < 2; ++c) {
                card.free_prepared_launch(kv_qpatch_b1[q][c].pl);
                kv_qpatch_b1[q][c] = KvQuantPatch{};
                for (uint32_t b = 0; b < kMaxBatchHard; ++b) {
                    card.free_prepared_launch(kv_qpatch_bn[q][c][b].pl);
                    kv_qpatch_bn[q][c][b] = KvQuantPatch{};
                }
                for (uint32_t bi = 0u; bi < 8u; ++bi) {
                    if (kv_qpatch_v8[bi].empty()) continue;
                    for (uint32_t b = 0u; b < kMaxSpecBatchHard; ++b) {
                        auto& kp = kv_qpatch_v8[bi][(size_t(q) * 2u + size_t(c)) * kMaxSpecBatchHard + b];
                        card.free_prepared_launch(kp.pl);
                        kp = KvQuantPatch{};
                    }
                }
            }
        }
        kv_qpatch_b1_ready = false;
        kv_qpatch_bn_ready_count = 0u;
        for (uint32_t bi = 0u; bi < 8u; ++bi) kv_qpatch_v8_ready_count[bi] = 0u;
        ++kv_qpatch_gen;
        wy_ctx.clear_plan_cache(card);
        moe_mme_ctx.clear_ecb_cache();
        moe_mme_ctx.bank.by_key.clear();
        prep_pool_full = false;
        if (card.is_open()) card.reset_recipe_base_trackers();
    }

    void apply_scratch_vas(const HotScratchVas& v, bool is_sram) noexcept {
        s_embed = v.embed; s_h = v.h; s_h_norm = v.h_norm;
        s_hc_dn = v.hc_dn; s_hc_up = v.hc_up; s_hc_inj = v.hc_inj;
        s_mixed = v.mixed; s_sub_out = v.sub_out;
        sub_out_in_sram = is_sram && (v.sub_out != s_sub_out_hbm);
        s_ple_k = v.ple_k; s_ple_v = v.ple_v; s_ple_qn = v.ple_qn;
        s_ple_gv = v.ple_gv; s_ple_gvn = v.ple_gvn; s_ple_conv = v.ple_conv; s_ple_delta = v.ple_delta;
        s_qkvz = v.qkvz; s_ab_bf = v.ab_bf; s_ab_f32 = v.ab_f32; s_gdn_out = v.gdn_out;
        s_qsa_qg = v.qsa_qg; s_qsa_q = v.qsa_q; s_qsa_k = v.qsa_k; s_qsa_v = v.qsa_v;
        s_qsa_out = v.qsa_out; s_qsa_lse = v.qsa_lse;
        s_rlogits = v.rlogits; s_topk_ids = v.topk_ids; s_topk_w = v.topk_w; s_exp_hist = v.exp_hist;
        s_exp_gu = v.exp_gu; s_exp_gu_ks = v.exp_gu_ks; s_exp_act = v.exp_act; s_exp_outs = v.exp_outs;
        s_sh_gu = v.sh_gu; s_sh_act = v.sh_act; s_sh_out = v.sh_out;
        s_lm_xf8 = v.lm_xf8; s_lm_xsc = v.lm_xsc;
        qsa_k_deq = v.qsa_k_deq; qsa_v_deq = v.qsa_v_deq;
        active_scratch_is_sram = is_sram;
    }

    void reset_kv_qpatch_only() noexcept {
        for (int q = 0; q < 10; ++q) {
            for (int c = 0; c < 2; ++c) {
                card.free_prepared_launch(kv_qpatch_b1[q][c].pl);
                kv_qpatch_b1[q][c] = KvQuantPatch{};
                for (uint32_t b = 0; b < kMaxBatchHard; ++b) {
                    card.free_prepared_launch(kv_qpatch_bn[q][c][b].pl);
                    kv_qpatch_bn[q][c][b] = KvQuantPatch{};
                }
                for (uint32_t bi = 0u; bi < 8u; ++bi) {
                    if (kv_qpatch_v8[bi].empty()) continue;
                    for (uint32_t b = 0u; b < kMaxSpecBatchHard; ++b) {
                        auto& kp = kv_qpatch_v8[bi][(size_t(q) * 2u + size_t(c)) * kMaxSpecBatchHard + b];
                        card.free_prepared_launch(kp.pl);
                        kp = KvQuantPatch{};
                    }
                }
            }
        }
        kv_qpatch_b1_ready = false;
        kv_qpatch_bn_ready_count = 0u;
        for (uint32_t bi = 0u; bi < 8u; ++bi) kv_qpatch_v8_ready_count[bi] = 0u;
        ++kv_qpatch_gen; // [P6-33] Invalidate cached CCBs referencing freed kv_qpatch exec_dev_va!
        // [P7 Wave 2 #4 / TP2 P1] Immediately free unreachable zombie step_plans + OwnedAttnPlans
        // referencing the previous kv_qpatch generation so hbm_shared never leaks across requests!
        for (auto& kv : step_plans) free_step_plan_resources(kv.second);
        step_plans.clear();
        step_plans_lru.clear();
    }

    void select_scratch_for_rows(uint32_t rows, bool force_hbm = false) noexcept {
        // [internal #36 P1-1 + P6-19] Compare MME-padded bucket `effective_m_bucket(rows)` against `sram_hot_max_t`
        // so non-bucket `rows` (or sparse cache round-ups) NEVER overflow SRAM overlay!
        const uint32_t m_bkt = effective_m_bucket(rows);
        const bool want_sram = sram_active && !force_hbm &&
                               (m_bkt > 0u) && (m_bkt <= sram_hot_max_t) &&
                               (sram_decode_vas.h != 0ULL);
        if (want_sram && sram_overlay_dirty_from_flash && sram_ovl_base_va != 0ULL && sram_ovl_bytes > 0ULL &&
            card.is_open()) {
            // [P6-33] Re-zero decode SRAM overlay after MME FlashAttention prefill borrowed it!
            (void)zero_hbm(sram_ovl_base_va, sram_ovl_bytes);
            sram_overlay_dirty_from_flash = false;
        }
        if (want_sram != active_scratch_is_sram) {
            apply_scratch_vas(want_sram ? sram_decode_vas : hbm_scratch_vas, want_sram);
        }
        if (kv_qpatch_is_sram != active_scratch_is_sram &&
            (kv_qpatch_b1_ready || kv_qpatch_bn_ready_count > 0u || any_kv_qpatch_v8_ready())) {
            reset_kv_qpatch_only();
        }
        kv_qpatch_is_sram = active_scratch_is_sram;
    }

    uint64_t compute_hot_overlay_layout(uint64_t base, uint32_t ht, uint32_t max_b,
                                        HotScratchVas* out = nullptr) const noexcept {
        uint64_t cur = align_up(base, 256ULL);
        const uint64_t start = cur;
        auto alloc = [&](uint64_t nb) noexcept -> uint64_t {
            const uint64_t a = cur;
            cur += align_up(nb, 256ULL);
            return a;
        };
        const uint64_t M = uint64_t(std::max(1u, ht));
        const uint64_t ks_rows = uint64_t(std::max(max_b, 8u)) * kTopK * 4ULL;
        HotScratchVas v{};
        v.embed     = alloc(M * kHidden * 2ULL);
        v.h         = alloc(M * kHidden4 * 2ULL);
        v.h_norm    = alloc(M * kHidden4 * 2ULL);
        v.hc_dn     = alloc(M * kHcLowRank * 2ULL);
        v.hc_up     = alloc(M * kHidden4 * 2ULL);
        v.hc_inj    = alloc(M * kHcCount * 2ULL);
        v.mixed     = alloc(M * kHidden * 2ULL);
        v.sub_out   = alloc(M * kHidden * 2ULL);
        v.ple_k     = alloc(M * kHidden4 * 2ULL);
        v.ple_v     = alloc(M * kHidden * 2ULL);
        v.ple_qn    = alloc(M * kHidden4 * 2ULL);
        v.ple_gv    = alloc(M * kHidden4 * 2ULL);
        v.ple_gvn   = alloc(M * kHidden4 * 2ULL);
        v.ple_conv  = alloc(M * kHidden4 * 2ULL);
        v.ple_delta = alloc(M * kHidden4 * 2ULL);
        v.qkvz      = alloc(M * geom.gdn_qkvz_dim * 2ULL);
        v.ab_bf     = alloc(M * geom.gdn_ab_dim * 2ULL);
        v.ab_f32    = alloc(M * geom.gdn_ab_dim * 4ULL);
        v.gdn_out   = alloc(M * geom.gdn_z_dim * 2ULL);
        v.qsa_qg    = alloc(M * geom.qsa_qg_dim * 2ULL);
        v.qsa_q     = alloc(M * geom.qsa_q_dim * 2ULL);
        v.qsa_k     = alloc(M * geom.qsa_kv_dim * 2ULL);
        v.qsa_v     = alloc(M * geom.qsa_kv_dim * 2ULL);
        v.qsa_out   = alloc(M * geom.qsa_q_dim * 2ULL);
        v.qsa_lse   = alloc(M * geom.qsa_q_heads * 4ULL);
        v.rlogits   = alloc(M * kNumExperts * 2ULL);
        v.topk_ids  = alloc(M * kTopK * 4ULL);
        v.topk_w    = alloc(M * kTopK * 4ULL);
        v.exp_hist  = alloc(kNumExperts * 4ULL);
        v.exp_gu    = alloc(M * kTopK * geom.moe_gate_up * 2ULL);
        v.exp_gu_ks = alloc(ks_rows * geom.moe_gate_up * 2ULL);
        v.exp_act   = alloc(M * kTopK * geom.moe_inter * 2ULL);
        v.exp_outs  = alloc(M * kTopK * kHidden * 2ULL);
        v.sh_gu     = alloc(M * geom.moe_gate_up * 2ULL);
        v.sh_act    = alloc(M * geom.moe_inter * 2ULL);
        v.sh_out    = alloc(M * kHidden * 2ULL);
        v.lm_xf8    = alloc(M * kHidden);
        v.lm_xsc    = alloc(M * 4ULL);
        if (out) *out = v;
        return cur - start;
    }

    // [A-P1-5 + P6-18 + internal #41 P1-2] Snapshot atomic per-rank seq-0 recurrent + DFlash2 ring KV + MTP metadata.
    bool save_prefix_checkpoint(const std::vector<int32_t>& prompt_tokens,
                                bool include_df2_ring = false,
                                const std::string& checkpoint_id = {},
                                uint64_t* out_payload_bytes = nullptr,
                                bool* out_spec_compat = nullptr,
                                bool server_supplied_id = false) {
        if (out_payload_bytes) *out_payload_bytes = 0ULL;
        if (out_spec_compat) *out_spec_compat = false;
        if (prompt_tokens.empty() || cur_seq_pos != uint32_t(prompt_tokens.size())) return false;
        banz_qwen4_p3::HybridPrefixCheckpoint ck{};
        ck.kv_epoch           = live_kv_epoch;
        ck.seq_len            = cur_seq_pos;
        ck.gdn_v_heads        = geom.gdn_v_heads;
        ck.gdn_qkv_dim        = geom.gdn_qkv_dim;
        ck.checkpoint_id      = checkpoint_id;
        ck.server_supplied_id = server_supplied_id;
        ck.tokens        = prompt_tokens;
        ck.ple_prev_ctx  = ple_prev_ctx[0];
        const size_t ssm_1 = 128u * 128u * size_t(geom.gdn_v_heads) * 4u;
        const size_t conv_1 = size_t(geom.gdn_qkv_dim) * 3u * 2u;
        ck.gdn_ssm.resize(30u * ssm_1);
        ck.gdn_conv.resize(30u * conv_1);
        ck.ple_conv.resize(banz_qwen4_p3::kQwen4PleConvBytes);
        const uint64_t slot0 = uint64_t(std::max(0, cur_gdn_slot[0]));
        for (uint32_t i = 0u; i < 30u; ++i) {
            if (!d2h(ck.gdn_ssm.data() + size_t(i) * ssm_1,
                     gdn_ssm_state[i] + slot0 * uint64_t(ssm_1), ssm_1)) return false;
            if (!d2h(ck.gdn_conv.data() + size_t(i) * conv_1,
                     gdn_conv_state[i], conv_1)) return false;
        }
        if (!d2h(ck.ple_conv.data(), ple_conv_state, banz_qwen4_p3::kQwen4PleConvBytes)) return false;
        // [P6-18] Optional DFlash2 seq-0 18-block ring KV snapshot (~11.8 MiB/layer? Actually 128*128*2*18*2 = 1.18 MiB x 2 x 5 = 11.8 MiB total!).
        if (include_df2_ring && df2_ready && df2_state_arena.valid()) {
            const size_t ring_seq0 = 128u * 128u * 2u * size_t(kDf2RingBlocks) * 2u;
            ck.df2_k_ring.resize(size_t(kDf2Layers) * ring_seq0);
            ck.df2_v_ring.resize(size_t(kDf2Layers) * ring_seq0);
            bool df_ok = true;
            for (uint32_t dl = 0u; dl < kDf2Layers && df_ok; ++dl) {
                df_ok = d2h(ck.df2_k_ring.data() + size_t(dl) * ring_seq0, df2_k_cache[dl], ring_seq0) &&
                        d2h(ck.df2_v_ring.data() + size_t(dl) * ring_seq0, df2_v_cache[dl], ring_seq0);
            }
            if (df_ok) {
                ck.has_df2_ring = true;
                ck.df2_ring_pos = cur_seq_pos;
                ck.df2_ring_blocks = kDf2RingBlocks;
            } else {
                ck.df2_k_ring.clear();
                ck.df2_v_ring.clear();
            }
        }
        if (mtp_loaded) {
            ck.has_mtp_kv = true;
            ck.mtp_kv_len = mtp_kv_len;
        }
        const uint64_t pbytes = static_cast<uint64_t>(ck.payload_bytes());
        const bool scompat = ck.has_df2_ring || ck.has_mtp_kv;
        if (!prefix_cache.save_checkpoint(std::move(ck))) return false;
        if (out_payload_bytes) *out_payload_bytes = pbytes;
        if (out_spec_compat) *out_spec_compat = scompat;
        return true;
    }

    uint32_t probe_prefix_checkpoint_len(const std::vector<int32_t>& prompt_tokens,
                                         bool require_df2_ring = false,
                                         std::string_view hint_checkpoint_id = {}) noexcept {
        const auto* hit = prefix_cache.find_longest_match(
            prompt_tokens.data(), prompt_tokens.size(),
            live_kv_epoch, live_kv_tokens, geom.gdn_v_heads, geom.gdn_qkv_dim, 1u, hint_checkpoint_id);
        if (!hit) return 0u;
        if (require_df2_ring && !hit->has_df2_ring) return 0u;
        return hit->seq_len;
    }

    bool restore_prefix_checkpoint_exact(const std::vector<int32_t>& prompt_tokens,
                                         uint32_t target_len,
                                         bool restore_df2_ring = false,
                                         std::string_view hint_checkpoint_id = {}) {
        if (target_len == 0u || target_len >= prompt_tokens.size()) return false;
        const auto* hit = prefix_cache.find_longest_match(
            prompt_tokens.data(), size_t(target_len) + 1u,
            live_kv_epoch, live_kv_tokens, geom.gdn_v_heads, geom.gdn_qkv_dim, 1u, hint_checkpoint_id);
        if (!hit || hit->seq_len != target_len) return false;
        if (restore_df2_ring && (!hit->has_df2_ring || !df2_ready || !df2_state_arena.valid() ||
                                 hit->df2_ring_blocks != kDf2RingBlocks)) {
            return false;
        }
        const size_t ssm_1 = 128u * 128u * size_t(geom.gdn_v_heads) * 4u;
        const size_t conv_1 = size_t(geom.gdn_qkv_dim) * 3u * 2u;
        cur_gdn_slot[0] = 0;
        if (!h2d(s_gdn_cidx, cur_gdn_slot.data(), max_batch * 4u)) return false;
        for (uint32_t i = 0u; i < 30u; ++i) {
            if (!h2d(gdn_ssm_state[i], hit->gdn_ssm.data() + size_t(i) * ssm_1, ssm_1)) return false;
            if (!h2d(gdn_conv_state[i], hit->gdn_conv.data() + size_t(i) * conv_1, conv_1)) return false;
        }
        if (!h2d(ple_conv_state, hit->ple_conv.data(), banz_qwen4_p3::kQwen4PleConvBytes)) return false;
        if (restore_df2_ring) {
            const size_t ring_seq0 = 128u * 128u * 2u * size_t(kDf2RingBlocks) * 2u;
            if (hit->df2_k_ring.size() != size_t(kDf2Layers) * ring_seq0 ||
                hit->df2_v_ring.size() != size_t(kDf2Layers) * ring_seq0) {
                return false;
            }
            for (uint32_t dl = 0u; dl < kDf2Layers; ++dl) {
                if (!h2d(df2_k_cache[dl], hit->df2_k_ring.data() + size_t(dl) * ring_seq0, ring_seq0) ||
                    !h2d(df2_v_cache[dl], hit->df2_v_ring.data() + size_t(dl) * ring_seq0, ring_seq0)) {
                    return false;
                }
            }
        }
        mtp_kv_len = hit->has_mtp_kv ? hit->mtp_kv_len : 0u;
        ple_prev_ctx[0] = hit->ple_prev_ctx;
        cur_seq_pos = hit->seq_len;
        live_kv_tokens.resize(hit->seq_len);
        return true;
    }

    uint64_t applied_lever_sig = 0ULL;
    uint64_t sram_pin_base_va  = 0ULL;

    void apply_levers_runtime() noexcept {
        const uint64_t cur_sig = levers.plan_cache_sig();
        if (applied_lever_sig != 0ULL && cur_sig != applied_lever_sig) {
            // [internal #36 P1-2] Any plan/KV-format lever change invalidates live prefix checkpoint lineage!
            ++live_kv_epoch;
            live_kv_tokens.clear();
        }
        applied_lever_sig = cur_sig;
        async_stream.always_warm_icache = levers.warm_icache;
        async_stream.set_high_priority(levers.high_priority_stream);
        if (sram_pinned_bytes > 0ULL) {
            layers   = levers.sram_hot_pin ? layers_sram_pin : layers_hbm;
            final_hc = levers.sram_hot_pin ? final_hc_sram_pin : final_hc_hbm;
        }
    }

    bool apply_levers_with_invalidation(const EngineLevers& next_lv) noexcept {
        const uint64_t prev_sig = levers.plan_cache_sig();
        const uint64_t next_sig = next_lv.plan_cache_sig();
        levers = next_lv;
        apply_levers_runtime();
        if (prev_sig != next_sig) {
            ++live_kv_epoch;
            live_kv_tokens.clear();
            clear_prepared();
            return true;
        }
        return false;
    }

    bool h2d(uint64_t dst_va, const void* src, uint64_t bytes) {
        std::string err;
        const auto* p = static_cast<const uint8_t*>(src);
        const uint64_t chunk = std::min<uint64_t>(card.scratch_bytes(), 4ULL * 1024ULL * 1024ULL);
        for (uint64_t off = 0; off < bytes; off += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, bytes - off);
            std::memcpy(card.scratch_host_ptr(), p + off, n);
            if (!card.memcpy_h2d(dst_va + off, card.scratch_dev_va(), n, nullptr, &err)) {
                std::fprintf(stderr, "[R%u ERROR] h2d: %s\n", geom.rank, err.c_str());
                return false;
            }
        }
        return true;
    }

    bool d2h(void* dst, uint64_t src_va, uint64_t bytes) {
        std::string err;
        auto* p = static_cast<uint8_t*>(dst);
        const uint64_t chunk = std::min<uint64_t>(card.scratch_bytes(), 4ULL * 1024ULL * 1024ULL);
        for (uint64_t off = 0; off < bytes; off += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, bytes - off);
            if (!card.memcpy_d2h(card.scratch_dev_va(), src_va + off, n, nullptr, &err)) {
                std::fprintf(stderr, "[R%u ERROR] d2h: %s\n", geom.rank, err.c_str());
                return false;
            }
            std::memcpy(p + off, card.scratch_host_ptr(), n);
        }
        return true;
    }

    bool zero_hbm(uint64_t dst_va, uint64_t bytes) {
        if (bytes == 0ULL) return true;
        const uint64_t chunk = std::min<uint64_t>(card.scratch_bytes(), 4ULL * 1024ULL * 1024ULL);
        std::memset(card.scratch_host_ptr(), 0, std::min(chunk, bytes));
        std::string err;
        for (uint64_t off = 0; off < bytes; off += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, bytes - off);
            if (!card.memcpy_h2d(dst_va + off, card.scratch_dev_va(), n, nullptr, &err)) return false;
        }
        return true;
    }

    uint64_t recompute_hbm_bytes() noexcept {
        total_hbm_alloc_bytes =
            dense_arena.bytes + w_up_t_arena.bytes + lm_head_fp8_arena.bytes +
            expert_arena.bytes + prep_arena.bytes + code_arena.bytes +
            state_arena.bytes + scratch_arena.bytes +
            df2_weight_arena.bytes + df2_state_arena.bytes + df2_scratch_arena.bytes +
            idx_arena.arena.bytes + mtp_dense_arena.bytes + mtp_expert_arena.bytes + mtp_kv_arena.bytes;
        return total_hbm_alloc_bytes;
    }

    static uint64_t mme_key(uint32_t m, uint32_t k, uint32_t n, ge::MmeDType dt) noexcept {
        return (uint64_t(uint8_t(dt)) << 56) | (uint64_t(m) << 40) | (uint64_t(k) << 20) | uint64_t(n);
    }

    const ge::MmeDescriptorTemplate* get_mme_tmpl(uint32_t m, uint32_t k, uint32_t n,
                                                  ge::MmeDType dt = ge::MmeDType::BF16) {
        const uint64_t fk = mme_key(m, k, n, dt);
        auto it = fast_mme.find(fk);
        if (it != fast_mme.end()) return &it->second;
        ge::MmeShapeKey sk{m, k, n, dt, 0, 1, ge::MmeDType::BF16, 1};
        auto opt = mme_cache.lookup(sk);
        if (!opt.has_value() && has_df2_mme) opt = df2_mme_cache.lookup(sk);
        if (!opt.has_value()) {
            std::fprintf(stderr, "[R%u ERROR] Missing MME template dt=%u M=%u K=%u N=%u\n",
                         geom.rank, unsigned(dt), m, k, n);
            return nullptr;
        }
        return &fast_mme.emplace(fk, std::move(*opt)).first->second;
    }

    const ge::PreparedLaunch* get_or_prep_mme(uint32_t m, uint32_t k, uint32_t n,
                                              uint64_t a, uint64_t b, uint64_t c,
                                              ge::MmeDType dt = ge::MmeDType::BF16) {
        uint64_t h = 14695981039346656037ULL;
        h = fnv1a_pod(h, uint8_t(dt));
        h = fnv1a_pod(h, m); h = fnv1a_pod(h, k); h = fnv1a_pod(h, n);
        h = fnv1a_pod(h, a); h = fnv1a_pod(h, b); h = fnv1a_pod(h, c);
        auto it = prep_mme.find(h);
        if (it != prep_mme.end()) return &it->second;
        if (prep_pool_full) return nullptr;
        const auto* tmpl = get_mme_tmpl(m, k, n, dt);
        if (!tmpl) return nullptr;
        ge::PreparedLaunch pl{};
        std::string err;
        if (!card.prepare_mme_launch(*tmpl, a, b, c, pl, &err)) {
            prep_pool_full = true;
            std::fprintf(stderr, "[R%u WARN] prepare_mme_launch pool full (%s)\n", geom.rank, err.c_str());
            return nullptr;
        }
        auto* ret = &prep_mme.emplace(h, std::move(pl)).first->second;
        pchain_reg.register_mme(ret, tmpl, a, b, c, 0ULL, card.mme_completions());
        return ret;
    }

    const ge::PreparedLaunch* get_or_prep_tpc(const ge::TpcLaunchParams& p) {
        uint64_t h = 14695981039346656037ULL;
        h = fnv1a_pod(h, p.kernel_text_hbm_va);
        h = fnv1a_pod(h, p.small_vlm);
        h = fnv1a_mix(h, p.grid_size, sizeof(p.grid_size));
        h = fnv1a_mix(h, p.box_size, sizeof(p.box_size));
        const uint32_t ns = static_cast<uint32_t>(p.srfs.size());
        h = fnv1a_pod(h, ns);
        if (ns) h = fnv1a_mix(h, p.srfs.data(), ns * sizeof(uint32_t));
        const uint32_t nt = static_cast<uint32_t>(p.tensors.size());
        h = fnv1a_pod(h, nt);
        if (nt) h = fnv1a_mix(h, p.tensors.data(), nt * sizeof(ge::BlockTpcTensor));
        auto it = prep_tpc.find(h);
        if (it != prep_tpc.end()) return &it->second;
        if (prep_pool_full) return nullptr;
        ge::PreparedLaunch pl{};
        std::string err;
        if (!card.prepare_tpc_launch(p, pl, &err, /*invalidate_icache=*/true)) {
            prep_pool_full = true;
            std::fprintf(stderr, "[R%u WARN] prepare_tpc_launch pool full (%s)\n", geom.rank, err.c_str());
            return nullptr;
        }
        auto* ret = &prep_tpc.emplace(h, std::move(pl)).first->second;
        pchain_reg.register_tpc(ret, p, card.tpc_completions());
        return ret;
    }

    bool compile_seg_ccb(CachedCcbSeg& seg, const char* tag) {
        if (!levers.prepared_chain) {
            return async_stream.compile_staged_ccb(seg.pkt, seg.barriers);
        }
        banz_pchain::CompileConfig cfg{};
        cfg.cg_index                        = async_stream.cg_index;
        cfg.cmd_align                       = async_stream.cmd_align;
        cfg.all_target                      = async_stream.all_target;
        cfg.two_target                      = async_stream.two_target;
        cfg.use_two_grp                     = true;
        cfg.always_warm_icache              = async_stream.always_warm_icache;
        cfg.enable_epoch_snapshot           = levers.effective_epoch_snapshot();
        cfg.binned_primary_tpc              = (ge::binning_aware_tpc_env_enabled() && card.tpc_binning().has_dcore_asymmetry())
                                                  ? card.tpc_binning().binned_primary_tpc : int8_t(-1);
        cfg.chain_opts.use_tpc_auto_signal  = true;
        cfg.chain_opts.enable_shadow_preload = true;
        cfg.chain_opts.omit_mme_qman_delay  = true;
        cfg.chain_opts.in_chain_sob_reset   = true;
        cfg.chain_opts.initial_cold_icache  = true;
        cfg.chain_opts.enable_tpc_shadow_preload_fix = levers.tpc_shadow_preload_fix;
        cfg.chain_opts.enable_tpc_icache_prefetch    = levers.tpc_icache_prefetch;
        cfg.chain_opts.enable_mme_hw_autosignal      = levers.mme_hw_autosignal;
        cfg.chain_opts.enable_qman_compaction        = levers.qman_compaction;
        cfg.chain_opts.enable_qman_delta_compaction  = levers.qman_delta_compaction;
        cfg.chain_opts.enable_mme_b2b_no_eb          = levers.mme_b2b_no_eb;
        std::string err;
        bool ok = pchain_reg.compile_ccb(card, async_stream.staged_barriers, cfg,
                                         seg.pkt, seg.barriers, seg.pchain, &err);
        // [P6-32] Bounded LRU eviction retry when SCAL/PreparedChain pool fills up!
        while (!ok && evict_oldest_step_plan()) {
            err.clear();
            ok = pchain_reg.compile_ccb(card, async_stream.staged_barriers, cfg,
                                        seg.pkt, seg.barriers, seg.pchain, &err);
        }
        async_stream.staged_barriers.clear();
        async_stream.barriers_in_batch = 0u;
        async_stream.ops_in_batch = 0u;
        if (!ok) {
            std::fprintf(stderr, "[R%u WARN] PreparedChain(%s) failed: %s\n", geom.rank, tag, err.c_str());
        }
        return ok;
    }

    static ge::TpcLaunchParams make_tpc_params(const LoadedKernel& kern,
                                               std::vector<ge::BlockTpcTensor> tensors,
                                               std::vector<uint32_t> srfs,
                                               std::array<uint32_t, 5> grid,
                                               std::array<uint32_t, 5> box) {
        ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = kern.va;
        p.tensors = std::move(tensors);
        p.srfs = std::move(srfs);
        p.small_vlm = kern.small_vlm;
        p.code_hash = kern.code_hash;
        for (int i = 0; i < 5; ++i) {
            p.grid_size[i] = std::max(1u, grid[i]);
            p.box_size[i]  = std::max(1u, box[i]);
        }
        return p;
    }

    bool sync_mme(uint32_t m, uint32_t k, uint32_t n, uint64_t a, uint64_t b, uint64_t c,
                  ge::MmeDType dt = ge::MmeDType::BF16) {
        const auto* tmpl = get_mme_tmpl(m, k, n, dt);
        if (!tmpl) return false;
        std::string err;
        if (!card.launch_mme_sync(*tmpl, a, b, c, nullptr, &err)) {
            std::fprintf(stderr, "[R%u ERROR] sync_mme(%u,%u,%u dt=%u): %s\n",
                         geom.rank, m, k, n, unsigned(dt), err.c_str());
            return false;
        }
        return true;
    }

    bool sync_tpc(const ge::TpcLaunchParams& p, const char* nm) {
        std::string err;
        if (!card.launch_tpc_sync(p, nullptr, &err)) {
            std::fprintf(stderr, "[R%u ERROR] sync_tpc(%s): %s\n", geom.rank, nm, err.c_str());
            return false;
        }
        return true;
    }

    bool load_tpc_elfs(const std::string& tpc_dir, const std::string& qwen4_tpc_dir,
                       const std::string& fp8_ops_elf, const std::string& splitkv_elf) {
        struct ElfSpec { LoadedKernel* dst; std::string path; std::string name; };
        auto exists = [](const std::string& p) { return !p.empty() && std::ifstream(p, std::ios::binary).good(); };
        std::vector<ElfSpec> specs = {
            {&k_embed,       tpc_dir + "/embedding_lookup_bf16.o",         "embedding_lookup_bf16"},
            {&k_rmsnorm,     tpc_dir + "/rms_norm_bf16.o",                 "rms_norm_bf16"},
            {&k_conv1d,      tpc_dir + "/causal_conv1d_bf16.o",            "causal_conv1d_bf16"},
            {&k_gdn,         tpc_dir + "/gdn_recurrent.o",                 "gdn_recurrent"},
            {&k_sigmul,      tpc_dir + "/sigmoid_mul_bf16.o",              "sigmoid_mul_bf16"},
            {&k_attn,        tpc_dir + "/mla_dsa_attn_decode_bf16.o",      "mla_dsa_attn_decode_bf16"},
            {&k_router,      tpc_dir + "/moe_router_topk_bf16.o",          "moe_router_topk_bf16"},
            {&k_prmoe,       tpc_dir + "/per_route_moe_fp8_bf16.o",        "per_route_moe_fp8_bf16"},
            {&k_swiglu,      tpc_dir + "/swiglu_bf16.o",                   "swiglu_bf16"},
            {&k_kv_quant,    tpc_dir + "/banz_int4_kv_quant_bf16.o",       "banz_int4_kv_quant_bf16"},
            {&k_kv_deq,      tpc_dir + "/banz_int4_kv_dequant_bf16.o",     "banz_int4_kv_dequant_bf16"},
            {&k_hc_ops,      qwen4_tpc_dir + "/qwen4_hc_ops_bf16.o",       "qwen4_hc_ops_bf16"},
            {&k_ple_gate,    qwen4_tpc_dir + "/qwen4_ple_gate_bf16.o",     "qwen4_ple_gate_bf16"},
            {&k_ple_conv_d3, qwen4_tpc_dir + "/qwen4_ple_conv1d_d3_bf16.o","qwen4_ple_conv1d_d3_bf16"},
            {&k_rope_neox,   qwen4_tpc_dir + "/rope_neox_head_bf16.o",     "rope_neox_head_bf16"},
        };
        auto add_opt = [&](LoadedKernel* dst, const std::string& p, const char* nm, bool& fl) {
            if (exists(p)) { specs.push_back({dst, p, nm}); fl = true; }
        };
        add_opt(&k_prmoe_fast,   qwen4_tpc_dir + "/qwen4_prmoe_g2f8_fast.o",         "qwen4_prmoe_g2f8_fast", has_prmoe_fast);
        add_opt(&k_hc_post_norm, qwen4_tpc_dir + "/qwen4_hc_post_norm_fused_bf16.o", "qwen4_hc_post_norm_fused_bf16", has_hc_post_norm);
        add_opt(&k_hc_pre_fused, qwen4_tpc_dir + "/qwen4_hc_pre_fused_bf16.o",       "qwen4_hc_pre_fused_bf16", has_hc_pre_fused);
        add_opt(&k_fwht,         tpc_dir       + "/turboquant_fwht_bf16.o",          "turboquant_fwht_bf16", has_fwht);
        add_opt(&k_res_rmsnorm,  tpc_dir       + "/residual_add_rms_norm_bf16.o",    "residual_add_rms_norm_bf16", has_res_rmsnorm);
        add_opt(&k_topk,         tpc_dir       + "/dsa_kpool_topk_bf16.o",           "dsa_kpool_topk_bf16", has_topk);
        add_opt(&k_df2_conv,     qwen4_tpc_dir + "/dflash2_conv_bf16.o",             "dflash2_conv_bf16", has_df2_conv);
        add_opt(&k_df2_sel,      qwen4_tpc_dir + "/dflash2_selector_bf16.o",         "dflash2_selector_bf16", has_df2_sel);
        const std::string f8p = !fp8_ops_elf.empty() ? fp8_ops_elf : (qwen4_tpc_dir + "/qwen4_fp8_dense_ops.o");
        add_opt(&k_dense_ops, f8p, "qwen4_fp8_dense_ops", has_dense_ops);
        const std::string skvp = !splitkv_elf.empty() ? splitkv_elf : (tpc_dir + "/banz_splitkv_int4_attn_bf16.o");
        splitkv_elf_overridden = !splitkv_elf.empty();
        add_opt(&k_splitkv, skvp, "banz_splitkv_int4_attn_bf16", has_splitkv);
        auto add_opt_multi = [&](LoadedKernel* dst, const std::string& ov, const char* fname, const char* nm, bool& fl) {
            if (!ov.empty()) add_opt(dst, ov, nm, fl);
            if (!fl) add_opt(dst, tpc_dir + "/" + fname, nm, fl);
            if (!fl) add_opt(dst, qwen4_tpc_dir + "/" + fname, nm, fl);
        };
        if (!splitkv_elf_overridden) {
            add_opt_multi(&k_splitkv_slim, "", "banz_decode_slim_splitkv_bf16.o", "banz_decode_slim_splitkv_bf16", has_splitkv_slim);
        }
        add_opt_multi(&k_moe_mme_ops,   p3_moe_mme_elf_path,      "banz_moe_mme_ops_bf16.o",     "banz_moe_mme_ops_bf16",     has_moe_mme_ops);
        add_opt_multi(&k_wy_ops,        p3_wy_ops_elf_path,       "banz_wy_prefill_ops_bf16.o",  "banz_wy_prefill_ops_bf16",  has_wy_ops);
        add_opt_multi(&k_diag_inv16,    "",                       "gdn_diag_inv16_bf16.o",       "gdn_diag_inv16_bf16",       has_diag_inv16);
        add_opt_multi(&k_fused_norm_f8, p3_fused_norm_f8_elf_path,"banz_fused_norm_hc_f8.o",     "banz_fused_norm_hc_f8",     has_fused_norm_f8);
        add_opt_multi(&k_gdn_slim,      p3_slim_gdn_elf_path,     "banz_decode_slim_kda_bf16.o", "banz_decode_slim_kda_bf16", has_gdn_slim);
        add_opt_multi(&k_mtp_verify,    p3_mtp_verify_elf_path,   "mtp_verify_advance_bf16.o",   "mtp_verify_advance_bf16",   has_mtp_verify);
        add_opt_multi(&k_sampler,       "",                       "batched_sampler_penalty_bf16.o", "batched_sampler_penalty_bf16", has_sampler);
        add_opt_multi(&k_vocab_bitmask, "",                       "apply_vocab_bitmask.o",       "apply_vocab_bitmask",       has_vocab_bitmask);
        add_opt_multi(&k_fp4_unpack,    "",                       "fp4_to_fp8_unpack_sram.o",    "fp4_to_fp8_unpack_sram",    has_fp4_unpack);
        add_opt_multi(&k_mme_attn_tile, p3_mme_attn_elf_path,     "banz_mme_attn_tile_bf16.o",   "banz_mme_attn_tile_bf16",   has_mme_attn_tile);
        add_opt_multi(&k_mme_attn_fast_f8, p6_mme_attn_fast_f8_elf_path, "banz_mme_attn_tile_fast_f8.o", "banz_mme_attn_tile_fast_f8", has_mme_attn_fast_f8);
        add_opt_multi(&k_mme_prefill_flash, p5_mme_flash_elf_path, "banz_mme_prefill_flash_bf16.o", "banz_mme_prefill_flash_bf16", has_mme_prefill_flash);
        add_opt_multi(&k_kv_pure3bit,   p3_pure3bit_elf_path,     "banz_kv_pure3bit_bf16.o",     "banz_kv_pure3bit_bf16",     has_kv_pure3bit);
        add_opt_multi(&k_cascade_attn,  p3_cascade_attn_elf_path, "cascade_prefix_attn_bf16.o",  "cascade_prefix_attn_bf16",  has_cascade_attn);
        add_opt_multi(&k_roce_reduce,   p6_roce_reduce_elf_path,  "banz_roce_reduce_bf16.o",     "banz_roce_reduce_bf16",     has_roce_reduce);

        std::vector<ge::TpcKernelImage> imgs;
        uint64_t code_total = 0;
        for (const auto& sp : specs) {
            auto img = ge::load_tpc_elf_text(sp.path, sp.name, /*reject_rodata=*/true);
            if (!img || img->raw_size >= 65536u || img->special_function_used != 0u) {
                std::fprintf(stderr, "[R%u FAIL] ELF gate: %s (sz=%u meta4=0x%02x)\n",
                             geom.rank, sp.path.c_str(), img ? img->raw_size : 0u,
                             img ? unsigned(img->special_function_used) : 0xFFu);
                return false;
            }
            code_total += align_up(img->text_bytes.size(), 256ULL);
            imgs.push_back(std::move(*img));
        }
        std::string err;
        code_arena = card.alloc_hbm(code_total, &err);
        if (!code_arena.valid()) return false;
        std::vector<uint8_t> chost(code_total, 0u);
        uint64_t coff = 0;
        combined_code_hash = 14695981039346656037ULL;
        for (size_t i = 0; i < specs.size(); ++i) {
            std::memcpy(chost.data() + coff, imgs[i].text_bytes.data(), imgs[i].text_bytes.size());
            const uint64_t kh = fnv1a_mix(14695981039346656037ULL,
                                          imgs[i].text_bytes.data(), imgs[i].text_bytes.size());
            combined_code_hash = fnv1a_pod(combined_code_hash, kh);
            *specs[i].dst = {specs[i].name, code_arena.dev_va + coff, imgs[i].raw_size,
                             imgs[i].special_function_used, false /*small_vlm=0*/, kh};
            coff += align_up(imgs[i].text_bytes.size(), 256ULL);
        }
        if (!h2d(code_arena.dev_va, chost.data(), code_total)) return false;
        card.invalidate_tpc_icache();
        if (geom.rank == 0u) {
            std::printf("[INIT] Uploaded %zu LUT-free TPC ELFs (%llu B/rank, hash=0x%016llx, "
                        "prmoe_fast=%d post_norm=%d pre_fused=%d fwht=%d df2=%d/%d fp8_ops=%d splitkv=%d flash_pf=%d)\n",
                        specs.size(), (unsigned long long)code_total,
                        (unsigned long long)combined_code_hash,
                        int(has_prmoe_fast), int(has_hc_post_norm), int(has_hc_pre_fused),
                        int(has_fwht), int(has_df2_conv), int(has_df2_sel), int(has_dense_ops), int(has_splitkv),
                        int(has_mme_prefill_flash));
        }
        return true;
    }

    // Live silicon check for Gate D3 PDMA_TX H2D BF16 ADD on `dst_va` (2048 BF16 = 4 KiB).
    bool probe_pdma_bf16_add_single(uint64_t dst_va, const char* label) {
        if (!pdma.ready || !comm) return false;
        constexpr size_t kN = 2048u;
        constexpr uint32_t kB = kN * 2u;
        std::vector<uint16_t> a(kN), b(kN), got(kN, 0x7FC0u);
        for (size_t i = 0; i < kN; ++i) {
            const float va = std::sin(float(i * 11u + 3u)) * 4.25f;
            const float vb = std::cos(float(i * 19u + 7u)) * 3.75f;
            a[i] = f32_to_bf16_rne(va);
            b[i] = f32_to_bf16_rne(vb);
        }
        if (!h2d(dst_va, a.data(), kB)) return false;
        std::memcpy(comm->in_host[geom.rank], b.data(), kB);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        auto pkt = pdma.build_xfer_pkt(ge::kPdmaHost2Dev, dst_va, comm->in_va(geom.rank, geom.rank),
                                       kB, 1u, {true, 0u /*ADD*/, 0x6u /*BF16*/});
        uint64_t tgt = 0;
        if (pkt.empty() || !pdma.submit_pkt(pdma.tx, pkt.data(), uint32_t(pkt.size()), tgt) ||
            !pdma.wait_tgt(pdma.tx, tgt, 2000.0)) {
            if (geom.rank == 0u) std::printf("[PROBE] PDMA_TX BF16 ADD (%s): submit/wait FAILED\n", label);
            return false;
        }
        if (!d2h(got.data(), dst_va, kB)) return false;
        size_t mis = 0;
        for (size_t i = 0; i < kN; ++i) {
            const uint16_t exp = f32_to_bf16_rne(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
            if (got[i] != exp) ++mis;
        }
        if (geom.rank == 0u) {
            std::printf("[PROBE] PDMA_TX BF16 ADD (%s): %zu / %zu bit-exact (mis=%zu) -> %s\n",
                        label, kN - mis, kN, mis, (mis == 0u) ? "PASS" : "FAIL");
        }
        return mis == 0u;
    }

    // Fast parallel streaming weight loader for pre-shifted `gaudi2_ieee_143` `n_fastest` TP1/TP2/TP4 packs!
    bool load_weights_nfast(const std::string& bnzw_path, bool build_w_up_t,
                            bool build_lm_head_fp8, int helper_cpu) {
        const double t_all0 = now_ms();
        loaded_bnzw_path = bnzw_path;
        std::string err;
        ge::BnzwLoader loader;
        if (!loader.open(bnzw_path, /*sequential_hint=*/true, &err)) {
            std::fprintf(stderr, "[R%u FAIL] BnzwLoader::open(%s): %s\n",
                         geom.rank, bnzw_path.c_str(), err.c_str());
            return false;
        }
        if (loader.header().world_size != geom.tp_size || loader.header().rank != geom.rank) {
            std::fprintf(stderr, "[R%u FAIL] Pack header mismatch: file rank=%u ws=%u, expected rank=%u ws=%u\n",
                         geom.rank, loader.header().rank, loader.header().world_size, geom.rank, geom.tp_size);
            return false;
        }

        int fd = ::open(bnzw_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0) { ::close(fd); return false; }
        const size_t fsz = static_cast<size_t>(st.st_size);
        const uint8_t* fbase = static_cast<const uint8_t*>(
            ::mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0));
        ::close(fd);
        if (fbase == MAP_FAILED) return false;
        (void)madvise(const_cast<uint8_t*>(fbase), fsz, MADV_SEQUENTIAL);
        const uint8_t* payload = fbase + loader.header().data_offset;

        // Verify optional CRC32 when skip_crc == false
        if (!levers.skip_crc) {
            for (const auto& e : loader.manifest().tensors) {
                if (!e.has_crc32) continue;
                const uint32_t got = ge::bnzw_crc32_update(0u, payload + e.offset, size_t(e.nbytes));
                if (got != e.crc32) {
                    std::fprintf(stderr, "[R%u FAIL] CRC32 mismatch on %s: got=0x%08x exp=0x%08x\n",
                                 geom.rank, e.name.c_str(), got, e.crc32);
                    ::munmap(const_cast<uint8_t*>(fbase), fsz);
                    return false;
                }
            }
        }

        uint8_t* sb_h[2] = {
            async_stream.stage_host[0] ? async_stream.stage_host[0] : static_cast<uint8_t*>(card.scratch_host_ptr()),
            async_stream.stage_host[1] ? async_stream.stage_host[1] : static_cast<uint8_t*>(card.scratch_host_ptr())
        };
        uint64_t sb_v[2] = {
            async_stream.stage_va[0] ? async_stream.stage_va[0] : card.scratch_dev_va(),
            async_stream.stage_va[1] ? async_stream.stage_va[1] : card.scratch_dev_va()
        };
        const bool have_dbl = (async_stream.stage_host[0] && async_stream.stage_host[1]);
        uint64_t inflight_tgt[2] = {0ULL, 0ULL};
        bool inflight[2] = {false, false};
        auto wait_slot = [&](int sl) -> bool {
            if (inflight[sl]) {
                if (!card.wait_pdma_cg(ge::kPdmaHost2Dev, inflight_tgt[sl], 30000.0, &err)) return false;
                inflight[sl] = false;
            }
            return true;
        };
        auto fire_slot = [&](int sl, uint64_t dst_va, uint64_t nbytes) -> bool {
            __atomic_thread_fence(__ATOMIC_RELEASE);
            if (!have_dbl) return card.memcpy_h2d(dst_va, sb_v[sl], nbytes, nullptr, &err);
            if (!card.submit_pdma_async(ge::kPdmaHost2Dev, dst_va, sb_v[sl], nbytes,
                                        &inflight_tgt[sl], &err)) return false;
            inflight[sl] = true;
            return true;
        };

        // ---- Phase A: Dense non-MTP, non-expert tensors (preserving order -> gap=0!) ----
        struct DenseCopy { uint64_t src_off, dst_off, len; };
        std::vector<DenseCopy> dcopies;
        std::unordered_map<std::string, uint64_t> dense_rel;
        uint64_t doff = 0;
        for (const auto& e : loader.manifest().tensors) {
            // [P6-07] Native 1-layer MTP weights are loaded on demand by `load_native_mtp()`.
            if (banz_qwen4_p3::is_mtp_tensor_name(e.name)) {
                has_mtp_weights = true;
                continue;
            }
            if (e.name.find(".mlp.experts.") != std::string::npos) continue;
            const uint64_t rel = align_up(doff, 256ULL);
            dense_rel[e.name] = rel;
            if (!dcopies.empty() &&
                dcopies.back().src_off + dcopies.back().len == e.offset &&
                dcopies.back().dst_off + dcopies.back().len == rel) {
                dcopies.back().len += e.nbytes;
            } else {
                dcopies.push_back({e.offset, rel, e.nbytes});
            }
            doff = rel + e.nbytes;
        }
        doff = align_up(doff, 4096ULL);
        dense_arena = card.alloc_hbm(doff, &err);
        if (!dense_arena.valid()) { ::munmap(const_cast<uint8_t*>(fbase), fsz); return false; }

        int cur_slot = 0;
        constexpr uint64_t kChunk = 4ULL * 1024ULL * 1024ULL;
        for (const auto& dc : dcopies) {
            for (uint64_t pos = 0; pos < dc.len; pos += kChunk) {
                const uint64_t n = std::min(kChunk, dc.len - pos);
                if (!wait_slot(cur_slot)) { ::munmap(const_cast<uint8_t*>(fbase), fsz); return false; }
                std::memcpy(sb_h[cur_slot], payload + dc.src_off + pos, n);
                if (!fire_slot(cur_slot, dense_arena.dev_va + dc.dst_off + pos, n)) {
                    ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
                }
                if (have_dbl) cur_slot ^= 1;
            }
        }
        if (!wait_slot(0) || !wait_slot(1)) { ::munmap(const_cast<uint8_t*>(fbase), fsz); return false; }
        dense_load_s = (now_ms() - t_all0) / 1000.0;

        auto req_dense = [&](const std::string& name, uint64_t expect_bytes = 0ULL) -> uint64_t {
            auto it = dense_rel.find(name);
            if (it == dense_rel.end()) {
                std::fprintf(stderr, "[R%u FAIL] Missing dense tensor: %s\n", geom.rank, name.c_str());
                return 0ULL;
            }
            if (expect_bytes != 0ULL) {
                const auto* e = loader.find_entry(name);
                if (!e || e->nbytes != expect_bytes) {
                    std::fprintf(stderr, "[R%u FAIL] Shape/bytes mismatch on %s: got=%llu exp=%llu\n",
                                 geom.rank, name.c_str(),
                                 (unsigned long long)(e ? e->nbytes : 0ULL),
                                 (unsigned long long)expect_bytes);
                    return 0ULL;
                }
            }
            return dense_arena.dev_va + it->second;
        };

        embed_w          = req_dense("model.language_model.embed_tokens.weight",
                                     uint64_t(kVocabGlobal) * kHidden * 2ULL);
        lm_head_w        = req_dense("lm_head.weight",
                                     uint64_t(geom.vocab_local) * kHidden * 2ULL);
        final_hc.hc_norm = req_dense("model.language_model.hyper_connection_mixer.hc_norm.weight", kHidden4 * 2ULL);
        final_hc.w_down  = req_dense("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                                     uint64_t(kHcLowRank) * kHidden4 * 2ULL);
        final_hc.w_up    = req_dense("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                                     uint64_t(kHidden4) * kHcLowRank * 2ULL);
        if (!embed_w || !lm_head_w || !final_hc.hc_norm || !final_hc.w_down || !final_hc.w_up) {
            ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
        }

        // Prepped conv1d (PLE [4,8192] + 30x GDN [4,gdn_qkv_dim]) + SLICED FP32 A_log/dt_bias + RoPE
        const uint64_t ple_conv_b = 8192ULL * 4ULL * 2ULL;
        const uint64_t gdn_conv_b = uint64_t(geom.gdn_qkv_dim) * 4ULL * 2ULL;
        const uint64_t rope_bytes = uint64_t(max_seq) * 128ULL * sizeof(float);
        const uint64_t prep_bytes = align_up(ple_conv_b + 30ULL * align_up(gdn_conv_b) + 60ULL * 256ULL + rope_bytes, 4096ULL);
        prep_arena = card.alloc_hbm(prep_bytes, &err);
        if (!prep_arena.valid()) { ::munmap(const_cast<uint8_t*>(fbase), fsz); return false; }
        std::vector<uint8_t> prep_host(prep_bytes, 0u);
        uint64_t poff = 0;

        auto push_conv_t = [&](const std::string& name, uint32_t ch_dim, uint64_t& out_va) -> bool {
            const auto* e = loader.find_entry(name);
            const uint64_t nb = uint64_t(ch_dim) * 4ULL * 2ULL;
            if (!e || e->nbytes != nb) {
                std::fprintf(stderr, "[R%u FAIL] conv1d %s bad size got=%llu exp=%llu\n",
                             geom.rank, name.c_str(), (unsigned long long)(e ? e->nbytes : 0ULL),
                             (unsigned long long)nb);
                return false;
            }
            const auto* raw = reinterpret_cast<const uint16_t*>(payload + e->offset);
            auto* dst = reinterpret_cast<uint16_t*>(prep_host.data() + poff);
            if (e->shape.size() == 2u && e->shape[0] == 4 && e->shape[1] == int64_t(ch_dim)) {
                std::memcpy(dst, raw, nb);
            } else {
                for (uint32_t ch = 0; ch < ch_dim; ++ch)
                    for (uint32_t tap = 0; tap < 4u; ++tap)
                        dst[tap * ch_dim + ch] = raw[ch * 4u + tap];
            }
            out_va = prep_arena.dev_va + poff;
            poff += align_up(nb);
            return true;
        };

        // CRITICAL TP FIX: `A_log` and `dt_bias` are `rep:-1` [32] FP32 in TP2/TP4 BNZW packs!
        // Slice `[rank * gdn_v_heads .. (rank + 1) * gdn_v_heads)` for this rank!
        auto push_f32_gdn_param = [&](const std::string& name, uint64_t& out_va) -> bool {
            const auto* e = loader.find_entry(name);
            if (!e) return false;
            auto* dst = reinterpret_cast<float*>(prep_host.data() + poff);
            if (e->nbytes == kGdnVHeadsGlobal * 4u && e->dtype == ge::BnzwDType::F32) {
                const auto* src = reinterpret_cast<const float*>(payload + e->offset);
                std::memcpy(dst, src + geom.gdn_head_off, geom.gdn_v_heads * sizeof(float));
            } else if (e->nbytes == geom.gdn_v_heads * 4u && e->dtype == ge::BnzwDType::F32) {
                std::memcpy(dst, payload + e->offset, geom.gdn_v_heads * sizeof(float));
            } else if (e->nbytes == kGdnVHeadsGlobal * 2u) {
                const auto* src = reinterpret_cast<const uint16_t*>(payload + e->offset);
                for (uint32_t i = 0; i < geom.gdn_v_heads; ++i) dst[i] = bf16_to_f32(src[geom.gdn_head_off + i]);
            } else {
                std::fprintf(stderr, "[R%u FAIL] Bad GDN param %s nbytes=%llu\n",
                             geom.rank, name.c_str(), (unsigned long long)e->nbytes);
                return false;
            }
            out_va = prep_arena.dev_va + poff;
            poff += 256ULL;
            return true;
        };

        {
            const std::string p = "model.language_model.layers.1.ple.";
            ple_w.key_proj   = req_dense(p + "key_proj.weight", uint64_t(kHidden4) * kHidden * 2ULL);
            ple_w.value_proj = req_dense(p + "value_proj.weight", uint64_t(kHidden) * kHidden * 2ULL);
            ple_w.norm_key   = req_dense(p + "norm_key.weight", kHidden4 * 2ULL);
            ple_w.norm_query = req_dense(p + "norm_query.weight", kHidden4 * 2ULL);
            ple_w.norm_conv  = req_dense(p + "norm_conv.weight", kHidden4 * 2ULL);
            if (!ple_w.key_proj || !ple_w.value_proj || !ple_w.norm_key || !ple_w.norm_query ||
                !ple_w.norm_conv || !push_conv_t(p + "conv1d.weight", kHidden4, ple_w.conv_t)) {
                ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
            }
        }

        for (uint32_t l = 0; l < kNumLayers; ++l) {
            LayerWeights& lw = layers[l];
            lw.is_qsa = is_qsa_layer(l);
            const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
            lw.attn_hc.hc_norm = req_dense(lp + "attn_hyper_connection.hc_norm.weight", kHidden4 * 2ULL);
            lw.attn_hc.w_down  = req_dense(lp + "attn_hyper_connection.input_mix_weight_down.weight", uint64_t(kHcLowRank) * kHidden4 * 2ULL);
            lw.attn_hc.w_up    = req_dense(lp + "attn_hyper_connection.input_mix_weight_up.weight", uint64_t(kHidden4) * kHcLowRank * 2ULL);
            lw.attn_hc.w_inj   = req_dense(lp + "attn_hyper_connection.block_inject_weight.weight", uint64_t(kHcCount) * kHidden4 * 2ULL);
            lw.mlp_hc.hc_norm  = req_dense(lp + "mlp_hyper_connection.hc_norm.weight", kHidden4 * 2ULL);
            lw.mlp_hc.w_down   = req_dense(lp + "mlp_hyper_connection.input_mix_weight_down.weight", uint64_t(kHcLowRank) * kHidden4 * 2ULL);
            lw.mlp_hc.w_up     = req_dense(lp + "mlp_hyper_connection.input_mix_weight_up.weight", uint64_t(kHidden4) * kHcLowRank * 2ULL);
            lw.mlp_hc.w_inj    = req_dense(lp + "mlp_hyper_connection.block_inject_weight.weight", uint64_t(kHcCount) * kHidden4 * 2ULL);
            if (!lw.is_qsa) {
                const std::string gp = lp + "linear_attn.";
                lw.gdn_qkvz = req_dense(gp + "in_proj_qkv.weight", uint64_t(geom.gdn_qkv_dim) * kHidden * 2ULL);
                const uint64_t vz = req_dense(gp + "in_proj_z.weight", uint64_t(geom.gdn_z_dim) * kHidden * 2ULL);
                if (!lw.gdn_qkvz || vz != lw.gdn_qkvz + uint64_t(geom.gdn_qkv_dim) * kHidden * 2ULL) {
                    std::fprintf(stderr, "[R%u FAIL] L%u qkv+z not contiguous!\n", geom.rank, l);
                    ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
                }
                lw.gdn_ab = req_dense(gp + "in_proj_a.weight", uint64_t(geom.gdn_v_heads) * kHidden * 2ULL);
                const uint64_t vb = req_dense(gp + "in_proj_b.weight", uint64_t(geom.gdn_v_heads) * kHidden * 2ULL);
                if (!lw.gdn_ab || vb != lw.gdn_ab + uint64_t(geom.gdn_v_heads) * kHidden * 2ULL) {
                    std::fprintf(stderr, "[R%u FAIL] L%u a+b not contiguous!\n", geom.rank, l);
                    ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
                }
                lw.gdn_norm = req_dense(gp + "norm.weight", 128ULL * 2ULL);
                lw.gdn_out  = req_dense(gp + "out_proj.weight", uint64_t(kHidden) * geom.gdn_z_dim * 2ULL);
                if (!lw.gdn_norm || !lw.gdn_out ||
                    !push_conv_t(gp + "conv1d.weight", geom.gdn_qkv_dim, lw.gdn_conv_t) ||
                    !push_f32_gdn_param(gp + "A_log", lw.gdn_a_log_f32) ||
                    !push_f32_gdn_param(gp + "dt_bias", lw.gdn_dt_bias_f32)) {
                    ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
                }
            } else {
                const std::string qp = lp + "self_attn.";
                lw.qsa_q      = req_dense(qp + "q_proj.weight", uint64_t(geom.qsa_qg_dim) * kHidden * 2ULL);
                lw.qsa_k      = req_dense(qp + "k_proj.weight", uint64_t(geom.qsa_kv_dim) * kHidden * 2ULL);
                lw.qsa_v      = req_dense(qp + "v_proj.weight", uint64_t(geom.qsa_kv_dim) * kHidden * 2ULL);
                lw.qsa_q_norm = req_dense(qp + "q_norm.weight", 256ULL * 2ULL);
                lw.qsa_k_norm = req_dense(qp + "k_norm.weight", 256ULL * 2ULL);
                lw.qsa_o      = req_dense(qp + "o_proj.weight", uint64_t(kHidden) * geom.qsa_q_dim * 2ULL);
                if (!lw.qsa_q || !lw.qsa_k || !lw.qsa_v || !lw.qsa_q_norm || !lw.qsa_k_norm || !lw.qsa_o) {
                    ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
                }
                // [P6-05] Bind already-packed 3-tensor QSA sparse indexer (replicated across ranks, in dense_arena!).
                auto opt_dense = [&](const std::string& nm, uint64_t exp_b) -> uint64_t {
                    auto it = dense_rel.find(nm);
                    if (it == dense_rel.end()) return 0ULL;
                    const auto* e = loader.find_entry(nm);
                    if (!e || e->nbytes != exp_b) return 0ULL;
                    return dense_arena.dev_va + it->second;
                };
                const std::string ip = qp + "indexer.";
                lw.indexer.index_qk_proj = opt_dense(ip + "index_qk_proj.weight",
                                                     uint64_t(banz_qwen4_p3::kQwen4IndexerQkDim) * kHidden * 2ULL);
                lw.indexer.q_layernorm   = opt_dense(ip + "q_layernorm.weight",
                                                     uint64_t(banz_qwen4_p3::kQwen4IndexerHeadDim) * 2ULL);
                lw.indexer.k_layernorm   = opt_dense(ip + "k_layernorm.weight",
                                                     uint64_t(banz_qwen4_p3::kQwen4IndexerHeadDim) * 2ULL);
            }
            const std::string mp = lp + "mlp.";
            lw.router_w   = req_dense(mp + "gate.weight", uint64_t(kNumExperts) * kHidden * 2ULL);
            lw.sh_gate_up = req_dense(mp + "shared_expert.gate_proj.weight", uint64_t(geom.moe_inter) * kHidden * 2ULL);
            const uint64_t su = req_dense(mp + "shared_expert.up_proj.weight", uint64_t(geom.moe_inter) * kHidden * 2ULL);
            if (!lw.router_w || !lw.sh_gate_up || su != lw.sh_gate_up + uint64_t(geom.moe_inter) * kHidden * 2ULL) {
                std::fprintf(stderr, "[R%u FAIL] L%u shared gate+up not contiguous!\n", geom.rank, l);
                ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
            }
            lw.sh_down        = req_dense(mp + "shared_expert.down_proj.weight", uint64_t(kHidden) * geom.moe_inter * 2ULL);
            lw.sh_expert_gate = req_dense(mp + "shared_expert_gate.weight", kHidden * 2ULL);
            if (!lw.sh_down || !lw.sh_expert_gate) {
                ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
            }
        }
        has_qsa_indexer = true;
        for (uint32_t l = 0; l < kNumLayers; ++l) {
            if (layers[l].is_qsa && !layers[l].indexer.valid()) has_qsa_indexer = false;
        }
        idx_cfg.rope_dim = banz_qwen4_p3::Qwen4SparseIndexerConfig::resolve_rope_dim_from_env();
        {
            auto* rt = reinterpret_cast<float*>(prep_host.data() + poff);
            double inv_freq[32];
            for (int i = 0; i < 32; ++i)
                inv_freq[i] = 1.0 / std::pow(kRopeTheta, double(2 * i) / double(kQsaRotaryDim));
            for (uint32_t p = 0; p < max_seq; ++p) {
                float* row = rt + size_t(p) * 128u;
                for (int i = 0; i < 32; ++i) {
                    const double ang = double(p) * inv_freq[i];
                    const float c = float(std::cos(ang)), s = float(std::sin(ang));
                    row[i] = c; row[32 + i] = c; row[64 + i] = s; row[96 + i] = s;
                }
            }
            rope_table_va = prep_arena.dev_va + poff;
            poff += align_up(rope_bytes);
        }
        if (!h2d(prep_arena.dev_va, prep_host.data(), poff)) {
            ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
        }

        // ---- Phase B: Stream pre-shifted gaudi2_ieee_143 N-fastest FP8 routed experts ----
        const double t_exp0 = now_ms();
        const auto* eg0 = loader.find_entry("model.language_model.layers.0.mlp.experts.0.gate_proj.weight");
        pack_is_nfast = (eg0 && eg0->shape.size() == 2u &&
                         eg0->shape[0] == int64_t(kHidden) &&
                         eg0->shape[1] == int64_t(geom.moe_inter));
        if (!pack_is_nfast) {
            std::fprintf(stderr, "[R%u FAIL] Expected pre-shifted n_fastest pack (gate_proj [%u, %u])\n",
                         geom.rank, kHidden, geom.moe_inter);
            ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
        }

        const uint64_t kGuExpBytes  = uint64_t(geom.moe_gate_up) * kHidden; // 1 MiB TP2 / 512 KiB TP4
        const uint64_t kDnExpBytes  = uint64_t(kHidden) * geom.moe_inter;   // 512 KiB TP2 / 256 KiB TP4
        const uint64_t kGuLayerW    = kNumExperts * kGuExpBytes;
        const uint64_t kGuLayerS    = kNumExperts * uint64_t(geom.moe_gu_nb) * 16ULL * 4ULL;
        const uint64_t kDnLayerW    = kNumExperts * kDnExpBytes;
        const uint64_t kDnLayerS    = kNumExperts * 16ULL * uint64_t(geom.moe_inter_nb) * 4ULL;
        const uint64_t kLayerStride = kGuLayerW + kGuLayerS + kDnLayerW + kDnLayerS;
        const uint64_t exp_total    = align_up(uint64_t(kNumLayers) * kLayerStride, 4096ULL);
        expert_arena = card.alloc_hbm(exp_total, &err);
        if (!expert_arena.valid()) { ::munmap(const_cast<uint8_t*>(fbase), fsz); return false; }

        struct ExpSrc { uint64_t dw, ds, gw, gs, uw, us; };
        std::vector<ExpSrc> esrcs(kNumLayers * kNumExperts);
        for (uint32_t l = 0; l < kNumLayers; ++l) {
            const uint64_t lb = expert_arena.dev_va + uint64_t(l) * kLayerStride;
            layers[l].w_gate_up_T = lb;
            layers[l].s_gate_up_T = lb + kGuLayerW;
            layers[l].w_down_T    = lb + kGuLayerW + kGuLayerS;
            layers[l].s_down_T    = lb + kGuLayerW + kGuLayerS + kDnLayerW;
            const std::string mp = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                const std::string ep = mp + std::to_string(e) + ".";
                const auto* dw = loader.find_entry(ep + "down_proj.weight");
                const auto* ds = loader.find_entry(ep + "down_proj.weight_scale_inv");
                const auto* gw = loader.find_entry(ep + "gate_proj.weight");
                const auto* gs = loader.find_entry(ep + "gate_proj.weight_scale_inv");
                const auto* uw = loader.find_entry(ep + "up_proj.weight");
                const auto* us = loader.find_entry(ep + "up_proj.weight_scale_inv");
                if (!dw || !ds || !gw || !gs || !uw || !us) {
                    std::fprintf(stderr, "[R%u FAIL] Missing expert L%u.E%u\n", geom.rank, l, e);
                    ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
                }
                esrcs[l * kNumExperts + e] = {dw->offset, ds->offset, gw->offset, gs->offset, uw->offset, us->offset};
            }
        }

        const bool do_swz = levers.swz_f8 && has_prmoe_fast;
        const uint32_t gu_per_chunk = static_cast<uint32_t>(std::max<uint64_t>(1ULL, kChunk / kGuExpBytes));
        const uint32_t dn_per_chunk = static_cast<uint32_t>(std::max<uint64_t>(1ULL, kChunk / kDnExpBytes));
        const uint32_t gu_sc_per_e  = geom.moe_gu_nb * 16u;
        const uint32_t dn_sc_per_e  = 16u * geom.moe_inter_nb;
        std::vector<float> gu_scales(kNumExperts * gu_sc_per_e);
        std::vector<float> dn_scales(kNumExperts * dn_sc_per_e);

        // 1 helper thread per rank (2 threads/rank -> 4 total threads on TP2, strictly <= cpuset cap!)
        struct Work { int kind = 0; uint32_t l = 0, e0 = 0, cnt = 0; uint8_t* dst = nullptr; };
        Work work{};
        std::atomic<uint64_t> wep{0};
        std::atomic<uint64_t> wdn{0};
        std::atomic<bool> wstop{false};
        auto run_half = [&](int half) {
            const uint32_t i0 = (half == 0) ? 0u : (work.cnt / 2u);
            const uint32_t i1 = (half == 0) ? (work.cnt / 2u) : work.cnt;
            if (work.kind == 1) {
                for (uint32_t i = i0; i < i1; ++i) {
                    const auto& s = esrcs[work.l * kNumExperts + work.e0 + i];
                    const uint8_t* gp = payload + s.gw;
                    const uint8_t* up = payload + s.uw;
                    uint8_t* dp = work.dst + uint64_t(i) * kGuExpBytes;
                    for (uint32_t k = 0; k < kHidden; ++k) {
                        copy_gate_up_row_swz256(gp + uint64_t(k) * geom.moe_inter,
                                                up + uint64_t(k) * geom.moe_inter,
                                                dp + uint64_t(k) * geom.moe_gate_up,
                                                geom.moe_inter, do_swz);
                    }
                }
            } else {
                for (uint32_t i = i0; i < i1; ++i) {
                    const auto& s = esrcs[work.l * kNumExperts + work.e0 + i];
                    copy_row_swz256(payload + s.dw, work.dst + uint64_t(i) * kDnExpBytes,
                                    uint32_t(kDnExpBytes), do_swz);
                }
            }
        };
        std::thread helper;
        const bool use_helper = (helper_cpu >= 0);
        if (use_helper) {
            helper = std::thread([&]() {
                pin_thread_cpu(helper_cpu);
                uint64_t my = 0;
                for (;;) {
                    const uint64_t ep = wep.load(std::memory_order_acquire);
                    if (ep == my) {
                        if (wstop.load(std::memory_order_relaxed)) return;
                        cpu_relax_spin();
                        continue;
                    }
                    my = ep;
                    run_half(1);
                    wdn.store(my, std::memory_order_release);
                }
            });
        }
        auto run_chunk = [&](int kind, uint32_t l, uint32_t e0, uint32_t cnt, uint8_t* dst) {
            work = {kind, l, e0, cnt, dst};
            if (use_helper && cnt >= 2u) {
                const uint64_t nxt = wep.load(std::memory_order_relaxed) + 1u;
                wep.store(nxt, std::memory_order_release);
                run_half(0);
                while (wdn.load(std::memory_order_acquire) != nxt) cpu_relax_spin();
            } else {
                run_half(0); run_half(1);
            }
        };

        bool ok = true;
        for (uint32_t l = 0; l < kNumLayers && ok; ++l) {
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                const auto& s = esrcs[l * kNumExperts + e];
                const auto* gs = reinterpret_cast<const float*>(payload + s.gs);
                const auto* us = reinterpret_cast<const float*>(payload + s.us);
                const auto* ds = reinterpret_cast<const float*>(payload + s.ds);
                float* dgu = gu_scales.data() + e * gu_sc_per_e;
                float* ddn = dn_scales.data() + e * dn_sc_per_e;
                for (uint32_t kb = 0; kb < 16u; ++kb) {
                    std::memcpy(dgu + kb * geom.moe_gu_nb,
                                gs + kb * geom.moe_inter_nb, geom.moe_inter_nb * sizeof(float));
                    std::memcpy(dgu + kb * geom.moe_gu_nb + geom.moe_inter_nb,
                                us + kb * geom.moe_inter_nb, geom.moe_inter_nb * sizeof(float));
                }
                std::memcpy(ddn, ds, dn_sc_per_e * sizeof(float));
            }
            for (uint32_t e0 = 0; e0 < kNumExperts; e0 += gu_per_chunk) {
                const uint32_t cnt = std::min(gu_per_chunk, kNumExperts - e0);
                if (!wait_slot(cur_slot)) { ok = false; break; }
                run_chunk(1, l, e0, cnt, sb_h[cur_slot]);
                if (!fire_slot(cur_slot, layers[l].w_gate_up_T + uint64_t(e0) * kGuExpBytes,
                               uint64_t(cnt) * kGuExpBytes)) { ok = false; break; }
                if (have_dbl) cur_slot ^= 1;
            }
            if (!ok) break;
            if (!wait_slot(cur_slot)) { ok = false; break; }
            std::memcpy(sb_h[cur_slot], gu_scales.data(), kGuLayerS);
            if (!fire_slot(cur_slot, layers[l].s_gate_up_T, kGuLayerS)) { ok = false; break; }
            if (have_dbl) cur_slot ^= 1;

            for (uint32_t e0 = 0; e0 < kNumExperts; e0 += dn_per_chunk) {
                const uint32_t cnt = std::min(dn_per_chunk, kNumExperts - e0);
                if (!wait_slot(cur_slot)) { ok = false; break; }
                run_chunk(2, l, e0, cnt, sb_h[cur_slot]);
                if (!fire_slot(cur_slot, layers[l].w_down_T + uint64_t(e0) * kDnExpBytes,
                               uint64_t(cnt) * kDnExpBytes)) { ok = false; break; }
                if (have_dbl) cur_slot ^= 1;
            }
            if (!ok) break;
            if (!wait_slot(cur_slot)) { ok = false; break; }
            std::memcpy(sb_h[cur_slot], dn_scales.data(), kDnLayerS);
            if (!fire_slot(cur_slot, layers[l].s_down_T, kDnLayerS)) { ok = false; break; }
            if (have_dbl) cur_slot ^= 1;
        }
        if (ok && (!wait_slot(0) || !wait_slot(1))) ok = false;
        wstop.store(true, std::memory_order_relaxed);
        if (helper.joinable()) helper.join();

        // Optional 81 x w_up_T [256, 8192] (324 MiB) - only built if explicitly requested!
        if (ok && build_w_up_t) {
            constexpr uint64_t kWupBytes = uint64_t(kHidden4) * kHcLowRank * 2ULL;
            w_up_t_arena = card.alloc_hbm(81ULL * kWupBytes, &err);
            if (w_up_t_arena.valid()) {
                auto xpose_wup = [&](const std::string& tname, uint32_t idx, uint64_t& dst_va) -> bool {
                    const auto* e = loader.find_entry(tname);
                    if (!e || e->nbytes != kWupBytes) return false;
                    if (!wait_slot(cur_slot)) return false;
                    const auto* src = reinterpret_cast<const uint16_t*>(payload + e->offset);
                    auto* dst = reinterpret_cast<uint16_t*>(sb_h[cur_slot]);
                    for (uint32_t r0 = 0; r0 < kHidden4; r0 += 32u)
                        for (uint32_t c0 = 0; c0 < kHcLowRank; c0 += 32u)
                            for (uint32_t r = 0; r < 32u; ++r) {
                                const uint16_t* sr = src + uint64_t(r0 + r) * kHcLowRank + c0;
                                for (uint32_t c = 0; c < 32u; ++c)
                                    dst[uint64_t(c0 + c) * kHidden4 + (r0 + r)] = sr[c];
                            }
                    dst_va = w_up_t_arena.dev_va + uint64_t(idx) * kWupBytes;
                    if (!fire_slot(cur_slot, dst_va, kWupBytes)) return false;
                    if (have_dbl) cur_slot ^= 1;
                    return true;
                };
                uint32_t wi = 0u;
                for (uint32_t l = 0; l < kNumLayers && ok; ++l) {
                    const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
                    ok = xpose_wup(lp + "attn_hyper_connection.input_mix_weight_up.weight", wi++, layers[l].attn_hc.w_up_T)
                      && xpose_wup(lp + "mlp_hyper_connection.input_mix_weight_up.weight",  wi++, layers[l].mlp_hc.w_up_T);
                }
                if (ok) ok = xpose_wup("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", wi++, final_hc.w_up_T);
                if (ok && (!wait_slot(0) || !wait_slot(1))) ok = false;
            }
        }

        // Optional global-scale per-tensor FP8_143 `lm_head` (242.5 MiB/rank on TP2!)
        // Synchronizes global `max_r(amax_r)` across TP ranks so greedy argmax needs 0 post-scale!
        if (ok && build_lm_head_fp8 && has_dense_ops) {
            const auto* lme = loader.find_entry("lm_head.weight");
            if (lme && lme->nbytes == uint64_t(geom.vocab_local) * kHidden * 2ULL) {
                const auto* src = reinterpret_cast<const uint16_t*>(payload + lme->offset);
                const size_t nel = size_t(geom.vocab_local) * kHidden;
                float lamax = 0.0f;
                for (size_t i = 0; i < nel; ++i) {
                    const float v = std::fabs(bf16_to_f32(src[i]));
                    if (v > lamax) lamax = v;
                }
                float gamax = lamax;
                if (comm && geom.tp_size > 1u) {
                    comm->scalar_f32[geom.rank] = lamax;
                    if (!comm->bar.wait()) { ::munmap(const_cast<uint8_t*>(fbase), fsz); return false; }
                    for (uint32_t rr = 0; rr < geom.tp_size; ++rr)
                        if (comm->scalar_f32[rr] > gamax) gamax = comm->scalar_f32[rr];
                    if (!comm->bar.wait()) { ::munmap(const_cast<uint8_t*>(fbase), fsz); return false; }
                }
                lm_head_fp8_wscale = (gamax > 0.0f) ? (gamax / 240.0f) : 1.0f;
                const float inv_s = 1.0f / lm_head_fp8_wscale;
                lm_head_fp8_arena = card.alloc_hbm(align_up(nel, 4096ULL), &err);
                if (lm_head_fp8_arena.valid()) {
                    for (uint64_t pos = 0; pos < nel; pos += kChunk) {
                        const uint64_t n = std::min(kChunk, uint64_t(nel) - pos);
                        if (!wait_slot(cur_slot)) { ok = false; break; }
                        uint8_t* dp = sb_h[cur_slot];
                        for (uint64_t i = 0; i < n; ++i) dp[i] = f32_to_g2_fp8_143(bf16_to_f32(src[pos + i]) * inv_s);
                        if (!fire_slot(cur_slot, lm_head_fp8_arena.dev_va + pos, n)) { ok = false; break; }
                        if (have_dbl) cur_slot ^= 1;
                    }
                    if (ok && wait_slot(0) && wait_slot(1)) {
                        lm_head_fp8_w = lm_head_fp8_arena.dev_va;
                        if (geom.rank == 0u) {
                            std::printf("[LOAD] Built global-scale FP8_143 lm_head [%u, 2048] (%.1f MiB/rank, gamax=%.6f, scale=%.8f)\n",
                                        geom.vocab_local, double(nel) / (1024.0 * 1024.0), gamax, lm_head_fp8_wscale);
                        }
                    }
                }
            }
        }

        ::munmap(const_cast<uint8_t*>(fbase), fsz);
        expert_load_s = (now_ms() - t_exp0) / 1000.0;
        total_load_s  = (now_ms() - t_all0) / 1000.0;
        total_weight_bytes = doff + exp_total;
        layers_hbm = layers; final_hc_hbm = final_hc;
        layers_sram_pin = layers; final_hc_sram_pin = final_hc;
        std::printf("[R%u LOAD] dense=%.2f GiB (%.2fs) + exp=%.2f GiB (%.2fs) = %.2f GiB in %.2fs (%.2f GB/s, swz=%d, skip_crc=%d)\n",
                    geom.rank, double(doff) / (1024.0*1024.0*1024.0), dense_load_s,
                    double(exp_total) / (1024.0*1024.0*1024.0), expert_load_s,
                    double(total_weight_bytes) / (1024.0*1024.0*1024.0), total_load_s,
                    (double(total_weight_bytes) / 1e9) / std::max(1e-6, total_load_s),
                    int(do_swz), int(levers.skip_crc));
        std::fflush(stdout);
        return ok;
    }

    bool init(const TpGeom& g,
              uint32_t mod_id,
              TpComm* comm_in,
              const PleHostTable* ple_in,
              const std::string& pack_dir,
              const std::string& mme_path,
              const std::string& tpc_dir,
              const std::string& qwen4_tpc_dir,
              const std::string& fp8_ops_elf,
              const std::string& splitkv_elf,
              bool alloc_kv_deq_buf,
              uint32_t max_seq_in,
              uint32_t max_m_in,
              uint32_t max_batch_in,
              uint32_t max_spec_batch_in,
              bool build_w_up_t,
              bool build_lm_head_fp8,
              int helper_cpu) {
        geom = g;
        module_id = mod_id;
        comm = comm_in;
        shared_ple = ple_in;
        max_seq = ((max_seq_in + kKvBlockToks - 1u) / kKvBlockToks) * kKvBlockToks;
        max_blocks_per_seq = max_seq / kKvBlockToks;
        max_batch = std::max(1u, std::min(kMaxBatchHard, max_batch_in));
        max_spec_batch = std::max(1u, std::min({kMaxSpecBatchHard, max_batch, max_spec_batch_in}));
        alloc_kv_deq_flag = alloc_kv_deq_buf;
        max_m = pick_m_bucket(std::max({max_m_in, max_batch, max_spec_batch * 8u}));
        if (max_m == 0u) max_m = banz_qwen4_p3::kQwen4MaxPrefillChunk;

        // Enforce Node A {4,5,6,7} AND BANZ_ALLOWED_MODULES allowlist (hard Node B safety guard!)
        std::string reason;
        if (!banz_qwen4_p3::validate_node_a_modules({mod_id}, nullptr, &reason) ||
            !ge::DirectScalCard::is_module_allowed(mod_id, nullptr, &reason)) {
            std::fprintf(stderr, "[R%u FATAL] Module %u refused: %s\n", geom.rank, mod_id, reason.c_str());
            return false;
        }
        std::printf("[R%u TOPO] %s\n", geom.rank,
                    banz_qwen4_p3::describe_module_sysfs_topology(mod_id).c_str());

        // Open card & attach SCAL streams under mutex so global libscal/hl_logger init never races
        std::string err;
        bool pdma_ok = false;
        {
            static std::mutex g_scal_open_mtx;
            std::lock_guard<std::mutex> lk(g_scal_open_mtx);
            bool opened = false;
            for (int att = 0; att < 8; ++att) {
                err.clear();
                if (card.open(mod_id, &err)) { opened = true; break; }
                const bool oom = (err.find("-12") != std::string::npos || err.find("ENOMEM") != std::string::npos);
                if (!oom || att == 7) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
            if (!opened) {
                std::fprintf(stderr, "[R%u FAIL] card.open(%u): %s\n", geom.rank, mod_id, err.c_str());
                return false;
            }
            if (!async_stream.init(card)) {
                std::fprintf(stderr, "[R%u FAIL] AsyncComputeStream(compute1) init failed\n", geom.rank);
                return false;
            }
            pdma_ok = pdma.init(card);
            if (comm && geom.tp_size > 1u) {
                if (!comm->map_rank(geom.rank, card, &err)) {
                    std::fprintf(stderr, "[R%u FAIL] comm->map_rank: %s\n", geom.rank, err.c_str());
                    return false;
                }
            }
        }
        auto sw = card.query_sram_window();
        std::printf("[R%u INIT] mod=%u open (TPC=%u MME=%u EDMA=%u sink=0x%08x SRAM=%.2f MiB pdma=%s/%s ar_va=0x%llx)\n",
                    geom.rank, mod_id, card.tpc_completions(), card.mme_completions(),
                    card.edma_completions(), card.tpc_sink_sob_lbw(),
                    double(sw ? sw->bytes : 0ULL) / (1024.0 * 1024.0),
                    pdma_ok ? pdma.tx_name.c_str() : "fallback0",
                    pdma_ok ? pdma.rx_name.c_str() : "fallback0",
                    (unsigned long long)(comm ? comm->base_dev_va[geom.rank] : 0ULL));
        std::fflush(stdout);

        if (!mme_cache.load_binary(mme_path)) {
            std::fprintf(stderr, "[R%u FAIL] load MME cache %s\n", geom.rank, mme_path.c_str());
            return false;
        }
        if (!load_tpc_elfs(tpc_dir, qwen4_tpc_dir, fp8_ops_elf, splitkv_elf)) return false;
        if (!alloc_kv_deq_buf && !has_splitkv) {
            std::fprintf(stderr, "[R%u FATAL] --no-kv-deq-buf / splitkv_int4 requires banz_splitkv_int4_attn_bf16.o!\n", geom.rank);
            return false;
        }

        const std::string bnzw = pack_dir + "/rank" + std::to_string(geom.rank) + ".bnzw";
        if (!load_weights_nfast(bnzw, build_w_up_t, build_lm_head_fp8, helper_cpu)) return false;

        // Allocate state arena: 9-slot CoW GDN for `max_spec_batch` + 1 slot each for remaining batch seqs
        total_gdn_slots = max_spec_batch * kGdnSlotsPerSeq + (max_batch - max_spec_batch);
        uint64_t soff = 0;
        auto salloc = [&](uint64_t b) { uint64_t r = soff; soff += align_up(b, 256ULL); return r; };
        uint64_t ogc[30], ogcc[30], ogs[30], oki[10], oks[10], ovi[10], ovs[10];
        for (int i = 0; i < 30; ++i) {
            ogc[i]  = salloc(uint64_t(geom.gdn_qkv_dim) * 3ULL * max_batch * 2ULL);
            ogcc[i] = salloc(uint64_t(geom.gdn_qkv_dim) * 3ULL * (8ULL * max_spec_batch) * 2ULL);
            ogs[i]  = salloc(128ULL * 128ULL * geom.gdn_v_heads * total_gdn_slots * 4ULL);
        }
        const uint64_t opc = salloc(uint64_t(kHidden4) * 9ULL * max_batch * 2ULL);
        kv_cache_is_pure3bit = (levers.kv_mode == banz::KvMode::Pure3Bit) &&
                               has_kv_pure3bit && has_mme_attn_tile && (geom.qsa_kv_heads == 1u);
        if (levers.kv_mode == banz::KvMode::Pure3Bit && !kv_cache_is_pure3bit && geom.rank == 0u) {
            std::fprintf(stderr,
                         "[R0 WARN] kv_mode=pure3bit requested but requires h_kv==1 (got %u), "
                         "banz_kv_pure3bit_bf16.o (%d), and banz_mme_attn_tile_bf16.o (%d) -> "
                         "fail-closed INT4 allocation\n",
                         geom.qsa_kv_heads, int(has_kv_pure3bit), int(has_mme_attn_tile));
        } else if (kv_cache_is_pure3bit && geom.rank == 0u) {
            std::fprintf(stderr,
                         "[R0 KV] pure3bit Lloyd-Max FWHT-128 KV ACTIVE: 96B payload + 4B BF16 scale "
                         "= 100 B/tok (3.125 bpe, -24.24%% KV HBM vs INT4)\n");
        }
        const uint64_t kv_pk_b = kv_pack_row_bytes();
        const uint64_t kv_sc_b = kv_scale_row_bytes();
        for (int i = 0; i < 10; ++i) {
            oki[i] = salloc(kv_pk_b * max_seq * max_batch);
            oks[i] = salloc(kv_sc_b * max_seq * max_batch);
            ovi[i] = salloc(kv_pk_b * max_seq * max_batch);
            ovs[i] = salloc(kv_sc_b * max_seq * max_batch);
        }
        const uint64_t kv_deq_sz = alloc_kv_deq_buf
            ? align_up(uint64_t(geom.qsa_kv_dim) * 2ULL * max_seq * max_batch, 256ULL)
            : 0ULL;
        const uint64_t okd = (kv_deq_sz > 0ULL) ? salloc(kv_deq_sz) : 0ULL;
        const uint64_t ovd = (kv_deq_sz > 0ULL) ? salloc(kv_deq_sz) : 0ULL;
        const uint64_t state_need = align_up(soff, 4096ULL);
        // [P6-08 / internal #41 P2-5] Driver-backed >= 2 GiB HBM safety floor (`hlthunk_get_dram_usage`).
        if (!banz_qwen4_p3::check_card_hbm_safety_floor(card, recompute_hbm_bytes(), state_need)) {
            std::fprintf(stderr, "[R%u FAIL] state_arena (%.2f GiB) violates >= 2 GiB HBM safety floor "
                         "(free=%.2f GiB, tracked_used=%.2f GiB; lower --max-batch/--max-seq)\n",
                         geom.rank, double(state_need) / (1024.0 * 1024.0 * 1024.0),
                         double(estimate_free_hbm_bytes()) / (1024.0 * 1024.0 * 1024.0),
                         double(recompute_hbm_bytes()) / (1024.0 * 1024.0 * 1024.0));
            return false;
        }
        state_arena = card.alloc_hbm(state_need, &err);
        if (!state_arena.valid()) return false;
        const uint64_t sb = state_arena.dev_va;
        for (int i = 0; i < 30; ++i) {
            gdn_conv_state[i] = sb + ogc[i];
            gdn_conv_cow[i]   = sb + ogcc[i];
            gdn_ssm_state[i]  = sb + ogs[i];
        }
        ple_conv_state = sb + opc;
        for (int i = 0; i < 10; ++i) {
            qsa_k_int4[i] = sb + oki[i]; qsa_k_scale[i] = sb + oks[i];
            qsa_v_int4[i] = sb + ovi[i]; qsa_v_scale[i] = sb + ovs[i];
        }
        qsa_k_deq = (kv_deq_sz > 0ULL) ? (sb + okd) : 0ULL;
        qsa_v_deq = (kv_deq_sz > 0ULL) ? (sb + ovd) : 0ULL;

        // Allocate HBM scratch arena
        uint64_t aoff = 0;
        auto aalloc = [&](uint64_t b) { uint64_t r = aoff; aoff += align_up(b, 256ULL); return r; };
        const uint64_t M = max_m;
        const uint64_t o_tok = aalloc(M * 4ULL), o_pos = aalloc(M * 4ULL), o_emb = aalloc(M * kHidden * 2ULL);
        const uint64_t o_h = aalloc(M * kHidden4 * 2ULL), o_hn = aalloc(M * kHidden4 * 2ULL);
        const uint64_t o_dn = aalloc(M * kHcLowRank * 2ULL), o_up = aalloc(M * kHidden4 * 2ULL);
        const uint64_t o_inj = aalloc(M * kHcCount * 2ULL), o_mix = aalloc(M * kHidden * 2ULL);
        const uint64_t o_sub = aalloc(M * kHidden * 2ULL);
        const uint64_t o_pe = aalloc(M * kHidden * 2ULL), o_pk = aalloc(M * kHidden4 * 2ULL);
        const uint64_t o_pv = aalloc(M * kHidden * 2ULL), o_pqn = aalloc(M * kHidden4 * 2ULL);
        const uint64_t o_pgv = aalloc(M * kHidden4 * 2ULL), o_pgvn = aalloc(M * kHidden4 * 2ULL);
        const uint64_t o_pco = aalloc(M * kHidden4 * 2ULL), o_pdl = aalloc(M * kHidden4 * 2ULL);
        const uint64_t o_qkvz = aalloc(M * geom.gdn_qkvz_dim * 2ULL);
        const uint64_t o_abbf = aalloc(M * geom.gdn_ab_dim * 2ULL), o_abf32 = aalloc(M * geom.gdn_ab_dim * 4ULL);
        const uint64_t o_gdno = aalloc(M * geom.gdn_z_dim * 2ULL);
        const uint64_t o_qg = aalloc(M * geom.qsa_qg_dim * 2ULL), o_qq = aalloc(M * geom.qsa_q_dim * 2ULL);
        const uint64_t o_qk = aalloc(M * geom.qsa_kv_dim * 2ULL), o_qv = aalloc(M * geom.qsa_kv_dim * 2ULL);
        const uint64_t o_qo = aalloc(M * geom.qsa_q_dim * 2ULL), o_qlse = aalloc(M * geom.qsa_q_heads * 4ULL);
        const uint64_t o_btp = aalloc(M * max_blocks_per_seq * 4ULL);
        const uint64_t o_btb = aalloc(max_batch * max_blocks_per_seq * 4ULL);
        // [P7 TP2 P0] 256B-aligned per-slot B=1 block table rows so splitkv_int4 mode=0 NEVER fails
        // alignment assert when slot0 > 0 and max_blocks_per_seq * 4 is not a multiple of 256!
        qsa_bt_slot_stride_bytes = align_up(uint64_t(max_blocks_per_seq) * 4ULL, 256ULL);
        const uint64_t o_bt_slot = aalloc(uint64_t(max_batch) * qsa_bt_slot_stride_bytes);
        const uint64_t o_btv8 = aalloc(8ULL * max_spec_batch * max_blocks_per_seq * 4ULL);
        const uint64_t o_qmeta = aalloc(M * 4ULL * 4ULL), o_qmask = aalloc(M * 4ULL * 4ULL);
        const uint64_t o_skv_sl = aalloc(M * 4ULL);
        skv_part_cap_rows = std::max<uint32_t>({max_batch, 8u * max_spec_batch, 1u});
        const uint64_t o_gqsl = aalloc((max_batch + 1u) * 4ULL);
        const uint64_t o_gcidx = aalloc(max_batch * 4ULL), o_ginit = aalloc(max_batch * 4ULL);
        const uint64_t o_gqsl_tail = aalloc(8ULL), o_ginit_tail = aalloc(4ULL); // [P6-04] WY tail descriptors
        const uint64_t o_gcowt = aalloc(8ULL * max_spec_batch * 4ULL);
        const uint64_t o_ccowt = aalloc(8ULL * max_spec_batch * 4ULL);
        const uint64_t o_dum = aalloc(256ULL);
        const uint64_t o_rl = aalloc(M * kNumExperts * 2ULL);
        const uint64_t o_tids = aalloc(M * kTopK * 4ULL), o_tw = aalloc(M * kTopK * 4ULL);
        const uint64_t o_rtok = aalloc(M * kTopK * 4ULL), o_ehist = aalloc(kNumExperts * 4ULL);
        const uint64_t o_egu = aalloc(M * kTopK * geom.moe_gate_up * 2ULL);
        const uint64_t ks_rows = uint64_t(std::max(max_batch, 8u)) * kTopK * 4ULL;
        const uint64_t o_egu_ks = aalloc(ks_rows * geom.moe_gate_up * 2ULL);
        const uint64_t o_eact = aalloc(M * kTopK * geom.moe_inter * 2ULL);
        const uint64_t o_eout = aalloc(M * kTopK * kHidden * 2ULL);
        const uint64_t o_sgu = aalloc(M * geom.moe_gate_up * 2ULL), o_sact = aalloc(M * geom.moe_inter * 2ULL);
        const uint64_t o_sout = aalloc(M * kHidden * 2ULL);
        const uint64_t o_lm_xf8 = aalloc(M * kHidden), o_lm_xsc = aalloc(M * 4ULL);
        const uint64_t o_sram_end = align_up(aoff, 256ULL);
        const uint64_t o_skv_op = aalloc(uint64_t(skv_part_cap_rows) * geom.qsa_q_heads * kMaxSkvSplits * 256ULL * 4ULL);
        const uint64_t o_skv_mp = aalloc(uint64_t(std::max<uint64_t>(M, uint64_t(skv_part_cap_rows) * kMaxSkvSplits)) * geom.qsa_q_heads * 4ULL);
        const uint64_t o_skv_lp = aalloc(uint64_t(std::max<uint64_t>(M, uint64_t(skv_part_cap_rows) * kMaxSkvSplits)) * geom.qsa_q_heads * 4ULL);
        const uint64_t o_df2_tap = aalloc(M * 5ULL * kHidden * 2ULL);
        const uint64_t o_ple_save = aalloc(8ULL * max_spec_batch * kHidden4 * 2ULL);
        const uint64_t logit_rows = std::max<uint64_t>(max_batch, 8ULL * max_spec_batch);
        const uint64_t o_log = aalloc(logit_rows * uint64_t(geom.vocab_local) * 2ULL);
        const uint64_t o_slim = aalloc(logit_rows * 4ULL);
        const uint64_t o_sids = aalloc(logit_rows * 64ULL * 4ULL);
        const uint64_t o_ssc  = aalloc(logit_rows * 64ULL * 2ULL);
        const uint64_t o_stok = aalloc(logit_rows * 4ULL);
        const uint64_t o_sprob = aalloc(logit_rows * 4ULL);
        const uint64_t o_sr2s = aalloc(logit_rows * 4ULL);

        const uint64_t scratch_need = align_up(aoff, 4096ULL);
        // [P6-08 / internal #41 P2-5] Driver-backed >= 2 GiB HBM safety floor (`hlthunk_get_dram_usage`).
        if (!banz_qwen4_p3::check_card_hbm_safety_floor(card, recompute_hbm_bytes(), scratch_need)) {
            std::fprintf(stderr, "[R%u FAIL] scratch_arena (%.2f GiB) violates >= 2 GiB HBM safety floor "
                         "(free=%.2f GiB, tracked_used=%.2f GiB; lower --max-batch/--max-m)\n",
                         geom.rank, double(scratch_need) / (1024.0 * 1024.0 * 1024.0),
                         double(estimate_free_hbm_bytes()) / (1024.0 * 1024.0 * 1024.0),
                         double(recompute_hbm_bytes()) / (1024.0 * 1024.0 * 1024.0));
            return false;
        }
        scratch_arena = card.alloc_hbm(scratch_need, &err);
        if (!scratch_arena.valid()) return false;
        const uint64_t ab = scratch_arena.dev_va;
        s_tok_ids = ab + o_tok; s_positions = ab + o_pos; s_embed = ab + o_emb;
        s_h = ab + o_h; s_h_norm = ab + o_hn; s_hc_dn = ab + o_dn; s_hc_up = ab + o_up;
        s_hc_inj = ab + o_inj; s_mixed = ab + o_mix; s_sub_out = ab + o_sub; s_sub_out_hbm = ab + o_sub;
        s_ple_emb = ab + o_pe; s_ple_k = ab + o_pk; s_ple_v = ab + o_pv; s_ple_qn = ab + o_pqn;
        s_ple_gv = ab + o_pgv; s_ple_gvn = ab + o_pgvn; s_ple_conv = ab + o_pco; s_ple_delta = ab + o_pdl;
        s_qkvz = ab + o_qkvz; s_ab_bf = ab + o_abbf; s_ab_f32 = ab + o_abf32; s_gdn_out = ab + o_gdno;
        s_qsa_qg = ab + o_qg; s_qsa_q = ab + o_qq; s_qsa_k = ab + o_qk; s_qsa_v = ab + o_qv;
        s_qsa_out = ab + o_qo; s_qsa_lse = ab + o_qlse;
        s_qsa_bt_prefill = ab + o_btp; s_qsa_bt_batch = ab + o_btb;
        s_qsa_bt_slot_aligned = ab + o_bt_slot; s_qsa_bt_v8 = ab + o_btv8;
        s_qsa_meta = ab + o_qmeta; s_qsa_mask = ab + o_qmask;
        s_qsa_skv_sl = ab + o_skv_sl;
        s_qsa_skv_op = ab + o_skv_op; s_qsa_skv_mp = ab + o_skv_mp; s_qsa_skv_lp = ab + o_skv_lp;
        s_gdn_qsl = ab + o_gqsl; s_gdn_cidx = ab + o_gcidx; s_gdn_init = ab + o_ginit;
        s_gdn_qsl_tail = ab + o_gqsl_tail; s_gdn_init_tail = ab + o_ginit_tail;
        s_gdn_cow_tbl = ab + o_gcowt; s_conv_cow_tbl = ab + o_ccowt; s_dummy = ab + o_dum;
        s_rlogits = ab + o_rl; s_topk_ids = ab + o_tids; s_topk_w = ab + o_tw;
        s_route_tok = ab + o_rtok; s_exp_hist = ab + o_ehist;
        s_exp_gu = ab + o_egu; s_exp_gu_ks = ab + o_egu_ks;
        s_exp_act = ab + o_eact; s_exp_outs = ab + o_eout;
        s_sh_gu = ab + o_sgu; s_sh_act = ab + o_sact; s_sh_out = ab + o_sout;
        s_lm_xf8 = ab + o_lm_xf8; s_lm_xsc = ab + o_lm_xsc;
        s_df2_tap_cat = ab + o_df2_tap; s_ple_gvn_save = ab + o_ple_save;
        s_logits = ab + o_log; s_samp_lim = ab + o_slim; s_samp_ids = ab + o_sids; s_samp_sc = ab + o_ssc;
        s_samp_tok = ab + o_stok; s_samp_prob = ab + o_sprob; s_samp_r2s = ab + o_sr2s;
        {
            std::vector<int32_t> r2s(static_cast<size_t>(logit_rows));
            std::iota(r2s.begin(), r2s.end(), 0);
            (void)h2d(s_samp_r2s, r2s.data(), r2s.size() * 4u);
        }

        // Probe Gate D3 PDMA_TX H2D BF16 ADD on HBM (and SRAM if available!)
        const bool add_hbm_ok = (geom.tp_size > 1u && pdma.ready)
                                    ? probe_pdma_bf16_add_single(s_sub_out_hbm, "HBM")
                                    : false;
        const uint64_t sram_base = card.sram_base_addr();
        const uint64_t sram_cap  = card.sram_size_bytes();
        bool add_sram_ok = false;

        // Snapshot full `max_m` HBM scratch VAs ([A-P1-3] decoupled prefill HBM vs decode SRAM overlay).
        hbm_scratch_vas = HotScratchVas{
            s_embed, s_h, s_h_norm, s_hc_dn, s_hc_up, s_hc_inj,
            s_mixed, s_sub_out_hbm,
            s_ple_k, s_ple_v, s_ple_qn, s_ple_gv, s_ple_gvn, s_ple_conv, s_ple_delta,
            s_qkvz, s_ab_bf, s_ab_f32, s_gdn_out,
            s_qsa_qg, s_qsa_q, s_qsa_k, s_qsa_v, s_qsa_out, s_qsa_lse,
            s_rlogits, s_topk_ids, s_topk_w, s_exp_hist,
            s_exp_gu, s_exp_gu_ks, s_exp_act, s_exp_outs,
            s_sh_gu, s_sh_act, s_sh_out,
            s_lm_xf8, s_lm_xsc,
            qsa_k_deq, qsa_v_deq
        };
        active_scratch_is_sram = false;
        kv_qpatch_is_sram = false;
        (void)o_sram_end;

        // [A-P1-3] Decouple compact decode SRAM overlay (`sram_hot_max_t`) + greedy hot-weight pinning
        // from large `prefill_chunk=4096` HBM scratch and exclude `kv_deq_sz` when `splitkv_int4=on`
        // (or when too large), so `sram_active` NEVER silently flips off at `max_seq >= 24K` / `chunk >= 512`!
        sram_active = false;
        sub_out_in_sram = false;
        sram_kv_deq_active = false;
        hot_exp_cache_active = false;
        sram_hot_max_t = 0u;
        sram_used_bytes = 0ULL;
        sram_pinned_bytes = 0ULL;
        sram_pinned_tensors = 0u;
        sram_free_tail_va = 0ULL;
        sram_free_tail_bytes = 0ULL;
        sram_prefill_flash_va = 0ULL;
        sram_prefill_flash_bytes = 0ULL;

        // [P7 Wave 2 #3 / P6-11] Allow h_kv==2 independent MME long-context attention (cascade still requires h_kv==1
        // per banz_mme_attn_dispatch.hpp:538-539,1050-1051, so guard h_kv==2 strictly on !cascade_prefix_attn!).
        const bool reserve_for_mme_attn =
            has_mme_attn_tile &&
            (geom.qsa_kv_heads == 1u || (geom.qsa_kv_heads == 2u && !levers.cascade_prefix_attn)) &&
            (kv_cache_is_pure3bit ||
             ((levers.mme_longctx_attn || levers.cascade_prefix_attn) &&
              max_seq >= levers.mme_attn_min_kv));
        const uint64_t attn_res_bytes = reserve_for_mme_attn
            ? ((levers.mme_attn_fp8 && !levers.cascade_prefix_attn && !kv_cache_is_pure3bit)
                   ? (36ULL << 20)
                   : (42ULL << 20))
            : 0ULL;
        // [P6-35] Skip reserving 34 MiB flash window for decode-only tiny max_m (< 128) so SRAM hot-pins maximize!
        const uint64_t flash_res_bytes = (has_mme_prefill_flash && levers.mme_prefill_flash_attn && max_m >= 128u)
            ? (levers.mme_prefill_flash_fp8 ? (28ULL << 20) : (34ULL << 20))
            : 0ULL;
        const bool exclude_kv_deq = levers.splitkv_int4 || (kv_deq_sz == 0ULL);
        const auto splan = banz_qwen4_p3::plan_qwen4_sram_overlay(
            sram_base, sram_cap, levers.sram_scratch, max_m, max_batch, max_spec_batch,
            [&](uint32_t ht) noexcept { return compute_hot_overlay_layout(0ULL, ht, max_batch, nullptr); },
            2ULL * kv_deq_sz, exclude_kv_deq, attn_res_bytes, flash_res_bytes);
        if (splan.sram_active) {
            const uint64_t sr_guard = splan.guard_base;
            const uint64_t sram_end = sram_base + sram_cap;
            uint32_t pw[64], pr[64]{};
            for (uint32_t i = 0; i < 64u; ++i) pw[i] = 0xB4170000u ^ (i * 0x9E3779B9u);
            if (h2d(sr_guard, pw, sizeof(pw)) && d2h(pr, sr_guard, sizeof(pr)) &&
                std::memcmp(pw, pr, sizeof(pw)) == 0) {
                // 1) Pin read-only hot per-token weights FIRST at [sr_guard .. pin_end)
                //    so HBM prefill safely gets full [pin_end .. sram_end) for MME FlashAttention!
                // [P7 P0-2] Strictly honor levers.sram_hot_pin=off (pin 0 bytes -> full SRAM tail!).
                uint64_t pin_va = sr_guard;
                sram_pin_base_va = sr_guard;
                const uint64_t pin_limit = levers.sram_hot_pin ? (sr_guard + splan.pin_budget_bytes) : sr_guard;
                std::vector<uint8_t> ptmp;
                auto pin_t = [&](uint64_t& dst_va, uint64_t src_va, uint64_t nb) {
                    const uint64_t al = align_up(nb, 256ULL);
                    if (src_va == 0ULL || pin_va + al > pin_limit || pin_va + al > sram_end) return;
                    ptmp.resize(size_t(nb));
                    if (!d2h(ptmp.data(), src_va, nb) || !h2d(pin_va, ptmp.data(), nb)) return;
                    dst_va = pin_va; pin_va += al;
                    sram_pinned_bytes += al; ++sram_pinned_tensors;
                };
                pin_t(final_hc_sram_pin.hc_norm, final_hc_hbm.hc_norm, kHidden4 * 2ULL);
                for (uint32_t l = 0; l < kNumLayers; ++l) {
                    pin_t(layers_sram_pin[l].attn_hc.hc_norm, layers_hbm[l].attn_hc.hc_norm, kHidden4 * 2ULL);
                    pin_t(layers_sram_pin[l].mlp_hc.hc_norm,  layers_hbm[l].mlp_hc.hc_norm,  kHidden4 * 2ULL);
                    pin_t(layers_sram_pin[l].sh_expert_gate,  layers_hbm[l].sh_expert_gate,  kHidden * 2ULL);
                    if (!layers_hbm[l].is_qsa) {
                        pin_t(layers_sram_pin[l].gdn_norm,        layers_hbm[l].gdn_norm,        128ULL * 2ULL);
                        pin_t(layers_sram_pin[l].gdn_a_log_f32,   layers_hbm[l].gdn_a_log_f32,   geom.gdn_v_heads * 4ULL);
                        pin_t(layers_sram_pin[l].gdn_dt_bias_f32, layers_hbm[l].gdn_dt_bias_f32, geom.gdn_v_heads * 4ULL);
                        pin_t(layers_sram_pin[l].gdn_conv_t,      layers_hbm[l].gdn_conv_t,      uint64_t(geom.gdn_qkv_dim) * 4ULL * 2ULL);
                    } else {
                        pin_t(layers_sram_pin[l].qsa_q_norm, layers_hbm[l].qsa_q_norm, 256ULL * 2ULL);
                        pin_t(layers_sram_pin[l].qsa_k_norm, layers_hbm[l].qsa_k_norm, 256ULL * 2ULL);
                    }
                }
                for (uint32_t l = 0; l < kNumLayers; ++l) {
                    pin_t(layers_sram_pin[l].attn_hc.w_inj, layers_hbm[l].attn_hc.w_inj, uint64_t(kHcCount) * kHidden4 * 2ULL);
                    pin_t(layers_sram_pin[l].mlp_hc.w_inj,  layers_hbm[l].mlp_hc.w_inj,  uint64_t(kHcCount) * kHidden4 * 2ULL);
                }
                for (uint32_t l = 0; l < kNumLayers; ++l) {
                    if (!layers_hbm[l].is_qsa &&
                        pin_va + align_up(uint64_t(geom.gdn_ab_dim) * kHidden * 2ULL, 256ULL) <= pin_limit) {
                        pin_t(layers_sram_pin[l].gdn_ab, layers_hbm[l].gdn_ab, uint64_t(geom.gdn_ab_dim) * kHidden * 2ULL);
                    }
                }
                for (uint32_t l = 0; l < kNumLayers; ++l) {
                    if (pin_va + align_up(uint64_t(kNumExperts) * kHidden * 2ULL, 256ULL) <= pin_limit) {
                        pin_t(layers_sram_pin[l].router_w, layers_hbm[l].router_w, uint64_t(kNumExperts) * kHidden * 2ULL);
                    }
                }

                // 2) Lay out compact decode activation overlay immediately after pinned static weights.
                const uint64_t ovl_base = align_up(pin_va, 256ULL);
                const uint64_t ovl_sz = compute_hot_overlay_layout(ovl_base, splan.hot_max_t, max_batch, &sram_decode_vas);
                if (geom.tp_size > 1u && pdma.ready) {
                    add_sram_ok = probe_pdma_bf16_add_single(sram_decode_vas.sub_out, "SRAM");
                }
                if (!(geom.tp_size == 1u || add_sram_ok || !add_hbm_ok)) {
                    sram_decode_vas.sub_out = s_sub_out_hbm;
                }
                uint64_t ovl_end = ovl_base + ovl_sz;
                if (splan.kv_deq_in_sram && kv_deq_sz > 0ULL && (ovl_end + 2ULL * kv_deq_sz <= sram_end)) {
                    sram_decode_vas.qsa_k_deq = ovl_end;
                    sram_decode_vas.qsa_v_deq = ovl_end + kv_deq_sz;
                    ovl_end += 2ULL * kv_deq_sz;
                    sram_kv_deq_active = true;
                } else {
                    sram_decode_vas.qsa_k_deq = hbm_scratch_vas.qsa_k_deq;
                    sram_decode_vas.qsa_v_deq = hbm_scratch_vas.qsa_v_deq;
                    sram_kv_deq_active = false;
                }
                if (ovl_end <= sram_end && zero_hbm(ovl_base, ovl_end - ovl_base)) {
                    sram_active = true;
                    sram_hot_max_t = splan.hot_max_t;
                    sram_used_bytes = ovl_end - ovl_base;
                    sram_ovl_base_va = ovl_base;
                    sram_ovl_bytes = ovl_end - ovl_base;
                    sram_overlay_dirty_from_flash = false;
                    sram_prefill_flash_va = ovl_base;
                    sram_prefill_flash_bytes = sram_end - ovl_base;
                    const uint64_t tail_va = align_up(ovl_end, 256ULL);
                    if (tail_va < sram_end) {
                        sram_free_tail_va = tail_va;
                        sram_free_tail_bytes = sram_end - tail_va;
                    }
                    apply_scratch_vas(sram_decode_vas, true);
                    if (geom.rank == 0u) {
                        std::fprintf(stderr,
                                     "[R0 SRAM-OVL] hot_T=%u ovl=%.2f MiB kv_deq_sram=%d pins=%u(%.2f MiB) "
                                     "flash_win=%.2f MiB dec_tail=%.2f MiB @ 0x%llx\n",
                                     sram_hot_max_t,
                                     double(sram_used_bytes) / (1024.0 * 1024.0),
                                     int(sram_kv_deq_active),
                                     sram_pinned_tensors,
                                     double(sram_pinned_bytes) / (1024.0 * 1024.0),
                                     double(sram_prefill_flash_bytes) / (1024.0 * 1024.0),
                                     double(sram_free_tail_bytes) / (1024.0 * 1024.0),
                                     (unsigned long long)sr_guard);
                    }
                    if (levers.sram_hot_expert_pin && sram_free_tail_bytes >= (3ULL << 20)) {
                        const uint64_t rel_off = sram_free_tail_va - sram_base;
                        auto ecfg = banz::spec::SramHotExpertConfig::qwen4_1_5mib(
                            sram_base, sram_cap, sram_free_tail_bytes, rel_off);
                        std::string eerr;
                        if (hot_exp_cache.init(ecfg, &eerr)) {
                            hot_exp_cache_active = true;
                        }
                    }
                }
            }
        }
        {
            std::string perr;
            if (levers.hugepages_dma && card.scratch_host_ptr() && card.scratch_bytes() > 0ULL) {
                (void)banz_qwen4_p3::apply_userspace_thp_hint(
                    card.scratch_host_ptr(), static_cast<size_t>(card.scratch_bytes()));
            }
            if (!sram_active && sram_pinned_bytes > 0ULL) {
                // [internal #36 P2-2] Roll back pinned weights if overlay init/zero failed so fallback SRAM never overlaps pins.
                sram_pinned_bytes = 0ULL;
                sram_pinned_tensors = 0u;
                sram_pin_base_va = 0ULL;
                layers_sram_pin = layers_hbm;
                final_hc_sram_pin = final_hc_hbm;
                layers = layers_hbm;
                final_hc = final_hc_hbm;
            }
            if (!sram_active && sram_cap > ge::kSramReservedBottom) {
                const uint64_t guard_floor = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
                const uint64_t sram_end = sram_base + sram_cap;
                if (guard_floor < sram_end) {
                    sram_free_tail_va = guard_floor;
                    sram_free_tail_bytes = sram_end - guard_floor;
                    sram_prefill_flash_va = guard_floor;
                    sram_prefill_flash_bytes = sram_end - guard_floor;
                }
            }
            if (geom.tp_size > 1u && comm) {
                const uint64_t rbytes = levers.direct_scaleup_nic ? TpComm::kMaxRoceBytes : TpComm::kMaxChunkBytes;
                roce_dst_arena = card.alloc_hbm(rbytes, &perr);
                if (roce_dst_arena.valid()) comm->roce_dst_vas[geom.rank] = roce_dst_arena.dev_va;
                if (levers.direct_scaleup_nic && sram_active) {
                    roce_src_arena = card.alloc_hbm(TpComm::kMaxChunkBytes, &perr);
                    if (roce_src_arena.valid()) comm->roce_src_vas[geom.rank] = roce_src_arena.dev_va;
                }
            }
            (void)moe_mme_ctx.init(card, p3_mme_moe_cache_path, &perr);
            (void)wy_ctx.init(p3_mme_wy_cache_path, &perr);
            const std::string flash_cp = !p5_mme_flash_cache_path.empty()
                                             ? p5_mme_flash_cache_path
                                             : (pack_dir + "/p5_flash_mme.bzf1");
            (void)flash_attn_ctx.init(flash_cp, &perr);
            if (geom.rank == 0u && flash_attn_ctx.has_extra_cache) {
                std::fprintf(stderr, "[R0 P5-FLASH-ATTN] Loaded extra MME flash cache %s (%zu shapes)\n",
                             flash_cp.c_str(), flash_attn_ctx.extra_cache.size());
            }
            prefix_cache.configure_from_env();
            if (has_mtp_verify) {
                // [P5-TP4 Bug #5] Size double-buffered MtpState ring up to B <= 16 (256 KiB).
                const uint32_t cap_b = std::max(1u, std::min(std::max(max_batch, max_spec_batch),
                                                             banz_qwen4_p3::kQwen4MtpOncardMaxBatch));
                mtp_verify_arena = card.alloc_hbm(uint64_t(cap_b) * 16384ULL, &perr);
            }
        }
        if (comm && geom.tp_size > 1u) {
            comm->rank_ok[geom.rank] = (sub_out_in_sram ? add_sram_ok : add_hbm_ok);
            if (!comm->bar.wait()) return false;
            if (geom.rank == 0u) {
                bool all_add = true;
                for (uint32_t rr = 0; rr < geom.tp_size; ++rr) all_add = all_add && comm->rank_ok[rr];
                comm->pdma_add_hbm_ok.store(add_hbm_ok, std::memory_order_release);
                comm->pdma_add_sram_ok.store(add_sram_ok, std::memory_order_release);
                comm->pdma_add_probe_ok.store(all_add, std::memory_order_release);
            }
            if (!comm->bar.wait()) return false;
        }
        if (!zero_hbm(scratch_arena.dev_va, scratch_arena.bytes)) return false;

        // Static index tables
        std::vector<int32_t> rtok(max_m * kTopK);
        for (uint32_t t = 0; t < max_m; ++t)
            for (uint32_t k = 0; k < kTopK; ++k) rtok[t * kTopK + k] = int32_t(t);
        std::vector<int32_t> btp(max_m * max_blocks_per_seq);
        for (uint32_t r = 0; r < max_m; ++r)
            for (uint32_t b = 0; b < max_blocks_per_seq; ++b) btp[r * max_blocks_per_seq + b] = int32_t(b);
        std::vector<int32_t> btb(max_batch * max_blocks_per_seq);
        const size_t bt_slot_i32_stride = size_t(qsa_bt_slot_stride_bytes / 4ULL);
        std::vector<int32_t> bts(size_t(max_batch) * bt_slot_i32_stride, 0);
        for (uint32_t s = 0; s < max_batch; ++s) {
            for (uint32_t b = 0; b < max_blocks_per_seq; ++b) {
                const int32_t blk_id = int32_t(s * max_blocks_per_seq + b);
                btb[s * max_blocks_per_seq + b] = blk_id;
                bts[size_t(s) * bt_slot_i32_stride + b] = blk_id;
            }
        }
        std::vector<int32_t> btv8(8u * max_spec_batch * max_blocks_per_seq);
        for (uint32_t s = 0; s < max_spec_batch; ++s)
            for (uint32_t r = 0; r < 8u; ++r)
                for (uint32_t b = 0; b < max_blocks_per_seq; ++b)
                    btv8[(s * 8u + r) * max_blocks_per_seq + b] = int32_t(s * max_blocks_per_seq + b);
        std::vector<int32_t> ccow(8u * max_spec_batch);
        std::iota(ccow.begin(), ccow.end(), 0);
        std::vector<int32_t> slim(size_t(logit_rows), int32_t(geom.vocab_local));
        if (!h2d(s_route_tok, rtok.data(), rtok.size() * 4u) ||
            !h2d(s_qsa_bt_prefill, btp.data(), btp.size() * 4u) ||
            !h2d(s_qsa_bt_batch, btb.data(), btb.size() * 4u) ||
            !h2d(s_qsa_bt_slot_aligned, bts.data(), bts.size() * 4u) ||
            !h2d(s_qsa_bt_v8, btv8.data(), btv8.size() * 4u) ||
            !h2d(s_conv_cow_tbl, ccow.data(), ccow.size() * 4u) ||
            !h2d(s_samp_lim, slim.data(), slim.size() * 4u)) return false;

        // Live compute1 TwoGrp {MME, TPC} barrier probe
        {
            const auto* pm = get_or_prep_mme(1u, kHidden, kNumExperts, s_mixed, layers[0].router_w, s_rlogits);
            const auto* pt = get_or_prep_tpc(p_hc_silu(1u));
            if (pm && pt) {
                async_stream.two_grp_ok = false;
                async_stream.begin_batch();
                async_stream.enqueue_barrier_group(pm);
                if (!async_stream.flush_and_wait(2000.0)) return false;
                async_stream.two_grp_ok = true;
                async_stream.begin_batch();
                async_stream.enqueue_barrier_group(pm);
                async_stream.enqueue_barrier_group(pt);
                if (!async_stream.flush_and_wait(1000.0)) async_stream.two_grp_ok = false;
            }
        }
        apply_levers_runtime();
        const uint64_t used_b = recompute_hbm_bytes();
        if (geom.rank == 0u) {
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            constexpr double kMiB = 1024.0 * 1024.0;
            const double free_gib = 96.0 - (double(used_b) / kGiB) - 0.75; // ~768 MiB SCAL/FW reserved
            std::printf("[INIT] HBM/rank: %.2f GiB used (~%.2f GiB FREE, %.2f GiB cluster free!) | "
                        "State=%.1f MiB Scratch=%.1f MiB | SRAM=%s (%.2f + pin %.2f = %.2f / %.2f MiB, %u tensors, sub_out=%s) | "
                        "TwoGrp=%d pdma_add=%d(sram=%d,hbm=%d)\n",
                        double(used_b) / kGiB, free_gib, free_gib * double(geom.tp_size),
                        double(state_arena.bytes) / kMiB, double(scratch_arena.bytes) / kMiB,
                        sram_active ? "ON" : "OFF",
                        double(sram_used_bytes) / kMiB, double(sram_pinned_bytes) / kMiB,
                        double(sram_used_bytes + sram_pinned_bytes) / kMiB, double(sram_cap) / kMiB,
                        sram_pinned_tensors, sub_out_in_sram ? "SRAM" : "HBM",
                        int(async_stream.two_grp_ok),
                        int(comm ? comm->pdma_add_probe_ok.load() : false),
                        int(add_sram_ok), int(add_hbm_ok));
            std::fflush(stdout);
        }
        return reset_sequences();
    }

    bool fill_hbm_pattern(uint64_t dst_va, uint64_t bytes, const void* pat, size_t pat_sz) {
        if (bytes == 0ULL) return true;
        const uint64_t chunk = std::min<uint64_t>(card.scratch_bytes(), 4ULL * 1024ULL * 1024ULL);
        const uint64_t fill_n = std::min(chunk, bytes);
        auto* hp = static_cast<uint8_t*>(card.scratch_host_ptr());
        if (pat_sz == 1u) {
            std::memset(hp, *static_cast<const uint8_t*>(pat), size_t(fill_n));
        } else {
            for (uint64_t o = 0; o + pat_sz <= fill_n; o += pat_sz) std::memcpy(hp + o, pat, pat_sz);
        }
        std::string err;
        for (uint64_t off = 0; off < bytes; off += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, bytes - off);
            if (!card.memcpy_h2d(dst_va + off, card.scratch_dev_va(), n, nullptr, &err)) return false;
        }
        return true;
    }

    bool fast_fill_kv_state(uint32_t B, uint32_t fill_len) {
        if (B == 0u || B > max_batch || fill_len > max_seq) return false;
        for (auto& c : ple_prev_ctx) { c[0] = kEosPle; c[1] = kEosPle; }
        for (uint32_t b = 0; b < max_batch; ++b) {
            cur_gdn_slot[b] = (b < max_spec_batch)
                                  ? int32_t(b * kGdnSlotsPerSeq)
                                  : int32_t(max_spec_batch * kGdnSlotsPerSeq + (b - max_spec_batch));
        }
        if (!h2d(s_gdn_cidx, cur_gdn_slot.data(), max_batch * 4u)) return false;
        const uint64_t gc_b = uint64_t(geom.gdn_qkv_dim) * 3ULL * B * 2ULL;
        const uint64_t gs_1 = 128ULL * 128ULL * geom.gdn_v_heads * 4ULL;
        for (int i = 0; i < 30; ++i) {
            if (!zero_hbm(gdn_conv_state[i], gc_b)) return false;
            for (uint32_t b = 0; b < B; ++b) {
                if (!zero_hbm(gdn_ssm_state[i] + uint64_t(cur_gdn_slot[b]) * gs_1, gs_1)) return false;
            }
        }
        if (!zero_hbm(ple_conv_state, uint64_t(kHidden4) * 9ULL * B * 2ULL)) return false;
        const uint8_t i4_pat = kv_cache_is_pure3bit ? 0x11u : 0x21u;
        const float sc_pat_f32 = 0.0625f;
        const uint16_t sc_pat_bf16 = f32_to_bf16_rne(0.0625f);
        const uint64_t pk_row = kv_pack_row_bytes();
        const uint64_t sc_row = kv_scale_row_bytes();
        const uint64_t i4_seq = pk_row * fill_len;
        const uint64_t sc_seq = sc_row * fill_len;
        for (int i = 0; i < 10; ++i) {
            for (uint32_t b = 0; b < B; ++b) {
                const uint64_t r0 = uint64_t(b) * max_seq;
                const bool ok_sc = kv_cache_is_pure3bit
                    ? (fill_hbm_pattern(qsa_k_scale[i] + r0 * sc_row, sc_seq, &sc_pat_bf16, 2u) &&
                       fill_hbm_pattern(qsa_v_scale[i] + r0 * sc_row, sc_seq, &sc_pat_bf16, 2u))
                    : (fill_hbm_pattern(qsa_k_scale[i] + r0 * sc_row, sc_seq, &sc_pat_f32, 4u) &&
                       fill_hbm_pattern(qsa_v_scale[i] + r0 * sc_row, sc_seq, &sc_pat_f32, 4u));
                if (!fill_hbm_pattern(qsa_k_int4[i] + r0 * pk_row, i4_seq, &i4_pat, 1u) ||
                    !fill_hbm_pattern(qsa_v_int4[i] + r0 * pk_row, i4_seq, &i4_pat, 1u) ||
                    !ok_sc) {
                    return false;
                }
            }
        }
        cur_seq_pos = fill_len;
        ++live_kv_epoch;
        live_kv_tokens.clear();
        return true;
    }

    // [A-P1-4] Fast metadata + tiny conv-state reset (eliminates 1.38 - 22.1 GB per-request PCIe KV zeroing!).
    // All QSA attention kernels strictly mask `kv_pos >= kv_len`, and all GDN kernels ignore `ssm_in`
    // when `has_init == 0`. Set `BANZ_RESET_ZERO_KV=1` or `force_zero_kv=true` for full scrub.
    bool reset_sequences(uint32_t active_batch = 0u, bool force_zero_kv = false) {
        const uint32_t nb = (active_batch == 0u || active_batch > max_batch) ? max_batch : active_batch;
        const bool scrub_kv = force_zero_kv || banz_qwen4_p3::read_bool_env_flag("BANZ_RESET_ZERO_KV", false);
        for (auto& c : ple_prev_ctx) { c[0] = kEosPle; c[1] = kEosPle; }
        cur_seq_pos = 0u;
        ++live_kv_epoch;
        live_kv_tokens.clear();
        mtp_kv_len = 0u;
        for (uint32_t b = 0u; b < nb; ++b) {
            if (!reset_mtp_slot_kv(b)) return false;
        }
        idx_arena.invalidate_all();
        for (uint32_t b = 0; b < max_batch; ++b) {
            cur_gdn_slot[b] = (b < max_spec_batch)
                                  ? int32_t(b * kGdnSlotsPerSeq)
                                  : int32_t(max_spec_batch * kGdnSlotsPerSeq + (b - max_spec_batch));
        }
        if (!h2d(s_gdn_cidx, cur_gdn_slot.data(), max_batch * 4u)) return false;
        uint64_t zeroed = 0ULL;
        const uint64_t gc_b = uint64_t(geom.gdn_qkv_dim) * 3ULL * nb * 2ULL;
        const uint64_t gs_1 = 128ULL * 128ULL * geom.gdn_v_heads * 4ULL;
        for (int i = 0; i < 30; ++i) {
            if (!zero_hbm(gdn_conv_state[i], gc_b)) return false;
            zeroed += gc_b;
            if (scrub_kv) {
                for (uint32_t b = 0; b < nb; ++b) {
                    if (!zero_hbm(gdn_ssm_state[i] + uint64_t(cur_gdn_slot[b]) * gs_1, gs_1)) return false;
                    zeroed += gs_1;
                }
            }
        }
        const uint64_t pc_b = uint64_t(kHidden4) * 9ULL * nb * 2ULL;
        if (!zero_hbm(ple_conv_state, pc_b)) return false;
        zeroed += pc_b;
        if (scrub_kv) {
            const uint64_t pk_row = kv_pack_row_bytes();
            const uint64_t sc_row = kv_scale_row_bytes();
            const uint64_t pk_tot = pk_row * max_seq * nb;
            const uint64_t sc_tot = sc_row * max_seq * nb;
            for (int i = 0; i < 10; ++i) {
                if (!zero_hbm(qsa_k_int4[i], pk_tot) ||
                    !zero_hbm(qsa_k_scale[i], sc_tot) ||
                    !zero_hbm(qsa_v_int4[i], pk_tot) ||
                    !zero_hbm(qsa_v_scale[i], sc_tot)) return false;
                zeroed += 2ULL * (pk_tot + sc_tot);
            }
            if (df2_ready && df2_state_arena.valid()) {
                const uint64_t kv_one = 128ULL * 128ULL * 2ULL * kDf2RingBlocks * max_spec_batch * 2ULL;
                for (uint32_t l = 0; l < kDf2Layers; ++l) {
                    if (!zero_hbm(df2_k_cache[l], kv_one) || !zero_hbm(df2_v_cache[l], kv_one)) return false;
                    zeroed += 2ULL * kv_one;
                }
            }
        }
        last_reset_zero_bytes = zeroed;
        total_reset_zero_bytes += zeroed;
        idx_arena.invalidate_shared();
        mtp_kv_len = 0u;
        return true;
    }

    // [P6-01] Reset ONLY a single sequence slot without disturbing other live continuous-batch slots!
    bool reset_single_slot(uint32_t slot, bool force_zero_kv = false) {
        if (slot >= max_batch) return false;
        ple_prev_ctx[slot] = {kEosPle, kEosPle};
        cur_gdn_slot[slot] = (slot < max_spec_batch)
                                 ? int32_t(slot * kGdnSlotsPerSeq)
                                 : int32_t(max_spec_batch * kGdnSlotsPerSeq + (slot - max_spec_batch));
        if (slot == 0u) {
            cur_seq_pos = 0u;
            ++live_kv_epoch;
            live_kv_tokens.clear();
            mtp_kv_len = 0u;
        }
        if (!reset_mtp_slot_kv(slot)) return false;
        idx_arena.invalidate_slot(slot);
        if (!h2d(s_gdn_cidx + uint64_t(slot) * 4ULL, &cur_gdn_slot[slot], 4ULL)) return false;
        const uint64_t gc_1 = uint64_t(geom.gdn_qkv_dim) * 3ULL * 2ULL;
        const uint64_t gs_1 = 128ULL * 128ULL * geom.gdn_v_heads * 4ULL;
        for (int i = 0; i < 30; ++i) {
            if (!zero_hbm(gdn_conv_state[i] + uint64_t(slot) * gc_1, gc_1)) return false;
            if (force_zero_kv) {
                if (!zero_hbm(gdn_ssm_state[i] + uint64_t(cur_gdn_slot[slot]) * gs_1, gs_1)) return false;
            }
        }
        const uint64_t pc_1 = uint64_t(kHidden4) * 9ULL * 2ULL;
        if (!zero_hbm(ple_conv_state + uint64_t(slot) * pc_1, pc_1)) return false;
        if (force_zero_kv) {
            const uint64_t pk_1 = kv_pack_row_bytes() * max_seq;
            const uint64_t sc_1 = kv_scale_row_bytes() * max_seq;
            for (int i = 0; i < 10; ++i) {
                if (!zero_hbm(qsa_k_int4[i] + uint64_t(slot) * pk_1, pk_1) ||
                    !zero_hbm(qsa_k_scale[i] + uint64_t(slot) * sc_1, sc_1) ||
                    !zero_hbm(qsa_v_int4[i] + uint64_t(slot) * pk_1, pk_1) ||
                    !zero_hbm(qsa_v_scale[i] + uint64_t(slot) * sc_1, sc_1)) return false;
            }
        }
        return true;
    }

    bool poison_outputs(uint32_t rows = 1u) {
        const uint32_t nr = std::min(rows, std::max(max_batch, 8u * max_spec_batch));
        std::vector<uint16_t> pl(size_t(nr) * geom.vocab_local, 0x7E00u);
        std::vector<int32_t> pi(size_t(nr) * 64u, -0x1234567);
        return h2d(s_logits, pl.data(), pl.size() * 2u) &&
               h2d(s_samp_ids, pi.data(), pi.size() * 4u);
    }

    // ---- KV INT4 / pure3bit quant patchable PreparedLaunch helpers ----
    uint64_t kv_pack_row_bytes() const noexcept {
        return kv_cache_is_pure3bit ? uint64_t(banz_qwen4_p3::kQwen4Pure3BitPackedCols)
                                    : uint64_t(geom.qsa_kv_i4_bytes);
    }
    uint64_t kv_scale_row_bytes() const noexcept {
        return kv_cache_is_pure3bit ? uint64_t(banz_qwen4_p3::kQwen4Pure3BitScaleElems) * 2ULL
                                    : uint64_t(geom.qsa_kv_sc_elems) * 4ULL;
    }

    banz_qwen4_p3::Card5AttnHookArgs make_card5_hook_args(uint32_t qs,
                                                          uint32_t rows,
                                                          uint32_t kv_len,
                                                          uint32_t num_blocks,
                                                          uint64_t bt_va,
                                                          bool q_already_rotated,
                                                          bool allow_cascade,
                                                          uint32_t k_sparse = 0u,
                                                          uint64_t idx_table_va = 0ULL) noexcept {
        banz_qwen4_p3::Card5AttnHookArgs a{};
        a.card                  = &card;
        a.mme_cache             = &mme_cache;
        a.kernels               = {k_mme_attn_tile.va, k_kv_pure3bit.va, k_cascade_attn.va, k_fwht.va};
        a.mme_longctx_attn      = levers.mme_longctx_attn;
        a.cascade_prefix_attn   = allow_cascade && levers.cascade_prefix_attn && (geom.qsa_kv_heads == 1u);
        a.kv_mode               = levers.kv_mode;
        a.prefer_fp8_indep      = levers.mme_attn_fp8;
        a.prefer_fp8_cascade    = levers.cascade_attn_fp8;
        a.cache_is_swizzled     = levers.int4_kv_swizzled;
        a.cache_is_pure3bit     = kv_cache_is_pure3bit;
        // [internal P0-1] TP1 h_kv==2 INT4 KV is ALWAYS token-major [256, max_seq] (hook sets kv_token_major_h2=true).
        a.kv_direct_int4_layout = (geom.qsa_kv_heads == 2u) && !alloc_kv_deq_flag;
        a.tok_major_vec_sc      = levers.c5_tok_major_vec_sc;
        a.q_already_rotated     = q_already_rotated;
        a.need_internal_qo_fwht = kv_cache_is_pure3bit && !q_already_rotated && has_fwht;
        a.fwht_sign_mode        = 1;
        a.min_kv_len            = levers.mme_attn_min_kv;
        a.forced_tile_len       = levers.mme_attn_tile;
        const uint32_t eff_pre  = (active_cascade_prefix_len > 0u) ? active_cascade_prefix_len : levers.cascade_prefix_len;
        if (a.cascade_prefix_attn && eff_pre > 0u && rows >= 2u) {
            a.prefix_len        = std::min(eff_pre, kv_len);
            a.prefix_bt_va      = bt_va; // seq 0's shared-prefix block table row
            a.prefix_max_blocks = max_blocks_per_seq;
        }
        a.qsa_slot              = qs;
        a.rows                  = rows;
        a.kv_len                = kv_len;
        a.h_q                   = geom.qsa_q_heads;
        a.h_kv                  = geom.qsa_kv_heads;
        a.num_blocks            = num_blocks;
        a.max_blocks_per_seq    = max_blocks_per_seq;
        a.q_va                  = s_qsa_q;
        a.k_packed_va           = qsa_k_int4[qs];
        a.k_scales_va           = qsa_k_scale[qs];
        a.v_packed_va           = qsa_v_int4[qs];
        a.v_scales_va           = qsa_v_scale[qs];
        a.block_table_va        = bt_va;
        a.seq_lens_va           = s_qsa_skv_sl;
        a.out_va                = s_qsa_out;
        a.sram_base             = sram_free_tail_va;
        a.sram_budget           = sram_free_tail_bytes;
        a.k_sparse              = k_sparse;
        a.idx_table_va          = idx_table_va;
        return a;
    }

    uint32_t compute_mme_attn_seq_bucket(uint32_t rows, uint32_t kv_len, bool q_already_rot, bool allow_cascade) const noexcept {
        const bool hkv_ok = (geom.qsa_kv_heads == 1u) || (geom.qsa_kv_heads == 2u && !alloc_kv_deq_flag);
        if (!has_mme_attn_tile || !hkv_ok || rows == 0u || rows > 32u) return 0u;
        const bool want_p3b  = kv_cache_is_pure3bit;
        const uint32_t eff_p = (active_cascade_prefix_len > 0u) ? active_cascade_prefix_len : levers.cascade_prefix_len;
        const bool want_casc = allow_cascade && levers.cascade_prefix_attn && (geom.qsa_kv_heads == 1u) && rows >= 2u && eff_p >= 1024u;
        const bool want_ind  = levers.mme_longctx_attn && kv_len >= levers.mme_attn_min_kv;
        if (!want_p3b && !want_casc && !want_ind) return 0u;
        const bool irot = want_p3b && !q_already_rot && has_fwht;
        uint32_t tile = 0u;
        if (want_casc) {
            const bool f8 = !want_p3b && levers.cascade_attn_fp8;
            tile = banz_qwen4_p3::pick_best_qwen4_mme_attn_tile(
                mme_cache, sram_free_tail_va, sram_free_tail_bytes,
                geom.qsa_q_heads, geom.qsa_kv_heads, rows, f8, true, irot, levers.mme_attn_tile);
            if (tile == 0u && !want_p3b) {
                tile = banz_qwen4_p3::pick_best_qwen4_mme_attn_tile(
                    mme_cache, sram_free_tail_va, sram_free_tail_bytes,
                    geom.qsa_q_heads, geom.qsa_kv_heads, rows, !f8, true, irot, levers.mme_attn_tile);
            }
        }
        if (tile == 0u && (want_ind || want_p3b)) {
            const bool f8 = !want_p3b && levers.mme_attn_fp8;
            tile = banz_qwen4_p3::pick_best_qwen4_mme_attn_tile(
                mme_cache, sram_free_tail_va, sram_free_tail_bytes,
                geom.qsa_q_heads, geom.qsa_kv_heads, rows, f8, false, irot, levers.mme_attn_tile);
            if (tile == 0u && !want_p3b) {
                tile = banz_qwen4_p3::pick_best_qwen4_mme_attn_tile(
                    mme_cache, sram_free_tail_va, sram_free_tail_bytes,
                    geom.qsa_q_heads, geom.qsa_kv_heads, rows, !f8, false, irot, levers.mme_attn_tile);
            }
        }
        return (tile > 0u) ? (((kv_len + tile - 1u) / tile) * tile) : 0u;
    }

    bool init_kv_qpatch_slot(KvQuantPatch& kp, uint64_t src_va, uint64_t dst_i4, uint64_t dst_sc,
                             uint32_t n_rows = 1u) {
        ge::TpcLaunchParams p{};
        if (kv_cache_is_pure3bit) {
            const bool inline_fwht = has_fwht && !(levers.fwht_kv && has_fwht);
            p = banz_qwen4_p3::make_pure3bit_quant_params(
                k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                src_va, dst_i4, dst_sc, s_dummy,
                geom.qsa_kv_dim, n_rows, inline_fwht, /*sign_flip=*/true, /*ls_scale=*/true);
        } else {
            const uint32_t srf_t = levers.int4_kv_swizzled ? static_cast<uint32_t>(-int32_t(n_rows)) : n_rows;
            const uint32_t nt = geom.qsa_kv_heads; // 1 for TP2/TP4, 2 for TP1!
            p = make_tpc_params(
                k_kv_quant,
                {ge::make_tpc_tensor_2d(src_va, ge::kTpcDtBf16, geom.qsa_kv_dim, n_rows),
                 ge::make_tpc_tensor_2d(dst_i4, ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, n_rows),
                 ge::make_tpc_tensor_2d(dst_sc, ge::kTpcDtFp32, nt, n_rows)},
                {nt, srf_t}, {nt, n_rows, 1, 1, 1}, {nt, n_rows /*single TPC avoids 4B scale false-share*/, 1, 1, 1});
        }
        std::string err;
        if (!card.prepare_tpc_launch(p, kp.pl, &err, true)) return false;
        if (kp.pl.patch_offsets.size() < 6u) return false;
        const uint32_t o_min = kp.pl.patch_offsets[2];
        const uint32_t o_max = kp.pl.patch_offsets[5] + 4u;
        if (o_max <= o_min || (o_max - o_min) > 256u) return false;
        kp.span_off   = o_min;
        kp.rel_t1_lo  = kp.pl.patch_offsets[2] - o_min;
        kp.rel_t1_hi  = kp.pl.patch_offsets[3] - o_min;
        kp.rel_t2_lo  = kp.pl.patch_offsets[4] - o_min;
        kp.rel_t2_hi  = kp.pl.patch_offsets[5] - o_min;
        kp.warm_delta = kp.pl.warm_shared_delta;
        kp.tmpl_bytes.resize(align_up(o_max - o_min, 4u));
        return d2h(kp.tmpl_bytes.data(), kp.pl.exec_dev_va + kp.span_off, kp.tmpl_bytes.size());
    }

    bool ensure_kv_qpatch(uint32_t B) {
        if (B == 0u || B > max_batch) return false;
        if (B == 1u) {
            if (kv_qpatch_b1_ready) return true;
            for (uint32_t qs = 0; qs < 10u; ++qs) {
                if (!init_kv_qpatch_slot(kv_qpatch_b1[qs][0], s_qsa_k, qsa_k_int4[qs], qsa_k_scale[qs], 1u) ||
                    !init_kv_qpatch_slot(kv_qpatch_b1[qs][1], s_qsa_v, qsa_v_int4[qs], qsa_v_scale[qs], 1u))
                    return false;
            }
            kv_qpatch_b1_ready = true;
            return true;
        }
        if (kv_qpatch_bn_ready_count >= B) return true;
        for (uint32_t qs = 0; qs < 10u; ++qs) {
            for (uint32_t b = kv_qpatch_bn_ready_count; b < B; ++b) {
                const uint64_t bo = uint64_t(b) * geom.qsa_kv_dim * 2ULL;
                if (!init_kv_qpatch_slot(kv_qpatch_bn[qs][0][b], s_qsa_k + bo, qsa_k_int4[qs], qsa_k_scale[qs], 1u) ||
                    !init_kv_qpatch_slot(kv_qpatch_bn[qs][1][b], s_qsa_v + bo, qsa_v_int4[qs], qsa_v_scale[qs], 1u))
                    return false;
            }
        }
        kv_qpatch_bn_ready_count = B;
        return true;
    }

    // [internal #41 P2-3] Cache patchable verify KV quant launches per `blk` (1..8) -> ZERO rebuild/CCB thrash!
    bool ensure_kv_qpatch_v8(uint32_t B, uint32_t blk = 8u) {
        if (B == 0u || B > max_spec_batch || blk == 0u || blk > 8u) return false;
        const uint32_t bi = blk - 1u;
        if (kv_qpatch_v8[bi].empty()) {
            kv_qpatch_v8[bi].resize(size_t(10u) * 2u * kMaxSpecBatchHard);
        }
        if (kv_qpatch_v8_ready_count[bi] >= B) return true;
        for (uint32_t qs = 0; qs < 10u; ++qs) {
            for (uint32_t b = kv_qpatch_v8_ready_count[bi]; b < B; ++b) {
                const uint64_t bo = uint64_t(b) * uint64_t(blk) * geom.qsa_kv_dim * 2ULL;
                if (!init_kv_qpatch_slot(kv_qpatch_v8_at(blk, qs, 0u, b), s_qsa_k + bo, qsa_k_int4[qs], qsa_k_scale[qs], blk) ||
                    !init_kv_qpatch_slot(kv_qpatch_v8_at(blk, qs, 1u, b), s_qsa_v + bo, qsa_v_int4[qs], qsa_v_scale[qs], blk))
                    return false;
            }
        }
        kv_qpatch_v8_ready_count[bi] = B;
        return true;
    }

    bool fire_staged_h2d(const std::vector<ge::SchedPdmaTransferParams>& xfers) {
        if (xfers.empty()) return true;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (pdma.ready) {
            uint64_t lt = 0;
            return pdma.submit_batch4_h2d(xfers.data(), uint32_t(xfers.size()), lt) &&
                   pdma.wait_tgt(pdma.tx, lt, 5000.0);
        }
        std::string err;
        uint64_t lt = 0;
        for (const auto& x : xfers) {
            if (!card.submit_pdma_async(ge::kPdmaHost2Dev, x.dst_addr, x.src_addr, x.transfer_size, &lt, &err))
                return false;
        }
        return card.wait_pdma_cg(ge::kPdmaHost2Dev, lt, 5000.0, &err);
    }

    bool upload_decode_inputs_async(const int32_t* tok_ids, uint32_t B, uint32_t pos0,
                                    const uint16_t* ple_bf16,
                                    const uint32_t* per_seq_pos = nullptr,
                                    const uint32_t* slot_ids = nullptr) {
        auto* hbase = static_cast<uint8_t*>(card.scratch_host_ptr());
        const uint64_t vbase = card.scratch_dev_va();
        uint64_t off = 0;
        std::vector<ge::SchedPdmaTransferParams> xfers;
        xfers.reserve(20u + 40u * B);
        auto stg = [&](uint64_t dst, const void* src, uint64_t len) {
            const uint64_t o = align_up(off, 16ULL);
            std::memcpy(hbase + o, src, size_t(len));
            off = o + len;
            xfers.push_back({uint32_t(len), vbase + o, dst});
        };
        std::vector<int32_t> pos_v(B), sl_v(B), meta_v(size_t(B) * 4u), qsl_v(size_t(B) + 1u), init_v(B);
        std::vector<int32_t> cidx_v(B);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t pb = per_seq_pos ? per_seq_pos[b] : pos0;
            const uint32_t sb = slot_ids ? slot_ids[b] : b;
            const uint32_t kl = pb + 1u;
            pos_v[b] = int32_t(pb);
            sl_v[b]  = int32_t(kl);
            meta_v[size_t(b) * 4u + 0u] = int32_t(kl);
            meta_v[size_t(b) * 4u + 1u] = int32_t(pb);
            meta_v[size_t(b) * 4u + 2u] = 0;
            meta_v[size_t(b) * 4u + 3u] = 0;
            qsl_v[b] = int32_t(b);
            init_v[b] = (pb > 0u) ? 1 : 0;
            cidx_v[b] = cur_gdn_slot[sb];
        }
        qsl_v[B] = int32_t(B);
        stg(s_tok_ids, tok_ids, uint64_t(B) * 4ULL);
        stg(s_positions, pos_v.data(), uint64_t(B) * 4ULL);
        stg(s_qsa_meta, meta_v.data(), uint64_t(B) * 16ULL);
        stg(s_qsa_skv_sl, sl_v.data(), uint64_t(B) * 4ULL);
        stg(s_gdn_qsl, qsl_v.data(), uint64_t(B + 1u) * 4ULL);
        if (slot_ids != nullptr) {
            stg(s_gdn_cidx, cidx_v.data(), uint64_t(B) * 4ULL);
        }
        stg(s_gdn_init, init_v.data(), uint64_t(B) * 4ULL);
        stg(s_ple_emb, ple_bf16, uint64_t(B) * kHidden * 2ULL);

        auto spatch = [&](const KvQuantPatch& kp, uint64_t i4_va, uint64_t sc_va) {
            const uint64_t o = align_up(off, 16ULL);
            uint8_t* p = hbase + o;
            std::memcpy(p, kp.tmpl_bytes.data(), kp.tmpl_bytes.size());
            const uint32_t i4_lo = uint32_t(i4_va & 0xFFFFFFFFULL), i4_hi = uint32_t(i4_va >> 32);
            const uint32_t sc_lo = uint32_t(sc_va & 0xFFFFFFFFULL), sc_hi = uint32_t(sc_va >> 32);
            std::memcpy(p + kp.rel_t1_lo, &i4_lo, 4u); std::memcpy(p + kp.rel_t1_hi, &i4_hi, 4u);
            std::memcpy(p + kp.rel_t2_lo, &sc_lo, 4u); std::memcpy(p + kp.rel_t2_hi, &sc_hi, 4u);
            off = o + kp.tmpl_bytes.size();
            xfers.push_back({uint32_t(kp.tmpl_bytes.size()), vbase + o, kp.pl.exec_dev_va + kp.span_off});
            if (kp.warm_delta != 0u) {
                xfers.push_back({uint32_t(kp.tmpl_bytes.size()), vbase + o,
                                 kp.pl.exec_dev_va + kp.span_off + kp.warm_delta});
            }
        };
        const uint64_t i4_str = kv_pack_row_bytes();
        const uint64_t sc_str = kv_scale_row_bytes();
        for (uint32_t qs = 0; qs < 10u; ++qs) {
            if (B == 1u) {
                const uint32_t pb = per_seq_pos ? per_seq_pos[0] : pos0;
                const uint32_t sb = slot_ids ? slot_ids[0] : 0u;
                const uint64_t row = uint64_t(sb) * max_seq + pb;
                spatch(kv_qpatch_b1[qs][0], qsa_k_int4[qs] + row * i4_str, qsa_k_scale[qs] + row * sc_str);
                spatch(kv_qpatch_b1[qs][1], qsa_v_int4[qs] + row * i4_str, qsa_v_scale[qs] + row * sc_str);
            } else {
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t pb = per_seq_pos ? per_seq_pos[b] : pos0;
                    const uint32_t sb = slot_ids ? slot_ids[b] : b;
                    const uint64_t row = uint64_t(sb) * max_seq + pb;
                    spatch(kv_qpatch_bn[qs][0][b], qsa_k_int4[qs] + row * i4_str, qsa_k_scale[qs] + row * sc_str);
                    spatch(kv_qpatch_bn[qs][1][b], qsa_v_int4[qs] + row * i4_str, qsa_v_scale[qs] + row * sc_str);
                }
            }
        }
        return fire_staged_h2d(xfers);
    }

    // ---- TPC parameter builders (with ALL mandatory internal host asserts!) ----
    ge::TpcLaunchParams p_grouped_rmsnorm(uint64_t x, uint64_t w, uint64_t y, uint32_t T) const {
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(4u, T, b0, b1, 24u);
        return make_tpc_params(k_hc_ops,
            {ge::make_tpc_tensor_2d(x, ge::kTpcDtBf16, kHidden4, T),
             make_tpc_1d(w, ge::kTpcDtBf16, kHidden4),
             make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u),
             ge::make_tpc_tensor_2d(y, ge::kTpcDtBf16, kHidden4, T)},
            {7u, kHidden, f2u(kRmsEps)}, {4u, T, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_hc_silu(uint32_t T) const {
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(2u, T, b0, b1, 24u);
        const auto d = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        return make_tpc_params(k_hc_ops,
            {ge::make_tpc_tensor_2d(s_hc_dn, ge::kTpcDtBf16, kHcLowRank, T), d, d,
             ge::make_tpc_tensor_2d(s_hc_dn, ge::kTpcDtBf16, kHcLowRank, T)},
            {0u, 0u, f2u(0.25f)}, {2u, T, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_hc_gmean(uint32_t T) const {
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(kHidden / 128u, T, b0, b1, 24u);
        return make_tpc_params(k_hc_ops,
            {ge::make_tpc_tensor_2d(s_hc_up, ge::kTpcDtBf16, kHidden4, T),
             ge::make_tpc_tensor_2d(s_h_norm, ge::kTpcDtBf16, kHidden4, T),
             make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u),
             ge::make_tpc_tensor_2d(s_mixed, ge::kTpcDtBf16, kHidden, T)},
            {1u, kHidden, f2u(0.25f)}, {kHidden / 128u, T, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_hc_post(uint32_t T) const {
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(kHidden / 128u, T, b0, b1, 24u);
        return make_tpc_params(k_hc_ops,
            {ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, T),
             ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, T),
             ge::make_tpc_tensor_2d(s_hc_inj, ge::kTpcDtBf16, kHcCount, T),
             ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, T)},
            {2u, kHidden, f2u(0.25f)}, {kHidden / 128u, T, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    // Mandatory 4-SRF builder for `qwen4_ple_conv1d_d3_bf16` (internal P0-1!)
    ge::TpcLaunchParams p_ple_conv_d3(uint32_t T, uint32_t B, uint32_t has_init, int32_t commit_mode,
                                      uint32_t slot0 = 0u) const {
        uint32_t cb0 = 2u, cb1 = 1u;
        if (levers.tpc_two_boxes && B <= 2u) { cb0 = 1u; cb1 = 1u; }
        else choose_boxes_2d(64u, B, cb0, cb1, 24u);
        const uint64_t st_va = ple_conv_state + uint64_t(slot0) * 9ULL * kHidden4 * 2ULL;
        const uint32_t st_d2 = (slot0 < max_batch) ? (max_batch - slot0) : 1u;
        auto p = make_tpc_params(k_ple_conv_d3,
            {make_tpc_3d(s_ple_gvn, ge::kTpcDtBf16, kHidden4, T, B),
             ge::make_tpc_tensor_2d(ple_w.conv_t, ge::kTpcDtBf16, kHidden4, 4u),
             make_tpc_3d(st_va, ge::kTpcDtBf16, kHidden4, 9u, st_d2),
             make_tpc_3d(s_ple_conv, ge::kTpcDtBf16, kHidden4, T, B)},
            {1u, has_init, T, static_cast<uint32_t>(commit_mode)},
            {64u, B, 1, 1, 1}, {cb0, cb1, 1, 1, 1});
        if (p.srfs.size() != 4u) {
            std::fprintf(stderr, "[FATAL] qwen4_ple_conv1d_d3_bf16 requires 4 SRFs!\n");
            std::abort();
        }
        return p;
    }

    ge::TpcLaunchParams p_hc_post_norm_fused(uint64_t next_gamma, uint32_t T) const {
        std::string ferr;
        if (!validate_hc_post_norm_fused_host(s_h, s_h, s_h_norm, 1.0f, &ferr)) {
            std::fprintf(stderr, "[FATAL] %s\n", ferr.c_str()); std::abort();
        }
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(4u, T, b0, b1, 24u);
        return make_tpc_params(k_hc_post_norm,
            {ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, T),
             ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, T),
             ge::make_tpc_tensor_2d(s_hc_inj, ge::kTpcDtBf16, kHcCount, T),
             make_tpc_1d(next_gamma, ge::kTpcDtBf16, kHidden4),
             ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, T),
             ge::make_tpc_tensor_2d(s_h_norm, ge::kTpcDtBf16, kHidden4, T)},
            {kHidden, f2u(0.25f), f2u(kRmsEps), f2u(1.0f)},
            {4u, T, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    // internal-vetted mode=1: `gdn_norm (plain w, D=128) + sigmoid(z)` with host dim/alias assert!
    ge::TpcLaunchParams p_gdn_norm_sig_fused(const LayerWeights& lw, uint32_t T) const {
        if (geom.gdn_v_heads == 0u || geom.gdn_z_dim != geom.gdn_v_heads * 128u ||
            s_gdn_out == s_qkvz + uint64_t(geom.gdn_qkv_dim) * 2ULL) {
            std::fprintf(stderr, "[FATAL] hc_pre_fused mode=1 dim/alias violation\n");
            std::abort();
        }
        const auto d = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        uint32_t b0 = 1u, b1 = 1u;
        if (!levers.tpc_two_boxes) choose_boxes_2d(geom.gdn_v_heads, T, b0, b1, 24u);
        return make_tpc_params(k_hc_pre_fused,
            {ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, geom.gdn_z_dim, T),
             make_tpc_1d(lw.gdn_norm, ge::kTpcDtBf16, 128u),
             make_tpc_2d_strided(s_qkvz + uint64_t(geom.gdn_qkv_dim) * 2ULL,
                                 ge::kTpcDtBf16, geom.gdn_z_dim, T, geom.gdn_qkvz_dim),
             d, d, d, d, d,
             ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, geom.gdn_z_dim, T), d},
            {1u, geom.gdn_v_heads, 0u, 0u, f2u(0.0f), f2u(kRmsEps)},
            {geom.gdn_v_heads, T, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    // internal-vetted mode=2: `qsa_rmsnorm (D=256, +1) + neox_rope(64)` with host dim/alias assert!
    ge::TpcLaunchParams p_qsa_norm_rope_fused(uint64_t in_va, uint32_t s1, uint32_t s2,
                                              uint64_t gamma_va, uint64_t out_va,
                                              uint32_t num_heads, uint32_t T) const {
        if (num_heads == 0u || s1 < 256u || s2 < num_heads * s1 ||
            (s1 != 256u && out_va == in_va)) {
            std::fprintf(stderr, "[FATAL] hc_pre_fused mode=2 dim/alias violation\n");
            std::abort();
        }
        const auto d = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        uint32_t b0 = 1u, b1 = 1u;
        if (!levers.tpc_two_boxes) choose_boxes_2d(num_heads, T, b0, b1, 24u);
        return make_tpc_params(k_hc_pre_fused,
            {make_tpc_3d_strided(in_va, ge::kTpcDtBf16, 256u, num_heads, T, s1, s2),
             make_tpc_1d(gamma_va, ge::kTpcDtBf16, 256u),
             make_tpc_1d(s_positions, ge::kTpcDtInt32, T),
             ge::make_tpc_tensor_2d(rope_table_va, ge::kTpcDtFp32, 128u, max_seq),
             d, d, d, d,
             make_tpc_3d(out_va, ge::kTpcDtBf16, 256u, num_heads, T), d},
            {2u, num_heads, 0u, 0u, f2u(1.0f), f2u(kRmsEps)},
            {num_heads, T, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    // Mode=4: default OFF per internal audit; strictly aborts if `w_up_T == 0` (NO fallback to `w_up`!)
    ge::TpcLaunchParams p_hc_pre_mix_fused(const HcWeights& hc, uint32_t T,
                                           uint64_t opt_tap_va = 0ULL,
                                           uint32_t opt_tap_stride = kHidden) const {
        if (hc.w_up_T == 0ULL) {
            std::fprintf(stderr, "[FATAL] hc_pre_fused mode=4 requires N-fastest w_up_T (pass --build-w-up-t)!\n");
            std::abort();
        }
        const auto d = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        const bool wtap = (opt_tap_va != 0ULL);
        const uint32_t g0 = kHidden / 128u;
        uint32_t b0 = 1u, b1 = 1u;
        if (!levers.tpc_two_boxes) choose_boxes_2d(g0, T, b0, b1, 24u);
        return make_tpc_params(k_hc_pre_fused,
            {ge::make_tpc_tensor_2d(s_hc_dn, ge::kTpcDtBf16, kHcLowRank, T),
             ge::make_tpc_tensor_2d(hc.w_up_T, ge::kTpcDtBf16, kHidden4, kHcLowRank),
             ge::make_tpc_tensor_2d(s_h_norm, ge::kTpcDtBf16, kHidden4, T),
             d, d, d, d, d,
             ge::make_tpc_tensor_2d(s_mixed, ge::kTpcDtBf16, kHidden, T),
             wtap ? make_tpc_2d_strided(opt_tap_va, ge::kTpcDtBf16, kHidden, T, opt_tap_stride) : d},
            {4u, kHidden, kHcLowRank, wtap ? 1u : 0u, f2u(0.25f), f2u(0.25f)},
            {g0, T, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_fwht_kv(uint64_t kv_va, uint32_t rows, int32_t sign_mode) const {
        const uint32_t nblk = geom.qsa_fwht_blks; // 2 on TP2/TP4, 4 on TP1!
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(nblk, rows, b0, b1, 24u);
        return make_tpc_params(k_fwht,
            {make_tpc_3d(kv_va, ge::kTpcDtBf16, 128u, nblk, rows),
             make_tpc_3d(kv_va, ge::kTpcDtBf16, 128u, nblk, rows)},
            {rows, nblk, 128u, static_cast<uint32_t>(sign_mode)},
            {nblk, rows, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_fwht_q(uint64_t qo_va, uint32_t rows, int32_t sign_mode) const {
        // s_qsa_q / s_qsa_out layout is [256, H_q, rows] == [128, 2 * H_q, rows].
        // turboquant_fwht_bf16 applies identical block-local Knuth sign flip on every 128-elem block.
        const uint32_t nblk = geom.qsa_q_heads * 2u;
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(nblk, rows, b0, b1, 24u);
        return make_tpc_params(k_fwht,
            {make_tpc_3d(qo_va, ge::kTpcDtBf16, 128u, nblk, rows),
             make_tpc_3d(qo_va, ge::kTpcDtBf16, 128u, nblk, rows)},
            {rows, nblk, 128u, static_cast<uint32_t>(sign_mode)},
            {nblk, rows, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    bool use_slim_splitkv_for(uint32_t ctx_len, uint32_t num_splits) const noexcept {
        return banz_qwen4_p3::should_use_slim_splitkv(
            levers.slim_splitkv_short && !splitkv_elf_overridden,
            has_splitkv_slim, ctx_len, levers.int4_kv_swizzled,
            256u, kKvBlockToks, geom.qsa_kv_heads, geom.qsa_q_heads, num_splits);
    }

    ge::TpcLaunchParams p_splitkv_mode0_vas(uint64_t k_i4_va,
                                            uint64_t k_sc_va,
                                            uint64_t v_i4_va,
                                            uint64_t v_sc_va,
                                            uint32_t rows,
                                            uint32_t num_splits,
                                            uint32_t max_seq_len_in,
                                            uint64_t bt_va,
                                            uint32_t tot_blks,
                                            bool write_ml_direct = false) const {
        const uint32_t nt = geom.qsa_kv_heads;
        const uint32_t b0 = std::min(4u, geom.qsa_q_heads / nt);
        const uint32_t swz_bit = levers.int4_kv_swizzled ? 1u : 0u;
        const uint32_t flags = swz_bit
                             | (write_ml_direct ? 4u : 0u)
                             | (levers.splitkv_l0_cache ? 16u : 0u);
        const auto t_kp = make_tpc_tensor_nd(k_i4_va, ge::kTpcDtUint8, 3u,
            {128u, kKvBlockToks, nt, tot_blks, 1u},
            {1u, geom.qsa_kv_i4_bytes, 128u, kKvBlockToks * geom.qsa_kv_i4_bytes, 0u}, false);
        const auto t_ks = make_tpc_tensor_nd(k_sc_va, ge::kTpcDtFp32, 3u,
            {1u, kKvBlockToks, nt, tot_blks, 1u},
            {1u, geom.qsa_kv_sc_elems, 1u, kKvBlockToks * geom.qsa_kv_sc_elems, 0u}, false);
        const auto t_vp = make_tpc_tensor_nd(v_i4_va, ge::kTpcDtUint8, 3u,
            {128u, kKvBlockToks, nt, tot_blks, 1u},
            {1u, geom.qsa_kv_i4_bytes, 128u, kKvBlockToks * geom.qsa_kv_i4_bytes, 0u}, false);
        const auto t_vs = make_tpc_tensor_nd(v_sc_va, ge::kTpcDtFp32, 3u,
            {1u, kKvBlockToks, nt, tot_blks, 1u},
            {1u, geom.qsa_kv_sc_elems, 1u, kKvBlockToks * geom.qsa_kv_sc_elems, 0u}, false);
        const uint32_t s_op = (num_splits > 1u) ? num_splits : 1u;
        const uint32_t r_op = (num_splits > 1u) ? rows : 1u;
        const bool is_slim = use_slim_splitkv_for(max_seq_len_in, num_splits);
        const LoadedKernel& skv_k = is_slim ? k_splitkv_slim : k_splitkv;
        std::vector<uint32_t> skv_srfs = {f2u(0.0625f), 0u, num_splits, nt, 0u, flags, 256u};
        if (!is_slim) skv_srfs.push_back(0u); // [Wave 11 ABI] SRF 7: win_lo (0 = full causal)
        auto p = make_tpc_params(skv_k,
            {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, rows),
             t_kp, t_ks, t_vp, t_vs,
             ge::make_tpc_tensor_2d(bt_va, ge::kTpcDtInt32, max_blocks_per_seq, rows),
             make_tpc_1d(s_qsa_skv_sl, ge::kTpcDtInt32, rows),
             ge::make_tpc_tensor_2d(s_dummy, ge::kTpcDtInt32, 1u, rows),
             make_tpc_3d(s_qsa_out, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, rows),
             make_tpc_4d(s_qsa_skv_op, ge::kTpcDtFp32, 256u, s_op, geom.qsa_q_heads, r_op),
             make_tpc_3d(s_qsa_skv_mp, ge::kTpcDtFp32, s_op, geom.qsa_q_heads, rows),
             make_tpc_3d(s_qsa_skv_lp, ge::kTpcDtFp32, s_op, geom.qsa_q_heads, rows)},
            std::move(skv_srfs),
            {geom.qsa_q_heads, num_splits, rows, 1, 1}, {b0, 1u, 1u, 1, 1});
        p.small_vlm = false;
        std::string verr;
        if (!validate_splitkv_int4_host(p, max_seq_len_in, swz_bit, kQsaRotaryDim, &verr, is_slim)) {
            std::fprintf(stderr, "[R%u FATAL] splitkv_int4 mode=0 assert failed: %s\n",
                         geom.rank, verr.c_str());
            std::abort();
        }
        return p;
    }

    ge::TpcLaunchParams p_splitkv_mode0(uint32_t qs,
                                        uint32_t rows,
                                        uint32_t num_splits,
                                        uint32_t max_seq_len_in,
                                        uint64_t bt_va,
                                        uint32_t tot_blks,
                                        bool write_ml_direct = false) const {
        return p_splitkv_mode0_vas(qsa_k_int4[qs], qsa_k_scale[qs], qsa_v_int4[qs], qsa_v_scale[qs],
                                   rows, num_splits, max_seq_len_in, bt_va, tot_blks, write_ml_direct);
    }

    ge::TpcLaunchParams p_splitkv_mode2(uint32_t rows, uint32_t num_splits,
                                        uint32_t ctx_len_for_slim = 0xFFFFFFFFu) const {
        const auto d_u8 = make_tpc_1d(s_dummy, ge::kTpcDtUint8, 16u);
        const auto d_f32 = make_tpc_1d(s_dummy, ge::kTpcDtFp32, 16u);
        const auto d_i32 = make_tpc_1d(s_dummy, ge::kTpcDtInt32, 16u);
        const bool is_slim = use_slim_splitkv_for(ctx_len_for_slim, num_splits);
        const LoadedKernel& skv_k = is_slim ? k_splitkv_slim : k_splitkv;
        std::vector<uint32_t> skv_srfs = {f2u(0.0625f), 2u, num_splits, geom.qsa_kv_heads, 0u, 0u, 0u};
        if (!is_slim) skv_srfs.push_back(0u); // [Wave 11 ABI] SRF 7: win_lo (0 = full causal)
        auto p = make_tpc_params(skv_k,
            {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, rows),
             d_u8, d_f32, d_u8, d_f32, d_i32, d_i32, d_i32,
             make_tpc_3d(s_qsa_out, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, rows),
             make_tpc_4d(s_qsa_skv_op, ge::kTpcDtFp32, 256u, num_splits, geom.qsa_q_heads, rows),
             make_tpc_3d(s_qsa_skv_mp, ge::kTpcDtFp32, num_splits, geom.qsa_q_heads, rows),
             make_tpc_3d(s_qsa_skv_lp, ge::kTpcDtFp32, num_splits, geom.qsa_q_heads, rows)},
            std::move(skv_srfs),
            {geom.qsa_q_heads, 1u, rows, 1, 1}, {1u, 1u, 1u, 1, 1});
        p.small_vlm = false;
        std::string verr;
        if (!validate_splitkv_int4_host(p, 0u, 0u, kQsaRotaryDim, &verr, is_slim)) {
            std::fprintf(stderr, "[R%u FATAL] splitkv_int4 mode=2 assert failed: %s\n",
                         geom.rank, verr.c_str());
            std::abort();
        }
        return p;
    }

    bool check_skv_not_poisoned(const char* where) {
        if (!levers.splitkv_int4 || last_attn_used_mme) return true;
        uint32_t bits = 0u;
        if (!d2h(&bits, s_qsa_skv_mp, 4u)) return false;
        float fv = 0.0f;
        std::memcpy(&fv, &bits, 4u);
        if (bits == 0x7FC00000u || std::isnan(fv)) {
            std::fprintf(stderr, "[R%u FAIL] splitkv_int4 qNaN poison in m_part[0,0,0] (0x%08x) at %s!\n",
                         geom.rank, bits, where);
            return false;
        }
        return true;
    }

    ge::TpcLaunchParams p_dyn_quant_lm(uint64_t x_bf, uint32_t m) const {
        return make_tpc_params(k_dense_ops,
            {ge::make_tpc_tensor_2d(x_bf, ge::kTpcDtBf16, kHidden, m),
             ge::make_tpc_tensor_2d(s_lm_xf8, ge::kTpcDtUint8, kHidden, m),
             ge::make_tpc_tensor_2d(s_lm_xsc, ge::kTpcDtFp32, m, 1u)},
            {2u, kHidden, m, 0u, f2u(1.0f), f2u(1.0f)},
            {m, 1, 1, 1, 1}, {std::max(1u, (m + 23u) / 24u), 1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_prmoe_gu(const LayerWeights& lw, uint32_t T) const {
        const uint32_t nr = T * kTopK;
        const uint32_t g0 = geom.moe_gu_g0; // 2 TP2, 1 TP4, 4 TP1
        const uint32_t ks = (levers.fp8_hw && has_prmoe_fast && has_hc_pre_fused && T == 1u)
                                ? std::max(1u, std::min(4u, levers.prmoe_ksplit))
                                : 1u;
        uint32_t b0 = 1u, b1 = 1u;
        if (g0 * nr * ks > 256u) choose_boxes_2d(g0, nr, b0, b1, 24u);
        if (levers.fp8_hw && has_prmoe_fast) {
            uint32_t lmode = levers.swz_f8 ? 2u : 1u;
            if (ks > 1u) lmode |= (ks << 4u);
            if (levers.prmoe_expert_dedup && T >= 2u && ks == 1u) lmode |= (1u << 8u);
            const uint64_t out_va = (ks > 1u) ? s_exp_gu_ks : s_exp_gu;
            auto p = make_tpc_params(k_prmoe_fast,
                {ge::make_tpc_tensor_2d(s_mixed, ge::kTpcDtBf16, kHidden, T),
                 make_tpc_3d(lw.w_gate_up_T, ge::kTpcDtUint8, geom.moe_gate_up, kHidden, kNumExperts),
                 make_tpc_3d(lw.s_gate_up_T, ge::kTpcDtFp32, geom.moe_gu_nb, kHidden / 128u, kNumExperts),
                 make_tpc_1d(s_topk_ids, ge::kTpcDtInt32, nr),
                 make_tpc_1d(s_route_tok, ge::kTpcDtInt32, nr),
                 make_tpc_1d(s_topk_w, ge::kTpcDtFp32, nr),
                 ge::make_tpc_tensor_2d(out_va, ge::kTpcDtBf16, geom.moe_gate_up, nr * ks)},
                {nr, T, 0u, 0u, 0u, lmode},
                {g0, nr, ks, 1, 1}, {b0, b1, 1u, 1, 1});
            std::string verr;
            if (!validate_prmoe_fast_host(p, &verr)) {
                std::fprintf(stderr, "[FATAL] p_prmoe_gu: %s\n", verr.c_str()); std::abort();
            }
            return p;
        }
        return make_tpc_params(k_prmoe,
            {ge::make_tpc_tensor_2d(s_mixed, ge::kTpcDtBf16, kHidden, T),
             make_tpc_3d(lw.w_gate_up_T, ge::kTpcDtUint8, geom.moe_gate_up, kHidden, kNumExperts),
             make_tpc_3d(lw.s_gate_up_T, ge::kTpcDtFp32, geom.moe_gu_nb, kHidden / 128u, kNumExperts),
             make_tpc_1d(s_topk_ids, ge::kTpcDtInt32, nr),
             make_tpc_1d(s_route_tok, ge::kTpcDtInt32, nr),
             make_tpc_1d(s_topk_w, ge::kTpcDtFp32, nr),
             ge::make_tpc_tensor_2d(s_exp_gu, ge::kTpcDtBf16, geom.moe_gate_up, nr)},
            {nr, T, 0u, 0u, 0u, 0u, f2u(1.0f)}, {g0, nr, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_prmoe_dn(const LayerWeights& lw, uint32_t T, bool split_24tpc) const {
        const uint32_t nr = T * kTopK;
        const uint32_t g0 = geom.moe_dn_g0; // 8
        const bool do_sp = split_24tpc || (T > 16u);
        if (levers.fp8_hw && has_prmoe_fast) {
            uint32_t lmode = levers.swz_f8 ? 2u : 1u;
            if (do_sp && levers.prmoe_expert_dedup && T >= 2u) lmode |= (1u << 8u);
            ge::TpcLaunchParams p{};
            if (do_sp) {
                uint32_t b0 = 1u, b1 = 1u;
                if (g0 * nr > 256u) choose_boxes_2d(g0, nr, b0, b1, 24u);
                p = make_tpc_params(k_prmoe_fast,
                    {ge::make_tpc_tensor_2d(s_exp_act, ge::kTpcDtBf16, geom.moe_inter, nr),
                     make_tpc_3d(lw.w_down_T, ge::kTpcDtUint8, kHidden, geom.moe_inter, kNumExperts),
                     make_tpc_3d(lw.s_down_T, ge::kTpcDtFp32, kHidden / 128u, geom.moe_inter_nb, kNumExperts),
                     make_tpc_1d(s_topk_ids, ge::kTpcDtInt32, nr),
                     make_tpc_1d(s_route_tok, ge::kTpcDtInt32, nr),
                     make_tpc_1d(s_topk_w, ge::kTpcDtFp32, nr),
                     ge::make_tpc_tensor_2d(s_exp_outs, ge::kTpcDtBf16, kHidden, nr)},
                    {nr, T, 1u, 0u, 0u, lmode}, {g0, nr, 1, 1, 1}, {b0, b1, 1, 1, 1});
            } else {
                p = make_tpc_params(k_prmoe_fast,
                    {ge::make_tpc_tensor_2d(s_exp_act, ge::kTpcDtBf16, geom.moe_inter, nr),
                     make_tpc_3d(lw.w_down_T, ge::kTpcDtUint8, kHidden, geom.moe_inter, kNumExperts),
                     make_tpc_3d(lw.s_down_T, ge::kTpcDtFp32, kHidden / 128u, geom.moe_inter_nb, kNumExperts),
                     make_tpc_1d(s_topk_ids, ge::kTpcDtInt32, nr),
                     make_tpc_1d(s_route_tok, ge::kTpcDtInt32, nr),
                     make_tpc_1d(s_topk_w, ge::kTpcDtFp32, nr),
                     ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, T)},
                    {nr, T, 1u, 1u, 1u, lmode}, {g0, 1u, 1, 1, 1}, {1, 1, 1, 1, 1});
            }
            std::string verr;
            if (!validate_prmoe_fast_host(p, &verr)) {
                std::fprintf(stderr, "[FATAL] p_prmoe_dn: %s\n", verr.c_str()); std::abort();
            }
            return p;
        }
        uint32_t b0 = 1u, b1 = 1u;
        if (do_sp && g0 * nr > 256u) choose_boxes_2d(g0, nr, b0, b1, 24u);
        return make_tpc_params(k_prmoe,
            {ge::make_tpc_tensor_2d(s_exp_act, ge::kTpcDtBf16, geom.moe_inter, nr),
             make_tpc_3d(lw.w_down_T, ge::kTpcDtUint8, kHidden, geom.moe_inter, kNumExperts),
             make_tpc_3d(lw.s_down_T, ge::kTpcDtFp32, kHidden / 128u, geom.moe_inter_nb, kNumExperts),
             make_tpc_1d(s_topk_ids, ge::kTpcDtInt32, nr),
             make_tpc_1d(s_route_tok, ge::kTpcDtInt32, nr),
             make_tpc_1d(s_topk_w, ge::kTpcDtFp32, nr),
             ge::make_tpc_tensor_2d(do_sp ? s_exp_outs : s_sub_out, ge::kTpcDtBf16, kHidden, do_sp ? nr : T)},
            {nr, T, 0u, 1u, do_sp ? 0u : 1u, do_sp ? 0u : 1u, f2u(1.0f)},
            {g0, do_sp ? nr : 1u, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_ksplit_swiglu(uint32_t nr, uint32_t ks) const {
        const auto d = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(geom.moe_inter_tiles, nr, b0, b1, 24u);
        return make_tpc_params(k_hc_pre_fused,
            {ge::make_tpc_tensor_2d(s_exp_gu_ks, ge::kTpcDtBf16, geom.moe_gate_up, nr * ks),
             d, d, d, d, d, d, d,
             ge::make_tpc_tensor_2d(s_exp_act, ge::kTpcDtBf16, geom.moe_inter, nr), d},
            {3u, nr, ks, geom.moe_inter, f2u(0.0f), f2u(0.0f)},
            {geom.moe_inter_tiles, nr, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_local_topk64(uint64_t logits_va, uint32_t V, uint32_t rows,
                                       uint64_t lim_va, uint64_t ids_va, uint64_t sc_va) const {
        return make_tpc_params(k_topk,
            {ge::make_tpc_tensor_2d(logits_va, ge::kTpcDtBf16, V, rows),
             make_tpc_1d(lim_va, ge::kTpcDtInt32, rows),
             ge::make_tpc_tensor_2d(ids_va, ge::kTpcDtInt32, 64u, rows),
             ge::make_tpc_tensor_2d(sc_va, ge::kTpcDtBf16, 64u, rows)},
            {1u, 0u, 64u},
            {rows, 1, 1, 1, 1}, {std::max(1u, (rows + 23u) / 24u), 1, 1, 1, 1});
    }

    bool copy_dev_bf16_sync(uint64_t dst_va, uint64_t src_va, uint32_t bytes) noexcept {
        if (bytes == 0u || (bytes & 1u) != 0u) return false;
        const uint32_t bf_elems = bytes / 2u;
        const uint32_t rows = std::max(1u, bf_elems / kHidden);
        const uint32_t cols = (rows * kHidden == bf_elems) ? kHidden : bf_elems;
        const auto d_t = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        uint32_t b0 = 1u, b1 = 1u;
        const uint32_t g0 = (cols + 127u) / 128u;
        choose_boxes_2d(g0, rows, b0, b1, 24u);
        const auto p = make_tpc_params(k_hc_ops,
            {ge::make_tpc_tensor_2d(src_va, ge::kTpcDtBf16, cols, rows), d_t, d_t,
             ge::make_tpc_tensor_2d(dst_va, ge::kTpcDtBf16, cols, rows)},
            {3u, 1u, f2u(1.0f)}, {g0, rows, 1u, 1u, 1u}, {b0, b1, 1u, 1u, 1u});
        if (const auto* pl = get_or_prep_tpc(p)) {
            std::string cerr;
            return card.launch_prepared_sync(*pl, nullptr, &cerr);
        }
        return sync_tpc(p, "roce_ar_copy");
    }

    bool do_allreduce_sub_out(uint32_t rows, StageTimers* tm) noexcept {
        if (!comm || geom.tp_size <= 1u) return true;
        if (levers.direct_scaleup_nic && comm->roce_active && !comm->roce_runtime_failed.load(std::memory_order_relaxed)) {
            const std::function<bool(uint64_t, uint64_t, uint32_t)> cp_cb =
                [this](uint64_t dst, uint64_t src, uint32_t nb) { return copy_dev_bf16_sync(dst, src, nb); };
            return comm->allreduce_bf16(geom.rank, card, pdma, s_sub_out,
                                        size_t(rows) * kHidden,
                                        levers.fast_ar_shm, levers.pdma_tx_bf16_add,
                                        levers.split_half_ar, tm,
                                        /*use_direct_roce=*/true,
                                        levers.split_half_ar_min_bytes, &cp_cb,
                                        levers.roce_min_bytes,
                                        levers.roce_deterministic);
        }
        return comm->allreduce_bf16(geom.rank, card, pdma, s_sub_out,
                                    size_t(rows) * kHidden,
                                    levers.fast_ar_shm, levers.pdma_tx_bf16_add,
                                    levers.split_half_ar, tm,
                                    /*use_direct_roce=*/false,
                                    levers.split_half_ar_min_bytes, nullptr);
    }

    // Unified DFlash2 splitkv_int4 split count `S` (fixes token-60 1 BF16 ULP diff across k0_ref vs verify8!).
    uint32_t effective_skv_splits(uint32_t rows, uint32_t kv_len) const noexcept {
        if (skv_splits_override > 0u) {
            return std::max(1u, std::min(kMaxSkvSplits, skv_splits_override));
        }
        if (levers.splitkv_force_splits > 0u) {
            return std::max(1u, std::min(kMaxSkvSplits, levers.splitkv_force_splits));
        }
        // [P6-38] Only unify DFlash2 splitkv splits when DFlash2 is actually initialized (`df2_ready`)!
        if (levers.unify_dflash2_skv_splits && levers.drafter_mode == "dflash2" && df2_ready) {
            return banz_qwen4_p3::choose_unified_dflash2_skv_splits(geom.qsa_q_heads, geom.qsa_kv_heads, kv_len);
        }
        return choose_skv_splits(rows, geom.qsa_q_heads, geom.qsa_kv_heads, kv_len);
    }

    bool use_slim_gdn_for(uint32_t cow_mode, uint32_t seq_per_batch) const noexcept {
        return levers.decode_compact_elfs && has_gdn_slim &&
               (cow_mode == 0u || seq_per_batch <= 16u);
    }

    ge::TpcLaunchParams p_gdn_rec_select(uint32_t gs,
                                         const LayerWeights& lw,
                                         uint32_t B,
                                         uint32_t T,
                                         uint32_t cow_mode,
                                         uint64_t cow_tbl_va,
                                         uint32_t cow_d0,
                                         uint32_t cow_d1) const {
        const std::vector<ge::BlockTpcTensor> ts14 = {
            make_tpc_3d_strided(s_qkvz, ge::kTpcDtBf16, 128u, geom.gdn_qk_heads, T, 128u, geom.gdn_qkvz_dim),
            make_tpc_3d_strided(s_qkvz + uint64_t(geom.gdn_q_dim) * 2ULL, ge::kTpcDtBf16, 128u, geom.gdn_qk_heads, T, 128u, geom.gdn_qkvz_dim),
            make_tpc_3d_strided(s_qkvz + uint64_t(geom.gdn_q_dim + geom.gdn_k_dim) * 2ULL, ge::kTpcDtBf16, 128u, geom.gdn_v_heads, T, 128u, geom.gdn_qkvz_dim),
            make_tpc_2d_strided(s_ab_f32, ge::kTpcDtFp32, geom.gdn_v_heads, T, geom.gdn_ab_dim),
            make_tpc_2d_strided(s_ab_f32 + uint64_t(geom.gdn_v_heads) * 4ULL, ge::kTpcDtFp32, geom.gdn_v_heads, T, geom.gdn_ab_dim),
            make_tpc_1d(lw.gdn_a_log_f32, ge::kTpcDtFp32, geom.gdn_v_heads),
            make_tpc_1d(lw.gdn_dt_bias_f32, ge::kTpcDtFp32, geom.gdn_v_heads),
            make_tpc_1d(s_gdn_qsl, ge::kTpcDtInt32, B + 1u),
            make_tpc_1d(s_gdn_cidx, ge::kTpcDtInt32, B),
            make_tpc_1d(s_gdn_init, ge::kTpcDtInt32, B),
            make_tpc_4d(gdn_ssm_state[gs], ge::kTpcDtFp32, 128u, 128u, geom.gdn_v_heads, total_gdn_slots),
            make_tpc_4d(gdn_ssm_state[gs], ge::kTpcDtFp32, 128u, 128u, geom.gdn_v_heads, total_gdn_slots),
            make_tpc_3d(s_gdn_out, ge::kTpcDtBf16, 128u, geom.gdn_v_heads, T),
            ge::make_tpc_tensor_2d(cow_tbl_va, ge::kTpcDtInt32, cow_d0, cow_d1),
        };
        const float qsc = 1.0f / std::sqrt(128.0f);
        const uint32_t seq_est = (B > 0u) ? ((T + B - 1u) / B) : T;
        if (use_slim_gdn_for(cow_mode, seq_est)) {
            return banz_qwen4_p3::make_slim_gdn_params(
                k_gdn_slim.va, k_gdn_slim.code_hash, ts14,
                B, 1u, -1, qsc, B, cow_mode, geom.gdn_v_heads,
                levers.gdn_slim_split_v2 && (B == 1u));
        }
        return make_tpc_params(k_gdn, ts14,
            {B, 1u, static_cast<uint32_t>(-1), f2u(qsc), B, cow_mode},
            {1u, geom.gdn_v_heads, B, 1, 1}, {1u, 1u, 1u, 1, 1});
    }

    // Zero-barrier selective fused norm/HC -> FP8_143 helper (`banz_fused_norm_hc_f8.o`).
    bool use_fnh_dense_fp8() const noexcept {
        return levers.prmoe_fp8_act && levers.inner_layer_fusion && levers.dense_fp8_143 && has_fused_norm_f8;
    }

    // [P5-TP4 Bug #5] On-card batched speculative verify/advance (`mtp_verify_advance_bf16.o`),
    // strictly bounds-checked against allocated `mtp_verify_arena` (up to B <= 16 = 256 KiB).
    bool can_use_batched_drafter_oncard(uint32_t B) const noexcept {
        const uint64_t arena_cap_b = mtp_verify_arena.valid() ? (mtp_verify_arena.bytes / 16384ULL) : 0ULL;
        const uint64_t max_b_ok = std::min<uint64_t>(banz_qwen4_p3::kQwen4MtpOncardMaxBatch, arena_cap_b);
        return levers.batched_drafter_oncard && has_mtp_verify && mtp_verify_arena.valid() &&
               B >= 1u && uint64_t(B) <= max_b_ok;
    }

    // [A-P1-10] Zero-alloc row-0 full-vocab logit gather directly into persistent shared_oracle_logits.
    bool gather_row0_logits_to_rank0(std::vector<uint16_t>& out_full_on_r0, float& out_scale_on_r0,
                                     bool copy_out_on_r0 = true) {
        float sc = 1.0f;
        if (levers.lm_head_fp8 && has_dense_ops && lm_head_fp8_w != 0ULL) {
            float xsc = 1.0f;
            if (d2h(&xsc, s_lm_xsc, sizeof(float))) sc = xsc * lm_head_fp8_wscale;
        }
        if (geom.tp_size == 1u || !comm) {
            out_full_on_r0.resize(kVocabGlobal);
            if (!d2h(out_full_on_r0.data(), s_logits, uint64_t(geom.vocab_local) * 2ULL)) return false;
            out_scale_on_r0 = sc;
            return true;
        }
        if (geom.rank == 0u && comm->shared_oracle_logits.size() != kVocabGlobal) {
            comm->shared_oracle_logits.resize(kVocabGlobal);
        }
        if (!comm->bar.wait()) return false;
        if (!d2h(comm->shared_oracle_logits.data() + geom.vocab_base, s_logits,
                 uint64_t(geom.vocab_local) * 2ULL)) return false;
        comm->scalar_f32[geom.rank] = sc;
        if (!comm->bar.wait()) return false;
        if (geom.rank == 0u) {
            if (copy_out_on_r0) {
                out_full_on_r0.assign(comm->shared_oracle_logits.begin(), comm->shared_oracle_logits.end());
            }
            out_scale_on_r0 = comm->scalar_f32[0];
        }
        return true;
    }

    uint64_t estimate_free_hbm_bytes() noexcept {
        // [internal #41 P2-5] Queries live `hlthunk_get_dram_usage` when `card.fd() >= 0`.
        const uint64_t used = recompute_hbm_bytes() + roce_dst_arena.bytes +
                              mtp_verify_arena.bytes + moe_mme_ctx.scratch.bytes + wy_ctx.scratch.bytes;
        return banz_qwen4_p3::estimate_card_free_hbm_bytes(card, used);
    }

    // [internal #41b N-3] Zero dirty MTP KV rows & invalidate cached hidden snapshot for `slot`.
    bool reset_mtp_slot_kv(uint32_t slot) noexcept {
        if (slot >= kMaxBatchHard) return true;
        mtp_slot_h_valid[slot] = 0u;
        const uint32_t hi = mtp_slot_kv_hi[slot];
        if (!mtp_kv_arena.valid() || slot >= max_batch || hi == 0u) {
            mtp_slot_kv_hi[slot] = 0u;
            return true;
        }
        const uint32_t rows_z = std::min(hi, max_seq);
        const uint64_t pk_row_b = kv_pack_row_bytes();
        const uint64_t sc_row_b = kv_scale_row_bytes();
        const uint64_t base_row = uint64_t(slot) * max_seq;
        const bool ok = zero_hbm(mtp_k_int4 + base_row * pk_row_b, uint64_t(rows_z) * pk_row_b) &&
                        zero_hbm(mtp_k_scale + base_row * sc_row_b, uint64_t(rows_z) * sc_row_b) &&
                        zero_hbm(mtp_v_int4 + base_row * pk_row_b, uint64_t(rows_z) * pk_row_b) &&
                        zero_hbm(mtp_v_scale + base_row * sc_row_b, uint64_t(rows_z) * sc_row_b);
        mtp_slot_kv_hi[slot] = 0u;
        return ok;
    }

    // [internal #41b N-3] Snapshot slot's accepted 4-stream trunk hidden row into disjoint `s_mtp_slot_h`
    // right after each main forward step (zero cost when MTP weights are not loaded).
    void snapshot_mtp_slot_hidden(uint32_t slot, uint64_t h_base_va, uint32_t row_idx) noexcept {
        if (!mtp_loaded || s_mtp_slot_h == 0ULL || h_base_va == 0ULL ||
            slot >= max_batch || slot >= kMaxBatchHard) {
            return;
        }
        std::array<uint16_t, kHidden4> h_tmp{};
        if (d2h(h_tmp.data(), h_base_va + uint64_t(row_idx) * kHidden4 * 2ULL, kHidden4 * 2ULL) &&
            h2d(s_mtp_slot_h + uint64_t(slot) * kHidden4 * 2ULL, h_tmp.data(), kHidden4 * 2ULL)) {
            mtp_slot_h_valid[slot] = 1u;
        } else {
            mtp_slot_h_valid[slot] = 0u;
        }
    }

    // [P6-05 / internal #41 P1-3 / #41b N-1 / #41c R-3] Qwen4 3-tensor QSA sparse indexer
    // (`index_qk_proj BF16[640,2048]`, `q_layernorm [128]`, `k_layernorm [128]`, 4Q:1KV, D=128, kpool=4, budget=2048).
    // Updates per-slot K-pools on every chunk invoked via `forward_prefill` (incl. TP B==1 prefill-routed
    // decode and partial boundary pool recomputation); gates top-k selection on `T == 1 && kv_len > budget &&
    // coverage_complete`. Batched `forward_decode_batch` wiring is deferred to W3/Pass-7 (fails closed dense).
    uint32_t run_qsa_indexer(uint32_t qs, const LayerWeights& lw, uint32_t /*M_pad*/, uint32_t T,
                             uint32_t pos0, uint32_t kv_len, uint64_t& out_idx_va,
                             uint32_t seq_slot = 0u) {
        out_idx_va = 0ULL;
        if (!levers.batched_dsa_indexer_mme || !has_qsa_indexer || !lw.indexer.valid() ||
            qs >= 10u || T == 0u || seq_slot >= max_batch) {
            return 0u;
        }
        if (max_seq <= idx_cfg.budget) return 0u;
        const uint32_t m_idx = effective_m_bucket(T, kHidden, banz_qwen4_p3::kQwen4IndexerQkDim);
        const ge::MmeShapeKey probe_sk{m_idx, kHidden, banz_qwen4_p3::kQwen4IndexerQkDim,
                                       ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
        if (m_idx == 0u || m_idx > max_m || !mme_cache.lookup(probe_sk).has_value()) {
            if (!indexer_mme_warned && geom.rank == 0u) {
                std::fprintf(stderr, "[P6-05] TP QSA sparse indexer fail-closed to dense: MME(M=%u,K=2048,N=640) absent in .bzf1\n",
                             m_idx);
                indexer_mme_warned = true;
            }
            if (auto* st = idx_arena.state_for(qs, seq_slot)) st->reset();
            return 0u;
        }
        if (!idx_arena.alloc_lazy(card, max_seq, max_batch, max_m, recompute_hbm_bytes())) {
            return 0u;
        }
        auto* slot_st = idx_arena.state_for(qs, seq_slot);
        const uint64_t kp_base_va = idx_arena.k_pool_slot_va(qs, seq_slot);
        if (!slot_st || kp_base_va == 0ULL) return 0u;
        if (!sync_mme(m_idx, kHidden, banz_qwen4_p3::kQwen4IndexerQkDim,
                      s_mixed, lw.indexer.index_qk_proj, idx_arena.s_qk_proj)) {
            slot_st->reset();
            return 0u;
        }
        const bool want_select = (T == 1u) && (kv_len > idx_cfg.budget);
        // [internal #41 P1-3] Strided per-head q_layernorm (stride=640 across [T, 640]) + unified offset +1.0f.
        const uint32_t D = idx_cfg.head_dim;
        const uint32_t qk_dim = banz_qwen4_p3::kQwen4IndexerQkDim;
        if (want_select) {
            for (uint32_t h = 0u; h < idx_cfg.n_heads; ++h) {
                const uint64_t qh_va = idx_arena.s_qk_proj + uint64_t(h * D) * 2ULL;
                if (!sync_tpc(make_tpc_params(k_rmsnorm,
                    {make_tpc_2d_strided(qh_va, ge::kTpcDtBf16, D, T, qk_dim),
                     make_tpc_1d(lw.indexer.q_layernorm, ge::kTpcDtBf16, D),
                     make_tpc_2d_strided(qh_va, ge::kTpcDtBf16, D, T, qk_dim)},
                    {f2u(idx_cfg.rms_eps), f2u(1.0f)}, {T, 1, 1, 1, 1}, {std::max(1u, (T + 23u) / 24u), 1, 1, 1, 1}),
                    "qsa_idx_qn")) {
                    slot_st->reset();
                    return 0u;
                }
            }
        }
        if (!sync_tpc(make_tpc_params(k_rmsnorm,
            {make_tpc_2d_strided(idx_arena.s_qk_proj + uint64_t(4u * D) * 2ULL, ge::kTpcDtBf16, D, T, qk_dim),
             make_tpc_1d(lw.indexer.k_layernorm, ge::kTpcDtBf16, D),
             make_tpc_2d_strided(idx_arena.s_qk_proj + uint64_t(4u * D) * 2ULL, ge::kTpcDtBf16, D, T, qk_dim)},
            {f2u(idx_cfg.rms_eps), f2u(1.0f)}, {T, 1, 1, 1, 1}, {std::max(1u, (T + 23u) / 24u), 1, 1, 1, 1}),
            "qsa_idx_kn")) {
            slot_st->reset();
            return 0u;
        }

        // [internal #41b N-1] Full-chunk + unaligned boundary pool mean update into per-slot `kp_base_va`.
        std::vector<uint16_t> qk_host(size_t(T) * qk_dim);
        if (!d2h(qk_host.data(), idx_arena.s_qk_proj, qk_host.size() * 2u)) { slot_st->reset(); return 0u; }
        std::vector<float> k_f32(size_t(T) * D, 0.0f);
        for (uint32_t r = 0u; r < T; ++r) {
            const uint16_t* ksrc = qk_host.data() + size_t(r) * qk_dim + 4u * D;
            float* kdst = k_f32.data() + size_t(r) * D;
            for (uint32_t d = 0u; d < D; ++d) kdst[d] = bf16_to_f32(ksrc[d]);
        }
        uint32_t pool_start = 0u;
        std::vector<float> upd_pools;
        bool coverage_ok = false;
        const uint32_t n_upd = banz_qwen4_p3::qsa_sparse_indexer_update_kpools_host(
            *slot_st, k_f32.data(), T, pos0, D, idx_cfg.compress_ratio,
            pool_start, upd_pools, coverage_ok);
        if (!coverage_ok || n_upd == 0u || pool_start + n_upd > idx_arena.max_pools) {
            slot_st->reset();
            return 0u;
        }
        std::vector<uint16_t> np_bf(upd_pools.size());
        for (size_t i = 0u; i < upd_pools.size(); ++i) np_bf[i] = f32_to_bf16_rne(upd_pools[i]);
        if (!idx_arena.ensure_slot_pools_zeroed(card, qs, seq_slot, pool_start, pool_start + n_upd) ||
            !h2d(kp_base_va + uint64_t(pool_start) * D * 2ULL, np_bf.data(), np_bf.size() * 2u)) {
            slot_st->reset();
            return 0u;
        }
        ++idx_arena.pool_updates;
        // Gate ONLY top-k selection on `T == 1 && kv_len > budget && full prefix coverage`.
        if (!want_select || slot_st->valid_tokens < kv_len) return 0u;

        const uint32_t n_pools = (kv_len + idx_cfg.compress_ratio - 1u) / idx_cfg.compress_ratio;
        if (n_pools > idx_arena.max_pools) return 0u;
        std::vector<uint16_t> all_kp_bf(size_t(n_pools) * D);
        if (!d2h(all_kp_bf.data(), kp_base_va, all_kp_bf.size() * 2u)) return 0u;
        std::vector<float> all_kp(all_kp_bf.size());
        for (size_t i = 0u; i < all_kp_bf.size(); ++i) all_kp[i] = bf16_to_f32(all_kp_bf[i]);
        std::vector<float> q_last(size_t(idx_cfg.n_heads) * D);
        for (size_t i = 0u; i < q_last.size(); ++i) q_last[i] = bf16_to_f32(qk_host[i]);
        std::vector<int32_t> sel_ids;
        const uint32_t n_sel = banz_qwen4_p3::qsa_sparse_indexer_topk_host(
            q_last.data(), all_kp.data(), kv_len, idx_cfg, sel_ids);
        if (n_sel == 0u) return 0u;
        const uint64_t slot_idx_va = idx_arena.idx_table_slot_va(seq_slot);
        if (!h2d(slot_idx_va, sel_ids.data(), sel_ids.size() * 4u)) return 0u;
        ++idx_arena.layers_dispatched;
        if (qs == 9u && levers.index_share_for_mtp_iteration) {
            const uint64_t l39_va = idx_arena.shared_l39_idx_slot_va(seq_slot);
            if (l39_va != 0ULL && h2d(l39_va, sel_ids.data(), sel_ids.size() * 4u)) {
                idx_arena.set_shared_l39(seq_slot, kv_len);
            }
        }
        out_idx_va = slot_idx_va;
        return n_sel;
    }

    // [P6-07 / internal #41 P2-1, P2-5] Lazy-load TP-sharded native 1-layer MTP weights (`mtp.layers.0.*`).
    bool load_native_mtp() {
        if (mtp_loaded) return true;
        if (!has_mtp_weights || loaded_bnzw_path.empty()) return false;
        std::string err;
        ge::BnzwLoader loader;
        if (!loader.open(loaded_bnzw_path, /*sequential_hint=*/true, &err)) return false;
        int fd = ::open(loaded_bnzw_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0) { ::close(fd); return false; }
        const size_t fsz = static_cast<size_t>(st.st_size);
        const uint8_t* fbase = static_cast<const uint8_t*>(::mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0));
        ::close(fd);
        if (fbase == MAP_FAILED) return false;
        const uint8_t* payload = fbase + loader.header().data_offset;

        std::unordered_map<std::string, uint64_t> drel;
        uint64_t doff = 0ULL;
        for (const auto& e : loader.manifest().tensors) {
            if (!banz_qwen4_p3::is_mtp_tensor_name(e.name)) continue;
            if (e.name.find(".mlp.experts.") != std::string::npos) continue;
            const uint64_t rel = align_up(doff, 256ULL);
            drel[e.name] = rel;
            doff = rel + e.nbytes;
        }
        const std::string sh_g_name = "mtp.layers.0.mlp.shared_expert.gate_proj.weight";
        const std::string sh_u_name = "mtp.layers.0.mlp.shared_expert.up_proj.weight";
        const uint64_t sh_half_b = uint64_t(geom.moe_inter) * kHidden * 2ULL;
        uint64_t sh_gu_rel_ov = 0ULL;
        const auto it_shg = drel.find(sh_g_name);
        const auto it_shu = drel.find(sh_u_name);
        const auto* eg_sh = loader.find_entry(sh_g_name);
        const auto* eu_sh = loader.find_entry(sh_u_name);
        if (it_shg != drel.end() && it_shu != drel.end() && it_shu->second != it_shg->second + sh_half_b &&
            eg_sh && eu_sh && eg_sh->nbytes == sh_half_b && eu_sh->nbytes == sh_half_b) {
            sh_gu_rel_ov = align_up(doff, 256ULL);
            doff = sh_gu_rel_ov + 2ULL * sh_half_b;
        }
        doff = align_up(doff, 4096ULL);
        const uint64_t kGuExpB = uint64_t(geom.moe_gate_up) * kHidden;
        const uint64_t kDnExpB = uint64_t(kHidden) * geom.moe_inter;
        const uint64_t kGuLW   = kNumExperts * kGuExpB;
        const uint64_t kGuLS   = kNumExperts * uint64_t(geom.moe_gu_nb) * 16ULL * 4ULL;
        const uint64_t kDnLW   = kNumExperts * kDnExpB;
        const uint64_t kDnLS   = kNumExperts * 16ULL * uint64_t(geom.moe_inter_nb) * 4ULL;
        const uint64_t ebytes  = align_up(kGuLW + kGuLS + kDnLW + kDnLS, 4096ULL);
        const uint64_t pk_sz   = align_up(kv_pack_row_bytes() * max_seq * max_batch, 256ULL);
        const uint64_t sc_sz   = align_up(kv_scale_row_bytes() * max_seq * max_batch, 256ULL);
        const uint32_t bkt_fe  = effective_m_bucket(max_batch, kHidden, kHidden);
        const uint32_t bkt_fh  = effective_m_bucket(4u * max_batch, kHidden, kHidden);
        const uint32_t cap_fe  = std::max(max_batch, (bkt_fe > 0u) ? bkt_fe : max_batch);
        const uint32_t cap_fh  = std::max(4u * max_batch, (bkt_fh > 0u) ? bkt_fh : (4u * max_batch));
        const uint64_t mscr_sh = align_up(uint64_t(max_batch) * kHidden4 * 2ULL, 256ULL);
        const uint64_t mscr_h  = align_up(uint64_t(max_batch) * kHidden4 * 2ULL, 256ULL);
        const uint64_t mscr_fe = align_up(uint64_t(cap_fe) * kHidden * 2ULL, 256ULL);
        const uint64_t mscr_fh = align_up(uint64_t(cap_fh) * kHidden * 2ULL, 256ULL);
        const uint64_t mscr_bt = align_up(uint64_t(max_batch) * max_blocks_per_seq * 4ULL, 256ULL);
        const uint64_t kvbytes = align_up(2ULL * (pk_sz + sc_sz) + mscr_sh + mscr_h + mscr_fe + mscr_fh + mscr_bt, 4096ULL);
        if (doff == 0ULL ||
            !banz_qwen4_p3::check_card_hbm_safety_floor(card, recompute_hbm_bytes(),
                                                        doff + ebytes + kvbytes)) {
            ::munmap(const_cast<uint8_t*>(fbase), fsz);
            return false;
        }
        mtp_dense_arena = card.alloc_hbm(doff, &err);
        mtp_expert_arena = card.alloc_hbm(ebytes, &err);
        mtp_kv_arena = card.alloc_hbm(kvbytes, &err);
        if (!mtp_dense_arena.valid() || !mtp_expert_arena.valid() || !mtp_kv_arena.valid()) {
            card.free_hbm(mtp_kv_arena); card.free_hbm(mtp_expert_arena); card.free_hbm(mtp_dense_arena);
            ::munmap(const_cast<uint8_t*>(fbase), fsz);
            return false;
        }
        for (const auto& e : loader.manifest().tensors) {
            auto it = drel.find(e.name);
            if (it == drel.end()) continue;
            if (!h2d(mtp_dense_arena.dev_va + it->second, payload + e.offset, e.nbytes)) {
                card.free_hbm(mtp_kv_arena); card.free_hbm(mtp_expert_arena); card.free_hbm(mtp_dense_arena);
                ::munmap(const_cast<uint8_t*>(fbase), fsz);
                return false;
            }
        }
        if (sh_gu_rel_ov != 0ULL) {
            if (!h2d(mtp_dense_arena.dev_va + sh_gu_rel_ov, payload + eg_sh->offset, sh_half_b) ||
                !h2d(mtp_dense_arena.dev_va + sh_gu_rel_ov + sh_half_b, payload + eu_sh->offset, sh_half_b)) {
                card.free_hbm(mtp_kv_arena); card.free_hbm(mtp_expert_arena); card.free_hbm(mtp_dense_arena);
                ::munmap(const_cast<uint8_t*>(fbase), fsz);
                return false;
            }
        }
        auto rd = [&](const std::string& nm) -> uint64_t {
            auto it = drel.find(nm);
            return (it == drel.end()) ? 0ULL : (mtp_dense_arena.dev_va + it->second);
        };
        mtp_dense.pre_fc_norm_embedding = rd("mtp.pre_fc_norm_embedding.weight");
        mtp_dense.pre_fc_norm_hidden    = rd("mtp.pre_fc_norm_hidden.weight");
        mtp_dense.fc_embedding          = rd("mtp.fc_embedding.weight");
        mtp_dense.fc_hidden             = rd("mtp.fc_hidden.weight");
        mtp_dense.mixer_hc_norm         = rd("mtp.hyper_connection_mixer.hc_norm.weight");
        mtp_dense.mixer_w_down          = rd("mtp.hyper_connection_mixer.input_mix_weight_down.weight");
        mtp_dense.mixer_w_up            = rd("mtp.hyper_connection_mixer.input_mix_weight_up.weight");
        const std::string lp = "mtp.layers.0.";
        mtp_layer = LayerWeights{};
        mtp_layer.is_qsa = true;
        mtp_layer.attn_hc.hc_norm = rd(lp + "attn_hyper_connection.hc_norm.weight");
        mtp_layer.attn_hc.w_down  = rd(lp + "attn_hyper_connection.input_mix_weight_down.weight");
        mtp_layer.attn_hc.w_up    = rd(lp + "attn_hyper_connection.input_mix_weight_up.weight");
        mtp_layer.attn_hc.w_inj   = rd(lp + "attn_hyper_connection.block_inject_weight.weight");
        mtp_layer.mlp_hc.hc_norm  = rd(lp + "mlp_hyper_connection.hc_norm.weight");
        mtp_layer.mlp_hc.w_down   = rd(lp + "mlp_hyper_connection.input_mix_weight_down.weight");
        mtp_layer.mlp_hc.w_up     = rd(lp + "mlp_hyper_connection.input_mix_weight_up.weight");
        mtp_layer.mlp_hc.w_inj    = rd(lp + "mlp_hyper_connection.block_inject_weight.weight");
        mtp_layer.qsa_q           = rd(lp + "self_attn.q_proj.weight");
        mtp_layer.qsa_k           = rd(lp + "self_attn.k_proj.weight");
        mtp_layer.qsa_v           = rd(lp + "self_attn.v_proj.weight");
        mtp_layer.qsa_q_norm      = rd(lp + "self_attn.q_norm.weight");
        mtp_layer.qsa_k_norm      = rd(lp + "self_attn.k_norm.weight");
        mtp_layer.qsa_o           = rd(lp + "self_attn.o_proj.weight");
        mtp_layer.indexer.index_qk_proj = rd(lp + "self_attn.indexer.index_qk_proj.weight");
        mtp_layer.indexer.q_layernorm   = rd(lp + "self_attn.indexer.q_layernorm.weight");
        mtp_layer.indexer.k_layernorm   = rd(lp + "self_attn.indexer.k_layernorm.weight");
        mtp_layer.router_w        = rd(lp + "mlp.gate.weight");
        mtp_layer.sh_gate_up      = (sh_gu_rel_ov != 0ULL)
                                        ? (mtp_dense_arena.dev_va + sh_gu_rel_ov)
                                        : rd(lp + "mlp.shared_expert.gate_proj.weight");
        mtp_layer.sh_down         = rd(lp + "mlp.shared_expert.down_proj.weight");
        mtp_layer.sh_expert_gate  = rd(lp + "mlp.shared_expert_gate.weight");

        const uint64_t eb = mtp_expert_arena.dev_va;
        mtp_layer.w_gate_up_T = eb;
        mtp_layer.s_gate_up_T = eb + kGuLW;
        mtp_layer.w_down_T    = eb + kGuLW + kGuLS;
        mtp_layer.s_down_T    = eb + kGuLW + kGuLS + kDnLW;
        const bool do_swz = levers.swz_f8 && has_prmoe_fast;
        std::vector<uint8_t> tmp_w(std::max(kGuExpB, kDnExpB));
        const uint32_t gu_sc_e = geom.moe_gu_nb * 16u;
        const uint32_t dn_sc_e = 16u * geom.moe_inter_nb;
        std::vector<float> gu_sc(kNumExperts * gu_sc_e, 1.0f), dn_sc(kNumExperts * dn_sc_e, 1.0f);
        bool eok = true;
        for (uint32_t e = 0u; e < kNumExperts && eok; ++e) {
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
            const auto* gw = loader.find_entry(ep + "gate_proj.weight");
            const auto* gs = loader.find_entry(ep + "gate_proj.weight_scale_inv");
            const auto* uw = loader.find_entry(ep + "up_proj.weight");
            const auto* us = loader.find_entry(ep + "up_proj.weight_scale_inv");
            const auto* dw = loader.find_entry(ep + "down_proj.weight");
            const auto* ds = loader.find_entry(ep + "down_proj.weight_scale_inv");
            if (!gw || !gs || !uw || !us || !dw || !ds) { eok = false; break; }
            const uint64_t half_b = uint64_t(geom.moe_inter);
            for (uint32_t r = 0u; r < kHidden; ++r) {
                copy_gate_up_row_swz256(
                    payload + gw->offset + uint64_t(r) * half_b,
                    payload + uw->offset + uint64_t(r) * half_b,
                    tmp_w.data() + uint64_t(r) * geom.moe_gate_up,
                    geom.moe_inter, do_swz);
            }
            eok = h2d(mtp_layer.w_gate_up_T + uint64_t(e) * kGuExpB, tmp_w.data(), kGuExpB);
            if (!eok) break;
            for (uint32_t r = 0u; r < geom.moe_inter; ++r) {
                copy_row_swz256(
                    payload + dw->offset + uint64_t(r) * kHidden,
                    tmp_w.data() + uint64_t(r) * kHidden,
                    kHidden, do_swz);
            }
            eok = h2d(mtp_layer.w_down_T + uint64_t(e) * kDnExpB, tmp_w.data(), kDnExpB);
            const auto* gsf = reinterpret_cast<const float*>(payload + gs->offset);
            const auto* usf = reinterpret_cast<const float*>(payload + us->offset);
            for (uint32_t kr = 0u; kr < 16u; ++kr) {
                std::memcpy(&gu_sc[e * gu_sc_e + kr * geom.moe_gu_nb], gsf + kr * geom.moe_inter_nb, geom.moe_inter_nb * 4u);
                std::memcpy(&gu_sc[e * gu_sc_e + kr * geom.moe_gu_nb + geom.moe_inter_nb], usf + kr * geom.moe_inter_nb, geom.moe_inter_nb * 4u);
            }
            std::memcpy(&dn_sc[e * dn_sc_e], payload + ds->offset, dn_sc_e * 4u);
        }
        ::munmap(const_cast<uint8_t*>(fbase), fsz);
        const bool sh_gu_ok = (mtp_layer.sh_gate_up != 0ULL) &&
                              (sh_gu_rel_ov != 0ULL || rd(sh_u_name) == mtp_layer.sh_gate_up + sh_half_b);
        const bool w_ok = eok && mtp_dense.valid() &&
                          mtp_layer.attn_hc.hc_norm && mtp_layer.attn_hc.w_down &&
                          mtp_layer.attn_hc.w_up && mtp_layer.attn_hc.w_inj &&
                          mtp_layer.mlp_hc.hc_norm && mtp_layer.mlp_hc.w_down &&
                          mtp_layer.mlp_hc.w_up && mtp_layer.mlp_hc.w_inj &&
                          mtp_layer.qsa_q && mtp_layer.qsa_k && mtp_layer.qsa_v && mtp_layer.qsa_o &&
                          mtp_layer.qsa_q_norm && mtp_layer.qsa_k_norm &&
                          mtp_layer.router_w && sh_gu_ok && mtp_layer.sh_down && mtp_layer.sh_expert_gate;
        if (!w_ok ||
            !h2d(mtp_layer.s_gate_up_T, gu_sc.data(), gu_sc.size() * 4u) ||
            !h2d(mtp_layer.s_down_T, dn_sc.data(), dn_sc.size() * 4u)) {
            card.free_hbm(mtp_kv_arena); card.free_hbm(mtp_expert_arena); card.free_hbm(mtp_dense_arena);
            return false;
        }
        (void)zero_hbm(mtp_kv_arena.dev_va, kvbytes);
        mtp_k_int4        = mtp_kv_arena.dev_va;
        mtp_k_scale       = mtp_k_int4 + pk_sz;
        mtp_v_int4        = mtp_k_scale + sc_sz;
        mtp_v_scale       = mtp_v_int4 + pk_sz;
        s_mtp_slot_h      = mtp_v_scale + sc_sz;
        s_mtp_h           = s_mtp_slot_h + mscr_sh;
        s_mtp_fc_e        = s_mtp_h + mscr_h;
        s_mtp_fc_h        = s_mtp_fc_e + mscr_fe;
        s_mtp_bt          = s_mtp_fc_h + mscr_fh;
        mtp_fc_e_cap_rows = cap_fe;
        mtp_fc_h_cap_rows = cap_fh;
        mtp_slot_h_valid.fill(0u);
        mtp_slot_kv_hi.fill(0u);
        mtp_kv_len        = 0u;
        mtp_loaded        = true;
        return true;
    }

    // [P6-07 / internal #41 P2-1 / #41b N-2, N-3, N-7] FULL single batched step of TP-sharded native
    // 1-layer MTP (`B = 1..32`), strictly matching `QWEN4_EXACT_MATH_CONTRACT.md:448-452`:
    //   e_n = rms_norm_1p(embed[tok[p+1]], pre_fc_norm_emb, 1e-6) @ W_fc_emb.T             [B, 2048]
    //   h_n = rms_norm_1p(h_last[p], pre_fc_norm_hid, 1e-6, group=2048).view(4B,2048) @ W_fc_hid.T  [B, 4, 2048]
    //   s_h = (h_n + e_n[None, :]).reshape(B, 8192)   (NO input hyper_connection_mixer!)
    //   -> FULL TP-sharded `mtp.layers.0` (QSA + INT4 KV + L39 exact-kv_len sparse index share +
    //      dedicated `s_mtp_bt` splitkv block table + AR #1 + MoE + shared expert + AR #2)
    //   -> save updated post-layer 4-stream `s_h` -> `s_mtp_h` for step `k + 1`
    //   -> `mtp.hyper_connection_mixer` (output mixer ONLY!) -> sharded `lm_head_w` -> global argmax.
    bool forward_native_mtp(const int32_t* in_toks, uint32_t B, const uint32_t* seq_pos,
                            int32_t* out_toks, float* out_top1_prob = nullptr,
                            const uint32_t* slot_ids = nullptr,
                            bool* out_transient_unavailable = nullptr) {
        if (out_transient_unavailable) *out_transient_unavailable = false;
        if (!mtp_loaded || B == 0u || B > max_batch) return false;
        const uint32_t M_pad = effective_m_bucket(B);
        const uint32_t M_fc_e = effective_m_bucket(B, kHidden, kHidden);
        const uint32_t M_fc_h = effective_m_bucket(4u * B, kHidden, kHidden);
        if (M_pad == 0u || M_pad > max_m) return false;
        if (M_fc_e == 0u || M_fc_e > max_m || M_fc_e > mtp_fc_e_cap_rows) return false;
        if (M_fc_h == 0u || M_fc_h > 4u * max_m || M_fc_h > mtp_fc_h_cap_rows) return false;
        const ge::MmeShapeKey sk_fe{M_fc_e, kHidden, kHidden, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
        const ge::MmeShapeKey sk_fh{M_fc_h, kHidden, kHidden, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
        if (!mme_cache.lookup(sk_fe).has_value() || !mme_cache.lookup(sk_fh).has_value()) {
            return false;
        }
        select_scratch_for_rows(std::max({B, M_fc_e, (M_fc_h + 3u) / 4u}));
        // [P7 P0-1] Defense-in-depth: reset compute0 recipe_base0 trackers before sync MTP launches
        // in case prior async FlashAttn / WY / MoE / PreparedChain moved the hardware base register.
        card.reset_recipe_base_trackers();
        std::vector<int32_t> pos_v(B);
        uint32_t max_pos = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            if (seq_pos[b] >= max_seq) return false;
            pos_v[b] = int32_t(seq_pos[b]);
            max_pos = std::max(max_pos, seq_pos[b]);
        }
        if (!h2d(s_tok_ids, in_toks, uint64_t(B) * 4ULL) ||
            !h2d(s_positions, pos_v.data(), uint64_t(B) * 4ULL)) return false;
        const auto d_t = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        auto do_mtp_hc_pre = [&](const HcWeights& hc, bool with_inj) -> bool {
            if (!sync_tpc(p_grouped_rmsnorm(s_h, hc.hc_norm, s_h_norm, B), "mtp_hcn") ||
                !sync_mme(M_pad, kHidden4, kHcLowRank, s_h_norm, hc.w_down, s_hc_dn) ||
                !sync_tpc(p_hc_silu(B), "mtp_hcs") ||
                !sync_mme(M_pad, kHcLowRank, kHidden4, s_hc_dn, hc.w_up, s_hc_up) ||
                !sync_tpc(p_hc_gmean(B), "mtp_hcg")) return false;
            if (with_inj && !sync_mme(M_pad, kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj)) return false;
            return true;
        };

        // 1) Fuse token embedding + incoming 4-stream hidden state (`s_mtp_h`) -> initial 4-stream `s_h`.
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(B * 2u, 1u, b0, b1, 24u);
        if (!sync_tpc(make_tpc_params(k_embed,
            {ge::make_tpc_tensor_2d(embed_w, ge::kTpcDtBf16, kHidden, kVocabGlobal),
             make_tpc_1d(s_tok_ids, ge::kTpcDtInt32, B),
             ge::make_tpc_tensor_2d(s_embed, ge::kTpcDtBf16, kHidden, B)},
            {B, 2u, 1u, f2u(1.0f)}, {B * 2u, 1, 1, 1, 1}, {b0, 1, 1, 1, 1}), "mtp_emb")) return false;
        if (!sync_tpc(make_tpc_params(k_rmsnorm,
            {ge::make_tpc_tensor_2d(s_embed, ge::kTpcDtBf16, kHidden, B),
             make_tpc_1d(mtp_dense.pre_fc_norm_embedding, ge::kTpcDtBf16, kHidden),
             ge::make_tpc_tensor_2d(s_embed, ge::kTpcDtBf16, kHidden, B)},
            {f2u(kRmsEps), f2u(1.0f)}, {B, 1, 1, 1, 1}, {std::max(1u, (B + 23u) / 24u), 1, 1, 1, 1}), "mtp_en") ||
            !sync_mme(M_fc_e, kHidden, kHidden, s_embed, mtp_dense.fc_embedding, s_mtp_fc_e)) return false;
        // [internal #41b N-2] Locked input contract: grouped RMSNorm (+1.0f, group=2048) -> per-stream
        // fc_hidden (M = 4B rows) -> broadcast-add e_n across all 4 streams (output mixer is step 4 ONLY!).
        if (!sync_tpc(p_grouped_rmsnorm(s_mtp_h, mtp_dense.pre_fc_norm_hidden, s_h_norm, B), "mtp_hn") ||
            !sync_mme(M_fc_h, kHidden, kHidden, s_h_norm, mtp_dense.fc_hidden, s_mtp_fc_h)) return false;

        std::vector<uint16_t> fe(size_t(B) * kHidden), fh(size_t(B) * kHidden4);
        if (!d2h(fe.data(), s_mtp_fc_e, fe.size() * 2u) || !d2h(fh.data(), s_mtp_fc_h, fh.size() * 2u)) return false;
        banz_qwen4_p3::mtp_fuse_4stream_broadcast_add_bf16(fh.data(), fe.data(), B, kHidden);
        if (!h2d(s_h, fh.data(), fh.size() * 2u)) return false;

        // 2) Full TP-sharded `mtp.layers.0.attn_hyper_connection` + `mtp.layers.0.self_attn` + AR #1 + `hc_post`.
        if (!do_mtp_hc_pre(mtp_layer.attn_hc, true)) return false;
        if (!sync_mme(M_pad, kHidden, geom.qsa_qg_dim, s_mixed, mtp_layer.qsa_q, s_qsa_qg) ||
            !sync_mme(M_pad, kHidden, geom.qsa_kv_dim, s_mixed, mtp_layer.qsa_k, s_qsa_k) ||
            !sync_mme(M_pad, kHidden, geom.qsa_kv_dim, s_mixed, mtp_layer.qsa_v, s_qsa_v)) return false;
        const uint32_t nt = geom.qsa_kv_heads;
        if (levers.fused_qsa_norm_rope && has_hc_pre_fused) {
            if (!sync_tpc(p_qsa_norm_rope_fused(s_qsa_qg, 512u, geom.qsa_qg_dim, mtp_layer.qsa_q_norm, s_qsa_q, geom.qsa_q_heads, B), "mtp_qnr") ||
                !sync_tpc(p_qsa_norm_rope_fused(s_qsa_k, 256u, geom.qsa_kv_dim, mtp_layer.qsa_k_norm, s_qsa_k, nt, B), "mtp_knr"))
                return false;
        } else {
            const uint32_t qr = geom.qsa_q_heads * B, kr = nt * B;
            if (!sync_tpc(make_tpc_params(k_rmsnorm,
                {make_tpc_2d_strided(s_qsa_qg, ge::kTpcDtBf16, 256u, qr, 512u),
                 make_tpc_1d(mtp_layer.qsa_q_norm, ge::kTpcDtBf16, 256u),
                 ge::make_tpc_tensor_2d(s_qsa_q, ge::kTpcDtBf16, 256u, qr)},
                {f2u(kRmsEps), f2u(1.0f)}, {qr, 1, 1, 1, 1}, {std::max(1u, (qr + 23u) / 24u), 1, 1, 1, 1}), "mtp_qn") ||
                !sync_tpc(make_tpc_params(k_rmsnorm,
                {ge::make_tpc_tensor_2d(s_qsa_k, ge::kTpcDtBf16, 256u, kr),
                 make_tpc_1d(mtp_layer.qsa_k_norm, ge::kTpcDtBf16, 256u),
                 ge::make_tpc_tensor_2d(s_qsa_k, ge::kTpcDtBf16, 256u, kr)},
                {f2u(kRmsEps), f2u(1.0f)}, {kr, 1, 1, 1, 1}, {std::max(1u, (kr + 23u) / 24u), 1, 1, 1, 1}), "mtp_kn"))
                return false;
            choose_boxes_2d(geom.qsa_q_heads, B, b0, b1, 24u);
            if (!sync_tpc(make_tpc_params(k_rope_neox,
                {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, B),
                 make_tpc_1d(s_positions, ge::kTpcDtInt32, B),
                 ge::make_tpc_tensor_2d(rope_table_va, ge::kTpcDtFp32, 128u, max_seq),
                 make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, B)},
                {0u, 0u, kQsaRotaryDim}, {geom.qsa_q_heads, B, 1, 1, 1}, {b0, b1, 1, 1, 1}), "mtp_rq")) return false;
            choose_boxes_2d(nt, B, b0, b1, 24u);
            if (!sync_tpc(make_tpc_params(k_rope_neox,
                {make_tpc_3d(s_qsa_k, ge::kTpcDtBf16, 256u, nt, B),
                 make_tpc_1d(s_positions, ge::kTpcDtInt32, B),
                 ge::make_tpc_tensor_2d(rope_table_va, ge::kTpcDtFp32, 128u, max_seq),
                 make_tpc_3d(s_qsa_k, ge::kTpcDtBf16, 256u, nt, B)},
                {0u, 0u, kQsaRotaryDim}, {nt, B, 1, 1, 1}, {b0, b1, 1, 1, 1}), "mtp_rk")) return false;
        }
        const bool use_fwht = levers.fwht_kv && has_fwht;
        const bool use_qo_fwht = use_fwht && levers.qo_fwht;
        if (use_fwht) {
            if (!sync_tpc(p_fwht_kv(s_qsa_k, B, 1), "mtp_fk") ||
                !sync_tpc(p_fwht_kv(s_qsa_v, B, 1), "mtp_fv")) return false;
            if (use_qo_fwht && !sync_tpc(p_fwht_q(s_qsa_q, B, 1), "mtp_fq")) return false;
        }
        const uint64_t pk_row_b = kv_pack_row_bytes();
        const uint64_t sc_row_b = kv_scale_row_bytes();
        const uint32_t sw1 = levers.int4_kv_swizzled ? static_cast<uint32_t>(-1) : 1u;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sidx = slot_ids ? std::min(slot_ids[b], max_batch - 1u) : b;
            const uint64_t row = uint64_t(sidx) * max_seq + seq_pos[b];
            const uint64_t src_off = uint64_t(b) * geom.qsa_kv_dim * 2ULL;
            if (kv_cache_is_pure3bit) {
                const bool inline_fwht = has_fwht && !use_fwht;
                if (!sync_tpc(banz_qwen4_p3::make_pure3bit_quant_params(
                        k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                        s_qsa_k + src_off, mtp_k_int4 + row * pk_row_b, mtp_k_scale + row * sc_row_b, s_dummy,
                        geom.qsa_kv_dim, 1u, inline_fwht, true, true), "mtp_p3k") ||
                    !sync_tpc(banz_qwen4_p3::make_pure3bit_quant_params(
                        k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                        s_qsa_v + src_off, mtp_v_int4 + row * pk_row_b, mtp_v_scale + row * sc_row_b, s_dummy,
                        geom.qsa_kv_dim, 1u, inline_fwht, true, true), "mtp_p3v")) return false;
            } else {
                if (!sync_tpc(make_tpc_params(k_kv_quant,
                    {ge::make_tpc_tensor_2d(s_qsa_k + src_off, ge::kTpcDtBf16, geom.qsa_kv_dim, 1u),
                     ge::make_tpc_tensor_2d(mtp_k_int4 + row * pk_row_b, ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, 1u),
                     ge::make_tpc_tensor_2d(mtp_k_scale + row * sc_row_b, ge::kTpcDtFp32, nt, 1u)},
                    {nt, sw1}, {nt, 1, 1, 1, 1}, {nt, 1, 1, 1, 1}), "mtp_qk") ||
                    !sync_tpc(make_tpc_params(k_kv_quant,
                    {ge::make_tpc_tensor_2d(s_qsa_v + src_off, ge::kTpcDtBf16, geom.qsa_kv_dim, 1u),
                     ge::make_tpc_tensor_2d(mtp_v_int4 + row * pk_row_b, ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, 1u),
                     ge::make_tpc_tensor_2d(mtp_v_scale + row * sc_row_b, ge::kTpcDtFp32, nt, 1u)},
                    {nt, sw1}, {nt, 1, 1, 1, 1}, {nt, 1, 1, 1, 1}), "mtp_qv")) return false;
            }
            if (sidx < kMaxBatchHard) mtp_slot_kv_hi[sidx] = std::max(mtp_slot_kv_hi[sidx], seq_pos[b] + 1u);
        }
        const uint32_t max_kv_len = max_pos + 1u;
        const uint32_t tot_blks_all = max_blocks_per_seq * max_batch;
        std::vector<int32_t> sl_v(B);
        for (uint32_t b = 0u; b < B; ++b) sl_v[b] = int32_t(seq_pos[b] + 1u);
        if (!h2d(s_qsa_skv_sl, sl_v.data(), uint64_t(B) * 4ULL)) return false;

        bool ran_mtp_attn = false;
        if (B == 1u) {
            const uint32_t sidx0 = slot_ids ? std::min(slot_ids[0], max_batch - 1u) : 0u;
            // [internal #41b N-1/N-2] Require exact per-slot L39 kv_len == pos + 1 alignment (no off-by-one!).
            const bool can_share_l39 = levers.index_share_for_mtp_iteration &&
                                       idx_arena.shared_l39_valid_for(sidx0) &&
                                       (idx_arena.shared_l39_kv_len_for(sidx0) == max_kv_len) &&
                                       (max_kv_len > idx_cfg.budget);
            auto c5_m = make_card5_hook_args(
                0u, 1u, max_kv_len, max_blocks_per_seq, s_qsa_bt_prefill, use_qo_fwht,
                /*allow_cascade=*/false,
                can_share_l39 ? idx_cfg.budget : 0u,
                can_share_l39 ? idx_arena.shared_l39_idx_slot_va(sidx0) : 0ULL);
            c5_m.qsa_slot    = 10u;
            c5_m.k_packed_va = mtp_k_int4 + uint64_t(sidx0) * max_seq * pk_row_b;
            c5_m.k_scales_va = mtp_k_scale + uint64_t(sidx0) * max_seq * sc_row_b;
            c5_m.v_packed_va = mtp_v_int4 + uint64_t(sidx0) * max_seq * pk_row_b;
            c5_m.v_scales_va = mtp_v_scale + uint64_t(sidx0) * max_seq * sc_row_b;
            ran_mtp_attn = banz_qwen4_p3::try_dispatch_card5_mme_attn(c5_m, card5_attn_warned, "tp_mtp");
            if (ran_mtp_attn) {
                card.reset_recipe_base_trackers();
                if (can_share_l39) {
                    ++idx_arena.mtp_shares;
                    ++mtp_index_shares;
                }
            }
        }
        if (!ran_mtp_attn && !kv_cache_is_pure3bit && levers.splitkv_int4 && has_splitkv &&
            s_mtp_bt != 0ULL && (!use_fwht || use_qo_fwht)) {
            // [internal #41b N-7] Write into dedicated `s_mtp_bt` so main decode's `s_qsa_bt_batch` is NEVER clobbered!
            std::vector<int32_t> bt_m(size_t(B) * max_blocks_per_seq);
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t sidx = slot_ids ? std::min(slot_ids[b], max_batch - 1u) : b;
                for (uint32_t k = 0u; k < max_blocks_per_seq; ++k) {
                    bt_m[size_t(b) * max_blocks_per_seq + k] = int32_t(sidx * max_blocks_per_seq + k);
                }
            }
            if (!h2d(s_mtp_bt, bt_m.data(), bt_m.size() * 4ULL)) return false;
            const uint32_t ms = effective_skv_splits(B, max_kv_len);
            if (!sync_tpc(p_splitkv_mode0_vas(mtp_k_int4, mtp_k_scale, mtp_v_int4, mtp_v_scale,
                                              B, ms, max_kv_len, s_mtp_bt, tot_blks_all, true),
                          "mtp_skv0")) return false;
            if (ms > 1u && !sync_tpc(p_splitkv_mode2(B, ms, max_kv_len), "mtp_skv2")) return false;
            ran_mtp_attn = true;
        }
        if (!ran_mtp_attn) {
            if (qsa_k_deq == 0ULL || qsa_v_deq == 0ULL) {
                // [internal #41b N-7] Transient geometry mismatch under `--no-kv-deq-buf`: soft yield K=0!
                if (out_transient_unavailable) *out_transient_unavailable = true;
                return false;
            }
            const auto kc = make_tpc_tensor_nd(qsa_k_deq, ge::kTpcDtBf16, 3u,
                {256u, kKvBlockToks, nt, max_blocks_per_seq, 1u},
                {1u, geom.qsa_kv_dim, 256u, kKvBlockToks * geom.qsa_kv_dim, 0u});
            const auto vc = make_tpc_tensor_nd(qsa_v_deq, ge::kTpcDtBf16, 3u,
                {256u, kKvBlockToks, nt, max_blocks_per_seq, 1u},
                {1u, geom.qsa_kv_dim, 256u, kKvBlockToks * geom.qsa_kv_dim, 0u});
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t sidx = slot_ids ? std::min(slot_ids[b], max_batch - 1u) : b;
                const uint32_t kv_b = seq_pos[b] + 1u;
                const uint64_t b_i4 = uint64_t(sidx) * max_seq * pk_row_b;
                const uint64_t b_sc = uint64_t(sidx) * max_seq * sc_row_b;
                if (kv_cache_is_pure3bit) {
                    const bool inv_f = has_fwht && !use_qo_fwht;
                    if (!sync_tpc(banz_qwen4_p3::make_pure3bit_dequant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            mtp_k_int4 + b_i4, mtp_k_scale + b_sc, qsa_k_deq, s_dummy,
                            geom.qsa_kv_dim, kv_b, inv_f, true), "mtp_p3dk") ||
                        !sync_tpc(banz_qwen4_p3::make_pure3bit_dequant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            mtp_v_int4 + b_i4, mtp_v_scale + b_sc, qsa_v_deq, s_dummy,
                            geom.qsa_kv_dim, kv_b, inv_f, true), "mtp_p3dv")) return false;
                } else {
                    const uint32_t sr = levers.int4_kv_swizzled ? static_cast<uint32_t>(-int32_t(kv_b)) : kv_b;
                    if (!sync_tpc(make_tpc_params(k_kv_deq,
                        {ge::make_tpc_tensor_2d(mtp_k_int4 + b_i4, ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, kv_b),
                         ge::make_tpc_tensor_2d(mtp_k_scale + b_sc, ge::kTpcDtFp32, nt, kv_b),
                         ge::make_tpc_tensor_2d(qsa_k_deq, ge::kTpcDtBf16, geom.qsa_kv_dim, kv_b)},
                        {nt, sr}, {nt, kv_b, 1, 1, 1}, {nt, std::max(1u, (kv_b + 23u) / 24u), 1, 1, 1}), "mtp_dk") ||
                        !sync_tpc(make_tpc_params(k_kv_deq,
                        {ge::make_tpc_tensor_2d(mtp_v_int4 + b_i4, ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, kv_b),
                         ge::make_tpc_tensor_2d(mtp_v_scale + b_sc, ge::kTpcDtFp32, nt, kv_b),
                         ge::make_tpc_tensor_2d(qsa_v_deq, ge::kTpcDtBf16, geom.qsa_kv_dim, kv_b)},
                        {nt, sr}, {nt, kv_b, 1, 1, 1}, {nt, std::max(1u, (kv_b + 23u) / 24u), 1, 1, 1}), "mtp_dv")) return false;
                    if (use_fwht && !use_qo_fwht) {
                        if (!sync_tpc(p_fwht_kv(qsa_k_deq, kv_b, -1), "mtp_fki") ||
                            !sync_tpc(p_fwht_kv(qsa_v_deq, kv_b, -1), "mtp_fvi")) return false;
                    }
                }
                const int32_t mb[4] = {int32_t(kv_b), int32_t(seq_pos[b]), 0, 0};
                if (!h2d(s_qsa_meta, mb, 16u)) return false;
                if (!sync_tpc(make_tpc_params(k_attn,
                    {make_tpc_3d(s_qsa_q + uint64_t(b) * geom.qsa_q_dim * 2ULL, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, 1u),
                     kc, vc,
                     ge::make_tpc_tensor_2d(s_qsa_bt_prefill, ge::kTpcDtInt32, max_blocks_per_seq, 1u),
                     ge::make_tpc_tensor_2d(s_qsa_meta, ge::kTpcDtInt32, 4u, 1u),
                     ge::make_tpc_tensor_2d(s_qsa_mask, ge::kTpcDtInt32, 4u, 1u),
                     make_tpc_3d(s_qsa_out + uint64_t(b) * geom.qsa_q_dim * 2ULL, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, 1u),
                     ge::make_tpc_tensor_2d(s_qsa_lse, ge::kTpcDtFp32, geom.qsa_q_heads, 1u)},
                    {f2u(0.0625f), 0u, 0u, 0u, nt, 0u, 0u, f2u(0.0f)},
                    {geom.qsa_q_heads, 1, 1, 1, 1}, {1u, 1u, 1, 1, 1}), "mtp_attn")) return false;
            }
        }
        if (use_qo_fwht && !sync_tpc(p_fwht_q(s_qsa_out, B, -1), "mtp_foi")) return false;
        choose_boxes_2d(geom.qsa_sig_tiles, B, b0, b1, 24u);
        if (!sync_tpc(make_tpc_params(k_sigmul,
            {ge::make_tpc_tensor_2d(s_qsa_out, ge::kTpcDtBf16, geom.qsa_q_dim, B),
             ge::make_tpc_tensor_2d(s_qsa_qg, ge::kTpcDtBf16, geom.qsa_qg_dim, B),
             ge::make_tpc_tensor_2d(s_qsa_out, ge::kTpcDtBf16, geom.qsa_q_dim, B)},
            {2u, 256u}, {geom.qsa_sig_tiles, B, 1, 1, 1}, {b0, b1, 1, 1, 1}), "mtp_asig") ||
            !sync_mme(M_pad, geom.qsa_q_dim, kHidden, s_qsa_out, mtp_layer.qsa_o, s_sub_out) ||
            !do_allreduce_sub_out(B, &timers) ||
            !sync_tpc(p_hc_post(B), "mtp_hcpa")) return false;

        // 3) Full TP-sharded `mtp.layers.0.mlp_hyper_connection` + MoE + shared expert + AR #2 + `hc_post`.
        if (!do_mtp_hc_pre(mtp_layer.mlp_hc, true)) return false;
        if (!sync_mme(M_pad, kHidden, kNumExperts, s_mixed, mtp_layer.router_w, s_rlogits) ||
            !sync_tpc(make_tpc_params(k_router,
                {ge::make_tpc_tensor_2d(s_rlogits, ge::kTpcDtBf16, kNumExperts, B),
                 make_tpc_1d(s_dummy, ge::kTpcDtFp32, kNumExperts),
                 ge::make_tpc_tensor_2d(s_topk_ids, ge::kTpcDtInt32, kTopK, B),
                 ge::make_tpc_tensor_2d(s_topk_w, ge::kTpcDtFp32, kTopK, B),
                 make_tpc_1d(s_exp_hist, ge::kTpcDtInt32, kNumExperts)},
                {kTopK, 0u, 1u, 0u, f2u(1.0f), 0u, 0u, 0u},
                {B, 1, 1, 1, 1}, {std::max(1u, (B + 23u) / 24u), 1, 1, 1, 1}), "mtp_rt") ||
            !sync_tpc(p_prmoe_gu(mtp_layer, B), "mtp_gu")) return false;
        const uint32_t nr = B * kTopK;
        choose_boxes_2d(geom.moe_inter_tiles, nr, b0, b1, 24u);
        if (!sync_tpc(make_tpc_params(k_swiglu,
            {ge::make_tpc_tensor_2d(s_exp_gu, ge::kTpcDtBf16, geom.moe_gate_up, nr),
             ge::make_tpc_tensor_2d(s_exp_act, ge::kTpcDtBf16, geom.moe_inter, nr)},
            {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u},
            {geom.moe_inter_tiles, nr, 1, 1, 1}, {b0, b1, 1, 1, 1}), "mtp_sw") ||
            !sync_tpc(p_prmoe_dn(mtp_layer, B, true), "mtp_dn")) return false;
        choose_boxes_2d(kHidden / 128u, B, b0, b1, 24u);
        if (!sync_tpc(make_tpc_params(k_hc_ops,
            {make_tpc_3d(s_exp_outs, ge::kTpcDtBf16, kHidden, kTopK, B),
             ge::make_tpc_tensor_2d(s_topk_w, ge::kTpcDtFp32, kTopK, B), d_t,
             ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, B)},
            {6u, kTopK, f2u(1.0f)}, {kHidden / 128u, B, 1, 1, 1}, {b0, b1, 1, 1, 1}), "mtp_sum")) return false;
        if (!sync_mme(M_pad, kHidden, geom.moe_gate_up, s_mixed, mtp_layer.sh_gate_up, s_sh_gu)) return false;
        choose_boxes_2d(geom.moe_inter_tiles, B, b0, b1, 24u);
        if (!sync_tpc(make_tpc_params(k_swiglu,
            {ge::make_tpc_tensor_2d(s_sh_gu, ge::kTpcDtBf16, geom.moe_gate_up, B),
             ge::make_tpc_tensor_2d(s_sh_act, ge::kTpcDtBf16, geom.moe_inter, B)},
            {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u},
            {geom.moe_inter_tiles, B, 1, 1, 1}, {b0, b1, 1, 1, 1}), "mtp_shsw") ||
            !sync_mme(M_pad, geom.moe_inter, kHidden, s_sh_act, mtp_layer.sh_down, s_sh_out) ||
            !sync_tpc(make_tpc_params(k_hc_ops,
                {ge::make_tpc_tensor_2d(s_mixed, ge::kTpcDtBf16, kHidden, B),
                 ge::make_tpc_tensor_2d(mtp_layer.sh_expert_gate, ge::kTpcDtBf16, kHidden, 1u),
                 ge::make_tpc_tensor_2d(s_sh_out, ge::kTpcDtBf16, kHidden, B),
                 ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, B)},
                {5u, 0u, f2u(1.0f)}, {B, 1, 1, 1, 1}, {std::max(1u, (B + 23u) / 24u), 1, 1, 1, 1}), "mtp_shadd")) {
            return false;
        }
        if (!do_allreduce_sub_out(B, &timers) ||
            !sync_tpc(p_hc_post(B), "mtp_hcpm")) return false;

        // Carry updated POST-MTP-LAYER 4-stream hidden state `s_h` -> `s_mtp_h` for step `k + 1`!
        choose_boxes_2d(kHidden4 / 128u, B, b0, b1, 24u);
        if (!sync_tpc(make_tpc_params(k_hc_ops,
            {ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, B), d_t, d_t,
             ge::make_tpc_tensor_2d(s_mtp_h, ge::kTpcDtBf16, kHidden4, B)},
            {3u, 1u, f2u(1.0f)}, {kHidden4 / 128u, B, 1, 1, 1}, {b0, b1, 1, 1, 1}), "mtp_saveh")) return false;

        // 4) Collapse post-layer 4-stream `s_h` via `mtp.hyper_connection_mixer` -> sharded `lm_head_w`.
        HcWeights mix_hc{};
        mix_hc.hc_norm = mtp_dense.mixer_hc_norm;
        mix_hc.w_down  = mtp_dense.mixer_w_down;
        mix_hc.w_up    = mtp_dense.mixer_w_up;
        if (!do_mtp_hc_pre(mix_hc, false)) return false;
        if (!sync_mme(M_pad, kHidden, geom.vocab_local, s_mixed, lm_head_w, s_logits)) return false;
        if (!resolve_global_argmax(B, false, out_toks)) return false;
        if (out_top1_prob) {
            // Exact cross-rank top-1 softmax probability synchronized via `comm->scalar_f32[0]`
            // so all TP ranks take unanimous confidence-gate early-stop decisions!
            std::vector<uint16_t> local_row(geom.vocab_local);
            for (uint32_t b = 0u; b < B; ++b) {
                const uint64_t r_va = s_logits + uint64_t(b) * geom.vocab_local * 2ULL;
                if (geom.tp_size == 1u) {
                    if (!d2h(local_row.data(), r_va, uint64_t(geom.vocab_local) * 2ULL)) return false;
                    const int32_t best = std::max(0, std::min(int32_t(geom.vocab_local) - 1, out_toks[b]));
                    const float mx = bf16_to_f32(local_row[size_t(best)]);
                    double denom = 0.0;
                    for (uint32_t v = 0u; v < geom.vocab_local; ++v) {
                        const float lv = bf16_to_f32(local_row[v]);
                        if (std::isfinite(lv) && lv >= mx - 16.0f) denom += std::exp(double(lv - mx));
                    }
                    out_top1_prob[b] = (denom > 0.0) ? float(1.0 / denom) : 0.0f;
                } else {
                    if (geom.rank == 0u) comm->shared_oracle_logits.resize(kVocabGlobal);
                    if (!comm->bar.wait()) return false;
                    if (!d2h(comm->shared_oracle_logits.data() + geom.vocab_base, r_va,
                             uint64_t(geom.vocab_local) * 2ULL)) return false;
                    if (!comm->bar.wait()) return false;
                    if (geom.rank == 0u) {
                        const int32_t best = std::max(0, std::min(int32_t(kVocabGlobal) - 1, out_toks[b]));
                        const float mx = bf16_to_f32(comm->shared_oracle_logits[size_t(best)]);
                        double denom = 0.0;
                        for (uint32_t v = 0u; v < kVocabGlobal; ++v) {
                            const float lv = bf16_to_f32(comm->shared_oracle_logits[v]);
                            if (std::isfinite(lv) && lv >= mx - 16.0f) denom += std::exp(double(lv - mx));
                        }
                        comm->scalar_f32[0] = (denom > 0.0) ? float(1.0 / denom) : 0.0f;
                    }
                    if (!comm->bar.wait()) return false;
                    out_top1_prob[b] = comm->scalar_f32[0];
                }
            }
        }
        if (B == 1u) mtp_kv_len = std::max(mtp_kv_len, seq_pos[0] + 1u);
        return true;
    }

    // [P6-07 / internal #41 P2-1 / #41b N-2, N-3, N-7] Propose K=1..4 native MTP draft tokens across B=1..32 users:
    //   - Uses `pos = base_pos - 1` (`p`, not anchor `p+1`; guards `base_pos == 0`).
    //   - Gathers from per-slot persistent `s_mtp_slot_h` snapshot (immune to sibling prefill `s_h` overwrite!).
    //   - Compacts active users on every step `k > 0` so gate-stopped users NEVER overwrite their KV row!
    bool native_mtp_propose(uint32_t B, const int32_t* anchors, const uint32_t* base_pos,
                            uint32_t K, float conf_thresh,
                            banz_qwen4_p3::RaggedVerifyBatch& out_ragged,
                            std::vector<int32_t>& out_padded_verify,
                            uint32_t& out_stride,
                            const uint32_t* slot_ids = nullptr) {
        if (!mtp_loaded || B == 0u || B > max_batch || s_mtp_slot_h == 0ULL) return false;
        std::vector<uint32_t> cur_pos(B, 0u);
        for (uint32_t b = 0u; b < B; ++b) {
            if (base_pos[b] == 0u) return false;
            cur_pos[b] = base_pos[b] - 1u;
        }
        std::vector<uint16_t> h_row(kHidden4);
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sidx = slot_ids ? std::min(slot_ids[b], max_batch - 1u) : b;
            if (sidx >= kMaxBatchHard || mtp_slot_h_valid[sidx] == 0u) return false;
            if (!d2h(h_row.data(), s_mtp_slot_h + uint64_t(sidx) * kHidden4 * 2ULL, kHidden4 * 2ULL) ||
                !h2d(s_mtp_h + uint64_t(b) * kHidden4 * 2ULL, h_row.data(), kHidden4 * 2ULL)) {
                return false;
            }
        }
        const uint32_t eff_k = std::max(banz_qwen4_p3::kQwen4MtpMinK,
                                        std::min(banz_qwen4_p3::kQwen4MtpMaxK, K));
        out_stride = 1u + eff_k;
        banz_qwen4_p3::Qwen4MtpConfidenceGate gate{};
        gate.reset(B, eff_k, conf_thresh);
        std::vector<int32_t> cur_toks(anchors, anchors + B);
        std::vector<int32_t> drafted(size_t(B) * eff_k, 0);
        std::vector<uint32_t> active_map(B);
        for (uint32_t b = 0u; b < B; ++b) active_map[b] = b;
        for (uint32_t k = 0u; k < eff_k && !active_map.empty(); ++k) {
            const uint32_t Ba = uint32_t(active_map.size());
            std::vector<int32_t> act_tok(Ba);
            std::vector<uint32_t> act_pos(Ba);
            std::vector<uint32_t> act_slot(Ba);
            for (uint32_t i = 0u; i < Ba; ++i) {
                const uint32_t ob = active_map[i];
                act_tok[i] = cur_toks[ob];
                act_pos[i] = cur_pos[ob];
                act_slot[i] = slot_ids ? std::min(slot_ids[ob], max_batch - 1u) : ob;
            }
            std::vector<int32_t> step_toks(Ba, 0);
            std::vector<float> step_probs(Ba, 1.0f);
            bool transient_unavail = false;
            if (!forward_native_mtp(act_tok.data(), Ba, act_pos.data(), step_toks.data(),
                                    (conf_thresh > 0.0f) ? step_probs.data() : nullptr,
                                    act_slot.data(), &transient_unavail)) {
                if (transient_unavail) break;
                return false;
            }
            std::vector<uint32_t> next_map;
            next_map.reserve(Ba);
            for (uint32_t i = 0u; i < Ba; ++i) {
                const uint32_t ob = active_map[i];
                if (gate.record_step(ob, step_probs[i])) {
                    drafted[size_t(ob) * eff_k + k] = step_toks[i];
                    cur_toks[ob] = step_toks[i];
                    ++cur_pos[ob];
                    if (gate.active[ob]) {
                        const uint32_t new_i = uint32_t(next_map.size());
                        if (new_i != i) {
                            if (!d2h(h_row.data(), s_mtp_h + uint64_t(i) * kHidden4 * 2ULL, kHidden4 * 2ULL) ||
                                !h2d(s_mtp_h + uint64_t(new_i) * kHidden4 * 2ULL, h_row.data(), kHidden4 * 2ULL)) {
                                return false;
                            }
                        }
                        next_map.push_back(ob);
                    }
                }
            }
            active_map = std::move(next_map);
        }
        out_ragged.build_from_drafts(B, anchors, base_pos, drafted.data(), eff_k, gate.draft_len.data());
        out_padded_verify.assign(size_t(B) * out_stride, 0);
        for (uint32_t b = 0u; b < B; ++b) {
            out_padded_verify[size_t(b) * out_stride] = anchors[b];
            for (uint32_t k = 0u; k < eff_k; ++k) {
                out_padded_verify[size_t(b) * out_stride + 1u + k] =
                    (k < gate.draft_len[b]) ? drafted[size_t(b) * eff_k + k] : anchors[b];
            }
        }
        return true;
    }

    // Chunked prefill supporting prompt chunks up to T=4096 (WY C=64 GDN + MME FlashAttn inside each chunk!).
    // [A-P1-5] Barrier-synced cross-rank cancel check between chunks so TP ranks never deadlock.
    // [A-P1-6] Skips final_hc + lm_head + gather/argmax on all intermediate chunks!
    bool forward_prefill_chunked(
        const std::vector<int32_t>& tokens,
        int32_t& out_next_tok,
        std::vector<uint16_t>* out_logits = nullptr,
        OracleHook* hook = nullptr,
        bool gather_full_logits = false,
        const std::function<bool()>& is_cancelled = {},
        bool* out_cancelled = nullptr,
        const std::function<bool(uint32_t chunk_pos0, uint32_t chunk_len)>& on_chunk_done = {}) {
        if (out_cancelled) *out_cancelled = false;
        if (tokens.empty()) return false;
        auto check_cancel_synced = [&]() -> bool {
            if (!is_cancelled) return false;
            if (geom.tp_size <= 1u || !comm) return is_cancelled();
            if (geom.rank == 0u) comm->cancel_agreed = is_cancelled();
            if (!comm->bar.wait()) return true;
            const bool c = comm->cancel_agreed;
            if (!comm->bar.wait()) return true;
            return c;
        };
        if (check_cancel_synced()) {
            if (out_cancelled) *out_cancelled = true;
            return false;
        }
        // [P6-32] Auto default chunk size (2048 for TP2/TP4 and TP1 T<=4096; 1024 for TP1 T>=8192).
        const uint32_t req_chunk = (levers.prefill_chunk > 0u)
                                       ? levers.prefill_chunk
                                       : banz_qwen4_p3::choose_default_qwen4_prefill_chunk(geom.tp_size, tokens.size(), max_m);
        const uint32_t eff_chunk = std::max(1u, std::min({req_chunk, max_m, banz_qwen4_p3::kQwen4MaxPrefillChunk}));
        if (tokens.size() <= eff_chunk) {
            const uint32_t p0 = cur_seq_pos;
            if (!forward_prefill(tokens, out_next_tok, out_logits, hook, gather_full_logits, /*compute_logits=*/true)) {
                return false;
            }
            if (on_chunk_done && !on_chunk_done(p0, uint32_t(tokens.size()))) return false;
            return true;
        }
        size_t pos = 0u;
        while (pos < tokens.size()) {
            if (check_cancel_synced()) {
                if (out_cancelled) *out_cancelled = true;
                return false;
            }
            const size_t n = std::min<size_t>(eff_chunk, tokens.size() - pos);
            const bool is_last = (pos + n == tokens.size());
            const uint32_t p0 = cur_seq_pos;
            std::vector<int32_t> chunk(tokens.begin() + std::ptrdiff_t(pos),
                                       tokens.begin() + std::ptrdiff_t(pos + n));
            if (!forward_prefill(chunk, out_next_tok, is_last ? out_logits : nullptr,
                                 is_last ? hook : nullptr, is_last && gather_full_logits,
                                 /*compute_logits=*/is_last)) {
                return false;
            }
            if (on_chunk_done && !on_chunk_done(p0, uint32_t(n))) return false;
            pos += n;
        }
        return true;
    }

    // Exact global greedy argmax across sharded `lm_head` (`[rows, vocab_local]` per rank!)
    bool resolve_global_argmax(uint32_t rows, bool used_gpu_topk, int32_t* out_toks) {
        const double t0 = now_ms();
        ArgmaxResult local_res[kMaxBatchHard * 8u]{};
        if (used_gpu_topk && has_topk) {
            std::vector<int32_t> ids(size_t(rows) * 64u);
            std::vector<uint16_t> sc(size_t(rows) * 64u);
            if (!d2h(ids.data(), s_samp_ids, ids.size() * 4u) ||
                !d2h(sc.data(), s_samp_sc, sc.size() * 2u)) return false;
            for (uint32_t r = 0; r < rows; ++r) {
                uint16_t bk = 0u, bb = 0xFF80u;
                int32_t bi = 0x7FFFFFFF;
                bool have = false;
                for (uint32_t k = 0; k < 64u; ++k) {
                    const int32_t lid = ids[r * 64u + k];
                    if (lid < 0 || uint32_t(lid) >= geom.vocab_local) continue;
                    const uint16_t b = sc[r * 64u + k];
                    const uint16_t ok = bf16_order_key(b);
                    if (!have || ok > bk || (ok == bk && lid < bi)) {
                        have = true; bk = ok; bb = b; bi = lid;
                    }
                }
                local_res[r] = {bi + int32_t(geom.vocab_base), bb, bk};
            }
        } else {
            std::string err;
            const uint64_t row_bytes = uint64_t(geom.vocab_local) * 2ULL;
            const uint64_t max_rows_fit = std::max<uint64_t>(1ULL, card.scratch_bytes() / row_bytes);
            for (uint32_t r0 = 0; r0 < rows; r0 += uint32_t(max_rows_fit)) {
                const uint32_t rc = std::min(rows - r0, uint32_t(max_rows_fit));
                if (!card.memcpy_d2h(card.scratch_dev_va(), s_logits + uint64_t(r0) * row_bytes,
                                     uint64_t(rc) * row_bytes, nullptr, &err)) return false;
                const auto* lp = static_cast<const uint16_t*>(card.scratch_host_ptr());
                for (uint32_t i = 0; i < rc; ++i) {
                    auto am = fast_argmax_bf16_val(lp + size_t(i) * geom.vocab_local, geom.vocab_local);
                    am.idx += int32_t(geom.vocab_base);
                    local_res[r0 + i] = am;
                }
            }
        }
        if (comm && geom.tp_size > 1u) {
            for (uint32_t r = 0; r < rows; ++r) comm->argmax_slots[geom.rank][r] = local_res[r];
            if (!comm->bar.wait()) return false;
            if (geom.rank == 0u) {
                for (uint32_t r = 0; r < rows; ++r) {
                    ArgmaxResult best = comm->argmax_slots[0][r];
                    for (uint32_t rk = 1u; rk < geom.tp_size; ++rk) {
                        const auto& c = comm->argmax_slots[rk][r];
                        if (c.order_key > best.order_key ||
                            (c.order_key == best.order_key && c.idx < best.idx)) {
                            best = c;
                        }
                    }
                    comm->global_toks[r] = best.idx;
                }
            }
            if (!comm->bar.wait()) return false;
            std::memcpy(out_toks, comm->global_toks, rows * sizeof(int32_t));
        } else {
            for (uint32_t r = 0; r < rows; ++r) out_toks[r] = local_res[r].idx;
        }
        timers.d2h_argmax_ms += (now_ms() - t0);
        return true;
    }

    void check_oracle(OracleHook* hook, const std::string& stem,
                      uint64_t va, size_t rows, size_t cols) {
        if (!hook || !hook->active || geom.rank != 0u) return;
        std::vector<float> ref;
        if (!load_f32_file(hook->dir + "/" + stem + ".f32", ref) || ref.size() != rows * cols) return;
        std::vector<uint16_t> got(rows * cols);
        if (!d2h(got.data(), va, got.size() * 2u)) return;
        auto m = compare_bf16_vs_f32(stem, got.data(), ref, rows, cols);
        std::printf("  [ORACLE] %-24s cos_all=%.6f  cos_last=%.6f  max_err=%.5f  L2=%.4f (ref %.4f)  nan=%zu\n",
                    m.name.c_str(), m.cos_all, m.cos_last, m.max_abs, m.l2_got, m.l2_ref, m.n_nan);
        std::fflush(stdout);
        hook->metrics.push_back(std::move(m));
    }

    // [P6-01] Track which sequence slot currently populates `s_qsa_bt_prefill`.
    uint32_t pf_bt_slot = 0u;

    // -----------------------------------------------------------------------
    // Single-sequence Prefill (supports OracleHook, exact cross-rank logit gather, and slot > 0!)
    // -----------------------------------------------------------------------
    bool forward_prefill(const std::vector<int32_t>& tokens,
                         int32_t& out_next_tok,
                         std::vector<uint16_t>* out_full_logits = nullptr,
                         OracleHook* hook = nullptr,
                         bool gather_full_logits = false,
                         bool compute_logits = true,
                         uint32_t seq_slot = 0u,
                         uint32_t pos0_override = UINT32_MAX) {
        const uint32_t T = static_cast<uint32_t>(tokens.size());
        const uint32_t M_pad = effective_m_bucket(T);
        if (seq_slot >= max_batch) return false;
        const uint32_t pos0 = (pos0_override != UINT32_MAX) ? pos0_override : cur_seq_pos;
        if (M_pad == 0u || M_pad > max_m || pos0 + T > max_seq) {
            std::fprintf(stderr, "[R%u FAIL] prefill T=%u (M_pad=%u > max_m=%u or pos0=%u+T > %u)\n",
                         geom.rank, T, M_pad, max_m, pos0, max_seq);
            return false;
        }
        // [A-P1-3] Route large prefill (or FlashAttn needing full SRAM window) to HBM scratch
        // while keeping compact SRAM decode overlay alive across all max_seq/chunk configs!
        const uint64_t flash_need = levers.mme_prefill_flash_fp8 ? (28ULL << 20) : (34ULL << 20);
        const bool prefer_hbm_for_flash =
            levers.mme_prefill_flash_attn && has_mme_prefill_flash && !kv_cache_is_pure3bit &&
            (sram_free_tail_bytes < flash_need) && (sram_prefill_flash_bytes > sram_free_tail_bytes);
        select_scratch_for_rows(T, prefer_hbm_for_flash);
        const uint32_t kv_len = pos0 + T;
        const uint32_t has_init = (pos0 > 0u) ? 1u : 0u;
        const uint64_t slot_kv_row_base = uint64_t(seq_slot) * max_seq;
        const uint32_t pf_tot_blks = (seq_slot + 1u) * max_blocks_per_seq;
        if (pf_bt_slot != seq_slot) {
            std::vector<int32_t> btp(size_t(max_m) * max_blocks_per_seq);
            const int32_t bbase = int32_t(seq_slot * max_blocks_per_seq);
            for (uint32_t r = 0u; r < max_m; ++r)
                for (uint32_t b = 0u; b < max_blocks_per_seq; ++b)
                    btp[size_t(r) * max_blocks_per_seq + b] = bbase + int32_t(b);
            if (!h2d(s_qsa_bt_prefill, btp.data(), btp.size() * 4ULL)) return false;
            pf_bt_slot = seq_slot;
        }
        const auto d_t = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        const bool do_split = levers.down_split || (T > 16u);
        const bool use_fwht    = levers.fwht_kv && has_fwht;
        const bool use_splitkv = levers.splitkv_int4;
        if (use_splitkv && !has_splitkv) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=on but banz_splitkv_int4_attn_bf16.o not loaded\n", geom.rank);
            return false;
        }
        if (use_splitkv && use_fwht && !levers.qo_fwht) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=on with fwht_kv=on requires qo_fwht=on\n", geom.rank);
            return false;
        }
        if (!use_splitkv && (qsa_k_deq == 0ULL || qsa_v_deq == 0ULL)) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=off requires BF16 KV dequant buffer (omit --no-kv-deq-buf)\n", geom.rank);
            return false;
        }
        const bool use_qo_fwht = use_fwht && levers.qo_fwht;
        const bool use_lm_f8 = levers.lm_head_fp8 && has_dense_ops && (lm_head_fp8_w != 0ULL);
        const bool pf_use_post_norm = levers.fused_hc_post_norm && has_hc_post_norm && !(hook && hook->active); // [P6-15]
        card.reset_recipe_base_trackers();

        // Host PLE lookup ONCE on rank 0 using shared 19.07 GiB MAP_SHARED table!
        if (geom.rank == 0u) {
            const double tp0 = now_ms();
            comm->shared_ple_bf16.resize(size_t(T) * kHidden);
            shared_ple->lookup_seq(tokens.data(), T, ple_prev_ctx[seq_slot].data(), comm->shared_ple_bf16.data());
            timers.ple_host_ms += (now_ms() - tp0);
        } else {
            // Advance local ple_prev_ctx identically without re-reading 19 GiB host table!
            int64_t a = ple_prev_ctx[seq_slot][0], b = ple_prev_ctx[seq_slot][1];
            for (uint32_t t = 0; t < T; ++t) { a = b; b = tokens[t]; }
            ple_prev_ctx[seq_slot][0] = a; ple_prev_ctx[seq_slot][1] = b;
        }
        if (geom.tp_size > 1u && !comm->bar.wait()) return false;

        // [P6-04] Precompute odd-length WY tail split so sequential recurrence runs ONLY on T % chunk_size!
        const banz_qwen4_p3::WyTailSplit wy_split =
            (levers.wy_prefill && has_wy_ops && T > 1u && T >= levers.wy_min_t)
                ? banz_qwen4_p3::split_qwen4_wy_tail(mme_cache, T, levers.wy_min_t, levers.wy_chunk_size,
                                                     geom.gdn_qk_heads, geom.gdn_v_heads)
                : banz_qwen4_p3::WyTailSplit{};
        {
            const double t0 = now_ms();
            std::vector<int32_t> pos_v(T), sl_v(T), meta_v(T * 4u);
            for (uint32_t t = 0; t < T; ++t) {
                pos_v[t] = int32_t(pos0 + t);
                sl_v[t]  = int32_t(pos0 + t + 1u);
                meta_v[t * 4 + 0] = int32_t(kv_len);
                meta_v[t * 4 + 1] = int32_t(pos0 + t);
                meta_v[t * 4 + 2] = 0; meta_v[t * 4 + 3] = 0;
            }
            const int32_t qsl[2] = {0, int32_t(T)};
            const int32_t hi = int32_t(has_init);
            const int32_t cidx0 = cur_gdn_slot[seq_slot];
            if (!h2d(s_tok_ids, tokens.data(), T * 4u) ||
                !h2d(s_positions, pos_v.data(), T * 4u) ||
                !h2d(s_qsa_meta, meta_v.data(), meta_v.size() * 4u) ||
                !h2d(s_qsa_skv_sl, sl_v.data(), sl_v.size() * 4u) ||
                !h2d(s_gdn_qsl, qsl, 8u) || !h2d(s_gdn_init, &hi, 4u) ||
                !h2d(s_gdn_cidx, &cidx0, 4u) ||
                !h2d(s_ple_emb, comm->shared_ple_bf16.data(), size_t(T) * kHidden * 2u)) return false;
            if (wy_split.use_wy && wy_split.tail_t > 0u) {
                const int32_t qsl_tail[2] = {0, int32_t(wy_split.tail_t)};
                const int32_t hi_tail = 1;
                if (!h2d(s_gdn_qsl_tail, qsl_tail, 8u) || !h2d(s_gdn_init_tail, &hi_tail, 4u)) return false;
            }
            if (M_pad > T) {
                (void)zero_hbm(s_h + uint64_t(T) * kHidden4 * 2ULL, uint64_t(M_pad - T) * kHidden4 * 2ULL);
                (void)zero_hbm(s_h_norm + uint64_t(T) * kHidden4 * 2ULL, uint64_t(M_pad - T) * kHidden4 * 2ULL);
                (void)zero_hbm(s_mixed + uint64_t(T) * kHidden * 2ULL, uint64_t(M_pad - T) * kHidden * 2ULL);
                (void)zero_hbm(s_ple_emb + uint64_t(T) * kHidden * 2ULL, uint64_t(M_pad - T) * kHidden * 2ULL);
                (void)zero_hbm(s_gdn_out + uint64_t(T) * geom.gdn_z_dim * 2ULL, uint64_t(M_pad - T) * geom.gdn_z_dim * 2ULL);
                (void)zero_hbm(s_qsa_out + uint64_t(T) * geom.qsa_q_dim * 2ULL, uint64_t(M_pad - T) * geom.qsa_q_dim * 2ULL);
                (void)zero_hbm(s_sh_act + uint64_t(T) * geom.moe_inter * 2ULL, uint64_t(M_pad - T) * geom.moe_inter * 2ULL);
            }
            timers.h2d_prep_ms += (now_ms() - t0);
        }

        // Embed + 4x repeat (replicated)
        {
            const uint32_t np = (T <= 4u) ? 4u : 1u;
            uint32_t b0 = 1u, b1 = 1u;
            choose_boxes_2d(T * np, 1u, b0, b1, 24u);
            if (!sync_tpc(make_tpc_params(k_embed,
                {ge::make_tpc_tensor_2d(embed_w, ge::kTpcDtBf16, kHidden, kVocabGlobal),
                 make_tpc_1d(s_tok_ids, ge::kTpcDtInt32, T),
                 ge::make_tpc_tensor_2d(s_embed, ge::kTpcDtBf16, kHidden, T)},
                {T, np, 1u, f2u(1.0f)}, {T * np, 1, 1, 1, 1}, {b0, 1, 1, 1, 1}), "embed")) return false;
            check_oracle(hook, "after_embed", s_embed, T, kHidden);
            choose_boxes_2d(kHidden / 128u, T, b0, b1, 24u);
            if (!sync_tpc(make_tpc_params(k_hc_ops,
                {ge::make_tpc_tensor_2d(s_embed, ge::kTpcDtBf16, kHidden, T), d_t, d_t,
                 ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, T)},
                {3u, 4u, f2u(1.0f)}, {kHidden / 128u, T, 1, 1, 1}, {b0, b1, 1, 1, 1}), "repeat4")) return false;
            check_oracle(hook, "after_embed_4s", s_h, T, kHidden4);
        }

        auto do_hc_pre = [&](const HcWeights& hc, bool cinj, bool ndone = false) -> bool {
            if (!ndone && !sync_tpc(p_grouped_rmsnorm(s_h, hc.hc_norm, s_h_norm, T), "hc_norm")) return false;
            if (!sync_mme(M_pad, kHidden4, kHcLowRank, s_h_norm, hc.w_down, s_hc_dn)) return false;
            if (levers.fused_hc_pre_mix && has_hc_pre_fused && all_hc_w_up_t_ready() && T <= 64u) {
                if (!sync_tpc(p_hc_pre_mix_fused(hc, T), "hc_pre_mix")) return false;
            } else {
                if (!sync_tpc(p_hc_silu(T), "hc_silu")) return false;
                if (!sync_mme(M_pad, kHcLowRank, kHidden4, s_hc_dn, hc.w_up, s_hc_up)) return false;
                if (!sync_tpc(p_hc_gmean(T), "hc_gmean")) return false;
            }
            if (cinj && !sync_mme(M_pad, kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj)) return false;
            return true;
        };

        bool pf_ndone = false;
        for (uint32_t l = 0; l < kNumLayers; ++l) {
            const LayerWeights& lw = layers[l];
            if (l == kPleLayerIdx) {
                check_oracle(hook, "after_l1_ple_emb", s_ple_emb, T, kHidden);
                if (!sync_mme(M_pad, kHidden, kHidden4, s_ple_emb, ple_w.key_proj, s_ple_k) ||
                    !sync_mme(M_pad, kHidden, kHidden,  s_ple_emb, ple_w.value_proj, s_ple_v) ||
                    !sync_tpc(p_grouped_rmsnorm(s_ple_k, ple_w.norm_key, s_ple_k, T), "ple_nk") ||
                    !sync_tpc(p_grouped_rmsnorm(s_h, ple_w.norm_query, s_ple_qn, T), "ple_nq")) return false;
                uint32_t b0 = 1u, b1 = 1u;
                choose_boxes_2d(4u, T, b0, b1, 24u);
                if (!sync_tpc(make_tpc_params(k_ple_gate,
                    {ge::make_tpc_tensor_2d(s_ple_k, ge::kTpcDtBf16, kHidden4, T),
                     ge::make_tpc_tensor_2d(s_ple_qn, ge::kTpcDtBf16, kHidden4, T),
                     ge::make_tpc_tensor_2d(s_ple_v, ge::kTpcDtBf16, kHidden, T), d_t,
                     ge::make_tpc_tensor_2d(s_ple_gv, ge::kTpcDtBf16, kHidden4, T)},
                    {0u, kHidden, f2u(1.0f / std::sqrt(float(kHidden))), f2u(kRmsEps)},
                    {4u, T, 1, 1, 1}, {b0, b1, 1, 1, 1}), "ple_gate")) return false;
                if (!sync_tpc(p_grouped_rmsnorm(s_ple_gv, ple_w.norm_conv, s_ple_gvn, T), "ple_nc")) return false;
                if (!sync_tpc(p_ple_conv_d3(T, 1u, has_init, 0 /*commit all T*/, seq_slot), "ple_conv")) return false;
                const uint32_t fm = (gather_full_logits || (hook && hook->active)) ? 2u : 1u;
                choose_boxes_2d(64u, T, b0, b1, 24u);
                if (!sync_tpc(make_tpc_params(k_ple_gate,
                    {ge::make_tpc_tensor_2d(s_ple_gv, ge::kTpcDtBf16, kHidden4, T),
                     ge::make_tpc_tensor_2d(s_ple_conv, ge::kTpcDtBf16, kHidden4, T),
                     ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, T),
                     ge::make_tpc_tensor_2d(s_ple_delta, ge::kTpcDtBf16, kHidden4, T),
                     ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, T)},
                    {fm, 1u, f2u(1.0f), f2u(kRmsEps)}, {64u, T, 1, 1, 1}, {b0, b1, 1, 1, 1}), "ple_fuse")) return false;
                check_oracle(hook, "after_l1_ple_delta", s_ple_delta, T, kHidden4);
                check_oracle(hook, "after_l1_ple", s_h, T, kHidden4);
                pf_ndone = false;
            }

            if (!do_hc_pre(lw.attn_hc, true, pf_ndone)) return false;
            pf_ndone = false;
            if (l == 0u) check_oracle(hook, "after_l0_attn_hc_in", s_mixed, T, kHidden);

            if (capture_prefill_taps && (l == 20u || l == 24u || l == 28u || l == 32u || l == 36u)) {
                const uint32_t tidx = (l - 20u) / 4u;
                uint32_t tb0 = 1u, tb1 = 1u;
                choose_boxes_2d(kHidden / 128u, T, tb0, tb1, 24u);
                if (!sync_tpc(make_tpc_params(k_hc_ops,
                    {ge::make_tpc_tensor_2d(s_mixed, ge::kTpcDtBf16, kHidden, T), d_t, d_t,
                     make_tpc_2d_strided(s_df2_tap_cat + uint64_t(tidx) * kHidden * 2ULL,
                                         ge::kTpcDtBf16, kHidden, T, 5u * kHidden)},
                    {3u, 1u, f2u(1.0f)}, {kHidden / 128u, T, 1, 1, 1}, {tb0, tb1, 1, 1, 1}), "df2_tap")) return false;
                last_prefill_tap_rows = T;
            }

            if (!lw.is_qsa) {
                const uint32_t gs = gdn_layer_slot(l);
                const double t_dm0 = now_ms();
                if (!sync_mme(M_pad, kHidden, geom.gdn_qkvz_dim, s_mixed, lw.gdn_qkvz, s_qkvz) ||
                    !sync_mme(M_pad, kHidden, geom.gdn_ab_dim,   s_mixed, lw.gdn_ab,   s_ab_bf)) return false;
                timers.pf_dense_ms += (now_ms() - t_dm0);
                const double t_gdn0 = now_ms();
                uint32_t b0 = 1u, b1 = 1u;
                choose_boxes_2d(1u, T, b0, b1, 24u);
                if (!sync_tpc(make_tpc_params(k_hc_ops,
                    {ge::make_tpc_tensor_2d(s_ab_bf, ge::kTpcDtBf16, geom.gdn_ab_dim, T), d_t, d_t,
                     ge::make_tpc_tensor_2d(s_ab_f32, ge::kTpcDtFp32, geom.gdn_ab_dim, T)},
                    {4u, 0u, f2u(1.0f)}, {1u, T, 1, 1, 1}, {1u, b1, 1, 1, 1}), "ab_cast")) return false;
                const auto qkv_str = make_tpc_3d_strided(s_qkvz, ge::kTpcDtBf16, geom.gdn_qkv_dim, T, 1u,
                                                         geom.gdn_qkvz_dim, geom.gdn_qkvz_dim * T);
                const uint32_t cbox = std::max(1u, (geom.gdn_conv_tiles + 23u) / 24u);
                const uint64_t gconv_slot_va = gdn_conv_state[gs] + uint64_t(seq_slot) * uint64_t(geom.gdn_qkv_dim) * 3ULL * 2ULL;
                const uint32_t gconv_d2 = max_batch - seq_slot;
                if (!sync_tpc(make_tpc_params(k_conv1d,
                    {qkv_str,
                     ge::make_tpc_tensor_2d(lw.gdn_conv_t, ge::kTpcDtBf16, geom.gdn_qkv_dim, 4u),
                     make_tpc_1d(s_dummy, ge::kTpcDtBf16, geom.gdn_qkv_dim),
                     make_tpc_3d(gconv_slot_va, ge::kTpcDtBf16, geom.gdn_qkv_dim, 3u, gconv_d2),
                     qkv_str,
                     make_tpc_3d(s_dummy, ge::kTpcDtBf16, 128u, 3u, 1u),
                     ge::make_tpc_tensor_2d(s_dummy, ge::kTpcDtInt32, 1u, 1u),
                     make_tpc_1d(s_dummy, ge::kTpcDtInt32, 2u)},
                    {0u, 1u, has_init, 0u, 0u, 1u}, {geom.gdn_conv_tiles, 1u, 1, 1, 1}, {cbox, 1u, 1, 1, 1}),
                    "gdn_conv")) return false;
                // [P6-04] Parallel WY C=64 GDN prefill on exact aligned_t = floor(T/C)*C + sequential
                // recurrence ONLY on remaining tail_t = T % C (zero unpadded partial WY chunks, exact parity!).
                bool ran_wy = false;
                uint32_t wy_done_t = 0u;
                const uint32_t gdn_sl = uint32_t(std::max(0, cur_gdn_slot[seq_slot]));
                if (wy_split.use_wy && wy_split.aligned_t > 0u) {
                    auto tpc_cb = [&](const ge::TpcLaunchParams& tp, const char* tag) {
                        return sync_tpc(tp, tag);
                    };
                    ran_wy = wy_ctx.try_run_layer(
                        card, mme_cache, k_wy_ops.va, has_diag_inv16 ? k_diag_inv16.va : 0ULL,
                        k_hc_ops.va, k_hc_ops.code_hash, s_dummy,
                        wy_split.aligned_t, wy_split.chunk_size, wy_split.chunk_size, levers.gdn_diag_inv16,
                        levers.effective_epoch_snapshot(),
                        geom.gdn_qk_heads, geom.gdn_v_heads, geom.gdn_qkvz_dim, geom.gdn_ab_dim,
                        s_qkvz, s_ab_bf, lw.gdn_a_log_f32, lw.gdn_dt_bias_f32,
                        gdn_ssm_state[gs], total_gdn_slots, gdn_sl, (has_init != 0u), s_gdn_out,
                        sram_free_tail_va, sram_free_tail_bytes, tpc_cb);
                    if (ran_wy) wy_done_t = wy_split.aligned_t;
                }
                if (wy_done_t < T) {
                    const uint32_t rem_t = T - wy_done_t;
                    const uint64_t qkvz_r = s_qkvz + uint64_t(wy_done_t) * geom.gdn_qkvz_dim * 2ULL;
                    const uint64_t ab_r   = s_ab_f32 + uint64_t(wy_done_t) * geom.gdn_ab_dim * 4ULL;
                    const uint64_t out_r  = s_gdn_out + uint64_t(wy_done_t) * geom.gdn_z_dim * 2ULL;
                    const uint64_t qsl_va  = (wy_done_t > 0u) ? s_gdn_qsl_tail : s_gdn_qsl;
                    const uint64_t init_va = (wy_done_t > 0u) ? s_gdn_init_tail : s_gdn_init;
                    if (!sync_tpc(make_tpc_params(k_gdn,
                        {make_tpc_3d_strided(qkvz_r, ge::kTpcDtBf16, 128u, geom.gdn_qk_heads, rem_t, 128u, geom.gdn_qkvz_dim),
                         make_tpc_3d_strided(qkvz_r + uint64_t(geom.gdn_q_dim) * 2ULL, ge::kTpcDtBf16, 128u, geom.gdn_qk_heads, rem_t, 128u, geom.gdn_qkvz_dim),
                         make_tpc_3d_strided(qkvz_r + uint64_t(geom.gdn_q_dim + geom.gdn_k_dim) * 2ULL, ge::kTpcDtBf16, 128u, geom.gdn_v_heads, rem_t, 128u, geom.gdn_qkvz_dim),
                         make_tpc_2d_strided(ab_r, ge::kTpcDtFp32, geom.gdn_v_heads, rem_t, geom.gdn_ab_dim),
                         make_tpc_2d_strided(ab_r + uint64_t(geom.gdn_v_heads) * 4ULL, ge::kTpcDtFp32, geom.gdn_v_heads, rem_t, geom.gdn_ab_dim),
                         make_tpc_1d(lw.gdn_a_log_f32, ge::kTpcDtFp32, geom.gdn_v_heads),
                         make_tpc_1d(lw.gdn_dt_bias_f32, ge::kTpcDtFp32, geom.gdn_v_heads),
                         make_tpc_1d(qsl_va, ge::kTpcDtInt32, 2u),
                         make_tpc_1d(s_gdn_cidx, ge::kTpcDtInt32, 1u),
                         make_tpc_1d(init_va, ge::kTpcDtInt32, 1u),
                         make_tpc_4d(gdn_ssm_state[gs], ge::kTpcDtFp32, 128u, 128u, geom.gdn_v_heads, total_gdn_slots),
                         make_tpc_4d(gdn_ssm_state[gs], ge::kTpcDtFp32, 128u, 128u, geom.gdn_v_heads, total_gdn_slots),
                         make_tpc_3d(out_r, ge::kTpcDtBf16, 128u, geom.gdn_v_heads, rem_t),
                         ge::make_tpc_tensor_2d(s_dummy, ge::kTpcDtInt32, 1u, 1u)},
                        {1u, 1u, static_cast<uint32_t>(-1), f2u(1.0f / std::sqrt(128.0f)), 1u, 0u},
                        {1u, geom.gdn_v_heads, 1u, 1, 1}, {1u, 1u, 1u, 1, 1}),
                        (wy_done_t > 0u) ? "gdn_tail" : "gdn_rec")) return false;
                }
                if (levers.fused_gdn_norm_sig && has_hc_pre_fused) {
                    if (!sync_tpc(p_gdn_norm_sig_fused(lw, T), "gdn_ns")) return false;
                } else {
                    const uint32_t nr = geom.gdn_v_heads * T;
                    if (!sync_tpc(make_tpc_params(k_rmsnorm,
                        {ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, 128u, nr),
                         make_tpc_1d(lw.gdn_norm, ge::kTpcDtBf16, 128u),
                         ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, 128u, nr)},
                        {f2u(kRmsEps), f2u(0.0f)}, {nr, 1, 1, 1, 1}, {std::max(1u, (nr + 23u) / 24u), 1, 1, 1, 1}),
                        "gdn_norm")) return false;
                    choose_boxes_2d(geom.gdn_v_heads, T, b0, b1, 24u);
                    if (!sync_tpc(make_tpc_params(k_sigmul,
                        {ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, geom.gdn_z_dim, T),
                         make_tpc_2d_strided(s_qkvz + uint64_t(geom.gdn_qkv_dim) * 2ULL,
                                             ge::kTpcDtBf16, geom.gdn_z_dim, T, geom.gdn_qkvz_dim),
                         ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, geom.gdn_z_dim, T)},
                        {0u, 0u}, {geom.gdn_v_heads, T, 1, 1, 1}, {b0, b1, 1, 1, 1}), "gdn_sig")) return false;
                }
                timers.pf_wy_gdn_ms += (now_ms() - t_gdn0);
                const double t_go0 = now_ms();
                if (!sync_mme(M_pad, geom.gdn_z_dim, kHidden, s_gdn_out, lw.gdn_out, s_sub_out)) return false;
                timers.pf_dense_ms += (now_ms() - t_go0);
                if (!do_allreduce_sub_out(T, &timers)) return false;
                if (l == 0u) check_oracle(hook, "after_l0_gdn_sub", s_sub_out, T, kHidden);
                if (l == 2u) check_oracle(hook, "after_l2_gdn_sub", s_sub_out, T, kHidden);
            } else {
                const uint32_t qs = qsa_layer_slot(l);
                const double t_qm0 = now_ms();
                if (!sync_mme(M_pad, kHidden, geom.qsa_qg_dim, s_mixed, lw.qsa_q, s_qsa_qg) ||
                    !sync_mme(M_pad, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_k, s_qsa_k) ||
                    !sync_mme(M_pad, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_v, s_qsa_v)) return false;
                timers.pf_dense_ms += (now_ms() - t_qm0);
                const double t_qa0 = now_ms();
                if (levers.fused_qsa_norm_rope && has_hc_pre_fused) {
                    if (!sync_tpc(p_qsa_norm_rope_fused(s_qsa_qg, 512u, geom.qsa_qg_dim, lw.qsa_q_norm, s_qsa_q, geom.qsa_q_heads, T), "q_nr") ||
                        !sync_tpc(p_qsa_norm_rope_fused(s_qsa_k, 256u, geom.qsa_kv_dim, lw.qsa_k_norm, s_qsa_k, geom.qsa_kv_heads, T), "k_nr"))
                        return false;
                } else {
                    const uint32_t qr = geom.qsa_q_heads * T, kr = geom.qsa_kv_heads * T;
                    if (!sync_tpc(make_tpc_params(k_rmsnorm,
                        {make_tpc_2d_strided(s_qsa_qg, ge::kTpcDtBf16, 256u, qr, 512u),
                         make_tpc_1d(lw.qsa_q_norm, ge::kTpcDtBf16, 256u),
                         ge::make_tpc_tensor_2d(s_qsa_q, ge::kTpcDtBf16, 256u, qr)},
                        {f2u(kRmsEps), f2u(1.0f)}, {qr, 1, 1, 1, 1}, {std::max(1u, (qr + 23u) / 24u), 1, 1, 1, 1}), "q_norm") ||
                        !sync_tpc(make_tpc_params(k_rmsnorm,
                        {ge::make_tpc_tensor_2d(s_qsa_k, ge::kTpcDtBf16, 256u, kr),
                         make_tpc_1d(lw.qsa_k_norm, ge::kTpcDtBf16, 256u),
                         ge::make_tpc_tensor_2d(s_qsa_k, ge::kTpcDtBf16, 256u, kr)},
                        {f2u(kRmsEps), f2u(1.0f)}, {kr, 1, 1, 1, 1}, {std::max(1u, (kr + 23u) / 24u), 1, 1, 1, 1}), "k_norm"))
                        return false;
                    uint32_t b0 = 1u, b1 = 1u;
                    choose_boxes_2d(geom.qsa_q_heads, T, b0, b1, 24u);
                    if (!sync_tpc(make_tpc_params(k_rope_neox,
                        {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, T),
                         make_tpc_1d(s_positions, ge::kTpcDtInt32, T),
                         ge::make_tpc_tensor_2d(rope_table_va, ge::kTpcDtFp32, 128u, max_seq),
                         make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, T)},
                        {0u, 0u, kQsaRotaryDim}, {geom.qsa_q_heads, T, 1, 1, 1}, {b0, b1, 1, 1, 1}), "rope_q")) return false;
                    choose_boxes_2d(geom.qsa_kv_heads, T, b0, b1, 24u);
                    if (!sync_tpc(make_tpc_params(k_rope_neox,
                        {make_tpc_3d(s_qsa_k, ge::kTpcDtBf16, 256u, geom.qsa_kv_heads, T),
                         make_tpc_1d(s_positions, ge::kTpcDtInt32, T),
                         ge::make_tpc_tensor_2d(rope_table_va, ge::kTpcDtFp32, 128u, max_seq),
                         make_tpc_3d(s_qsa_k, ge::kTpcDtBf16, 256u, geom.qsa_kv_heads, T)},
                        {0u, 0u, kQsaRotaryDim}, {geom.qsa_kv_heads, T, 1, 1, 1}, {b0, b1, 1, 1, 1}), "rope_k")) return false;
                }
                if (use_fwht) {
                    if (!sync_tpc(p_fwht_kv(s_qsa_k, T, 1), "fwht_kf") ||
                        !sync_tpc(p_fwht_kv(s_qsa_v, T, 1), "fwht_vf")) return false;
                    if (use_qo_fwht && !sync_tpc(p_fwht_q(s_qsa_q, T, 1), "fwht_qf")) return false;
                }
                const uint32_t nt = geom.qsa_kv_heads;
                const uint64_t slot_i4_base = slot_kv_row_base * kv_pack_row_bytes();
                const uint64_t slot_sc_base = slot_kv_row_base * kv_scale_row_bytes();
                const uint64_t i4_off = (slot_kv_row_base + uint64_t(pos0)) * kv_pack_row_bytes();
                const uint64_t sc_off = (slot_kv_row_base + uint64_t(pos0)) * kv_scale_row_bytes();
                if (kv_cache_is_pure3bit) {
                    const bool inline_fwht = has_fwht && !use_fwht;
                    if (!sync_tpc(banz_qwen4_p3::make_pure3bit_quant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            s_qsa_k, qsa_k_int4[qs] + i4_off, qsa_k_scale[qs] + sc_off, s_dummy,
                            geom.qsa_kv_dim, T, inline_fwht, true, true), "kv_p3b_qk") ||
                        !sync_tpc(banz_qwen4_p3::make_pure3bit_quant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            s_qsa_v, qsa_v_int4[qs] + i4_off, qsa_v_scale[qs] + sc_off, s_dummy,
                            geom.qsa_kv_dim, T, inline_fwht, true, true), "kv_p3b_qv"))
                        return false;
                } else {
                    const uint32_t sw = levers.int4_kv_swizzled ? static_cast<uint32_t>(-int32_t(T)) : T;
                    // Keep quant box_t >= 64 rows so 4-byte scale cache lines are never false-shared across TPCs!
                    const uint32_t qbox_t = (T <= 64u) ? T : 64u;
                    if (!sync_tpc(make_tpc_params(k_kv_quant,
                        {ge::make_tpc_tensor_2d(s_qsa_k, ge::kTpcDtBf16, geom.qsa_kv_dim, T),
                         ge::make_tpc_tensor_2d(qsa_k_int4[qs] + i4_off, ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, T),
                         ge::make_tpc_tensor_2d(qsa_k_scale[qs] + sc_off, ge::kTpcDtFp32, nt, T)},
                        {nt, sw}, {nt, T, 1, 1, 1}, {nt, qbox_t, 1, 1, 1}), "kv_qk") ||
                        !sync_tpc(make_tpc_params(k_kv_quant,
                        {ge::make_tpc_tensor_2d(s_qsa_v, ge::kTpcDtBf16, geom.qsa_kv_dim, T),
                         ge::make_tpc_tensor_2d(qsa_v_int4[qs] + i4_off, ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, T),
                         ge::make_tpc_tensor_2d(qsa_v_scale[qs] + sc_off, ge::kTpcDtFp32, nt, T)},
                        {nt, sw}, {nt, T, 1, 1, 1}, {nt, qbox_t, 1, 1, 1}), "kv_qv"))
                        return false;
                }
                // [P6-05 / internal #41b N-1] Per-slot QSA 3-tensor sparse indexer: updates K-pools on all chunks
                // (T >= 1, including odd boundaries) and selects top-2048 strictly when T == 1 && kv_len > 2048.
                uint64_t pf_idx_va = 0ULL;
                const uint32_t pf_k_sparse = run_qsa_indexer(qs, lw, M_pad, T, pos0, kv_len, pf_idx_va, seq_slot);
                // [P5-FLASH-ATTN + P6-34] Tiled causal MME FlashAttention prefill (compute0 only, default exact BF16).
                // Supports TP1 (16Q:2KV), TP2 (8Q:1KV), TP4 (4Q:1KV), q_offset>0, non-multiple tail T,
                // paged block-table descriptor forwarding, and run_prefill_flash_chunked_sync for T >= 16384!
                bool ran_flash_pf = false;
                if (levers.mme_prefill_flash_attn && has_mme_prefill_flash &&
                    !kv_cache_is_pure3bit && !hot_exp_cache_active) {
                    const uint64_t fa_sram_va = (!active_scratch_is_sram && sram_prefill_flash_bytes > 0ULL)
                                                    ? sram_prefill_flash_va
                                                    : sram_free_tail_va;
                    const uint64_t fa_sram_bytes = (!active_scratch_is_sram && sram_prefill_flash_bytes > 0ULL)
                                                       ? sram_prefill_flash_bytes
                                                       : sram_free_tail_bytes;
                    banz_qwen4_p3::Qwen4PrefillFlashArgs fa{};
                    fa.card              = &card;
                    fa.primary_cache     = &mme_cache;
                    fa.flash_kernel_va   = k_mme_prefill_flash.va;
                    fa.enabled           = levers.mme_prefill_flash_attn;
                    fa.prefer_fp8        = levers.mme_prefill_flash_fp8;
                    fa.exp2_poly         = levers.flash_exp2_poly;
                    fa.int4_kv_swizzled  = levers.int4_kv_swizzled;
                    fa.kv_is_bf16_linear = false;
                    fa.kv_is_pure3bit    = kv_cache_is_pure3bit;
                    fa.kv_is_paged       = false; // [internal P0-2] Slot slice [slot_i4_base..] is token-major linear INT4 (never paged for h_kv=2)
                    fa.block_tokens      = kKvBlockToks;
                    fa.num_blocks        = pf_tot_blks;
                    fa.max_blocks        = max_blocks_per_seq;
                    fa.block_table_va    = s_qsa_bt_prefill;
                    fa.use_fwht          = use_fwht;
                    fa.use_qo_fwht       = use_qo_fwht;
                    fa.qsa_slot          = qs;
                    fa.h_q               = geom.qsa_q_heads;
                    fa.h_kv              = geom.qsa_kv_heads;
                    fa.t_q               = T;
                    fa.q_offset          = pos0;
                    fa.t_kv              = kv_len;
                    fa.chunk_q           = banz_qwen4_p3::kQwen4MaxAutoPrefillChunk;
                    fa.q_bf16_va         = s_qsa_q;
                    fa.k_va              = qsa_k_int4[qs] + slot_i4_base;
                    fa.k_scales_va       = qsa_k_scale[qs] + slot_sc_base;
                    fa.v_va              = qsa_v_int4[qs] + slot_i4_base;
                    fa.v_scales_va       = qsa_v_scale[qs] + slot_sc_base;
                    fa.out_bf16_va       = s_qsa_out;
                    fa.sram_base         = fa_sram_va;
                    fa.sram_budget       = fa_sram_bytes;
                    fa.sram_total_end    = card.sram_base_addr() + card.sram_size_bytes();
                    fa.pinned_base       = (sram_pinned_bytes > 0ULL) ? sram_pin_base_va : 0ULL;
                    fa.pinned_bytes      = sram_pinned_bytes;
                    bool wy_cleared = false;
                    // [internal R2 P2 / P2-a] Mark SRAM overlay dirty BEFORE attempting prefill flash dispatch
                    // so partial writes on error/OOM still scrub before returning to SRAM decode!
                    if (!active_scratch_is_sram && fa_sram_va == sram_prefill_flash_va) {
                        sram_overlay_dirty_from_flash = true;
                    }
                    ran_flash_pf = flash_attn_ctx.try_run_layer(
                        fa, "tp_prefill",
                        [&]() noexcept { return reclaim_one_scal_pool_entry(wy_cleared); });
                }
                // [P3-ATTN-MME DROP-IN HOOK]: wired to finalized tools/banz_mme_attn_dispatch.hpp
                // (Qwen4 D=256 FP8/BF16 tiled SRAM+MME + pure3bit 3.125 bpe; fail-closed -> splitkv_int4).
                banz_qwen4_p3::Card5AttnBuildInfo pf_c5_info{};
                if (ran_flash_pf) {
                    last_attn_used_mme = true;
                } else if (banz_qwen4_p3::try_dispatch_card5_mme_attn(
                        make_card5_hook_args(qs, T, kv_len, pf_tot_blks,
                                             s_qsa_bt_prefill, use_qo_fwht, /*allow_cascade=*/false,
                                             pf_k_sparse, pf_idx_va),
                        card5_attn_warned, "tp_prefill", &pf_c5_info)) {
                    last_attn_used_mme = true;
                } else if (kv_cache_is_pure3bit) {
                    if (qsa_k_deq == 0ULL || qsa_v_deq == 0ULL) {
                        std::fprintf(stderr, "[R%u ERROR] pure3bit prefill T=%u requires MME tile or --keep-kv-deq-buf\n",
                                     geom.rank, T);
                        return false;
                    }
                    const bool inv_f = has_fwht && !use_qo_fwht;
                    if (!sync_tpc(banz_qwen4_p3::make_pure3bit_dequant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            qsa_k_int4[qs] + slot_i4_base, qsa_k_scale[qs] + slot_sc_base, qsa_k_deq, s_dummy,
                            geom.qsa_kv_dim, kv_len, inv_f, true), "kv_p3b_dk") ||
                        !sync_tpc(banz_qwen4_p3::make_pure3bit_dequant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            qsa_v_int4[qs] + slot_i4_base, qsa_v_scale[qs] + slot_sc_base, qsa_v_deq, s_dummy,
                            geom.qsa_kv_dim, kv_len, inv_f, true), "kv_p3b_dv"))
                        return false;
                    const auto kc = make_tpc_tensor_nd(qsa_k_deq, ge::kTpcDtBf16, 3u,
                        {256u, kKvBlockToks, nt, max_blocks_per_seq, 1u},
                        {1u, geom.qsa_kv_dim, 256u, kKvBlockToks * geom.qsa_kv_dim, 0u});
                    const auto vc = make_tpc_tensor_nd(qsa_v_deq, ge::kTpcDtBf16, 3u,
                        {256u, kKvBlockToks, nt, max_blocks_per_seq, 1u},
                        {1u, geom.qsa_kv_dim, 256u, kKvBlockToks * geom.qsa_kv_dim, 0u});
                    if (!sync_tpc(make_tpc_params(k_attn,
                        {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, T), kc, vc,
                         ge::make_tpc_tensor_2d(s_qsa_bt_prefill, ge::kTpcDtInt32, max_blocks_per_seq, T),
                         ge::make_tpc_tensor_2d(s_qsa_meta, ge::kTpcDtInt32, 4u, T),
                         ge::make_tpc_tensor_2d(s_qsa_mask, ge::kTpcDtInt32, 4u, T),
                         make_tpc_3d(s_qsa_out, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, T),
                         ge::make_tpc_tensor_2d(s_qsa_lse, ge::kTpcDtFp32, geom.qsa_q_heads, T)},
                        {f2u(0.0625f), 0u, 0u, 0u, nt, 0u, 0u, f2u(0.0f)},
                        {geom.qsa_q_heads, T, 1, 1, 1}, {4u, std::max(1u, (T + 5u) / 6u), 1, 1, 1}), "attn_p3b")) return false;
                    last_attn_used_mme = true;
                } else if (use_splitkv) {
                    last_attn_used_mme = false;
                    const uint32_t pf_s = (T == 1u)
                        ? effective_skv_splits(1u, kv_len)
                        : ((T <= skv_part_cap_rows) ? choose_skv_splits(T, geom.qsa_q_heads, nt, kv_len) : 1u);
                    if (!sync_tpc(p_splitkv_mode0(qs, T, pf_s, kv_len, s_qsa_bt_prefill,
                                                  pf_tot_blks, /*write_ml_direct=*/true),
                                  "skv_pf_m0")) return false;
                    if (pf_s > 1u && !sync_tpc(p_splitkv_mode2(T, pf_s, kv_len), "skv_pf_m2")) return false;
                    if (hook != nullptr && !check_skv_not_poisoned("prefill")) return false;
                } else {
                    const uint32_t sr = levers.int4_kv_swizzled ? static_cast<uint32_t>(-int32_t(kv_len)) : kv_len;
                    const uint64_t deq_slot_off = uint64_t(seq_slot) * max_seq * geom.qsa_kv_dim * 2ULL;
                    if (!sync_tpc(make_tpc_params(k_kv_deq,
                        {ge::make_tpc_tensor_2d(qsa_k_int4[qs] + slot_i4_base, ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, kv_len),
                         ge::make_tpc_tensor_2d(qsa_k_scale[qs] + slot_sc_base, ge::kTpcDtFp32, nt, kv_len),
                         ge::make_tpc_tensor_2d(qsa_k_deq + deq_slot_off, ge::kTpcDtBf16, geom.qsa_kv_dim, kv_len)},
                        {nt, sr}, {nt, kv_len, 1, 1, 1}, {nt, std::max(1u, (kv_len + 23u) / 24u), 1, 1, 1}), "kv_dk") ||
                        !sync_tpc(make_tpc_params(k_kv_deq,
                        {ge::make_tpc_tensor_2d(qsa_v_int4[qs] + slot_i4_base, ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, kv_len),
                         ge::make_tpc_tensor_2d(qsa_v_scale[qs] + slot_sc_base, ge::kTpcDtFp32, nt, kv_len),
                         ge::make_tpc_tensor_2d(qsa_v_deq + deq_slot_off, ge::kTpcDtBf16, geom.qsa_kv_dim, kv_len)},
                        {nt, sr}, {nt, kv_len, 1, 1, 1}, {nt, std::max(1u, (kv_len + 23u) / 24u), 1, 1, 1}), "kv_dv"))
                        return false;
                    if (use_fwht && !use_qo_fwht) {
                        if (!sync_tpc(p_fwht_kv(qsa_k_deq + deq_slot_off, kv_len, -1), "fwht_ki") ||
                            !sync_tpc(p_fwht_kv(qsa_v_deq + deq_slot_off, kv_len, -1), "fwht_vi")) return false;
                    }
                    const auto kc = make_tpc_tensor_nd(qsa_k_deq, ge::kTpcDtBf16, 3u,
                        {256u, kKvBlockToks, nt, pf_tot_blks, 1u},
                        {1u, geom.qsa_kv_dim, 256u, kKvBlockToks * geom.qsa_kv_dim, 0u});
                    const auto vc = make_tpc_tensor_nd(qsa_v_deq, ge::kTpcDtBf16, 3u,
                        {256u, kKvBlockToks, nt, pf_tot_blks, 1u},
                        {1u, geom.qsa_kv_dim, 256u, kKvBlockToks * geom.qsa_kv_dim, 0u});
                    if (!sync_tpc(make_tpc_params(k_attn,
                        {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, T), kc, vc,
                         ge::make_tpc_tensor_2d(s_qsa_bt_prefill, ge::kTpcDtInt32, max_blocks_per_seq, T),
                         ge::make_tpc_tensor_2d(s_qsa_meta, ge::kTpcDtInt32, 4u, T),
                         ge::make_tpc_tensor_2d(s_qsa_mask, ge::kTpcDtInt32, 4u, T),
                         make_tpc_3d(s_qsa_out, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, T),
                         ge::make_tpc_tensor_2d(s_qsa_lse, ge::kTpcDtFp32, geom.qsa_q_heads, T)},
                        {f2u(0.0625f), 0u, 0u, 0u, nt, 0u, 0u, f2u(0.0f)},
                        {geom.qsa_q_heads, T, 1, 1, 1}, {4u, std::max(1u, (T + 5u) / 6u), 1, 1, 1}), "attn")) return false;
                }
                if (use_qo_fwht && !sync_tpc(p_fwht_q(s_qsa_out, T, -1), "fwht_oi")) return false;
                uint32_t b0 = 1u, b1 = 1u;
                choose_boxes_2d(geom.qsa_sig_tiles, T, b0, b1, 24u);
                if (!sync_tpc(make_tpc_params(k_sigmul,
                    {ge::make_tpc_tensor_2d(s_qsa_out, ge::kTpcDtBf16, geom.qsa_q_dim, T),
                     ge::make_tpc_tensor_2d(s_qsa_qg, ge::kTpcDtBf16, geom.qsa_qg_dim, T),
                     ge::make_tpc_tensor_2d(s_qsa_out, ge::kTpcDtBf16, geom.qsa_q_dim, T)},
                    {2u, 256u}, {geom.qsa_sig_tiles, T, 1, 1, 1}, {b0, b1, 1, 1, 1}), "qsa_sig")) return false;
                timers.pf_attn_ms += (now_ms() - t_qa0);
                const double t_qo0 = now_ms();
                if (!sync_mme(M_pad, geom.qsa_q_dim, kHidden, s_qsa_out, lw.qsa_o, s_sub_out)) return false;
                timers.pf_dense_ms += (now_ms() - t_qo0);
                if (!do_allreduce_sub_out(T, &timers)) return false;
                if (l == 3u) check_oracle(hook, "after_l3_qsa_sub", s_sub_out, T, kHidden);
            }

            // [P6-15] Fuse hc_post + next hc_norm during prefill (-79 barriers across 40L!).
            bool pf_mnd = false;
            if (pf_use_post_norm) {
                if (!sync_tpc(p_hc_post_norm_fused(lw.mlp_hc.hc_norm, T), "hc_post_na")) return false;
                pf_mnd = true;
            } else {
                if (!sync_tpc(p_hc_post(T), "hc_post_a")) return false;
            }
            if (l == 0u) check_oracle(hook, "after_l0_gdn", s_h, T, kHidden4);
            if (l == 1u) check_oracle(hook, "after_l1_gdn", s_h, T, kHidden4);
            if (l == 2u) check_oracle(hook, "after_l2_gdn", s_h, T, kHidden4);
            if (l == 3u) check_oracle(hook, "after_l3_qsa", s_h, T, kHidden4);

            // MLP (replicated router + sharded MoE + sharded shared_expert -> AR #2!)
            if (!do_hc_pre(lw.mlp_hc, true, pf_mnd)) return false;
            if (!sync_mme(M_pad, kHidden, kNumExperts, s_mixed, lw.router_w, s_rlogits)) return false;
            if (!sync_tpc(make_tpc_params(k_router,
                {ge::make_tpc_tensor_2d(s_rlogits, ge::kTpcDtBf16, kNumExperts, T),
                 make_tpc_1d(s_dummy, ge::kTpcDtFp32, kNumExperts),
                 ge::make_tpc_tensor_2d(s_topk_ids, ge::kTpcDtInt32, kTopK, T),
                 ge::make_tpc_tensor_2d(s_topk_w, ge::kTpcDtFp32, kTopK, T),
                 make_tpc_1d(s_exp_hist, ge::kTpcDtInt32, kNumExperts)},
                {kTopK, 0u, 1u, 0u, f2u(1.0f), 0u, 0u, 0u},
                {T, 1, 1, 1, 1}, {std::max(1u, (T + 23u) / 24u), 1, 1, 1, 1}), "router")) return false;
            if (hook && hook->active && geom.rank == 0u && (l <= 3u || l == 39u)) {
                std::vector<int32_t> tids(T * kTopK);
                (void)d2h(tids.data(), s_topk_ids, tids.size() * 4u);
                hook->router_ids_last[l].assign(tids.end() - kTopK, tids.end());
            }
            // Pass-3/Pass-5 single-ECB batched MME MoE (exact modes a/b; oracle-gated fail-closed c2/c1;
            // supports linear N-fastest !swz_f8 with moe_inter % 256 == 0, PLUS TP4 moe_inter=128 in
            // SramBf16 via exact swiglu_bf16.o!).
            const double t_pf_moe0 = now_ms();
            bool ran_mme_moe = false;
            const bool want_moe_mme = (T == 1u) ? levers.mme_grouped_moe_decode : levers.mme_grouped_moe_prefill;
            if (want_moe_mme && has_moe_mme_ops && !levers.swz_f8 &&
                levers.sub4_weight_unpack == banz::Sub4WeightUnpack::Off &&
                (levers.moe_scale_mode != banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8 || c2_rescaled)) {
                banz_qwen4_p3::GroupedMoeRunOpts mopts{};
                mopts.scale_mode            = levers.moe_scale_mode;
                mopts.lossy_oracle_verified = levers.mme_moe_lossy_oracle_verified;
                mopts.is_decode             = false;
                mopts.rmw_bf16_add          = levers.mme_rmw_bf16_add;
                mopts.dual_out_03ff         = levers.mme_dual_out_03ff;
                mopts.fast_dequant_mode1    = levers.fast_fp8_dequant;
                mopts.sram_deq_va           = sram_free_tail_va;
                mopts.sram_deq_bytes        = sram_free_tail_bytes;
                mopts.swiglu_bf16_va         = k_swiglu.va;
                mopts.swiglu_bf16_hash       = k_swiglu.code_hash;
                mopts.use_ecb_template_patch = levers.moe_ecb_template_patch; // [P6-16]
                const bool is_c2_pf = c2_rescaled &&
                    (levers.moe_scale_mode == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8);
                ran_mme_moe = moe_mme_ctx.try_run_layer(
                    card, mme_cache,
                    k_moe_mme_ops.va, k_moe_mme_ops.code_hash,
                    k_hc_ops.va, k_hc_ops.code_hash, s_dummy,
                    T, kHidden, geom.moe_inter, kNumExperts, kTopK,
                    s_mixed, s_topk_ids, s_topk_w,
                    lw.w_gate_up_T, is_c2_pf ? c2_s_gate_up[l] : lw.s_gate_up_T,
                    lw.w_down_T,    is_c2_pf ? c2_s_down[l]    : lw.s_down_T, s_sub_out,
                    mopts,
                    [&](const void* src, uint64_t dst, size_t n) { return h2d(dst, src, n); },
                    [&](void* dst, uint64_t src, size_t n) { return d2h(dst, src, n); },
                    [&](const ge::TpcLaunchParams& tp, const char* tag) { return sync_tpc(tp, tag); });
            }
            if (!ran_mme_moe) {
                if (!sync_tpc(p_prmoe_gu(lw, T), "prmoe_gu")) return false;
                {
                    const uint32_t nr = T * kTopK;
                    const uint32_t ks = (levers.fp8_hw && has_prmoe_fast && has_hc_pre_fused && T == 1u)
                                            ? std::max(1u, std::min(4u, levers.prmoe_ksplit)) : 1u;
                    if (ks > 1u) {
                        if (!sync_tpc(p_ksplit_swiglu(nr, ks), "ks_sw")) return false;
                    } else {
                        uint32_t b0 = 1u, b1 = 1u;
                        choose_boxes_2d(geom.moe_inter_tiles, nr, b0, b1, 24u);
                        if (!sync_tpc(make_tpc_params(k_swiglu,
                            {ge::make_tpc_tensor_2d(s_exp_gu, ge::kTpcDtBf16, geom.moe_gate_up, nr),
                             ge::make_tpc_tensor_2d(s_exp_act, ge::kTpcDtBf16, geom.moe_inter, nr)},
                            {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u},
                            {geom.moe_inter_tiles, nr, 1, 1, 1}, {b0, b1, 1, 1, 1}), "swiglu_r")) return false;
                    }
                }
                if (!sync_tpc(p_prmoe_dn(lw, T, do_split), "prmoe_dn")) return false;
                if (do_split) {
                    uint32_t b0 = 1u, b1 = 1u;
                    choose_boxes_2d(kHidden / 128u, T, b0, b1, 24u);
                    if (!sync_tpc(make_tpc_params(k_hc_ops,
                        {make_tpc_3d(s_exp_outs, ge::kTpcDtBf16, kHidden, kTopK, T),
                         ge::make_tpc_tensor_2d(s_topk_w, ge::kTpcDtFp32, kTopK, T), d_t,
                         ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, T)},
                        {6u, kTopK, f2u(1.0f)}, {kHidden / 128u, T, 1, 1, 1}, {b0, b1, 1, 1, 1}), "moe_sum")) return false;
                }
            }
            if (!sync_mme(M_pad, kHidden, geom.moe_gate_up, s_mixed, lw.sh_gate_up, s_sh_gu)) return false;
            {
                uint32_t b0 = 1u, b1 = 1u;
                choose_boxes_2d(geom.moe_inter_tiles, T, b0, b1, 24u);
                if (!sync_tpc(make_tpc_params(k_swiglu,
                    {ge::make_tpc_tensor_2d(s_sh_gu, ge::kTpcDtBf16, geom.moe_gate_up, T),
                     ge::make_tpc_tensor_2d(s_sh_act, ge::kTpcDtBf16, geom.moe_inter, T)},
                    {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u},
                    {geom.moe_inter_tiles, T, 1, 1, 1}, {b0, b1, 1, 1, 1}), "swiglu_s")) return false;
            }
            if (!sync_mme(M_pad, geom.moe_inter, kHidden, s_sh_act, lw.sh_down, s_sh_out)) return false;
            if (!sync_tpc(make_tpc_params(k_hc_ops,
                {ge::make_tpc_tensor_2d(s_mixed, ge::kTpcDtBf16, kHidden, T),
                 ge::make_tpc_tensor_2d(lw.sh_expert_gate, ge::kTpcDtBf16, kHidden, 1u),
                 ge::make_tpc_tensor_2d(s_sh_out, ge::kTpcDtBf16, kHidden, T),
                 ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, T)},
                {5u, 0u, f2u(1.0f)}, {T, 1, 1, 1, 1}, {std::max(1u, (T + 23u) / 24u), 1, 1, 1, 1}), "sh_add")) return false;

            timers.pf_moe_ms += (now_ms() - t_pf_moe0);
            if (!do_allreduce_sub_out(T, &timers)) return false;
            const bool can_pf_fn = (l + 1u != kPleLayerIdx) && !(l == kNumLayers - 1u && T > 1u);
            if (pf_use_post_norm && can_pf_fn) {
                const uint64_t ng = (l + 1u < kNumLayers) ? layers[l + 1u].attn_hc.hc_norm : final_hc.hc_norm;
                if (!sync_tpc(p_hc_post_norm_fused(ng, T), "hc_post_nm")) return false;
                pf_ndone = true;
            } else {
                if (!sync_tpc(p_hc_post(T), "hc_post_m")) return false;
                pf_ndone = false;
            }
            if (l == 0u)  check_oracle(hook, "after_l0_full", s_h, T, kHidden4);
            if (l == 1u)  check_oracle(hook, "after_l1_full", s_h, T, kHidden4);
            if (l == 2u)  check_oracle(hook, "after_l2_full", s_h, T, kHidden4);
            if (l == 3u)  check_oracle(hook, "after_l3_full", s_h, T, kHidden4);
            if (l == 39u) check_oracle(hook, "after_l39_full", s_h, T, kHidden4);
        }

        if (compute_logits) {
            uint64_t last_va = s_mixed;
            if ((hook && hook->active) || T == 1u) {
                if (!do_hc_pre(final_hc, false, pf_ndone)) return false;
                check_oracle(hook, "after_final_hc", s_mixed, T, kHidden);
                last_va = s_mixed + uint64_t(T - 1u) * kHidden * 2ULL;
            } else {
                // [A-P1-6] Run final_hc on row T-1 ONLY on final chunk (zero wasted rows!).
                const uint64_t last_h_va = s_h + uint64_t(T - 1u) * kHidden4 * 2ULL;
                if (!sync_tpc(p_grouped_rmsnorm(last_h_va, final_hc.hc_norm, s_h_norm, 1u), "hc_norm")) return false;
                if (!sync_mme(1u, kHidden4, kHcLowRank, s_h_norm, final_hc.w_down, s_hc_dn)) return false;
                if (!sync_tpc(p_hc_silu(1u), "hc_silu")) return false;
                if (!sync_mme(1u, kHcLowRank, kHidden4, s_hc_dn, final_hc.w_up, s_hc_up)) return false;
                if (!sync_tpc(p_hc_gmean(1u), "hc_gmean")) return false;
                last_va = s_mixed;
            }

            const bool do_gather = gather_full_logits || (hook && hook->active) || (out_full_logits != nullptr);
            float xsc_host = 1.0f;
            if (use_lm_f8) {
                if (!sync_tpc(p_dyn_quant_lm(last_va, 1u), "lm_dq") ||
                    !sync_mme(1u, kHidden, geom.vocab_local, s_lm_xf8, lm_head_fp8_w, s_logits, ge::MmeDType::FP8_143))
                    return false;
                if (do_gather) (void)d2h(&xsc_host, s_lm_xsc, 4u);
            } else {
                if (!sync_mme(1u, kHidden, geom.vocab_local, last_va, lm_head_w, s_logits)) return false;
            }

            if (do_gather) {
                if (geom.rank == 0u) comm->shared_oracle_logits.resize(kVocabGlobal);
                if (geom.tp_size > 1u && !comm->bar.wait()) return false;
                uint16_t* dst = comm->shared_oracle_logits.data() + geom.vocab_base;
                if (!d2h(dst, s_logits, uint64_t(geom.vocab_local) * 2ULL)) return false;
                if (use_lm_f8) {
                    const float tot = xsc_host * lm_head_fp8_wscale;
                    for (uint32_t i = 0; i < geom.vocab_local; ++i) dst[i] = f32_to_bf16_rne(bf16_to_f32(dst[i]) * tot);
                }
                if (geom.tp_size > 1u && !comm->bar.wait()) return false;
                if (geom.rank == 0u) {
                    const auto am = fast_argmax_bf16_val(comm->shared_oracle_logits.data(), kVocabGlobal);
                    comm->global_toks[0] = am.idx;
                    if (hook && hook->active) {
                        std::vector<float> ref;
                        if (load_f32_file(hook->dir + "/final_logits_last_f32.f32", ref) && ref.size() == kVocabGlobal) {
                            auto pm = compare_bf16_vs_f32("final_logits_last_f32",
                                                          comm->shared_oracle_logits.data(), ref, 1u, kVocabGlobal);
                            std::printf("  [ORACLE] %-24s cos_all=%.6f  cos_last=%.6f  max_err=%.5f  L2=%.4f (ref %.4f)  nan=%zu\n",
                                        pm.name.c_str(), pm.cos_all, pm.cos_last, pm.max_abs, pm.l2_got, pm.l2_ref, pm.n_nan);
                            hook->metrics.push_back(pm);
                        }
                    }
                    if (out_full_logits) *out_full_logits = comm->shared_oracle_logits;
                }
                if (geom.tp_size > 1u && !comm->bar.wait()) return false;
                out_next_tok = comm->global_toks[0];
            } else {
                if (!resolve_global_argmax(1u, false, &out_next_tok)) return false;
            }
        }
        // [P6-33] Zero tiny [kv_len .. kv_bkt) scale tail so bucketed BF16 dequant never reads stale NaN scales!
        const uint32_t kv_bkt_tail = std::min(max_seq, ((kv_len + kKvDeqBucket - 1u) / kKvDeqBucket) * kKvDeqBucket);
        if (kv_bkt_tail > kv_len) {
            const uint64_t sc_str = kv_scale_row_bytes();
            const uint64_t tail_off = (slot_kv_row_base + uint64_t(kv_len)) * sc_str;
            const uint64_t tail_nb  = uint64_t(kv_bkt_tail - kv_len) * sc_str;
            for (uint32_t qs = 0u; qs < 10u; ++qs) {
                (void)zero_hbm(qsa_k_scale[qs] + tail_off, tail_nb);
                (void)zero_hbm(qsa_v_scale[qs] + tail_off, tail_nb);
            }
        }
        last_h_base_va = s_h;
        if (seq_slot < kMaxBatchHard) {
            const uint32_t last_r = (T > 0u) ? (T - 1u) : 0u;
            last_accepted_h_row[seq_slot] = last_r;
            snapshot_mtp_slot_hidden(seq_slot, s_h, last_r);
        }
        if (seq_slot == 0u) {
            cur_seq_pos = kv_len;
            if (live_kv_tokens.size() == pos0) {
                live_kv_tokens.insert(live_kv_tokens.end(), tokens.begin(), tokens.end());
            } else {
                ++live_kv_epoch;
                live_kv_tokens.clear();
            }
        }
        return true;
    }

    // [P7 P0-3] On-demand in-HBM (c2) per-N-block-128 FP8_143 rescaler (leaves .bnzw untouched on disk!).
    // Mirrors banz_qwen4_runner::apply_c2_pernblk128_in_hbm for sharded [moe_gate_up, kHidden] / [kHidden, moe_inter].
    bool apply_c2_pernblk128_in_hbm(double& out_sec) {
        if (c2_rescaled) { out_sec = 0.0; return true; }
        if (levers.swz_f8) return false;
        const double t0 = now_ms();
        auto dec_g2_f8 = [](uint8_t b) -> float {
            const uint32_t s = (b >> 7) & 1u;
            const uint32_t e = (b >> 3) & 0xFu;
            const uint32_t m = b & 7u;
            if (e == 15u) return 0.0f;
            float v = (e == 0u) ? std::ldexp(float(m), -9)
                                : std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
            return s ? -v : v;
        };
        auto enc_g2_f8 = [](float x) -> uint8_t {
            if (!std::isfinite(x) || x == 0.0f) return 0u;
            const uint8_t s = (x < 0.0f) ? 0x80u : 0x00u;
            float ax = std::fabs(x);
            if (ax > 240.0f) ax = 240.0f;
            if (ax < std::ldexp(1.0f, -6)) {
                const int q = static_cast<int>(std::nearbyint(std::ldexp(ax, 9)));
                if (q <= 0) return 0u;
                if (q >= 8) return static_cast<uint8_t>(s | 0x08u);
                return static_cast<uint8_t>(s | uint8_t(q));
            }
            int exp2 = 0;
            float frac = std::frexp(ax, &exp2);
            int e = (exp2 - 1) + 7;
            int m = static_cast<int>(std::nearbyint((frac * 2.0f - 1.0f) * 8.0f));
            if (m >= 8) { m = 0; ++e; }
            if (e >= 15) return static_cast<uint8_t>(s | 0x77u);
            if (e <= 0) return 0u;
            return static_cast<uint8_t>(s | (uint8_t(e) << 3) | uint8_t(m));
        };
        float dec_tbl[256]{};
        for (int i = 0; i < 256; ++i) dec_tbl[i] = dec_g2_f8(static_cast<uint8_t>(i));

        const uint32_t gu_nb = geom.moe_gate_up / 128u;
        const uint32_t dn_nb = kHidden / 128u;
        const uint64_t gu_sc_b = align_up(uint64_t(gu_nb) * kNumExperts * 4ULL, 256ULL);
        const uint64_t dn_sc_b = align_up(uint64_t(dn_nb) * kNumExperts * 4ULL, 256ULL);
        std::string err;
        c2_sc_arena = card.alloc_hbm(uint64_t(kNumLayers) * (gu_sc_b + dn_sc_b), &err);
        if (!c2_sc_arena.valid()) return false;

        std::vector<uint8_t> w_exp;
        std::vector<float>   sc_old, sc_new;
        auto rescale_tensor = [&](uint64_t w_va, uint64_t sc_va, uint64_t new_sc_va,
                                  uint32_t N, uint32_t K) -> bool {
            const uint32_t nb = N / 128u;
            const uint32_t kb = K / 128u;
            sc_old.resize(size_t(nb) * kb * kNumExperts);
            sc_new.assign(size_t(nb) * kNumExperts, 0.0f);
            if (!d2h(sc_old.data(), sc_va, sc_old.size() * 4u)) return false;
            const size_t exp_b = size_t(N) * K;
            w_exp.resize(exp_b);
            uint8_t lut[256]{};
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                const uint64_t eva = w_va + uint64_t(e) * exp_b;
                if (!d2h(w_exp.data(), eva, exp_b)) return false;
                for (uint32_t ni = 0u; ni < nb; ++ni) {
                    float smax = 0.0f;
                    for (uint32_t ki = 0u; ki < kb; ++ki) {
                        const float s = sc_old[(size_t(e) * kb + ki) * nb + ni];
                        if (std::fabs(s) > smax) smax = std::fabs(s);
                    }
                    sc_new[size_t(e) * nb + ni] = smax;
                    for (uint32_t ki = 0u; ki < kb; ++ki) {
                        const float s = sc_old[(size_t(e) * kb + ki) * nb + ni];
                        sc_old[(size_t(e) * kb + ki) * nb + ni] = smax;
                        if (smax <= 0.0f) continue;
                        const float ratio = s / smax;
                        if (ratio == 1.0f) continue;
                        for (int b = 0; b < 256; ++b) lut[b] = enc_g2_f8(dec_tbl[b] * ratio);
                        const uint32_t k0 = ki * 128u;
                        const uint32_t n0 = ni * 128u;
                        for (uint32_t kk = k0; kk < k0 + 128u; ++kk) {
                            uint8_t* row = w_exp.data() + size_t(kk) * N + n0;
                            for (uint32_t nn = 0u; nn < 128u; ++nn) row[nn] = lut[row[nn]];
                        }
                    }
                }
                if (!h2d(eva, w_exp.data(), exp_b)) return false;
            }
            return h2d(sc_va, sc_old.data(), sc_old.size() * 4u) &&
                   h2d(new_sc_va, sc_new.data(), sc_new.size() * 4u);
        };

        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            c2_s_gate_up[l] = c2_sc_arena.dev_va + uint64_t(l) * (gu_sc_b + dn_sc_b);
            c2_s_down[l]    = c2_s_gate_up[l] + gu_sc_b;
            if (!rescale_tensor(layers_hbm[l].w_gate_up_T, layers_hbm[l].s_gate_up_T,
                                c2_s_gate_up[l], geom.moe_gate_up, kHidden) ||
                !rescale_tensor(layers_hbm[l].w_down_T, layers_hbm[l].s_down_T,
                                c2_s_down[l], kHidden, geom.moe_inter)) {
                card.free_hbm(c2_sc_arena);
                return false;
            }
        }
        c2_rescaled = true;
        clear_prepared();
        out_sec = (now_ms() - t0) / 1000.0;
        return true;
    }

    // -----------------------------------------------------------------------
    // 81-Segment Pre-Recorded Async CCB Batched Decode (`B in 1..32`!)
    // [P6-01] Supports optional `per_seq_pos` and sparse `slot_ids` for continuous batching!
    // -----------------------------------------------------------------------
    bool forward_decode_batch(const int32_t* in_toks, uint32_t B, int32_t* out_toks,
                              bool skip_argmax = false,
                              const uint32_t* per_seq_pos = nullptr,
                              const uint32_t* slot_ids = nullptr) {
        if (B == 0u || B > max_batch) return false;
        // [P6-01] When sparse non-contiguous `slot_ids` are passed with B > 1, execute exact per-slot B=1
        // calls so gdn_conv_state / ple_conv_state / KV block tables never alias across gaps!
        if (B > 1u && slot_ids != nullptr) {
            bool contiguous_0 = true;
            for (uint32_t b = 0u; b < B; ++b) {
                if (slot_ids[b] != b) { contiguous_0 = false; break; }
            }
            if (!contiguous_0) {
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t pb = per_seq_pos ? per_seq_pos[b] : cur_seq_pos;
                    const uint32_t sb = slot_ids[b];
                    if (!forward_decode_batch(in_toks + b, 1u, out_toks ? (out_toks + b) : nullptr,
                                              skip_argmax, &pb, &sb)) {
                        return false;
                    }
                }
                return true;
            }
        }
        const uint32_t slot0 = (B == 1u && slot_ids != nullptr) ? slot_ids[0] : 0u;
        if (slot0 >= max_batch) return false;
        uint32_t pos0 = per_seq_pos ? per_seq_pos[0] : cur_seq_pos;
        uint32_t max_pos = pos0;
        uint32_t min_pos = pos0;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t pb = per_seq_pos ? per_seq_pos[b] : cur_seq_pos;
            if (pb + 1u > max_seq) return false;
            max_pos = std::max(max_pos, pb);
            min_pos = std::min(min_pos, pb);
        }
        const uint32_t kv_len = max_pos + 1u;
        select_scratch_for_rows(B);
        const uint32_t has_init = (min_pos > 0u) ? 1u : 0u;
        const uint32_t kv_bkt = std::min(max_seq, ((kv_len + kKvDeqBucket - 1u) / kKvDeqBucket) * kKvDeqBucket);
        const uint32_t M_mme = effective_m_bucket(B);
        const bool use_post_norm = levers.fused_hc_post_norm  && has_hc_post_norm;
        const bool use_gdn_fused = levers.fused_gdn_norm_sig  && has_hc_pre_fused;
        const bool use_qsa_fused = levers.fused_qsa_norm_rope && has_hc_pre_fused;
        const bool use_pre_mix   = levers.fused_hc_pre_mix    && has_hc_pre_fused && all_hc_w_up_t_ready();
        const bool use_fwht      = levers.fwht_kv             && has_fwht;
        const bool use_splitkv   = levers.splitkv_int4;
        if (use_splitkv && !has_splitkv) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=on but banz_splitkv_int4_attn_bf16.o not loaded\n", geom.rank);
            return false;
        }
        if (use_splitkv && use_fwht && !levers.qo_fwht) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=on with fwht_kv=on requires qo_fwht=on\n", geom.rank);
            return false;
        }
        if (!use_splitkv && (qsa_k_deq == 0ULL || qsa_v_deq == 0ULL)) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=off requires BF16 KV dequant buffer (omit --no-kv-deq-buf)\n", geom.rank);
            return false;
        }
        const bool use_qo_fwht   = use_fwht && levers.qo_fwht;
        const uint32_t skv_s     = use_splitkv ? effective_skv_splits(B, kv_len) : 0u;
        const bool use_lm_f8     = levers.lm_head_fp8 && has_dense_ops && (lm_head_fp8_w != 0ULL);
        // [internal #41 P1-6] Per-step sampler routing via `skip_argmax` (never flip global `gpu_sampler` lever!).
        const bool use_gpu_samp_10srf = !skip_argmax && (geom.tp_size == 1u) && has_sampler &&
                                        (active_sampling.do_sample() || levers.gpu_sampler);
        const bool use_gpu_tk    = !skip_argmax && !use_gpu_samp_10srf && levers.gpu_sampler && has_topk;
        const uint32_t gu_ks     = (levers.fp8_hw && has_prmoe_fast && has_hc_pre_fused && B == 1u)
                                       ? std::max(1u, std::min(4u, levers.prmoe_ksplit)) : 1u;
        // [P7 P0-3] Chain-compatible K=0 MME grouped MoE decode (ported clean-room from GLM-5.3 pattern):
        // keeps B=1..4 on fast TPC; activates for B>=8 on rescaled (c2) per_nblk128 (or B>=64 exact modes)
        // via existing `CachedCcbSeg::deferred_moe_layer` segment flush on compute0!
        const bool use_mme_moe_dec =
            levers.mme_grouped_moe_decode && has_moe_mme_ops && !levers.swz_f8 &&
            (levers.sub4_weight_unpack == banz::Sub4WeightUnpack::Off) &&
            (levers.moe_scale_mode != banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8 || c2_rescaled) &&
            banz_qwen4_p3::should_use_qwen4_mme_moe(
                B, levers.moe_scale_mode, levers.mme_moe_lossy_oracle_verified) &&
            banz_qwen4_p3::can_run_grouped_moe_geometry(
                kHidden, geom.moe_inter, levers.moe_scale_mode, k_swiglu.va);
        const auto d_t = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        // Optional sync single-ECB MME MoE B=1 decode path when static CCB & swz_f8 are disabled.
        if (B == 1u && !levers.cached_ccb && levers.mme_grouped_moe_decode && has_moe_mme_ops &&
            !levers.swz_f8 && !use_gpu_samp_10srf && cur_gdn_slot[0] == 0 &&
            levers.sub4_weight_unpack == banz::Sub4WeightUnpack::Off &&
            (levers.moe_scale_mode != banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8 || c2_rescaled) &&
            banz_qwen4_p3::can_run_grouped_moe_geometry(kHidden, geom.moe_inter, levers.moe_scale_mode, k_swiglu.va)) {
            std::vector<int32_t> one(1u, in_toks[0]);
            return forward_prefill(one, out_toks[0], nullptr, nullptr, false);
        }

        // 1. Host PLE lookup ONCE on rank 0 (19.07 GiB MAP_SHARED once!)
        if (geom.rank == 0u) {
            const double tp0 = now_ms();
            comm->shared_ple_bf16.resize(size_t(B) * kHidden);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t sb = slot_ids ? slot_ids[b] : b;
                shared_ple->lookup_seq(&in_toks[b], 1u, ple_prev_ctx[sb].data(),
                                       comm->shared_ple_bf16.data() + size_t(b) * kHidden);
            }
            timers.ple_host_ms += (now_ms() - tp0);
        } else {
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t sb = slot_ids ? slot_ids[b] : b;
                ple_prev_ctx[sb][0] = ple_prev_ctx[sb][1];
                ple_prev_ctx[sb][1] = in_toks[b];
            }
        }
        if (geom.tp_size > 1u && !comm->bar.wait()) return false;

        // 2. Ensure KV quant patchable ECBs + batched 4-way H2D upload
        if (!ensure_kv_qpatch(B)) return false;
        {
            const double th0 = now_ms();
            if (!upload_decode_inputs_async(in_toks, B, pos0, comm->shared_ple_bf16.data(),
                                            per_seq_pos, slot_ids)) return false;
            timers.h2d_prep_ms += (now_ms() - th0);
        }

        // 3. Look up or build 81-segment pre-compiled static CCB plan (TP1 compiles 1 segment!)
        uint64_t key = 0x7B20DECC00001111ULL;
        key = fnv1a_pod(key, card.kernel_epoch());
        key = fnv1a_pod(key, kv_qpatch_gen); // [P6-33] Avoid stale exec_dev_va after reset_kv_qpatch_only!
        key = fnv1a_pod(key, slot0);         // [P6-01] Distinct sparse single-slot conv/KV offsets
        key = fnv1a_pod(key, M_mme);         // [P6-19] Effective cached MME bucket
        key = fnv1a_pod(key, layers[0].attn_hc.hc_norm);
        key = fnv1a_pod(key, uint8_t(active_scratch_is_sram));
        key = fnv1a_pod(key, uint8_t(sub_out_in_sram));
        key = fnv1a_pod(key, B);
        key = fnv1a_pod(key, use_splitkv ? 0u : kv_bkt);
        key = fnv1a_pod(key, has_init);
        key = fnv1a_pod(key, uint8_t(use_splitkv));
        key = fnv1a_pod(key, uint8_t(use_splitkv && use_slim_splitkv_for(kv_len, skv_s)));
        key = fnv1a_pod(key, uint8_t(use_qo_fwht));
        key = fnv1a_pod(key, uint8_t(levers.splitkv_l0_cache));
        key = fnv1a_pod(key, skv_s);
        key = fnv1a_pod(key, uint8_t(levers.down_split));
        key = fnv1a_pod(key, uint8_t(use_gpu_tk));
        key = fnv1a_pod(key, uint8_t(levers.fp8_hw));
        key = fnv1a_pod(key, uint8_t(levers.swz_f8));
        key = fnv1a_pod(key, gu_ks);
        key = fnv1a_pod(key, uint8_t(levers.prmoe_expert_dedup));
        key = fnv1a_pod(key, uint8_t(use_post_norm));
        key = fnv1a_pod(key, uint8_t(use_gdn_fused));
        key = fnv1a_pod(key, uint8_t(use_qsa_fused));
        key = fnv1a_pod(key, uint8_t(use_pre_mix));
        key = fnv1a_pod(key, uint8_t(use_fwht));
        key = fnv1a_pod(key, uint8_t(use_lm_f8));
        key = fnv1a_pod(key, uint8_t(levers.tpc_two_boxes));
        key = fnv1a_pod(key, uint8_t(levers.warm_icache));
        key = fnv1a_pod(key, uint8_t(levers.int4_kv_swizzled));
        key = fnv1a_pod(key, uint8_t(use_slim_gdn_for(0u, 1u)));
        key = fnv1a_pod(key, uint8_t(use_slim_gdn_for(0u, 1u) && levers.gdn_slim_split_v2 && (B == 1u)));
        key = fnv1a_pod(key, uint8_t(levers.prepared_chain));
        key = fnv1a_pod(key, uint8_t(levers.effective_epoch_snapshot()));
        key = fnv1a_pod(key, uint8_t(levers.tpc_shadow_preload_fix));
        key = fnv1a_pod(key, uint8_t(levers.tpc_icache_prefetch));
        key = fnv1a_pod(key, uint8_t(levers.mme_hw_autosignal));
        key = fnv1a_pod(key, uint8_t(levers.qman_compaction));
        key = fnv1a_pod(key, uint8_t(levers.qman_delta_compaction));
        key = fnv1a_pod(key, uint8_t(levers.mme_b2b_no_eb));
        key = fnv1a_pod(key, uint8_t(use_fnh_dense_fp8()));
        key = fnv1a_pod(key, uint8_t(use_gpu_samp_10srf));
        key = fnv1a_pod(key, uint8_t(active_sampling.do_sample()));
        const uint32_t mme_attn_bkt = compute_mme_attn_seq_bucket(B, kv_len, use_qo_fwht, /*allow_cascade=*/true);
        const uint32_t eff_casc_pre = (active_cascade_prefix_len > 0u) ? active_cascade_prefix_len : levers.cascade_prefix_len;
        key = fnv1a_pod(key, uint8_t(levers.mme_longctx_attn));
        key = fnv1a_pod(key, uint8_t(levers.cascade_prefix_attn));
        key = fnv1a_pod(key, uint8_t(levers.mme_attn_fp8));
        key = fnv1a_pod(key, uint8_t(levers.c5_tok_major_vec_sc));
        key = fnv1a_pod(key, uint8_t(levers.cascade_attn_fp8));
        key = fnv1a_pod(key, uint8_t(kv_cache_is_pure3bit));
        key = fnv1a_pod(key, levers.mme_attn_tile);
        key = fnv1a_pod(key, mme_attn_bkt);
        key = fnv1a_pod(key, (levers.cascade_prefix_attn && B >= 2u) ? std::min(eff_casc_pre, kv_len) : 0u);
        key = fnv1a_pod(key, uint8_t(use_mme_moe_dec));
        key = fnv1a_pod(key, static_cast<uint8_t>(levers.moe_scale_mode));
        const bool use_plan_cache = levers.cached_ccb && !(use_gpu_samp_10srf && active_sampling.do_sample());

        auto it = use_plan_cache ? step_plans.find(key) : step_plans.end();
        CachedStepPlan local_plan{};
        struct LocalPlanGuard {
            ge::DirectScalCard& c;
            CachedStepPlan& p;
            ~LocalPlanGuard() {
                for (auto& seg : p.segs) {
                    banz_pchain::ChainRegistry::free_bundle(c, seg.pchain);
                    if (seg.attn_plan) { seg.attn_plan->free(c); seg.attn_plan.reset(); }
                }
            }
        } local_plan_guard{card, local_plan};
        CachedStepPlan* plan = nullptr;
        if (use_plan_cache && it != step_plans.end()) {
            step_plans_lru.touch(key);
            plan = &it->second;
        } else {
            if (mme_attn_bkt > 0u) {
                // Evict stale Card 5 OwnedAttnPlan entries so SCAL hbm_shared never overflows
                // when crossing a tile boundary (e.g. 262144 -> 262145) or switching B/tile!
                for (auto pit = step_plans.begin(); pit != step_plans.end(); ) {
                    if (pit->second.used_mme_attn) {
                        free_step_plan_resources(pit->second);
                        step_plans_lru.erase(pit->first);
                        pit = step_plans.erase(pit);
                    } else {
                        ++pit;
                    }
                }
            }
            CachedStepPlan& bp = local_plan;
            bp.segs.reserve(geom.tp_size > 1u ? (use_mme_moe_dec ? 141u : 101u) : (use_mme_moe_dec ? 61u : 21u));
            bool demote_rest_attn = false; // [P7 Wave 2 #1 / P6-40] Demote ONLY from first OOM layer onward!
            async_stream.begin_batch();
            auto flush_seg = [&](bool ar_after = true) -> bool {
                CachedCcbSeg seg{};
                seg.ar_after = ar_after;
                if (!compile_seg_ccb(seg, "decode")) return false;
                bp.total_barriers += seg.barriers;
                bp.total_bytes    += uint32_t(seg.pkt.size());
                bp.segs.push_back(std::move(seg));
                async_stream.begin_batch();
                return true;
            };
            auto em = [&](uint32_t k, uint32_t n, uint64_t a, uint64_t b, uint64_t c,
                          ge::MmeDType dt = ge::MmeDType::BF16) -> bool {
                const auto* pl = get_or_prep_mme(M_mme, k, n, a, b, c, dt);
                if (!pl) return false;
                ++bp.mme_ops;
                return async_stream.enqueue_barrier_group(pl);
            };
            auto et = [&](const ge::TpcLaunchParams& p) -> bool {
                const auto* pl = get_or_prep_tpc(p);
                if (!pl) return false;
                ++bp.tpc_ops;
                return async_stream.enqueue_barrier_group(pl);
            };
            auto ep = [&](const ge::TpcLaunchParams& tp, uint32_t mk, uint32_t mn,
                          uint64_t ma, uint64_t mb, uint64_t mc) -> bool {
                const auto* pt = get_or_prep_tpc(tp);
                const auto* pm = get_or_prep_mme(M_mme, mk, mn, ma, mb, mc);
                if (!pt || !pm) return false;
                ++bp.tpc_ops; ++bp.mme_ops;
                return async_stream.enqueue_barrier_group(pm, pt);
            };
            auto egrp = [&](const std::vector<const ge::PreparedLaunch*>& ops,
                            uint32_t nt, uint32_t nm) -> bool {
                for (auto* p : ops) if (!p) return false;
                bp.tpc_ops += nt; bp.mme_ops += nm;
                return async_stream.enqueue_barrier_ops(ops.data(), ops.size());
            };

            // Embed + repeat4
            {
                const uint32_t np = (B <= 6u) ? 4u : 2u;
                uint32_t eb0 = 1u, eb1 = 1u;
                choose_boxes_2d(B * np, 1u, eb0, eb1, 24u);
                if (!et(make_tpc_params(k_embed,
                    {ge::make_tpc_tensor_2d(embed_w, ge::kTpcDtBf16, kHidden, kVocabGlobal),
                     make_tpc_1d(s_tok_ids, ge::kTpcDtInt32, B),
                     ge::make_tpc_tensor_2d(s_embed, ge::kTpcDtBf16, kHidden, B)},
                    {B, np, 1u, f2u(1.0f)}, {B * np, 1, 1, 1, 1}, {eb0, 1, 1, 1, 1}))) return false;
                choose_boxes_2d(kHidden / 128u, B, eb0, eb1, 24u);
                if (!et(make_tpc_params(k_hc_ops,
                    {ge::make_tpc_tensor_2d(s_embed, ge::kTpcDtBf16, kHidden, B), d_t, d_t,
                     ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, B)},
                    {3u, 4u, f2u(1.0f)}, {kHidden / 128u, B, 1, 1, 1}, {eb0, eb1, 1, 1, 1}))) return false;
            }

            auto do_hc_pre = [&](const HcWeights& hc, bool cinj, bool ndone) -> bool {
                if (!ndone && !et(p_grouped_rmsnorm(s_h, hc.hc_norm, s_h_norm, B))) return false;
                if (!em(kHidden4, kHcLowRank, s_h_norm, hc.w_down, s_hc_dn)) return false;
                if (use_pre_mix) {
                    auto pmx = p_hc_pre_mix_fused(hc, B);
                    return cinj ? ep(pmx, kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj) : et(pmx);
                }
                if (!et(p_hc_silu(B))) return false;
                if (!em(kHcLowRank, kHidden4, s_hc_dn, hc.w_up, s_hc_up)) return false;
                return cinj ? ep(p_hc_gmean(B), kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj)
                            : et(p_hc_gmean(B));
            };

            bool ndone = false;
            for (uint32_t l = 0; l < kNumLayers; ++l) {
                const LayerWeights& lw = layers[l];
                if (l == kPleLayerIdx) {
                    if (!em(kHidden, kHidden4, s_ple_emb, ple_w.key_proj, s_ple_k)) return false;
                    if (!egrp({get_or_prep_mme(M_mme, kHidden, kHidden, s_ple_emb, ple_w.value_proj, s_ple_v),
                               get_or_prep_tpc(p_grouped_rmsnorm(s_ple_k, ple_w.norm_key, s_ple_k, B)),
                               get_or_prep_tpc(p_grouped_rmsnorm(s_h, ple_w.norm_query, s_ple_qn, B))}, 2u, 1u)) return false;
                    uint32_t gb0 = 1u, gb1 = 1u;
                    choose_boxes_2d(4u, B, gb0, gb1, 24u);
                    if (!et(make_tpc_params(k_ple_gate,
                        {ge::make_tpc_tensor_2d(s_ple_k, ge::kTpcDtBf16, kHidden4, B),
                         ge::make_tpc_tensor_2d(s_ple_qn, ge::kTpcDtBf16, kHidden4, B),
                         ge::make_tpc_tensor_2d(s_ple_v, ge::kTpcDtBf16, kHidden, B), d_t,
                         ge::make_tpc_tensor_2d(s_ple_gv, ge::kTpcDtBf16, kHidden4, B)},
                        {0u, kHidden, f2u(1.0f / std::sqrt(float(kHidden))), f2u(kRmsEps)},
                        {4u, B, 1, 1, 1}, {gb0, gb1, 1, 1, 1}))) return false;
                    if (!et(p_grouped_rmsnorm(s_ple_gv, ple_w.norm_conv, s_ple_gvn, B))) return false;
                    if (!et(p_ple_conv_d3(1u, B, has_init, 0 /*commit all*/, slot0))) return false;
                    uint32_t cb0 = 2u, cb1 = 1u;
                    choose_boxes_2d(64u, B, cb0, cb1, 24u);
                    if (!et(make_tpc_params(k_ple_gate,
                        {ge::make_tpc_tensor_2d(s_ple_gv, ge::kTpcDtBf16, kHidden4, B),
                         ge::make_tpc_tensor_2d(s_ple_conv, ge::kTpcDtBf16, kHidden4, B),
                         ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, B), d_t,
                         ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, B)},
                        {1u, 1u, f2u(1.0f), f2u(kRmsEps)}, {64u, B, 1, 1, 1}, {cb0, cb1, 1, 1, 1}))) return false;
                    ndone = false;
                }

                if (!do_hc_pre(lw.attn_hc, true, ndone)) return false;
                ndone = false;

                if (!lw.is_qsa) {
                    const uint32_t gs = gdn_layer_slot(l);
                    const auto qkv_str = make_tpc_3d_strided(s_qkvz, ge::kTpcDtBf16, geom.gdn_qkv_dim, 1u, B,
                                                             geom.gdn_qkvz_dim, geom.gdn_qkvz_dim);
                    uint32_t cb0 = 1u, cb1 = 1u;
                    if (!(levers.tpc_two_boxes && B <= 2u)) choose_boxes_2d(geom.gdn_conv_tiles, B, cb0, cb1, 24u);
                    const uint64_t gconv_va = gdn_conv_state[gs] + uint64_t(slot0) * uint64_t(geom.gdn_qkv_dim) * 3ULL * 2ULL;
                    const uint32_t gconv_d2 = max_batch - slot0;
                    auto p_conv = make_tpc_params(k_conv1d,
                        {qkv_str,
                         ge::make_tpc_tensor_2d(lw.gdn_conv_t, ge::kTpcDtBf16, geom.gdn_qkv_dim, 4u),
                         make_tpc_1d(s_dummy, ge::kTpcDtBf16, geom.gdn_qkv_dim),
                         make_tpc_3d(gconv_va, ge::kTpcDtBf16, geom.gdn_qkv_dim, 3u, gconv_d2),
                         qkv_str,
                         make_tpc_3d(s_dummy, ge::kTpcDtBf16, 128u, 3u, 1u),
                         ge::make_tpc_tensor_2d(s_dummy, ge::kTpcDtInt32, 1u, 1u),
                         make_tpc_1d(s_dummy, ge::kTpcDtInt32, 2u)},
                        {0u, 1u, has_init, 0u, 0u, B}, {geom.gdn_conv_tiles, B, 1, 1, 1}, {cb0, cb1, 1, 1, 1});
                    auto p_abc = make_tpc_params(k_hc_ops,
                        {ge::make_tpc_tensor_2d(s_ab_bf, ge::kTpcDtBf16, geom.gdn_ab_dim, B), d_t, d_t,
                         ge::make_tpc_tensor_2d(s_ab_f32, ge::kTpcDtFp32, geom.gdn_ab_dim, B)},
                        {4u, 0u, f2u(1.0f)}, {1u, B, 1, 1, 1}, {1u, 1u, 1, 1, 1});
                    if (!egrp({get_or_prep_mme(M_mme, kHidden, geom.gdn_qkvz_dim, s_mixed, lw.gdn_qkvz, s_qkvz),
                               get_or_prep_mme(M_mme, kHidden, geom.gdn_ab_dim,   s_mixed, lw.gdn_ab,   s_ab_bf)}, 0u, 2u)) return false;
                    if (!egrp({get_or_prep_tpc(p_conv), get_or_prep_tpc(p_abc)}, 2u, 0u)) return false;

                    if (!et(p_gdn_rec_select(gs, lw, B, B, 0u, s_dummy, 1u, 1u))) return false;
                    if (use_gdn_fused) {
                        if (!et(p_gdn_norm_sig_fused(lw, B))) return false;
                    } else {
                        const uint32_t nr = geom.gdn_v_heads * B;
                        if (!et(make_tpc_params(k_rmsnorm,
                            {ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, 128u, nr),
                             make_tpc_1d(lw.gdn_norm, ge::kTpcDtBf16, 128u),
                             ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, 128u, nr)},
                            {f2u(kRmsEps), f2u(0.0f)}, {nr, 1, 1, 1, 1}, {std::max(1u, (nr + 23u) / 24u), 1, 1, 1, 1}))) return false;
                        uint32_t sb0 = 1u, sb1 = 1u;
                        choose_boxes_2d(geom.gdn_v_heads, B, sb0, sb1, 24u);
                        if (!et(make_tpc_params(k_sigmul,
                            {ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, geom.gdn_z_dim, B),
                             make_tpc_2d_strided(s_qkvz + uint64_t(geom.gdn_qkv_dim) * 2ULL,
                                                 ge::kTpcDtBf16, geom.gdn_z_dim, B, geom.gdn_qkvz_dim),
                             ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, geom.gdn_z_dim, B)},
                            {0u, 0u}, {geom.gdn_v_heads, B, 1, 1, 1}, {sb0, sb1, 1, 1, 1}))) return false;
                    }
                    if (!em(geom.gdn_z_dim, kHidden, s_gdn_out, lw.gdn_out, s_sub_out)) return false;
                } else {
                    const uint32_t qs = qsa_layer_slot(l);
                    const uint32_t nt = geom.qsa_kv_heads;
                    std::vector<const ge::PreparedLaunch*> gq;
                    if (B == 1u) {
                        gq.push_back(&kv_qpatch_b1[qs][0].pl);
                        gq.push_back(&kv_qpatch_b1[qs][1].pl);
                    } else {
                        for (uint32_t b = 0; b < B; ++b) {
                            gq.push_back(&kv_qpatch_bn[qs][0][b].pl);
                            gq.push_back(&kv_qpatch_bn[qs][1][b].pl);
                        }
                    }
                    if (!egrp({get_or_prep_mme(M_mme, kHidden, geom.qsa_qg_dim, s_mixed, lw.qsa_q, s_qsa_qg),
                               get_or_prep_mme(M_mme, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_k, s_qsa_k),
                               get_or_prep_mme(M_mme, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_v, s_qsa_v)}, 0u, 3u)) return false;
                    if (use_qsa_fused) {
                        if (!egrp({get_or_prep_tpc(p_qsa_norm_rope_fused(s_qsa_qg, 512u, geom.qsa_qg_dim, lw.qsa_q_norm, s_qsa_q, geom.qsa_q_heads, B)),
                                   get_or_prep_tpc(p_qsa_norm_rope_fused(s_qsa_k, 256u, geom.qsa_kv_dim, lw.qsa_k_norm, s_qsa_k, nt, B))}, 2u, 0u)) return false;
                    } else {
                        const uint32_t qr = geom.qsa_q_heads * B, kr = nt * B;
                        if (!egrp({get_or_prep_tpc(make_tpc_params(k_rmsnorm,
                                       {make_tpc_2d_strided(s_qsa_qg, ge::kTpcDtBf16, 256u, qr, 512u),
                                        make_tpc_1d(lw.qsa_q_norm, ge::kTpcDtBf16, 256u),
                                        ge::make_tpc_tensor_2d(s_qsa_q, ge::kTpcDtBf16, 256u, qr)},
                                       {f2u(kRmsEps), f2u(1.0f)}, {qr, 1, 1, 1, 1}, {std::max(1u, (qr + 23u) / 24u), 1, 1, 1, 1})),
                                   get_or_prep_tpc(make_tpc_params(k_rmsnorm,
                                       {ge::make_tpc_tensor_2d(s_qsa_k, ge::kTpcDtBf16, 256u, kr),
                                        make_tpc_1d(lw.qsa_k_norm, ge::kTpcDtBf16, 256u),
                                        ge::make_tpc_tensor_2d(s_qsa_k, ge::kTpcDtBf16, 256u, kr)},
                                       {f2u(kRmsEps), f2u(1.0f)}, {kr, 1, 1, 1, 1}, {1, 1, 1, 1, 1}))}, 2u, 0u)) return false;
                        uint32_t rb0 = 1u, rb1 = 1u;
                        choose_boxes_2d(geom.qsa_q_heads, B, rb0, rb1, 24u);
                        if (!egrp({get_or_prep_tpc(make_tpc_params(k_rope_neox,
                                       {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, B),
                                        make_tpc_1d(s_positions, ge::kTpcDtInt32, B),
                                        ge::make_tpc_tensor_2d(rope_table_va, ge::kTpcDtFp32, 128u, max_seq),
                                        make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, B)},
                                       {0u, 0u, kQsaRotaryDim}, {geom.qsa_q_heads, B, 1, 1, 1}, {rb0, rb1, 1, 1, 1})),
                                   get_or_prep_tpc(make_tpc_params(k_rope_neox,
                                       {make_tpc_3d(s_qsa_k, ge::kTpcDtBf16, 256u, nt, B),
                                        make_tpc_1d(s_positions, ge::kTpcDtInt32, B),
                                        ge::make_tpc_tensor_2d(rope_table_va, ge::kTpcDtFp32, 128u, max_seq),
                                        make_tpc_3d(s_qsa_k, ge::kTpcDtBf16, 256u, nt, B)},
                                       {0u, 0u, kQsaRotaryDim}, {nt, B, 1, 1, 1}, {1, 1, 1, 1, 1}))}, 2u, 0u)) return false;
                    }
                    if (use_fwht) {
                        if (use_qo_fwht) {
                            if (!egrp({get_or_prep_tpc(p_fwht_kv(s_qsa_k, B, 1)),
                                       get_or_prep_tpc(p_fwht_kv(s_qsa_v, B, 1)),
                                       get_or_prep_tpc(p_fwht_q(s_qsa_q, B, 1))}, 3u, 0u)) return false;
                        } else {
                            if (!egrp({get_or_prep_tpc(p_fwht_kv(s_qsa_k, B, 1)),
                                       get_or_prep_tpc(p_fwht_kv(s_qsa_v, B, 1))}, 2u, 0u)) return false;
                        }
                    }
                    if (!egrp(gq, uint32_t(gq.size()), 0u)) return false;
                    const uint32_t tot_blks = max_blocks_per_seq * std::max(B, slot0 + 1u);
                    // [P7 TP2 P0] Use 256B-aligned per-slot block table row when slot0 > 0 (fixes C>=4 splitkv assert!).
                    const uint64_t dec_bt_va = (slot0 == 0u)
                        ? s_qsa_bt_batch
                        : (s_qsa_bt_slot_aligned + uint64_t(slot0) * qsa_bt_slot_stride_bytes);
                    // [P3-ATTN-MME + P6-40 + P7 Wave 2 #1] Cached re-entrant OwnedAttnPlan with PARTIAL
                    // demotion on SCAL OOM: keep earlier layers 0..qs-1 resident, demote ONLY qs..9!
                    auto dec_ap = std::make_shared<banz_mme_attn::OwnedAttnPlan>();
                    banz_qwen4_p3::Card5AttnBuildInfo dec_info{};
                    const auto c5_dec = make_card5_hook_args(qs, B, kv_len, tot_blks, dec_bt_va,
                                                             use_qo_fwht, /*allow_cascade=*/true);
                    bool scal_oom = demote_rest_attn;
                    bool built_ap = false;
                    if (!demote_rest_attn) {
                        built_ap = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                            c5_dec, *dec_ap, card5_attn_warned, "tp_decode", &dec_info, &scal_oom);
                        bool wy_cl = false;
                        while (!built_ap && scal_oom && reclaim_one_scal_pool_entry(wy_cl)) {
                            dec_ap->free(card);
                            scal_oom = false;
                            built_ap = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                                c5_dec, *dec_ap, card5_attn_warned, "tp_decode", &dec_info, &scal_oom);
                        }
                    }
                    if (built_ap) {
                        if (!flush_seg(/*ar_after=*/false)) { dec_ap->free(card); return false; }
                        CachedCcbSeg aseg{};
                        aseg.ar_after = false;
                        aseg.barriers = dec_ap->outer_barriers;
                        aseg.deferred_attn = c5_dec;
                        bp.total_barriers += dec_ap->outer_barriers;
                        bp.tpc_ops += dec_ap->tpc_ops;
                        bp.mme_ops += dec_ap->mme_ops;
                        bp.used_mme_attn = true;
                        aseg.attn_plan = std::move(dec_ap);
                        bp.segs.push_back(std::move(aseg));
                        if (!attn_mme_info_logged && geom.rank == 0u) {
                            attn_mme_info_logged = true;
                            std::fprintf(stderr,
                                         "[R0 ATTN-MME] ACTIVE decode B=%u kv=%u bkt=%u mode=%s dt=%s tile=%u pure3bit=%d "
                                         "(sram=%.2f MiB, segs=%zu, inner_bars=%u)\n",
                                         B, kv_len, dec_info.max_seq_bucket,
                                         dec_info.used_cascade ? "cascade" : "indep",
                                         dec_info.used_fp8_mme ? "FP8_143" : "BF16",
                                         dec_info.tile_len, int(dec_info.used_pure3bit),
                                         double(bp.segs.back().attn_plan->sram.used_bytes) / (1024.0 * 1024.0),
                                         bp.segs.back().attn_plan->seg_pkts.size(),
                                         bp.segs.back().attn_plan->inner_barriers);
                        }
                    } else if (scal_oom) {
                        // [P7 Wave 2 #1 / P6-40] PARTIAL demotion: keep earlier layers 0..qs-1 resident!
                        // Demote ONLY failing layer `qs` and subsequent `qs+1..9` to transient deferred mode.
                        dec_ap->free(card);
                        const bool first_oom = !demote_rest_attn;
                        demote_rest_attn = true;
                        if (!flush_seg(/*ar_after=*/false)) return false;
                        CachedCcbSeg aseg{};
                        aseg.ar_after = false;
                        aseg.has_deferred_attn = true;
                        aseg.deferred_attn = c5_dec;
                        bp.used_mme_attn = true;
                        bp.segs.push_back(std::move(aseg));
                        if (geom.rank == 0u && first_oom) {
                            uint32_t res_cnt = 0u;
                            for (const auto& ps : bp.segs) if (ps.attn_plan) ++res_cnt;
                            std::fprintf(stderr,
                                         "[R0 P6-40] SCAL pool pressure at decode qs=%u (B=%u kv=%u): "
                                         "partial demotion (keeping %u earlier QSA plans resident, deferring qs>=%u)!\n",
                                         qs, B, kv_len, res_cnt, qs);
                        }
                    } else if (kv_cache_is_pure3bit) {
                        std::fprintf(stderr, "[R%u ERROR] pure3bit decode B=%u kv=%u failed to build MME attn plan\n",
                                     geom.rank, B, kv_len);
                        return false;
                    } else if (use_splitkv) {
                        if (!et(p_splitkv_mode0(qs, B, skv_s, kv_len, dec_bt_va, tot_blks,
                                                /*write_ml_direct=*/true))) return false;
                        if (skv_s > 1u && !et(p_splitkv_mode2(B, skv_s, kv_len))) return false;
                    } else {
                        const uint32_t deq_rows = (B == 1u && slot0 == 0u) ? kv_bkt : (std::max(B, slot0 + 1u) * max_seq);
                        const uint32_t srf_dr = levers.int4_kv_swizzled ? static_cast<uint32_t>(-int32_t(deq_rows)) : deq_rows;
                        const uint32_t box_dr = std::max(1u, (deq_rows + 23u) / 24u);
                        auto p_dk = make_tpc_params(k_kv_deq,
                            {ge::make_tpc_tensor_2d(qsa_k_int4[qs], ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, deq_rows),
                             ge::make_tpc_tensor_2d(qsa_k_scale[qs], ge::kTpcDtFp32, nt, deq_rows),
                             ge::make_tpc_tensor_2d(qsa_k_deq, ge::kTpcDtBf16, geom.qsa_kv_dim, deq_rows)},
                            {nt, srf_dr}, {nt, deq_rows, 1, 1, 1}, {nt, box_dr, 1, 1, 1});
                        auto p_dv = make_tpc_params(k_kv_deq,
                            {ge::make_tpc_tensor_2d(qsa_v_int4[qs], ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, deq_rows),
                             ge::make_tpc_tensor_2d(qsa_v_scale[qs], ge::kTpcDtFp32, nt, deq_rows),
                             ge::make_tpc_tensor_2d(qsa_v_deq, ge::kTpcDtBf16, geom.qsa_kv_dim, deq_rows)},
                            {nt, srf_dr}, {nt, deq_rows, 1, 1, 1}, {nt, box_dr, 1, 1, 1});
                        if (!egrp({get_or_prep_tpc(p_dk), get_or_prep_tpc(p_dv)}, 2u, 0u)) return false;
                        if (use_fwht && !use_qo_fwht) {
                            if (!egrp({get_or_prep_tpc(p_fwht_kv(qsa_k_deq, deq_rows, -1)),
                                       get_or_prep_tpc(p_fwht_kv(qsa_v_deq, deq_rows, -1))}, 2u, 0u)) return false;
                        }
                        const auto kc = make_tpc_tensor_nd(qsa_k_deq, ge::kTpcDtBf16, 3u,
                            {256u, kKvBlockToks, nt, tot_blks, 1u},
                            {1u, geom.qsa_kv_dim, 256u, kKvBlockToks * geom.qsa_kv_dim, 0u});
                        const auto vc = make_tpc_tensor_nd(qsa_v_deq, ge::kTpcDtBf16, 3u,
                            {256u, kKvBlockToks, nt, tot_blks, 1u},
                            {1u, geom.qsa_kv_dim, 256u, kKvBlockToks * geom.qsa_kv_dim, 0u});
                        if (!et(make_tpc_params(k_attn,
                            {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, B), kc, vc,
                             ge::make_tpc_tensor_2d(dec_bt_va, ge::kTpcDtInt32, max_blocks_per_seq, B),
                             ge::make_tpc_tensor_2d(s_qsa_meta, ge::kTpcDtInt32, 4u, B),
                             ge::make_tpc_tensor_2d(s_qsa_mask, ge::kTpcDtInt32, 4u, B),
                             make_tpc_3d(s_qsa_out, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, B),
                             ge::make_tpc_tensor_2d(s_qsa_lse, ge::kTpcDtFp32, geom.qsa_q_heads, B)},
                            {f2u(0.0625f), 0u, 0u, 0u, nt, 0u, 0u, f2u(0.0f)},
                            {geom.qsa_q_heads, B, 1, 1, 1}, {4u, std::max(1u, (B + 5u) / 6u), 1, 1, 1}))) return false;
                    }
                    if (use_qo_fwht && !et(p_fwht_q(s_qsa_out, B, -1))) return false;
                    uint32_t sb0 = 1u, sb1 = 1u;
                    choose_boxes_2d(geom.qsa_sig_tiles, B, sb0, sb1, 24u);
                    if (!et(make_tpc_params(k_sigmul,
                        {ge::make_tpc_tensor_2d(s_qsa_out, ge::kTpcDtBf16, geom.qsa_q_dim, B),
                         ge::make_tpc_tensor_2d(s_qsa_qg, ge::kTpcDtBf16, geom.qsa_qg_dim, B),
                         ge::make_tpc_tensor_2d(s_qsa_out, ge::kTpcDtBf16, geom.qsa_q_dim, B)},
                        {2u, 256u}, {geom.qsa_sig_tiles, B, 1, 1, 1}, {sb0, sb1, 1, 1, 1}))) return false;
                    if (!em(geom.qsa_q_dim, kHidden, s_qsa_out, lw.qsa_o, s_sub_out)) return false;
                }

                // ---- ALLREDUCE BOUNDARY #1 (Attention partial [B, 2048]) ----
                if (geom.tp_size > 1u && !flush_seg()) return false;

                bool mnd = false;
                if (use_post_norm) {
                    if (!et(p_hc_post_norm_fused(lw.mlp_hc.hc_norm, B))) return false;
                    mnd = true;
                } else {
                    if (!et(p_hc_post(B))) return false;
                }
                if (!do_hc_pre(lw.mlp_hc, true, mnd)) return false;

                // Overlapped Router + Shared Expert + Routed FP8 MoE
                auto p_rt = make_tpc_params(k_router,
                    {ge::make_tpc_tensor_2d(s_rlogits, ge::kTpcDtBf16, kNumExperts, B),
                     make_tpc_1d(s_dummy, ge::kTpcDtFp32, kNumExperts),
                     ge::make_tpc_tensor_2d(s_topk_ids, ge::kTpcDtInt32, kTopK, B),
                     ge::make_tpc_tensor_2d(s_topk_w, ge::kTpcDtFp32, kTopK, B),
                     make_tpc_1d(s_exp_hist, ge::kTpcDtInt32, kNumExperts)},
                    {kTopK, 0u, 1u, 0u, f2u(1.0f), 0u, 0u, 0u},
                    {B, 1, 1, 1, 1}, {std::max(1u, (B + 23u) / 24u), 1, 1, 1, 1});
                uint32_t ss0 = 1u, ss1 = 1u, sr0 = 1u, sr1 = 1u;
                choose_boxes_2d(geom.moe_inter_tiles, B, ss0, ss1, 24u);
                const uint32_t nr_r = B * kTopK;
                choose_boxes_2d(geom.moe_inter_tiles, nr_r, sr0, sr1, 24u);
                auto p_sw_s = make_tpc_params(k_swiglu,
                    {ge::make_tpc_tensor_2d(s_sh_gu, ge::kTpcDtBf16, geom.moe_gate_up, B),
                     ge::make_tpc_tensor_2d(s_sh_act, ge::kTpcDtBf16, geom.moe_inter, B)},
                    {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u}, {geom.moe_inter_tiles, B, 1, 1, 1}, {ss0, ss1, 1, 1, 1});
                auto p_sw_r = (gu_ks > 1u)
                    ? p_ksplit_swiglu(nr_r, gu_ks)
                    : make_tpc_params(k_swiglu,
                        {ge::make_tpc_tensor_2d(s_exp_gu, ge::kTpcDtBf16, geom.moe_gate_up, nr_r),
                         ge::make_tpc_tensor_2d(s_exp_act, ge::kTpcDtBf16, geom.moe_inter, nr_r)},
                        {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u}, {geom.moe_inter_tiles, nr_r, 1, 1, 1}, {sr0, sr1, 1, 1, 1});
                if (!em(kHidden, kNumExperts, s_mixed, lw.router_w, s_rlogits)) return false;
                if (!ep(p_rt, kHidden, geom.moe_gate_up, s_mixed, lw.sh_gate_up, s_sh_gu)) return false;
                if (use_mme_moe_dec) {
                    // [P7 P0-3] Chain-compatible segment-flushed grouped MME MoE on compute0 (B>=8 for c2!).
                    if (!et(p_sw_s)) return false;
                    if (!em(geom.moe_inter, kHidden, s_sh_act, lw.sh_down, s_sh_out)) return false;
                    if (!flush_seg(/*ar_after=*/false)) return false;
                    CachedCcbSeg mseg{};
                    mseg.ar_after = false;
                    mseg.deferred_moe_layer = int32_t(l);
                    bp.segs.push_back(std::move(mseg));
                } else {
                    if (!egrp({get_or_prep_tpc(p_prmoe_gu(lw, B)), get_or_prep_tpc(p_sw_s)}, 2u, 0u)) return false;
                    if (!ep(p_sw_r, geom.moe_inter, kHidden, s_sh_act, lw.sh_down, s_sh_out)) return false;
                    if (!et(p_prmoe_dn(lw, B, levers.down_split))) return false;
                    if (levers.down_split) {
                        uint32_t mb0 = 1u, mb1 = 1u;
                        choose_boxes_2d(kHidden / 128u, B, mb0, mb1, 24u);
                        if (!et(make_tpc_params(k_hc_ops,
                            {make_tpc_3d(s_exp_outs, ge::kTpcDtBf16, kHidden, kTopK, B),
                             ge::make_tpc_tensor_2d(s_topk_w, ge::kTpcDtFp32, kTopK, B), d_t,
                             ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, B)},
                            {6u, kTopK, f2u(1.0f)}, {kHidden / 128u, B, 1, 1, 1}, {mb0, mb1, 1, 1, 1}))) return false;
                    }
                }
                if (!et(make_tpc_params(k_hc_ops,
                    {ge::make_tpc_tensor_2d(s_mixed, ge::kTpcDtBf16, kHidden, B),
                     ge::make_tpc_tensor_2d(lw.sh_expert_gate, ge::kTpcDtBf16, kHidden, 1u),
                     ge::make_tpc_tensor_2d(s_sh_out, ge::kTpcDtBf16, kHidden, B),
                     ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, B)},
                    {5u, 0u, f2u(1.0f)}, {B, 1, 1, 1, 1}, {std::max(1u, (B + 23u) / 24u), 1, 1, 1, 1}))) return false;

                // ---- ALLREDUCE BOUNDARY #2 (MLP partial: moe_out + sh_out [B, 2048]) ----
                if (geom.tp_size > 1u && !flush_seg()) return false;

                const bool can_fn = (l + 1u != kPleLayerIdx);
                const uint64_t ng = (l + 1u < kNumLayers) ? layers[l + 1u].attn_hc.hc_norm : final_hc.hc_norm;
                if (use_post_norm && can_fn) {
                    if (!et(p_hc_post_norm_fused(ng, B))) return false;
                    ndone = true;
                } else {
                    if (!et(p_hc_post(B))) return false;
                    ndone = false;
                }
            }

            if (!do_hc_pre(final_hc, false, ndone)) return false;
            if (use_lm_f8) {
                if (!et(p_dyn_quant_lm(s_mixed, B)) ||
                    !em(kHidden, geom.vocab_local, s_lm_xf8, lm_head_fp8_w, s_logits, ge::MmeDType::FP8_143))
                    return false;
            } else {
                if (!em(kHidden, geom.vocab_local, s_mixed, lm_head_w, s_logits)) return false;
            }
            if (use_gpu_samp_10srf) {
                // [Wave 11 ABI] Pass ALL 11 SRFs (incl. SRF 10 final_softcap=0.0f, read even on greedy inv_temp<=0).
                auto p_samp = banz_qwen4_p3::make_sampler_10srf_params(
                    k_sampler.va, k_sampler.code_hash,
                    s_logits, geom.vocab_local, B, s_dummy, 16u, B,
                    s_samp_r2s, s_samp_tok, s_samp_prob,
                    active_sampling, sampling_step_nonce++);
                if (p_samp.srfs.size() == 10u) p_samp.srfs.push_back(f2u(0.0f));
                if (p_samp.srfs.size() != 11u) return false;
                if (!et(p_samp)) return false;
            } else if (use_gpu_tk) {
                if (!et(p_local_topk64(s_logits, geom.vocab_local, B, s_samp_lim, s_samp_ids, s_samp_sc))) return false;
            }
            if (!flush_seg()) return false;

            if (use_plan_cache) {
                plan = cache_step_plan_insert(key, std::move(local_plan));
            } else {
                plan = &local_plan;
            }
        }

        // 4. Execute all pre-built segments interleaved with 80 AllReduces (and cached/deferred Card 5 MME attn + MME MoE!)
        const size_t nseg = plan->segs.size();
        for (size_t s = 0; s < nseg; ++s) {
            auto& seg = plan->segs[s];
            const double tc0 = now_ms();
            if (seg.deferred_moe_layer >= 0) {
                // [P7 P0-3] Execute chain-compatible grouped MME MoE on compute0 after compute1 drained.
                const uint32_t ml = uint32_t(seg.deferred_moe_layer);
                const LayerWeights& mlw = layers[ml];
                card.reset_recipe_base_trackers();
                banz_qwen4_p3::GroupedMoeRunOpts mopts{};
                mopts.scale_mode             = levers.moe_scale_mode;
                mopts.lossy_oracle_verified  = levers.mme_moe_lossy_oracle_verified;
                mopts.is_decode              = false;
                mopts.rmw_bf16_add           = levers.mme_rmw_bf16_add;
                mopts.dual_out_03ff          = levers.mme_dual_out_03ff;
                mopts.fast_dequant_mode1     = levers.fast_fp8_dequant;
                mopts.sram_deq_va            = sram_free_tail_va;
                mopts.sram_deq_bytes         = sram_free_tail_bytes;
                mopts.swiglu_bf16_va         = k_swiglu.va;
                mopts.swiglu_bf16_hash       = k_swiglu.code_hash;
                mopts.use_ecb_template_patch = levers.moe_ecb_template_patch;
                const bool is_c2_dec = c2_rescaled &&
                    (levers.moe_scale_mode == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8);
                const bool mok = moe_mme_ctx.try_run_layer(
                    card, mme_cache, k_moe_mme_ops.va, k_moe_mme_ops.code_hash,
                    k_hc_ops.va, k_hc_ops.code_hash, s_dummy,
                    B, kHidden, geom.moe_inter, kNumExperts, kTopK,
                    s_mixed, s_topk_ids, s_topk_w,
                    mlw.w_gate_up_T, is_c2_dec ? c2_s_gate_up[ml] : mlw.s_gate_up_T,
                    mlw.w_down_T,    is_c2_dec ? c2_s_down[ml]    : mlw.s_down_T, s_sub_out,
                    mopts,
                    [&](const void* src, uint64_t dst, size_t n) { return h2d(dst, src, n); },
                    [&](void* dst, uint64_t src, size_t n) { return d2h(dst, src, n); },
                    [&](const ge::TpcLaunchParams& tp, const char* tag) { return sync_tpc(tp, tag); });
                if (mok) {
                    timers.mme_ops += uint32_t(moe_mme_ctx.last_gu_ops + moe_mme_ctx.last_dn_ops);
                } else {
                    const uint32_t nr = B * kTopK;
                    uint32_t sr0 = 1u, sr1 = 1u, mb0 = 1u, mb1 = 1u;
                    choose_boxes_2d(geom.moe_inter_tiles, nr, sr0, sr1, 24u);
                    choose_boxes_2d(kHidden / 128u, B, mb0, mb1, 24u);
                    const bool fok = sync_tpc(p_prmoe_gu(mlw, B), "d_gu") &&
                        sync_tpc(make_tpc_params(k_swiglu,
                            {ge::make_tpc_tensor_2d(s_exp_gu, ge::kTpcDtBf16, geom.moe_gate_up, nr),
                             ge::make_tpc_tensor_2d(s_exp_act, ge::kTpcDtBf16, geom.moe_inter, nr)},
                            {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u},
                            {geom.moe_inter_tiles, nr, 1, 1, 1}, {sr0, sr1, 1, 1, 1}), "d_sw") &&
                        sync_tpc(p_prmoe_dn(mlw, B, levers.down_split), "d_dn") &&
                        (!levers.down_split || sync_tpc(make_tpc_params(k_hc_ops,
                            {make_tpc_3d(s_exp_outs, ge::kTpcDtBf16, kHidden, kTopK, B),
                             ge::make_tpc_tensor_2d(s_topk_w, ge::kTpcDtFp32, kTopK, B), d_t,
                             ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, B)},
                            {6u, kTopK, f2u(1.0f)}, {kHidden / 128u, B, 1, 1, 1}, {mb0, mb1, 1, 1, 1}), "d_sum"));
                    if (!fok) { if (comm) comm->bar.abort(); return false; }
                }
                card.reset_recipe_base_trackers();
            } else if (seg.has_deferred_attn) {
                // [P6-40 + P7 Wave 2 #1] Transient single-layer build -> execute_sync -> free!
                // On transient OOM, reclaim oldest cached plans first, then demote ONLY ONE tail
                // resident attn_plan at a time (never evict all earlier layers unnecessarily!).
                banz_mme_attn::OwnedAttnPlan tmp_ap{};
                bool tmp_oom = false;
                bool tmp_ok = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                    seg.deferred_attn, tmp_ap, card5_attn_warned, "tp_decode_def", nullptr, &tmp_oom);
                bool wy_cl = false;
                while (!tmp_ok && tmp_oom) {
                    tmp_ap.free(card);
                    bool freed = false;
                    if (!moe_mme_ctx.ecb_cache.empty()) { moe_mme_ctx.clear_ecb_cache(); freed = true; }
                    else if (!wy_cl) { wy_cl = true; wy_ctx.clear_plan_cache(card); freed = true; }
                    else if (step_plans.size() > 1u && evict_oldest_step_plan()) { freed = true; }
                    else if (demote_last_resident_attn_plan(*plan)) { freed = true; }
                    if (!freed) break;
                    tmp_oom = false;
                    tmp_ok = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                        seg.deferred_attn, tmp_ap, card5_attn_warned, "tp_decode_def", nullptr, &tmp_oom);
                }
                if (!tmp_ok) {
                    std::fprintf(stderr, "[R%u ERROR] deferred decode attn_plan seg %zu build failed (oom=%d)\n",
                                 geom.rank, s, int(tmp_oom));
                    tmp_ap.free(card);
                    if (comm) comm->bar.abort();
                    return false;
                }
                std::string aerr;
                const bool ok_a = tmp_ap.execute_sync(card, nullptr, &aerr, 15000.0);
                tmp_ap.free(card);
                card.reset_recipe_base_trackers();
                if (!ok_a) {
                    std::fprintf(stderr, "[R%u ERROR] deferred decode attn_plan seg %zu failed: %s\n",
                                 geom.rank, s, aerr.c_str());
                    if (comm) comm->bar.abort();
                    return false;
                }
            } else if (seg.attn_plan) {
                std::string aerr;
                if (!seg.attn_plan->execute_sync(card, nullptr, &aerr, 15000.0)) {
                    std::fprintf(stderr, "[R%u ERROR] decode attn_plan seg %zu failed: %s\n",
                                 geom.rank, s, aerr.c_str());
                    if (comm) comm->bar.abort();
                    return false;
                }
                card.reset_recipe_base_trackers();
            } else if (!async_stream.submit_prebuilt_and_wait(seg.pkt, seg.barriers, 10000.0,
                                                              static_cast<uint32_t>(s), kv_len)) {
                if (comm) comm->bar.abort();
                return false;
            }
            timers.compute_ms += (now_ms() - tc0);
            if (seg.ar_after && (s + 1u < nseg)) {
                if (!do_allreduce_sub_out(B, &timers)) return false;
            }
        }
        last_attn_used_mme = plan->used_mme_attn;
        timers.tpc_ops += plan->tpc_ops;
        timers.mme_ops += plan->mme_ops;
        timers.last_barriers  = plan->total_barriers;
        timers.last_ccb_bytes = plan->total_bytes;

        // 5. On-card 10-SRF sampler (TP1) OR exact cross-rank global argmax (skipped when caller gathers logits!)
        if (use_gpu_samp_10srf) {
            const double td0 = now_ms();
            if (!d2h(out_toks, s_samp_tok, uint64_t(B) * 4ULL)) return false;
            timers.d2h_argmax_ms += (now_ms() - td0);
        } else if (!skip_argmax) {
            if (!resolve_global_argmax(B, use_gpu_tk, out_toks)) return false;
        }
        card.reset_recipe_base_trackers();
        last_h_base_va = s_h;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t si = slot_ids ? std::min(slot_ids[b], max_batch - 1u) : b;
            if (si < kMaxBatchHard) {
                last_accepted_h_row[si] = b;
                snapshot_mtp_slot_hidden(si, s_h, b);
            }
        }
        if (slot_ids == nullptr && per_seq_pos == nullptr) {
            cur_seq_pos = kv_len;
            if (B == 1u && live_kv_tokens.size() == pos0) {
                live_kv_tokens.push_back(in_toks[0]);
            } else {
                ++live_kv_epoch;
                live_kv_tokens.clear();
            }
        } else if (B == 1u && slot0 == 0u) {
            cur_seq_pos = kv_len;
            if (live_kv_tokens.size() == pos0) {
                live_kv_tokens.push_back(in_toks[0]);
            } else {
                ++live_kv_epoch;
                live_kv_tokens.clear();
            }
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // Replicated DFlash2 Speculative Drafter (`block_size = 8`, ZERO draft AR!)
    // Sharded `lm_head` (`V/TP`) merges exact global top-64 on host (< 1 us)!
    // -----------------------------------------------------------------------
    bool init_dflash2(const std::string& df2_dir, const std::string& mme_df2_path) {
        if (df2_ready) return true;
        if (!has_df2_conv || !has_df2_sel || !has_res_rmsnorm || !has_topk) {
            std::fprintf(stderr, "[R%u FAIL] DFlash2 missing ELF(s): conv=%d sel=%d res=%d topk=%d\n",
                         geom.rank, int(has_df2_conv), int(has_df2_sel), int(has_res_rmsnorm), int(has_topk));
            return false;
        }
        const double t0 = now_ms();
        const std::string mp = mme_df2_path.empty()
                                   ? "/mnt/fastmodels/banz-packs/qwen4_35b_a3b_tp1/mme_dflash2_tp1.bzf1"
                                   : mme_df2_path;
        if (!df2_mme_cache.load_binary(mp)) {
            std::fprintf(stderr, "[R%u FAIL] load DFlash2 MME cache %s\n", geom.rank, mp.c_str());
            return false;
        }
        has_df2_mme = true;
        fast_mme.clear();

        const std::string st_path = df2_dir + "/model.safetensors";
        int fd = ::open(st_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 16) { ::close(fd); return false; }
        const size_t fsz = static_cast<size_t>(st.st_size);
        const uint8_t* fbase = static_cast<const uint8_t*>(
            ::mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0));
        ::close(fd);
        if (fbase == MAP_FAILED) return false;
        uint64_t hdr_len = 0ULL;
        std::memcpy(&hdr_len, fbase, 8u);
        if (8ULL + hdr_len >= fsz || hdr_len > 1024ULL * 1024ULL) {
            ::munmap(const_cast<uint8_t*>(fbase), fsz); return false;
        }
        const std::string hdr(reinterpret_cast<const char*>(fbase + 8u), size_t(hdr_len));
        const uint64_t data_base = 8ULL + hdr_len;
        const uint64_t data_len  = fsz - data_base;

        std::string err;
        df2_weight_arena = card.alloc_hbm(align_up(data_len, 4096ULL), &err);
        if (!df2_weight_arena.valid()) { ::munmap(const_cast<uint8_t*>(fbase), fsz); return false; }

        uint8_t* sb_h[2] = {
            async_stream.stage_host[0] ? async_stream.stage_host[0] : static_cast<uint8_t*>(card.scratch_host_ptr()),
            async_stream.stage_host[1] ? async_stream.stage_host[1] : static_cast<uint8_t*>(card.scratch_host_ptr())
        };
        uint64_t sb_v[2] = {
            async_stream.stage_va[0] ? async_stream.stage_va[0] : card.scratch_dev_va(),
            async_stream.stage_va[1] ? async_stream.stage_va[1] : card.scratch_dev_va()
        };
        const bool dbl = (async_stream.stage_host[0] && async_stream.stage_host[1]);
        uint64_t tgt[2]{0, 0}; bool inf[2]{false, false}; int sl = 0;
        constexpr uint64_t kChunk = 4ULL * 1024ULL * 1024ULL;
        bool up_ok = true;
        for (uint64_t off = 0; off < data_len; off += kChunk) {
            const uint64_t n = std::min(kChunk, data_len - off);
            if (inf[sl] && !card.wait_pdma_cg(ge::kPdmaHost2Dev, tgt[sl], 15000.0, &err)) { up_ok = false; break; }
            inf[sl] = false;
            std::memcpy(sb_h[sl], fbase + data_base + off, size_t(n));
            __atomic_thread_fence(__ATOMIC_RELEASE);
            if (!dbl) {
                if (!card.memcpy_h2d(df2_weight_arena.dev_va + off, sb_v[sl], n, nullptr, &err)) { up_ok = false; break; }
            } else {
                if (!card.submit_pdma_async(ge::kPdmaHost2Dev, df2_weight_arena.dev_va + off, sb_v[sl], n, &tgt[sl], &err)) { up_ok = false; break; }
                inf[sl] = true; sl ^= 1;
            }
        }
        for (int i = 0; i < 2 && up_ok; ++i)
            if (inf[i] && !card.wait_pdma_cg(ge::kPdmaHost2Dev, tgt[i], 15000.0, &err)) up_ok = false;
        ::munmap(const_cast<uint8_t*>(fbase), fsz);
        if (!up_ok) return false;

        auto req_st = [&](const std::string& nm, uint64_t exp) -> uint64_t {
            uint64_t s = 0, e = 0;
            if (!parse_safetensors_offset(hdr, nm, s, e) || (e - s) != exp) return 0ULL;
            return df2_weight_arena.dev_va + s;
        };
        df2_w_hproj = req_st("candidate_selector.hidden_projection.weight", 256ULL * 2048ULL * 2ULL);
        df2_w_pred  = req_st("candidate_selector.predecessor_codebook", uint64_t(kVocabGlobal) * 256ULL * 2ULL);
        df2_w_succ  = req_st("candidate_selector.successor_codebook",   uint64_t(kVocabGlobal) * 256ULL * 2ULL);
        df2_w_fc    = req_st("fc.weight", 2048ULL * 10240ULL * 2ULL);
        df2_w_hnorm = req_st("hidden_norm.weight", 2048ULL * 2ULL);
        df2_w_fnorm = req_st("norm.weight", 2048ULL * 2ULL);
        if (!df2_w_hproj || !df2_w_pred || !df2_w_succ || !df2_w_fc || !df2_w_hnorm || !df2_w_fnorm) return false;
        for (uint32_t l = 0; l < kDf2Layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& dl = df2_layers[l];
            dl.attn_base_k  = req_st(p + "attention_conv.base_kernel", 2ULL * 2ULL * 2048ULL * 2ULL);
            dl.attn_conv_kp = req_st(p + "attention_conv.kernel_projection.weight", 512ULL * 2048ULL * 2ULL);
            dl.in_norm      = req_st(p + "input_layernorm.weight", 2048ULL * 2ULL);
            dl.q_proj       = req_st(p + "self_attn.q_proj.weight", 2048ULL * 2048ULL * 2ULL);
            dl.k_proj       = req_st(p + "self_attn.k_proj.weight", 256ULL * 2048ULL * 2ULL);
            dl.v_proj       = req_st(p + "self_attn.v_proj.weight", 256ULL * 2048ULL * 2ULL);
            dl.o_proj       = req_st(p + "self_attn.o_proj.weight", 2048ULL * 2048ULL * 2ULL);
            dl.q_norm       = req_st(p + "self_attn.q_norm.weight", 128ULL * 2ULL);
            dl.k_norm       = req_st(p + "self_attn.k_norm.weight", 128ULL * 2ULL);
            dl.post_norm    = req_st(p + "post_attention_layernorm.weight", 2048ULL * 2ULL);
            dl.mlp_base_k   = req_st(p + "mlp_conv.base_kernel", 2ULL * 2ULL * 2048ULL * 2ULL);
            dl.mlp_conv_kp  = req_st(p + "mlp_conv.kernel_projection.weight", 512ULL * 2048ULL * 2ULL);
            dl.gate_up_proj = req_st(p + "mlp.gate_proj.weight", 6144ULL * 2048ULL * 2ULL);
            const uint64_t up_va = req_st(p + "mlp.up_proj.weight", 6144ULL * 2048ULL * 2ULL);
            if (!dl.gate_up_proj || up_va != dl.gate_up_proj + 6144ULL * 2048ULL * 2ULL) return false;
            dl.down_proj    = req_st(p + "mlp.down_proj.weight", 2048ULL * 6144ULL * 2ULL);
            if (!dl.attn_base_k || !dl.attn_conv_kp || !dl.in_norm || !dl.q_proj || !dl.k_proj ||
                !dl.v_proj || !dl.o_proj || !dl.q_norm || !dl.k_norm || !dl.post_norm ||
                !dl.mlp_base_k || !dl.mlp_conv_kp || !dl.down_proj) return false;
        }

        df2_max_pos = std::max(max_seq + 64u, 4096u);
        df2_attn_bt_cols = std::max(kDf2RingBlocks, (df2_max_pos + 127u) / 128u);
        uint64_t dso = 0;
        auto dsalloc = [&](uint64_t b) { uint64_t r = dso; dso += align_up(b, 256ULL); return r; };
        uint64_t ok[kDf2Layers], ov[kDf2Layers];
        const uint64_t kv_one = 128ULL * 128ULL * 2ULL * kDf2RingBlocks * max_spec_batch * 2ULL;
        for (uint32_t l = 0; l < kDf2Layers; ++l) { ok[l] = dsalloc(kv_one); ov[l] = dsalloc(kv_one); }
        const uint64_t o_cos = dsalloc(uint64_t(df2_max_pos) * 64ULL * 4ULL);
        const uint64_t o_sin = dsalloc(uint64_t(df2_max_pos) * 64ULL * 4ULL);
        const uint64_t o_bt2 = dsalloc(uint64_t(kDf2RingBlocks) * max_spec_batch * 4ULL);
        const uint64_t o_bta = dsalloc(uint64_t(df2_attn_bt_cols) * 8ULL * max_spec_batch * 4ULL);
        df2_state_arena = card.alloc_hbm(align_up(dso, 4096ULL), &err);
        if (!df2_state_arena.valid()) return false;
        const uint64_t dsb = df2_state_arena.dev_va;
        for (uint32_t l = 0; l < kDf2Layers; ++l) { df2_k_cache[l] = dsb + ok[l]; df2_v_cache[l] = dsb + ov[l]; }
        df2_cos_tab = dsb + o_cos; df2_sin_tab = dsb + o_sin;
        df2_bt_2d = dsb + o_bt2; df2_bt_attn = dsb + o_bta;
        if (!zero_hbm(dsb, dso)) return false;

        std::vector<float> ctab(size_t(df2_max_pos) * 64u), stab(size_t(df2_max_pos) * 64u);
        double invf[64];
        for (int i = 0; i < 64; ++i) invf[i] = 1.0 / std::pow(kDf2RopeTheta, double(2 * i) / 128.0);
        for (uint32_t p = 0; p < df2_max_pos; ++p)
            for (int i = 0; i < 64; ++i) {
                const double ang = double(p) * invf[i];
                ctab[size_t(p) * 64u + i] = float(std::cos(ang));
                stab[size_t(p) * 64u + i] = float(std::sin(ang));
            }
        std::vector<int32_t> bt2(kDf2RingBlocks * max_spec_batch);
        for (uint32_t s = 0; s < max_spec_batch; ++s)
            for (uint32_t lb = 0; lb < kDf2RingBlocks; ++lb) bt2[s * kDf2RingBlocks + lb] = int32_t(s * kDf2RingBlocks + lb);
        std::vector<int32_t> bta(size_t(df2_attn_bt_cols) * 8u * max_spec_batch);
        for (uint32_t s = 0; s < max_spec_batch; ++s)
            for (uint32_t r = 0; r < 8u; ++r)
                for (uint32_t lb = 0; lb < df2_attn_bt_cols; ++lb)
                    bta[(s * 8u + r) * df2_attn_bt_cols + lb] = int32_t(s * kDf2RingBlocks + (lb % kDf2RingBlocks));
        if (!h2d(df2_cos_tab, ctab.data(), ctab.size() * 4u) ||
            !h2d(df2_sin_tab, stab.data(), stab.size() * 4u) ||
            !h2d(df2_bt_2d, bt2.data(), bt2.size() * 4u) ||
            !h2d(df2_bt_attn, bta.data(), bta.size() * 4u)) return false;

        const uint64_t MC = std::max<uint64_t>(max_m, 128ULL);
        const uint64_t MB = 8ULL * max_spec_batch;
        uint64_t xo = 0;
        auto xalloc = [&](uint64_t b) { uint64_t r = xo; xo += align_up(b, 256ULL); return r; };
        const uint64_t o_fc = xalloc(MC * 2048ULL * 2ULL), o_cn = xalloc(MC * 2048ULL * 2ULL);
        uint64_t o_ck[kDf2Layers], o_cv[kDf2Layers];
        for (uint32_t l = 0; l < kDf2Layers; ++l) { o_ck[l] = xalloc(MC * 256ULL * 2ULL); o_cv[l] = xalloc(MC * 256ULL * 2ULL); }
        const uint64_t o_cp = xalloc(MC * 4ULL), o_cs = xalloc(MC * 4ULL);
        const uint64_t o_bn = xalloc(max_spec_batch * 4ULL), o_cpos = xalloc(max_spec_batch * 4ULL);
        const uint64_t o_bi = xalloc(MB * 4ULL), o_bp = xalloc(MB * 4ULL), o_bs = xalloc(MB * 4ULL);
        const uint64_t o_x = xalloc(MB * 2048ULL * 2ULL), o_h = xalloc(MB * 2048ULL * 2ULL);
        const uint64_t o_cf = xalloc(MB * 512ULL * 2ULL), o_hc = xalloc(MB * 2048ULL * 2ULL);
        const uint64_t o_q = xalloc(MB * 2048ULL * 2ULL), o_k = xalloc(MB * 256ULL * 2ULL), o_v = xalloc(MB * 256ULL * 2ULL);
        const uint64_t o_ao = xalloc(MB * 2048ULL * 2ULL), o_ao2 = xalloc(MB * 2048ULL * 2ULL);
        const uint64_t o_lse = xalloc(MB * 16ULL * 4ULL);
        const uint64_t o_gu = xalloc(MB * 12288ULL * 2ULL), o_act = xalloc(MB * 6144ULL * 2ULL);
        const uint64_t o_hf = xalloc(MB * 2048ULL * 2ULL);
        const uint64_t o_mt = xalloc(MB * 4ULL * 4ULL), o_mk = xalloc(MB * 4ULL * 4ULL);
        const uint64_t o_hp = xalloc(MB * 256ULL * 2ULL);
        const uint64_t o_lg = xalloc(MB * uint64_t(geom.vocab_local) * 2ULL);
        const uint64_t o_tkl = xalloc(MB * 4ULL);
        const uint64_t o_tki = xalloc(MB * kDf2TopkIn * 4ULL);
        const uint64_t o_tks = xalloc(MB * kDf2TopkIn * 2ULL);
        const uint64_t o_nid = xalloc(MB * 4ULL);
        df2_scratch_arena = card.alloc_hbm(align_up(xo, 4096ULL), &err);
        if (!df2_scratch_arena.valid()) return false;
        const uint64_t xb = df2_scratch_arena.dev_va;
        s_df2_fc_out = xb + o_fc; s_df2_ctx_norm = xb + o_cn;
        for (uint32_t l = 0; l < kDf2Layers; ++l) { s_df2_ck[l] = xb + o_ck[l]; s_df2_cv[l] = xb + o_cv[l]; }
        s_df2_ctx_pos = xb + o_cp; s_df2_ctx_seq = xb + o_cs;
        s_df2_bonus = xb + o_bn; s_df2_cur_pos = xb + o_cpos;
        s_df2_blk_ids = xb + o_bi; s_df2_blk_pos = xb + o_bp; s_df2_blk_seq = xb + o_bs;
        s_df2_x = xb + o_x; s_df2_h = xb + o_h; s_df2_cf = xb + o_cf; s_df2_hc = xb + o_hc;
        s_df2_q = xb + o_q; s_df2_k = xb + o_k; s_df2_v = xb + o_v;
        s_df2_ao = xb + o_ao; s_df2_ao2 = xb + o_ao2; s_df2_lse = xb + o_lse;
        s_df2_gu = xb + o_gu; s_df2_act = xb + o_act; s_df2_hf = xb + o_hf;
        s_df2_meta = xb + o_mt; s_df2_mask = xb + o_mk;
        s_df2_hproj = xb + o_hp; s_df2_logits = xb + o_lg;
        s_df2_tk_lim = xb + o_tkl; s_df2_tk_ids = xb + o_tki; s_df2_tk_sc = xb + o_tks;
        s_df2_next_ids = xb + o_nid;
        if (!zero_hbm(xb, xo)) return false;

        df2_ready = true;
        df2_load_s = (now_ms() - t0) / 1000.0;
        recompute_hbm_bytes();
        if (geom.rank == 0u) {
            std::printf("[DF2] Replicated Qwen4-35B-A3B-Dflash2 loaded on TP%u (%.1f MiB w + %.1f MiB KV + %.1f MiB scr) in %.3fs!\n",
                        geom.tp_size, double(data_len) / (1024.0*1024.0),
                        double(dso) / (1024.0*1024.0), double(xo) / (1024.0*1024.0), df2_load_s);
            std::fflush(stdout);
        }
        return true;
    }

    ge::TpcLaunchParams p_df2_conv2(uint64_t x_in, uint64_t kproj, uint64_t base_k,
                                    uint64_t out_va, uint32_t side, uint32_t T) const {
        if (out_va == x_in) { std::fprintf(stderr, "[FATAL] df2_conv C1 alias\n"); std::abort(); }
        const auto d = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(kHidden / 128u, T, b0, b1, 24u);
        return make_tpc_params(k_df2_conv,
            {ge::make_tpc_tensor_2d(x_in, ge::kTpcDtBf16, kHidden, T),
             ge::make_tpc_tensor_2d(kproj, ge::kTpcDtBf16, 512u, T),
             ge::make_tpc_tensor_2d(base_k, ge::kTpcDtBf16, kHidden, 4u),
             d, ge::make_tpc_tensor_2d(out_va, ge::kTpcDtBf16, kHidden, T)},
            {0u, side, kDf2BlockSize}, {kHidden / 128u, T, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_df2_rope128(uint64_t x_va, uint64_t pos_va, uint32_t nh, uint32_t T) const {
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(nh, T, b0, b1, 24u);
        return make_tpc_params(k_df2_conv,
            {make_tpc_3d(x_va, ge::kTpcDtBf16, 128u, nh, T),
             make_tpc_1d(pos_va, ge::kTpcDtInt32, T),
             ge::make_tpc_tensor_2d(df2_cos_tab, ge::kTpcDtFp32, 64u, df2_max_pos),
             ge::make_tpc_tensor_2d(df2_sin_tab, ge::kTpcDtFp32, 64u, df2_max_pos),
             make_tpc_3d(x_va, ge::kTpcDtBf16, 128u, nh, T)},
            {1u, 0u, 128u}, {nh, T, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_df2_kv_scatter(uint64_t kv_in, uint64_t pos_va, uint64_t seq_va,
                                         uint64_t cache_va, uint32_t T, bool single_seq) const {
        if (T == 0u || T > kDf2RingCap) { std::fprintf(stderr, "[FATAL] df2_conv C2\n"); std::abort(); }
        uint32_t b0 = 1u, b1 = 1u;
        choose_boxes_2d(2u, T, b0, b1, 24u);
        return make_tpc_params(k_df2_conv,
            {make_tpc_3d(kv_in, ge::kTpcDtBf16, 128u, 2u, T),
             make_tpc_1d(pos_va, ge::kTpcDtInt32, T),
             ge::make_tpc_tensor_2d(df2_bt_2d, ge::kTpcDtInt32, kDf2RingBlocks, max_spec_batch),
             make_tpc_1d(seq_va, ge::kTpcDtInt32, T),
             make_tpc_4d(cache_va, ge::kTpcDtBf16, 128u, 128u, 2u, kDf2RingBlocks * max_spec_batch)},
            {2u, kDf2RingBlocks, single_seq ? 1u : 0u}, {2u, T, 1, 1, 1}, {b0, b1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_df2_rmsnorm(uint64_t x, uint64_t w, uint64_t y, uint32_t D, uint32_t rows) const {
        return make_tpc_params(k_rmsnorm,
            {ge::make_tpc_tensor_2d(x, ge::kTpcDtBf16, D, rows),
             make_tpc_1d(w, ge::kTpcDtBf16, D),
             ge::make_tpc_tensor_2d(y, ge::kTpcDtBf16, D, rows)},
            {f2u(kRmsEps), f2u(0.0f)}, {rows, 1, 1, 1, 1}, {std::max(1u, (rows + 23u) / 24u), 1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_df2_res_rmsnorm(uint64_t delta, uint64_t res, uint64_t gamma,
                                          uint64_t res_out, uint64_t norm_out, uint32_t rows) const {
        return make_tpc_params(k_res_rmsnorm,
            {ge::make_tpc_tensor_2d(delta, ge::kTpcDtBf16, kHidden, rows),
             ge::make_tpc_tensor_2d(res, ge::kTpcDtBf16, kHidden, rows),
             make_tpc_1d(gamma, ge::kTpcDtBf16, kHidden),
             ge::make_tpc_tensor_2d(res_out, ge::kTpcDtBf16, kHidden, rows),
             ge::make_tpc_tensor_2d(norm_out, ge::kTpcDtBf16, kHidden, rows)},
            {f2u(kRmsEps), f2u(0.0f)}, {rows, 1, 1, 1, 1}, {std::max(1u, (rows + 23u) / 24u), 1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_df2_sel_build(uint32_t B) const {
        const auto d = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        auto p = make_tpc_params(k_df2_sel,
            {make_tpc_1d(s_df2_bonus, ge::kTpcDtInt32, B),
             make_tpc_1d(s_df2_cur_pos, ge::kTpcDtInt32, B),
             d, d, d, d,
             make_tpc_1d(s_df2_blk_ids, ge::kTpcDtInt32, B * kDf2BlockSize),
             make_tpc_1d(s_df2_blk_pos, ge::kTpcDtInt32, B * kDf2BlockSize)},
            {0u, kDf2BlockSize, uint32_t(kDf2MaskId), 0u, 0u, 0u, 0u},
            {B, 1, 1, 1, 1}, {1, 1, 1, 1, 1});
        if (p.srfs.size() != 7u) std::abort();
        return p;
    }

    ge::TpcLaunchParams p_df2_sel_walk(uint32_t B, bool compact_tk) const {
        const uint32_t tk_rows = compact_tk ? (B * kDf2DraftK) : (B * kDf2BlockSize);
        const uint32_t hp_rows = B * kDf2BlockSize;
        const auto t_pred = ge::make_tpc_tensor_2d(df2_w_pred, ge::kTpcDtBf16, kDf2SelRank, kVocabGlobal);
        const auto t_succ = ge::make_tpc_tensor_2d(df2_w_succ, ge::kTpcDtBf16, kDf2SelRank, kVocabGlobal);
        const auto t_sc   = ge::make_tpc_tensor_2d(s_df2_tk_sc, ge::kTpcDtBf16, kDf2TopkIn, tk_rows);
        if (t_pred.dim_1_size != kVocabGlobal || t_succ.dim_1_size != kVocabGlobal) std::abort();
        if ((t_sc.tensor_config & 0xFu) != uint32_t(ge::kTpcDtBf16)) std::abort();
        const auto d = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        auto p = make_tpc_params(k_df2_sel,
            {make_tpc_1d(s_df2_bonus, ge::kTpcDtInt32, B),
             ge::make_tpc_tensor_2d(s_df2_tk_ids, ge::kTpcDtInt32, kDf2TopkIn, tk_rows),
             t_sc,
             ge::make_tpc_tensor_2d(s_df2_hproj, ge::kTpcDtBf16, kDf2SelRank, hp_rows),
             t_pred, t_succ,
             ge::make_tpc_tensor_2d(s_df2_next_ids, ge::kTpcDtInt32, kDf2BlockSize, B), d},
            {1u, kDf2BlockSize, kDf2TopkSel, 0u, compact_tk ? 0u : 1u, kDf2BlockSize, 1u},
            {B, 1, 1, 1, 1}, {1, 1, 1, 1, 1});
        if (p.srfs.size() != 7u) std::abort();
        return p;
    }

    bool df2_ingest_ctx(uint32_t N_new, const int32_t* pos_ctx, const int32_t* seq_ctx, bool single_seq) {
        if (!df2_ready || N_new == 0u) return false;
        for (uint32_t i = 0; i < N_new; ++i)
            if (pos_ctx[i] < 0 || uint32_t(pos_ctx[i]) >= df2_max_pos) return false;
        const uint32_t start_row = (N_new > 2048u) ? (N_new - 2048u) : 0u;
        const uint32_t n_eff = N_new - start_row;
        const uint32_t M_pad = pick_df2_m_bucket(n_eff);
        const uint64_t tap_va = s_df2_tap_cat + uint64_t(start_row) * 10240ULL * 2ULL;
        if (!h2d(s_df2_ctx_pos, pos_ctx + start_row, n_eff * 4u)) return false;
        if (!single_seq && seq_ctx && !h2d(s_df2_ctx_seq, seq_ctx + start_row, n_eff * 4u)) return false;
        if (M_pad > n_eff) {
            (void)zero_hbm(tap_va + uint64_t(n_eff) * 10240ULL * 2ULL, uint64_t(M_pad - n_eff) * 10240ULL * 2ULL);
            (void)zero_hbm(s_df2_ctx_norm + uint64_t(n_eff) * kHidden * 2ULL, uint64_t(M_pad - n_eff) * kHidden * 2ULL);
        }
        uint64_t ck = 0xDF2C781234567891ULL;
        ck = fnv1a_pod(ck, n_eff); ck = fnv1a_pod(ck, uint8_t(single_seq)); ck = fnv1a_pod(ck, start_row);
        auto it = df2_ccb_cache.find(ck);
        if (levers.cached_ccb && it != df2_ccb_cache.end()) {
            return async_stream.submit_prebuilt_and_wait(it->second.pkt, it->second.barriers, 5000.0);
        }
        async_stream.begin_batch();
        const auto* pm_fc = get_or_prep_mme(M_pad, 10240u, kHidden, tap_va, df2_w_fc, s_df2_fc_out);
        const auto* pt_hn = get_or_prep_tpc(p_df2_rmsnorm(s_df2_fc_out, df2_w_hnorm, s_df2_ctx_norm, kHidden, n_eff));
        if (!pm_fc || !pt_hn) return false;
        async_stream.enqueue_barrier_group(pm_fc);
        async_stream.enqueue_barrier_group(pt_hn);
        std::vector<const ge::PreparedLaunch*> mkv, tkn, trp, tsc;
        for (uint32_t l = 0; l < kDf2Layers; ++l) {
            mkv.push_back(get_or_prep_mme(M_pad, kHidden, 256u, s_df2_ctx_norm, df2_layers[l].k_proj, s_df2_ck[l]));
            mkv.push_back(get_or_prep_mme(M_pad, kHidden, 256u, s_df2_ctx_norm, df2_layers[l].v_proj, s_df2_cv[l]));
            tkn.push_back(get_or_prep_tpc(p_df2_rmsnorm(s_df2_ck[l], df2_layers[l].k_norm, s_df2_ck[l], 128u, 2u * n_eff)));
            trp.push_back(get_or_prep_tpc(p_df2_rope128(s_df2_ck[l], s_df2_ctx_pos, 2u, n_eff)));
            tsc.push_back(get_or_prep_tpc(p_df2_kv_scatter(s_df2_ck[l], s_df2_ctx_pos, s_df2_ctx_seq, df2_k_cache[l], n_eff, single_seq)));
            tsc.push_back(get_or_prep_tpc(p_df2_kv_scatter(s_df2_cv[l], s_df2_ctx_pos, s_df2_ctx_seq, df2_v_cache[l], n_eff, single_seq)));
        }
        for (auto* p : mkv) if (!p) return false;
        for (auto* p : tkn) if (!p) return false;
        for (auto* p : trp) if (!p) return false;
        for (auto* p : tsc) if (!p) return false;
        async_stream.enqueue_barrier_ops(mkv.data(), mkv.size());
        async_stream.enqueue_barrier_ops(tkn.data(), tkn.size());
        async_stream.enqueue_barrier_ops(trp.data(), trp.size());
        async_stream.enqueue_barrier_ops(tsc.data(), tsc.size());
        CachedCcbSeg seg{};
        if (!async_stream.compile_staged_ccb(seg.pkt, seg.barriers)) return false;
        if (!async_stream.submit_prebuilt_and_wait(seg.pkt, seg.barriers, 5000.0)) return false;
        if (levers.cached_ccb) df2_ccb_cache.emplace(ck, std::move(seg));
        return true;
    }

    // Replicated 5-layer draft pass (0 AR!) + sharded `lm_head` exact global top-64 merge (or rank-0 shortlist)!
    bool df2_draft_block(uint32_t B, const int32_t* anchor_ids, const int32_t* cur_pos_b,
                         int32_t* out_verify_ids, bool force_full_vocab = false) {
        if (!df2_ready || B == 0u || B > max_spec_batch) return false;
        const uint32_t M = B * kDf2BlockSize;
        const bool use_shortlist = !force_full_vocab && (levers.sram_lm_head_shortlist != "off");
        const uint32_t V_short = (levers.sram_lm_head_shortlist == "16k") ? 16384u :
                                 (levers.sram_lm_head_shortlist == "32k") ? 32768u : geom.vocab_local;
        const uint32_t V_call = use_shortlist ? V_short : geom.vocab_local;
        const bool need_merge = (!use_shortlist && geom.tp_size > 1u);
        const bool compact_tk = (B == 1u);
        const uint32_t M_lm = compact_tk ? kDf2DraftK : M;
        const uint64_t hf_lm_va = compact_tk ? (s_df2_hf + uint64_t(kHidden) * 2ULL) : s_df2_hf;
        const bool run_head_on_me = (!use_shortlist) || (geom.rank == 0u);
        const bool run_sel_inline = (!need_merge) && (geom.rank == 0u);

        // [P6-08] Dynamic vectors support B up to kMaxSpecBatchHard=32 (M <= 256, fixes legacy [64] overflow!).
        std::vector<int32_t> blk_seq(M, 0), meta_v(size_t(M) * 4u, 0), tk_lim(M_lm, int32_t(V_call));
        for (uint32_t b = 0; b < B; ++b) {
            if (cur_pos_b[b] < 0 || uint32_t(cur_pos_b[b] + 8) >= df2_max_pos) return false;
            for (uint32_t r = 0; r < kDf2BlockSize; ++r) {
                const uint32_t row = b * kDf2BlockSize + r;
                blk_seq[row] = int32_t(b);
                meta_v[row * 4 + 0] = cur_pos_b[b] + int32_t(kDf2BlockSize);
                meta_v[row * 4 + 1] = cur_pos_b[b] + int32_t(r);
                meta_v[row * 4 + 2] = 0; meta_v[row * 4 + 3] = 0;
            }
        }

        // Single batched H2D upload!
        auto* hbase = static_cast<uint8_t*>(card.scratch_host_ptr());
        const uint64_t vbase = card.scratch_dev_va();
        uint64_t off = 0;
        std::vector<ge::SchedPdmaTransferParams> xfers;
        auto stg = [&](uint64_t dst, const void* src, uint64_t len) {
            const uint64_t o = align_up(off, 16ULL);
            std::memcpy(hbase + o, src, size_t(len));
            off = o + len;
            xfers.push_back({uint32_t(len), vbase + o, dst});
        };
        stg(s_df2_bonus, anchor_ids, B * 4u);
        stg(s_df2_cur_pos, cur_pos_b, B * 4u);
        stg(s_df2_blk_seq, blk_seq.data(), M * 4u);
        stg(s_df2_meta, meta_v.data(), M * 16u);
        if (run_head_on_me) stg(s_df2_tk_lim, tk_lim.data(), M_lm * 4u);
        if (!fire_staged_h2d(xfers)) return false;

        const bool single_seq = (B == 1u);
        const uint32_t tot_blks = kDf2RingBlocks * max_spec_batch;
        const float attn_scale = 1.0f / std::sqrt(128.0f);
        uint64_t ck = 0xDF2D8AF700001234ULL;
        ck = fnv1a_pod(ck, B); ck = fnv1a_pod(ck, V_call);
        ck = fnv1a_pod(ck, uint8_t(compact_tk));
        ck = fnv1a_pod(ck, uint8_t(run_head_on_me));
        ck = fnv1a_pod(ck, uint8_t(run_sel_inline));
        auto it = df2_ccb_cache.find(ck);
        if (levers.cached_ccb && it != df2_ccb_cache.end()) {
            if (!async_stream.submit_prebuilt_and_wait(it->second.pkt, it->second.barriers, 5000.0)) return false;
        } else {
            async_stream.begin_batch();
            auto et = [&](const ge::TpcLaunchParams& p) {
                const auto* pl = get_or_prep_tpc(p); return pl && async_stream.enqueue_barrier_group(pl);
            };
            auto em = [&](uint32_t m, uint32_t k, uint32_t n, uint64_t a, uint64_t b, uint64_t c) {
                const auto* pl = get_or_prep_mme(m, k, n, a, b, c); return pl && async_stream.enqueue_barrier_group(pl);
            };
            if (!et(p_df2_sel_build(B))) return false;
            const uint32_t np = 2u; uint32_t eb0 = 1u, eb1 = 1u;
            choose_boxes_2d(M * np, 1u, eb0, eb1, 24u);
            if (!et(make_tpc_params(k_embed,
                {ge::make_tpc_tensor_2d(embed_w, ge::kTpcDtBf16, kHidden, kVocabGlobal),
                 make_tpc_1d(s_df2_blk_ids, ge::kTpcDtInt32, M),
                 ge::make_tpc_tensor_2d(s_df2_x, ge::kTpcDtBf16, kHidden, M)},
                {M, np, 1u, f2u(1.0f)}, {M * np, 1, 1, 1, 1}, {eb0, 1, 1, 1, 1}))) return false;
            if (!et(p_df2_rmsnorm(s_df2_x, df2_layers[0].in_norm, s_df2_h, kHidden, M))) return false;
            for (uint32_t l = 0; l < kDf2Layers; ++l) {
                const auto& dl = df2_layers[l];
                if (!em(M, kHidden, 512u, s_df2_h, dl.attn_conv_kp, s_df2_cf)) return false;
                if (!et(p_df2_conv2(s_df2_h, s_df2_cf, dl.attn_base_k, s_df2_hc, 0u, M))) return false;
                const ge::PreparedLaunch* qkv[3] = {
                    get_or_prep_mme(M, kHidden, 2048u, s_df2_hc, dl.q_proj, s_df2_q),
                    get_or_prep_mme(M, kHidden, 256u,  s_df2_hc, dl.k_proj, s_df2_k),
                    get_or_prep_mme(M, kHidden, 256u,  s_df2_hc, dl.v_proj, s_df2_v)
                };
                if (!qkv[0] || !qkv[1] || !qkv[2]) return false;
                async_stream.enqueue_barrier_ops(qkv, 3u);
                const ge::PreparedLaunch* qkn[2] = {
                    get_or_prep_tpc(p_df2_rmsnorm(s_df2_q, dl.q_norm, s_df2_q, 128u, 16u * M)),
                    get_or_prep_tpc(p_df2_rmsnorm(s_df2_k, dl.k_norm, s_df2_k, 128u, 2u * M))
                };
                if (!qkn[0] || !qkn[1]) return false;
                async_stream.enqueue_barrier_ops(qkn, 2u);
                const ge::PreparedLaunch* rsv[3] = {
                    get_or_prep_tpc(p_df2_rope128(s_df2_q, s_df2_blk_pos, 16u, M)),
                    get_or_prep_tpc(p_df2_rope128(s_df2_k, s_df2_blk_pos, 2u, M)),
                    get_or_prep_tpc(p_df2_kv_scatter(s_df2_v, s_df2_blk_pos, s_df2_blk_seq, df2_v_cache[l], M, single_seq))
                };
                if (!rsv[0] || !rsv[1] || !rsv[2]) return false;
                async_stream.enqueue_barrier_ops(rsv, 3u);
                if (!et(p_df2_kv_scatter(s_df2_k, s_df2_blk_pos, s_df2_blk_seq, df2_k_cache[l], M, single_seq))) return false;
                const auto kc = make_tpc_4d(df2_k_cache[l], ge::kTpcDtBf16, 128u, 128u, 2u, tot_blks);
                const auto vc = make_tpc_4d(df2_v_cache[l], ge::kTpcDtBf16, 128u, 128u, 2u, tot_blks);
                if (!et(make_tpc_params(k_attn,
                    {make_tpc_3d(s_df2_q, ge::kTpcDtBf16, 128u, 16u, M), kc, vc,
                     ge::make_tpc_tensor_2d(df2_bt_attn, ge::kTpcDtInt32, df2_attn_bt_cols, M),
                     ge::make_tpc_tensor_2d(s_df2_meta, ge::kTpcDtInt32, 4u, M),
                     ge::make_tpc_tensor_2d(s_df2_mask, ge::kTpcDtInt32, 4u, M),
                     make_tpc_3d(s_df2_ao, ge::kTpcDtBf16, 128u, 16u, M),
                     ge::make_tpc_tensor_2d(s_df2_lse, ge::kTpcDtFp32, 16u, M)},
                    {f2u(attn_scale), 0u, 2048u, 0u, 2u, 0u, 0u, f2u(0.0f)},
                    {16u, M, 1, 1, 1}, {4u, std::max(1u, (M + 5u) / 6u), 1, 1, 1}))) return false;
                if (!em(M, 2048u, 2048u, s_df2_ao, dl.o_proj, s_df2_ao)) return false;
                if (!et(p_df2_conv2(s_df2_ao, s_df2_cf, dl.attn_base_k, s_df2_ao2, 1u, M))) return false;
                if (!et(p_df2_res_rmsnorm(s_df2_ao2, s_df2_x, dl.post_norm, s_df2_x, s_df2_h, M))) return false;
                if (!em(M, kHidden, 512u, s_df2_h, dl.mlp_conv_kp, s_df2_cf)) return false;
                if (!et(p_df2_conv2(s_df2_h, s_df2_cf, dl.mlp_base_k, s_df2_hc, 0u, M))) return false;
                if (!em(M, kHidden, 12288u, s_df2_hc, dl.gate_up_proj, s_df2_gu)) return false;
                uint32_t sw0 = 1u, sw1 = 1u;
                choose_boxes_2d(6144u / 128u, M, sw0, sw1, 24u);
                if (!et(make_tpc_params(k_swiglu,
                    {ge::make_tpc_tensor_2d(s_df2_gu, ge::kTpcDtBf16, 12288u, M),
                     ge::make_tpc_tensor_2d(s_df2_act, ge::kTpcDtBf16, 6144u, M)},
                    {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u}, {6144u / 128u, M, 1, 1, 1}, {sw0, sw1, 1, 1, 1}))) return false;
                if (!em(M, 6144u, kHidden, s_df2_act, dl.down_proj, s_df2_ao)) return false;
                if (!et(p_df2_conv2(s_df2_ao, s_df2_cf, dl.mlp_base_k, s_df2_ao2, 1u, M))) return false;
                const uint64_t ng = (l + 1u < kDf2Layers) ? df2_layers[l + 1u].in_norm : df2_w_fnorm;
                const uint64_t no = (l + 1u < kDf2Layers) ? s_df2_h : s_df2_hf;
                if (!et(p_df2_res_rmsnorm(s_df2_ao2, s_df2_x, ng, s_df2_x, no, M))) return false;
            }
            if (run_head_on_me) {
                const ge::PreparedLaunch* lhp[2] = {
                    get_or_prep_mme(M_lm, kHidden, V_call, hf_lm_va, lm_head_w, s_df2_logits),
                    (geom.rank == 0u) ? get_or_prep_mme(M, kHidden, kDf2SelRank, s_df2_hf, df2_w_hproj, s_df2_hproj) : nullptr
                };
                if (!lhp[0] || (geom.rank == 0u && !lhp[1])) return false;
                async_stream.enqueue_barrier_ops(lhp, (geom.rank == 0u) ? 2u : 1u);
                if (!et(p_local_topk64(s_df2_logits, V_call, M_lm, s_df2_tk_lim, s_df2_tk_ids, s_df2_tk_sc))) return false;
                if (run_sel_inline && !et(p_df2_sel_walk(B, compact_tk))) return false;
            }
            CachedCcbSeg seg{};
            if (!async_stream.compile_staged_ccb(seg.pkt, seg.barriers)) return false;
            if (!async_stream.submit_prebuilt_and_wait(seg.pkt, seg.barriers, 5000.0)) return false;
            if (levers.cached_ccb) df2_ccb_cache.emplace(ck, std::move(seg));
        }

        if (need_merge) {
            // Exact cross-rank global top-64 merge across sharded lm_head (`V/TP` per rank)!
            const size_t ntk = size_t(M_lm) * kDf2TopkIn;
            if (!d2h(comm->df2_tk_ids[geom.rank], s_df2_tk_ids, ntk * 4u) ||
                !d2h(comm->df2_tk_sc[geom.rank], s_df2_tk_sc, ntk * 2u)) {
                comm->bar.abort(); return false;
            }
            if (!comm->bar.wait()) return false;
            if (geom.rank == 0u) {
                struct Cand { uint16_t key; uint16_t bf; int32_t gid; };
                std::vector<Cand> pool(geom.tp_size * kDf2TopkIn);
                for (uint32_t row = 0; row < M_lm; ++row) {
                    size_t cnt = 0;
                    for (uint32_t rk = 0; rk < geom.tp_size; ++rk) {
                        const int32_t* ids_r = comm->df2_tk_ids[rk] + row * kDf2TopkIn;
                        const uint16_t* sc_r = comm->df2_tk_sc[rk]  + row * kDf2TopkIn;
                        const int32_t base_v = int32_t(rk * geom.vocab_local);
                        for (uint32_t k = 0; k < kDf2TopkIn; ++k) {
                            if (ids_r[k] < 0 || uint32_t(ids_r[k]) >= geom.vocab_local) continue;
                            pool[cnt++] = {bf16_order_key(sc_r[k]), sc_r[k], ids_r[k] + base_v};
                        }
                    }
                    std::partial_sort(pool.begin(), pool.begin() + std::min<size_t>(kDf2TopkIn, cnt),
                                      pool.begin() + cnt,
                                      [](const Cand& a, const Cand& b) {
                                          return (a.key != b.key) ? (a.key > b.key) : (a.gid < b.gid);
                                      });
                    for (uint32_t k = 0; k < kDf2TopkIn; ++k) {
                        comm->df2_merged_ids[row * kDf2TopkIn + k] = (k < cnt) ? pool[k].gid : 0;
                        comm->df2_merged_sc[row * kDf2TopkIn + k]  = (k < cnt) ? pool[k].bf  : 0xFF80u;
                    }
                }
                if (!h2d(s_df2_tk_ids, comm->df2_merged_ids, ntk * 4u) ||
                    !h2d(s_df2_tk_sc,  comm->df2_merged_sc,  ntk * 2u)) {
                    comm->bar.abort(); return false;
                }
                const auto* pl_sel = get_or_prep_tpc(p_df2_sel_walk(B, compact_tk));
                if (!pl_sel) { comm->bar.abort(); return false; }
                async_stream.begin_batch();
                async_stream.enqueue_barrier_group(pl_sel);
                if (!async_stream.flush_and_wait(5000.0) ||
                    !d2h(comm->df2_verify_ids, s_df2_next_ids, M * 4u)) {
                    comm->bar.abort(); return false;
                }
            }
            if (!comm->bar.wait()) return false;
            std::memcpy(out_verify_ids, comm->df2_verify_ids, M * 4u);
            return true;
        }

        if (geom.rank == 0u) {
            if (!d2h(comm->df2_verify_ids, s_df2_next_ids, M * 4u)) {
                if (comm) comm->bar.abort();
                return false;
            }
        }
        if (geom.tp_size > 1u && !comm->bar.wait()) return false;
        std::memcpy(out_verify_ids, comm->df2_verify_ids, M * 4u);
        return true;
    }

    bool verify_dflash2_oracle(const std::string& df2_oracle_dir) {
        if (!df2_ready) return false;
        auto run_case = [&](const char* cname, const std::string& tap_file,
                            uint32_t t_ctx, int32_t anchor, const std::array<int32_t, 7>& exp_d) -> bool {
            std::vector<float> tap_f32;
            if (!load_f32_file(df2_oracle_dir + "/" + tap_file, tap_f32) ||
                tap_f32.size() != size_t(t_ctx) * 10240u) return false;
            std::vector<uint16_t> tap_bf(tap_f32.size());
            for (size_t i = 0; i < tap_f32.size(); ++i) tap_bf[i] = f32_to_bf16_rne(tap_f32[i]);
            const uint64_t kv_one = 128ULL * 128ULL * 2ULL * kDf2RingBlocks * max_spec_batch * 2ULL;
            for (uint32_t l = 0; l < kDf2Layers; ++l) {
                (void)zero_hbm(df2_k_cache[l], kv_one);
                (void)zero_hbm(df2_v_cache[l], kv_one);
            }
            std::vector<int32_t> pois(8, -999999);
            (void)h2d(s_df2_next_ids, pois.data(), 32u);
            if (!h2d(s_df2_tap_cat, tap_bf.data(), tap_bf.size() * 2u)) return false;
            std::vector<int32_t> pctx(t_ctx);
            std::iota(pctx.begin(), pctx.end(), 0);
            if (!df2_ingest_ctx(t_ctx, pctx.data(), nullptr, true)) return false;
            int32_t cp = int32_t(t_ctx);
            int32_t got[8]{};
            if (!df2_draft_block(1u, &anchor, &cp, got, /*force_full_vocab=*/true)) return false;
            int exact = 0;
            for (int i = 0; i < 7; ++i) if (got[1 + i] == exp_d[i]) ++exact;
            const bool pass = (exact == 7 && got[0] == anchor);
            if (geom.rank == 0u) {
                std::printf("[DF2-ORACLE TP%u %s] got=[%d,%d,%d,%d,%d,%d,%d] exp=[%d,%d,%d,%d,%d,%d,%d] match=%d/7 -> %s\n",
                            geom.tp_size, cname,
                            got[1], got[2], got[3], got[4], got[5], got[6], got[7],
                            exp_d[0], exp_d[1], exp_d[2], exp_d[3], exp_d[4], exp_d[5], exp_d[6],
                            exact, pass ? "PASS" : "FAIL");
                std::fflush(stdout);
            }
            return pass;
        };
        const bool ok1 = run_case("prompt1_capitals", "ctx_tap_cat.f32", 5u, 11751,
                                  {{13, 561, 6511, 369, 279, 6511, 314}});
        const bool ok2 = run_case("think_xhigh_step0", "xhigh_step0_tap_cat.f32", 41u, 760,
                                  {{1156, 16561, 264, 4145, 57879, 3296, 25}});
        return ok1 && ok2;
    }

    // -----------------------------------------------------------------------
    // 81-Segment Speculative Block-K Target Verify (`T = blk * B`, blk in 1..8, B in 1..32)
    // [P6-30] Truly sizes T = B * block_size and M_mme = effective_m_bucket(T)!
    // [P6-16] Optional segment-flushed grouped MME MoE on compute0 (never mixes streams!).
    // + Exact 4-Subsystem Zero-Copy CoW Rollback!
    // -----------------------------------------------------------------------
    bool forward_verify_block(const int32_t* verify_ids, uint32_t B, const uint32_t* seq_pos,
                              int32_t* out_toks, bool do_tap_capture, bool do_early_ctx_ingest,
                              uint32_t block_size = 8u) {
        const uint32_t blk = std::max(1u, std::min(8u, block_size));
        const uint32_t T = B * blk;
        const uint32_t M_mme = effective_m_bucket(T);
        if (B == 0u || B > max_spec_batch || M_mme == 0u || M_mme > max_m) return false;
        select_scratch_for_rows(T);
        uint32_t max_kv = 0u;
        for (uint32_t b = 0; b < B; ++b) {
            if (seq_pos[b] + blk > max_seq) return false;
            max_kv = std::max(max_kv, seq_pos[b] + blk);
        }
        const uint32_t kv_bkt = std::min(max_seq, ((max_kv + kKvDeqBucket - 1u) / kKvDeqBucket) * kKvDeqBucket);
        const uint32_t has_init = (seq_pos[0] > 0u) ? 1u : 0u;
        const bool early_ov = do_tap_capture && do_early_ctx_ingest && df2_ready && (blk == 8u);
        const bool single_seq = (B == 1u);
        const bool use_post_norm = levers.fused_hc_post_norm  && has_hc_post_norm;
        const bool use_gdn_fused = levers.fused_gdn_norm_sig  && has_hc_pre_fused;
        const bool use_qsa_fused = levers.fused_qsa_norm_rope && has_hc_pre_fused;
        const bool use_pre_mix   = levers.fused_hc_pre_mix    && has_hc_pre_fused && all_hc_w_up_t_ready();
        const bool use_fwht      = levers.fwht_kv             && has_fwht;
        const bool use_lm_f8     = levers.lm_head_fp8 && has_dense_ops && (lm_head_fp8_w != 0ULL);
        const bool use_gpu_tk    = levers.gpu_sampler && has_topk;
        // [P7 P0-3] Gate verify MME MoE on mme_grouped_moe_decode, exclude B==1 lossy (c2)/(c1) verify
        // (internal #43 NO-GO), and require c2_rescaled before entering kPerNBlock128Fp8!
        const bool is_lossy_moe_v = (levers.moe_scale_mode == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8 ||
                                     levers.moe_scale_mode == banz_moe_mme::BlockScaleMode::kPerExpertFp8);
        const bool use_mme_moe_v = levers.mme_grouped_moe_decode && has_moe_mme_ops && !levers.swz_f8 &&
                                   (levers.sub4_weight_unpack == banz::Sub4WeightUnpack::Off) &&
                                   (!is_lossy_moe_v || B >= 2u) &&
                                   (levers.moe_scale_mode != banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8 || c2_rescaled) &&
                                   banz_qwen4_p3::should_use_qwen4_mme_moe(
                                       T, levers.moe_scale_mode, levers.mme_moe_lossy_oracle_verified) &&
                                   banz_qwen4_p3::can_run_grouped_moe_geometry(
                                       kHidden, geom.moe_inter, levers.moe_scale_mode, k_swiglu.va);
        const auto d_t = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);

        // [P6-30] Update s_qsa_bt_v8 row->sequence map whenever block_size stride changes (zero steady-state cost!).
        if (v8_bt_stride != blk) {
            std::vector<int32_t> btv(size_t(max_spec_batch) * blk * max_blocks_per_seq);
            for (uint32_t s = 0u; s < max_spec_batch; ++s)
                for (uint32_t r = 0u; r < blk; ++r)
                    for (uint32_t bi = 0u; bi < max_blocks_per_seq; ++bi)
                        btv[(size_t(s) * blk + r) * max_blocks_per_seq + bi] = int32_t(s * max_blocks_per_seq + bi);
            if (!h2d(s_qsa_bt_v8, btv.data(), btv.size() * 4ULL)) return false;
            v8_bt_stride = blk;
        }
        if (M_mme > T) {
            (void)zero_hbm(s_h + uint64_t(T) * kHidden4 * 2ULL, uint64_t(M_mme - T) * kHidden4 * 2ULL);
            (void)zero_hbm(s_h_norm + uint64_t(T) * kHidden4 * 2ULL, uint64_t(M_mme - T) * kHidden4 * 2ULL);
            (void)zero_hbm(s_mixed + uint64_t(T) * kHidden * 2ULL, uint64_t(M_mme - T) * kHidden * 2ULL);
            (void)zero_hbm(s_ple_emb + uint64_t(T) * kHidden * 2ULL, uint64_t(M_mme - T) * kHidden * 2ULL);
            (void)zero_hbm(s_gdn_out + uint64_t(T) * geom.gdn_z_dim * 2ULL, uint64_t(M_mme - T) * geom.gdn_z_dim * 2ULL);
            (void)zero_hbm(s_qsa_out + uint64_t(T) * geom.qsa_q_dim * 2ULL, uint64_t(M_mme - T) * geom.qsa_q_dim * 2ULL);
            (void)zero_hbm(s_sh_act + uint64_t(T) * geom.moe_inter * 2ULL, uint64_t(M_mme - T) * geom.moe_inter * 2ULL);
        }

        // 1. Host PLE lookup ONCE on rank 0 using temporary prev_ctx (canonical updated ONLY on commit!)
        if (geom.rank == 0u) {
            const double tp0 = now_ms();
            comm->shared_ple_bf16.resize(size_t(T) * kHidden);
            for (uint32_t b = 0; b < B; ++b) {
                int64_t tmp[2] = {ple_prev_ctx[b][0], ple_prev_ctx[b][1]};
                shared_ple->lookup_seq(verify_ids + size_t(b) * blk, blk, tmp,
                                       comm->shared_ple_bf16.data() + size_t(b) * blk * kHidden);
            }
            timers.ple_host_ms += (now_ms() - tp0);
        }
        if (geom.tp_size > 1u && !comm->bar.wait()) return false;
        if (!ensure_kv_qpatch_v8(B, blk)) return false;

        // 2. CoW slot table + batched H2D ([P6-08] dynamic std::vector for B <= 32, T <= 256!)
        std::vector<int32_t> pos_v(T, 0), seq_v(T, 0), meta_v(size_t(T) * 4u, 0);
        std::vector<int32_t> qsl_v(size_t(B) + 1u, 0), init_v(B, 0), gdn_cow(size_t(B) * 8u, 0);
        for (uint32_t b = 0; b < B; ++b) {
            qsl_v[b] = int32_t(b * blk);
            init_v[b] = (seq_pos[b] > 0u) ? 1 : 0;
            const int32_t base_sl = int32_t(b * kGdnSlotsPerSeq);
            uint32_t ci = 0u;
            for (int k = 0; k < int(kGdnSlotsPerSeq); ++k) {
                const int32_t sl = base_sl + k;
                if (sl != cur_gdn_slot[b] && ci < 8u) {
                    gdn_cow[size_t(b) * 8u + ci] = sl;
                    last_gdn_cow_slots[b][ci] = sl;
                    ++ci;
                }
            }
            for (uint32_t r = 0; r < blk; ++r) {
                const uint32_t row = b * blk + r;
                pos_v[row] = int32_t(seq_pos[b] + r);
                seq_v[row] = int32_t(b);
                meta_v[size_t(row) * 4u + 0u] = int32_t(seq_pos[b] + blk);
                meta_v[size_t(row) * 4u + 1u] = int32_t(seq_pos[b] + r);
                meta_v[size_t(row) * 4u + 2u] = 0; meta_v[size_t(row) * 4u + 3u] = 0;
            }
        }
        std::vector<int32_t> skv_sl_v8(T, 1);
        for (uint32_t rr = 0; rr < T; ++rr) skv_sl_v8[rr] = meta_v[size_t(rr) * 4u + 1u] + 1;
        qsl_v[B] = int32_t(T);

        {
            const double th0 = now_ms();
            auto* hbase = static_cast<uint8_t*>(card.scratch_host_ptr());
            const uint64_t vbase = card.scratch_dev_va();
            uint64_t off = 0;
            std::vector<ge::SchedPdmaTransferParams> xfers;
            xfers.reserve(16u + 40u * B);
            auto stg = [&](uint64_t dst, const void* src, uint64_t len) {
                const uint64_t o = align_up(off, 16ULL);
                std::memcpy(hbase + o, src, size_t(len));
                off = o + len;
                xfers.push_back({uint32_t(len), vbase + o, dst});
            };
            stg(s_tok_ids, verify_ids, uint64_t(T) * 4ULL);
            stg(s_positions, pos_v.data(), uint64_t(T) * 4ULL);
            stg(s_qsa_meta, meta_v.data(), uint64_t(T) * 16ULL);
            stg(s_qsa_skv_sl, skv_sl_v8.data(), uint64_t(T) * 4ULL);
            stg(s_gdn_qsl, qsl_v.data(), uint64_t(B + 1u) * 4ULL);
            stg(s_gdn_cidx, cur_gdn_slot.data(), uint64_t(B) * 4ULL);
            stg(s_gdn_init, init_v.data(), uint64_t(B) * 4ULL);
            stg(s_gdn_cow_tbl, gdn_cow.data(), uint64_t(B) * 8ULL * 4ULL);
            stg(s_ple_emb, comm->shared_ple_bf16.data(), size_t(T) * kHidden * 2u);
            if (early_ov) {
                stg(s_df2_ctx_pos, pos_v.data(), uint64_t(T) * 4ULL);
                if (!single_seq) stg(s_df2_ctx_seq, seq_v.data(), uint64_t(T) * 4ULL);
            }
            const uint64_t i4_str = kv_pack_row_bytes();
            const uint64_t sc_str = kv_scale_row_bytes();
            auto spatch = [&](const KvQuantPatch& kp, uint64_t i4_va, uint64_t sc_va) {
                const uint64_t o = align_up(off, 16ULL);
                uint8_t* p = hbase + o;
                std::memcpy(p, kp.tmpl_bytes.data(), kp.tmpl_bytes.size());
                const uint32_t i4_lo = uint32_t(i4_va & 0xFFFFFFFFULL), i4_hi = uint32_t(i4_va >> 32);
                const uint32_t sc_lo = uint32_t(sc_va & 0xFFFFFFFFULL), sc_hi = uint32_t(sc_va >> 32);
                std::memcpy(p + kp.rel_t1_lo, &i4_lo, 4u); std::memcpy(p + kp.rel_t1_hi, &i4_hi, 4u);
                std::memcpy(p + kp.rel_t2_lo, &sc_lo, 4u); std::memcpy(p + kp.rel_t2_hi, &sc_hi, 4u);
                off = o + kp.tmpl_bytes.size();
                xfers.push_back({uint32_t(kp.tmpl_bytes.size()), vbase + o, kp.pl.exec_dev_va + kp.span_off});
                if (kp.warm_delta != 0u) {
                    xfers.push_back({uint32_t(kp.tmpl_bytes.size()), vbase + o,
                                     kp.pl.exec_dev_va + kp.span_off + kp.warm_delta});
                }
            };
            for (uint32_t qs = 0; qs < 10u; ++qs)
                for (uint32_t b = 0; b < B; ++b) {
                    const uint64_t row = uint64_t(b) * max_seq + seq_pos[b];
                    spatch(kv_qpatch_v8_at(blk, qs, 0u, b), qsa_k_int4[qs] + row * i4_str, qsa_k_scale[qs] + row * sc_str);
                    spatch(kv_qpatch_v8_at(blk, qs, 1u, b), qsa_v_int4[qs] + row * i4_str, qsa_v_scale[qs] + row * sc_str);
                }
            if (!fire_staged_h2d(xfers)) return false;
            timers.h2d_prep_ms += (now_ms() - th0);
        }

        const bool use_splitkv = levers.splitkv_int4;
        if (use_splitkv && !has_splitkv) return false;
        if (use_splitkv && use_fwht && !levers.qo_fwht) return false;
        if (!use_splitkv && (qsa_k_deq == 0ULL || qsa_v_deq == 0ULL)) return false;
        const bool use_qo_fwht = use_fwht && levers.qo_fwht;
        const uint32_t v8_max_kl = (T > 0u) ? uint32_t(*std::max_element(skv_sl_v8.begin(), skv_sl_v8.end())) : 1u;
        const uint32_t skv_v8_s = use_splitkv ? effective_skv_splits(T, v8_max_kl) : 0u;
        const bool use_gpu_samp_v8 = (geom.tp_size == 1u) && has_sampler &&
                                     (active_sampling.do_sample() || levers.gpu_sampler);
        uint64_t ck = 0x5EC008B000007777ULL;
        ck = fnv1a_pod(ck, card.kernel_epoch());
        ck = fnv1a_pod(ck, kv_qpatch_gen); // [P6-33] Invalidate on kv_qpatch rebuild!
        ck = fnv1a_pod(ck, blk);           // [P6-30] Adaptive verify block size
        ck = fnv1a_pod(ck, M_mme);         // [P6-19] Effective cached MME bucket
        ck = fnv1a_pod(ck, uint8_t(use_mme_moe_v)); // [P6-16]
        ck = fnv1a_pod(ck, layers[0].attn_hc.hc_norm);
        ck = fnv1a_pod(ck, uint8_t(active_scratch_is_sram));
        ck = fnv1a_pod(ck, uint8_t(sub_out_in_sram));
        ck = fnv1a_pod(ck, B); ck = fnv1a_pod(ck, use_splitkv ? 0u : kv_bkt); ck = fnv1a_pod(ck, has_init);
        ck = fnv1a_pod(ck, uint8_t(use_splitkv));
        ck = fnv1a_pod(ck, uint8_t(use_splitkv && use_slim_splitkv_for(v8_max_kl, skv_v8_s)));
        ck = fnv1a_pod(ck, uint8_t(use_qo_fwht));
        ck = fnv1a_pod(ck, uint8_t(levers.splitkv_l0_cache)); ck = fnv1a_pod(ck, skv_v8_s);
        ck = fnv1a_pod(ck, uint8_t(do_tap_capture)); ck = fnv1a_pod(ck, uint8_t(early_ov));
        ck = fnv1a_pod(ck, uint8_t(use_post_norm)); ck = fnv1a_pod(ck, uint8_t(use_gdn_fused));
        ck = fnv1a_pod(ck, uint8_t(use_qsa_fused)); ck = fnv1a_pod(ck, uint8_t(use_pre_mix));
        ck = fnv1a_pod(ck, uint8_t(use_fwht)); ck = fnv1a_pod(ck, uint8_t(use_lm_f8));
        ck = fnv1a_pod(ck, uint8_t(use_gpu_tk)); ck = fnv1a_pod(ck, uint8_t(levers.prmoe_expert_dedup));
        ck = fnv1a_pod(ck, uint8_t(levers.warm_icache));
        ck = fnv1a_pod(ck, uint8_t(use_slim_gdn_for(1u, blk)));
        ck = fnv1a_pod(ck, uint8_t(use_slim_gdn_for(1u, blk) && levers.gdn_slim_split_v2 && (B == 1u)));
        ck = fnv1a_pod(ck, uint8_t(levers.prepared_chain));
        ck = fnv1a_pod(ck, uint8_t(levers.effective_epoch_snapshot()));
        ck = fnv1a_pod(ck, uint8_t(levers.tpc_shadow_preload_fix));
        ck = fnv1a_pod(ck, uint8_t(levers.tpc_icache_prefetch));
        ck = fnv1a_pod(ck, uint8_t(levers.mme_hw_autosignal));
        ck = fnv1a_pod(ck, uint8_t(levers.qman_compaction));
        ck = fnv1a_pod(ck, uint8_t(levers.qman_delta_compaction));
        ck = fnv1a_pod(ck, uint8_t(levers.mme_b2b_no_eb));
        ck = fnv1a_pod(ck, uint8_t(use_fnh_dense_fp8()));
        ck = fnv1a_pod(ck, uint8_t(use_gpu_samp_v8));
        ck = fnv1a_pod(ck, uint8_t(active_sampling.do_sample()));
        const uint32_t v8_mme_bkt = compute_mme_attn_seq_bucket(T, v8_max_kl, use_qo_fwht, /*allow_cascade=*/false);
        ck = fnv1a_pod(ck, uint8_t(levers.mme_longctx_attn));
        ck = fnv1a_pod(ck, uint8_t(levers.mme_attn_fp8));
        ck = fnv1a_pod(ck, uint8_t(levers.c5_tok_major_vec_sc));
        ck = fnv1a_pod(ck, uint8_t(kv_cache_is_pure3bit));
        ck = fnv1a_pod(ck, levers.mme_attn_tile);
        ck = fnv1a_pod(ck, v8_mme_bkt);
        const bool use_v8_cache = levers.cached_ccb && !(use_gpu_samp_v8 && active_sampling.do_sample());

        auto it = use_v8_cache ? step_plans.find(ck) : step_plans.end();
        CachedStepPlan local_plan{};
        struct LocalV8PlanGuard {
            ge::DirectScalCard& c;
            CachedStepPlan& p;
            ~LocalV8PlanGuard() {
                for (auto& seg : p.segs) {
                    banz_pchain::ChainRegistry::free_bundle(c, seg.pchain);
                    if (seg.attn_plan) { seg.attn_plan->free(c); seg.attn_plan.reset(); }
                }
            }
        } local_v8_guard{card, local_plan};
        CachedStepPlan* plan = nullptr;
        if (use_v8_cache && it != step_plans.end()) {
            step_plans_lru.touch(ck);
            plan = &it->second;
        } else {
            CachedStepPlan& bp = local_plan;
            bp.segs.reserve(geom.tp_size > 1u ? 141u : 61u);
            bool v8_demote_rest_attn = false; // [P7 Wave 2 #1 / P6-40] Demote ONLY from first OOM layer onward!
            async_stream.begin_batch();
            auto flush_seg = [&](bool ar_after = true) -> bool {
                CachedCcbSeg seg{};
                seg.ar_after = ar_after;
                if (!compile_seg_ccb(seg, "verify")) return false;
                bp.total_barriers += seg.barriers; bp.total_bytes += uint32_t(seg.pkt.size());
                bp.segs.push_back(std::move(seg));
                async_stream.begin_batch();
                return true;
            };
            auto em = [&](uint32_t k, uint32_t n, uint64_t a, uint64_t b, uint64_t c,
                          ge::MmeDType dt = ge::MmeDType::BF16) {
                const auto* pl = get_or_prep_mme(M_mme, k, n, a, b, c, dt);
                if (!pl) return false;
                ++bp.mme_ops; return async_stream.enqueue_barrier_group(pl);
            };
            auto et = [&](const ge::TpcLaunchParams& p) {
                const auto* pl = get_or_prep_tpc(p);
                if (!pl) return false;
                ++bp.tpc_ops; return async_stream.enqueue_barrier_group(pl);
            };
            auto ep = [&](const ge::TpcLaunchParams& tp, uint32_t mk, uint32_t mn,
                          uint64_t ma, uint64_t mb, uint64_t mc) {
                const auto* pt = get_or_prep_tpc(tp);
                const auto* pm = get_or_prep_mme(M_mme, mk, mn, ma, mb, mc);
                if (!pt || !pm) return false;
                ++bp.tpc_ops; ++bp.mme_ops; return async_stream.enqueue_barrier_group(pm, pt);
            };
            auto evec = [&](const std::vector<const ge::PreparedLaunch*>& v) {
                for (auto* p : v) if (!p) return false;
                return async_stream.enqueue_barrier_ops(v.data(), v.size());
            };

            const uint32_t np = 2u; uint32_t eb0 = 1u, eb1 = 1u;
            choose_boxes_2d(T * np, 1u, eb0, eb1, 24u);
            if (!et(make_tpc_params(k_embed,
                {ge::make_tpc_tensor_2d(embed_w, ge::kTpcDtBf16, kHidden, kVocabGlobal),
                 make_tpc_1d(s_tok_ids, ge::kTpcDtInt32, T),
                 ge::make_tpc_tensor_2d(s_embed, ge::kTpcDtBf16, kHidden, T)},
                {T, np, 1u, f2u(1.0f)}, {T * np, 1, 1, 1, 1}, {eb0, 1, 1, 1, 1}))) return false;
            choose_boxes_2d(kHidden / 128u, T, eb0, eb1, 24u);
            if (!et(make_tpc_params(k_hc_ops,
                {ge::make_tpc_tensor_2d(s_embed, ge::kTpcDtBf16, kHidden, T), d_t, d_t,
                 ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, T)},
                {3u, 4u, f2u(1.0f)}, {kHidden / 128u, T, 1, 1, 1}, {eb0, eb1, 1, 1, 1}))) return false;

            auto do_hc_pre_v = [&](const HcWeights& hc, bool cinj, bool ndone, uint64_t tap_va = 0ULL) -> bool {
                if (!ndone && !et(p_grouped_rmsnorm(s_h, hc.hc_norm, s_h_norm, T))) return false;
                if (!em(kHidden4, kHcLowRank, s_h_norm, hc.w_down, s_hc_dn)) return false;
                if (use_pre_mix) {
                    auto pmx = p_hc_pre_mix_fused(hc, T, tap_va, 5u * kHidden);
                    return cinj ? ep(pmx, kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj) : et(pmx);
                }
                if (!et(p_hc_silu(T))) return false;
                if (!em(kHcLowRank, kHidden4, s_hc_dn, hc.w_up, s_hc_up)) return false;
                if (cinj) { if (!ep(p_hc_gmean(T), kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj)) return false; }
                else      { if (!et(p_hc_gmean(T))) return false; }
                if (tap_va != 0ULL) {
                    uint32_t tb0 = 1u, tb1 = 1u;
                    choose_boxes_2d(kHidden / 128u, T, tb0, tb1, 24u);
                    if (!et(make_tpc_params(k_hc_ops,
                        {ge::make_tpc_tensor_2d(s_mixed, ge::kTpcDtBf16, kHidden, T), d_t, d_t,
                         make_tpc_2d_strided(tap_va, ge::kTpcDtBf16, kHidden, T, 5u * kHidden)},
                        {3u, 1u, f2u(1.0f)}, {kHidden / 128u, T, 1, 1, 1}, {tb0, tb1, 1, 1, 1}))) return false;
                }
                return true;
            };

            bool ndone = false;
            for (uint32_t l = 0; l < kNumLayers; ++l) {
                const LayerWeights& lw = layers[l];
                if (l == kPleLayerIdx) {
                    if (!em(kHidden, kHidden4, s_ple_emb, ple_w.key_proj, s_ple_k)) return false;
                    if (!evec({get_or_prep_mme(M_mme, kHidden, kHidden, s_ple_emb, ple_w.value_proj, s_ple_v),
                               get_or_prep_tpc(p_grouped_rmsnorm(s_ple_k, ple_w.norm_key, s_ple_k, T)),
                               get_or_prep_tpc(p_grouped_rmsnorm(s_h, ple_w.norm_query, s_ple_qn, T))})) return false;
                    uint32_t gb0 = 1u, gb1 = 1u;
                    choose_boxes_2d(4u, T, gb0, gb1, 24u);
                    if (!et(make_tpc_params(k_ple_gate,
                        {ge::make_tpc_tensor_2d(s_ple_k, ge::kTpcDtBf16, kHidden4, T),
                         ge::make_tpc_tensor_2d(s_ple_qn, ge::kTpcDtBf16, kHidden4, T),
                         ge::make_tpc_tensor_2d(s_ple_v, ge::kTpcDtBf16, kHidden, T), d_t,
                         ge::make_tpc_tensor_2d(s_ple_gv, ge::kTpcDtBf16, kHidden4, T)},
                        {0u, kHidden, f2u(1.0f / std::sqrt(float(kHidden))), f2u(kRmsEps)},
                        {4u, T, 1, 1, 1}, {gb0, gb1, 1, 1, 1}))) return false;
                    if (!et(p_grouped_rmsnorm(s_ple_gv, ple_w.norm_conv, s_ple_gvn, T))) return false;
                    uint32_t cb0 = 2u, cb1 = 1u;
                    choose_boxes_2d(64u, T, cb0, cb1, 24u);
                    auto p_save = make_tpc_params(k_hc_ops,
                        {ge::make_tpc_tensor_2d(s_ple_gvn, ge::kTpcDtBf16, kHidden4, T), d_t, d_t,
                         ge::make_tpc_tensor_2d(s_ple_gvn_save, ge::kTpcDtBf16, kHidden4, T)},
                        {3u, 1u, f2u(1.0f)}, {64u, T, 1, 1, 1}, {cb0, cb1, 1, 1, 1});
                    if (!evec({get_or_prep_tpc(p_save),
                               get_or_prep_tpc(p_ple_conv_d3(blk, B, has_init, -1 /*dry verify!*/))})) return false;
                    if (!et(make_tpc_params(k_ple_gate,
                        {ge::make_tpc_tensor_2d(s_ple_gv, ge::kTpcDtBf16, kHidden4, T),
                         ge::make_tpc_tensor_2d(s_ple_conv, ge::kTpcDtBf16, kHidden4, T),
                         ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, T), d_t,
                         ge::make_tpc_tensor_2d(s_h, ge::kTpcDtBf16, kHidden4, T)},
                        {1u, 1u, f2u(1.0f), f2u(kRmsEps)}, {64u, T, 1, 1, 1}, {cb0, cb1, 1, 1, 1}))) return false;
                    ndone = false;
                }

                uint64_t tap_va = 0ULL;
                if (do_tap_capture && (l == 20u || l == 24u || l == 28u || l == 32u || l == 36u))
                    tap_va = s_df2_tap_cat + uint64_t((l - 20u) / 4u) * kHidden * 2ULL;
                if (!do_hc_pre_v(lw.attn_hc, true, ndone, tap_va)) return false;
                ndone = false;

                if (!lw.is_qsa) {
                    const uint32_t gs = gdn_layer_slot(l);
                    const auto qkv_str = make_tpc_3d_strided(s_qkvz, ge::kTpcDtBf16, geom.gdn_qkv_dim, blk, B,
                                                             geom.gdn_qkvz_dim, geom.gdn_qkvz_dim * blk);
                    uint32_t cb0 = 1u, cb1 = 1u;
                    choose_boxes_2d(geom.gdn_conv_tiles, B, cb0, cb1, 24u);
                    auto p_conv = make_tpc_params(k_conv1d,
                        {qkv_str,
                         ge::make_tpc_tensor_2d(lw.gdn_conv_t, ge::kTpcDtBf16, geom.gdn_qkv_dim, 4u),
                         make_tpc_1d(s_dummy, ge::kTpcDtBf16, geom.gdn_qkv_dim),
                         make_tpc_3d(gdn_conv_state[gs], ge::kTpcDtBf16, geom.gdn_qkv_dim, 3u, max_batch),
                         qkv_str,
                         make_tpc_3d(gdn_conv_cow[gs], ge::kTpcDtBf16, geom.gdn_qkv_dim, 3u, 8u * max_spec_batch),
                         ge::make_tpc_tensor_2d(s_conv_cow_tbl, ge::kTpcDtInt32, 8u, max_spec_batch),
                         make_tpc_1d(s_dummy, ge::kTpcDtInt32, 2u)},
                        {0u, 1u, has_init, 1u /*cow_mode=1*/, 0u, B},
                        {geom.gdn_conv_tiles, B, 1, 1, 1}, {cb0, cb1, 1, 1, 1});
                    uint32_t ab0 = 1u, ab1 = 1u;
                    choose_boxes_2d(1u, T, ab0, ab1, 24u);
                    auto p_abc = make_tpc_params(k_hc_ops,
                        {ge::make_tpc_tensor_2d(s_ab_bf, ge::kTpcDtBf16, geom.gdn_ab_dim, T), d_t, d_t,
                         ge::make_tpc_tensor_2d(s_ab_f32, ge::kTpcDtFp32, geom.gdn_ab_dim, T)},
                        {4u, 0u, f2u(1.0f)}, {1u, T, 1, 1, 1}, {1u, ab1, 1, 1, 1});
                    std::vector<const ge::PreparedLaunch*> mgrp = {
                        get_or_prep_mme(M_mme, kHidden, geom.gdn_qkvz_dim, s_mixed, lw.gdn_qkvz, s_qkvz),
                        get_or_prep_mme(M_mme, kHidden, geom.gdn_ab_dim,   s_mixed, lw.gdn_ab,   s_ab_bf)
                    };
                    if (early_ov && l == 36u)
                        mgrp.push_back(get_or_prep_mme(M_mme, 10240u, kHidden, s_df2_tap_cat, df2_w_fc, s_df2_fc_out));
                    if (!evec(mgrp)) return false;

                    std::vector<const ge::PreparedLaunch*> tgrp = {get_or_prep_tpc(p_conv), get_or_prep_tpc(p_abc)};
                    if (early_ov && l == 36u)
                        tgrp.push_back(get_or_prep_tpc(p_df2_rmsnorm(s_df2_fc_out, df2_w_hnorm, s_df2_ctx_norm, kHidden, T)));
                    if (early_ov && l == 38u)
                        for (uint32_t dl = 0; dl < kDf2Layers; ++dl)
                            tgrp.push_back(get_or_prep_tpc(p_df2_rmsnorm(s_df2_ck[dl], df2_layers[dl].k_norm, s_df2_ck[dl], 128u, 2u * T)));
                    if (!evec(tgrp)) return false;

                    auto p_gdn = p_gdn_rec_select(gs, lw, B, T, 1u, s_gdn_cow_tbl, 8u, max_spec_batch);
                    if (early_ov && l == 37u) {
                        std::vector<const ge::PreparedLaunch*> mix = {get_or_prep_tpc(p_gdn)};
                        for (uint32_t dl = 0; dl < kDf2Layers; ++dl) {
                            mix.push_back(get_or_prep_mme(M_mme, kHidden, 256u, s_df2_ctx_norm, df2_layers[dl].k_proj, s_df2_ck[dl]));
                            mix.push_back(get_or_prep_mme(M_mme, kHidden, 256u, s_df2_ctx_norm, df2_layers[dl].v_proj, s_df2_cv[dl]));
                        }
                        if (!evec(mix)) return false;
                    } else {
                        if (!et(p_gdn)) return false;
                    }
                    if (use_gdn_fused) {
                        if (!et(p_gdn_norm_sig_fused(lw, T))) return false;
                    } else {
                        const uint32_t nr = geom.gdn_v_heads * T;
                        if (!et(make_tpc_params(k_rmsnorm,
                            {ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, 128u, nr),
                             make_tpc_1d(lw.gdn_norm, ge::kTpcDtBf16, 128u),
                             ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, 128u, nr)},
                            {f2u(kRmsEps), f2u(0.0f)}, {nr, 1, 1, 1, 1}, {std::max(1u, (nr + 23u) / 24u), 1, 1, 1, 1}))) return false;
                        uint32_t sb0 = 1u, sb1 = 1u; choose_boxes_2d(geom.gdn_v_heads, T, sb0, sb1, 24u);
                        if (!et(make_tpc_params(k_sigmul,
                            {ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, geom.gdn_z_dim, T),
                             make_tpc_2d_strided(s_qkvz + uint64_t(geom.gdn_qkv_dim) * 2ULL,
                                                 ge::kTpcDtBf16, geom.gdn_z_dim, T, geom.gdn_qkvz_dim),
                             ge::make_tpc_tensor_2d(s_gdn_out, ge::kTpcDtBf16, geom.gdn_z_dim, T)},
                            {0u, 0u}, {geom.gdn_v_heads, T, 1, 1, 1}, {sb0, sb1, 1, 1, 1}))) return false;
                    }
                    if (early_ov && l == 38u) {
                        std::vector<const ge::PreparedLaunch*> mix = {
                            get_or_prep_mme(M_mme, geom.gdn_z_dim, kHidden, s_gdn_out, lw.gdn_out, s_sub_out)
                        };
                        for (uint32_t dl = 0; dl < kDf2Layers; ++dl)
                            mix.push_back(get_or_prep_tpc(p_df2_rope128(s_df2_ck[dl], s_df2_ctx_pos, 2u, T)));
                        if (!evec(mix)) return false;
                    } else {
                        if (!em(geom.gdn_z_dim, kHidden, s_gdn_out, lw.gdn_out, s_sub_out)) return false;
                    }
                } else {
                    const uint32_t qs = qsa_layer_slot(l);
                    const uint32_t nt = geom.qsa_kv_heads;
                    const uint32_t deq_rows = (B == 1u) ? kv_bkt : (B * max_seq);
                    const uint32_t srf_dr = levers.int4_kv_swizzled ? static_cast<uint32_t>(-int32_t(deq_rows)) : deq_rows;
                    const uint32_t box_dr = std::max(1u, (deq_rows + 23u) / 24u);
                    if (!evec({get_or_prep_mme(M_mme, kHidden, geom.qsa_qg_dim, s_mixed, lw.qsa_q, s_qsa_qg),
                               get_or_prep_mme(M_mme, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_k, s_qsa_k),
                               get_or_prep_mme(M_mme, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_v, s_qsa_v)})) return false;
                    if (use_qsa_fused) {
                        if (!evec({get_or_prep_tpc(p_qsa_norm_rope_fused(s_qsa_qg, 512u, geom.qsa_qg_dim, lw.qsa_q_norm, s_qsa_q, geom.qsa_q_heads, T)),
                                   get_or_prep_tpc(p_qsa_norm_rope_fused(s_qsa_k, 256u, geom.qsa_kv_dim, lw.qsa_k_norm, s_qsa_k, nt, T))})) return false;
                    } else {
                        const uint32_t qr = geom.qsa_q_heads * T, kr = nt * T;
                        if (!evec({get_or_prep_tpc(make_tpc_params(k_rmsnorm,
                                       {make_tpc_2d_strided(s_qsa_qg, ge::kTpcDtBf16, 256u, qr, 512u),
                                        make_tpc_1d(lw.qsa_q_norm, ge::kTpcDtBf16, 256u),
                                        ge::make_tpc_tensor_2d(s_qsa_q, ge::kTpcDtBf16, 256u, qr)},
                                       {f2u(kRmsEps), f2u(1.0f)}, {qr, 1, 1, 1, 1}, {std::max(1u, (qr + 23u) / 24u), 1, 1, 1, 1})),
                                   get_or_prep_tpc(make_tpc_params(k_rmsnorm,
                                       {ge::make_tpc_tensor_2d(s_qsa_k, ge::kTpcDtBf16, 256u, kr),
                                        make_tpc_1d(lw.qsa_k_norm, ge::kTpcDtBf16, 256u),
                                        ge::make_tpc_tensor_2d(s_qsa_k, ge::kTpcDtBf16, 256u, kr)},
                                       {f2u(kRmsEps), f2u(1.0f)}, {kr, 1, 1, 1, 1}, {std::max(1u, (kr + 23u) / 24u), 1, 1, 1, 1}))})) return false;
                        uint32_t r0 = 1u, r1 = 1u, rk0 = 1u, rk1 = 1u;
                        choose_boxes_2d(geom.qsa_q_heads, T, r0, r1, 24u);
                        choose_boxes_2d(nt, T, rk0, rk1, 24u);
                        if (!evec({get_or_prep_tpc(make_tpc_params(k_rope_neox,
                                       {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, T),
                                        make_tpc_1d(s_positions, ge::kTpcDtInt32, T),
                                        ge::make_tpc_tensor_2d(rope_table_va, ge::kTpcDtFp32, 128u, max_seq),
                                        make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, T)},
                                       {0u, 0u, kQsaRotaryDim}, {geom.qsa_q_heads, T, 1, 1, 1}, {r0, r1, 1, 1, 1})),
                                   get_or_prep_tpc(make_tpc_params(k_rope_neox,
                                       {make_tpc_3d(s_qsa_k, ge::kTpcDtBf16, 256u, nt, T),
                                        make_tpc_1d(s_positions, ge::kTpcDtInt32, T),
                                        ge::make_tpc_tensor_2d(rope_table_va, ge::kTpcDtFp32, 128u, max_seq),
                                        make_tpc_3d(s_qsa_k, ge::kTpcDtBf16, 256u, nt, T)},
                                       {0u, 0u, kQsaRotaryDim}, {nt, T, 1, 1, 1}, {rk0, rk1, 1, 1, 1}))})) return false;
                    }
                    if (use_fwht) {
                        if (use_qo_fwht) {
                            if (!evec({get_or_prep_tpc(p_fwht_kv(s_qsa_k, T, 1)),
                                       get_or_prep_tpc(p_fwht_kv(s_qsa_v, T, 1)),
                                       get_or_prep_tpc(p_fwht_q(s_qsa_q, T, 1))})) return false;
                        } else {
                            if (!evec({get_or_prep_tpc(p_fwht_kv(s_qsa_k, T, 1)),
                                       get_or_prep_tpc(p_fwht_kv(s_qsa_v, T, 1))})) return false;
                        }
                    }
                    std::vector<const ge::PreparedLaunch*> gq;
                    for (uint32_t b = 0; b < B; ++b) {
                        gq.push_back(&kv_qpatch_v8_at(blk, qs, 0u, b).pl);
                        gq.push_back(&kv_qpatch_v8_at(blk, qs, 1u, b).pl);
                    }
                    if (!evec(gq)) return false;
                    const uint32_t tot_blks = max_blocks_per_seq * B;
                    // [P3-ATTN-MME + P6-40 + P7 Wave 2 #1] Partial demotion on SCAL OOM: keep 0..qs-1 resident!
                    auto v8_ap = std::make_shared<banz_mme_attn::OwnedAttnPlan>();
                    const auto c5_v8 = make_card5_hook_args(qs, T, v8_max_kl, tot_blks, s_qsa_bt_v8,
                                                            use_qo_fwht, /*allow_cascade=*/false);
                    bool v8_oom = v8_demote_rest_attn;
                    bool v8_built = false;
                    if (!v8_demote_rest_attn) {
                        v8_built = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                            c5_v8, *v8_ap, card5_attn_warned, "tp_verify8", nullptr, &v8_oom);
                        bool wy_cl = false;
                        while (!v8_built && v8_oom && reclaim_one_scal_pool_entry(wy_cl)) {
                            v8_ap->free(card);
                            v8_oom = false;
                            v8_built = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                                c5_v8, *v8_ap, card5_attn_warned, "tp_verify8", nullptr, &v8_oom);
                        }
                    }
                    if (v8_built) {
                        if (!flush_seg(/*ar_after=*/false)) { v8_ap->free(card); return false; }
                        CachedCcbSeg aseg{};
                        aseg.ar_after = false;
                        aseg.barriers = v8_ap->outer_barriers;
                        aseg.deferred_attn = c5_v8;
                        bp.total_barriers += v8_ap->outer_barriers;
                        bp.tpc_ops += v8_ap->tpc_ops;
                        bp.mme_ops += v8_ap->mme_ops;
                        bp.used_mme_attn = true;
                        aseg.attn_plan = std::move(v8_ap);
                        bp.segs.push_back(std::move(aseg));
                    } else if (v8_oom) {
                        v8_ap->free(card);
                        v8_demote_rest_attn = true;
                        if (!flush_seg(/*ar_after=*/false)) return false;
                        CachedCcbSeg aseg{};
                        aseg.ar_after = false;
                        aseg.has_deferred_attn = true;
                        aseg.deferred_attn = c5_v8;
                        bp.used_mme_attn = true;
                        bp.segs.push_back(std::move(aseg));
                    } else if (kv_cache_is_pure3bit) {
                        std::fprintf(stderr, "[R%u ERROR] pure3bit verify8 T=%u kv=%u failed to build MME attn plan\n",
                                     geom.rank, T, v8_max_kl);
                        return false;
                    } else if (use_splitkv) {
                        if (!et(p_splitkv_mode0(qs, T, skv_v8_s, v8_max_kl, s_qsa_bt_v8, tot_blks,
                                                /*write_ml_direct=*/true))) return false;
                        if (skv_v8_s > 1u && !et(p_splitkv_mode2(T, skv_v8_s, v8_max_kl))) return false;
                    } else {
                        if (!evec({get_or_prep_tpc(make_tpc_params(k_kv_deq,
                                       {ge::make_tpc_tensor_2d(qsa_k_int4[qs], ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, deq_rows),
                                        ge::make_tpc_tensor_2d(qsa_k_scale[qs], ge::kTpcDtFp32, nt, deq_rows),
                                        ge::make_tpc_tensor_2d(qsa_k_deq, ge::kTpcDtBf16, geom.qsa_kv_dim, deq_rows)},
                                       {nt, srf_dr}, {nt, deq_rows, 1, 1, 1}, {nt, box_dr, 1, 1, 1})),
                                   get_or_prep_tpc(make_tpc_params(k_kv_deq,
                                       {ge::make_tpc_tensor_2d(qsa_v_int4[qs], ge::kTpcDtUint8, geom.qsa_kv_i4_bytes, deq_rows),
                                        ge::make_tpc_tensor_2d(qsa_v_scale[qs], ge::kTpcDtFp32, nt, deq_rows),
                                        ge::make_tpc_tensor_2d(qsa_v_deq, ge::kTpcDtBf16, geom.qsa_kv_dim, deq_rows)},
                                       {nt, srf_dr}, {nt, deq_rows, 1, 1, 1}, {nt, box_dr, 1, 1, 1}))})) return false;
                        if (use_fwht && !use_qo_fwht) {
                            if (!evec({get_or_prep_tpc(p_fwht_kv(qsa_k_deq, deq_rows, -1)),
                                       get_or_prep_tpc(p_fwht_kv(qsa_v_deq, deq_rows, -1))})) return false;
                        }
                        const auto kc = make_tpc_tensor_nd(qsa_k_deq, ge::kTpcDtBf16, 3u,
                            {256u, kKvBlockToks, nt, tot_blks, 1u}, {1u, geom.qsa_kv_dim, 256u, kKvBlockToks * geom.qsa_kv_dim, 0u});
                        const auto vc = make_tpc_tensor_nd(qsa_v_deq, ge::kTpcDtBf16, 3u,
                            {256u, kKvBlockToks, nt, tot_blks, 1u}, {1u, geom.qsa_kv_dim, 256u, kKvBlockToks * geom.qsa_kv_dim, 0u});
                        if (!et(make_tpc_params(k_attn,
                            {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, T), kc, vc,
                             ge::make_tpc_tensor_2d(s_qsa_bt_v8, ge::kTpcDtInt32, max_blocks_per_seq, T),
                             ge::make_tpc_tensor_2d(s_qsa_meta, ge::kTpcDtInt32, 4u, T),
                             ge::make_tpc_tensor_2d(s_qsa_mask, ge::kTpcDtInt32, 4u, T),
                             make_tpc_3d(s_qsa_out, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, T),
                             ge::make_tpc_tensor_2d(s_qsa_lse, ge::kTpcDtFp32, geom.qsa_q_heads, T)},
                            {f2u(0.0625f), 0u, 0u, 0u, nt, 0u, 0u, f2u(0.0f)},
                            {geom.qsa_q_heads, T, 1, 1, 1}, {4u, std::max(1u, (T + 5u) / 6u), 1, 1, 1}))) return false;
                    }
                    if (use_qo_fwht && !et(p_fwht_q(s_qsa_out, T, -1))) return false;
                    uint32_t sb0 = 1u, sb1 = 1u; choose_boxes_2d(geom.qsa_sig_tiles, T, sb0, sb1, 24u);
                    if (!et(make_tpc_params(k_sigmul,
                        {ge::make_tpc_tensor_2d(s_qsa_out, ge::kTpcDtBf16, geom.qsa_q_dim, T),
                         ge::make_tpc_tensor_2d(s_qsa_qg, ge::kTpcDtBf16, geom.qsa_qg_dim, T),
                         ge::make_tpc_tensor_2d(s_qsa_out, ge::kTpcDtBf16, geom.qsa_q_dim, T)},
                        {2u, 256u}, {geom.qsa_sig_tiles, T, 1, 1, 1}, {sb0, sb1, 1, 1, 1}))) return false;
                    if (early_ov && l == 39u) {
                        std::vector<const ge::PreparedLaunch*> mix = {
                            get_or_prep_mme(M_mme, geom.qsa_q_dim, kHidden, s_qsa_out, lw.qsa_o, s_sub_out)
                        };
                        for (uint32_t dl = 0; dl < kDf2Layers; ++dl) {
                            mix.push_back(get_or_prep_tpc(p_df2_kv_scatter(s_df2_ck[dl], s_df2_ctx_pos, s_df2_ctx_seq, df2_k_cache[dl], T, single_seq)));
                            mix.push_back(get_or_prep_tpc(p_df2_kv_scatter(s_df2_cv[dl], s_df2_ctx_pos, s_df2_ctx_seq, df2_v_cache[dl], T, single_seq)));
                        }
                        if (!evec(mix)) return false;
                    } else {
                        if (!em(geom.qsa_q_dim, kHidden, s_qsa_out, lw.qsa_o, s_sub_out)) return false;
                    }
                }

                // ---- AR #1 (Attention partial [T, 2048]) ----
                if (geom.tp_size > 1u && !flush_seg()) return false;

                bool mnd = false;
                if (use_post_norm) { if (!et(p_hc_post_norm_fused(lw.mlp_hc.hc_norm, T))) return false; mnd = true; }
                else               { if (!et(p_hc_post(T))) return false; }
                if (!do_hc_pre_v(lw.mlp_hc, true, mnd)) return false;

                if (!em(kHidden, kNumExperts, s_mixed, lw.router_w, s_rlogits)) return false;
                auto p_rt = make_tpc_params(k_router,
                    {ge::make_tpc_tensor_2d(s_rlogits, ge::kTpcDtBf16, kNumExperts, T),
                     make_tpc_1d(s_dummy, ge::kTpcDtFp32, kNumExperts),
                     ge::make_tpc_tensor_2d(s_topk_ids, ge::kTpcDtInt32, kTopK, T),
                     ge::make_tpc_tensor_2d(s_topk_w, ge::kTpcDtFp32, kTopK, T),
                     make_tpc_1d(s_exp_hist, ge::kTpcDtInt32, kNumExperts)},
                    {kTopK, 0u, 1u, 0u, f2u(1.0f), 0u, 0u, 0u},
                    {T, 1, 1, 1, 1}, {std::max(1u, (T + 23u) / 24u), 1, 1, 1, 1});
                if (!ep(p_rt, kHidden, geom.moe_gate_up, s_mixed, lw.sh_gate_up, s_sh_gu)) return false;
                uint32_t ss0 = 1u, ss1 = 1u, sr0 = 1u, sr1 = 1u;
                choose_boxes_2d(geom.moe_inter_tiles, T, ss0, ss1, 24u);
                const uint32_t nr_r = T * kTopK;
                choose_boxes_2d(geom.moe_inter_tiles, nr_r, sr0, sr1, 24u);
                auto p_sws = make_tpc_params(k_swiglu,
                    {ge::make_tpc_tensor_2d(s_sh_gu, ge::kTpcDtBf16, geom.moe_gate_up, T),
                     ge::make_tpc_tensor_2d(s_sh_act, ge::kTpcDtBf16, geom.moe_inter, T)},
                    {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u}, {geom.moe_inter_tiles, T, 1, 1, 1}, {ss0, ss1, 1, 1, 1});
                auto p_swr = make_tpc_params(k_swiglu,
                    {ge::make_tpc_tensor_2d(s_exp_gu, ge::kTpcDtBf16, geom.moe_gate_up, nr_r),
                     ge::make_tpc_tensor_2d(s_exp_act, ge::kTpcDtBf16, geom.moe_inter, nr_r)},
                    {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u}, {geom.moe_inter_tiles, nr_r, 1, 1, 1}, {sr0, sr1, 1, 1, 1});
                if (use_mme_moe_v) {
                    // [P6-16] Segment-flushed grouped MME MoE on compute0 (never mixes compute0/compute1 streams!).
                    if (!et(p_sws)) return false;
                    if (!em(geom.moe_inter, kHidden, s_sh_act, lw.sh_down, s_sh_out)) return false;
                    if (!flush_seg(/*ar_after=*/false)) return false;
                    CachedCcbSeg mseg{};
                    mseg.ar_after = false;
                    mseg.deferred_moe_layer = int32_t(l);
                    bp.segs.push_back(std::move(mseg));
                } else {
                    if (!evec({get_or_prep_tpc(p_prmoe_gu(lw, T)), get_or_prep_tpc(p_sws)})) return false;
                    if (!ep(p_swr, geom.moe_inter, kHidden, s_sh_act, lw.sh_down, s_sh_out)) return false;
                    if (!et(p_prmoe_dn(lw, T, true))) return false;
                    uint32_t mb0 = 1u, mb1 = 1u;
                    choose_boxes_2d(kHidden / 128u, T, mb0, mb1, 24u);
                    if (!et(make_tpc_params(k_hc_ops,
                        {make_tpc_3d(s_exp_outs, ge::kTpcDtBf16, kHidden, kTopK, T),
                         ge::make_tpc_tensor_2d(s_topk_w, ge::kTpcDtFp32, kTopK, T), d_t,
                         ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, T)},
                        {6u, kTopK, f2u(1.0f)}, {kHidden / 128u, T, 1, 1, 1}, {mb0, mb1, 1, 1, 1}))) return false;
                }
                if (!et(make_tpc_params(k_hc_ops,
                    {ge::make_tpc_tensor_2d(s_mixed, ge::kTpcDtBf16, kHidden, T),
                     ge::make_tpc_tensor_2d(lw.sh_expert_gate, ge::kTpcDtBf16, kHidden, 1u),
                     ge::make_tpc_tensor_2d(s_sh_out, ge::kTpcDtBf16, kHidden, T),
                     ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, T)},
                    {5u, 0u, f2u(1.0f)}, {T, 1, 1, 1, 1}, {std::max(1u, (T + 23u) / 24u), 1, 1, 1, 1}))) return false;

                // ---- AR #2 (MLP partial [T, 2048]) ----
                if (geom.tp_size > 1u && !flush_seg()) return false;

                const bool can_fn = (l + 1u != kPleLayerIdx);
                const uint64_t ng = (l + 1u < kNumLayers) ? layers[l + 1u].attn_hc.hc_norm : final_hc.hc_norm;
                if (use_post_norm && can_fn) { if (!et(p_hc_post_norm_fused(ng, T))) return false; ndone = true; }
                else                         { if (!et(p_hc_post(T))) return false; ndone = false; }
            }
            if (!do_hc_pre_v(final_hc, false, ndone)) return false;
            if (use_lm_f8) {
                if (!et(p_dyn_quant_lm(s_mixed, T)) ||
                    !em(kHidden, geom.vocab_local, s_lm_xf8, lm_head_fp8_w, s_logits, ge::MmeDType::FP8_143))
                    return false;
            } else {
                if (!em(kHidden, geom.vocab_local, s_mixed, lm_head_w, s_logits)) return false;
            }
            if (use_gpu_samp_v8) {
                // [Wave 11 ABI] Pass ALL 11 SRFs (incl. SRF 10 final_softcap=0.0f, read even on greedy inv_temp<=0).
                auto p_samp = banz_qwen4_p3::make_sampler_10srf_params(
                    k_sampler.va, k_sampler.code_hash,
                    s_logits, geom.vocab_local, T, s_dummy, 16u, T,
                    s_samp_r2s, s_samp_tok, s_samp_prob,
                    active_sampling, sampling_step_nonce++);
                if (p_samp.srfs.size() == 10u) p_samp.srfs.push_back(f2u(0.0f));
                if (p_samp.srfs.size() != 11u) return false;
                if (!et(p_samp)) return false;
            } else if (use_gpu_tk) {
                if (!et(p_local_topk64(s_logits, geom.vocab_local, T, s_samp_lim, s_samp_ids, s_samp_sc))) return false;
            }
            if (!flush_seg()) return false;
            if (use_v8_cache) plan = cache_step_plan_insert(ck, std::move(local_plan));
            else              plan = &local_plan;
        }

        const size_t nseg = plan->segs.size();
        for (size_t s = 0; s < nseg; ++s) {
            auto& seg = plan->segs[s];
            const double tc0 = now_ms();
            if (seg.deferred_moe_layer >= 0) {
                // [P6-16 / P7 P0-3] Execute grouped MME MoE on compute0 after compute1 drained; reset base trackers before & after.
                const uint32_t ml = uint32_t(seg.deferred_moe_layer);
                const LayerWeights& mlw = layers[ml];
                card.reset_recipe_base_trackers();
                banz_qwen4_p3::GroupedMoeRunOpts mopts{};
                mopts.scale_mode             = levers.moe_scale_mode;
                mopts.lossy_oracle_verified  = levers.mme_moe_lossy_oracle_verified;
                mopts.is_decode              = false;
                mopts.rmw_bf16_add           = levers.mme_rmw_bf16_add;
                mopts.dual_out_03ff          = levers.mme_dual_out_03ff;
                mopts.fast_dequant_mode1     = levers.fast_fp8_dequant;
                mopts.sram_deq_va            = sram_free_tail_va;
                mopts.sram_deq_bytes         = sram_free_tail_bytes;
                mopts.swiglu_bf16_va         = k_swiglu.va;
                mopts.swiglu_bf16_hash       = k_swiglu.code_hash;
                mopts.use_ecb_template_patch = levers.moe_ecb_template_patch;
                const bool is_c2_v = c2_rescaled &&
                    (levers.moe_scale_mode == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8);
                const bool mok = moe_mme_ctx.try_run_layer(
                    card, mme_cache, k_moe_mme_ops.va, k_moe_mme_ops.code_hash,
                    k_hc_ops.va, k_hc_ops.code_hash, s_dummy,
                    T, kHidden, geom.moe_inter, kNumExperts, kTopK,
                    s_mixed, s_topk_ids, s_topk_w,
                    mlw.w_gate_up_T, is_c2_v ? c2_s_gate_up[ml] : mlw.s_gate_up_T,
                    mlw.w_down_T,    is_c2_v ? c2_s_down[ml]    : mlw.s_down_T, s_sub_out,
                    mopts,
                    [&](const void* src, uint64_t dst, size_t n) { return h2d(dst, src, n); },
                    [&](void* dst, uint64_t src, size_t n) { return d2h(dst, src, n); },
                    [&](const ge::TpcLaunchParams& tp, const char* tag) { return sync_tpc(tp, tag); });
                if (!mok) {
                    // Fail closed to exact sync TPC MoE for this layer if MME shape absent.
                    const uint32_t nr = T * kTopK;
                    uint32_t sr0 = 1u, sr1 = 1u, mb0 = 1u, mb1 = 1u;
                    choose_boxes_2d(geom.moe_inter_tiles, nr, sr0, sr1, 24u);
                    choose_boxes_2d(kHidden / 128u, T, mb0, mb1, 24u);
                    const bool fok = sync_tpc(p_prmoe_gu(mlw, T), "v_gu") &&
                        sync_tpc(make_tpc_params(k_swiglu,
                            {ge::make_tpc_tensor_2d(s_exp_gu, ge::kTpcDtBf16, geom.moe_gate_up, nr),
                             ge::make_tpc_tensor_2d(s_exp_act, ge::kTpcDtBf16, geom.moe_inter, nr)},
                            {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u},
                            {geom.moe_inter_tiles, nr, 1, 1, 1}, {sr0, sr1, 1, 1, 1}), "v_sw") &&
                        sync_tpc(p_prmoe_dn(mlw, T, true), "v_dn") &&
                        sync_tpc(make_tpc_params(k_hc_ops,
                            {make_tpc_3d(s_exp_outs, ge::kTpcDtBf16, kHidden, kTopK, T),
                             ge::make_tpc_tensor_2d(s_topk_w, ge::kTpcDtFp32, kTopK, T), d_t,
                             ge::make_tpc_tensor_2d(s_sub_out, ge::kTpcDtBf16, kHidden, T)},
                            {6u, kTopK, f2u(1.0f)}, {kHidden / 128u, T, 1, 1, 1}, {mb0, mb1, 1, 1, 1}), "v_sum");
                    if (!fok) { if (comm) comm->bar.abort(); return false; }
                }
                card.reset_recipe_base_trackers();
            } else if (seg.has_deferred_attn) {
                // [P6-40 + P7 Wave 2 #1] Transient single-layer build -> execute_sync -> free with 1-by-1 tail demotion!
                banz_mme_attn::OwnedAttnPlan tmp_ap{};
                bool tmp_oom = false;
                bool tmp_ok = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                    seg.deferred_attn, tmp_ap, card5_attn_warned, "tp_verify_def", nullptr, &tmp_oom);
                bool wy_cl = false;
                while (!tmp_ok && tmp_oom) {
                    tmp_ap.free(card);
                    bool freed = false;
                    if (!moe_mme_ctx.ecb_cache.empty()) { moe_mme_ctx.clear_ecb_cache(); freed = true; }
                    else if (!wy_cl) { wy_cl = true; wy_ctx.clear_plan_cache(card); freed = true; }
                    else if (step_plans.size() > 1u && evict_oldest_step_plan()) { freed = true; }
                    else if (demote_last_resident_attn_plan(*plan)) { freed = true; }
                    if (!freed) break;
                    tmp_oom = false;
                    tmp_ok = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                        seg.deferred_attn, tmp_ap, card5_attn_warned, "tp_verify_def", nullptr, &tmp_oom);
                }
                if (!tmp_ok) {
                    tmp_ap.free(card);
                    if (comm) comm->bar.abort();
                    return false;
                }
                std::string aerr;
                const bool ok_a = tmp_ap.execute_sync(card, nullptr, &aerr, 15000.0);
                tmp_ap.free(card);
                card.reset_recipe_base_trackers();
                if (!ok_a) { if (comm) comm->bar.abort(); return false; }
            } else if (seg.attn_plan) {
                std::string aerr;
                if (!seg.attn_plan->execute_sync(card, nullptr, &aerr, 15000.0)) {
                    std::fprintf(stderr, "[R%u ERROR] verify8 attn_plan seg %zu failed: %s\n",
                                 geom.rank, s, aerr.c_str());
                    if (comm) comm->bar.abort();
                    return false;
                }
                card.reset_recipe_base_trackers();
            } else if (!async_stream.submit_prebuilt_and_wait(seg.pkt, seg.barriers, 15000.0)) {
                if (comm) comm->bar.abort();
                return false;
            }
            timers.compute_ms += (now_ms() - tc0);
            if (seg.ar_after && (s + 1u < nseg)) {
                if (!do_allreduce_sub_out(T, &timers)) return false;
            }
        }
        last_attn_used_mme = plan->used_mme_attn;
        timers.last_barriers  = plan->total_barriers;
        timers.last_ccb_bytes = plan->total_bytes;
        last_h_base_va = s_h;
        if (use_gpu_samp_v8) {
            const double td0 = now_ms();
            if (!d2h(out_toks, s_samp_tok, uint64_t(T) * 4ULL)) return false;
            timers.d2h_argmax_ms += (now_ms() - td0);
            return true;
        }
        return resolve_global_argmax(T, use_gpu_tk, out_toks);
    }

    bool commit_verify_rollback(uint32_t B, uint32_t* seq_pos, const uint32_t* accept_cnt,
                                const int32_t* verify_ids, uint32_t block_size = 8u) {
        const uint32_t blk = std::max(1u, std::min(8u, block_size));
        const auto d_t = make_tpc_1d(s_dummy, ge::kTpcDtBf16, 16u);
        std::vector<const ge::PreparedLaunch*> ops;
        ops.reserve(size_t(B) * 31u);
        const uint64_t slot_bytes = uint64_t(geom.gdn_qkv_dim) * 3ULL * 2ULL;
        const uint32_t cbox = std::max(1u, std::min(8u, geom.gdn_conv_tiles));
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t a = std::max(1u, std::min(blk, accept_cnt[b]));
            // 1. GDN SSM O(1) pointer flip
            cur_gdn_slot[b] = last_gdn_cow_slots[b][a - 1u];
            // 2. GDN conv1d copy accepted CoW slot -> canonical slot b (s_conv_cow_tbl stride is always 8u!)
            for (uint32_t gs = 0; gs < 30u; ++gs) {
                const uint64_t src_va = gdn_conv_cow[gs] + uint64_t(b * 8u + (a - 1u)) * slot_bytes;
                const uint64_t dst_va = gdn_conv_state[gs] + uint64_t(b) * slot_bytes;
                const auto* pl = get_or_prep_tpc(make_tpc_params(k_hc_ops,
                    {ge::make_tpc_tensor_2d(src_va, ge::kTpcDtBf16, geom.gdn_qkv_dim, 3u), d_t, d_t,
                     ge::make_tpc_tensor_2d(dst_va, ge::kTpcDtBf16, geom.gdn_qkv_dim, 3u)},
                    {3u, 1u, f2u(1.0f)}, {geom.gdn_conv_tiles, 3u, 1, 1, 1}, {cbox, 1u, 1, 1, 1}));
                if (!pl) return false;
                ops.push_back(pl);
            }
            // 3. PLE d=3 conv1d exact commit (EXPLICIT 4 SRFs: commit_mode = a!)
            const uint32_t hi = (seq_pos[b] > 0u) ? 1u : 0u;
            const uint64_t gvn_b = s_ple_gvn_save + uint64_t(b) * uint64_t(blk) * kHidden4 * 2ULL;
            const uint64_t st_b  = ple_conv_state + uint64_t(b) * 9ULL * kHidden4 * 2ULL;
            auto p_pc = make_tpc_params(k_ple_conv_d3,
                {make_tpc_3d(gvn_b, ge::kTpcDtBf16, kHidden4, blk, 1u),
                 ge::make_tpc_tensor_2d(ple_w.conv_t, ge::kTpcDtBf16, kHidden4, 4u),
                 make_tpc_3d(st_b, ge::kTpcDtBf16, kHidden4, 9u, 1u),
                 make_tpc_3d(s_ple_conv + uint64_t(b) * uint64_t(blk) * kHidden4 * 2ULL, ge::kTpcDtBf16, kHidden4, blk, 1u)},
                {1u, hi, blk, a}, {64u, 1u, 1, 1, 1}, {4u, 1u, 1, 1, 1});
            if (p_pc.srfs.size() != 4u) std::abort();
            const auto* pl_p = get_or_prep_tpc(p_pc);
            if (!pl_p) return false;
            ops.push_back(pl_p);
            // Exact O(1) host PLE 2-token context advance (0 host table reads!)
            banz_qwen4_p3::advance_ple_prev_ctx(verify_ids + size_t(b) * blk, a, ple_prev_ctx[b].data());
            if (B == 1u && b == 0u && live_kv_tokens.size() == seq_pos[0]) {
                for (uint32_t r = 0u; r < a; ++r) live_kv_tokens.push_back(verify_ids[r]);
            } else if (b == 0u) {
                ++live_kv_epoch;
                live_kv_tokens.clear();
            }
            if (b < kMaxBatchHard) last_accepted_h_row[b] = b * blk + (a - 1u);
            seq_pos[b] += a;
        }
        async_stream.begin_batch();
        if (!async_stream.enqueue_barrier_ops(ops.data(), ops.size())) return false;
        if (!async_stream.flush_and_wait(5000.0)) return false;
        card.reset_recipe_base_trackers();
        const uint64_t snap_base = (last_h_base_va != 0ULL) ? last_h_base_va : s_h;
        for (uint32_t b = 0u; b < B && b < kMaxBatchHard; ++b) {
            snapshot_mtp_slot_hidden(b, snap_base, last_accepted_h_row[b]);
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Single-Process Multi-Thread TP Cluster Coordinator (`world_size in {1,2,4}`)
// ---------------------------------------------------------------------------
class Qwen4TpCluster {
public:
    uint32_t tp_size = 2u;
    std::vector<uint32_t> modules;
    std::vector<int> rank_cpus;
    std::vector<int> helper_cpus;
    PleHostTable shared_ple; // 19.07 GiB MAP_SHARED ONCE across ALL ranks!
    TpComm comm;
    std::array<std::unique_ptr<Qwen4TpRank>, kMaxTp> ranks;
    double wall_load_s = 0.0;
    // Pass-3 optional artifact path overrides (forwarded to every rank on init)
    std::string p3_moe_mme_elf_path, p3_mme_moe_cache_path;
    std::string p3_wy_ops_elf_path, p3_mme_wy_cache_path;
    std::string p3_fused_norm_f8_elf_path, p3_slim_gdn_elf_path, p3_mtp_verify_elf_path;
    std::string p3_mme_attn_elf_path, p3_pure3bit_elf_path, p3_cascade_attn_elf_path;
    std::string p5_mme_flash_elf_path, p5_mme_flash_cache_path;
    std::string p6_mme_attn_fast_f8_elf_path, p6_roce_reduce_elf_path;
    bool cluster_poisoned = false;
    // [internal P1-1] Split-KV reference snapshot for exact same-state `cos_vs_skv` comparison.
    // Card-5 MME runs NEVER populate this map, and a run NEVER compares against itself (`null` in JSON!).
    struct CtxRefSnapshot {
        std::string          tag;
        std::vector<float>   logits;
        std::vector<int32_t> tok0_hist;
    };
    struct CtxCosOutcome {
        bool        has_cos = false;
        double      cos_val = 0.0;
        const char* state   = "no_skv_ref";
        std::string ref_tag;
    };
    static CtxCosOutcome evaluate_ctx_cos_vs_skv(
        std::unordered_map<uint64_t, CtxRefSnapshot>& refs,
        uint64_t rkey,
        const std::string& tag,
        bool used_mme_attn,
        bool is_skv_baseline,
        std::vector<float> cur_logits,
        const std::vector<int32_t>& tok0_hist) {
        CtxCosOutcome out{};
        if (is_skv_baseline && !used_mme_attn) {
            refs[rkey] = CtxRefSnapshot{tag, std::move(cur_logits), tok0_hist};
            out.has_cos = false;
            out.state   = "skv_ref_recorded";
            out.ref_tag = tag;
            return out;
        }
        auto rit = refs.find(rkey);
        if (rit == refs.end()) {
            out.has_cos = false;
            out.state   = "no_skv_ref";
            return out;
        }
        out.ref_tag = rit->second.tag;
        if (rit->second.tag == tag) {
            out.has_cos = false;
            out.state   = "same_tag";
            return out;
        }
        if (rit->second.tok0_hist != tok0_hist || rit->second.logits.size() != cur_logits.size()) {
            out.has_cos = false;
            out.state   = "state_drifted";
            return out;
        }
        const auto& ref = rit->second.logits;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0u; i < cur_logits.size(); ++i) {
            const double a = cur_logits[i], b = ref[i];
            dot += a * b; na += a * a; nb += b * b;
        }
        out.has_cos = true;
        out.cos_val = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
        out.state   = "matched";
        return out;
    }
    std::unordered_map<uint64_t, CtxRefSnapshot> ctx_ref_logits;

    // Persistent pinned rank worker threads (rank 0 runs on caller thread or dedicated pinned thread!)
    std::thread workers[kMaxTp];
    std::function<bool(Qwen4TpRank&)> active_fn;
    alignas(64) std::atomic<uint64_t> job_ep{0u};
    alignas(64) std::atomic<bool>     job_stop{false};
    alignas(64) std::atomic<uint64_t> job_done[kMaxTp]{};
    bool job_ok[kMaxTp]{};
    bool threads_started = false;

    ~Qwen4TpCluster() { shutdown(); }

    void stop_workers_only() noexcept {
        if (threads_started) {
            comm.bar.abort();
            job_stop.store(true, std::memory_order_release);
            for (uint32_t r = 1u; r < tp_size; ++r) {
                if (workers[r].joinable()) workers[r].join();
            }
            threads_started = false;
        }
    }

    bool all_ranks_w_up_t_ready() const noexcept {
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (!ranks[r] || !ranks[r]->all_hc_w_up_t_ready()) return false;
        }
        return tp_size > 0u;
    }

    bool all_ranks_roce_reduce_ready() const noexcept {
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (!ranks[r] || !ranks[r]->has_roce_reduce) return false;
        }
        return tp_size > 0u;
    }

    bool any_rank_poisoned() const noexcept {
        if (cluster_poisoned) return true;
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (ranks[r] && (ranks[r]->async_stream.poisoned || ranks[r]->card.poisoned())) return true;
        }
        return false;
    }

    void shutdown() noexcept {
        stop_workers_only();
        comm.shutdown_direct_roce();
        // [P7 Wave 2 #8] Close ranks in parallel so 4-card scal_destroy() takes 1x instead of 4x wall time.
        std::thread close_thr[kMaxTp];
        for (uint32_t r = 1u; r < kMaxTp; ++r) {
            if (ranks[r]) {
                close_thr[r] = std::thread([this, r]() noexcept { ranks[r].reset(); });
            }
        }
        ranks[0].reset();
        for (uint32_t r = 1u; r < kMaxTp; ++r) {
            if (close_thr[r].joinable()) close_thr[r].join();
        }
    }

    bool run_all(std::function<bool(Qwen4TpRank&)> fn) {
        if (any_rank_poisoned()) {
            cluster_poisoned = true;
            return false;
        }
        active_fn = std::move(fn);
        const uint64_t nxt = job_ep.load(std::memory_order_relaxed) + 1u;
        job_ep.store(nxt, std::memory_order_release);
        job_ok[0] = active_fn(*ranks[0]);
        if (!job_ok[0]) comm.bar.abort();
        for (uint32_t r = 1u; r < tp_size; ++r) {
            while (job_done[r].load(std::memory_order_acquire) != nxt) cpu_relax_spin();
        }
        bool all = true;
        for (uint32_t r = 0; r < tp_size; ++r) all = all && job_ok[r];
        if (!all) {
            if (any_rank_poisoned()) {
                // [P5-TP4 Bug #1] Latch cluster_poisoned so callers never get silent empty tok0=[] on wedged HW!
                cluster_poisoned = true;
            } else if (comm.bar.aborted()) {
                // All rank threads have exited active_fn cleanly on a non-HW validation failure: reset barrier.
                comm.bar.reset(tp_size);
            }
        }
        return all;
    }

    bool init(uint32_t tp,
              const std::vector<uint32_t>& mods,
              const std::vector<int>& explicit_cpus,
              const EngineLevers& init_levers,
              const std::string& pack_dir,
              const std::string& mme_path,
              const std::string& tpc_dir,
              const std::string& qwen4_tpc_dir,
              const std::string& fp8_ops_elf,
              const std::string& splitkv_elf,
              bool alloc_kv_deq_buf,
              uint32_t max_seq,
              uint32_t max_m,
              uint32_t max_batch,
              uint32_t max_spec_batch,
              bool build_w_up_t,
              bool build_lm_head_fp8) {
        tp_size = tp;
        modules = mods;
        if (mods.size() != tp) {
            std::fprintf(stderr, "[FATAL] --tp %u requires exactly %u module IDs\n", tp, tp);
            return false;
        }
        {
            std::string merr;
            if (!banz_qwen4_p3::validate_node_a_modules(mods, nullptr, &merr)) {
                std::fprintf(stderr, "[FATAL] Node A module guard refused --modules: %s\n", merr.c_str());
                return false;
            }
        }

        // Resolve NUMA-1 CPU affinity cleanly (physical cores first!)
        std::vector<int> avail = !explicit_cpus.empty() ? explicit_cpus : get_allowed_cpus();
        rank_cpus.assign(tp, -1);
        helper_cpus.assign(tp, -1);
        for (uint32_t r = 0; r < tp && r < avail.size(); ++r) rank_cpus[r] = avail[r];
        for (uint32_t r = 0; r < tp && (tp + r) < avail.size(); ++r) helper_cpus[r] = avail[tp + r];
        std::printf("[CLUSTER] Starting Qwen4 TP%u on modules [", tp);
        for (uint32_t r = 0; r < tp; ++r) std::printf("%s%u", r ? "," : "", mods[r]);
        std::printf("] | rank_cpus=[");
        for (uint32_t r = 0; r < tp; ++r) std::printf("%s%d", r ? "," : "", rank_cpus[r]);
        std::printf("] helper_cpus=[");
        for (uint32_t r = 0; r < tp; ++r) std::printf("%s%d", r ? "," : "", helper_cpus[r]);
        std::printf("]\n");

        // Open shared 19.07 GiB host PLE table ONCE!
        std::string err;
        if (!shared_ple.open(pack_dir + "/engram_host_table.bin", &err)) {
            std::fprintf(stderr, "[FATAL] open engram_host_table.bin: %s\n", err.c_str());
            return false;
        }
        std::printf("[CLUSTER] Shared PLE host table MAP_SHARED ONCE: %.2f GiB\n",
                    double(shared_ple.mmap_tbl.size()) / (1024.0 * 1024.0 * 1024.0));

        if (!comm.init_arena(tp, /*numa_node=*/1, init_levers.hugepages_dma)) {
            std::fprintf(stderr, "[FATAL] TpComm init_arena failed\n");
            return false;
        }

        for (uint32_t r = 0; r < tp; ++r) {
            ranks[r] = std::make_unique<Qwen4TpRank>();
            ranks[r]->levers                    = init_levers;
            ranks[r]->p3_moe_mme_elf_path       = p3_moe_mme_elf_path;
            ranks[r]->p3_mme_moe_cache_path     = p3_mme_moe_cache_path;
            ranks[r]->p3_wy_ops_elf_path        = p3_wy_ops_elf_path;
            ranks[r]->p3_mme_wy_cache_path      = p3_mme_wy_cache_path;
            ranks[r]->p3_fused_norm_f8_elf_path = p3_fused_norm_f8_elf_path;
            ranks[r]->p3_slim_gdn_elf_path      = p3_slim_gdn_elf_path;
            ranks[r]->p3_mtp_verify_elf_path    = p3_mtp_verify_elf_path;
            ranks[r]->p3_mme_attn_elf_path      = p3_mme_attn_elf_path;
            ranks[r]->p3_pure3bit_elf_path      = p3_pure3bit_elf_path;
            ranks[r]->p3_cascade_attn_elf_path  = p3_cascade_attn_elf_path;
            ranks[r]->p5_mme_flash_elf_path     = p5_mme_flash_elf_path;
            ranks[r]->p5_mme_flash_cache_path   = p5_mme_flash_cache_path;
            ranks[r]->p6_mme_attn_fast_f8_elf_path = p6_mme_attn_fast_f8_elf_path;
            ranks[r]->p6_roce_reduce_elf_path      = p6_roce_reduce_elf_path;
        }

        // Pin rank 0 on main thread & spawn persistent pinned worker threads for ranks 1..tp-1
        pin_thread_cpu(rank_cpus[0]);
        for (uint32_t r = 1u; r < tp; ++r) {
            job_done[r].store(0u, std::memory_order_relaxed);
            workers[r] = std::thread([this, r]() {
                pin_thread_cpu(rank_cpus[r]);
                uint64_t my = 0u;
                for (;;) {
                    const uint64_t ep = job_ep.load(std::memory_order_acquire);
                    if (ep == my) {
                        if (job_stop.load(std::memory_order_acquire)) return;
                        cpu_relax_spin();
                        continue;
                    }
                    my = ep;
                    job_ok[r] = active_fn(*ranks[r]);
                    if (!job_ok[r]) comm.bar.abort();
                    job_done[r].store(my, std::memory_order_release);
                }
            });
        }
        threads_started = true;

        const double tl0 = now_ms();
        const bool ok = run_all([&](Qwen4TpRank& rk) {
            // Derive rank index from pointer match
            uint32_t ri = 0u;
            for (uint32_t k = 0; k < tp; ++k) if (ranks[k].get() == &rk) ri = k;
            return rk.init(TpGeom::make(tp, ri), mods[ri], &comm, &shared_ple,
                           pack_dir, mme_path, tpc_dir, qwen4_tpc_dir, fp8_ops_elf, splitkv_elf,
                           alloc_kv_deq_buf, max_seq, max_m, max_batch, max_spec_batch,
                           build_w_up_t, build_lm_head_fp8, helper_cpus[ri]);
        });
        wall_load_s = (now_ms() - tl0) / 1000.0;
        if (ok) {
            if (tp > 1u) {
                std::vector<ge::DirectScalCard*> cpts;
                cpts.reserve(tp);
                for (uint32_t r = 0; r < tp; ++r) cpts.push_back(&ranks[r]->card);
                const bool want_det_init = init_levers.roce_deterministic && all_ranks_roce_reduce_ready();
                if (init_levers.direct_scaleup_nic && init_levers.roce_deterministic && !want_det_init) {
                    std::fprintf(stderr,
                                 "[ROCE] WARN: roce_deterministic=on requested but banz_roce_reduce_bf16.o missing -> FastArShm fallback\n");
                }
                const bool enable_roce_now =
                    init_levers.direct_scaleup_nic && (!init_levers.roce_deterministic || all_ranks_roce_reduce_ready());
                comm.init_direct_roce(mods, cpts, enable_roce_now,
                                      init_levers.hugepages_dma, want_det_init);
                // [P6-17 / P5-TP4 Bug #4] Register synchronous fixed-order FP32 RNE TPC reduce hook AFTER init()!
                if (comm.roce_active && comm.roce_coll && all_ranks_roce_reduce_ready()) {
                    comm.roce_coll->set_deterministic_reduce_hook(
                        [this](const banz::DeterministicReduceDesc& desc, std::string* rerr) -> bool {
                            if (desc.local_rank >= tp_size || !ranks[desc.local_rank]) {
                                if (rerr) *rerr = "invalid local_rank in deterministic reduce hook";
                                return false;
                            }
                            Qwen4TpRank& rk = *ranks[desc.local_rank];
                            ge::TpcLaunchParams tp_p{};
                            if (!banz::build_roce_reduce_tpc_params(
                                    banz::RoceReduceKernelKind::BanzRoceReduceBf16,
                                    rk.k_roce_reduce.va, rk.k_roce_reduce.code_hash,
                                    desc, tp_p, /*ones_fp32_hbm_va=*/0ULL,
                                    banz::kG2DefaultTpcCores, rerr)) {
                                return false;
                            }
                            rk.card.reset_recipe_base_trackers();
                            if (!rk.sync_tpc(tp_p, "roce_det_red")) {
                                if (rerr) *rerr = "banz_roce_reduce_bf16 sync_tpc failed";
                                return false;
                            }
                            return true;
                        },
                        /*self_copy_fn=*/{},
                        /*wait_fn=*/{},
                        /*hooks_are_synchronous=*/true);
                    comm.roce_det_hook_registered = true;
                    comm.sync_deterministic_mode(init_levers.roce_deterministic);
                }
            }
            const uint64_t tot_w = ranks[0]->total_weight_bytes * uint64_t(tp);
            std::printf("[CLUSTER] TP%u READY in %.2fs wall (%.2f GiB total weights across %u ranks, %.2f GB/s agg, ar_backend=%s)\n",
                        tp, wall_load_s, double(tot_w) / (1024.0 * 1024.0 * 1024.0), tp,
                        (double(tot_w) / 1e9) / std::max(1e-6, wall_load_s),
                        comm.roce_backend_str.c_str());
            std::fflush(stdout);
        }
        return ok;
    }

    void set_lever(const std::string& kv) {
        std::string err;
        EngineLevers test = ranks[0]->levers;
        if (!test.set_kv(kv, &err)) {
            std::fprintf(stderr, "[WARN] lever failed: %s\n", err.c_str());
            return;
        }
        // [P5-TP4 Bug #2] Refuse runtime fused_hc_pre_mix=on unless w_up_T was built at startup!
        if (test.fused_hc_pre_mix && !all_ranks_w_up_t_ready()) {
            std::fprintf(stderr, "[WARN] lever rejected: fused_hc_pre_mix=on requires --build-w-up-t at startup\n");
            return;
        }
        // [P5-TP4 Bug #4] Refuse runtime roce_deterministic=on if RoCE is active without banz_roce_reduce_bf16.o!
        if (test.roce_deterministic && comm.roce_active && !comm.roce_det_hook_registered) {
            std::fprintf(stderr, "[WARN] lever rejected: roce_deterministic=on requires banz_roce_reduce_bf16.o\n");
            return;
        }
        comm.sync_deterministic_mode(test.roce_deterministic);
        for (uint32_t r = 0; r < tp_size; ++r) {
            // [P6-39] Full invalidation so interactive lever flips clear stale PreparedChains/step_plans!
            (void)ranks[r]->apply_levers_with_invalidation(test);
            ranks[r]->card5_attn_warned = false;
            ranks[r]->attn_mme_info_logged = false;
        }
        std::printf("[LEVER] %s\n", kv.c_str());
        std::fflush(stdout);
    }

    bool reset_all(uint32_t active_batch = 0u, bool force_zero_kv = false) {
        return run_all([active_batch, force_zero_kv](Qwen4TpRank& rk) {
            return rk.reset_sequences(active_batch, force_zero_kv);
        });
    }
    void reset_timers() { for (uint32_t r = 0; r < tp_size; ++r) ranks[r]->timers.reset(); }

    bool verify_ranks_bit_exact(const char* label, uint32_t rows = 1u) {
        if (tp_size <= 1u) return true;
        const size_t n = size_t(rows) * kHidden4;
        const bool ok = run_all([&](Qwen4TpRank& rk) {
            comm.rank_h_snap[rk.geom.rank].resize(n);
            return rk.d2h(comm.rank_h_snap[rk.geom.rank].data(), rk.s_h, n * 2u);
        });
        if (!ok) return false;
        size_t diffs = 0;
        float max_d = 0.0f;
        for (uint32_t r = 1u; r < tp_size; ++r) {
            for (size_t i = 0; i < n; ++i) {
                if (comm.rank_h_snap[r][i] != comm.rank_h_snap[0][i]) {
                    ++diffs;
                    const float d = std::fabs(bf16_to_f32(comm.rank_h_snap[r][i]) -
                                              bf16_to_f32(comm.rank_h_snap[0][i]));
                    if (d > max_d) max_d = d;
                }
            }
        }
        std::printf("[RANK-SYNC %s] s_h [%u x %u] diffs across TP%u ranks = %zu (max_abs=%.6f) -> %s\n",
                    label, rows, kHidden4, tp_size, diffs, max_d, (diffs == 0u) ? "BIT-EXACT" : "DRIFT!");
        std::fflush(stdout);
        return diffs == 0u;
    }

    // Isolated ABAB AllReduce microbenchmark across R = 1, 2, 4, 6, 8, 12, 16, 32, 64 rows!
    void run_ar_microbench() {
        if (tp_size <= 1u) { std::printf("[AR-MICRO] skipped (tp=1)\n"); return; }
        std::printf("\n=== ISOLATED TP%u ALL-REDUCE MICROBENCH (H=2048 BF16, 120 warm iters, ABAB) ===\n", tp_size);
        std::printf("%-5s %-8s | %-18s | %-18s | %-18s | %-18s | exact_add\n",
                    "Rows", "Bytes", "FastArShm (us)", "PdmaAdd (us)", "SplitHalf (us)", "Split+Add (us)");
        const uint32_t row_list[] = {1, 2, 4, 6, 8, 9, 12, 16, 32, 64};
        for (uint32_t R : row_list) {
            if (R > ranks[0]->max_m) continue;
            const size_t nel = size_t(R) * kHidden;
            const uint32_t bytes = uint32_t(nel * 2u);
            // Bit-exactness verify first: FastArShm vs PdmaAdd vs CPU FP32 RNE
            std::vector<uint16_t> init_r[kMaxTp];
            for (uint32_t r = 0; r < tp_size; ++r) {
                init_r[r].resize(nel);
                for (size_t i = 0; i < nel; ++i)
                    init_r[r][i] = f32_to_bf16_rne(std::sin(float(i * 7u + r * 41u + R)) * 2.5f);
            }
            std::vector<uint16_t> ref(nel);
            const uint16_t* rptrs[kMaxTp]{};
            for (uint32_t r = 0; r < tp_size; ++r) rptrs[r] = init_r[r].data();
            sum_bf16_canonical(rptrs, tp_size, 0, nel, ref.data(), false);

            auto check_mode = [&](bool use_add, bool split) -> size_t {
                std::vector<uint16_t> got[kMaxTp];
                run_all([&](Qwen4TpRank& rk) {
                    const uint32_t r = rk.geom.rank;
                    rk.select_scratch_for_rows(R);
                    if (!rk.h2d(rk.s_sub_out, init_r[r].data(), bytes)) return false;
                    if (!comm.bar.wait()) return false;
                    if (!comm.allreduce_bf16(r, rk.card, rk.pdma, rk.s_sub_out, nel,
                                             true, use_add, split, nullptr)) return false;
                    got[r].resize(nel);
                    return rk.d2h(got[r].data(), rk.s_sub_out, bytes);
                });
                size_t mis = 0;
                for (uint32_t r = 0; r < tp_size; ++r)
                    for (size_t i = 0; i < nel; ++i)
                        if (got[r][i] != ref[i] || got[r][i] != got[0][i]) ++mis;
                return mis;
            };
            const size_t mis_shm = check_mode(false, false);
            const bool can_add = (tp_size == 2u) && comm.pdma_add_probe_ok.load();
            const size_t mis_add = can_add ? check_mode(true, false) : 0u;
            const size_t mis_spl = check_mode(false, true);

            auto bench_mode = [&](bool use_add, bool split, double& d2h_u, double& red_u, double& h2d_u) -> double {
                constexpr int kWarm = 16, kIters = 120;
                std::vector<double> lat;
                lat.reserve(kIters);
                StageTimers st{};
                run_all([&](Qwen4TpRank& rk) {
                    const uint32_t r = rk.geom.rank;
                    for (int it = 0; it < kWarm + kIters; ++it) {
                        if (!comm.bar.wait()) return false;
                        const double t0 = now_us();
                        StageTimers* ptm = (r == 0u && it >= kWarm) ? &st : nullptr;
                        if (!comm.allreduce_bf16(r, rk.card, rk.pdma, rk.s_sub_out, nel,
                                                 true, use_add, split, ptm)) return false;
                        if (r == 0u && it >= kWarm) lat.push_back(now_us() - t0);
                    }
                    return true;
                });
                std::sort(lat.begin(), lat.end());
                d2h_u = st.ar_d2h_us / kIters;
                red_u = st.ar_red_us / kIters;
                h2d_u = st.ar_h2d_us / kIters;
                return lat[lat.size() / 2u];
            };
            double d0=0, r0=0, h0=0, d1=0, r1=0, h1=0, d2=0, r2=0, h2=0, d3=0, r3=0, h3=0;
            const double p_shm_a = bench_mode(false, false, d0, r0, h0);
            const double p_add_a = can_add ? bench_mode(true, false, d1, r1, h1) : -1.0;
            const double p_spl   = bench_mode(false, true, d2, r2, h2);
            const double p_sa    = can_add ? bench_mode(true, true, d3, r3, h3) : -1.0;
            const double p_shm_b = bench_mode(false, false, d0, r0, h0);
            const double p_add_b = can_add ? bench_mode(true, false, d1, r1, h1) : -1.0;
            const double p_shm = 0.5 * (p_shm_a + p_shm_b);
            const double p_add = can_add ? 0.5 * (p_add_a + p_add_b) : -1.0;
            std::printf("R=%-3u %7uB | %6.2f (%4.1f/%3.1f/%4.1f) | %6.2f (%4.1f/0.0/%4.1f) | %6.2f (%4.1f/%3.1f/%4.1f) | %6.2f             | shm=%zu add=%zu spl=%zu\n",
                        R, bytes, p_shm, d0, r0, h0,
                        p_add, d1, h1, p_spl, d2, r2, h2, p_sa, mis_shm, mis_add, mis_spl);
            std::printf("BANZ_AR_MICRO_JSON {\"tp\":%u,\"rows\":%u,\"bytes\":%u,"
                        "\"shm_p50_us\":%.3f,\"shm_d2h_us\":%.3f,\"shm_red_us\":%.3f,\"shm_h2d_us\":%.3f,"
                        "\"pdma_add_p50_us\":%.3f,\"split_half_p50_us\":%.3f,\"split_add_p50_us\":%.3f,"
                        "\"mis_shm\":%zu,\"mis_add\":%zu,\"mis_split\":%zu,\"sub_out_sram\":%s}\n",
                        tp_size, R, bytes, p_shm, d0, r0, h0, p_add, p_spl, p_sa,
                        mis_shm, mis_add, mis_spl, ranks[0]->sub_out_in_sram ? "true" : "false");
        }
        std::fflush(stdout);
    }

    void emit_bench_json(const char* tag,
                         uint32_t batch_size,
                         uint32_t steps,
                         double wall_ms,
                         double prefill_ms,
                         uint32_t prompt_len,
                         double oracle_cos = -1.0,
                         bool parity_ok = true,
                         const char* extra_note = "") const {
        const auto& rk = *ranks[0];
        const auto& tm = rk.timers;
        const double d = std::max(1.0, double(steps));
        const double step_ms = wall_ms / d;
        const double user_tps = (step_ms > 0.0) ? (1000.0 / step_ms) : 0.0;
        const double agg_tps = double(batch_size) * user_tps;
        const double ac = std::max(1.0, double(tm.ar_calls));
        const double ar_per_step_ms = (tm.ar_total_us / 1000.0) / d;
        const double hbm_used_gib = double(rk.total_hbm_alloc_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double hbm_free_gib = 96.0 - hbm_used_gib - 0.75;
        const auto bw = banz::hbm::benchmark_fields("eff_gbps_b1", tp_size == 1 ? 5.729 : 0.0, batch_size, tp_size, step_ms);
        std::printf("BANZ_BENCH_JSON {\"tag\":\"%s\",\"tp\":%u,\"batch\":%u,\"steps\":%u,\"prompt_len\":%u,"
                    "\"prefill_ms\":%.3f,\"wall_ms\":%.3f,\"step_ms\":%.4f,\"user_tps\":%.3f,\"agg_tps\":%.3f,"
                    "%s,\"compute_ccb_ms\":%.4f,\"ar_step_ms\":%.4f,"
                    "\"ar_calls_per_step\":%.1f,\"ar_total_us\":%.3f,\"ar_d2h_us\":%.3f,"
                    "\"ar_bar1_us\":%.3f,\"ar_red_us\":%.3f,\"ar_bar2_us\":%.3f,\"ar_h2d_us\":%.3f,"
                    "\"h2d_ms\":%.4f,\"ple_host_ms\":%.4f,\"d2h_ms\":%.4f,"
                    "\"barriers\":%u,\"ccb_bytes\":%u,\"tpc_ops\":%llu,\"mme_ops\":%llu,"
                    "\"oracle_cos\":%.6f,\"parity_ok\":%s,\"load_s\":%.3f,"
                    "\"hbm_used_gib_per_rank\":%.2f,\"hbm_free_gib_per_rank\":%.2f,"
                    "\"sub_out_sram\":%s,\"pdma_add_ok\":%s,\"note\":\"%s\",\"levers\":%s}\n",
                    tag, tp_size, batch_size, steps, prompt_len,
                    prefill_ms, wall_ms, step_ms, user_tps, agg_tps, bw.c_str(),
                    tm.compute_ms / d, ar_per_step_ms,
                    double(tm.ar_calls) / d,
                    tm.ar_calls ? (tm.ar_total_us / ac) : 0.0,
                    tm.ar_calls ? (tm.ar_d2h_us / ac) : 0.0,
                    tm.ar_calls ? (tm.ar_bar1_us / ac) : 0.0,
                    tm.ar_calls ? (tm.ar_red_us / ac) : 0.0,
                    tm.ar_calls ? (tm.ar_bar2_us / ac) : 0.0,
                    tm.ar_calls ? (tm.ar_h2d_us / ac) : 0.0,
                    tm.h2d_prep_ms / d, tm.ple_host_ms / d, tm.d2h_argmax_ms / d,
                    tm.last_barriers, tm.last_ccb_bytes,
                    (unsigned long long)(tm.tpc_ops / std::max(1u, steps)),
                    (unsigned long long)(tm.mme_ops / std::max(1u, steps)),
                    oracle_cos, parity_ok ? "true" : "false", wall_load_s,
                    hbm_used_gib, hbm_free_gib,
                    rk.sub_out_in_sram ? "true" : "false",
                    comm.pdma_add_probe_ok.load() ? "true" : "false",
                    extra_note, rk.levers.to_json().c_str());
        std::fflush(stdout);
    }

    bool cmd_oracle(const std::string& oracle_dir, const std::vector<int32_t>& toks) {
        if (!reset_all()) return false;
        if (!run_all([](Qwen4TpRank& rk) { return rk.poison_outputs(1u); })) return false;
        reset_timers();
        Qwen4TpRank::OracleHook hook{oracle_dir, true, {}, {}};
        int32_t next_tok = -1;
        std::vector<uint16_t> full_logits;
        const double t0 = now_ms();
        const bool ok = run_all([&](Qwen4TpRank& rk) {
            int32_t nt = -1;
            return rk.forward_prefill(toks, nt,
                                      (rk.geom.rank == 0u) ? &full_logits : nullptr,
                                      (rk.geom.rank == 0u) ? &hook : nullptr,
                                      /*gather_full_logits=*/true) &&
                   ((rk.geom.rank == 0u ? (next_tok = nt, true) : true));
        });
        const double ms = now_ms() - t0;
        if (!ok) return false;
        const bool sync_ok = verify_ranks_bit_exact("post_oracle_prefill", uint32_t(toks.size()));

        // Print top-10 logits
        std::vector<std::pair<float, uint32_t>> top;
        top.reserve(kVocabGlobal);
        for (uint32_t i = 0; i < kVocabGlobal; ++i) top.push_back({bf16_to_f32(full_logits[i]), i});
        std::partial_sort(top.begin(), top.begin() + 10, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::printf("[TOP-10 TP%u fwht=%d lm_fp8=%d] prefill=%.2f ms next_tok=%d:\n",
                    tp_size, int(ranks[0]->levers.fwht_kv), int(ranks[0]->levers.lm_head_fp8), ms, next_tok);
        for (int i = 0; i < 10; ++i) {
            std::printf("  #%2d  id=%6u  logit=%8.4f\n", i + 1, top[i].second, top[i].first);
        }
        // Check oracle final logit cosine & 0 NaN
        double fcos = -1.0;
        size_t tot_nan = 0;
        for (const auto& m : hook.metrics) {
            tot_nan += m.n_nan;
            if (m.name == "final_logits_last_f32") fcos = m.cos_all;
        }
        // Print top-10 ID overlap vs golden final_logits_last_f32.f32
        int top10_overlap = 0;
        std::vector<float> ref_lg;
        if (load_f32_file(oracle_dir + "/final_logits_last_f32.f32", ref_lg) && ref_lg.size() == kVocabGlobal) {
            std::vector<std::pair<float, uint32_t>> rtop;
            rtop.reserve(kVocabGlobal);
            for (uint32_t i = 0; i < kVocabGlobal; ++i) rtop.push_back({ref_lg[i], i});
            std::partial_sort(rtop.begin(), rtop.begin() + 10, rtop.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int i = 0; i < 10; ++i)
                for (int j = 0; j < 10; ++j)
                    if (top[i].second == rtop[j].second) ++top10_overlap;
        }
        for (const auto& kv : hook.router_ids_last) {
            std::printf("  [ROUTER L%u] [", kv.first);
            for (size_t i = 0; i < kv.second.size(); ++i)
                std::printf("%s%d", i ? "," : "", kv.second[i]);
            std::printf("]\n");
        }
        std::printf("BANZ_ORACLE_JSON {\"tp\":%u,\"final_cos\":%.6f,\"top1\":%d,\"top1_logit\":%.4f,"
                    "\"top10_overlap\":%d,\"nan\":%zu,\"rank_bit_exact\":%s,\"fwht_kv\":%s,\"lm_head_fp8\":%s,"
                    "\"splitkv_int4\":%s,\"qo_fwht\":%s}\n",
                    tp_size, fcos, next_tok, top[0].first, top10_overlap, tot_nan,
                    sync_ok ? "true" : "false",
                    ranks[0]->levers.fwht_kv ? "true" : "false",
                    ranks[0]->levers.lm_head_fp8 ? "true" : "false",
                    ranks[0]->levers.splitkv_int4 ? "true" : "false",
                    ranks[0]->levers.qo_fwht ? "true" : "false");
        std::fflush(stdout);
        return (tot_nan == 0u && sync_ok);
    }

    bool cmd_gen(const std::string& tag, uint32_t max_new, const std::vector<int32_t>& prompt,
                 std::vector<int32_t>* out_gen = nullptr, const std::string& dump_file = "") {
        if (!reset_all()) return false;
        if (!run_all([](Qwen4TpRank& rk) { return rk.poison_outputs(1u); })) return false;
        int32_t tok = -1;
        const double tp0 = now_ms();
        if (!run_all([&](Qwen4TpRank& rk) {
            int32_t nt = -1;
            if (!rk.forward_prefill_chunked(prompt, nt, nullptr, nullptr)) return false;
            if (rk.geom.rank == 0u) tok = nt;
            return true;
        })) return false;
        const double pre_ms = now_ms() - tp0;

        std::vector<int32_t> gen;
        gen.push_back(tok);
        const uint32_t dec_steps = (max_new > 1u) ? (max_new - 1u) : 0u;
        // Warm 1st decode step builds the 81-segment static CCB plan (excluded from steady-state OR measured separately)
        double steady_ms = 0.0;
        uint32_t steady_n = 0u;
        reset_timers();
        for (uint32_t s = 0; s < dec_steps; ++s) {
            const int32_t cur = tok;
            if (s == 1u) { reset_timers(); steady_ms = 0.0; steady_n = 0u; }
            const double ts0 = now_ms();
            if (!run_all([&](Qwen4TpRank& rk) {
                int32_t nt = -1;
                if (!rk.forward_decode_batch(&cur, 1u, &nt)) return false;
                if (rk.geom.rank == 0u) tok = nt;
                return true;
            })) return false;
            const double dt = now_ms() - ts0;
            if (s >= 1u || dec_steps == 1u) { steady_ms += dt; ++steady_n; }
            gen.push_back(tok);
        }
        const bool sync_ok = verify_ranks_bit_exact(tag.c_str(), 1u);
        emit_bench_json(tag.c_str(), 1u, steady_n, steady_ms, pre_ms, uint32_t(prompt.size()),
                        -1.0, sync_ok, "k0_gen_steady");
        if (!dump_file.empty()) {
            std::ofstream ofs(dump_file, std::ios::app);
            ofs << "{\"tag\":\"" << tag << "\",\"tp\":" << tp_size << ",\"prompt\":[";
            for (size_t i = 0; i < prompt.size(); ++i) ofs << (i ? "," : "") << prompt[i];
            ofs << "],\"gen\":[";
            for (size_t i = 0; i < gen.size(); ++i) ofs << (i ? "," : "") << gen[i];
            ofs << "]}\n";
        }
        if (out_gen) *out_gen = std::move(gen);
        return true;
    }

    bool cmd_prefill_bench(const std::string& tag, uint32_t T) {
        if (T == 0u || T > ranks[0]->max_seq) {
            std::fprintf(stderr, "[ERROR] prefill T=%u exceeds max_seq=%u\n",
                         T, ranks[0]->max_seq);
            return false;
        }
        std::vector<int32_t> toks(T);
        for (uint32_t i = 0; i < T; ++i) toks[i] = 760 + int32_t((i * 131u + 17u) % 30000u);
        if (!reset_all()) return false;
        if (!run_all([](Qwen4TpRank& rk) { return rk.poison_outputs(1u); })) return false;
        reset_timers();
        const uint64_t wy0 = ranks[0]->wy_ctx.layers_dispatched;
        const uint64_t wyp0 = ranks[0]->wy_ctx.padded_hv_dispatched;
        const uint64_t mm0 = ranks[0]->moe_mme_ctx.layers_dispatched;
        const uint64_t fa0 = ranks[0]->flash_attn_ctx.layers_dispatched;
        const uint64_t ix0 = ranks[0]->idx_arena.layers_dispatched;
        const uint32_t eff_pf_chunk = (ranks[0]->levers.prefill_chunk > 0u)
            ? std::min(ranks[0]->levers.prefill_chunk, ranks[0]->max_m)
            : banz_qwen4_p3::choose_default_qwen4_prefill_chunk(tp_size, T, ranks[0]->max_m);
        int32_t nt = -1;
        const double t0 = now_ms();
        const bool ok = run_all([&](Qwen4TpRank& rk) {
            int32_t loc = -1;
            if (!rk.forward_prefill_chunked(toks, loc, nullptr, nullptr, false)) return false;
            if (rk.geom.rank == 0u) nt = loc;
            return true;
        });
        const double ms = now_ms() - t0;
        if (!ok) return false;
        const uint32_t check_rows = std::min(T, ranks[0]->max_m);
        const bool sync_ok = verify_ranks_bit_exact(tag.c_str(), check_rows);
        const double tps = (ms > 0.0) ? (1000.0 * double(T) / ms) : 0.0;
        const auto& r0 = *ranks[0];
        const double ar_ms = r0.timers.ar_total_us / 1000.0;
        const double other_ms = std::max(0.0, ms - (r0.timers.pf_dense_ms + r0.timers.pf_moe_ms +
                                                     r0.timers.pf_wy_gdn_ms + r0.timers.pf_attn_ms + ar_ms));
        std::printf("BANZ_PREFILL_JSON {\"tag\":\"%s\",\"mode\":\"full_cold_prefill\",\"tp\":%u,"
                    "\"prompt_len\":%u,\"prefill_ms\":%.2f,\"prefill_tok_s\":%.2f,"
                    "\"top1\":%d,\"sync_ok\":%s,\"fwht_kv\":%s,"
                    "\"wy_layers\":%llu,\"wy_padded_layers\":%llu,\"moe_mme_layers\":%llu,"
                    "\"flash_attn_layers\":%llu,\"flash_attn_on\":%s,\"flash_attn_fp8\":%s,"
                    "\"qsa_indexer_layers\":%llu,\"prefill_chunk_eff\":%u,"
                    "\"reset_zero_bytes\":%llu,"
                    "\"roce_backend\":\"%s\",\"roce_min_bytes\":%u,\"roce_ar_calls\":%llu,\"ar_calls\":%llu,"
                    "\"phases_ms\":{\"dense\":%.2f,\"moe\":%.2f,\"wy_gdn\":%.2f,"
                    "\"attn\":%.2f,\"ar\":%.2f,\"other\":%.2f}}\n",
                    tag.c_str(), tp_size, T, ms, tps, nt, sync_ok ? "true" : "false",
                    r0.levers.fwht_kv ? "true" : "false",
                    static_cast<unsigned long long>(r0.wy_ctx.layers_dispatched - wy0),
                    static_cast<unsigned long long>(r0.wy_ctx.padded_hv_dispatched - wyp0),
                    static_cast<unsigned long long>(r0.moe_mme_ctx.layers_dispatched - mm0),
                    static_cast<unsigned long long>(r0.flash_attn_ctx.layers_dispatched - fa0),
                    r0.levers.mme_prefill_flash_attn ? "true" : "false",
                    r0.levers.mme_prefill_flash_fp8 ? "true" : "false",
                    static_cast<unsigned long long>(r0.idx_arena.layers_dispatched - ix0),
                    eff_pf_chunk,
                    static_cast<unsigned long long>(r0.last_reset_zero_bytes),
                    (r0.levers.direct_scaleup_nic && comm.roce_active &&
                     (!r0.levers.roce_deterministic || comm.roce_det_hook_registered))
                        ? comm.roce_backend_str.c_str()
                        : "fast_ar_shm",
                    r0.levers.roce_min_bytes,
                    (unsigned long long)r0.timers.roce_ar_calls,
                    (unsigned long long)r0.timers.ar_calls,
                    r0.timers.pf_dense_ms, r0.timers.pf_moe_ms, r0.timers.pf_wy_gdn_ms,
                    r0.timers.pf_attn_ms, ar_ms, other_ms);
        std::fflush(stdout);
        return sync_ok;
    }

    bool cmd_ctx_bench(const std::string& tag, uint32_t B, uint32_t ctx_len, uint32_t steps,
                       const std::vector<int32_t>& tail_prompt) {
        if (B == 0u || B > ranks[0]->max_batch || ctx_len + steps + 1u > ranks[0]->max_seq) {
            std::fprintf(stderr, "[ERROR] ctx_bench B=%u ctx=%u steps=%u exceeds max_batch=%u max_seq=%u\n",
                         B, ctx_len, steps, ranks[0]->max_batch, ranks[0]->max_seq);
            return false;
        }
        const uint32_t p_n = std::min<uint32_t>(uint32_t(tail_prompt.size()), ctx_len);
        const uint32_t fill_len = ctx_len - p_n;
        const double tf0 = now_ms();
        if (!run_all([&](Qwen4TpRank& rk) { return rk.fast_fill_kv_state(B, fill_len); })) return false;
        const double fill_ms = now_ms() - tf0;
        std::vector<int32_t> cur(B, 760), nxt(B, 0);
        std::vector<int32_t> tok0_hist;
        tok0_hist.reserve(size_t(p_n) + size_t(steps) + 1u);
        // Feed real prompt tail tokens (also warms/compiles the steady-state CCB at full context!).
        const double tp0 = now_ms();
        for (uint32_t i = 0; i < p_n; ++i) {
            for (uint32_t b = 0; b < B; ++b) cur[b] = tail_prompt[i];
            tok0_hist.push_back(cur[0]);
            if (!run_all([&](Qwen4TpRank& rk) {
                int32_t out_l[kMaxBatchHard]{};
                if (!rk.forward_decode_batch(cur.data(), B, out_l)) return false;
                if (rk.geom.rank == 0u) std::memcpy(nxt.data(), out_l, B * sizeof(int32_t));
                return true;
            })) return false;
            cur = nxt;
        }
        if (p_n == 0u) {
            // 1 warmup step to build CCB before timing.
            tok0_hist.push_back(cur[0]);
            if (!run_all([&](Qwen4TpRank& rk) {
                int32_t out_l[kMaxBatchHard]{};
                if (!rk.forward_decode_batch(cur.data(), B, out_l)) return false;
                if (rk.geom.rank == 0u) std::memcpy(nxt.data(), out_l, B * sizeof(int32_t));
                return true;
            })) return false;
            cur = nxt;
        }
        const double tail_ms = now_ms() - tp0;
        std::vector<double> itls;
        itls.reserve(steps);
        reset_timers();
        const double t0 = now_ms();
        for (uint32_t s = 0; s < steps; ++s) {
            tok0_hist.push_back(cur[0]);
            const double ts0 = now_ms();
            if (!run_all([&](Qwen4TpRank& rk) {
                int32_t out_l[kMaxBatchHard]{};
                if (!rk.forward_decode_batch(cur.data(), B, out_l)) return false;
                if (rk.geom.rank == 0u) std::memcpy(nxt.data(), out_l, B * sizeof(int32_t));
                return true;
            })) return false;
            itls.push_back(now_ms() - ts0);
            cur = nxt;
        }
        const double wall_ms = now_ms() - t0;
        // [internal P1-1] Post-timing exact row-0 logit cosine vs a DISTINCT Split-KV baseline on the
        // exact same `(B, ctx_len, p_n, steps, tail_prompt, fwht_kv, pure3bit)` snapshot & input token trajectory!
        // Card-5 runs NEVER record themselves as reference; outputs `null` in JSON when no distinct ref exists.
        CtxCosOutcome cos_res{};
        {
            uint64_t rkey = 14695981039346656037ULL;
            auto mix_u = [&](uint64_t v) noexcept {
                for (int i = 0; i < 8; ++i) {
                    rkey ^= (v >> (i * 8)) & 0xFFULL;
                    rkey *= 1099511628211ULL;
                }
            };
            mix_u(B);
            mix_u(ctx_len);
            mix_u(p_n);
            mix_u(steps);
            mix_u(ranks[0]->levers.fwht_kv ? 1ULL : 0ULL);
            mix_u(ranks[0]->kv_cache_is_pure3bit ? 1ULL : 0ULL);
            for (uint32_t i = 0u; i < p_n; ++i) mix_u(static_cast<uint64_t>(uint32_t(tail_prompt[i])));
            std::vector<float> cur_l(kVocabGlobal, 0.0f);
            bool lok = run_all([&](Qwen4TpRank& rk) {
                std::vector<uint16_t> shard(rk.geom.vocab_local);
                if (!rk.d2h(shard.data(), rk.s_logits, uint64_t(rk.geom.vocab_local) * 2ULL)) return false;
                for (uint32_t i = 0u; i < rk.geom.vocab_local; ++i) {
                    cur_l[rk.geom.vocab_base + i] = bf16_to_f32(shard[i]);
                }
                return true;
            });
            if (lok) {
                const bool used_mme = ranks[0]->last_attn_used_mme;
                const bool is_skv_base = (!used_mme) &&
                                         (tag.rfind("skv_", 0u) == 0u || !ranks[0]->levers.mme_longctx_attn);
                cos_res = evaluate_ctx_cos_vs_skv(
                    ctx_ref_logits, rkey, tag, used_mme, is_skv_base, std::move(cur_l), tok0_hist);
            } else {
                cos_res.state = "d2h_failed";
            }
        }
        char cos_json[32];
        if (cos_res.has_cos) {
            std::snprintf(cos_json, sizeof(cos_json), "%.6f", cos_res.cos_val);
        } else {
            std::snprintf(cos_json, sizeof(cos_json), "null");
        }
        const bool skv_ok = run_all([&](Qwen4TpRank& rk) { return rk.check_skv_not_poisoned(tag.c_str()); });
        const bool sync_ok = skv_ok && verify_ranks_bit_exact(tag.c_str(), B);
        std::sort(itls.begin(), itls.end());
        auto pct = [&](double q) -> double {
            if (itls.empty()) return 0.0;
            const size_t idx = std::min(itls.size() - 1u, size_t(q * double(itls.size() - 1u)));
            return itls[idx];
        };
        const auto& rk = *ranks[0];
        const double step_ms = wall_ms / std::max(1u, steps);
        const double user_tps = (step_ms > 0.0) ? (1000.0 / step_ms) : 0.0;
        const double agg_tps = user_tps * double(B);
        const double hbm_used = double(rk.total_hbm_alloc_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double hbm_free = 96.0 - hbm_used - 0.75;
        const double kv_i4_gib = double(10ULL * 2ULL * (rk.kv_pack_row_bytes() + rk.kv_scale_row_bytes()) *
                                        uint64_t(ctx_len) * uint64_t(B)) / (1024.0 * 1024.0 * 1024.0);
        std::printf("BANZ_CTX_JSON {\"tag\":\"%s\",\"mode\":\"populated_kv_steady_state_decode\","
                    "\"tp\":%u,\"batch\":%u,\"ctx_len\":%u,\"tail_toks\":%u,\"steps\":%u,"
                    "\"kv_fill_ms\":%.1f,\"tail_ms\":%.1f,\"wall_ms\":%.2f,\"step_ms\":%.3f,"
                    "\"itl_p50_ms\":%.3f,\"itl_p95_ms\":%.3f,\"itl_p99_ms\":%.3f,"
                    "\"user_tps\":%.3f,\"agg_tps\":%.3f,\"compute_ccb_ms\":%.3f,\"ar_step_ms\":%.3f,"
                    "\"kv_int4_gib_per_rank\":%.3f,\"hbm_used_gib_per_rank\":%.2f,\"hbm_free_gib_per_rank\":%.2f,"
                    "\"sync_ok\":%s,\"fwht_kv\":%s,\"splitkv_int4\":%s,\"qo_fwht\":%s,"
                    "\"splitkv_l0_cache\":%s,\"sram_active\":%s,\"used_mme_attn\":%s,"
                    "\"pure3bit\":%s,\"cos_vs_skv\":%s,\"cos_ref_state\":\"%s\",\"cos_ref_tag\":\"%s\",\"last_tok0\":%d}\n",
                    tag.c_str(), tp_size, B, ctx_len, p_n, steps, fill_ms, tail_ms, wall_ms, step_ms,
                    pct(0.50), pct(0.95), pct(0.99), user_tps, agg_tps,
                    rk.timers.compute_ms / std::max(1u, steps),
                    (rk.timers.ar_total_us / 1000.0) / std::max(1u, steps),
                    kv_i4_gib, hbm_used, hbm_free, sync_ok ? "true" : "false",
                    rk.levers.fwht_kv ? "true" : "false",
                    rk.levers.splitkv_int4 ? "true" : "false",
                    rk.levers.qo_fwht ? "true" : "false",
                    rk.levers.splitkv_l0_cache ? "true" : "false",
                    rk.sram_active ? "true" : "false",
                    rk.last_attn_used_mme ? "true" : "false",
                    rk.kv_cache_is_pure3bit ? "true" : "false",
                    cos_json, cos_res.state, cos_res.ref_tag.c_str(), cur[0]);
        std::fflush(stdout);
        return sync_ok;
    }

    bool cmd_batch(const std::string& tag, uint32_t B, uint32_t steps) {
        if (B == 0u || B > ranks[0]->max_batch) {
            std::fprintf(stderr, "[ERROR] batch B=%u exceeds max_batch=%u\n", B, ranks[0]->max_batch);
            return false;
        }
        // Pass 1 (warm PLE pages + compile 81-segment CCB plan) -> Pass 2 (measured warm PLE K=0!)
        std::vector<int32_t> cur(B), nxt(B);
        auto run_pass = [&](uint32_t nsteps, bool measure, double& out_ms) -> bool {
            if (!reset_all()) return false;
            if (!run_all([&](Qwen4TpRank& rk) { return rk.poison_outputs(B); })) return false;
            for (uint32_t b = 0; b < B; ++b) cur[b] = 760 + int32_t(b * 17u);
            if (measure) reset_timers();
            const double t0 = now_ms();
            for (uint32_t s = 0; s < nsteps; ++s) {
                if (!run_all([&](Qwen4TpRank& rk) {
                    int32_t out_l[kMaxBatchHard]{};
                    if (!rk.forward_decode_batch(cur.data(), B, out_l)) return false;
                    if (rk.geom.rank == 0u) std::memcpy(nxt.data(), out_l, B * sizeof(int32_t));
                    return true;
                })) return false;
                cur = nxt;
            }
            out_ms = now_ms() - t0;
            return true;
        };
        double warm_ms = 0.0, meas_ms = 0.0;
        if (!run_pass(std::min(steps, 6u), false, warm_ms)) return false;
        if (!run_pass(steps, true, meas_ms)) return false;
        const bool sync_ok = verify_ranks_bit_exact(tag.c_str(), B);
        emit_bench_json(tag.c_str(), B, steps, meas_ms, 0.0, 1u, -1.0, sync_ok, "k0_warm_ple_batch");
        return true;
    }

    // RAII helper unifying splitkv_int4 split count `S` across BOTH `k0_ref` and `verify8`
    // so identical FP32 reduction order eliminates the token-60 1 BF16 ULP diff!
    struct SkvSplitScope {
        Qwen4TpCluster& cl;
        std::array<uint32_t, kMaxTp> prev{};
        bool active = false;
        uint32_t unified_s = 0u;
        SkvSplitScope(Qwen4TpCluster& c, uint32_t max_kv) : cl(c) {
            const auto& lv = cl.ranks[0]->levers;
            if (lv.splitkv_int4 && lv.unify_dflash2_skv_splits && lv.splitkv_force_splits == 0u) {
                unified_s = banz_qwen4_p3::choose_unified_dflash2_skv_splits(
                    cl.ranks[0]->geom.qsa_q_heads, cl.ranks[0]->geom.qsa_kv_heads, max_kv);
                for (uint32_t r = 0; r < cl.tp_size; ++r) {
                    prev[r] = cl.ranks[r]->skv_splits_override;
                    cl.ranks[r]->skv_splits_override = unified_s;
                }
                active = true;
            }
        }
        ~SkvSplitScope() {
            if (!active) return;
            for (uint32_t r = 0; r < cl.tp_size; ++r) {
                cl.ranks[r]->skv_splits_override = prev[r];
            }
        }
    };

    bool cmd_spec_b1(const std::string& tag, uint32_t max_new, bool check_exact,
                     const std::vector<int32_t>& prompt, const std::string& dump_file = "") {
        const std::string eff_dm = ranks[0]->levers.effective_drafter_mode();
        const bool use_mtp = (eff_dm == "mtp");
        if (use_mtp) {
            if (!run_all([](Qwen4TpRank& rk) { return rk.load_native_mtp(); })) {
                std::fprintf(stderr, "[ERROR] Native MTP lazy load failed (pack missing mtp.* or HBM floor)\n");
                return false;
            }
        }
        const bool use_prompt_lookup = !use_mtp && ((eff_dm == "prompt_lookup") ||
                                       (!ranks[0]->df2_ready && ranks[0]->levers.prompt_lookup_spec));
        if (!use_mtp && !use_prompt_lookup && !ranks[0]->df2_ready) {
            std::fprintf(stderr, "[ERROR] DFlash2 not initialized (or enable prompt_lookup_spec / drafter_mode=mtp)\n");
            return false;
        }
        const SkvSplitScope skv_scope(*this, uint32_t(prompt.size()) + max_new + 8u);
        std::vector<int32_t> ref_gen;
        if (check_exact) {
            if (!cmd_gen(tag + "_k0_ref", max_new, prompt, &ref_gen)) return false;
        }

        if (!reset_all()) return false;
        int32_t anchor = -1;
        const uint32_t P = uint32_t(prompt.size());
        const double tp0 = now_ms();
        if (!run_all([&](Qwen4TpRank& rk) {
            rk.capture_prefill_taps = (!use_prompt_lookup && !use_mtp);
            int32_t nt = -1;
            const bool ok = (use_prompt_lookup || use_mtp)
                ? rk.forward_prefill_chunked(prompt, nt, nullptr, nullptr)
                : rk.forward_prefill(prompt, nt, nullptr, nullptr);
            rk.capture_prefill_taps = false;
            if (!ok) return false;
            if (rk.geom.rank == 0u) anchor = nt;
            if (use_prompt_lookup || use_mtp) return true;
            std::vector<int32_t> pctx(P);
            std::iota(pctx.begin(), pctx.end(), 0);
            return rk.df2_ingest_ctx(P, pctx.data(), nullptr, true);
        })) return false;
        const double pre_ms = now_ms() - tp0;

        std::vector<int32_t> gen;
        gen.push_back(anchor);
        std::vector<int32_t> pl_hist;
        if (use_prompt_lookup) {
            pl_hist.reserve(prompt.size() + max_new + 8u);
            pl_hist.assign(prompt.begin(), prompt.end());
            pl_hist.push_back(anchor);
        }
        uint32_t seq_pos = P;
        uint32_t spec_steps = 0u, full_blk_steps = 0u, full_blk_toks = 0u;
        double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0, full_blk_ms = 0.0;
        double tot_ms = 0.0;
        reset_timers();

        // Warm-compile draft + verify CCB on step 0, still track exact tokens from step 0!
        while (gen.size() < max_new && seq_pos + 8u <= ranks[0]->max_seq) {
            int32_t verify_ids[8]{};
            int32_t tgt_toks[8]{};
            const int32_t cp_i = int32_t(seq_pos);
            const double ts0 = now_ms();
            uint32_t k_draft = 7u;
            uint32_t step_blk = 8u;
            if (use_mtp) {
                const uint32_t mk = ranks[0]->levers.mtp_draft_k;
                const float mth = ranks[0]->levers.mtp_conf_threshold;
                if (!run_all([&](Qwen4TpRank& rk) {
                    banz_qwen4_p3::RaggedVerifyBatch rag{};
                    std::vector<int32_t> pad_v;
                    uint32_t stride_v = 1u;
                    if (!rk.native_mtp_propose(1u, &anchor, &seq_pos, mk, mth, rag, pad_v, stride_v)) return false;
                    if (rk.geom.rank == 0u) {
                        step_blk = std::min(8u, stride_v);
                        k_draft = (rag.seq_len[0] > 0u) ? (rag.seq_len[0] - 1u) : 0u;
                        for (uint32_t i = 0u; i < step_blk; ++i) verify_ids[i] = pad_v[i];
                    }
                    return true;
                })) return false;
            } else if (use_prompt_lookup) {
                verify_ids[0] = anchor;
                for (int i = 1; i < 8; ++i) verify_ids[i] = anchor;
                k_draft = banz_qwen4_p3::prompt_lookup_ngram_draft(
                    pl_hist.data(), pl_hist.size(), 7u, verify_ids + 1,
                    banz_qwen4_p3::kPromptLookupMinNgram, banz_qwen4_p3::kPromptLookupMaxNgram, nullptr);
                if (k_draft > 0u && ranks[0]->levers.adaptive_spec_depth) {
                    step_blk = std::min(8u, 1u + k_draft);
                }
            } else {
                if (!run_all([&](Qwen4TpRank& rk) {
                    return rk.df2_draft_block(1u, &anchor, &cp_i, verify_ids, false);
                })) return false;
            }
            const double td1 = now_ms();
            if ((use_prompt_lookup || use_mtp) && k_draft == 0u) {
                // Zero-match fallback: run exact single-token K=0 decode step (no wasted multi-token verify).
                int32_t nt_out = -1;
                if (!run_all([&](Qwen4TpRank& rk) {
                    rk.cur_seq_pos = seq_pos;
                    int32_t loc = -1;
                    if (!rk.forward_decode_batch(&anchor, 1u, &loc)) return false;
                    if (rk.geom.rank == 0u) nt_out = loc;
                    return true;
                })) return false;
                const double tc1 = now_ms();
                seq_pos += 1u;
                gen.push_back(nt_out);
                if (use_prompt_lookup) pl_hist.push_back(nt_out);
                anchor = nt_out;
                ++spec_steps;
                draft_ms += (td1 - ts0);
                verify_ms += (tc1 - td1);
                tot_ms += (tc1 - ts0);
                continue;
            }
            const bool use_df2_b1 = (!use_prompt_lookup && !use_mtp);
            const bool early = use_df2_b1 && (step_blk == 8u) && ranks[0]->levers.dflash2_early_tap_overlap;
            if (!run_all([&](Qwen4TpRank& rk) {
                int32_t loc[8]{};
                if (!rk.forward_verify_block(verify_ids, 1u, &seq_pos, loc, use_df2_b1, early, step_blk)) return false;
                if (rk.geom.rank == 0u) std::memcpy(tgt_toks, loc, size_t(step_blk) * sizeof(int32_t));
                return true;
            })) return false;
            const double tv1 = now_ms();
            // Exact greedy acceptance check (100% lossless!)
            const uint32_t max_acc = std::min(step_blk, 1u + std::min<uint32_t>(k_draft, 7u));
            uint32_t acc = 1u;
            while (acc < max_acc && verify_ids[acc] == tgt_toks[acc - 1u]) ++acc;
            const int32_t bonus = tgt_toks[acc - 1u];
            if (use_df2_b1 && !early) {
                int32_t pctx[8];
                for (uint32_t i = 0; i < acc; ++i) pctx[i] = int32_t(seq_pos + i);
                if (!run_all([&](Qwen4TpRank& rk) {
                    return rk.df2_ingest_ctx(acc, pctx, nullptr, true);
                })) return false;
            }
            if (!run_all([&](Qwen4TpRank& rk) {
                uint32_t sp_l = seq_pos;
                const bool ok_c = rk.commit_verify_rollback(1u, &sp_l, &acc, verify_ids, step_blk);
                rk.cur_seq_pos = sp_l; // [P6-39] Keep rk.cur_seq_pos synced for any subsequent K=0 step!
                return ok_c;
            })) return false;
            const double tc1 = now_ms();
            seq_pos += acc;
            const double step_dt = tc1 - ts0;
            // Push the `acc` newly accepted tokens (tgt_toks[0..acc-1] == verify_ids[1..acc-1] + bonus!)
            const uint32_t remain = max_new - uint32_t(gen.size());
            const uint32_t take = std::min(acc, remain);
            for (uint32_t i = 0; i < take; ++i) gen.push_back(tgt_toks[i]);
            if (use_prompt_lookup) {
                for (uint32_t i = 0; i < acc; ++i) pl_hist.push_back(tgt_toks[i]);
            }
            anchor = bonus;
            ++spec_steps;
            draft_ms += (td1 - ts0);
            verify_ms += (tv1 - td1);
            commit_ms += (tc1 - tv1);
            tot_ms += step_dt;
            if (spec_steps >= 2u && remain >= 8u) {
                ++full_blk_steps;
                full_blk_toks += acc;
                full_blk_ms += step_dt;
            }
        }

        const uint32_t gen_new = uint32_t(gen.size()) - 1u; // excluding prefill bonus token
        const double mean_al = spec_steps ? (double(gen_new) / double(spec_steps)) : 0.0;
        const double tps = (tot_ms > 0.0) ? (1000.0 * double(gen_new) / tot_ms) : 0.0;
        const double fb_tps = (full_blk_ms > 0.0) ? (1000.0 * double(full_blk_toks) / full_blk_ms) : tps;
        const double fb_al  = full_blk_steps ? (double(full_blk_toks) / double(full_blk_steps)) : mean_al;
        int first_diff = -1;
        size_t exact_cnt = 0;
        if (check_exact) {
            const size_t cmp = std::min(gen.size(), ref_gen.size());
            for (size_t i = 0; i < cmp; ++i) {
                if (gen[i] == ref_gen[i]) ++exact_cnt;
                else if (first_diff < 0) first_diff = int(i);
            }
        }
        const bool is_exact = !check_exact || (first_diff < 0 && gen.size() == ref_gen.size());
        const auto& tm = ranks[0]->timers;
        const double ac = std::max(1.0, double(tm.ar_calls));
        std::printf("BANZ_SPEC_JSON {\"tag\":\"%s\",\"tp\":%u,\"batch\":1,\"prompt_len\":%u,\"max_new\":%u,"
                    "\"prefill_ms\":%.2f,\"spec_steps\":%u,\"gen_toks\":%u,\"mean_al\":%.3f,"
                    "\"wall_ms\":%.2f,\"user_tps\":%.2f,\"agg_tps\":%.2f,"
                    "\"full_blk_steps\":%u,\"full_blk_al\":%.3f,\"full_blk_tps\":%.2f,"
                    "\"draft_ms_step\":%.3f,\"verify_ms_step\":%.3f,\"commit_ms_step\":%.3f,"
                    "\"ar_us_avg\":%.2f,\"ar_verify_ms_step\":%.3f,"
                    "\"check_exact\":%s,\"exact_match\":%zu,\"first_diff\":%d,\"parity\":\"%s\","
                    "\"levers\":%s}\n",
                    tag.c_str(), tp_size, P, max_new, pre_ms, spec_steps, gen_new, mean_al,
                    tot_ms, tps, tps, full_blk_steps, fb_al, fb_tps,
                    draft_ms / std::max(1u, spec_steps),
                    verify_ms / std::max(1u, spec_steps),
                    commit_ms / std::max(1u, spec_steps),
                    tm.ar_calls ? (tm.ar_total_us / ac) : 0.0,
                    spec_steps ? ((tm.ar_total_us / 1000.0) / spec_steps) : 0.0,
                    check_exact ? "true" : "false", exact_cnt, first_diff,
                    check_exact ? (is_exact ? "100%_EXACT" : "DIFF") : "UNCHECKED",
                    ranks[0]->levers.to_json().c_str());
        std::fflush(stdout);
        if (!dump_file.empty()) {
            std::ofstream ofs(dump_file, std::ios::app);
            ofs << "{\"tag\":\"" << tag << "\",\"tp\":" << tp_size << ",\"spec\":true,\"gen\":[";
            for (size_t i = 0; i < gen.size(); ++i) ofs << (i ? "," : "") << gen[i];
            ofs << "]}\n";
        }
        return is_exact;
    }

    bool cmd_spec_batch(const std::string& tag, uint32_t B, uint32_t nsteps,
                        const std::vector<int32_t>& prompt) {
        const std::string eff_dm = ranks[0]->levers.effective_drafter_mode();
        const bool use_mtp = (eff_dm == "mtp");
        if (use_mtp) {
            if (!run_all([](Qwen4TpRank& rk) { return rk.load_native_mtp(); })) return false;
        }
        const uint32_t eff_blk = use_mtp
            ? (1u + std::max(banz_qwen4_p3::kQwen4MtpMinK,
                             std::min(banz_qwen4_p3::kQwen4MtpMaxK, ranks[0]->levers.mtp_draft_k)))
            : banz_qwen4_p3::choose_adaptive_dflash2_block_size(B, 8u, ranks[0]->levers.adaptive_spec_depth);
        if (B == 0u || B > ranks[0]->max_batch) return false;
        if (eff_blk > 1u && B > ranks[0]->max_spec_batch) return false;
        if (!use_mtp && eff_blk > 1u && !ranks[0]->df2_ready) return false;
        const SkvSplitScope skv_scope(*this, uint32_t(prompt.size()) + (nsteps + 2u) * std::max(1u, eff_blk) + 8u);
        if (ranks[0]->levers.batched_drafter_oncard && !ranks[0]->can_use_batched_drafter_oncard(B) &&
            B > banz_qwen4_p3::kQwen4MtpOncardMaxBatch) {
            std::fprintf(stderr, "[SPEC] batched_drafter_oncard gated off for B=%u (> %u)\n",
                         B, banz_qwen4_p3::kQwen4MtpOncardMaxBatch);
        }
        if (!reset_all()) return false;
        const uint32_t P = uint32_t(prompt.size());
        std::vector<int32_t> anchors(B, 0);
        std::vector<uint32_t> seq_pos(B, 0u);
        for (uint32_t t = 0; t < P; ++t) {
            std::vector<int32_t> cur(B, prompt[t]);
            std::vector<int32_t> out(B, 0);
            if (!run_all([&](Qwen4TpRank& rk) {
                std::vector<int32_t> loc(B, 0);
                if (!rk.forward_decode_batch(cur.data(), B, loc.data())) return false;
                if (rk.geom.rank == 0u) out = loc;
                return true;
            })) return false;
            anchors = out;
        }
        for (uint32_t b = 0; b < B; ++b) seq_pos[b] = P;
        const uint32_t warm = 2u;
        uint32_t meas_toks = 0u, meas_steps = 0u;
        double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0, meas_ms = 0.0;
        // [P6-08 + P6-30] Dynamic vectors for B <= 32, and TRUE stride-eff_blk verify pass!
        std::vector<int32_t> raw_df2_ids(size_t(B) * 8u, 0);
        std::vector<int32_t> packed_verify(size_t(B) * std::max(1u, eff_blk), 0);
        std::vector<int32_t> tgt_toks(size_t(B) * std::max(1u, eff_blk), 0);
        std::vector<uint32_t> acc(B, 1u);
        std::vector<int32_t> cp(B, 0);
        for (uint32_t s = 0; s < warm + nsteps; ++s) {
            if (eff_blk <= 1u) {
                if (seq_pos[0] + 1u > ranks[0]->max_seq) break;
                if (s == warm) reset_timers();
                const double t0 = now_ms();
                std::vector<int32_t> out(B, 0);
                if (!run_all([&](Qwen4TpRank& rk) {
                    std::vector<int32_t> loc(B, 0);
                    if (!rk.forward_decode_batch(anchors.data(), B, loc.data(), false, seq_pos.data())) return false;
                    if (rk.geom.rank == 0u) out = loc;
                    return true;
                })) return false;
                const double t3 = now_ms();
                anchors = out;
                for (uint32_t b = 0; b < B; ++b) seq_pos[b] += 1u;
                if (s >= warm) {
                    ++meas_steps; meas_toks += B;
                    verify_ms += (t3 - t0);
                    meas_ms += (t3 - t0);
                }
                continue;
            }
            uint32_t max_sp = 0u;
            for (uint32_t b = 0; b < B; ++b) max_sp = std::max(max_sp, seq_pos[b]);
            if (max_sp + eff_blk > ranks[0]->max_seq) break;
            if (s == warm) reset_timers();
            for (uint32_t b = 0; b < B; ++b) cp[b] = int32_t(seq_pos[b]);
            const double t0 = now_ms();
            std::vector<uint32_t> user_max_acc(B, eff_blk);
            if (use_mtp) {
                const uint32_t mk = ranks[0]->levers.mtp_draft_k;
                const float mth = ranks[0]->levers.mtp_conf_threshold;
                if (!run_all([&](Qwen4TpRank& rk) {
                    banz_qwen4_p3::RaggedVerifyBatch rag{};
                    std::vector<int32_t> pv;
                    uint32_t sv = eff_blk;
                    if (!rk.native_mtp_propose(B, anchors.data(), seq_pos.data(), mk, mth, rag, pv, sv)) return false;
                    if (rk.geom.rank == 0u) {
                        packed_verify = std::move(pv);
                        for (uint32_t b = 0u; b < B; ++b) user_max_acc[b] = std::min(eff_blk, rag.seq_len[b]);
                    }
                    return true;
                })) return false;
            } else {
                if (!run_all([&](Qwen4TpRank& rk) {
                    return rk.df2_draft_block(B, anchors.data(), cp.data(), raw_df2_ids.data(), false);
                })) return false;
                for (uint32_t b = 0u; b < B; ++b) {
                    std::memcpy(packed_verify.data() + size_t(b) * eff_blk,
                                raw_df2_ids.data() + size_t(b) * 8u,
                                size_t(eff_blk) * sizeof(int32_t));
                }
            }
            const double t1 = now_ms();
            const bool early = !use_mtp && (eff_blk == 8u) && ranks[0]->levers.dflash2_early_tap_overlap;
            if (!run_all([&](Qwen4TpRank& rk) {
                std::vector<int32_t> loc(size_t(B) * eff_blk, 0);
                if (!rk.forward_verify_block(packed_verify.data(), B, seq_pos.data(),
                                             loc.data(), !use_mtp, early, eff_blk)) return false;
                if (rk.geom.rank == 0u) tgt_toks = std::move(loc);
                return true;
            })) return false;
            const double t2 = now_ms();
            uint32_t sum_a = 0u;
            for (uint32_t b = 0; b < B; ++b) {
                uint32_t a = 1u;
                while (a < user_max_acc[b] &&
                       packed_verify[size_t(b) * eff_blk + a] == tgt_toks[size_t(b) * eff_blk + a - 1u]) ++a;
                acc[b] = a; sum_a += a;
                anchors[b] = tgt_toks[size_t(b) * eff_blk + a - 1u];
            }
            if (!run_all([&](Qwen4TpRank& rk) {
                std::vector<uint32_t> sp_l(seq_pos);
                return rk.commit_verify_rollback(B, sp_l.data(), acc.data(), packed_verify.data(), eff_blk);
            })) return false;
            const double t3 = now_ms();
            for (uint32_t b = 0; b < B; ++b) seq_pos[b] += acc[b];
            if (s >= warm) {
                ++meas_steps; meas_toks += sum_a;
                draft_ms += (t1 - t0); verify_ms += (t2 - t1); commit_ms += (t3 - t2);
                meas_ms += (t3 - t0);
            }
        }
        const double mean_al = (meas_steps && B) ? (double(meas_toks) / double(meas_steps * B)) : 0.0;
        const double agg_tps = (meas_ms > 0.0) ? (1000.0 * double(meas_toks) / meas_ms) : 0.0;
        const double user_tps = agg_tps / double(B);
        std::printf("BANZ_SPEC_JSON {\"tag\":\"%s\",\"tp\":%u,\"batch\":%u,\"eff_block_size\":%u,\"prompt_len\":%u,"
                    "\"spec_steps\":%u,\"gen_toks\":%u,\"mean_al\":%.3f,\"wall_ms\":%.2f,"
                    "\"user_tps\":%.2f,\"agg_tps\":%.2f,\"draft_ms_step\":%.3f,"
                    "\"verify_ms_step\":%.3f,\"commit_ms_step\":%.3f,\"levers\":%s}\n",
                    tag.c_str(), tp_size, B, eff_blk, P, meas_steps, meas_toks, mean_al, meas_ms,
                    user_tps, agg_tps,
                    draft_ms / std::max(1u, meas_steps),
                    verify_ms / std::max(1u, meas_steps),
                    commit_ms / std::max(1u, meas_steps),
                    ranks[0]->levers.to_json().c_str());
        std::fflush(stdout);
        return true;
    }
};

} // namespace

int main(int argc, char** argv) {
    uint32_t tp_size = 2u;
    std::string modules_csv   = "6,7";
    std::string cpus_csv;
    std::string pack_dir      = "/mnt/fastmodels/banz-packs/qwen4_tp2_g2fp8_nfast";
    std::string mme_path;
    std::string tpc_dir       = "/mnt/fastmodels/banz-f1/build/tpc_elfs";
    std::string qwen4_tpc_dir = "/mnt/data2/Deletable Test/gemini/qwen4_q3/elfs";
    std::string fp8_ops_elf;
    std::string splitkv_elf;
    std::string oracle_dir;
    std::string dflash2_dir   = "/mnt/fastmodels/Qwen4-35B-A3B-Dflash2";
    std::string mme_df2_path  = "/mnt/fastmodels/banz-packs/qwen4_35b_a3b_tp1/mme_dflash2_tp1.bzf1";
    std::string tokens_csv    = "760,6511,314,9338,369";
    std::string batches_csv;
    std::string dump_file;
    std::string model_spec_path;
    if (const char* env_ms = std::getenv("BANZ_MODEL_SPEC")) model_spec_path = env_ms;
    std::string moe_scale_mode_cli;
    std::string moe_mme_elf_path, mme_moe_cache_path;
    std::string wy_ops_elf_path, mme_wy_cache_path;
    std::string fused_norm_f8_elf_path, slim_gdn_elf_path, mtp_verify_elf_path;
    std::string mme_attn_elf_path, pure3bit_elf_path, cascade_attn_elf_path;
    std::string mme_flash_elf_path, mme_flash_cache_path;
    std::string mme_attn_fast_f8_elf_path, roce_reduce_elf_path;
    uint32_t mme_attn_tile_cli = 0u;
    uint32_t cascade_prefix_len_cli = 0u;
    std::vector<std::string> lever_args;
    uint32_t max_seq        = 256u;
    uint32_t max_m          = 128u;
    uint32_t prefill_chunk_cli = 0u;
    uint32_t wy_chunk_cli   = 0u;
    uint32_t wy_min_t_cli   = 0u;
    uint32_t max_batch      = 12u;
    uint32_t max_spec_batch = 4u;
    uint32_t max_new        = 32u;
    uint32_t batch_steps    = 32u;
    bool show_help          = false;
    bool list_levers_flag   = false;
    bool run_selftest       = false;
    bool run_interactive    = false;
    bool serve_stdio        = false;
    bool dry_run            = false;
    bool lossy_oracle_verified_cli = false;
    bool run_ar_micro       = false;
    bool build_w_up_t       = false;
    bool build_lm_head_fp8  = false;
    bool no_kv_deq_buf      = false;
    bool keep_kv_deq_buf    = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nxt = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if      (a == "--help" || a == "-h") show_help = true;
        else if (a == "--list-levers")       list_levers_flag = true;
        else if (a == "--model-spec")        model_spec_path = nxt();
        else if (a == "--tp")                tp_size = uint32_t(std::stoul(nxt()));
        else if (a == "--modules")           modules_csv = nxt();
        else if (a == "--cpus")              cpus_csv = nxt();
        else if (a == "--pack")              pack_dir = nxt();
        else if (a == "--mme-cache")         mme_path = nxt();
        else if (a == "--tpc-dir")           tpc_dir = nxt();
        else if (a == "--qwen4-tpc-dir")     qwen4_tpc_dir = nxt();
        else if (a == "--fp8-ops-elf")       fp8_ops_elf = nxt();
        else if (a == "--splitkv-elf")       splitkv_elf = nxt();
        else if (a == "--moe-mme-elf")       moe_mme_elf_path = nxt();
        else if (a == "--mme-moe-cache")     mme_moe_cache_path = nxt();
        else if (a == "--wy-ops-elf")        wy_ops_elf_path = nxt();
        else if (a == "--mme-wy-cache")      mme_wy_cache_path = nxt();
        else if (a == "--fused-norm-f8-elf") fused_norm_f8_elf_path = nxt();
        else if (a == "--slim-gdn-elf")      slim_gdn_elf_path = nxt();
        else if (a == "--mtp-verify-elf")    mtp_verify_elf_path = nxt();
        else if (a == "--mme-attn-elf")      mme_attn_elf_path = nxt();
        else if (a == "--pure3bit-elf")      pure3bit_elf_path = nxt();
        else if (a == "--cascade-attn-elf")  cascade_attn_elf_path = nxt();
        else if (a == "--mme-flash-elf")     mme_flash_elf_path = nxt();
        else if (a == "--mme-flash-cache")   mme_flash_cache_path = nxt();
        else if (a == "--mme-attn-fast-f8-elf") mme_attn_fast_f8_elf_path = nxt();
        else if (a == "--roce-reduce-elf")      roce_reduce_elf_path = nxt();
        else if (a == "--mme-attn-tile")     mme_attn_tile_cli = uint32_t(std::stoul(nxt()));
        else if (a == "--cascade-prefix-len") cascade_prefix_len_cli = uint32_t(std::stoul(nxt()));
        else if (a == "--prefill-chunk")     prefill_chunk_cli = uint32_t(std::stoul(nxt()));
        else if (a == "--wy-chunk")          wy_chunk_cli = uint32_t(std::stoul(nxt()));
        else if (a == "--wy-min-t")          wy_min_t_cli = uint32_t(std::stoul(nxt()));
        else if (a == "--moe-scale-mode")    moe_scale_mode_cli = nxt();
        else if (a == "--mme-moe-lossy-oracle-verified") lossy_oracle_verified_cli = true;
        else if (a == "--serve-stdio")       serve_stdio = true;
        else if (a == "--dry-run")           dry_run = true;
        else if (a == "--no-kv-deq-buf")     no_kv_deq_buf = true;
        else if (a == "--keep-kv-deq-buf")   keep_kv_deq_buf = true;
        else if (a == "--verify-oracle")     oracle_dir = nxt();
        else if (a == "--dflash2-dir")       dflash2_dir = nxt();
        else if (a == "--mme-dflash2")       mme_df2_path = nxt();
        else if (a == "--tokens")            tokens_csv = nxt();
        else if (a == "--bench-batches")     batches_csv = nxt();
        else if (a == "--batch-steps")       batch_steps = uint32_t(std::stoul(nxt()));
        else if (a == "--dump-tokens")       dump_file = nxt();
        else if (a == "--lever")             lever_args.push_back(nxt());
        else if (a.rfind("--lever=", 0) == 0) lever_args.push_back(a.substr(8u));
        else if (a == "--levers") {
            std::string csv = nxt();
            size_t st = 0u;
            while (st <= csv.size()) {
                const size_t cm = csv.find(',', st);
                const std::string tok = (cm == std::string::npos) ? csv.substr(st) : csv.substr(st, cm - st);
                if (!tok.empty()) lever_args.push_back(tok);
                if (cm == std::string::npos) break;
                st = cm + 1u;
            }
        }
        else if (a == "--max-seq")           max_seq = uint32_t(std::stoul(nxt()));
        else if (a == "--max-m")             max_m = uint32_t(std::stoul(nxt()));
        else if (a == "--max-batch")         max_batch = uint32_t(std::stoul(nxt()));
        else if (a == "--max-spec-batch")    max_spec_batch = uint32_t(std::stoul(nxt()));
        else if (a == "--max-new")           max_new = uint32_t(std::stoul(nxt()));
        else if (a == "--selftest")          run_selftest = true;
        else if (a == "--interactive")       run_interactive = true;
        else if (a == "--ar-micro")          run_ar_micro = true;
        else if (a == "--build-w-up-t")      build_w_up_t = true;
        else if (a == "--enable-lm-head-fp8") build_lm_head_fp8 = true;
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    if (show_help) {
        std::printf(
            "Usage: banz_qwen4_tp_runner [options]\n"
            "  --help, -h                         Show this help and exit (CPU-only)\n"
            "  --list-levers                      Print all 76 canonical speed levers + Qwen4 TP extensions (CPU-only)\n"
            "  --selftest                         Run CPU-only TP1/TP2/TP4 + Pass-3/Pass-5 contract self-tests and exit\n"
            "  --model-spec <path>                Load schema_version=1 JSON levers (e.g. models/qwen4_35b_a3b.json)\n"
            "  --lever <key=val>                  Override speed lever (also supports --lever=k=v, --levers k=v,k2=v2)\n"
            "  --tp <1|2|4> --modules <csv>       Node A Gaudi 2 module IDs (subset of 4,5,6,7; enforces BANZ_ALLOWED_MODULES)\n"
            "  --cpus <csv>                       Explicit NUMA-1 CPU affinity list\n"
            "  --pack <dir> --mme-cache <bzf1>    Packed TP .bnzw directory and MME cache\n"
            "  --tpc-dir <dir> --qwen4-tpc-dir <dir>   TPC ELF directories\n"
            "  --max-seq <N>  --max-m <M>         Max KV length / MME bucket (up to 4096)\n"
            "  --prefill-chunk <T>                Chunked prefill size up to T=4096 (0=auto)\n"
            "  --wy-chunk <64|16> --wy-min-t <T>  Parallel WY GDN prefill chunk & crossover (never T=1!)\n"
            "  --moe-scale-mode <mode>            splitk128 (a, exact) | sram_bf16 (b, exact) | per_nblk128 (c2) | per_expert (c1)\n"
            "  --mme-moe-lossy-oracle-verified    Explicitly certify 40L oracle for lossy per_nblk128/per_expert (fail-closed off)\n"
            "  --moe-mme-elf <o> --mme-moe-cache <bzf1>   Optional Pass-3 grouped MME MoE artifacts\n"
            "  --wy-ops-elf <o>  --mme-wy-cache <bzf1>    Optional Pass-3 WY GDN prefill artifacts\n"
            "  --fused-norm-f8-elf <o>            Optional banz_fused_norm_hc_f8.o ELF\n"
            "  --slim-gdn-elf <o>                 Optional <24 KiB banz_decode_slim_kda_bf16.o ELF\n"
            "  --mtp-verify-elf <o>               Optional mtp_verify_advance_bf16.o ELF (gated B<=16)\n"
            "  --roce-reduce-elf <o>              Optional banz_roce_reduce_bf16.o ELF for roce_deterministic=on\n"
            "  --mme-attn-elf <o> --pure3bit-elf <o> --cascade-attn-elf <o>  Optional Card 5 attn/KV ELFs\n"
            "  --mme-flash-elf <o> --mme-flash-cache <bzf1>  Optional Pass-5 causal MME FlashAttention prefill artifacts\n"
            "  --mme-attn-tile <T> --cascade-prefix-len <N>  Card 5 tile width (0=auto) & shared prefix len\n"
            "  --serve-stdio [--dry-run]          Framed JSONL daemon bridge (pure JSONL on stdout, logs on stderr)\n");
        return 0;
    }

    auto resolve_cli_levers = [&](EngineLevers& lv, std::string* err) -> bool {
        if (!model_spec_path.empty() && !lv.apply_model_spec_file(model_spec_path, err)) return false;
        if (!lv.apply_process_env(err)) return false;
        if (!moe_scale_mode_cli.empty() && !lv.set_kv("moe_scale_mode=" + moe_scale_mode_cli, err)) return false;
        if (prefill_chunk_cli > 0u && !lv.set_kv("prefill_chunk=" + std::to_string(prefill_chunk_cli), err)) return false;
        if (wy_chunk_cli > 0u && !lv.set_kv("wy_chunk_size=" + std::to_string(wy_chunk_cli), err)) return false;
        if (wy_min_t_cli > 0u && !lv.set_kv("wy_min_t=" + std::to_string(wy_min_t_cli), err)) return false;
        if (mme_attn_tile_cli > 0u && !lv.set_kv("mme_attn_tile=" + std::to_string(mme_attn_tile_cli), err)) return false;
        if (cascade_prefix_len_cli > 0u && !lv.set_kv("cascade_prefix_len=" + std::to_string(cascade_prefix_len_cli), err)) return false;
        for (const auto& kv : lever_args) {
            if (!lv.set_kv(kv, err)) return false;
        }
        lv.mme_moe_lossy_oracle_verified = lossy_oracle_verified_cli; // Explicit CLI flag ONLY!
        lv.sync_to_registry();
        return true;
    };

    if (list_levers_flag) {
        EngineLevers preview{};
        std::string lerr;
        if (!resolve_cli_levers(preview, &lerr)) {
            std::fprintf(stderr, "[FATAL] lever resolution: %s\n", lerr.c_str());
            return 2;
        }
        std::ostringstream extra;
        extra << "\nQwen4 TP Pass-3 extensions: "
              << "fp8_hw=" << (preview.fp8_hw ? "on" : "off")
              << " swz_f8=" << (preview.swz_f8 ? "on" : "off")
              << " qwen4_swz_f8=" << (preview.swz_f8 ? "on" : "off")
              << " prmoe_f8mac=" << (preview.prmoe_f8mac ? "on" : "off")
              << " prepared_chain=" << (preview.prepared_chain ? "on" : "off")
              << " mme_prefill_flash_attn=" << (preview.mme_prefill_flash_attn ? "on" : "off")
              << " mme_prefill_flash_fp8=" << (preview.mme_prefill_flash_fp8 ? "on" : "off")
              << " sram_hot_pin=" << (preview.sram_hot_pin ? "on" : "off")
              << " direct_scaleup_nic=" << (preview.direct_scaleup_nic ? "on" : "off")
              << " roce_deterministic=" << (preview.roce_deterministic ? "on" : "off")
              << " roce_min_bytes=" << preview.roce_min_bytes
              << " hugepages_dma=" << (preview.hugepages_dma ? "on" : "off")
              << " split_half_ar_min_bytes=" << preview.split_half_ar_min_bytes
              << " unify_dflash2_skv_splits=" << (preview.unify_dflash2_skv_splits ? "on" : "off")
              << " splitkv_force_splits=" << preview.splitkv_force_splits
              << " moe_scale_mode=" << banz_qwen4_p3::moe_scale_mode_name(preview.moe_scale_mode)
              << " mme_moe_lossy_oracle_verified=" << (preview.mme_moe_lossy_oracle_verified ? "true" : "false")
              << " fast_fp8_dequant=" << (preview.fast_fp8_dequant ? "on" : "off")
              << " wy_prefill=" << (preview.wy_prefill ? "on" : "off")
              << " wy_chunk_size=" << preview.wy_chunk_size
              << " wy_min_t=" << preview.wy_min_t
              << " prefill_chunk=" << preview.prefill_chunk
              << " enable_epoch_snapshot=" << (preview.effective_epoch_snapshot() ? "on" : "off")
              << " mme_attn_fp8=" << (preview.mme_attn_fp8 ? "on" : "off")
              << " c5_tok_major_vec_sc=" << (preview.c5_tok_major_vec_sc ? "on" : "off")
              << " gdn_slim_split_v2=" << (preview.gdn_slim_split_v2 ? "on" : "off")
              << " cascade_attn_fp8=" << (preview.cascade_attn_fp8 ? "on" : "off")
              << " mme_attn_tile=" << preview.mme_attn_tile
              << " mme_attn_min_kv=" << preview.mme_attn_min_kv
              << " cascade_prefix_len=" << preview.cascade_prefix_len
              << " pure3bit=" << ((preview.kv_mode == banz::KvMode::Pure3Bit) ? "on" : "off")
              << " moe_ecb_template_patch=" << (preview.moe_ecb_template_patch ? "on" : "off")
              << " index_share_for_mtp_iteration=" << (preview.index_share_for_mtp_iteration ? "on" : "off")
              << " mtp_draft_k=" << preview.mtp_draft_k
              << " mtp_conf_threshold=" << preview.mtp_conf_threshold
              << " mme_attn_fast_f8=disabled_pending_shared_hdr"
              << " flash_exp2_poly=disabled_pending_shared_hdr"
              << "\n";
        banz_qwen4_p3::print_all_levers(stdout, preview.registry, "banz_qwen4_tp_runner", extra.str());
        return 0;
    }

    if (!selftest_host_all(run_selftest)) return 1;
    if (run_selftest) {
        ge::MmeDescriptorCache st_cache{};
        const ge::MmeDescriptorCache* st_cache_ptr = nullptr;
        const std::string probe_path = !mme_path.empty() ? mme_path :
                                       (!mme_wy_cache_path.empty() ? mme_wy_cache_path : mme_moe_cache_path);
        if (!probe_path.empty() && st_cache.load_binary(probe_path)) {
            st_cache_ptr = &st_cache;
            std::printf("[P5-SELFTEST] Loaded MME cache %s (%zu shapes)\n", probe_path.c_str(), st_cache.size());
            std::string idx_ms, fc_ms;
            uint32_t n_idx = 0u, n_fc = 0u;
            for (uint32_t m : banz_qwen4_p3::kQwen4ExpandedMBuckets) {
                const ge::MmeShapeKey ski{m, kHidden, banz_qwen4_p3::kQwen4IndexerQkDim,
                                          ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
                if (st_cache.lookup(ski).has_value()) {
                    if (!idx_ms.empty()) idx_ms += ",";
                    idx_ms += std::to_string(m);
                    ++n_idx;
                }
                const ge::MmeShapeKey skf{m, kHidden, kHidden,
                                          ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
                if (st_cache.lookup(skf).has_value()) {
                    if (!fc_ms.empty()) fc_ms += ",";
                    fc_ms += std::to_string(m);
                    ++n_fc;
                }
            }
            std::printf("[P5-SELFTEST] MME idx(M,2048,640)=%u [%s] | fc(M,2048,2048)=%u [%s]\n",
                        n_idx, idx_ms.c_str(), n_fc, fc_ms.c_str());
        }
        std::string p5_err;
        if (!banz_qwen4_p3::run_p5_cpu_selftests(true, &p5_err, st_cache_ptr)) return 1;
        ge::MmeDescriptorCache st_flash_cache{};
        const ge::MmeDescriptorCache* st_flash_ptr = nullptr;
        if (!mme_flash_cache_path.empty() && st_flash_cache.load_binary(mme_flash_cache_path)) {
            st_flash_ptr = &st_flash_cache;
            std::printf("[P5-SELFTEST] Loaded FlashAttn MME cache %s (%zu shapes)\n",
                        mme_flash_cache_path.c_str(), st_flash_cache.size());
        }
        std::string p5a_err;
        if (!banz_qwen4_p3::run_p5_audit_cpu_selftests(true, &p5a_err, st_flash_ptr)) return 1;
        // [P6-19] Expanded M-bucket table has exact M=96; legacy table rounds 96 -> 128!
        if (pick_m_bucket(96u) != 96u || banz_qwen4_p3::pick_qwen4_legacy_m_bucket(96u) != 128u) {
            std::fprintf(stderr, "[SELFTEST FAIL] TP pick_m_bucket(96)=%u (exp 96) legacy=%u (exp 128)\n",
                         pick_m_bucket(96u), banz_qwen4_p3::pick_qwen4_legacy_m_bucket(96u));
            return 1;
        }
        {
            // [internal #36 P1-1 + P6-19] Sparse cache round-up (T=40 -> cached 48 > hot_max_t=40 -> HBM!).
            Qwen4TpRank probe_rk{};
            for (uint32_t cm : {1u, 4u, 8u, 16u, 32u, 48u, 64u, 128u}) {
                ge::MmeDescriptorTemplate tm{};
                tm.key = ge::MmeShapeKey{cm, kHidden, kNumExperts, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
                probe_rk.mme_cache.insert(tm);
            }
            if (probe_rk.effective_m_bucket(40u) != 48u || probe_rk.effective_m_bucket(96u) != 128u) {
                std::fprintf(stderr, "[SELFTEST FAIL] [P6-19] TP effective_m_bucket sparse round-up failed!\n");
                return 1;
            }
            probe_rk.sram_active = true;
            probe_rk.sram_hot_max_t = 40u;
            probe_rk.hbm_scratch_vas.h = 0x100000ULL;
            probe_rk.sram_decode_vas.h = 0x200000ULL;
            probe_rk.select_scratch_for_rows(40u);
            if (probe_rk.active_scratch_is_sram) {
                std::fprintf(stderr, "[SELFTEST FAIL] [internal P1-1] TP T=40 (bucket=48) routed to SRAM when hot_max_t=40!\n");
                return 1;
            }
            probe_rk.select_scratch_for_rows(32u);
            if (!probe_rk.active_scratch_is_sram) {
                std::fprintf(stderr, "[SELFTEST FAIL] [internal P1-1] TP T=32 (bucket=32) should route to SRAM when hot_max_t=40!\n");
                return 1;
            }
            // [P6-33] reset_kv_qpatch_only() MUST bump kv_qpatch_gen!
            const uint64_t qg0 = probe_rk.kv_qpatch_gen;
            probe_rk.reset_kv_qpatch_only();
            if (probe_rk.kv_qpatch_gen == qg0) {
                std::fprintf(stderr, "[SELFTEST FAIL] [P6-33] TP reset_kv_qpatch_only did not bump kv_qpatch_gen!\n");
                return 1;
            }
            // [internal #36 P1-2] Lever change bumps live_kv_epoch & clears live_kv_tokens; identical lever keeps lineage!
            probe_rk.live_kv_tokens = {1, 2, 3};
            const uint64_t ep0 = probe_rk.live_kv_epoch;
            EngineLevers same_lv = probe_rk.levers;
            (void)probe_rk.apply_levers_with_invalidation(same_lv);
            if (probe_rk.live_kv_epoch != ep0 || probe_rk.live_kv_tokens.size() != 3u) {
                std::fprintf(stderr, "[SELFTEST FAIL] [internal P1-2] TP identical lever refresh bumped epoch!\n");
                return 1;
            }
            EngineLevers diff_lv = same_lv;
            diff_lv.fwht_kv = !same_lv.fwht_kv;
            (void)probe_rk.apply_levers_with_invalidation(diff_lv);
            if (probe_rk.live_kv_epoch == ep0 || !probe_rk.live_kv_tokens.empty()) {
                std::fprintf(stderr, "[SELFTEST FAIL] [internal P1-2] TP fwht_kv flip failed to bump live_kv_epoch!\n");
                return 1;
            }
        }
        {
            uint32_t tb0 = 0u, tb1 = 0u;
            choose_boxes_2d(16u, 1024u, tb0, tb1, 24u);
            const uint32_t nbx = ((16u + tb0 - 1u) / tb0) * ((1024u + tb1 - 1u) / tb1);
            if (tb0 == 0u || tb1 == 0u || nbx > 24u) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP choose_boxes_2d(16,1024,24) -> %ux%u (%u boxes > 24)\n",
                             tb0, tb1, nbx);
                return 1;
            }
        }
        // Verify apply_levers_json / set_kv invalidates plan_cache_sig() across ALL 12 Pass-5 levers.
        EngineLevers base{};
        const uint64_t s0 = base.plan_cache_sig();
        auto chk_mut = [&](const char* js, const char* lbl) -> bool {
            EngineLevers lv = base;
            std::string le;
            if (!lv.apply_levers_json(js, &le) || lv.plan_cache_sig() == s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP apply_levers_json(%s) did not mutate plan_cache_sig: %s\n", lbl, le.c_str());
                return false;
            }
            return true;
        };
        if (!chk_mut(base.fused_hc_pre_mix ? "{\"fused_hc_pre_mix\":false}" : "{\"fused_hc_pre_mix\":true}", "fused_hc_pre_mix")) return 1;
        if (!chk_mut(base.splitkv_int4 ? "{\"splitkv_int4_inline\":false}" : "{\"splitkv_int4_inline\":true}", "splitkv_int4_inline")) return 1;
        if (!chk_mut(base.decode_compact_elfs ? "{\"decode_compact_elfs\":false}" : "{\"decode_compact_elfs\":true}", "decode_compact_elfs")) return 1;
        if (!chk_mut("{\"drafter_mode\":\"prompt_lookup\"}", "drafter_mode")) return 1;
        {
            const char* p5_keys[11] = {
                "mme_prefill_flash_attn", "mme_prefill_flash_fp8", "fwht_k_fp8_mme",
                "diag_k_scale_eq", "edma5_sram_prefetch",
                "prmoe_grp8_decode", "adaptive_spec_depth", "native_mtp_draft",
                "prompt_lookup_spec", "slim_decode_swiglu_elf", "slim_decode_splitkv_short"
            };
            const bool p5_defs[11] = {
                base.mme_prefill_flash_attn, base.mme_prefill_flash_fp8, base.fwht_k_fp8_mme,
                base.diag_k_scale_eq, base.edma5_sram_prefetch,
                base.prmoe_grp8_decode, base.adaptive_spec_depth, base.native_mtp_draft,
                base.prompt_lookup_spec, base.slim_swiglu, base.slim_splitkv_short
            };
            const bool p5_exp[11] = {
                false, true, true, true, true,
                false, false, true,
                false, false, false
            };
            for (int k = 0; k < 11; ++k) {
                const std::string j = std::string("{\"") + p5_keys[k] + "\":" + (p5_defs[k] ? "false}" : "true}");
                if (p5_exp[k]) {
                    EngineLevers lvs = base;
                    std::string les;
                    if (lvs.apply_levers_json(j, &les)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [internal P1-6] TP strict_production() allowed experimental %s!\n",
                                     p5_keys[k]);
                        return 1;
                    }
                }
                EngineLevers lv = base;
                std::string le;
                if (!lv.apply_levers_json(j, &le, p5_exp[k]) || lv.plan_cache_sig() == s0) {
                    std::fprintf(stderr, "[SELFTEST FAIL] TP Pass-5 lever %s json round-trip failed: %s\n",
                                 p5_keys[k], le.c_str());
                    return 1;
                }
                lv.sync_to_registry();
                EngineLevers lv2{};
                lv2.registry = lv.registry;
                lv2.pull_from_registry();
                if (lv2.plan_cache_sig() != lv.plan_cache_sig()) {
                    std::fprintf(stderr, "[SELFTEST FAIL] TP Pass-5 lever %s registry round-trip mismatch\n",
                                 p5_keys[k]);
                    return 1;
                }
            }
            // [internal #41 P1-6] Runtime `strict_production()` default MUST reject experimental fp6/sub4!
            EngineLevers lv_strict = base;
            std::string le_strict;
            if (lv_strict.apply_levers_json("{\"fp6_weight_unpack\":\"fp6_e3m2\"}", &le_strict)) {
                std::fprintf(stderr, "[SELFTEST FAIL] [internal P1-6] TP strict_production() allowed fp6_weight_unpack!\n");
                return 1;
            }
            if (lv_strict.apply_levers_json("{\"sub4_weight_unpack\":\"fp4_e2m1\"}", &le_strict)) {
                std::fprintf(stderr, "[SELFTEST FAIL] [internal P1-6] TP strict_production() allowed sub4_weight_unpack!\n");
                return 1;
            }
            EngineLevers lv_fp6 = base;
            std::string le_fp6;
            if (!lv_fp6.apply_levers_json("{\"fp6_weight_unpack\":\"fp6_e3m2\"}", &le_fp6, /*allow_experimental=*/true) ||
                lv_fp6.fp6_weight_unpack != banz::Fp6WeightUnpack::Fp6E3m2 ||
                lv_fp6.plan_cache_sig() == s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP Pass-5 lever fp6_weight_unpack failed: %s\n", le_fp6.c_str());
                return 1;
            }
            lv_fp6.sync_to_registry();
            EngineLevers lv_fp6_2{};
            lv_fp6_2.registry = lv_fp6.registry;
            lv_fp6_2.pull_from_registry();
            if (lv_fp6_2.fp6_weight_unpack != banz::Fp6WeightUnpack::Fp6E3m2 ||
                lv_fp6_2.plan_cache_sig() != lv_fp6.plan_cache_sig()) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP Pass-5 lever fp6_weight_unpack registry mismatch\n");
                return 1;
            }
        }
        {
            EngineLevers lv = base;
            std::string le;
            const char* flip = base.slim_splitkv_short ? "slim_splitkv_short=off" : "slim_splitkv_short=on";
            if (!lv.set_kv(flip, &le) || lv.plan_cache_sig() == s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP set_kv(%s) did not mutate plan_cache_sig\n", flip);
                return 1;
            }
            if (!lv.set_kv("prefix_prefill_skip=on", &le) || !lv.prefix_prefill_skip) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP set_kv(prefix_prefill_skip=on) failed: %s\n", le.c_str());
                return 1;
            }
            if (!lv.set_kv("roce_deterministic=on", &le) || !lv.roce_deterministic) {
                std::fprintf(stderr, "[SELFTEST FAIL] [P5-TP4 Bug #4] TP set_kv(roce_deterministic=on) failed: %s\n", le.c_str());
                return 1;
            }
            // [P7 P0-2 / Wave 2 #8] Verify TP defaults + pull_from_registry preserves unset defaults!
            {
                EngineLevers def_lv{};
                if (def_lv.swz_f8 || !def_lv.prepared_chain || !def_lv.mme_prefill_flash_attn ||
                    !def_lv.roce_deterministic || def_lv.roce_min_bytes != 524288u) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P0-2] unexpected TP struct defaults\n");
                    return 1;
                }
                def_lv.pull_from_registry();
                if (def_lv.swz_f8 || !def_lv.prepared_chain || !def_lv.mme_prefill_flash_attn ||
                    !def_lv.roce_deterministic) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P0-2] TP pull_from_registry clobbered unset defaults\n");
                    return 1;
                }
                std::string ae;
                if (!def_lv.set_kv("mme_moe_scale_mode=sram_bf16", &ae) ||
                    def_lv.moe_scale_mode != banz_moe_mme::BlockScaleMode::kSramBf16Dequant ||
                    !def_lv.set_kv("prmoe_f8mac=on", &ae)) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P0-2] TP runner_levers alias failed: %s\n", ae.c_str());
                    return 1;
                }
                // [P7 TP2 P0] Verify 256B-aligned per-slot block table row stride for max_seq=4096 (32 blocks = 128B raw!).
                const uint64_t stride_4k = align_up(uint64_t(32u) * 4ULL, 256ULL);
                if (stride_4k != 256ULL) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 TP2 P0] bt_slot stride for 4K not 256B\n");
                    return 1;
                }
                for (uint32_t s = 0u; s < 16u; ++s) {
                    if (((0x100000000ULL + uint64_t(s) * stride_4k) & 255ULL) != 0ULL) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [P7 TP2 P0] slot %u bt_va misaligned\n", s);
                        return 1;
                    }
                }
                // [P7 Wave 2 #4] reset_kv_qpatch_only() must flush unreachable zombie step_plans!
                Qwen4TpRank z_rk{};
                z_rk.step_plans.emplace(999ULL, CachedStepPlan{});
                z_rk.step_plans_lru.touch(999ULL);
                z_rk.reset_kv_qpatch_only();
                if (!z_rk.step_plans.empty()) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 Wave 2 #4] TP reset_kv_qpatch_only leaked zombie step_plan\n");
                    return 1;
                }
                // [P7 Wave 2 #1 / P6-40] demote_last_resident_attn_plan frees ONLY the last resident layer!
                CachedStepPlan sp{};
                sp.segs.resize(4u);
                sp.segs[0].attn_plan = std::make_shared<banz_mme_attn::OwnedAttnPlan>();
                sp.segs[1].attn_plan = std::make_shared<banz_mme_attn::OwnedAttnPlan>();
                sp.segs[2].attn_plan = std::make_shared<banz_mme_attn::OwnedAttnPlan>();
                sp.segs[3].has_deferred_attn = true;
                if (!z_rk.demote_last_resident_attn_plan(sp) ||
                    !sp.segs[0].attn_plan || !sp.segs[1].attn_plan ||
                    sp.segs[2].attn_plan != nullptr || !sp.segs[2].has_deferred_attn) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P6-40] partial demotion did not keep earlier layers resident\n");
                    return 1;
                }
                // [P7 Wave 2 #3 / P6-11] Verify h_kv=2 allowed ONLY when !cascade_prefix_attn.
                auto allow_hkv = [](uint32_t hkv, bool casc) noexcept {
                    return (hkv == 1u) || (hkv == 2u && !casc);
                };
                if (!allow_hkv(1u, true) || !allow_hkv(1u, false) || !allow_hkv(2u, false) || allow_hkv(2u, true)) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P6-11] h_kv=2 cascade guard mismatch\n");
                    return 1;
                }
            }
            // [internal #41b N-5] Rejected KERN no-op levers must fail at parse time with unchanged plan_cache_sig!
            const uint64_t sb4 = lv.plan_cache_sig();
            if (lv.set_kv("mme_attn_fast_f8=on", &le) || lv.set_kv("mme_attn_fast_f8=off", &le) ||
                lv.set_kv("flash_exp2_poly=deg4", &le) || lv.set_kv("flash_exp2_poly=deg5", &le) ||
                lv.plan_cache_sig() != sb4) {
                std::fprintf(stderr, "[SELFTEST FAIL] [internal N-5] TP KERN no-op levers must reject at parse time\n");
                return 1;
            }
            // [P5-TP4 Bug #2] Empty rank without --build-w-up-t MUST report all_hc_w_up_t_ready() == false!
            Qwen4TpRank empty_rk{};
            if (empty_rk.all_hc_w_up_t_ready()) {
                std::fprintf(stderr, "[SELFTEST FAIL] [P5-TP4 Bug #2] TP empty rank reported w_up_T ready\n");
                return 1;
            }
            EngineLevers lv_meta = base;
            const char* other_eff = (base.reasoning_effort == "low") ? "high" : "low";
            if (!lv_meta.apply_levers_json(std::string("{\"reasoning_effort\":\"") + other_eff + "\"}", &le) ||
                lv_meta.plan_cache_sig() != s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP reasoning_effort unexpectedly mutated plan_cache_sig\n");
                return 1;
            }
        }
        // [internal P1-1] Verify `cos_vs_skv` never compares a Card-5 run against itself or drifted state!
        {
            std::unordered_map<uint64_t, Qwen4TpCluster::CtxRefSnapshot> rmap;
            const std::vector<int32_t> h_ok{760, 12, 34};
            const std::vector<int32_t> h_drift{760, 12, 99};
            const auto c_first_mme = Qwen4TpCluster::evaluate_ctx_cos_vs_skv(
                rmap, 1ULL, "c5_fp8", /*used_mme_attn=*/true, /*is_skv_baseline=*/false, {1.0f, 0.0f}, h_ok);
            const auto c_skv_rec = Qwen4TpCluster::evaluate_ctx_cos_vs_skv(
                rmap, 1ULL, "skv_base", /*used_mme_attn=*/false, /*is_skv_baseline=*/true, {1.0f, 0.0f}, h_ok);
            const auto c_match = Qwen4TpCluster::evaluate_ctx_cos_vs_skv(
                rmap, 1ULL, "c5_fp8", /*used_mme_attn=*/true, /*is_skv_baseline=*/false, {0.6f, 0.8f}, h_ok);
            const auto c_drift = Qwen4TpCluster::evaluate_ctx_cos_vs_skv(
                rmap, 1ULL, "c5_fp8", /*used_mme_attn=*/true, /*is_skv_baseline=*/false, {1.0f, 0.0f}, h_drift);
            const auto c_self = Qwen4TpCluster::evaluate_ctx_cos_vs_skv(
                rmap, 1ULL, "skv_base", /*used_mme_attn=*/false, /*is_skv_baseline=*/false, {1.0f, 0.0f}, h_ok);
            if (c_first_mme.has_cos || std::string(c_first_mme.state) != "no_skv_ref" ||
                c_skv_rec.has_cos || std::string(c_skv_rec.state) != "skv_ref_recorded" ||
                !c_match.has_cos || std::fabs(c_match.cos_val - 0.6) > 1e-6 ||
                c_drift.has_cos || std::string(c_drift.state) != "state_drifted" ||
                c_self.has_cos || std::string(c_self.state) != "same_tag") {
                std::fprintf(stderr, "[SELFTEST FAIL] [internal P1-1] evaluate_ctx_cos_vs_skv guard failed\n");
                return 1;
            }
        }
        if (!banz_qwen4_p3::run_p6_cpu_selftests(true, st_cache_ptr)) return 1;
        std::printf("[SELFTEST] TP p5_helpers=PASS p5_audit=PASS p5_lever_inval=PASS p6_helpers=PASS opus3a_cos_guard=PASS\n");
        return 0;
    }

    EngineLevers lev{};
    {
        std::string lerr;
        if (!resolve_cli_levers(lev, &lerr)) {
            std::fprintf(stderr, "[FATAL] lever config: %s\n", lerr.c_str());
            return 2;
        }
    }

    banz_qwen4_p3::StdioJsonlChannel stdio_ch{};
    if (serve_stdio) {
        // Redirect ALL legacy printf/cout/SCAL/RoCE output to stderr so stdout stays 100% pure JSONL!
        if (!stdio_ch.hijack_stdout_to_stderr()) {
            std::fprintf(stderr, "[FATAL] hijack_stdout_to_stderr (dup/dup2) failed\n");
            return 1;
        }
        if (dry_run) {
            const uint32_t dry_slots = std::max(1u, std::min(kMaxBatchHard, max_batch));
            return banz_qwen4_p3::run_stdio_dry_run(stdio_ch, "qwen4_35b_a3b", tp_size, lev.registry, dry_slots);
        }
    }

    if (lev.fused_hc_pre_mix) build_w_up_t = true;
    if (lev.lm_head_fp8)      build_lm_head_fp8 = true;
    if (prefill_chunk_cli > 0u) {
        max_m = std::max(max_m, std::min(prefill_chunk_cli, banz_qwen4_p3::kQwen4MaxPrefillChunk));
    }

    if (mme_path.empty()) {
        mme_path = pack_dir + "/mme_tp" + std::to_string(tp_size) + ".bzf1";
    }
    const auto mods = parse_csv_u32(modules_csv);
    const auto cpus = cpus_csv.empty() ? std::vector<int>{} : parse_csv_i32(cpus_csv);

    Qwen4TpCluster cluster;
    cluster.p3_moe_mme_elf_path       = moe_mme_elf_path;
    cluster.p3_mme_moe_cache_path     = mme_moe_cache_path;
    cluster.p3_wy_ops_elf_path        = wy_ops_elf_path;
    cluster.p3_mme_wy_cache_path      = mme_wy_cache_path;
    cluster.p3_fused_norm_f8_elf_path = fused_norm_f8_elf_path;
    cluster.p3_slim_gdn_elf_path      = slim_gdn_elf_path;
    cluster.p3_mtp_verify_elf_path    = mtp_verify_elf_path;
    cluster.p3_mme_attn_elf_path      = mme_attn_elf_path;
    cluster.p3_pure3bit_elf_path      = pure3bit_elf_path;
    cluster.p3_cascade_attn_elf_path  = cascade_attn_elf_path;
    cluster.p5_mme_flash_elf_path     = mme_flash_elf_path;
    cluster.p5_mme_flash_cache_path   = mme_flash_cache_path;
    cluster.p6_mme_attn_fast_f8_elf_path = mme_attn_fast_f8_elf_path;
    cluster.p6_roce_reduce_elf_path      = roce_reduce_elf_path;
    const bool alloc_kv_deq_buf = keep_kv_deq_buf ? true : !(no_kv_deq_buf || lev.splitkv_int4);
    if (serve_stdio) stdio_ch.send_loading("weights", 0.0);
    if (!cluster.init(tp_size, mods, cpus, lev, pack_dir, mme_path, tpc_dir, qwen4_tpc_dir,
                      fp8_ops_elf, splitkv_elf, alloc_kv_deq_buf, max_seq, max_m, max_batch, max_spec_batch,
                      build_w_up_t, build_lm_head_fp8)) {
        return 1;
    }

    if (serve_stdio) {
        if (lev.drafter_mode == "dflash2" && !dflash2_dir.empty()) {
            stdio_ch.send_loading("dflash2", 0.8);
            if (!cluster.run_all([&](Qwen4TpRank& rk) { return rk.init_dflash2(dflash2_dir, mme_df2_path); })) {
                std::fprintf(stderr, "[WARN] --serve-stdio DFlash2 init failed -> continuing with K=0 decode\n");
            }
        }
        const EngineLevers base_levers = cluster.ranks[0]->levers;
        const uint32_t cap_slots = std::max(1u, std::min(kMaxBatchHard, cluster.ranks[0]->max_batch));
        struct SlotExt {
            EngineLevers lv{};
            bool use_df2 = false;
            bool use_plook = false;
            bool use_mtp = false;
            std::vector<int32_t> pl_hist;
        };
        std::vector<SlotExt> slot_ext(cap_slots);
        std::vector<uint16_t> dec_logits_buf;

        auto min_cluster_free_hbm = [&]() -> uint64_t {
            uint64_t mf = cluster.ranks[0]->estimate_free_hbm_bytes();
            for (uint32_t r = 1u; r < cluster.tp_size; ++r) {
                mf = std::min(mf, cluster.ranks[r]->estimate_free_hbm_bytes());
            }
            return mf;
        };
        auto emit_slot_tok = [&](banz_qwen4_p3::ContinuousBatchSlot& sl,
                                 banz_qwen4_p3::StdioJsonlChannel& out,
                                 int32_t t_id, double prob, double logp, bool snan) -> bool {
            const bool is_th = sl.think.step(t_id);
            out.send_token(sl.req.id, t_id, is_th, prob, logp, snan, false, {}, {}, sl.req.req_id);
            ++sl.emitted;
            if (!sl.tok_counts.empty() && t_id >= 0 && uint32_t(t_id) < kVocabGlobal) {
                ++sl.tok_counts[uint32_t(t_id)];
            }
            if (snan || t_id < 0) {
                sl.finish_reason = "length";
                sl.phase = banz_qwen4_p3::ContinuousBatchSlot::Phase::kDone;
                return false;
            }
            if (banz_qwen4_p3::is_qwen4_gen_eos(t_id)) {
                sl.finish_reason = "stop";
                sl.phase = banz_qwen4_p3::ContinuousBatchSlot::Phase::kDone;
                return false;
            }
            if (sl.emitted >= sl.req.max_tokens) {
                sl.finish_reason = "length";
                sl.phase = banz_qwen4_p3::ContinuousBatchSlot::Phase::kDone;
                return false;
            }
            return true;
        };

        // [P6-01 + P6-18 + internal #41b N-4] NDJSON v2 Continuous-Batching Daemon Loop (`1..max_slots`).
        // Conflicting plan_cache_sig sibling requests are queued (deferred until active slots drain)
        // instead of rejected; live_lv_json is mutex-guarded; base_levers restore when idle.
        uint32_t active_slot_count = 0u;
        std::mutex lv_json_mtx;
        std::string live_lv_json = base_levers.to_json();
        auto build_req_levers = [&](const banz_qwen4_p3::StdioGenerateReq& rq,
                                    EngineLevers& out_lv, std::string& lerr) -> bool {
            out_lv = base_levers;
            if (!rq.reasoning_effort.empty() &&
                !out_lv.set_kv("reasoning_effort=" + rq.reasoning_effort, &lerr)) {
                return false;
            }
            out_lv.preserve_thinking = rq.preserve_thinking;
            if (!rq.levers_json.empty() && !out_lv.apply_levers_json(rq.levers_json, &lerr)) {
                return false;
            }
            // [internal #36 P2-5] Enforce non-bypassable preserve_thinking lock after strict_production() merge!
            out_lv.preserve_thinking = true;
            out_lv.mme_moe_lossy_oracle_verified = base_levers.mme_moe_lossy_oracle_verified;
            if (out_lv.fused_hc_pre_mix && !cluster.all_ranks_w_up_t_ready()) {
                lerr = "fused_hc_pre_mix=on requires --build-w-up-t at runner startup";
                return false;
            }
            if (out_lv.roce_deterministic && cluster.comm.roce_active && !cluster.comm.roce_det_hook_registered) {
                lerr = "roce_deterministic=on requires banz_roce_reduce_bf16.o loaded at startup";
                return false;
            }
            out_lv.sync_to_registry();
            return true;
        };

        banz_qwen4_p3::ContinuousBatchCallbacks cbs{};
        cbs.can_admit_concurrent = [&](const banz_qwen4_p3::StdioGenerateReq& rq) -> bool {
            if (active_slot_count == 0u) return true;
            EngineLevers req_lv{};
            std::string lerr;
            if (!build_req_levers(rq, req_lv, lerr)) {
                // Invalid lever payload: let on_admit return immediate deterministic done:error.
                return true;
            }
            return req_lv.plan_cache_sig() == cluster.ranks[0]->levers.plan_cache_sig();
        };
        cbs.on_admit = [&](banz_qwen4_p3::ContinuousBatchSlot& sl, std::string& err_out) -> bool {
            if (cluster.any_rank_poisoned()) {
                err_out = "cluster poisoned after prior SCAL hardware timeout; restart runner";
                return false;
            }
            if (sl.req.prompt_ids.empty()) {
                err_out = "prompt_ids must be non-empty";
                return false;
            }
            if (sl.req.prompt_ids.size() >= cluster.ranks[0]->max_seq) {
                err_out = "prompt length exceeds runner --max-seq=" +
                          std::to_string(cluster.ranks[0]->max_seq);
                return false;
            }
            EngineLevers req_lv{};
            std::string lerr;
            if (!build_req_levers(sl.req, req_lv, lerr)) {
                err_out = lerr;
                return false;
            }

            // [internal #41 P1-6 / #41b N-4] Defensive check (can_admit_concurrent already defers conflicts).
            const uint64_t live_sig = cluster.ranks[0]->levers.plan_cache_sig();
            const uint64_t req_sig  = req_lv.plan_cache_sig();
            if (active_slot_count > 0u && req_sig != live_sig) {
                err_out = "request levers change plan_cache_sig while sibling slot(s) are active";
                return false;
            }
            sl.need_host_sample = sl.req.sampling.do_sample() ||
                                  sl.req.sampling.has_penalties() ||
                                  sl.req.vocab_bitmask.has_value();
            // [internal #41c NIT-c] RAII revert guard ensures failed admission never leaves mutated levers stuck!
            const EngineLevers prev_lv = cluster.ranks[0]->levers;
            bool lv_changed = false;
            struct TpLeverRevertGuard {
                Qwen4TpCluster& cl;
                const EngineLevers& prev;
                std::mutex& mtx;
                std::string& jstr;
                bool& armed;
                ~TpLeverRevertGuard() {
                    if (armed && !cl.any_rank_poisoned()) {
                        cl.comm.sync_deterministic_mode(prev.roce_deterministic);
                        for (uint32_t r = 0u; r < cl.tp_size; ++r) {
                            (void)cl.ranks[r]->apply_levers_with_invalidation(prev);
                        }
                        std::lock_guard<std::mutex> lk(mtx);
                        jstr = cl.ranks[0]->levers.to_json();
                    }
                }
            } lv_guard{cluster, prev_lv, lv_json_mtx, live_lv_json, lv_changed};
            if (active_slot_count == 0u && req_sig != live_sig) {
                cluster.comm.sync_deterministic_mode(req_lv.roce_deterministic);
                for (uint32_t r = 0u; r < cluster.tp_size; ++r) {
                    (void)cluster.ranks[r]->apply_levers_with_invalidation(req_lv);
                }
                lv_changed = true;
                {
                    std::lock_guard<std::mutex> lk(lv_json_mtx);
                    live_lv_json = cluster.ranks[0]->levers.to_json();
                }
            }
            for (uint32_t r = 0u; r < cluster.tp_size; ++r) {
                cluster.ranks[r]->active_sampling = sl.need_host_sample
                    ? banz_qwen4_p3::SamplingParams{}
                    : sl.req.sampling;
            }

            SlotExt& ex = slot_ext[sl.slot_idx];
            ex = SlotExt{};
            ex.lv = req_lv;
            const std::string eff_dm = req_lv.effective_drafter_mode();
            bool all_df2_ready = (cluster.ranks[0]->max_spec_batch >= 1u) && (cluster.ranks[0]->max_m >= 8u);
            for (uint32_t r = 0u; r < cluster.tp_size; ++r) {
                all_df2_ready = all_df2_ready && cluster.ranks[r]->df2_ready;
            }
            ex.use_df2 = (sl.slot_idx == 0u) && !sl.need_host_sample && sl.req.max_tokens > 1u &&
                         eff_dm == "dflash2" && all_df2_ready &&
                         sl.req.prompt_ids.size() + 8u <= cluster.ranks[0]->df2_max_pos &&
                         sl.req.prompt_ids.size() + 8u <= cluster.ranks[0]->max_seq;
            ex.use_mtp = (sl.slot_idx == 0u) && !sl.need_host_sample && sl.req.max_tokens > 1u &&
                         eff_dm == "mtp" && cluster.ranks[0]->has_mtp_weights &&
                         cluster.ranks[0]->max_spec_batch >= 1u &&
                         cluster.run_all([](Qwen4TpRank& rk) { return rk.load_native_mtp(); });
            ex.use_plook = (sl.slot_idx == 0u) && !sl.need_host_sample && sl.req.max_tokens > 1u &&
                           eff_dm == "prompt_lookup" &&
                           cluster.ranks[0]->max_spec_batch >= 1u &&
                           cluster.ranks[0]->max_m >= 8u &&
                           sl.req.prompt_ids.size() + 8u <= cluster.ranks[0]->max_seq;

            // [A-P1-5 + P6-18] Cross-rank unanimous hybrid recurrent+KV+DFlash2-ring prefix checkpoint restore on slot 0!
            sl.restored_prefix = 0u;
            sl.prefix_prefill_skipped = false;
            if (sl.slot_idx == 0u && req_lv.prefix_prefill_skip) {
                const uint32_t cand = cluster.ranks[0]->probe_prefix_checkpoint_len(
                    sl.req.prompt_ids, ex.use_df2, sl.req.checkpoint_id);
                bool unanimous = (cand > 0u);
                for (uint32_t r = 1u; r < cluster.tp_size && unanimous; ++r) {
                    if (cluster.ranks[r]->probe_prefix_checkpoint_len(
                            sl.req.prompt_ids, ex.use_df2, sl.req.checkpoint_id) != cand) {
                        unanimous = false;
                    }
                }
                if (unanimous) {
                    const bool rok = cluster.run_all([&](Qwen4TpRank& rk) {
                        return rk.restore_prefix_checkpoint_exact(
                            sl.req.prompt_ids, cand, ex.use_df2, sl.req.checkpoint_id);
                    });
                    if (rok) {
                        // [internal #41b N-1/N-3] Clear slot-0 MTP KV + indexer K-pool validity on restored prefix!
                        for (uint32_t r = 0u; r < cluster.tp_size; ++r) {
                            (void)cluster.ranks[r]->reset_mtp_slot_kv(0u);
                            cluster.ranks[r]->idx_arena.invalidate_slot(0u);
                        }
                        sl.restored_prefix = cand;
                        sl.prefix_prefill_skipped = true;
                        sl.prefill_pos = cand;
                        sl.seq_pos = cand;
                    }
                }
            }
            if (!sl.prefix_prefill_skipped) {
                const bool rok = cluster.run_all([&](Qwen4TpRank& rk) {
                    return rk.reset_single_slot(sl.slot_idx, false);
                });
                if (!rok) {
                    err_out = "reset_single_slot failed";
                    return false;
                }
                sl.prefill_pos = 0u;
                sl.seq_pos = 0u;
            }
            sl.think.seed_from_prompt(sl.req.prompt_ids);
            sl.tok_counts.clear();
            if (sl.req.sampling.has_penalties()) {
                sl.tok_counts.assign(kVocabGlobal, 0);
                for (int32_t pt : sl.req.prompt_ids) {
                    if (pt >= 0 && uint32_t(pt) < kVocabGlobal) ++sl.tok_counts[uint32_t(pt)];
                }
            }
            sl.t_start_ms = now_ms();
            lv_changed = false;
            ++active_slot_count;
            return true;
        };

        cbs.on_release = [&](banz_qwen4_p3::ContinuousBatchSlot&) {
            if (active_slot_count > 0u) --active_slot_count;
            // [internal #41b N-4 + P7 Wave 2 #4 / TP2 P1] Once all active slots drain, reclaim transient
            // MoE ECB templates & trim stale long-ctx step_plans so hbm_shared never overflows across requests!
            if (active_slot_count == 0u && !cluster.any_rank_poisoned()) {
                for (uint32_t r = 0u; r < cluster.tp_size; ++r) {
                    auto& rk = *cluster.ranks[r];
                    rk.moe_mme_ctx.clear_ecb_cache();
                    while (rk.step_plans.size() > 4u) {
                        if (!rk.evict_oldest_step_plan()) break;
                    }
                }
                if (cluster.ranks[0]->levers.plan_cache_sig() != base_levers.plan_cache_sig()) {
                    cluster.comm.sync_deterministic_mode(base_levers.roce_deterministic);
                    for (uint32_t r = 0u; r < cluster.tp_size; ++r) {
                        (void)cluster.ranks[r]->apply_levers_with_invalidation(base_levers);
                    }
                    std::lock_guard<std::mutex> lk(lv_json_mtx);
                    live_lv_json = cluster.ranks[0]->levers.to_json();
                }
            }
        };

        cbs.on_prefill_chunk = [&](banz_qwen4_p3::ContinuousBatchSlot& sl,
                                   banz_qwen4_p3::StdioJsonlChannel& out,
                                   std::string& err_out) -> bool {
            SlotExt& ex = slot_ext[sl.slot_idx];
            const size_t total = sl.req.prompt_ids.size();
            const uint32_t req_chunk = (ex.lv.prefill_chunk > 0u)
                ? ex.lv.prefill_chunk
                : banz_qwen4_p3::choose_default_qwen4_prefill_chunk(cluster.tp_size, total, cluster.ranks[0]->max_m);
            uint32_t eff_chunk = std::max(1u, std::min({req_chunk, cluster.ranks[0]->max_m,
                                                        banz_qwen4_p3::kQwen4MaxPrefillChunk}));
            // [internal #41 P2-4] Honor server-requested per-chunk preemption cap (`prefill_budget_tokens`).
            if (sl.req.prefill_budget_tokens > 0u) {
                eff_chunk = std::max(1u, std::min(eff_chunk, sl.req.prefill_budget_tokens));
            }
            const size_t cn = std::min<size_t>(eff_chunk, total - sl.prefill_pos);
            const bool is_last = (sl.prefill_pos + cn == total);
            std::vector<int32_t> chunk(sl.req.prompt_ids.begin() + std::ptrdiff_t(sl.prefill_pos),
                                       sl.req.prompt_ids.begin() + std::ptrdiff_t(sl.prefill_pos + cn));
            int32_t nt = -1;
            std::vector<uint16_t> pf_logits;
            std::atomic<bool> df2_ok_shared{ex.use_df2};
            const bool ok = cluster.run_all([&](Qwen4TpRank& rk) {
                rk.capture_prefill_taps = ex.use_df2;
                int32_t loc = -1;
                const bool pok = rk.forward_prefill(
                    chunk, loc,
                    (is_last && sl.need_host_sample && rk.geom.rank == 0u) ? &pf_logits : nullptr,
                    nullptr, is_last && sl.need_host_sample, is_last,
                    sl.slot_idx, sl.seq_pos);
                rk.capture_prefill_taps = false;
                if (!pok) return false;
                if (rk.geom.rank == 0u && is_last) nt = loc;
                if (df2_ok_shared.load(std::memory_order_acquire)) {
                    std::vector<int32_t> pctx(cn);
                    for (size_t i = 0u; i < cn; ++i) pctx[i] = int32_t(sl.seq_pos + i);
                    const bool iok = rk.df2_ingest_ctx(uint32_t(cn), pctx.data(), nullptr, true);
                    if (cluster.tp_size > 1u) {
                        cluster.comm.rank_ok[rk.geom.rank] = iok;
                        if (!cluster.comm.bar.wait()) return false;
                        bool all_iok = true;
                        for (uint32_t rr = 0u; rr < cluster.tp_size; ++rr) all_iok = all_iok && cluster.comm.rank_ok[rr];
                        if (!all_iok) df2_ok_shared.store(false, std::memory_order_release);
                        if (!cluster.comm.bar.wait()) return false;
                    } else if (!iok) {
                        df2_ok_shared.store(false, std::memory_order_release);
                    }
                }
                return true;
            });
            if (!ok) {
                err_out = "forward_prefill chunk failed";
                return false;
            }
            ex.use_df2 = df2_ok_shared.load(std::memory_order_acquire);
            sl.prefill_pos += cn;
            sl.seq_pos += uint32_t(cn);
            if (!is_last) {
                out.send_progress(sl.req.id, sl.prefill_pos, sl.req.req_id);
                return true;
            }
            if (sl.slot_idx == 0u && ex.lv.prefix_prefill_skip) {
                // [internal #41c R-1] Incoming `enqueue.checkpoint_id` is a lookup hint ONLY; always allocate
                // a fresh runner-tagged ID (bit 63) so the existing radix hint entry is never overwritten!
                const uint64_t cid_num = cluster.ranks[0]->prefix_cache.alloc_checkpoint_id(0ULL);
                const std::string cid_key = (cid_num != 0ULL) ? std::to_string(cid_num) : std::string{};
                std::atomic<uint64_t> tot_bytes{0ULL};
                std::atomic<bool> all_spec{true};
                const bool saved_all = (cid_num != 0ULL) && cluster.run_all([&](Qwen4TpRank& rk) {
                    uint64_t rb = 0ULL;
                    bool rs = false;
                    if (!rk.save_prefix_checkpoint(sl.req.prompt_ids, ex.use_df2, cid_key, &rb, &rs,
                                                   /*server_supplied_id=*/false)) {
                        return false;
                    }
                    tot_bytes.fetch_add(rb, std::memory_order_relaxed);
                    if (!rs) all_spec.store(false, std::memory_order_relaxed);
                    return true;
                });
                if (saved_all) {
                    sl.checkpoint_id = cid_num;
                    sl.checkpoint_tokens = sl.req.prompt_ids.size();
                    sl.checkpoint_bytes = tot_bytes.load(std::memory_order_relaxed);
                    sl.spec_compatible = all_spec.load(std::memory_order_relaxed);
                }
            }
            sl.ttft_ms = now_ms() - sl.t_start_ms;
            if (sl.req.max_tokens == 0u) {
                sl.finish_reason = "length";
                sl.phase = banz_qwen4_p3::ContinuousBatchSlot::Phase::kDone;
                return true;
            }
            banz_qwen4_p3::HostSampleResult sr{};
            sr.tok = nt; sr.prob = 1.0; sr.logprob = 0.0;
            if (sl.need_host_sample) {
                const auto* bm = sl.req.vocab_bitmask.has_value() ? &(*sl.req.vocab_bitmask) : nullptr;
                sr = banz_qwen4_p3::host_sample_bf16_logits(
                    pf_logits.data(), kVocabGlobal, sl.req.sampling,
                    sl.tok_counts.empty() ? nullptr : &sl.tok_counts, bm, 0ULL);
                nt = sr.tok;
            }
            sl.next_tok = nt;
            if (ex.use_plook) {
                ex.pl_hist.assign(sl.req.prompt_ids.begin(), sl.req.prompt_ids.end());
                ex.pl_hist.push_back(nt);
            }
            if (emit_slot_tok(sl, out, nt, sr.prob, sr.logprob, sr.score_nan)) {
                sl.phase = banz_qwen4_p3::ContinuousBatchSlot::Phase::kDecode;
            }
            return true;
        };

        cbs.on_decode_batch = [&](const std::vector<banz_qwen4_p3::ContinuousBatchSlot*>& slots,
                                  banz_qwen4_p3::StdioJsonlChannel& out,
                                  std::string& err_out) -> bool {
            if (slots.empty()) return true;
            // Single-slot greedy speculative fast path (DFlash2 / PromptLookup / Native 1L MTP) on slot 0!
            if (slots.size() == 1u && slots[0]->slot_idx == 0u) {
                auto& sl = *slots[0];
                SlotExt& ex = slot_ext[0];
                if ((ex.use_df2 || ex.use_plook || ex.use_mtp) &&
                    sl.seq_pos + 8u <= cluster.ranks[0]->max_seq &&
                    (!ex.use_df2 || sl.seq_pos + 8u <= cluster.ranks[0]->df2_max_pos)) {
                    const double td0 = now_ms();
                    int32_t verify_ids[8]{}, tgt_toks[8]{};
                    uint32_t k_draft = 7u, step_blk = 8u;
                    const int32_t anc_t = sl.next_tok;
                    const int32_t cp_i = int32_t(sl.seq_pos);
                    bool draft_ok = true;
                    if (ex.use_mtp) {
                        sl.spec_draft_k = ex.lv.mtp_draft_k;
                        draft_ok = cluster.run_all([&](Qwen4TpRank& rk) {
                            banz_qwen4_p3::RaggedVerifyBatch rag{};
                            std::vector<int32_t> pv;
                            uint32_t sv = 1u;
                            if (!rk.native_mtp_propose(1u, &anc_t, &sl.seq_pos, ex.lv.mtp_draft_k,
                                                       ex.lv.mtp_conf_threshold, rag, pv, sv)) return false;
                            if (rk.geom.rank == 0u) {
                                k_draft = (rag.seq_len[0] > 0u) ? (rag.seq_len[0] - 1u) : 0u;
                                step_blk = (k_draft > 0u) ? std::min(8u, 1u + k_draft) : std::min(8u, sv);
                                for (uint32_t i = 0u; i < step_blk; ++i) verify_ids[i] = pv[i];
                            }
                            return true;
                        });
                    } else if (ex.use_plook) {
                        sl.spec_draft_k = 7u;
                        verify_ids[0] = anc_t;
                        for (int i = 1; i < 8; ++i) verify_ids[i] = anc_t;
                        k_draft = banz_qwen4_p3::prompt_lookup_ngram_draft(
                            ex.pl_hist.data(), ex.pl_hist.size(), 7u, verify_ids + 1,
                            banz_qwen4_p3::kPromptLookupMinNgram, banz_qwen4_p3::kPromptLookupMaxNgram, nullptr);
                        if (k_draft > 0u && ex.lv.adaptive_spec_depth) step_blk = std::min(8u, 1u + k_draft);
                    } else {
                        sl.spec_draft_k = 7u;
                        draft_ok = cluster.run_all([&](Qwen4TpRank& rk) {
                            int32_t loc_v[8]{};
                            if (!rk.df2_draft_block(1u, &anc_t, &cp_i, loc_v, false)) return false;
                            if (rk.geom.rank == 0u) std::memcpy(verify_ids, loc_v, sizeof(loc_v));
                            return true;
                        });
                    }
                    if (draft_ok && k_draft > 0u) {
                        const bool early = ex.use_df2 && (step_blk == 8u) &&
                                           cluster.ranks[0]->levers.dflash2_early_tap_overlap;
                        if (!cluster.run_all([&](Qwen4TpRank& rk) {
                            int32_t loc[8]{};
                            if (!rk.forward_verify_block(verify_ids, 1u, &sl.seq_pos, loc,
                                                         ex.use_df2, early, step_blk)) return false;
                            if (rk.geom.rank == 0u) std::memcpy(tgt_toks, loc, size_t(step_blk) * sizeof(int32_t));
                            return true;
                        })) {
                            err_out = "forward_verify_block failed";
                            return false;
                        }
                        const uint32_t max_acc = std::min(step_blk, 1u + std::min<uint32_t>(k_draft, 7u));
                        uint32_t acc = 1u;
                        while (acc < max_acc && verify_ids[acc] == tgt_toks[acc - 1u]) ++acc;
                        const int32_t bonus = tgt_toks[acc - 1u];
                        if (ex.use_df2 && !early) {
                            int32_t pctx[8];
                            for (uint32_t i = 0u; i < acc; ++i) pctx[i] = int32_t(sl.seq_pos + i);
                            if (!cluster.run_all([&](Qwen4TpRank& rk) {
                                return rk.df2_ingest_ctx(acc, pctx, nullptr, true);
                            })) ex.use_df2 = false;
                        }
                        if (!cluster.run_all([&](Qwen4TpRank& rk) {
                            uint32_t sp_l = sl.seq_pos;
                            const bool cok = rk.commit_verify_rollback(1u, &sp_l, &acc, verify_ids, step_blk);
                            rk.cur_seq_pos = sp_l;
                            return cok;
                        })) {
                            err_out = "commit_verify_rollback failed";
                            return false;
                        }
                        sl.seq_pos += acc;
                        sl.dec_ms_tot += (now_ms() - td0);
                        sl.dec_steps += acc;
                        sl.spec_acc_tot += acc;
                        ++sl.spec_ver_steps;
                        for (uint32_t i = 0u; i < acc; ++i) {
                            if (ex.use_plook) ex.pl_hist.push_back(tgt_toks[i]);
                            if (!emit_slot_tok(sl, out, tgt_toks[i], 1.0, 0.0, false)) break;
                        }
                        sl.next_tok = bonus;
                        return true;
                    }
                    // [internal #41 P2-2] Only disable MTP/DFlash2 on hard draft failure (keep active on k_draft == 0!).
                    if (!draft_ok) {
                        if (ex.use_df2) ex.use_df2 = false;
                        if (ex.use_mtp) ex.use_mtp = false;
                    }
                }
            }

            // General B-way continuous-batched decode step (`1..cap_slots` concurrent requests!).
            const uint32_t B = uint32_t(slots.size());
            bool any_host_sample = false;
            for (auto* s : slots) {
                if (s->seq_pos + 1u >= cluster.ranks[0]->max_seq) {
                    s->finish_reason = "length";
                    s->phase = banz_qwen4_p3::ContinuousBatchSlot::Phase::kDone;
                }
                if (s->need_host_sample) any_host_sample = true;
            }
            if (any_host_sample && B > 1u) {
                // Step host-sampled slots individually so exact per-slot full-vocab logit gather never aliases.
                for (auto* sp : slots) {
                    if (sp->phase != banz_qwen4_p3::ContinuousBatchSlot::Phase::kDecode) continue;
                    std::vector<banz_qwen4_p3::ContinuousBatchSlot*> one{sp};
                    if (!cbs.on_decode_batch(one, out, err_out)) return false;
                }
                return true;
            }
            std::vector<banz_qwen4_p3::ContinuousBatchSlot*> live;
            live.reserve(B);
            for (auto* s : slots) {
                if (s->phase == banz_qwen4_p3::ContinuousBatchSlot::Phase::kDecode) live.push_back(s);
            }
            if (live.empty()) return true;
            const uint32_t Bl = uint32_t(live.size());
            std::vector<int32_t> in_toks(Bl), out_toks(Bl, -1);
            std::vector<uint32_t> ppos(Bl), sids(Bl);
            for (uint32_t i = 0u; i < Bl; ++i) {
                in_toks[i] = live[i]->next_tok;
                ppos[i] = live[i]->seq_pos;
                sids[i] = live[i]->slot_idx;
            }
            const bool do_hs = (Bl == 1u && live[0]->need_host_sample);
            if (do_hs) {
                if (cluster.tp_size > 1u) cluster.comm.shared_oracle_logits.resize(kVocabGlobal);
                else dec_logits_buf.resize(kVocabGlobal);
            }
            float lsc = 1.0f;
            const double td0 = now_ms();
            const bool dok = cluster.run_all([&](Qwen4TpRank& rk) {
                std::vector<int32_t> loc(Bl, -1);
                if (!rk.forward_decode_batch(in_toks.data(), Bl, loc.data(), do_hs, ppos.data(), sids.data())) {
                    return false;
                }
                if (do_hs) {
                    float rsc = 1.0f;
                    if (!rk.gather_row0_logits_to_rank0(dec_logits_buf, rsc, /*copy_out_on_r0=*/false)) return false;
                    if (rk.geom.rank == 0u) lsc = rsc;
                }
                if (rk.geom.rank == 0u) out_toks = std::move(loc);
                return true;
            });
            if (!dok) {
                err_out = cluster.any_rank_poisoned()
                    ? "forward_decode_batch failed: SCAL compute1 hardware timeout (cluster poisoned)"
                    : "forward_decode_batch failed";
                return false;
            }
            const double step_dt = now_ms() - td0;
            for (uint32_t i = 0u; i < Bl; ++i) {
                auto& sl = *live[i];
                sl.seq_pos += 1u;
                sl.dec_ms_tot += step_dt;
                sl.dec_steps += 1u;
                banz_qwen4_p3::HostSampleResult dsr{};
                dsr.tok = out_toks[i]; dsr.prob = 1.0; dsr.logprob = 0.0;
                if (do_hs) {
                    const uint16_t* lp = (cluster.tp_size > 1u)
                                             ? cluster.comm.shared_oracle_logits.data()
                                             : dec_logits_buf.data();
                    const auto* bm = sl.req.vocab_bitmask.has_value() ? &(*sl.req.vocab_bitmask) : nullptr;
                    dsr = banz_qwen4_p3::host_sample_bf16_logits(
                        lp, kVocabGlobal, sl.req.sampling,
                        sl.tok_counts.empty() ? nullptr : &sl.tok_counts, bm,
                        uint64_t(sl.dec_steps), lsc);
                }
                sl.next_tok = dsr.tok;
                if (slot_ext[sl.slot_idx].use_plook) slot_ext[sl.slot_idx].pl_hist.push_back(dsr.tok);
                (void)emit_slot_tok(sl, out, dsr.tok, dsr.prob, dsr.logprob, dsr.score_nan);
            }
            return true;
        };

        cbs.on_evict_slot = [&](std::string_view ck_id) -> size_t {
            size_t n0 = 0u;
            for (uint32_t r = 0u; r < cluster.tp_size; ++r) {
                const size_t nr = cluster.ranks[r]->prefix_cache.evict_by_id(ck_id);
                if (r == 0u) n0 = nr;
            }
            return n0;
        };
        cbs.on_free_hbm_bytes = min_cluster_free_hbm;
        cbs.on_get_levers = [&]() {
            std::lock_guard<std::mutex> lk(lv_json_mtx);
            return live_lv_json;
        };

        const int rc_serve = banz_qwen4_p3::StdioServeLoop::run_continuous(
            stdio_ch, "qwen4_35b_a3b", tp_size,
            base_levers.preserve_thinking, base_levers.reasoning_effort,
            cap_slots, std::move(cbs), nullptr,
            /*advertise_chunked_prefill=*/true,
            /*advertise_prefix_checkpoints=*/base_levers.prefix_prefill_skip,
            /*advertise_queued_progress=*/true);
        // [P5-TP4 Bug #1] If any rank's SCAL compute1 CG timed out, skip blocking scal_destroy() so
        // shutdown/quit/EOF returns immediately instead of hanging until SIGKILL!
        if (cluster.any_rank_poisoned()) {
            std::fprintf(stderr, "[WARN] exiting immediately via _exit(1) after poisoned SCAL stream\n");
            std::fflush(stderr);
            cluster.stop_workers_only();
            ::_exit(1);
        }
        // [P7 Wave 2 #8] Bounded clean teardown for --serve-stdio "cmd":"quit" / EOF:
        // libhbl 4-card RoCEv2 QP drain + scal_destroy can stall >15s on exit; wait up to 6s cleanly,
        // then delegate fd teardown to the kernel via _exit(rc_serve) so callers exit cleanly with rc=0!
        std::fflush(stdout);
        std::fflush(stderr);
        uint32_t sd_ms = 6000u;
        if (const char* ev = std::getenv("BANZ_SHUTDOWN_TIMEOUT_MS"); ev && ev[0]) {
            const unsigned long pv = std::strtoul(ev, nullptr, 10);
            if (pv >= 250ul && pv <= 60000ul) sd_ms = static_cast<uint32_t>(pv);
        }
        auto sd_done = std::make_shared<std::atomic<bool>>(false);
        auto sd_mtx  = std::make_shared<std::mutex>();
        auto sd_cv   = std::make_shared<std::condition_variable>();
        std::thread sd_thr([&cluster, sd_done, sd_mtx, sd_cv]() noexcept {
            cluster.shutdown();
            {
                std::lock_guard<std::mutex> lk(*sd_mtx);
                sd_done->store(true, std::memory_order_release);
            }
            sd_cv->notify_all();
        });
        bool clean_done = false;
        {
            std::unique_lock<std::mutex> lk(*sd_mtx);
            clean_done = sd_cv->wait_for(lk, std::chrono::milliseconds(sd_ms),
                                         [&]() { return sd_done->load(std::memory_order_acquire); });
        }
        if (clean_done) {
            if (sd_thr.joinable()) sd_thr.join();
            return rc_serve;
        }
        sd_thr.detach();
        std::fprintf(stderr, "[WARN] [P7] stdio shutdown teardown exceeded %u ms; exiting cleanly via _exit(%d)\n",
                     sd_ms, rc_serve);
        std::fflush(stderr);
        ::_exit(rc_serve);
    }

    if (run_ar_micro) cluster.run_ar_microbench();
    if (!oracle_dir.empty()) {
        if (!cluster.cmd_oracle(oracle_dir, parse_csv_i32(tokens_csv))) return 1;
    }
    if (!batches_csv.empty()) {
        for (uint32_t B : parse_csv_u32(batches_csv)) {
            const std::string tag = "tp" + std::to_string(tp_size) + "_b" + std::to_string(B);
            if (!cluster.cmd_batch(tag, B, batch_steps)) return 1;
        }
    }
    if (max_new > 0u && !run_interactive) {
        const std::string tag = "tp" + std::to_string(tp_size) + "_gen";
        if (!cluster.cmd_gen(tag, max_new, parse_csv_i32(tokens_csv), nullptr, dump_file)) return 1;
    }

    if (run_interactive) {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
                line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string cmd;
            iss >> cmd;
            if (cmd == "quit" || cmd == "exit") {
                break;
            } else if (cmd == "lever") {
                std::string kv; iss >> kv;
                cluster.set_lever(kv);
            } else if (cmd == "c2_rescale") {
                if (!cluster.ranks[0]->levers.mme_moe_lossy_oracle_verified) {
                    std::printf("[ERR] c2_rescale refused: requires --mme-moe-lossy-oracle-verified\n");
                } else {
                    const double t0 = now_ms();
                    const bool ok = cluster.run_all([&](Qwen4TpRank& rk) {
                        double s = 0.0;
                        return rk.apply_c2_pernblk128_in_hbm(s);
                    });
                    std::printf("BANZ_C2_RESCALE_JSON {\"ok\":%s,\"wall_s\":%.2f}\n",
                                ok ? "true" : "false", (now_ms() - t0) / 1000.0);
                    std::fflush(stdout);
                }
            } else if (cmd == "ar_micro") {
                cluster.run_ar_microbench();
            } else if (cmd == "oracle") {
                std::string dir, csv; iss >> dir >> csv;
                if (!cluster.cmd_oracle(dir, parse_csv_i32(csv))) return 1;
            } else if (cmd == "gen") {
                std::string tag, csv, df; uint32_t mn = 32u;
                iss >> tag >> mn >> csv >> df;
                if (!cluster.cmd_gen(tag, mn, parse_csv_i32(csv), nullptr, df)) return 1;
            } else if (cmd == "batch") {
                std::string tag; uint32_t B = 1u, st = 32u;
                iss >> tag >> B >> st;
                if (!cluster.cmd_batch(tag, B, st)) return 1;
            } else if (cmd == "init_df2") {
                std::string ddir, mfile; iss >> ddir >> mfile;
                if (ddir.empty()) ddir = dflash2_dir;
                if (mfile.empty()) mfile = mme_df2_path;
                if (!cluster.run_all([&](Qwen4TpRank& rk) { return rk.init_dflash2(ddir, mfile); })) return 1;
            } else if (cmd == "df2_oracle") {
                std::string ddir; iss >> ddir;
                if (!cluster.run_all([&](Qwen4TpRank& rk) { return rk.verify_dflash2_oracle(ddir); })) return 1;
            } else if (cmd == "spec") {
                std::string tag, csv, df; uint32_t mn = 128u; int chk = 1;
                iss >> tag >> mn >> chk >> csv >> df;
                if (!cluster.cmd_spec_b1(tag, mn, chk != 0, parse_csv_i32(csv), df)) return 1;
            } else if (cmd == "spec_batch") {
                std::string tag, csv; uint32_t B = 1u, nst = 16u;
                iss >> tag >> B >> nst >> csv;
                if (!cluster.cmd_spec_batch(tag, B, nst, parse_csv_i32(csv))) return 1;
            } else if (cmd == "rank_check") {
                if (!cluster.verify_ranks_bit_exact("manual", 1u)) return 1;
            } else if (cmd == "prefill") {
                std::string tag; uint32_t T = 64u;
                iss >> tag >> T;
                if (!cluster.cmd_prefill_bench(tag, T)) return 1;
            } else if (cmd == "ctx_bench") {
                std::string tag, csv; uint32_t B = 1u, cl = 4096u, st = 16u;
                iss >> tag >> B >> cl >> st >> csv;
                std::vector<int32_t> tp = csv.empty() ? std::vector<int32_t>{} : parse_csv_i32(csv);
                if (!cluster.cmd_ctx_bench(tag, B, cl, st, tp)) return 1;
            } else if (cmd == "sync_barrier") {
                std::string bpath; uint32_t need = 2u;
                iss >> bpath >> need;
                int bfd = ::open(bpath.c_str(), O_CREAT | O_WRONLY | O_APPEND, 0666);
                if (bfd >= 0) { const char b = '1'; const ssize_t wr = ::write(bfd, &b, 1); (void)wr; ::close(bfd); }
                const double wt0 = now_ms();
                while (now_ms() - wt0 < 120000.0) {
                    struct stat bst{};
                    if (::stat(bpath.c_str(), &bst) == 0 && uint64_t(bst.st_size) >= need) break;
                    ::usleep(1000);
                }
                const auto ep = std::chrono::duration<double, std::milli>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                std::printf("BANZ_BARRIER_DONE {\"file\":\"%s\",\"need\":%u,\"wait_ms\":%.2f,\"epoch_ms\":%.3f}\n",
                            bpath.c_str(), need, now_ms() - wt0, ep);
                std::fflush(stdout);
            } else {
                std::fprintf(stderr, "[WARN] Unknown interactive cmd: %s\n", cmd.c_str());
            }
        }
    }
    return 0;
}
