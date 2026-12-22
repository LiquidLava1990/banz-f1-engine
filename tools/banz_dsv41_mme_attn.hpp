// SPDX-License-Identifier: Apache-2.0
#pragma once
// Opt-in MME FlashAttention for DeepSeek V4.1 1214 large-row prefill chunks.
// Controlled by BANZ_DSV41_MME_ATTN=1 (default off).
//
// Replaces the TPC sparse attention kernel (`mla_dsa_attn_decode_sink_bf16`, ~560 ms/chunk)
// on rows >= 256 by union-gathering each bq=64 query sub-chunk's unique (pb, sl) KV rows
// into 46 MiB on-die SRAM (d.slots()[0]) via `banz_dsv4_kv_gather_bf16.o`, then running
// tiled MME QK^T -> `banz_mme_dsa_softmax_bf16.o` -> MME PV -> `banz_mme_prefill_flash_sink_bf16.o`
// (Mode 3 with PF_FLAG_SINK). Zero transpose is needed because Q and O are already [512, 16, mb].

#include "banz_dsv41_compact_moe.hpp"
#include "banz_dsv41_swarm_prefix.hpp"

#include "banz/dsv41_kv_quant.hpp"

#include <algorithm>
#include <chrono>
#include <array>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace banz::dsv41 {

inline constexpr const char* kMmeAttnGatherFile  = "banz_dsv4_kv_gather_bf16.o";
inline constexpr const char* kMmeAttnSoftmaxFile = "banz_mme_dsa_softmax_bf16.o";
inline constexpr const char* kMmeAttnMergeFile   = "banz_mme_prefill_flash_sink_bf16.o";
inline constexpr const char* kMmeAttnCascadeFile = "cascade_prefix_attn_bf16.o";

inline constexpr uint32_t kMmeAttnBq     = 64u;
inline constexpr uint32_t kMmeAttnBk     = 1024u;
inline constexpr uint32_t kMmeAttnHq     = 16u;
inline constexpr uint32_t kMmeAttnDim    = 512u;
inline constexpr uint32_t kMmeAttnMTile  = kMmeAttnBq * kMmeAttnHq; // 1024 (max M tile for SRAM sizing)
inline constexpr uint32_t kMmeAttnMaskW  = kMmeAttnBk / 32u;        // 32 uint32s/row
inline constexpr uint32_t kMmeAttnNumBkTiers = 6u;
inline constexpr std::array<uint32_t, kMmeAttnNumBkTiers> kMmeAttnBkTiers = {
    128u, 256u, 384u, 512u, 768u, 1024u};
inline constexpr uint32_t kMmeAttnMaxPingPongTiles     = 12u;       // Per-q_chunk ping-pong cap (<= 60 BF16 ops)
inline constexpr uint32_t kMmeAttnMaxFusedTilesBf16    = 384u;      // Single-chain multi-q_chunk cap (<= 1920 BF16 ops, 1 TPC SOB)
inline constexpr uint32_t kMmeAttnMaxFusedTilesFp8Qk   = 384u;      // Single-chain fused FP8 QK-only cap (5 ops/tile + amortized Q quant)
inline constexpr uint32_t kMmeAttnMaxFusedTilesFp8Pv   = 384u;      // Single-chain fused FP8 QK+PV cap (5 ops/tile + amortized Q quant)
inline constexpr uint32_t kMmeAttnMaxFusedTilesCap     = 512u;

inline constexpr uint8_t  kMmeAttnModeBf16  = 0u;
inline constexpr uint8_t  kMmeAttnModeFp8Qk = 1u;
inline constexpr uint8_t  kMmeAttnModeFp8Pv = 2u;

inline constexpr uint32_t mme_attn_bk_tier_idx(uint32_t bk) noexcept {
    switch (bk) {
    case 128u: return 0u;
    case 256u: return 1u;
    case 384u: return 2u;
    case 512u: return 3u;
    case 768u: return 4u;
    default:   return 5u;
    }
}

inline bool mme_attn_small_coarse_bk_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_SMALL_COARSE_BK");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline constexpr uint32_t mme_attn_pick_tail_bk(uint32_t u_tile, bool coarse_small = false) noexcept {
    if (coarse_small) {
        return (u_tile <= 512u) ? 512u : kMmeAttnBk;
    }
    if (u_tile <= 128u) return 128u;
    if (u_tile <= 256u) return 256u;
    if (u_tile <= 384u) return 384u;
    if (u_tile <= 512u) return 512u;
    if (u_tile <= 768u) return 768u;
    return kMmeAttnBk;
}

inline bool shared_mme_attn_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_SHARED_MME_ATTN");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline uint32_t mme_attn_min_rows() noexcept {
    static const uint32_t min_r = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_ATTN_MIN_ROWS"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed >= 6ul && parsed <= 4096ul) return static_cast<uint32_t>(parsed);
        }
        return cascade_prefix_attn_on() ? 48u : 256u;
    }();
    return min_r;
}

inline uint32_t mme_attn_bq_override() noexcept {
    static const uint32_t bq = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_ATTN_BQ"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed == 6ul || parsed == 8ul || parsed == 12ul ||
                parsed == 16ul || parsed == 32ul || parsed == 64ul || parsed == 128ul) {
                return static_cast<uint32_t>(parsed);
            }
        }
        return 0u;
    }();
    return bq;
}

inline uint32_t mme_attn_prefill_bq() noexcept {
    static const uint32_t bq = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_ATTN_PREFILL_BQ"); v != nullptr && v[0] != '\0') {
            char* endp = nullptr;
            const unsigned long parsed = std::strtoul(v, &endp, 10);
            if (endp != v && *endp == '\0') {
                if (parsed == 0ul) return 64u;
                if (parsed == 16ul || parsed == 32ul || parsed == 64ul || parsed == 128ul) {
                    return static_cast<uint32_t>(parsed);
                }
            }
        }
        return 128u;
    }();
    return bq;
}

inline uint32_t mme_attn_small_bq_override() noexcept {
    static const uint32_t bq = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_ATTN_SMALL_BQ"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed == 6ul || parsed == 8ul || parsed == 12ul ||
                parsed == 16ul || parsed == 32ul || parsed == 64ul) {
                return static_cast<uint32_t>(parsed);
            }
        }
        return 0u;
    }();
    return bq;
}

// Returns: -1 = auto (default: deep_bq=64 when base_bq==128, 0 otherwise),
//           0 = explicitly disabled,
//          16/32/64/128 = explicit deep_bq override.
inline int32_t mme_attn_deep_bq_setting() noexcept {
    static const int32_t setting = []() noexcept -> int32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_ATTN_DEEP_BQ"); v != nullptr && v[0] != '\0') {
            if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return -1;
            char* endp = nullptr;
            const unsigned long parsed = std::strtoul(v, &endp, 10);
            if (endp != v && *endp == '\0' &&
                (parsed == 0ul || parsed == 16ul || parsed == 32ul || parsed == 64ul || parsed == 128ul)) {
                return static_cast<int32_t>(parsed);
            }
        }
        return -1;
    }();
    return setting;
}

inline uint32_t mme_attn_deep_bq() noexcept {
    const int32_t s = mme_attn_deep_bq_setting();
    return (s > 0) ? static_cast<uint32_t>(s) : 0u;
}

inline uint32_t mme_attn_deep_kv_min() noexcept {
    static const uint32_t kv_min = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_ATTN_DEEP_KV_MIN"); v != nullptr && v[0] != '\0') {
            char* endp = nullptr;
            const unsigned long parsed = std::strtoul(v, &endp, 10);
            if (endp != v && *endp == '\0' && parsed >= 256ul && parsed <= 1048576ul) {
                return static_cast<uint32_t>(parsed);
            }
        }
        return 3072u;
    }();
    return kv_min;
}

inline uint32_t mme_attn_promote_hits() noexcept {
    static const uint32_t hits = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_ATTN_PROMOTE_HITS"); v != nullptr && v[0] != '\0') {
            char* endp = nullptr;
            const unsigned long parsed = std::strtoul(v, &endp, 10);
            if (endp != v && *endp == '\0' && parsed <= 255ul) {
                return static_cast<uint32_t>(parsed);
            }
        }
        return 2u;
    }();
    return hits;
}

inline bool mme_attn_dense_cand_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_DENSE_CAND");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_deep_bq128_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_DEEP_BQ128");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline bool mme_attn_reuse_donor_ecb_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_REUSE_DONOR_ECB");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Binary Static ECB template patching for reader layers sharing a donor's exact tile layout
// (`BANZ_DSV41_MME_ATTN_DONOR_ECB_PATCH`, default 1; set "0" to A/B against ChainOpSpec re-compile).
// Compiles the donor's compact delta-ECB ONCE via `ge::compile_chain_images`, structurally scans exact
// byte offsets for `k_cache_t`/`win_cache_t`/`out_t`/`attn_sink_t` and QK `baseAddrA`, and dispatches
// every reader layer via L2 in-place dword patch + AVX-512/AVX2 NT streaming (~15-25 us vs ~525 us).
inline bool mme_attn_donor_ecb_patch_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_DONOR_ECB_PATCH");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_deep_ks_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_DEEP_KS");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_async_launch_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_ASYNC_LAUNCH");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline uint32_t mme_attn_select_deep_bq(uint32_t rows, uint32_t base_bq, uint32_t max_qchunks = 64u,
                                        bool allow_bq128 = false) noexcept {
    if (rows < 256u || mme_attn_bq_override() != 0u) return 0u;
    const int32_t  setting = mme_attn_deep_bq_setting();
    if (setting < 0 && allow_bq128 && base_bq == 128u && mme_attn_deep_bq128_on()) {
        // Retain bq=128 (2-bank 38.1 MiB SRAM) on deep chunks: ~2x fewer q_chunks & tiles -> ~2x smaller launch.
        return 0u;
    }
    const uint32_t dbq     = (setting < 0) ? ((base_bq > 64u) ? 64u : 0u) : static_cast<uint32_t>(setting);
    if (dbq == 0u || dbq == base_bq) return 0u;
    const bool ok_val = (dbq == 16u || dbq == 32u || dbq == 64u || (allow_bq128 && dbq == 128u));
    if (ok_val && (rows % dbq) == 0u && (rows / dbq) <= max_qchunks) {
        return dbq;
    }
    return 0u;
}

inline bool mme_attn_temp_fast_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_TEMP_FAST");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_pipe_d2h_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_PIPE_D2H");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline uint32_t mme_attn_select_bq(uint32_t rows, uint32_t max_qchunks = 64u, bool allow_bq128 = false) noexcept {
    auto valid_bq = [&](uint32_t bq) noexcept -> bool {
        const bool ok_val = (bq == 6u || bq == 8u || bq == 12u ||
                             bq == 16u || bq == 32u || bq == 64u || (allow_bq128 && bq == 128u));
        return ok_val && (rows % bq) == 0u && (rows / bq) <= max_qchunks;
    };
    const uint32_t ov = mme_attn_bq_override();
    if (ov != 0u && valid_bq(ov)) return ov;
    if (rows < 256u) {
        const uint32_t sov = mme_attn_small_bq_override();
        if (sov != 0u && valid_bq(sov)) return sov;
        // Small multi-user decode buckets (16/32/48/64/96/128): bq=16 (M=256) halves union KV rows vs bq=32
        // while saturating both 256x256 MME engines. Single-user / MTP decode buckets (6/8/12/24):
        // bq=6 (M=96), bq=8 (M=128), bq=12 (M=192) map cleanly to 1-2 MME tiles with zero padding waste.
        if (valid_bq(16u)) return 16u;
        if (valid_bq(32u)) return 32u;
        if (valid_bq(64u)) return 64u;
        if (valid_bq(12u)) return 12u;
        if (valid_bq(8u)) return 8u;
        if (valid_bq(6u)) return 6u;
        return 0u;
    }
    if (rows >= 1024u) {
        // Large prefill buckets (1024/2048/4096): bq=128 (M=2048) halves qchunks, cuts tile count,
        // K-gather HBM traffic, and temp-chain ECB compile/launch by ~40-48% while fitting 2-bank
        // ping-pong cleanly in 38.1 MiB SRAM.
        const uint32_t pbq = mme_attn_prefill_bq();
        if (pbq != 0u && valid_bq(pbq)) return pbq;
    }
    if (valid_bq(64u)) return 64u;
    if (valid_bq(32u)) return 32u;
    if (valid_bq(16u)) return 16u;
    return 0u;
}

inline uint32_t mme_attn_max_ch() noexcept {
    static const uint32_t cap = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_ATTN_MAX_CH"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed >= 16ul && parsed <= 32768ul) return static_cast<uint32_t>(parsed);
        }
        return 16384u;
    }();
    return cap;
}

inline bool mme_attn_pingpong_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_PINGPONG");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_fuse_chunks_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_FUSE_CHUNKS");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_ks3_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_KS3");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_ks4_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_KS4");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_shard_build_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_SHARD_BUILD");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_icache_pref_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_ICACHE_PREF");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline bool mme_attn_b2b_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_B2B");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_temp_first_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_TEMP_FIRST");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_prog_wave_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_PROG_WAVE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_dense_comp_fast_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_DENSE_COMP_FAST");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool mme_attn_fp8_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_FP8");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline bool mme_attn_fp8_pv_on() noexcept {
    static const bool on = []() noexcept {
        if (!mme_attn_fp8_on()) return false;
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_FP8_PV");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Per-64-column group scaled V_f8 path for high-accuracy FP8_PV (`cos >= 0.9994`, default 1 when FP8_PV=1;
// set "0" to A/B legacy per-token k_scale absorption in softmax).
inline bool mme_attn_fp8_pv_colscale_on() noexcept {
    static const bool on = []() noexcept {
        if (!mme_attn_fp8_pv_on()) return false;
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN_FP8_PV_COLSCALE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline uint32_t mme_attn_max_fused_tiles(bool fp8, bool fp8_pv) noexcept {
    static const uint32_t override_cap = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_ATTN_MAX_FUSED_TILES"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed >= 12ul && parsed <= kMmeAttnMaxFusedTilesCap) return static_cast<uint32_t>(parsed);
        }
        return 0u;
    }();
    if (override_cap > 0u) return override_cap;
    if (!fp8) return kMmeAttnMaxFusedTilesBf16;
    return fp8_pv ? kMmeAttnMaxFusedTilesFp8Pv : kMmeAttnMaxFusedTilesFp8Qk;
}

inline constexpr uint32_t kPfFlagResetAcc      = (1u << 10);
inline constexpr uint32_t kPfFlagFinalize      = (1u << 11);
inline constexpr uint32_t kPfFlagSink          = (1u << 16);
inline constexpr uint32_t kPfFlagColScale      = (1u << 17);
inline constexpr uint32_t kDsaSmFlagFp8Qk      = (1u << 1);
inline constexpr uint32_t kDsaSmFlagFp8Pv      = (1u << 2);
inline constexpr uint32_t kDsaSmFlagFp8PvCols  = (1u << 3);
inline constexpr uint64_t kMmeAttnFp8MaxSramBytes = 46ULL << 20u; // Strictly within 46 MiB tile span (< 47 MiB cap)

struct MmeAttnFp8SramRegion {
    const char* name  = "";
    uint64_t    addr  = 0ULL;
    uint64_t    bytes = 0ULL;
};

// Pure-CPU 256B-aligned SRAM layout planner for FP8 MME FlashAttention (`bq <= 64` and `bq == 128`).
// Always preserves dual-bank `O[0..1]` to eliminate the single-O serialization stall:
//   - bq=128 Stage 1 (FP8_QK + BF16_PV):             2-KS + 2-Q + 2-O = 41.10 MiB (<= 46 MiB)
//   - bq=128 Stage 2 (FP8_QK + col-scaled FP8_PV):   3-KS + 2-Q + 2-O = 45.11 MiB (<= 46 MiB; 2-KS fallback 36.10 MiB)
//   - bq=128 Stage 2 legacy (k_scale-absorbed PV):   3-KS + 2-Q + 2-O = 43.61 MiB (<= 46 MiB)
//   - bq<=64 Stage 1 / Stage 2:                      3-KS + 3-Q + 2-O = 24.56 - 28.06 MiB (<= 46 MiB)
struct MmeAttnFp8SramPlan {
    bool     ready       = false;
    bool     fp8_pv      = false;
    bool     col_scaled  = false;
    uint32_t bq          = 0u;
    uint32_t m_tile      = 0u;
    uint32_t ks_banks    = 0u;
    uint32_t q_banks     = 0u;
    uint32_t o_banks     = 0u;
    uint64_t base        = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint64_t k_va[3]     = {0ULL, 0ULL, 0ULL};
    uint64_t s_va[3]     = {0ULL, 0ULL, 0ULL};
    uint64_t p_va[2]     = {0ULL, 0ULL};
    uint64_t o_va[2]     = {0ULL, 0ULL};
    uint64_t ml_va[2]    = {0ULL, 0ULL};
    uint64_t oacc_va     = 0ULL;
    uint64_t mlacc_va    = 0ULL;
    uint64_t qf8_va[3]   = {0ULL, 0ULL, 0ULL};
    uint64_t qsc_va[3]   = {0ULL, 0ULL, 0ULL};
    uint64_t kf8_va[3]   = {0ULL, 0ULL, 0ULL};
    uint64_t ksc_va[3]   = {0ULL, 0ULL, 0ULL};
    uint64_t vf8_va[3]   = {0ULL, 0ULL, 0ULL};
    uint64_t vgsc_va[3]  = {0ULL, 0ULL, 0ULL};

    static MmeAttnFp8SramPlan build(uint64_t sram_base,
                                    uint64_t sram_bytes,
                                    uint32_t bq_in,
                                    bool want_fp8_pv,
                                    bool want_col_scale,
                                    bool want_ks3,
                                    uint64_t sram_cap = kMmeAttnFp8MaxSramBytes) noexcept {
        MmeAttnFp8SramPlan out{};
        if (sram_base == 0ULL || sram_bytes == 0ULL || bq_in == 0u || bq_in > 128u) return out;
        const uint64_t base_a = detail::align_up_256(sram_base);
        const uint64_t win_end = sram_base + sram_bytes;
        if (base_a >= win_end) return out;
        const uint64_t cap_end = (sram_cap > 0ULL && base_a + sram_cap < win_end) ? (base_a + sram_cap) : win_end;

        const uint32_t m_t        = bq_in * kMmeAttnHq;
        const bool     use_col_sc = want_fp8_pv && want_col_scale;
        const uint64_t k_bf16_b   = want_fp8_pv ? 0ULL : detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnBk * 2ULL);
        const uint64_t s_b        = detail::align_up_256(uint64_t(kMmeAttnBk) * m_t * 4ULL);
        const uint64_t p_b        = detail::align_up_256(uint64_t(kMmeAttnBk) * m_t * (want_fp8_pv ? 1ULL : 2ULL));
        const uint64_t o_b        = detail::align_up_256(uint64_t(kMmeAttnDim) * m_t * 4ULL);
        const uint64_t ml_b       = detail::align_up_256(4ULL * m_t * 4ULL);
        const uint64_t oacc_b     = detail::align_up_256(uint64_t(kMmeAttnDim) * m_t * 4ULL);
        const uint64_t mlacc_b    = detail::align_up_256(2ULL * m_t * 4ULL);
        const uint64_t qf8_b      = detail::align_up_256(uint64_t(kMmeAttnDim) * m_t);
        const uint64_t qsc_b      = detail::align_up_256(uint64_t(m_t) * sizeof(float));
        const uint64_t kf8_b      = detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnBk);
        const uint64_t ksc_b      = detail::align_up_256(uint64_t(kMmeAttnBk) * sizeof(float));
        const uint64_t vf8_b      = use_col_sc ? detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnBk) : 0ULL;
        const uint64_t vgsc_b     = use_col_sc ? detail::align_up_256(64ULL * 2ULL * sizeof(float)) : 0ULL;

        const uint32_t try_ks[2] = {want_ks3 ? 3u : 2u, 2u};
        const uint32_t n_tries   = want_ks3 ? 2u : 1u;
        for (uint32_t ti = 0u; ti < n_tries; ++ti) {
            const uint32_t ks = try_ks[ti];
            const uint32_t qb = (ks == 3u && bq_in <= 64u) ? 3u : 2u;
            uint64_t cur = base_a;
            MmeAttnFp8SramPlan cand{};
            cand.fp8_pv     = want_fp8_pv;
            cand.col_scaled = use_col_sc;
            cand.bq         = bq_in;
            cand.m_tile     = m_t;
            cand.ks_banks   = ks;
            cand.q_banks    = qb;
            cand.o_banks    = 2u;
            cand.base       = base_a;

            for (uint32_t b = 0u; b < ks; ++b) {
                if (k_bf16_b > 0ULL) { cand.k_va[b] = cur; cur += k_bf16_b; }
                cand.s_va[b]   = cur; cur += s_b;
                cand.kf8_va[b] = cur; cur += kf8_b;
                cand.ksc_va[b] = cur; cur += ksc_b;
                if (use_col_sc) {
                    cand.vf8_va[b]  = cur; cur += vf8_b;
                    cand.vgsc_va[b] = cur; cur += vgsc_b;
                }
            }
            for (uint32_t b = 0u; b < qb; ++b) {
                cand.qf8_va[b] = cur; cur += qf8_b;
                cand.qsc_va[b] = cur; cur += qsc_b;
            }
            for (uint32_t b = 0u; b < 2u; ++b) {
                cand.p_va[b]  = cur; cur += p_b;
                cand.o_va[b]  = cur; cur += o_b;
                cand.ml_va[b] = cur; cur += ml_b;
            }
            cand.oacc_va  = cur; cur += oacc_b;
            cand.mlacc_va = cur; cur += mlacc_b;

            if (cur <= cap_end) {
                cand.total_bytes = cur - base_a;
                cand.ready       = true;
                return cand;
            }
        }
        return out;
    }

    std::vector<MmeAttnFp8SramRegion> regions() const {
        std::vector<MmeAttnFp8SramRegion> regs;
        if (!ready) return regs;
        const uint64_t k_bf16_b = fp8_pv ? 0ULL : detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnBk * 2ULL);
        const uint64_t s_b      = detail::align_up_256(uint64_t(kMmeAttnBk) * m_tile * 4ULL);
        const uint64_t p_b      = detail::align_up_256(uint64_t(kMmeAttnBk) * m_tile * (fp8_pv ? 1ULL : 2ULL));
        const uint64_t o_b      = detail::align_up_256(uint64_t(kMmeAttnDim) * m_tile * 4ULL);
        const uint64_t ml_b     = detail::align_up_256(4ULL * m_tile * 4ULL);
        const uint64_t oacc_b   = detail::align_up_256(uint64_t(kMmeAttnDim) * m_tile * 4ULL);
        const uint64_t mlacc_b  = detail::align_up_256(2ULL * m_tile * 4ULL);
        const uint64_t qf8_b    = detail::align_up_256(uint64_t(kMmeAttnDim) * m_tile);
        const uint64_t qsc_b    = detail::align_up_256(uint64_t(m_tile) * sizeof(float));
        const uint64_t kf8_b    = detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnBk);
        const uint64_t ksc_b    = detail::align_up_256(uint64_t(kMmeAttnBk) * sizeof(float));
        const uint64_t vf8_b    = col_scaled ? detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnBk) : 0ULL;
        const uint64_t vgsc_b   = col_scaled ? detail::align_up_256(64ULL * 2ULL * sizeof(float)) : 0ULL;

        for (uint32_t b = 0u; b < ks_banks; ++b) {
            if (k_bf16_b > 0ULL) regs.push_back({"K_bf16", k_va[b], k_bf16_b});
            regs.push_back({"S_f32", s_va[b], s_b});
            regs.push_back({"K_f8", kf8_va[b], kf8_b});
            regs.push_back({"k_scale", ksc_va[b], ksc_b});
            if (col_scaled) {
                regs.push_back({"V_f8", vf8_va[b], vf8_b});
                regs.push_back({"v_gscale", vgsc_va[b], vgsc_b});
            }
        }
        for (uint32_t b = 0u; b < q_banks; ++b) {
            regs.push_back({"Q_f8", qf8_va[b], qf8_b});
            regs.push_back({"q_scale", qsc_va[b], qsc_b});
        }
        for (uint32_t b = 0u; b < o_banks; ++b) {
            regs.push_back({fp8_pv ? "P_f8" : "P_bf16", p_va[b], p_b});
            regs.push_back({"O_f32", o_va[b], o_b});
            regs.push_back({"ml_f32", ml_va[b], ml_b});
        }
        regs.push_back({"O_acc", oacc_va, oacc_b});
        regs.push_back({"ml_acc", mlacc_va, mlacc_b});
        return regs;
    }
};

inline bool mme_attn_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

struct MmeAttnLayerPlan {
    int32_t  layer_idx        = -1;
    uint32_t rows             = 0u;
    uint32_t block_tokens     = 0u;
    uint32_t num_cache_blocks = 0u;
    uint32_t read_blocks      = 0u;
    uint32_t ring_rows        = 0u;
    uint32_t ring_slots       = 0u;
    uint32_t list_width       = 0u;
    uint32_t sliding_window   = 0u;
    uint32_t scale_log2e_bits = 0u;
    bool     has_oncard_dense_emit = false;
    bool     idx_use_cand          = false;
    uint32_t idx_ratio             = 0u;
    uint32_t idx_topk              = 0u;
    uint32_t idx_full_slots        = 0u;
    uint32_t idx_cand_mc           = 0u;
    uint32_t idx_cand_src_slots    = 0u;

    uint64_t q_va             = 0ULL;
    uint64_t bt_va            = 0ULL;
    uint64_t seq_meta_va      = 0ULL;
    uint64_t mask_va          = 0ULL;
    uint64_t row_slots_va     = 0ULL;

    ::ge::BlockTpcTensor k_cache_t{};
    ::ge::BlockTpcTensor win_cache_t{};
    ::ge::BlockTpcTensor out_t{};
    ::ge::BlockTpcTensor attn_sink_t{};
};

struct MmeAttnPlanIndex {
    bool                                          attempted          = false;
    bool                                          usable             = false;
    bool                                          fp8_usable         = false;
    bool                                          fp8_pv_usable      = false;
    bool                                          deep_usable        = false;
    bool                                          deep_fp8_usable    = false;
    bool                                          deep_fp8_pv_usable = false;
    uint32_t                                      rows               = 0u;
    uint32_t                                      bq                 = kMmeAttnBq;
    uint32_t                                      m_tile             = kMmeAttnMTile;
    uint32_t                                      deep_bq            = 0u;
    uint32_t                                      deep_m_tile        = 0u;
    uint64_t                                      epoch              = 0ULL;
    std::array<::ge::MmeDescriptorTemplate, kMmeAttnNumBkTiers> tmpl_qk{};
    std::array<::ge::MmeDescriptorTemplate, kMmeAttnNumBkTiers> tmpl_pv{};
    std::array<::ge::MmeDescriptorTemplate, kMmeAttnNumBkTiers> tmpl_qk_f8{};
    std::array<::ge::MmeDescriptorTemplate, kMmeAttnNumBkTiers> tmpl_pv_f8{};
    std::array<::ge::MmeDescriptorTemplate, kMmeAttnNumBkTiers> tmpl_qk_deep{};
    std::array<::ge::MmeDescriptorTemplate, kMmeAttnNumBkTiers> tmpl_pv_deep{};
    std::array<::ge::MmeDescriptorTemplate, kMmeAttnNumBkTiers> tmpl_qk_deep_f8{};
    std::array<::ge::MmeDescriptorTemplate, kMmeAttnNumBkTiers> tmpl_pv_deep_f8{};
    std::array<CompactMmeFootprint, kMmeAttnNumBkTiers> fp_qk{};
    std::array<CompactMmeFootprint, kMmeAttnNumBkTiers> fp_pv{};
    std::array<CompactMmeFootprint, kMmeAttnNumBkTiers> fp_qk_f8{};
    std::array<CompactMmeFootprint, kMmeAttnNumBkTiers> fp_pv_f8{};
    std::array<CompactMmeFootprint, kMmeAttnNumBkTiers> fp_qk_deep{};
    std::array<CompactMmeFootprint, kMmeAttnNumBkTiers> fp_pv_deep{};
    std::array<CompactMmeFootprint, kMmeAttnNumBkTiers> fp_qk_deep_f8{};
    std::array<CompactMmeFootprint, kMmeAttnNumBkTiers> fp_pv_deep_f8{};
    const ::ge::MmeDescriptorTemplate& qk_tmpl(uint32_t bk) const noexcept {
        return tmpl_qk[mme_attn_bk_tier_idx(bk)];
    }
    const ::ge::MmeDescriptorTemplate& pv_tmpl(uint32_t bk) const noexcept {
        return tmpl_pv[mme_attn_bk_tier_idx(bk)];
    }
    const ::ge::MmeDescriptorTemplate& qk_f8_tmpl(uint32_t bk) const noexcept {
        return tmpl_qk_f8[mme_attn_bk_tier_idx(bk)];
    }
    const ::ge::MmeDescriptorTemplate& pv_f8_tmpl(uint32_t bk) const noexcept {
        return tmpl_pv_f8[mme_attn_bk_tier_idx(bk)];
    }
    const ::ge::MmeDescriptorTemplate& qk_tmpl_for(uint32_t eff_bq, uint32_t bk) const noexcept {
        const uint32_t ti = mme_attn_bk_tier_idx(bk);
        return (deep_usable && eff_bq == deep_bq) ? tmpl_qk_deep[ti] : tmpl_qk[ti];
    }
    const ::ge::MmeDescriptorTemplate& pv_tmpl_for(uint32_t eff_bq, uint32_t bk) const noexcept {
        const uint32_t ti = mme_attn_bk_tier_idx(bk);
        return (deep_usable && eff_bq == deep_bq) ? tmpl_pv_deep[ti] : tmpl_pv[ti];
    }
    const ::ge::MmeDescriptorTemplate& qk_f8_tmpl_for(uint32_t eff_bq, uint32_t bk) const noexcept {
        const uint32_t ti = mme_attn_bk_tier_idx(bk);
        return (deep_fp8_usable && eff_bq == deep_bq) ? tmpl_qk_deep_f8[ti] : tmpl_qk_f8[ti];
    }
    const ::ge::MmeDescriptorTemplate& pv_f8_tmpl_for(uint32_t eff_bq, uint32_t bk) const noexcept {
        const uint32_t ti = mme_attn_bk_tier_idx(bk);
        return (deep_fp8_pv_usable && eff_bq == deep_bq) ? tmpl_pv_deep_f8[ti] : tmpl_pv_f8[ti];
    }
    const CompactMmeFootprint& qk_fp_for(uint32_t eff_bq, uint32_t ti) const noexcept {
        return (deep_usable && eff_bq == deep_bq) ? fp_qk_deep[ti] : fp_qk[ti];
    }
    const CompactMmeFootprint& pv_fp_for(uint32_t eff_bq, uint32_t ti) const noexcept {
        return (deep_usable && eff_bq == deep_bq) ? fp_pv_deep[ti] : fp_pv[ti];
    }
    const CompactMmeFootprint& qk_f8_fp_for(uint32_t eff_bq, uint32_t ti) const noexcept {
        return (deep_fp8_usable && eff_bq == deep_bq) ? fp_qk_deep_f8[ti] : fp_qk_f8[ti];
    }
    const CompactMmeFootprint& pv_f8_fp_for(uint32_t eff_bq, uint32_t ti) const noexcept {
        return (deep_fp8_pv_usable && eff_bq == deep_bq) ? fp_pv_deep_f8[ti] : fp_pv_f8[ti];
    }
    std::unordered_map<int32_t, MmeAttnLayerPlan> layers;
    std::array<uint8_t, 128>                      layer_mask{};
    std::array<uint8_t, 128>                      owner_rank{};
    std::array<uint8_t, 128>                      tile_group_id{};
};

struct MmeAttnCache {
    RoceFp32Kernel k_gather{};
    RoceFp32Kernel k_softmax{};
    RoceFp32Kernel k_merge{};
    RoceFp32Kernel k_bf16_to_f8{};
    RoceFp32Kernel k_cascade_merge{};
    bool           gather_borrowed        = false;
    bool           softmax_borrowed       = false;
    bool           merge_borrowed         = false;
    bool           bf16_to_f8_borrowed    = false;
    bool           cascade_merge_borrowed = false;
    uint64_t       gather_va = 0ULL, gather_hash = 0ULL;
    uint64_t       softmax_va = 0ULL, softmax_hash = 0ULL;
    uint64_t       merge_va = 0ULL, merge_hash = 0ULL;
    uint64_t       bf16_to_f8_va = 0ULL, bf16_to_f8_hash = 0ULL;
    uint64_t       cascade_merge_va = 0ULL, cascade_merge_hash = 0ULL;
    bool           gather_sv = false, softmax_sv = false, merge_sv = false;
    bool           bf16_to_f8_sv = false, cascade_merge_sv = false;
    bool           kernels_tried = false;
    bool           logged_active = false;
    bool           logged_cascade_active = false;
    std::unordered_map<uint64_t, uint8_t> logged_plans;

    // Lazy HBM accumulator pool for Cascade Prefix Attention (`BANZ_DSV41_CASCADE_PREFIX_ATTN=1`).
    // Allocated ONLY when a shared prefix is detected (`0 B` overhead otherwise).
    ::ge::HbmAlloc cascade_acc_hbm{};
    uint64_t       cascade_acc_cap = 0ULL;
    uint64_t       cascade_hits    = 0ULL;
    uint64_t       cascade_prefix_gathers_saved = 0ULL;

    // Donor ChainOpSpec + Compiled Static ECB template cache (`BANZ_DSV41_MME_ATTN_REUSE_DONOR_ECB=1`,
    // `BANZ_DSV41_MME_ATTN_DONOR_ECB_PATCH=1`):
    // Reader layers sharing a donor's exact tile layout binary-patch only the 5 layer-specific VAs
    // (`k_cache_t`, `win_cache_t`, `q_va`, `out_t`, `attn_sink_t`) into the pre-compiled Static ECB
    // and stream directly to a `host_shared` ring, skipping both `build_pingpong_ops` and `compile_chain_stage1`.
    struct DonorVaPatchOff {
        uint32_t off_lo = UINT32_MAX;
        uint32_t off_hi = UINT32_MAX;
    };
    struct DonorMmeQkPatchOff {
        uint32_t off_lo       = UINT32_MAX;
        uint32_t off_hi       = UINT32_MAX;
        int64_t  delta_from_q = 0; // signed offset from lp.q_va (q_off + ed->delta_a)
    };
    struct DonorCompiledEcb {
        bool     attempted          = false;
        bool     valid              = false;
        uint64_t owner_inst_id      = 0ULL;
        uint64_t kernel_epoch       = 0ULL;
        uint32_t op_count           = 0u;
        uint32_t tpc_op_count       = 0u;
        uint32_t mme_op_count       = 0u;
        uint32_t barrier_count      = 0u;
        uint32_t mme_eb_emitted     = 0u;
        uint32_t mme_eb_elided      = 0u;
        uint32_t mme_eb_deferred    = 0u;
        uint16_t tpc_stat_chunks    = 0u;
        uint16_t tpc_eng_off_chunks = 0u;
        bool     tpc_single_static  = false;
        uint16_t mme_stat_chunks    = 0u;
        uint16_t mme_eng_off_chunks = 0u;
        bool     mme_single_static  = false;
        std::vector<uint8_t> tpc_img;
        std::vector<uint8_t> mme_img;
        ::ge::BlockTpcTensor donor_k_cache_t{};
        ::ge::BlockTpcTensor donor_win_cache_t{};
        ::ge::BlockTpcTensor donor_out_t{};
        ::ge::BlockTpcTensor donor_attn_sink_t{};
        bool has_gather    = false;
        bool has_merge_fin = false;
        std::vector<DonorVaPatchOff>    k_cache_offs;
        std::vector<DonorVaPatchOff>    win_cache_offs;
        std::vector<DonorVaPatchOff>    out_offs;
        std::vector<DonorVaPatchOff>    sink_offs;
        std::vector<DonorMmeQkPatchOff> qk_a_offs;
    };
    struct DonorEcbRing {
        static constexpr uint32_t kDefaultMiB = 16u;
        void*                 owner_scal       = nullptr;
        uint64_t              owner_inst_id    = 0ULL;
        uint64_t              kernel_epoch     = 0ULL;
        void*                 fn_scal_free_buf = nullptr;
        void*                 ring_scal_buf    = nullptr;
        uint8_t*              ring_host        = nullptr;
        uint64_t              ring_dev_va      = 0ULL;
        uint32_t              ring_core_addr   = 0u;
        uint32_t              ring_bytes       = 0u;
        bool                  ring_ready       = false;
        bool                  sync_cfg_ready   = false;
        bool                  init_failed      = false;
        ::ge::ChainSyncConfig sync_cfg{};
        ::ge::detail::TempEcbRing ring{};

        ~DonorEcbRing() noexcept { free_ring(); }

        void clear() noexcept {
            ring.clear();
            free_ring();
            sync_cfg_ready = false;
            init_failed    = false;
            owner_scal     = nullptr;
            owner_inst_id  = 0ULL;
            kernel_epoch   = 0ULL;
        }

        bool ensure_ready(::ge::DirectScalCard& dev) noexcept {
            if (owner_scal != nullptr &&
                (owner_scal != dev.scal_handle() || owner_inst_id != dev.scal_instance_id() ||
                 kernel_epoch != dev.kernel_epoch())) {
                clear();
            }
            if (ring_ready && sync_cfg_ready) return true;
            if (init_failed) return false;
#if !defined(__unix__)
            (void)dev;
            init_failed = true;
            return false;
#else
            void* scal = dev.scal_handle();
            if (scal == nullptr) return false;
            struct ScalPoolBufInfoAbi {
                void*    pool;
                uint64_t size;
                void*    host_address;
                uint64_t device_address;
                uint32_t core_address;
                uint32_t reserved;
            };
            struct ScalSoPoolInfoAbi {
                uint64_t smBaseAddr;
                uint32_t smIndex;
                uint32_t baseIdx;
                uint32_t size;
                uint32_t reserved;
            };
            using FnGetByName = int (*)(void*, const char*, void**);
            using FnAllocBuf  = int (*)(void*, uint64_t, void**);
            using FnFreeBuf   = int (*)(void*);
            using FnBufInfo   = int (*)(void*, ScalPoolBufInfoAbi*);
            using FnPoolInfo  = int (*)(void*, ScalSoPoolInfoAbi*);

            auto fn_pool     = reinterpret_cast<FnGetByName>(dlsym(RTLD_DEFAULT, "scal_get_pool_handle_by_name"));
            auto fn_alloc    = reinterpret_cast<FnAllocBuf>(dlsym(RTLD_DEFAULT, "scal_allocate_buffer"));
            auto fn_free     = reinterpret_cast<FnFreeBuf>(dlsym(RTLD_DEFAULT, "scal_free_buffer"));
            auto fn_binfo    = reinterpret_cast<FnBufInfo>(dlsym(RTLD_DEFAULT, "scal_buffer_get_info"));
            auto fn_so_pool  = reinterpret_cast<FnGetByName>(dlsym(RTLD_DEFAULT, "scal_get_so_pool_handle_by_name"));
            auto fn_so_info  = reinterpret_cast<FnPoolInfo>(dlsym(RTLD_DEFAULT, "scal_so_pool_get_info"));
            auto fn_mon_pool = reinterpret_cast<FnGetByName>(dlsym(RTLD_DEFAULT, "scal_get_so_monitor_handle_by_name"));
            auto fn_mon_info = reinterpret_cast<FnPoolInfo>(dlsym(RTLD_DEFAULT, "scal_monitor_pool_get_info"));
            if (!fn_pool || !fn_alloc || !fn_free || !fn_binfo ||
                !fn_so_pool || !fn_so_info || !fn_mon_pool || !fn_mon_info) {
                init_failed = true;
                return false;
            }
            fn_scal_free_buf = reinterpret_cast<void*>(fn_free);

            if (!sync_cfg_ready) {
                void* sp = nullptr;
                void* mp = nullptr;
                ScalSoPoolInfoAbi spi{}, mpi{};
                const uint32_t nt        = dev.chain_num_tpc();
                const uint32_t nm        = dev.chain_num_mme();
                const uint32_t need_sobs = ::ge::ChainSyncConfig::kTotalSobs;
                const uint32_t need_mons = nt + nm;
                if (nt == 0u || nt > 24u || nm == 0u || nm > 2u ||
                    fn_so_pool(scal, "network_gp_sos_2", &sp) != 0 || sp == nullptr ||
                    fn_mon_pool(scal, "network_gp_monitors_2", &mp) != 0 || mp == nullptr ||
                    fn_so_info(sp, &spi) != 0 || fn_mon_info(mp, &mpi) != 0 ||
                    spi.smIndex != mpi.smIndex || spi.size < need_sobs || mpi.size < need_mons) {
                    init_failed = true;
                    return false;
                }
                sync_cfg                  = ::ge::ChainSyncConfig{};
                sync_cfg.sm_index         = spi.smIndex;
                sync_cfg.sm_base_addr     = (spi.smBaseAddr != 0ULL)
                                                ? spi.smBaseAddr
                                                : (0x1000007FFC100000ULL + static_cast<uint64_t>(spi.smIndex) * 0x200000ULL);
                sync_cfg.num_tpc          = nt;
                sync_cfg.num_mme          = nm;
                sync_cfg.tpc_sink_sob_lbw = dev.tpc_sink_sob_lbw();
                const uint32_t sob_end    = spi.baseIdx + spi.size;
                for (uint32_t k = 0u; k < 4u; ++k) sync_cfg.tpc_sobs[k] = static_cast<uint16_t>(sob_end - 6u + k);
                for (uint32_t k = 4u; k < ::ge::ChainSyncConfig::kNumTpcSobs; ++k) {
                    sync_cfg.tpc_sobs[k] = static_cast<uint16_t>(sob_end - 18u + (k - 4u));
                }
                for (uint32_t k = 0u; k < 2u; ++k) sync_cfg.mme_sobs[k] = static_cast<uint16_t>(sob_end - 2u + k);
                for (uint32_t k = 2u; k < ::ge::ChainSyncConfig::kNumMmeSobs; ++k) {
                    sync_cfg.mme_sobs[k] = static_cast<uint16_t>(sob_end - 24u + (k - 2u));
                }
                const uint32_t mon_start = mpi.baseIdx + mpi.size - need_mons;
                for (uint32_t i = 0u; i < nt; ++i) sync_cfg.mon_tpc[i] = static_cast<uint16_t>(mon_start + i);
                for (uint32_t j = 0u; j < nm; ++j) sync_cfg.mon_mme[j] = static_cast<uint16_t>(mon_start + nt + j);
                sync_cfg_ready = true;
            }
            if (!ring_ready) {
                void* host_pool = nullptr;
                if (fn_pool(scal, "host_shared", &host_pool) != 0 || host_pool == nullptr) {
                    init_failed = true;
                    return false;
                }
                static constexpr uint32_t kTryMiB[3] = {kDefaultMiB, 8u, 4u};
                for (uint32_t mib : kTryMiB) {
                    void* buf = nullptr;
                    const uint64_t bytes = static_cast<uint64_t>(mib) * 1024ULL * 1024ULL;
                    if (fn_alloc(host_pool, bytes, &buf) == 0 && buf != nullptr) {
                        ScalPoolBufInfoAbi bi{};
                        if (fn_binfo(buf, &bi) == 0 && bi.host_address != nullptr &&
                            bi.device_address != 0ULL && bi.core_address != 0u &&
                            (static_cast<uint64_t>(bi.core_address) + bytes) <= 0xFFFFFFFFULL) {
                            ring_scal_buf  = buf;
                            ring_host      = static_cast<uint8_t*>(bi.host_address);
                            ring_dev_va    = bi.device_address;
                            ring_core_addr = bi.core_address;
                            ring_bytes     = static_cast<uint32_t>(bytes);
                            ring_ready     = true;
                            break;
                        }
                        (void)fn_free(buf);
                    }
                }
            }
            if (ring_ready && sync_cfg_ready) {
                owner_scal    = scal;
                owner_inst_id = dev.scal_instance_id();
                kernel_epoch  = dev.kernel_epoch();
                return true;
            }
            init_failed = true;
            return false;
#endif
        }

        void free_ring() noexcept {
#if defined(__unix__)
            if (ring_scal_buf != nullptr && fn_scal_free_buf != nullptr) {
                using FnFreeBuf = int (*)(void*);
                (void)reinterpret_cast<FnFreeBuf>(fn_scal_free_buf)(ring_scal_buf);
            }
#endif
            ring_scal_buf  = nullptr;
            ring_host      = nullptr;
            ring_dev_va    = 0ULL;
            ring_core_addr = 0u;
            ring_bytes     = 0u;
            ring_ready     = false;
        }
    };
    struct DonorOpsEntry {
        uint64_t                                   key2             = 0ULL;
        uint32_t                                   scale_log2e_bits = 0u;
        uint32_t                                   scr_bank         = 0u;
        std::vector<::ge::ChainOpSpec>             ops;
        std::vector<uint32_t>                      gather_ops;
        std::vector<std::pair<uint32_t, uint64_t>> qk_ops;
        std::vector<uint32_t>                      merge_fin_ops;
        DonorCompiledEcb                           compiled_ecb{};
    };
    struct DonorSlotPlan {
        uint64_t              key2               = 0ULL;
        bool                  all_slots_disjoint = false;
        std::vector<uint32_t> tile_slots;
    };
    std::unordered_map<uint64_t, DonorOpsEntry> step_donor_ops;
    std::unordered_map<uint64_t, DonorSlotPlan> step_donor_slot_plans;
    DonorEcbRing                                donor_ecb_ring{};
    uint64_t                                    donor_ecb_hits       = 0ULL;
    uint64_t                                    donor_ecb_patch_hits = 0ULL;

    // Lightweight background pre-patcher (`BANZ_DSV41_MME_ATTN_ASYNC_LAUNCH=1`):
    // Pre-patches upcoming reader layers' `ChainOpSpec` vectors behind GPU compute.
    struct AsyncReaderPrep {
        struct Task {
            int32_t          layer_idx = -1;
            uint64_t         sig       = 0ULL;
            MmeAttnLayerPlan lp{};
            DonorOpsEntry    tmpl{};
        };
        std::mutex                      mu;
        std::condition_variable         cv;
        std::thread                     worker;
        std::vector<Task>               queue;
        bool                            stop = false;
        std::array<std::vector<::ge::ChainOpSpec>, 128> ready_ops{};
        std::array<std::atomic<uint64_t>, 128>          ready_sig{};

        AsyncReaderPrep() {
            for (auto& a : ready_sig) a.store(0ULL, std::memory_order_relaxed);
            worker = std::thread([this]() {
                for (;;) {
                    Task t{};
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&]() { return stop || !queue.empty(); });
                        if (stop) break;
                        t = std::move(queue.back());
                        queue.pop_back();
                    }
                    if (t.layer_idx >= 0 && t.layer_idx < 128) {
                        // Build locally outside `mu`, then publish under `mu` so CP4 multi-shard
                        // `try_take` and concurrent `worker` writes never race on `ready_ops[lid]`.
                        std::vector<::ge::ChainOpSpec> built = std::move(t.tmpl.ops);
                        for (uint32_t oi : t.tmpl.gather_ops) {
                            built[oi].tpc.tensors[0] = t.lp.k_cache_t;
                            built[oi].tpc.tensors[1] = t.lp.win_cache_t;
                        }
                        for (const auto& qk : t.tmpl.qk_ops) {
                            built[qk.first].mme_addr_a = t.lp.q_va + qk.second;
                        }
                        for (uint32_t oi : t.tmpl.merge_fin_ops) {
                            built[oi].tpc.tensors[4] = t.lp.out_t;
                            built[oi].tpc.tensors[6] = t.lp.attn_sink_t;
                        }
                        const std::lock_guard<std::mutex> lk(mu);
                        if (!stop) {
                            ready_ops[static_cast<size_t>(t.layer_idx)] = std::move(built);
                            ready_sig[static_cast<size_t>(t.layer_idx)].store(t.sig, std::memory_order_release);
                        }
                    }
                }
            });
        }
        ~AsyncReaderPrep() {
            {
                const std::lock_guard<std::mutex> lk(mu);
                stop = true;
                queue.clear();
            }
            cv.notify_one();
            if (worker.joinable()) worker.join();
        }
        void reset_step() {
            const std::lock_guard<std::mutex> lk(mu);
            queue.clear();
            for (auto& a : ready_sig) a.store(0ULL, std::memory_order_relaxed);
        }
        void enqueue(int32_t lid, uint64_t sig, const MmeAttnLayerPlan& lp, const DonorOpsEntry& donor) {
            if (lid < 0 || lid >= 128) return;
            Task t{};
            t.layer_idx          = lid;
            t.sig                = sig;
            t.lp                 = lp;
            t.tmpl.ops           = donor.ops;
            t.tmpl.gather_ops    = donor.gather_ops;
            t.tmpl.qk_ops        = donor.qk_ops;
            t.tmpl.merge_fin_ops = donor.merge_fin_ops;
            {
                const std::lock_guard<std::mutex> lk(mu);
                if (queue.size() >= 16u) return;
                queue.push_back(std::move(t));
            }
            cv.notify_one();
        }
        bool try_take(int32_t lid, uint64_t sig, std::vector<::ge::ChainOpSpec>& out) {
            if (lid < 0 || lid >= 128) return false;
            if (ready_sig[static_cast<size_t>(lid)].load(std::memory_order_acquire) != sig) return false;
            const std::lock_guard<std::mutex> lk(mu);
            if (ready_sig[static_cast<size_t>(lid)].load(std::memory_order_relaxed) != sig) return false;
            out.swap(ready_ops[static_cast<size_t>(lid)]);
            ready_sig[static_cast<size_t>(lid)].store(0ULL, std::memory_order_relaxed);
            return true;
        }
    };
    std::unique_ptr<AsyncReaderPrep> async_reader_prep;

    // 12-bank per-q_chunk HBM staging: bank 0 (kind 0/1), bank 1 (kind 3), banks 2..11 (middle kinds 2,4..12);
    // when n_qchunks <= 32 (rows <= 2048), unused upper half-banks (q_chunk + 32) provide 12 additional middle banks
    // (kinds 13..24 -> up to 24 K-tiles/q_chunk = 24,576 unique keys with 0 collisions and 100% reader skip_h2d at 8K-16K).
    // 768 x 16 KiB + 16 KiB dummy (12.02 MiB, fits within 16 MiB dev.scratch_bytes()).
    static constexpr uint32_t kMaxQChunks   = 64u;
    static constexpr uint32_t kScrBanks     = 12u;
    static constexpr uint32_t kTotalSlots   = kMaxQChunks * kScrBanks;
    static constexpr uint64_t kSlotBytes    = 16384ULL;
    static constexpr uint32_t kTileWords128 = 6144u; // 24 KiB: upb[0..1023], usl[1024..2047], mask[2048..6143]
    static constexpr uint32_t kTotalSlots128 = 512u; // 512 x 24 KiB == 768 x 16 KiB == 12.0 MiB (0 extra HBM)
    static constexpr uint32_t tile_words_for_bq(uint32_t bq) noexcept {
        return (bq > 64u) ? kTileWords128 : kTileWords;
    }
    static constexpr uint64_t slot_bytes_for_bq(uint32_t bq) noexcept {
        return uint64_t(tile_words_for_bq(bq)) * sizeof(uint32_t);
    }
    static constexpr uint32_t max_slots_for_bq(uint32_t bq) noexcept {
        return (bq > 64u) ? kTotalSlots128 : kTotalSlots;
    }
    // Dual ping-pong HBM scratch banks (bank = owner_rank[lid] & 1): group g H2D overlaps group g-1 silicon compute!
    ::ge::HbmAlloc hbm_scr[2]{};
    uint64_t       u_pb_va = 0ULL, u_sl_va = 0ULL, mask_hbm_va = 0ULL, dummy_va = 0ULL;
    std::vector<uint32_t> h_batch_stage;
    std::vector<const ::ge::PreparedChain*> h_batch_ch;
    std::vector<uint32_t> h_grp_slots;
    std::vector<::ge::ChainOpSpec> h_ops_scratch;
    mutable std::vector<::ge::ChainOpSpec> h_ops_pool;
    const void*     last_hbm_scr_metas[2] = {nullptr, nullptr};
    uint64_t        last_hbm_scr_tag[2]   = {0ULL, 0ULL};
    size_t          last_hbm_scr_cnt[2]   = {0u, 0u};
    uint64_t        hbm_scr_tgt[2]        = {0ULL, 0ULL};

    // Dual/triple-bank SRAM tile layout inside d.slots()[0]:
    //   Single-bank (avail < 24 MiB): 11.0 MiB
    //   Dual-bank ping-pong (avail >= 24 MiB): 20.0 MiB out of ~46 MiB free during attention
    //   Triple-bank KS QK-ahead (avail >= 25.1 MiB, BANZ_DSV41_MME_ATTN_KS3=1): +5.0 MiB (K[2] + S[2])
    //   Quad-bank KS4 paired-wave (avail >= 30.1 MiB, BANZ_DSV41_MME_ATTN_KS4=1): +5.0 MiB (K[3] + S[3], halves I-cache flushes)
    //   Per bank b in {0, 1}: K (1.0 MiB), S (4.0 MiB), P (2.0 MiB), O (2.0 MiB), ml (16 KiB)
    //   Shared accumulators:  O_acc (2.0 MiB), ml_acc (8 KiB)
    //   Optional fused FP8 extension (BANZ_DSV41_MME_ATTN_FP8=1; direct FP32 MME outputs, P_f8 aliases sram_p_va):
    //     3-bank KS FP8 (+3.02 MiB): Q_f8[3] (1.5 MiB), q_sc[3] (12 KiB), K_f8[3] (1.5 MiB), k_sc[3] (12 KiB)
    //     2-bank fallback (+2.02 MiB): Q_f8[2] (1.0 MiB), q_sc[2] (8 KiB), K_f8[2] (1.0 MiB), k_sc[2] (8 KiB)
    uint64_t sram_k_va[4]     = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t sram_s_va[4]     = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t sram_p_va[2]     = {0ULL, 0ULL};
    uint64_t sram_o_va[2]     = {0ULL, 0ULL};
    uint64_t sram_ml_va[2]    = {0ULL, 0ULL};
    uint64_t sram_oacc_va     = 0ULL;
    uint64_t sram_mlacc_va    = 0ULL;
    // Separate bq=128 (M=2048) 2-bank dual ping-pong SRAM layout (38.08 MiB) aliasing d.slots()[0].
    uint64_t sram128_k_va[2]  = {0ULL, 0ULL};
    uint64_t sram128_s_va[2]  = {0ULL, 0ULL};
    uint64_t sram128_p_va[2]  = {0ULL, 0ULL};
    uint64_t sram128_o_va[2]  = {0ULL, 0ULL};
    uint64_t sram128_ml_va[2] = {0ULL, 0ULL};
    uint64_t sram128_oacc_va  = 0ULL;
    uint64_t sram128_mlacc_va = 0ULL;
    // Separate bq=128 (M=2048) 3-KS + 2-P + 1-O SRAM layout (43.08 MiB <= 44 MiB) aliasing d.slots()[0]:
    // eliminates the serial MME softmax bubble on every bq=128 tile (QK(t+1) overlaps SM(t) + M(t-1)).
    uint64_t sram128_ks3_k_va[3]   = {0ULL, 0ULL, 0ULL};
    uint64_t sram128_ks3_s_va[3]   = {0ULL, 0ULL, 0ULL};
    uint64_t sram128_ks3_p_va[2]   = {0ULL, 0ULL};
    uint64_t sram128_ks3_o_va      = 0ULL;
    uint64_t sram128_ks3_ml_va[2]  = {0ULL, 0ULL};
    uint64_t sram128_ks3_oacc_va   = 0ULL;
    uint64_t sram128_ks3_mlacc_va  = 0ULL;
    uint64_t sram_qf8_va[3]   = {0ULL, 0ULL, 0ULL};
    uint64_t sram_qsc_va[3]   = {0ULL, 0ULL, 0ULL};
    uint64_t sram_kf8_va[3]   = {0ULL, 0ULL, 0ULL};
    uint64_t sram_ksc_va[3]   = {0ULL, 0ULL, 0ULL};
    MmeAttnFp8SramPlan sram64_fp8_qk{};
    MmeAttnFp8SramPlan sram64_fp8_pv{};
    MmeAttnFp8SramPlan sram128_fp8_qk{};
    MmeAttnFp8SramPlan sram128_fp8_pv{};
    bool     sram_dual_bank       = false;
    bool     sram128_dual_bank    = false;
    bool     sram128_ks3_ready    = false;
    bool     sram_ks3_ready       = false;
    bool     sram_ks4_ready       = false;
    bool     sram_fp8_ready       = false;
    bool     sram_fp8_ks3_ready   = false;
    bool     fp8_pv_sram_ready    = false;
    bool     sram128_fp8_ready    = false;
    bool     sram128_fp8_pv_ready = false;

    std::unordered_map<uint64_t, MmeAttnPlanIndex> plans;

    // Cached single-tile (5-op) and multi-tile dual-bank ping-pong (5*N-op) PreparedChains.
    static constexpr uint64_t kSingleTileKey2 = 0x53494E474C453130ULL;
    struct ChainEntry {
        ::ge::PreparedChain ch{};
        uint64_t            key2     = 0ULL;
        uint64_t            last_use = 0ULL;
    };
    struct SeenGroupEntry {
        uint64_t key2 = 0ULL;
        uint32_t hits = 0u;
    };
    std::unordered_map<uint64_t, ChainEntry>     chains;
    std::unordered_map<uint64_t, SeenGroupEntry> seen_group_keys;
    uint64_t                                 use_tick = 0ULL;

    // Per-step D2H cache (cleared via begin_step()).
    struct HostSeqMetaView {
        const int32_t* ptr  = nullptr;
        size_t         ints = 0u;
    };
    std::vector<int32_t>                             h_row_slots;
    bool                                             have_row_slots = false;
    std::unordered_map<uint64_t, HostSeqMetaView>    host_seq_meta;
    std::unordered_map<uint64_t, HostSeqMetaView>    host_mask_lists;
    std::unordered_map<uint64_t, std::vector<int32_t>> step_seq_meta;
    std::vector<int32_t>                               scratch_mask_buf;
    // Zero-copy PMMU-mapped THP host buffer for lp.mask_va D2H (eliminates 16 MiB split + 17.83 MiB CPU memcpy/layer).
    void*                                              mask_dma_host   = nullptr;
    uint64_t                                           mask_dma_dev_va = 0ULL;
    size_t                                             mask_dma_bytes  = 0u;
    bool                                               mask_dma_failed = false;
    // Keyed by (bt_va, slot): 1 row of block_tables per unique active slot.
    std::unordered_map<uint64_t, std::vector<int32_t>> step_bt_rows;

    // Reusable deduplication open-addressing hash table (65536 slots, epoch stamped, 0 allocs).
    static constexpr uint32_t kHtMask = 65535u;
    std::vector<uint64_t> ht_keys;
    std::vector<uint32_t> ht_vals;
    std::vector<uint32_t> ht_epoch;
    uint32_t              cur_ht_epoch = 1u;

    static constexpr uint32_t kTileWords = 4096u; // 16 KiB: upb[0..1023], usl[1024..2047], mask[2048..4095]
    struct TileMeta {
        uint32_t qc       = 0u;
        uint32_t kind     = 0u;
        uint32_t slab_idx = 0u;
        size_t   slab_off = 0u;
        uint32_t bk       = kMmeAttnBk;
    };
    // Packed 4B epoch+uid entry: `(uint32_t(ep16) << 16) | uid16` fits 8K context in 32 KiB L1D cache.
    struct BuildWorkerScratch {
        std::vector<uint32_t> ring_tab, comp_tab;
        uint16_t              flat_epoch = 1u;
        std::vector<uint64_t> ht_keys;
        std::vector<uint32_t> ht_vals;
        std::vector<uint32_t> ht_epoch;
        uint32_t              cur_ht_epoch = 1u;
        std::vector<TileMeta> metas;
        std::vector<uint32_t> slab;
        size_t                slab_used = 0u;
        uint32_t              max_u = 0u;
        uint64_t              fast_cnt = 0u;
    };
    struct BuildThreadPool {
        using TaskFn = void (*)(void*, uint32_t, uint32_t, uint32_t);
        std::mutex               mu;
        std::condition_variable  cv_work;
        std::condition_variable  cv_done;
        std::vector<std::thread> workers;
        TaskFn                   fn_ptr         = nullptr;
        void*                    fn_ctx         = nullptr;
        uint64_t                 gen            = 0u;
        uint32_t                 n_qchunks      = 0u;
        uint32_t                 n_thr          = 1u;
        uint32_t                 active_claimed = 0u;
        std::atomic<uint32_t>    remaining{0u};
        bool                     stop           = false;

        explicit BuildThreadPool(uint32_t num_workers) {
            workers.reserve(num_workers);
            for (uint32_t w = 0u; w < num_workers; ++w) {
                workers.emplace_back([this]() {
                    uint64_t seen = 0u;
                    for (;;) {
                        TaskFn   cur_fn  = nullptr;
                        void*    cur_ctx = nullptr;
                        uint32_t tid     = 0u;
                        uint32_t cur_n   = 1u;
                        uint32_t cur_nqc = 0u;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_work.wait(lk, [&]() {
                                return stop || (gen != seen && active_claimed < n_thr);
                            });
                            if (stop) break;
                            seen    = gen;
                            tid     = active_claimed++;
                            cur_n   = n_thr;
                            cur_nqc = n_qchunks;
                            cur_fn  = fn_ptr;
                            cur_ctx = fn_ctx;
                        }
                        if (cur_fn != nullptr) {
                            const uint32_t b = (cur_nqc * tid) / cur_n;
                            const uint32_t e = (cur_nqc * (tid + 1u)) / cur_n;
                            cur_fn(cur_ctx, tid, b, e);
                        }
                        if (remaining.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                            const std::lock_guard<std::mutex> lk(mu);
                            cv_done.notify_one();
                        }
                    }
                });
            }
        }
        ~BuildThreadPool() {
            {
                const std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (auto& th : workers) {
                if (th.joinable()) th.join();
            }
        }
        template <typename Fn>
        void run(uint32_t threads, uint32_t nqc, Fn&& task) {
            if (threads <= 1u || workers.empty()) {
                task(0u, 0u, nqc);
                return;
            }
            const uint32_t eff_thr = std::min<uint32_t>(threads, static_cast<uint32_t>(workers.size()) + 1u);
            auto thunk = [](void* ctx, uint32_t t, uint32_t b, uint32_t e) {
                (*static_cast<std::remove_reference_t<Fn>*>(ctx))(t, b, e);
            };
            const uint32_t need_workers = eff_thr - 1u;
            {
                const std::lock_guard<std::mutex> lk(mu);
                fn_ptr         = thunk;
                fn_ctx         = static_cast<void*>(&task);
                n_thr          = eff_thr;
                n_qchunks      = nqc;
                active_claimed = 1u;
                remaining.store(need_workers, std::memory_order_relaxed);
                ++gen;
            }
            if (need_workers >= static_cast<uint32_t>(workers.size())) {
                cv_work.notify_all();
            } else {
                for (uint32_t k = 0u; k < need_workers; ++k) cv_work.notify_one();
            }
            task(0u, 0u, nqc / eff_thr);
            if (remaining.load(std::memory_order_acquire) != 0u) {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&]() { return remaining.load(std::memory_order_acquire) == 0u; });
            }
        }
    };
    std::unique_ptr<BuildThreadPool> build_pool;
    std::vector<BuildWorkerScratch> build_workers;
    static constexpr uint32_t kMaxBuildWorkers = 16u;
    static constexpr uint32_t kMaxSharedSlabs  = 32u;
    static constexpr uint32_t kMaxShardRanks   = 8u;
    struct ShardSlice {
        std::vector<TileMeta>                               metas;
        std::array<std::vector<uint32_t>, kMaxBuildWorkers> slabs;
        std::array<size_t, kMaxBuildWorkers>                slab_used{};
        uint32_t                                            max_u = 0u;
    };
    struct SharedLayerTiles {
        std::vector<TileMeta>                                         metas;
        std::array<std::vector<uint32_t>, kMaxSharedSlabs>            slabs;
        std::array<size_t, kMaxSharedSlabs>                           slab_used{};
        std::array<const uint32_t*, kMaxSharedSlabs>                  slab_ptrs{};
        std::array<std::shared_ptr<const ShardSlice>, kMaxShardRanks> shard_refs{};
        uint32_t                                                      bq        = kMmeAttnBq;
        uint32_t                                                      max_u     = 0u;
        uint64_t                                                      built_tag = 0ULL;

        const uint32_t* slab_ptr(size_t idx) const noexcept {
            return slab_ptrs[idx] != nullptr ? slab_ptrs[idx] : slabs[idx].data();
        }
    };
    struct SharedMmeAttnState {
        struct ShardRendezvous {
            uint64_t                                                      gen     = 0ULL;
            uint32_t                                                      arrived = 0u;
            std::array<std::shared_ptr<const ShardSlice>, kMaxShardRanks> slices{};
        };
        std::mutex                                               mu;
        std::condition_variable                                  cv;
        uint64_t                                                 last_cleared_gen = 0ULL;
        uint64_t                                                 shard_tag_seq    = 1ULL;
        std::array<uint64_t, 128>                                layer_gen{};
        std::array<uint8_t, 128>                                 layer_failed{};
        std::array<std::shared_ptr<const SharedLayerTiles>, 128> layers{};
        std::array<ShardRendezvous, 128>                         shards{};

        void clear_stale_if_new_step(uint64_t gen) {
            const std::lock_guard<std::mutex> lk(mu);
            if (last_cleared_gen == gen) return;
            last_cleared_gen = gen;
            for (size_t i = 0u; i < 128u; ++i) {
                if (layer_gen[i] != gen) layers[i].reset();
                if (shards[i].gen != gen) {
                    shards[i].arrived = 0u;
                    for (auto& sl : shards[i].slices) sl.reset();
                }
            }
        }

        void fail_layer(int32_t lid, uint64_t gen) {
            if (lid < 0 || lid >= 128) return;
            {
                const std::lock_guard<std::mutex> lk(mu);
                layers[size_t(lid)].reset();
                shards[size_t(lid)].arrived = 0u;
                for (auto& sl : shards[size_t(lid)].slices) sl.reset();
                layer_failed[size_t(lid)] = 1u;
                layer_gen[size_t(lid)]    = gen;
            }
            cv.notify_all();
        }

        static std::shared_ptr<SharedMmeAttnState> for_crew(const void* crew_key) {
            static std::mutex g_mu;
            static std::unordered_map<const void*, std::shared_ptr<SharedMmeAttnState>> g_map;
            const std::lock_guard<std::mutex> lk(g_mu);
            auto& sp = g_map[crew_key];
            if (!sp) sp = std::make_shared<SharedMmeAttnState>();
            return sp;
        }
    };
    struct CachedTiles {
        size_t                                  first     = 0u;
        size_t                                  count     = 0u;
        uint32_t                                bq        = kMmeAttnBq;
        uint32_t                                max_u     = 0u;
        uint64_t                                built_tag = 0ULL;
        std::shared_ptr<const SharedLayerTiles> shared;
    };
    uint64_t step_gen = 0ULL;
    uint64_t next_built_tag = 1ULL;
    std::array<std::shared_ptr<SharedLayerTiles>, 128>       reuse_shared{};
    std::array<std::shared_ptr<ShardSlice>, 128>             reuse_shard{};
    std::array<std::shared_ptr<const SharedLayerTiles>, 128> step_local_shared{};
    std::vector<uint32_t>                     tile_slab;
    size_t                                    slab_used = 0u;
    std::vector<TileMeta>                     tile_metas;
    std::unordered_map<uint64_t, CachedTiles> step_packed_tiles;
    std::unordered_map<uint64_t, uint64_t>    step_mask_hash;
    // Flat L1/L2 epoch-stamped lookup tables for single-slot qchunks (no hashing, no division).
    std::vector<uint32_t>                     ring_ep, ring_uid;
    std::vector<uint32_t>                     comp_ep, comp_uid;
    uint32_t                                  flat_epoch = 1u;
    bool                                      pending_async_attn = false;
    std::array<uint64_t, 128>                 mask_ready_tgt{};

    static uint64_t mix(uint64_t h, uint64_t v) noexcept {
        return (h ^ v) * 1099511628211ULL;
    }

    static uint64_t mix2(uint64_t h, uint64_t v) noexcept {
        uint64_t z = h ^ (v + 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31u);
    }

    static bool is_q_rope_op(const std::string& name) noexcept {
        return name == "attn_causal_paged/rope_tail_bf16" || name == "attn_mla_dsa_sparse/rope_tail_bf16";
    }

    static bool is_sink_attn_op(const std::string& name) noexcept {
        return name == "attn_causal_paged/mla_dsa_attn_decode_sink_bf16" ||
               name == "attn_mla_dsa_sparse/mla_dsa_attn_decode_sink_bf16";
    }

    static uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
        return uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u);
    }

    void begin_step() {
        ++step_gen;
        have_row_slots = false;
        host_seq_meta.clear();
        host_mask_lists.clear();
        step_seq_meta.clear();
        step_bt_rows.clear();
        step_packed_tiles.clear();
        step_mask_hash.clear();
        for (auto& sp : step_local_shared) sp.reset();
        tile_metas.clear();
        slab_used = 0u;
        for (uint32_t b = 0u; b < 2u; ++b) {
            last_hbm_scr_metas[b] = nullptr;
            last_hbm_scr_tag[b]   = 0ULL;
            last_hbm_scr_cnt[b]   = 0u;
            hbm_scr_tgt[b]        = 0ULL;
        }
        mask_ready_tgt.fill(0ULL);
        for (auto& kv : step_donor_ops) {
            auto& dops = kv.second.ops;
            if (!dops.empty() && h_ops_pool.size() < 4096u) {
                const size_t take = std::min(dops.size(), size_t(4096u) - h_ops_pool.size());
                h_ops_pool.reserve(h_ops_pool.size() + take);
                for (size_t k = 0u; k < take; ++k) h_ops_pool.push_back(std::move(dops[k]));
            }
        }
        step_donor_ops.clear();
        step_donor_slot_plans.clear();
        if (async_reader_prep) async_reader_prep->reset_step();
    }

    // Optional early-wake hint called right after `idx_emit` submits asynchronously on `lid`:
    // lets `run_layer()` wait only for `idx_emit` (not subsequent `mla_q_b_proj` / `rope_tail_bf16`)
    // so `mask_va` D2H + CPU tile build + H2D + ECB compile overlap directly behind in-flight compute.
    void record_mask_ready_target(int32_t lid, uint64_t compute_cg_tgt) noexcept {
        if (lid >= 0 && static_cast<size_t>(lid) < mask_ready_tgt.size() && compute_cg_tgt != 0ULL) {
            mask_ready_tgt[static_cast<size_t>(lid)] = compute_cg_tgt;
        }
    }

    static ::ge::ChainBuildOptions mme_attn_chain_opts() noexcept {
        ::ge::ChainBuildOptions opts = CompactMoeCache::default_chain_opts();
        opts.in_chain_sob_reset           = true;
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_qman_compaction       = true;
        if (mme_attn_icache_pref_on()) {
            opts.enable_tpc_icache_prefetch = true;
        }
        if (mme_attn_b2b_on()) {
            opts.enable_mme_hw_autosignal = true;
            opts.enable_mme_b2b_no_eb     = true;
        }
        opts.min_hbm_slab_free_bytes = 110ULL * 1024ULL * 1024ULL;
        return opts;
    }

    void set_host_row_slots(const int32_t* ptr, size_t n) {
        if (ptr != nullptr && n > 0u) {
            h_row_slots.assign(ptr, ptr + n);
            have_row_slots = true;
        }
    }

    void set_host_seq_meta(uint64_t meta_va, const int32_t* ptr, size_t ints) {
        if (meta_va != 0ULL && ptr != nullptr && ints > 0u) {
            host_seq_meta[meta_va] = HostSeqMetaView{ptr, ints};
        }
    }

    void set_host_mask_list(uint64_t mask_va, const int32_t* ptr, size_t ints) {
        if (mask_va != 0ULL && ptr != nullptr && ints > 0u) {
            host_mask_lists[mask_va] = HostSeqMetaView{ptr, ints};
        }
    }

    void reset_ht() {
        if (ht_keys.size() != kHtMask + 1u) {
            ht_keys.assign(kHtMask + 1u, 0ULL);
            ht_vals.assign(kHtMask + 1u, 0u);
            ht_epoch.assign(kHtMask + 1u, 0u);
            cur_ht_epoch = 1u;
            return;
        }
        ++cur_ht_epoch;
        if (cur_ht_epoch == 0u) {
            ht_epoch.assign(kHtMask + 1u, 0u);
            cur_ht_epoch = 1u;
        }
    }

    bool ht_find_or_insert(uint64_t key, uint32_t new_val, uint32_t& out_val) noexcept {
        uint32_t idx = static_cast<uint32_t>((key ^ (key >> 33u)) * 0xff51afd7ed558ccdULL) & kHtMask;
        for (uint32_t probe = 0u; probe < 1024u; ++probe) {
            if (ht_epoch[idx] != cur_ht_epoch) {
                ht_epoch[idx] = cur_ht_epoch;
                ht_keys[idx]  = key;
                ht_vals[idx]  = new_val;
                out_val       = new_val;
                return true;
            }
            if (ht_keys[idx] == key) {
                out_val = ht_vals[idx];
                return false;
            }
            idx = (idx + 1u) & kHtMask;
        }
        return false; // table full (unreachable: <= 40,960 entries)
    }

    bool load_one(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir, const char* name,
                  const char* file, RoceFp32Kernel& dst, bool& borrowed, uint64_t& va, uint64_t& hash, bool& sv,
                  std::string* err) {
        if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(name)) {
            borrowed = true;
            va       = slot->hbm_va;
            hash     = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            sv       = slot->image.small_vlm;
            return true;
        }
        std::string le;
        if (!load_roce_kernel_file(dev, elfs_dir, file, dst, le)) {
            if (err != nullptr) *err = std::string("mme_attn: ") + le;
            return false;
        }
        borrowed = false;
        va       = dst.dev_va();
        hash     = dst.code_hash;
        sv       = dst.small_vlm;
        return true;
    }

    bool ensure_mask_dma_buf(::ge::DirectScalCard& dev, size_t nbytes) {
#if defined(__linux__)
        if (!mask_dma_failed && dev.is_open() && nbytes > 0u) {
            if (mask_dma_bytes < nbytes) {
                if (mask_dma_dev_va != 0ULL) {
                    dev.unmap_host(mask_dma_dev_va);
                    mask_dma_dev_va = 0ULL;
                }
                if (mask_dma_host != nullptr && mask_dma_bytes > 0u) {
                    ::munmap(mask_dma_host, mask_dma_bytes);
                    mask_dma_host  = nullptr;
                    mask_dma_bytes = 0u;
                }
                constexpr size_t kMinMaskBytes = 24ULL << 20u;
                const size_t alloc_b = (std::max(nbytes, kMinMaskBytes) + ((2ULL << 20u) - 1u)) & ~((2ULL << 20u) - 1u);
                void* p = ::mmap(nullptr, alloc_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p != MAP_FAILED) {
                    (void)::madvise(p, alloc_b, MADV_HUGEPAGE);
                    std::memset(p, 0, alloc_b);
                    std::string merr;
                    const uint64_t dva = dev.map_host(p, alloc_b, &merr);
                    if (dva != 0ULL) {
                        mask_dma_host   = p;
                        mask_dma_dev_va = dva;
                        mask_dma_bytes  = alloc_b;
                    } else {
                        ::munmap(p, alloc_b);
                        mask_dma_failed = true;
                    }
                } else {
                    mask_dma_failed = true;
                }
            }
            return mask_dma_dev_va != 0ULL && mask_dma_bytes >= nbytes;
        }
#else
        (void)dev;
        (void)nbytes;
#endif
        return false;
    }

    bool ensure_resources(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir, std::string* err) {
        if (gather_va != 0ULL && hbm_scr[0].valid() && hbm_scr[1].valid() && sram_k_va[0] != 0ULL) return true;
        if (kernels_tried) return false;
        kernels_tried = true;
        const bool fp4 = kv_quant_on();
        if (!load_one(dev, d, elfs_dir, fp4 ? "banz_dsv4_kv_gather_fp4" : "banz_dsv4_kv_gather_bf16",
                      fp4 ? "banz_dsv4_kv_gather_fp4.o" : kMmeAttnGatherFile, k_gather, gather_borrowed,
                      gather_va, gather_hash, gather_sv, err) ||
            !load_one(dev, d, elfs_dir, "banz_mme_dsa_softmax_bf16", kMmeAttnSoftmaxFile, k_softmax, softmax_borrowed,
                      softmax_va, softmax_hash, softmax_sv, err) ||
            !load_one(dev, d, elfs_dir, "banz_mme_prefill_flash_sink_bf16", kMmeAttnMergeFile, k_merge, merge_borrowed,
                      merge_va, merge_hash, merge_sv, err)) {
            return false;
        }
        if (cascade_prefix_attn_on()) {
            std::string cascade_err;
            (void)load_one(dev, d, elfs_dir, "cascade_prefix_attn_bf16", kMmeAttnCascadeFile, k_cascade_merge,
                           cascade_merge_borrowed, cascade_merge_va, cascade_merge_hash, cascade_merge_sv,
                           &cascade_err);
        }
        const uint64_t sram_base = d.slots()[0];
        const auto sram_win = dev.query_sram_window();
        const uint64_t sram_end = sram_win.has_value() ? (sram_win->base + sram_win->bytes) : 0ULL;
        const uint64_t sram_avail = (sram_win.has_value() && sram_base >= sram_win->base && sram_base < sram_end)
                                        ? (sram_end - sram_base)
                                        : 0ULL;
        if (sram_base == 0ULL || !sram_win.has_value() || sram_avail < (16ULL << 20u)) {
            if (err != nullptr) *err = "mme_attn: insufficient SRAM window";
            return false;
        }
        const uint64_t k_bytes     = detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnBk * 2ULL);
        const uint64_t s_bytes     = detail::align_up_256(uint64_t(kMmeAttnBk) * kMmeAttnMTile * 4ULL);
        const uint64_t p_bytes     = detail::align_up_256(uint64_t(kMmeAttnBk) * kMmeAttnMTile * 2ULL);
        const uint64_t o_bytes     = detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnMTile * 4ULL);
        const uint64_t ml_bytes    = detail::align_up_256(4ULL * kMmeAttnMTile * 4ULL);
        const uint64_t oacc_bytes  = detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnMTile * 4ULL);
        const uint64_t mlacc_bytes = detail::align_up_256(2ULL * kMmeAttnMTile * 4ULL);
        const bool want_dual       = (sram_avail >= (24ULL << 20u));
        const uint32_t n_banks     = want_dual ? 2u : 1u;

        uint64_t cur = detail::align_up_256(sram_base);
        for (uint32_t b = 0u; b < n_banks; ++b) {
            sram_k_va[b]  = cur; cur += k_bytes;
            sram_s_va[b]  = cur; cur += s_bytes;
            sram_p_va[b]  = cur; cur += p_bytes;
            sram_o_va[b]  = cur; cur += o_bytes;
            sram_ml_va[b] = cur; cur += ml_bytes;
        }
        if (!want_dual) {
            sram_k_va[1]  = sram_k_va[0];
            sram_s_va[1]  = sram_s_va[0];
            sram_p_va[1]  = sram_p_va[0];
            sram_o_va[1]  = sram_o_va[0];
            sram_ml_va[1] = sram_ml_va[0];
        }
        sram_oacc_va  = cur; cur += oacc_bytes;
        sram_mlacc_va = cur; cur += mlacc_bytes;
        if (cur > sram_end) {
            sram_k_va[0] = sram_k_va[1] = 0ULL;
            sram_dual_bank = false;
            if (err != nullptr) *err = "mme_attn: SRAM tile layout exceeded SRAM window";
            return false;
        }
        sram_dual_bank       = want_dual;
        sram128_dual_bank    = false;
        sram128_ks3_ready    = false;
        sram_ks3_ready       = false;
        sram_ks4_ready       = false;
        sram_fp8_ready       = false;
        sram_fp8_ks3_ready   = false;
        fp8_pv_sram_ready    = false;
        sram128_fp8_ready    = false;
        sram128_fp8_pv_ready = false;
        sram64_fp8_qk        = {};
        sram64_fp8_pv        = {};
        sram128_fp8_qk       = {};
        sram128_fp8_pv       = {};
        sram_k_va[2]       = 0ULL;
        sram_s_va[2]       = 0ULL;
        sram_k_va[3]       = 0ULL;
        sram_s_va[3]       = 0ULL;
        for (uint32_t b = 0u; b < 2u; ++b) {
            sram128_k_va[b] = sram128_s_va[b] = sram128_p_va[b] = sram128_o_va[b] = sram128_ml_va[b] = 0ULL;
            sram128_ks3_p_va[b] = sram128_ks3_ml_va[b] = 0ULL;
        }
        for (uint32_t b = 0u; b < 3u; ++b) {
            sram128_ks3_k_va[b] = sram128_ks3_s_va[b] = 0ULL;
        }
        sram128_oacc_va = sram128_mlacc_va = 0ULL;
        sram128_ks3_o_va = sram128_ks3_oacc_va = sram128_ks3_mlacc_va = 0ULL;

        // Compute bq=128 (M=2048) 2-bank dual ping-pong SRAM layout (38.08 MiB) aliasing d.slots()[0]:
        // per bank: K (1 MiB) + S (8 MiB) + P (4 MiB) + O (4 MiB) + ml (32 KiB) = 17.03 MiB;
        // shared: O_acc (4 MiB) + ml_acc (16 KiB) = 4.02 MiB; total = 38.08 MiB (< 46 MiB window).
        {
            constexpr uint32_t kM128      = 128u * kMmeAttnHq; // 2048
            const uint64_t s128_bytes     = detail::align_up_256(uint64_t(kMmeAttnBk) * kM128 * 4ULL);
            const uint64_t p128_bytes     = detail::align_up_256(uint64_t(kMmeAttnBk) * kM128 * 2ULL);
            const uint64_t o128_bytes     = detail::align_up_256(uint64_t(kMmeAttnDim) * kM128 * 4ULL);
            const uint64_t ml128_bytes    = detail::align_up_256(4ULL * kM128 * 4ULL);
            const uint64_t oacc128_bytes  = detail::align_up_256(uint64_t(kMmeAttnDim) * kM128 * 4ULL);
            const uint64_t mlacc128_bytes = detail::align_up_256(2ULL * kM128 * 4ULL);
            const uint64_t base128        = detail::align_up_256(sram_base);
            uint64_t cur128 = base128;
            uint64_t tk[2], ts[2], tp[2], to[2], tml[2];
            for (uint32_t b = 0u; b < 2u; ++b) {
                tk[b]  = cur128; cur128 += k_bytes;
                ts[b]  = cur128; cur128 += s128_bytes;
                tp[b]  = cur128; cur128 += p128_bytes;
                to[b]  = cur128; cur128 += o128_bytes;
                tml[b] = cur128; cur128 += ml128_bytes;
            }
            const uint64_t toacc  = cur128; cur128 += oacc128_bytes;
            const uint64_t tmlacc = cur128; cur128 += mlacc128_bytes;
            if (cur128 <= sram_end) {
                for (uint32_t b = 0u; b < 2u; ++b) {
                    sram128_k_va[b]  = tk[b];
                    sram128_s_va[b]  = ts[b];
                    sram128_p_va[b]  = tp[b];
                    sram128_o_va[b]  = to[b];
                    sram128_ml_va[b] = tml[b];
                }
                sram128_oacc_va   = toacc;
                sram128_mlacc_va  = tmlacc;
                sram128_dual_bank = true;
            }
            // Compute bq=128 3-KS + 2-P + 1-O SRAM layout (43.08 MiB <= 44 MiB) aliasing d.slots()[0]:
            // 3x K (3 MiB) + 3x S (24 MiB) + 2x P (8 MiB) + 1x O (4 MiB) + 2x ml (64 KiB) + O_acc (4 MiB)
            // + ml_acc (16 KiB) = 43.08 MiB, strictly bounded within both sram_end and 44 MiB cap.
            if (sram128_dual_bank && mme_attn_deep_ks_on() && mme_attn_ks3_on()) {
                uint64_t cur3 = base128;
                uint64_t tk3[3], ts3[3], tp3[2], tml3[2];
                for (uint32_t b = 0u; b < 3u; ++b) {
                    tk3[b] = cur3; cur3 += k_bytes;
                    ts3[b] = cur3; cur3 += s128_bytes;
                }
                for (uint32_t b = 0u; b < 2u; ++b) {
                    tp3[b]  = cur3; cur3 += p128_bytes;
                    tml3[b] = cur3; cur3 += ml128_bytes;
                }
                const uint64_t to3     = cur3; cur3 += o128_bytes;
                const uint64_t toacc3  = cur3; cur3 += oacc128_bytes;
                const uint64_t tmlacc3 = cur3; cur3 += mlacc128_bytes;
                if (cur3 <= sram_end && (cur3 - base128) <= (44ULL << 20u)) {
                    for (uint32_t b = 0u; b < 3u; ++b) {
                        sram128_ks3_k_va[b] = tk3[b];
                        sram128_ks3_s_va[b] = ts3[b];
                    }
                    for (uint32_t b = 0u; b < 2u; ++b) {
                        sram128_ks3_p_va[b]  = tp3[b];
                        sram128_ks3_ml_va[b] = tml3[b];
                    }
                    sram128_ks3_o_va     = to3;
                    sram128_ks3_oacc_va  = toacc3;
                    sram128_ks3_mlacc_va = tmlacc3;
                    sram128_ks3_ready    = true;
                }
            }
        }

        // Allocate optional 3rd K/S bank (+5.0 MiB) for QK-ahead BF16/FP8 ping-pong (zero MME stalls on TPC).
        if (want_dual && mme_attn_ks3_on() && cur + k_bytes + s_bytes <= sram_end) {
            sram_k_va[2]   = cur; cur += k_bytes;
            sram_s_va[2]   = cur; cur += s_bytes;
            sram_ks3_ready = true;
        }

        // Opt-in fused FP8 E4M3 attention resources (BANZ_DSV41_MME_ATTN_FP8=1); dedicated aliasing layouts
        // starting at d.slots()[0] keep BF16 KS4 completely intact while unlocking BOTH bq<=64 and bq=128
        // with dual-bank O[0..1] (bq=128 Stage 1: 41.10 MiB 2-KS; Stage 2 col-scaled: 45.11 MiB 3-KS <= 46 MiB).
        if (mme_attn_fp8_on() && want_dual) {
            std::string fp8_err;
            const bool k_ok =
                load_one(dev, d, elfs_dir, kDsv41Bf16ToF8KernelName, kDsv41Bf16ToF8KernelFile, k_bf16_to_f8,
                         bf16_to_f8_borrowed, bf16_to_f8_va, bf16_to_f8_hash, bf16_to_f8_sv, &fp8_err);
            if (k_ok) {
                const bool want_ks3_f8   = mme_attn_ks3_on();
                const bool want_pv_f8    = mme_attn_fp8_pv_on();
                const bool want_col_sc   = mme_attn_fp8_pv_colscale_on();
                sram64_fp8_qk = MmeAttnFp8SramPlan::build(
                    sram_base, sram_avail, kMmeAttnBq, /*want_fp8_pv=*/false, /*want_col_scale=*/false, want_ks3_f8);
                if (want_pv_f8) {
                    sram64_fp8_pv = MmeAttnFp8SramPlan::build(
                        sram_base, sram_avail, kMmeAttnBq, /*want_fp8_pv=*/true, want_col_sc, want_ks3_f8);
                }
                if (sram64_fp8_qk.ready) {
                    for (uint32_t b = 0u; b < sram64_fp8_qk.q_banks; ++b) {
                        sram_qf8_va[b] = sram64_fp8_qk.qf8_va[b];
                        sram_qsc_va[b] = sram64_fp8_qk.qsc_va[b];
                    }
                    for (uint32_t b = 0u; b < sram64_fp8_qk.ks_banks; ++b) {
                        sram_kf8_va[b] = sram64_fp8_qk.kf8_va[b];
                        sram_ksc_va[b] = sram64_fp8_qk.ksc_va[b];
                    }
                    sram_fp8_ready     = true;
                    sram_fp8_ks3_ready = (sram64_fp8_qk.ks_banks == 3u);
                    fp8_pv_sram_ready  = want_pv_f8 && sram64_fp8_pv.ready;
                }
                if (sram128_dual_bank) {
                    sram128_fp8_qk = MmeAttnFp8SramPlan::build(
                        sram_base, sram_avail, 128u, /*want_fp8_pv=*/false, /*want_col_scale=*/false, want_ks3_f8);
                    if (want_pv_f8) {
                        sram128_fp8_pv = MmeAttnFp8SramPlan::build(
                            sram_base, sram_avail, 128u, /*want_fp8_pv=*/true, want_col_sc,
                            want_ks3_f8 && mme_attn_deep_ks_on());
                    }
                    sram128_fp8_ready    = sram128_fp8_qk.ready;
                    sram128_fp8_pv_ready = want_pv_f8 && sram128_fp8_pv.ready;
                }
            }
        }

        // Allocate optional 4th K/S bank (+5.0 MiB, 30.04 MiB total) for paired-wave BF16 KS4 schedule
        // (halves cold TPC I-cache flushes while preserving 100% MME B2B EB elision and TPC/MME overlap).
        if (sram_ks3_ready && mme_attn_ks4_on() && cur + k_bytes + s_bytes <= sram_end) {
            sram_k_va[3]   = cur; cur += k_bytes;
            sram_s_va[3]   = cur; cur += s_bytes;
            sram_ks4_ready = true;
        }

        hbm_scr[0] = dev.alloc_hbm(uint64_t(kTotalSlots) * kSlotBytes + 16384ULL, err);
        if (!hbm_scr[0].valid()) return false;
        hbm_scr[1] = dev.alloc_hbm(uint64_t(kTotalSlots) * kSlotBytes, err);
        if (!hbm_scr[1].valid()) {
            dev.free_hbm(hbm_scr[0]);
            hbm_scr[0] = {};
            return false;
        }
        u_pb_va     = hbm_scr[0].dev_va;
        u_sl_va     = hbm_scr[0].dev_va + 4096ULL;
        mask_hbm_va = hbm_scr[0].dev_va + 8192ULL;
        dummy_va    = hbm_scr[0].dev_va + uint64_t(kTotalSlots) * kSlotBytes;

        // Pre-map THP host D2H buffer and pre-warm worker pool/tables at init so Chunk 1 pays zero
        // mmap/memset/PMMU map_host (~10 ms) or thread-spawn/table-alloc stalls on the first sparse layer.
        (void)ensure_mask_dma_buf(dev, 24ULL << 20u);
        if (!build_pool) build_pool = std::make_unique<BuildThreadPool>(kMaxBuildWorkers - 1u);
        if (build_workers.size() < kMaxBuildWorkers) build_workers.resize(kMaxBuildWorkers);
        for (auto& ws : build_workers) {
            if (ws.ring_tab.size() < 4096u) ws.ring_tab.assign(4096u, 0u);
            if (ws.comp_tab.size() < 16384u) ws.comp_tab.assign(16384u, 0u);
        }
        if (h_ops_scratch.capacity() < 512u) h_ops_scratch.reserve(512u);
        return true;
    }

    void clear_chains(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            if (pending_async_attn) {
                std::string we;
                (void)dev.wait_chain(&we, 5000.0);
                pending_async_attn = false;
            }
            for (auto& kv : chains) {
                if (kv.second.ch.valid()) dev.free_prepared_chain(kv.second.ch);
            }
        }
        chains.clear();
        seen_group_keys.clear();
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        clear_chains(dev);
        plans.clear();
        if (dev.is_open()) {
            if (mask_dma_dev_va != 0ULL) {
                dev.unmap_host(mask_dma_dev_va);
                mask_dma_dev_va = 0ULL;
            }
            if (hbm_scr[0].valid()) dev.free_hbm(hbm_scr[0]);
            if (hbm_scr[1].valid()) dev.free_hbm(hbm_scr[1]);
            if (cascade_acc_hbm.valid()) dev.free_hbm(cascade_acc_hbm);
            if (!gather_borrowed && k_gather.text_alloc.valid()) dev.free_hbm(k_gather.text_alloc);
            if (!softmax_borrowed && k_softmax.text_alloc.valid()) dev.free_hbm(k_softmax.text_alloc);
            if (!merge_borrowed && k_merge.text_alloc.valid()) dev.free_hbm(k_merge.text_alloc);
            if (!bf16_to_f8_borrowed && k_bf16_to_f8.text_alloc.valid()) dev.free_hbm(k_bf16_to_f8.text_alloc);
            if (!cascade_merge_borrowed && k_cascade_merge.text_alloc.valid()) dev.free_hbm(k_cascade_merge.text_alloc);
        }
#if defined(__linux__)
        if (mask_dma_host != nullptr && mask_dma_bytes > 0u) {
            ::munmap(mask_dma_host, mask_dma_bytes);
            mask_dma_host  = nullptr;
            mask_dma_bytes = 0u;
        }
#endif
        mask_dma_failed = false;
        hbm_scr[0] = {};
        hbm_scr[1] = {};
        cascade_acc_hbm = {};
        cascade_acc_cap = 0ULL;
        hbm_scr_tgt[0] = hbm_scr_tgt[1] = 0ULL;
        k_gather = k_softmax = k_merge = k_bf16_to_f8 = k_cascade_merge = {};
        gather_va = softmax_va = merge_va = bf16_to_f8_va = cascade_merge_va = 0ULL;
        for (uint32_t b = 0u; b < 2u; ++b) {
            sram_k_va[b] = sram_s_va[b] = sram_p_va[b] = sram_o_va[b] = sram_ml_va[b] = 0ULL;
            sram128_k_va[b] = sram128_s_va[b] = sram128_p_va[b] = sram128_o_va[b] = sram128_ml_va[b] = 0ULL;
            sram128_ks3_p_va[b] = sram128_ks3_ml_va[b] = 0ULL;
        }
        sram_k_va[2] = sram_s_va[2] = 0ULL;
        sram_k_va[3] = sram_s_va[3] = 0ULL;
        for (uint32_t b = 0u; b < 3u; ++b) {
            sram128_ks3_k_va[b] = sram128_ks3_s_va[b] = 0ULL;
            sram_qf8_va[b] = sram_qsc_va[b] = sram_kf8_va[b] = sram_ksc_va[b] = 0ULL;
        }
        sram_oacc_va = sram_mlacc_va = 0ULL;
        sram128_oacc_va = sram128_mlacc_va = 0ULL;
        sram128_ks3_o_va = sram128_ks3_oacc_va = sram128_ks3_mlacc_va = 0ULL;
        sram_dual_bank = false;
        sram128_dual_bank = false;
        sram128_ks3_ready = false;
        sram_ks3_ready = false;
        sram_ks4_ready = false;
        sram_fp8_ready = false;
        sram_fp8_ks3_ready = false;
        fp8_pv_sram_ready = false;
        sram128_fp8_ready = false;
        sram128_fp8_pv_ready = false;
        sram64_fp8_qk = {};
        sram64_fp8_pv = {};
        sram128_fp8_qk = {};
        sram128_fp8_pv = {};
        kernels_tried = false;
        logged_active = false;
        logged_cascade_active = false;
        logged_plans.clear();
        step_donor_ops.clear();
        step_donor_slot_plans.clear();
        donor_ecb_ring.clear();
        async_reader_prep.reset();
        h_ops_scratch.clear();
        h_ops_pool.clear();
        mask_ready_tgt.fill(0ULL);
        for (auto& sp : reuse_shard) sp.reset();
        for (auto& sp : step_local_shared) sp.reset();
    }

    MmeAttnPlanIndex* plan_for(::ge::DirectScalCard& dev, RankDriver& d, uint64_t arena, const LiveStepBuffers& bufs,
                               const std::string& elfs_dir, uint32_t rank) {
        if (!dev.is_open() || dev.scratch_host_ptr() == nullptr || dev.scratch_bytes() < 65536u ||
            !dev.has_qman_chain_sync() || !bufs.tpc_params_cb) {
            return nullptr;
        }
        uint32_t rows = 0u;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (is_sink_attn_op(op.op_name)) { rows = op.rows; break; }
        }
        const uint32_t min_rows = mme_attn_min_rows();
        if (rows < min_rows) return nullptr;

        std::string warn_err;
        if (!ensure_resources(dev, d, elfs_dir, &warn_err)) {
            if (rank == 0u) std::fprintf(stderr, "[WARN] %s (falling back to TPC attention)\n", warn_err.c_str());
            return nullptr;
        }

        const uint32_t bq = mme_attn_select_bq(rows, kMaxQChunks, sram128_dual_bank);
        if (bq == 0u || (rows % bq) != 0u) return nullptr;
        const uint32_t m_tile = bq * kMmeAttnHq;

        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = mix(key, arena);
        key = mix(key, static_cast<uint64_t>(rows));
        key = mix(key, static_cast<uint64_t>(bq));

        const uint64_t cur_epoch = dev.kernel_epoch();
        MmeAttnPlanIndex& pi = plans[key];
        if (pi.attempted && pi.epoch == cur_epoch) return pi.usable ? &pi : nullptr;
        if (pi.epoch != 0ULL && pi.epoch != cur_epoch) clear_chains(dev);
        pi.attempted          = true;
        pi.usable             = false;
        pi.fp8_usable         = false;
        pi.fp8_pv_usable      = false;
        pi.deep_usable        = false;
        pi.deep_fp8_usable    = false;
        pi.deep_fp8_pv_usable = false;
        pi.epoch              = cur_epoch;
        pi.rows               = rows;
        pi.bq                 = bq;
        pi.m_tile             = m_tile;
        pi.deep_bq            = 0u;
        pi.deep_m_tile        = 0u;
        pi.layers.clear();
        pi.layer_mask.fill(0u);
        pi.owner_rank.fill(0u);
        pi.tile_group_id.fill(0u);

        for (uint32_t ti = 0u; ti < kMmeAttnNumBkTiers; ++ti) {
            const uint32_t bk = kMmeAttnBkTiers[ti];
            const ::ge::MmeShapeKey qk_key{m_tile, kMmeAttnDim, bk, ::ge::MmeDType::BF16,
                                           0u, 1u, ::ge::MmeDType::FP32, 1u};
            const ::ge::MmeShapeKey pv_key{m_tile, bk, kMmeAttnDim, ::ge::MmeDType::BF16,
                                           0u, 0u, ::ge::MmeDType::FP32, 1u};
            auto qk_opt = ::ge::synthesize_gaudi2_mme_template(qk_key);
            auto pv_opt = ::ge::synthesize_gaudi2_mme_template(pv_key);
            if (!qk_opt.has_value() || !pv_opt.has_value()) {
                if (rank == 0u) {
                    std::fprintf(stderr, "[WARN] mme_attn: failed to synthesize QK/PV templates (M=%u bk=%u)\n",
                                 m_tile, bk);
                }
                return nullptr;
            }
            pi.tmpl_qk[ti] = std::move(*qk_opt);
            pi.tmpl_pv[ti] = std::move(*pv_opt);
            pi.fp_qk[ti]   = CompactMoeCache::compute_compact_mme_footprint(pi.tmpl_qk[ti]);
            pi.fp_pv[ti]   = CompactMoeCache::compute_compact_mme_footprint(pi.tmpl_pv[ti]);
        }

        // Pre-synthesize alternate deep-context templates (e.g. bq=32, M=512 when max_kv_len >= deep_kv_min)
        // so deep prefill chunks halve query-union size with zero runtime MME template synthesis.
        const uint32_t deep_bq_cand = mme_attn_select_deep_bq(rows, bq, kMaxQChunks, sram128_dual_bank);
        if (deep_bq_cand != 0u) {
            const uint32_t deep_m = deep_bq_cand * kMmeAttnHq;
            bool deep_ok = true;
            for (uint32_t ti = 0u; ti < kMmeAttnNumBkTiers; ++ti) {
                const uint32_t bk = kMmeAttnBkTiers[ti];
                const ::ge::MmeShapeKey qk_key{deep_m, kMmeAttnDim, bk, ::ge::MmeDType::BF16,
                                               0u, 1u, ::ge::MmeDType::FP32, 1u};
                const ::ge::MmeShapeKey pv_key{deep_m, bk, kMmeAttnDim, ::ge::MmeDType::BF16,
                                               0u, 0u, ::ge::MmeDType::FP32, 1u};
                auto qk_opt = ::ge::synthesize_gaudi2_mme_template(qk_key);
                auto pv_opt = ::ge::synthesize_gaudi2_mme_template(pv_key);
                if (!qk_opt.has_value() || !pv_opt.has_value()) {
                    deep_ok = false;
                    break;
                }
                pi.tmpl_qk_deep[ti] = std::move(*qk_opt);
                pi.tmpl_pv_deep[ti] = std::move(*pv_opt);
                pi.fp_qk_deep[ti]   = CompactMoeCache::compute_compact_mme_footprint(pi.tmpl_qk_deep[ti]);
                pi.fp_pv_deep[ti]   = CompactMoeCache::compute_compact_mme_footprint(pi.tmpl_pv_deep[ti]);
            }
            if (deep_ok) {
                pi.deep_bq     = deep_bq_cand;
                pi.deep_m_tile = deep_m;
                pi.deep_usable = true;
            }
        }

        if (mme_attn_fp8_on() && (sram_fp8_ready || sram128_fp8_ready) && rows >= 256u) {
            auto compile_f8_sram = [](const ::ge::MmeShapeKey& key, ::ge::MmeDescriptorTemplate& dst) -> bool {
                ::ge::NativeMmeOptions opts{};
                opts.mem_a        = ::ge::MmeMemorySpace::SRAM;
                opts.mem_b        = ::ge::MmeMemorySpace::SRAM;
                opts.mem_c        = ::ge::MmeMemorySpace::SRAM;
                opts.fp8_bias_a   = 7u;
                opts.fp8_bias_b   = 7u;
                opts.fp8_bias_out = 0u;
                auto res = ::ge::compile_gaudi2_mme_descriptor(key, opts);
                if (!res.ok || res.tmpl.descs.empty()) return false;
                std::string verr;
                if (!::ge::validate_gaudi2_mme_desc(res.tmpl, &verr, false)) return false;
                dst = std::move(res.tmpl);
                return true;
            };
            const bool bq_fp8_sram    = (bq > 64u) ? sram128_fp8_ready : sram_fp8_ready;
            const bool bq_fp8_pv_sram = (bq > 64u) ? sram128_fp8_pv_ready : fp8_pv_sram_ready;
            if (bq <= 128u && bq_fp8_sram) {
                bool qk_f8_ok = true;
                for (uint32_t ti = 0u; ti < kMmeAttnNumBkTiers; ++ti) {
                    const uint32_t bk = kMmeAttnBkTiers[ti];
                    const ::ge::MmeShapeKey qk_f8_key{m_tile, kMmeAttnDim, bk, ::ge::MmeDType::FP8_143,
                                                      0u, 1u, ::ge::MmeDType::FP32, 1u};
                    if (!compile_f8_sram(qk_f8_key, pi.tmpl_qk_f8[ti])) {
                        qk_f8_ok = false;
                        break;
                    }
                    pi.fp_qk_f8[ti] = CompactMoeCache::compute_compact_mme_footprint(pi.tmpl_qk_f8[ti]);
                }
                if (qk_f8_ok) {
                    pi.fp8_usable = true;
                    if (mme_attn_fp8_pv_on() && bq_fp8_pv_sram) {
                        bool pv_f8_ok = true;
                        for (uint32_t ti = 0u; ti < kMmeAttnNumBkTiers; ++ti) {
                            const uint32_t bk = kMmeAttnBkTiers[ti];
                            const ::ge::MmeShapeKey pv_f8_key{m_tile, bk, kMmeAttnDim, ::ge::MmeDType::FP8_143,
                                                              0u, 0u, ::ge::MmeDType::FP32, 1u};
                            if (!compile_f8_sram(pv_f8_key, pi.tmpl_pv_f8[ti])) {
                                pv_f8_ok = false;
                                break;
                            }
                            pi.fp_pv_f8[ti] = CompactMoeCache::compute_compact_mme_footprint(pi.tmpl_pv_f8[ti]);
                        }
                        if (pv_f8_ok) {
                            pi.fp8_pv_usable = true;
                        } else if (rank == 0u) {
                            std::fprintf(stderr, "[WARN] mme_attn: FP8 PV template compile failed (keeping FP8 QK + BF16 PV)\n");
                        }
                    }
                } else if (rank == 0u) {
                    std::fprintf(stderr, "[WARN] mme_attn: FP8 QK template compile failed (falling back to BF16 MME)\n");
                }
            }
            const bool dbq_fp8_sram    = (pi.deep_bq > 64u) ? sram128_fp8_ready : sram_fp8_ready;
            const bool dbq_fp8_pv_sram = (pi.deep_bq > 64u) ? sram128_fp8_pv_ready : fp8_pv_sram_ready;
            if (pi.deep_usable && pi.deep_bq <= 128u && dbq_fp8_sram) {
                bool d_qk_f8_ok = true;
                for (uint32_t ti = 0u; ti < kMmeAttnNumBkTiers; ++ti) {
                    const uint32_t bk = kMmeAttnBkTiers[ti];
                    const ::ge::MmeShapeKey qk_f8_key{pi.deep_m_tile, kMmeAttnDim, bk, ::ge::MmeDType::FP8_143,
                                                      0u, 1u, ::ge::MmeDType::FP32, 1u};
                    if (!compile_f8_sram(qk_f8_key, pi.tmpl_qk_deep_f8[ti])) {
                        d_qk_f8_ok = false;
                        break;
                    }
                    pi.fp_qk_deep_f8[ti] = CompactMoeCache::compute_compact_mme_footprint(pi.tmpl_qk_deep_f8[ti]);
                }
                if (d_qk_f8_ok) {
                    pi.deep_fp8_usable = true;
                    if (mme_attn_fp8_pv_on() && dbq_fp8_pv_sram) {
                        bool d_pv_f8_ok = true;
                        for (uint32_t ti = 0u; ti < kMmeAttnNumBkTiers; ++ti) {
                            const uint32_t bk = kMmeAttnBkTiers[ti];
                            const ::ge::MmeShapeKey pv_f8_key{pi.deep_m_tile, bk, kMmeAttnDim, ::ge::MmeDType::FP8_143,
                                                              0u, 0u, ::ge::MmeDType::FP32, 1u};
                            if (!compile_f8_sram(pv_f8_key, pi.tmpl_pv_deep_f8[ti])) {
                                d_pv_f8_ok = false;
                                break;
                            }
                            pi.fp_pv_deep_f8[ti] = CompactMoeCache::compute_compact_mme_footprint(pi.tmpl_pv_deep_f8[ti]);
                        }
                        if (d_pv_f8_ok) pi.deep_fp8_pv_usable = true;
                    }
                }
            }
        }

        // Capture verified on-card dense `idx_select` + `idx_emit` (and `idx_cand_select`) metadata
        // so layers whose compressed history fits strictly inside `min(topk, sc - w, full_slots)`
        // (including candidate-pruned layers when `ceil(C/8) <= mc`) can synthesize exact contiguous
        // compressed indices `[w .. w + C - 1]` with zero D2H wait.
        struct IdxDenseMeta {
            bool     has_sel        = false;
            bool     has_emit       = false;
            bool     has_cand_sel   = false;
            bool     sel_use_cand   = false;
            bool     em_use_cand    = false;
            uint32_t sel_ratio      = 0u;
            uint32_t sel_topk       = 0u;
            uint32_t sel_mc         = 0u;
            uint32_t sel_slots      = 0u;
            uint32_t em_ratio       = 0u;
            uint32_t em_entry0      = 0u;
            uint32_t em_voff        = 0u;
            uint32_t cand_ratio     = 0u;
            uint32_t cand_topk      = 0u;
            uint32_t cand_slots     = 0u;
        };
        std::array<IdxDenseMeta, 128> idx_dense_meta{};
        const auto& spec = d.graph().spec();
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || static_cast<size_t>(op.layer_idx) >= idx_dense_meta.size()) continue;
            if (op.op_kind != ::banz::StepOpKind::TPC) continue;
            if (op.op_name != "idx_select" && op.op_name != "idx_emit" && op.op_name != "idx_cand_select") continue;
            ::ge::TpcLaunchParams ip{};
            if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(op.tpc_kernel_name)) {
                ip.kernel_text_hbm_va = slot->hbm_va;
                ip.small_vlm          = slot->image.small_vlm;
                ip.code_hash          = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            } else {
                ip.kernel_text_hbm_va = gather_va;
            }
            std::string ierr;
            if (!bufs.tpc_params_cb(op, ip, &ierr)) continue;
            IdxDenseMeta& dm = idx_dense_meta[static_cast<size_t>(op.layer_idx)];
            if (op.op_name == "idx_select" && ip.srfs.size() >= 4u && !ip.tensors.empty()) {
                if (ip.srfs[0] == 0u && (ip.srfs[2] == 0u || ip.srfs[2] == 1u) &&
                    ip.srfs[1] >= 1u && ip.srfs[3] >= 1u) {
                    dm.has_sel      = true;
                    dm.sel_use_cand = (ip.srfs[2] == 1u);
                    dm.sel_ratio    = ip.srfs[1];
                    dm.sel_topk     = ip.srfs[3];
                    dm.sel_mc       = (ip.srfs.size() >= 5u) ? ip.srfs[4] : 0u;
                    dm.sel_slots    = ip.tensors[0].dim_0_size;
                }
            } else if (op.op_name == "idx_emit" && ip.srfs.size() >= 5u) {
                if (ip.srfs[0] == 0u && (ip.srfs[2] == 0u || ip.srfs[2] == 1u) && ip.srfs[1] >= 1u) {
                    dm.has_emit    = true;
                    dm.em_use_cand = (ip.srfs[2] == 1u);
                    dm.em_ratio    = ip.srfs[1];
                    dm.em_entry0   = ip.srfs[3];
                    dm.em_voff     = ip.srfs[4];
                }
            } else if (op.op_name == "idx_cand_select" && ip.srfs.size() >= 4u && !ip.tensors.empty()) {
                if (ip.srfs[0] == 1u && ip.srfs[1] >= 1u && ip.srfs[3] >= 1u) {
                    dm.has_cand_sel = true;
                    dm.cand_ratio   = ip.srfs[1];
                    dm.cand_topk    = ip.srfs[3];
                    dm.cand_slots   = ip.tensors[0].dim_0_size;
                }
            }
        }

        uint32_t dbg_seen = 0u, dbg_cb_fail = 0u, dbg_sz_fail = 0u, dbg_srf_fail = 0u, dbg_dim_fail = 0u, dbg_zero_fail = 0u;
        std::string dbg_first;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || static_cast<size_t>(op.layer_idx) >= pi.layer_mask.size()) continue;
            if (!is_sink_attn_op(op.op_name)) continue;
            ++dbg_seen;
            ::ge::TpcLaunchParams p{};
            if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(op.tpc_kernel_name)) {
                p.kernel_text_hbm_va = slot->hbm_va;
                p.small_vlm          = slot->image.small_vlm;
                p.code_hash          = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            } else {
                p.kernel_text_hbm_va = gather_va; // op is skipped; non-zero satisfies bind check
            }
            if (!bufs.tpc_params_cb(op, p, &warn_err)) {
                ++dbg_cb_fail;
                if (dbg_first.empty()) dbg_first = "cb_fail:" + op.op_name + ":" + warn_err;
                continue;
            }
            if (p.tensors.size() < 11u || p.srfs.size() < 8u) {
                ++dbg_sz_fail;
                if (dbg_first.empty()) dbg_first = "sz_fail:t=" + std::to_string(p.tensors.size()) + ",s=" + std::to_string(p.srfs.size());
                continue;
            }
            if (p.srfs[1] != 3u || p.srfs[4] != 1u || p.srfs[5] != 0u) {
                ++dbg_srf_fail;
                if (dbg_first.empty()) dbg_first = "srf_fail:s1=" + std::to_string(p.srfs[1]) + ",s2=" + std::to_string(p.srfs[2]) + ",s4=" + std::to_string(p.srfs[4]) + ",s5=" + std::to_string(p.srfs[5]);
                continue;
            }
            if (p.tensors[0].dim_0_size != kMmeAttnDim || p.tensors[0].dim_1_size != kMmeAttnHq) {
                ++dbg_dim_fail;
                if (dbg_first.empty()) dbg_first = "dim_fail:d0=" + std::to_string(p.tensors[0].dim_0_size) + ",d1=" + std::to_string(p.tensors[0].dim_1_size);
                continue;
            }

            MmeAttnLayerPlan lp{};
            lp.layer_idx        = op.layer_idx;
            lp.rows             = rows;
            lp.block_tokens     = latent_block_rows(p.tensors[1].dim_0_size, p.tensors[1].dim_1_size);
            lp.num_cache_blocks = p.tensors[1].dim_3_size;
            lp.read_blocks      = p.tensors[3].dim_0_size;
            lp.list_width       = p.tensors[5].dim_0_size;
            lp.ring_rows        = p.tensors[9].dim_1_size;
            lp.ring_slots       = p.tensors[9].dim_3_size;
            lp.sliding_window   = p.srfs[2];
            if (lp.block_tokens == 0u || lp.read_blocks == 0u || lp.list_width == 0u ||
                (lp.sliding_window > 0u && lp.ring_rows == 0u)) {
                ++dbg_zero_fail;
                if (dbg_first.empty()) dbg_first = "zero_fail:bt=" + std::to_string(lp.block_tokens) + ",rb=" + std::to_string(lp.read_blocks) + ",lw=" + std::to_string(lp.list_width) + ",sw=" + std::to_string(lp.sliding_window) + ",rr=" + std::to_string(lp.ring_rows);
                continue;
            }

            float scale = 0.0f;
            std::memcpy(&scale, &p.srfs[0], sizeof(scale));
            const float s_log2e = scale * 1.4426950408889634f;
            std::memcpy(&lp.scale_log2e_bits, &s_log2e, sizeof(s_log2e));

            lp.q_va         = tensor_va(p.tensors[0]);
            lp.bt_va        = tensor_va(p.tensors[3]);
            lp.seq_meta_va  = tensor_va(p.tensors[4]);
            lp.mask_va      = tensor_va(p.tensors[5]);
            lp.row_slots_va = tensor_va(p.tensors[10]);
            lp.k_cache_t    = p.tensors[1];
            lp.win_cache_t  = p.tensors[9];
            lp.out_t        = p.tensors[6];
            lp.attn_sink_t  = p.tensors[8];

            const int32_t list_src = spec.list_source_of(static_cast<uint32_t>(op.layer_idx));
            if (lp.sliding_window > 0u && list_src >= 0 && static_cast<size_t>(list_src) < idx_dense_meta.size()) {
                const bool uses_cand = spec.uses_candidates(static_cast<uint32_t>(list_src));
                const IdxDenseMeta& dm = idx_dense_meta[static_cast<size_t>(list_src)];
                if (!uses_cand) {
                    if (dm.has_sel && dm.has_emit && !dm.sel_use_cand && !dm.em_use_cand &&
                        dm.sel_ratio >= 1u && dm.sel_ratio == dm.em_ratio &&
                        dm.em_entry0 == lp.sliding_window && dm.em_voff == lp.sliding_window && dm.sel_topk > 0u) {
                        lp.has_oncard_dense_emit = true;
                        lp.idx_use_cand          = false;
                        lp.idx_ratio             = dm.sel_ratio;
                        lp.idx_topk              = dm.sel_topk;
                        lp.idx_full_slots        = dm.sel_slots;
                    }
                } else if (mme_attn_dense_cand_on()) {
                    const int32_t cand_src = spec.attention.sparse_indexer.candidate_source_layer;
                    if (cand_src >= 0 && static_cast<size_t>(cand_src) < idx_dense_meta.size()) {
                        const IdxDenseMeta& cdm = idx_dense_meta[static_cast<size_t>(cand_src)];
                        if (cdm.has_cand_sel && dm.has_sel && dm.has_emit && dm.sel_use_cand && dm.em_use_cand &&
                            dm.sel_ratio >= 1u && dm.sel_ratio == dm.em_ratio && cdm.cand_ratio == dm.sel_ratio &&
                            dm.sel_mc > 0u && cdm.cand_topk == dm.sel_mc &&
                            dm.em_entry0 == lp.sliding_window && dm.em_voff == lp.sliding_window && dm.sel_topk > 0u) {
                            lp.has_oncard_dense_emit = true;
                            lp.idx_use_cand          = true;
                            lp.idx_ratio             = dm.sel_ratio;
                            lp.idx_topk              = dm.sel_topk;
                            lp.idx_full_slots        = dm.sel_slots;
                            lp.idx_cand_mc           = dm.sel_mc;
                            lp.idx_cand_src_slots    = cdm.cand_slots;
                        }
                    }
                }
            }

            pi.layer_mask[static_cast<size_t>(op.layer_idx)] = 1u;
            pi.layers.emplace(op.layer_idx, lp);
        }

        // Deterministic source-group partitioning across ranks: layers sharing lp.mask_va stay on
        // the same owner rank so reader layers hit step_packed_tiles in O(1) without extra D2H.
        // Also compute exact tile_group_id for one-shot cross-rank SharedMmeAttnState broadcast.
        {
            std::unordered_map<uint64_t, uint8_t> mask_group;
            std::unordered_map<uint64_t, uint8_t> tile_group;
            uint8_t next_group = 0u;
            uint8_t next_tgrp  = 1u;
            for (int32_t lid = 0; lid < 128; ++lid) {
                if (pi.layer_mask[size_t(lid)] == 0u) continue;
                const MmeAttnLayerPlan& lpr = pi.layers.at(lid);
                const uint64_t mva = lpr.mask_va;
                auto it = mask_group.find(mva);
                if (it == mask_group.end()) {
                    it = mask_group.emplace(mva, next_group++).first;
                }
                pi.owner_rank[size_t(lid)] = it->second;

                uint64_t tg = 14695981039346656037ULL;
                for (uint64_t v : {lpr.mask_va, tensor_va(lpr.k_cache_t), lpr.bt_va,
                                   uint64_t(lpr.sliding_window), uint64_t(lpr.ring_rows),
                                   uint64_t(lpr.ring_slots), uint64_t(lpr.list_width),
                                   uint64_t(lpr.block_tokens), uint64_t(lpr.num_cache_blocks),
                                   uint64_t(lpr.read_blocks), uint64_t(lpr.idx_ratio)}) {
                    tg = mix(tg, v);
                }
                auto tit = tile_group.find(tg);
                if (tit == tile_group.end()) {
                    tit = tile_group.emplace(tg, next_tgrp++).first;
                }
                pi.tile_group_id[size_t(lid)] = tit->second;
            }
        }
        pi.usable = !pi.layers.empty();
        const uint64_t log_sig = (static_cast<uint64_t>(rows) << 16u) | static_cast<uint64_t>(bq);
        if (pi.usable && rank == 0u && logged_plans.emplace(log_sig, 1u).second) {
            logged_active = true;
            const bool is_bq128 = (bq > 64u);
            const bool pp_on = mme_attn_pingpong_on() && (is_bq128 ? sram128_dual_bank : sram_dual_bank);
            const bool ks3_active = is_bq128
                                        ? (pp_on && sram128_ks3_ready && mme_attn_deep_ks_on() && mme_attn_ks3_on())
                                        : (pp_on && sram_ks3_ready && mme_attn_ks3_on());
            const bool ks4_active = !is_bq128 && ks3_active && sram_ks4_ready && mme_attn_ks4_on();
            const bool deep_ks4_active = pi.deep_usable && (pi.deep_bq <= 64u) && mme_attn_pingpong_on() &&
                                         sram_dual_bank && sram_ks3_ready && mme_attn_ks3_on() &&
                                         sram_ks4_ready && mme_attn_ks4_on();
            const bool bq_fp8_sram    = is_bq128 ? sram128_fp8_ready : sram_fp8_ready;
            const bool bq_fp8_pv_sram = is_bq128 ? sram128_fp8_pv_ready : fp8_pv_sram_ready;
            const bool fp8_active     = pp_on && mme_attn_fp8_on() && bq_fp8_sram && pi.fp8_usable && rows >= 256u;
            const bool fp8_pv_active  = fp8_active && mme_attn_fp8_pv_on() && bq_fp8_pv_sram && pi.fp8_pv_usable;
            const MmeAttnFp8SramPlan& log_fp8_sp = is_bq128
                                                       ? (fp8_pv_active ? sram128_fp8_pv : sram128_fp8_qk)
                                                       : (fp8_pv_active ? sram64_fp8_pv : sram64_fp8_qk);
            const bool eff_ks3 = fp8_active ? (log_fp8_sp.ks_banks == 3u) : ks3_active;
            const double sram_mib = fp8_active
                                        ? (static_cast<double>(log_fp8_sp.total_bytes) / (1024.0 * 1024.0))
                                        : (is_bq128
                                               ? (ks3_active ? 43.1 : 38.1)
                                               : ((sram_dual_bank ? 20.0 : 11.0) +
                                                  (ks3_active ? 5.0 : 0.0) +
                                                  (ks4_active ? 5.0 : 0.0)));
            std::fprintf(stderr,
                         "[INFO] dsv41 mme_attn: enabled (rows=%u, bq=%u, M=%u, deep_bq=%u, deep_kv=%u, deep_ks4=%d, deep_ks=%d, bk=%u, layers=%zu, sram=%.1f MiB, "
                         "pingpong=%d, ks3=%d, ks4=%d, b2b=%d, tmp1=%d, tmp_fast=%d, pwave=%d, prom=%u, pipe_d2h=%d, shard=%d, icpref=%d, dcomp=%d, dcand=%d, cbk=%d, fuse_chunks=%d, "
                         "fp8=%d, fp8_pv=%d, fp8_colsc=%d, cascade=%d, donor_ecb=%d, donor_bin=%d, async_launch=%d, deep_bq128=%d, min_rows=%u, max_ch=%u)\n",
                         rows, bq, m_tile, pi.deep_usable ? pi.deep_bq : 0u, mme_attn_deep_kv_min(),
                         deep_ks4_active ? 1 : 0,
                         (sram128_ks3_ready && mme_attn_deep_ks_on()) ? 1 : 0,
                         kMmeAttnBk, pi.layers.size(), sram_mib,
                         pp_on ? 1 : 0,
                         eff_ks3 ? 1 : 0,
                         ks4_active ? 1 : 0,
                         mme_attn_b2b_on() ? 1 : 0,
                         mme_attn_temp_first_on() ? 1 : 0,
                         (mme_attn_temp_fast_on() && compact_moe_temp_ecb_fast_compile_on()) ? 1 : 0,
                         mme_attn_prog_wave_on() ? 1 : 0,
                         mme_attn_promote_hits(),
                         mme_attn_pipe_d2h_on() ? 1 : 0,
                         mme_attn_shard_build_on() ? 1 : 0,
                         mme_attn_icache_pref_on() ? 1 : 0,
                         mme_attn_dense_comp_fast_on() ? 1 : 0,
                         mme_attn_dense_cand_on() ? 1 : 0,
                         mme_attn_small_coarse_bk_on() ? 1 : 0,
                         (pp_on && mme_attn_fuse_chunks_on()) ? 1 : 0,
                         fp8_active ? 1 : 0,
                         fp8_pv_active ? 1 : 0,
                         (fp8_pv_active && log_fp8_sp.col_scaled) ? 1 : 0,
                         cascade_prefix_attn_on() ? 1 : 0,
                         mme_attn_reuse_donor_ecb_on() ? 1 : 0,
                         (mme_attn_reuse_donor_ecb_on() && mme_attn_donor_ecb_patch_on()) ? 1 : 0,
                         mme_attn_async_launch_on() ? 1 : 0,
                         mme_attn_deep_bq128_on() ? 1 : 0,
                         min_rows,
                         mme_attn_max_ch());
        }
        if (!pi.usable && rank == 0u) {
            std::fprintf(stderr,
                         "[WARN] mme_attn: 0 layers matched (rows=%u seen=%u cb=%u sz=%u srf=%u dim=%u zero=%u first=%s)\n",
                         rows, dbg_seen, dbg_cb_fail, dbg_sz_fail, dbg_srf_fail, dbg_dim_fail, dbg_zero_fail,
                         dbg_first.c_str());
        }
        return pi.usable ? &pi : nullptr;
    }

    // Reset a ChainOpSpec in-place while retaining heap capacity of tpc.tensors and tpc.srfs.
    static void reset_chain_op_inplace(::ge::ChainOpSpec& op) noexcept {
        op.engine_group            = ::ge::kScalGroupTpc;
        op.wait_before             = ::ge::ChainBarrierMode::kWaitAll;
        op.signal_after            = true;
        op.tpc_start_engine        = 0u;
        op.flags                   = 0u;
        op.kind                    = ::ge::ChainOpKind::kNormal;
        op.signal_sob_slot         = 0u;
        op.tpc.kernel_text_hbm_va  = 0ULL;
        op.tpc.tensors.clear();
        op.tpc.srfs.clear();
        for (uint32_t d = 0u; d < 5u; ++d) {
            op.tpc.base_cord[d] = 0u;
            op.tpc.grid_size[d] = 1u;
            op.tpc.box_size[d]  = 1u;
        }
        op.tpc.small_vlm               = false;
        op.tpc.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        op.tpc.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        op.tpc.code_hash               = 0ULL;
        op.mme_tmpl                    = nullptr;
        op.mme_addr_a                  = 0ULL;
        op.mme_addr_b                  = 0ULL;
        op.mme_addr_c                  = 0ULL;
        op.mme_addr_cout1              = 0ULL;
        op.wave_op9                    = nullptr;
        op.wait_sob_mask               = 0u;
        op.mme_b2b_read_count          = 0u;
        op.mme_b2b_write_count         = 0u;
        op.mme_b2b_footprint_valid     = false;
        op.row_balance                 = ::ge::TpcRowBalance{};
    }

    // Resize `ops` while recycling excess ChainOpSpecs into `h_ops_pool` so inner
    // `tpc.tensors`/`tpc.srfs` heap buffers survive across varying wave/layer sizes.
    void resize_ops_pooled(std::vector<::ge::ChainOpSpec>& ops, size_t n) const {
        if (ops.size() > n) {
            h_ops_pool.reserve(h_ops_pool.size() + (ops.size() - n));
            for (size_t k = n; k < ops.size(); ++k) {
                h_ops_pool.push_back(std::move(ops[k]));
            }
            ops.resize(n);
        } else if (ops.size() < n) {
            ops.reserve(n);
            while (ops.size() < n && !h_ops_pool.empty()) {
                ops.push_back(std::move(h_ops_pool.back()));
                h_ops_pool.pop_back();
            }
            if (ops.size() < n) {
                const size_t prev = ops.size();
                ops.resize(n);
                for (size_t k = prev; k < n; ++k) {
                    ops[k].tpc.tensors.reserve(8u);
                    ops[k].tpc.srfs.reserve(13u);
                }
            }
        }
    }

    static inline void init_tpc_op_explicit(::ge::ChainOpSpec& op) noexcept {
        op.engine_group                = ::ge::kScalGroupTpc;
        op.signal_after                = true;
        op.tpc_start_engine            = 0u;
        op.flags                       = ::ge::kChainOpExplicitSobSlots;
        op.kind                        = ::ge::ChainOpKind::kNormal;
        op.tpc.base_cord[0]            = 0u;
        op.tpc.base_cord[1]            = 0u;
        op.tpc.base_cord[2]            = 0u;
        op.tpc.base_cord[3]            = 0u;
        op.tpc.base_cord[4]            = 0u;
        op.tpc.grid_size[1]            = 1u;
        op.tpc.grid_size[2]            = 1u;
        op.tpc.grid_size[3]            = 1u;
        op.tpc.grid_size[4]            = 1u;
        op.tpc.box_size[1]             = 1u;
        op.tpc.box_size[2]             = 1u;
        op.tpc.box_size[3]             = 1u;
        op.tpc.box_size[4]             = 1u;
        op.tpc.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        op.tpc.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        op.mme_tmpl                    = nullptr;
        op.wave_op9                    = nullptr;
        op.mme_b2b_read_count          = 0u;
        op.mme_b2b_write_count         = 0u;
        op.mme_b2b_footprint_valid     = false;
        op.row_balance                 = ::ge::TpcRowBalance{};
    }

    static inline void init_mme_op_explicit(::ge::ChainOpSpec& op) noexcept {
        op.engine_group      = ::ge::kScalGroupMme;
        op.wait_before       = ::ge::ChainBarrierMode::kWaitTpc;
        op.signal_after      = true;
        op.tpc_start_engine  = 0u;
        op.flags             = ::ge::kChainOpExplicitSobSlots;
        op.kind              = ::ge::ChainOpKind::kNormal;
        op.mme_addr_cout1    = 0ULL;
        op.wave_op9          = nullptr;
    }

    static inline ::ge::BlockTpcTensor patch_tpc_va(::ge::BlockTpcTensor t, uint64_t va) noexcept {
        t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        t.base_addr_high = static_cast<uint32_t>(va >> 32u);
        return t;
    }

    void build_tile_ops(const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp, uint32_t q_chunk, uint32_t tile_kind,
                        uint32_t bk, std::vector<::ge::ChainOpSpec>& ops, uint32_t eff_bq = 0u) const {
        const uint32_t bq      = (eff_bq != 0u) ? eff_bq : pi.bq;
        const uint32_t m_tile  = bq * kMmeAttnHq;
        const uint32_t q_start = q_chunk * bq;
        const bool rst = (tile_kind == 0u || tile_kind == 1u);
        const bool fin = (tile_kind == 0u || tile_kind == 3u);
        const uint32_t mf = (rst ? kPfFlagResetAcc : 0u) | (fin ? (kPfFlagFinalize | kPfFlagSink) : 0u);
        const uint32_t tpcs = banz::kG2DefaultTpcCores;
        const bool     use128   = (bq > 64u);
        const uint64_t k0_va    = use128 ? sram128_k_va[0]  : sram_k_va[0];
        const uint64_t s0_va    = use128 ? sram128_s_va[0]  : sram_s_va[0];
        const uint64_t p0_va    = use128 ? sram128_p_va[0]  : sram_p_va[0];
        const uint64_t o0_va    = use128 ? sram128_o_va[0]  : sram_o_va[0];
        const uint64_t ml0_va   = use128 ? sram128_ml_va[0] : sram_ml_va[0];
        const uint64_t oacc_va  = use128 ? sram128_oacc_va  : sram_oacc_va;
        const uint64_t mlacc_va = use128 ? sram128_mlacc_va : sram_mlacc_va;
        const auto dum = ::ge::make_tpc_tensor_2d(dummy_va, ::ge::kTpcDtFp32, 1u, 1u);
        const auto k_out_t = ::ge::make_tpc_tensor_2d(k0_va, ::ge::kTpcDtBf16, kMmeAttnDim, bk);
        const auto s_t     = ::ge::make_tpc_tensor_2d(s0_va, ::ge::kTpcDtFp32, bk, m_tile);
        const auto p_t     = ::ge::make_tpc_tensor_2d(p0_va, ::ge::kTpcDtBf16, bk, m_tile);
        const auto o_t     = ::ge::make_tpc_tensor_2d(o0_va, ::ge::kTpcDtFp32, kMmeAttnDim, m_tile);
        const auto oacc_t  = ::ge::make_tpc_tensor_2d(oacc_va, ::ge::kTpcDtFp32, kMmeAttnDim, m_tile);
        const auto mlt_t   = ::ge::make_tpc_tensor_2d(ml0_va, ::ge::kTpcDtFp32, 4u, m_tile);
        const auto mla_t   = ::ge::make_tpc_tensor_2d(mlacc_va, ::ge::kTpcDtFp32, 2u, m_tile);
        const uint32_t scr_bank = (lp.layer_idx >= 0 && lp.layer_idx < 128)
                                      ? (uint32_t(pi.owner_rank[size_t(lp.layer_idx)]) & 1u)
                                      : 0u;
        const uint32_t slot_idx   = scr_slot(q_chunk, tile_kind, lp.rows, bq);
        const uint64_t slot_bytes = slot_bytes_for_bq(bq);
        const uint64_t sbase      = hbm_scr[scr_bank].dev_va + uint64_t(slot_idx) * slot_bytes;
        const auto upb_t   = ::ge::make_tpc_tensor_2d(sbase, ::ge::kTpcDtInt32, bk, 1u);
        const auto usl_t   = ::ge::make_tpc_tensor_2d(sbase + 4096ULL, ::ge::kTpcDtInt32, bk, 1u);
        const auto mask_t  = ::ge::make_tpc_tensor_2d(sbase + 8192ULL, ::ge::kTpcDtUint32, kMmeAttnMaskW, bq);

        resize_ops_pooled(ops, 5u);
        for (size_t k = 0u; k < 5u; ++k) reset_chain_op_inplace(ops[k]);

        // 0. Gather K_tile [512, bk] into SRAM.
        ops[0].engine_group = ::ge::kScalGroupTpc;
        ops[0].wait_before  = ::ge::ChainBarrierMode::kNone;
        ops[0].tpc.kernel_text_hbm_va = gather_va;
        ops[0].tpc.code_hash          = gather_hash;
        ops[0].tpc.small_vlm          = gather_sv;
        ops[0].tpc.grid_size[0]       = bk;
        ops[0].tpc.grid_size[1]       = 1u;
        ops[0].tpc.box_size[0]        = (bk + tpcs - 1u) / tpcs;
        ops[0].tpc.box_size[1]        = 1u;
        ops[0].tpc.tensors.assign({lp.k_cache_t, lp.win_cache_t, upb_t, usl_t, k_out_t});
        ops[0].tpc.srfs.assign({bk, 0u});

        // 1. MME QK^T: [m_tile, 512] x [512, bk] -> FP32 S_tile [bk, m_tile].
        ops[1].engine_group = ::ge::kScalGroupMme;
        ops[1].wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
        ops[1].mme_tmpl     = &pi.qk_tmpl_for(bq, bk);
        ops[1].mme_addr_a   = lp.q_va + uint64_t(q_start) * kMmeAttnHq * kMmeAttnDim * 2ULL;
        ops[1].mme_addr_b   = k0_va;
        ops[1].mme_addr_c   = s0_va;
        CompactMoeCache::stamp_compact_mme_footprint(ops[1]);

        // 2. Bitmask sparse softmax: S_tile -> P_tile + ml_tile (causality baked in mask_u32, flags=0).
        ops[2].engine_group = ::ge::kScalGroupTpc;
        ops[2].wait_before  = ::ge::ChainBarrierMode::kWaitMme;
        ops[2].tpc.kernel_text_hbm_va = softmax_va;
        ops[2].tpc.code_hash          = softmax_hash;
        ops[2].tpc.small_vlm          = softmax_sv;
        ops[2].tpc.grid_size[0]       = m_tile;
        ops[2].tpc.grid_size[1]       = 1u;
        ops[2].tpc.box_size[0]        = (m_tile + tpcs - 1u) / tpcs;
        ops[2].tpc.box_size[1]        = 1u;
        ops[2].tpc.tensors.assign({s_t, mask_t, p_t, mlt_t});
        ops[2].tpc.srfs.assign({bk, 0u, 0u, bq, bk, 0u, kMmeAttnHq, 0u, lp.scale_log2e_bits});

        // 3. MME PV: [m_tile, bk] x [bk, 512] -> FP32 O_tile [512, m_tile].
        ops[3].engine_group = ::ge::kScalGroupMme;
        ops[3].wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
        ops[3].mme_tmpl     = &pi.pv_tmpl_for(bq, bk);
        ops[3].mme_addr_a   = p0_va;
        ops[3].mme_addr_b   = k0_va;
        ops[3].mme_addr_c   = o0_va;
        CompactMoeCache::stamp_compact_mme_footprint(ops[3]);

        // 4. Mode 3 online merge / finalize with PF_FLAG_SINK.
        ops[4].engine_group = ::ge::kScalGroupTpc;
        ops[4].wait_before  = ::ge::ChainBarrierMode::kWaitMme;
        ops[4].tpc.kernel_text_hbm_va = merge_va;
        ops[4].tpc.code_hash          = merge_hash;
        ops[4].tpc.small_vlm          = merge_sv;
        ops[4].tpc.grid_size[0]       = m_tile;
        ops[4].tpc.grid_size[1]       = 1u;
        ops[4].tpc.box_size[0]        = (m_tile + tpcs - 1u) / tpcs;
        ops[4].tpc.box_size[1]        = 1u;
        ops[4].tpc.tensors.assign({o_t, mlt_t, oacc_t, mla_t, fin ? lp.out_t : dum, dum,
                                   fin ? lp.attn_sink_t : dum, dum});
        ops[4].tpc.srfs.assign({3u, mf, 0u, 0u, kMmeAttnHq, q_start, 0u, lp.rows, 0u, 0u, 0u, 0u, 0u});
    }

    // Build a multi-tile (single or multi-q_chunk) dual-bank SRAM ping-pong BF16 chain (5 * n_tiles ops).
    // Reuses `ops` and inner `tpc.tensors`/`tpc.srfs` buffers in-place (zero per-layer heap allocs).
    void build_pingpong_ops(const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp,
                            const TileMeta* tiles, uint32_t n_tiles,
                            std::vector<::ge::ChainOpSpec>& ops, uint32_t eff_bq = 0u) const {
        if (n_tiles == 0u) {
            ops.clear();
            return;
        }
        const uint32_t bq      = (eff_bq != 0u) ? eff_bq : pi.bq;
        if (n_tiles == 1u) {
            build_tile_ops(pi, lp, tiles[0].qc, tiles[0].kind, tiles[0].bk, ops, bq);
            return;
        }
        static_assert(kMmeAttnMaxFusedTilesCap * banz::kG2DefaultTpcCores <= 32767u,
                      "Dedicated per-role TPC SOB must never overflow 15-bit hardware counter");
        const uint32_t m_tile  = bq * kMmeAttnHq;
        const uint32_t tpcs    = banz::kG2DefaultTpcCores;
        const uint32_t row_box = (m_tile + tpcs - 1u) / tpcs;
        const bool     use128     = (bq > 64u);
        const bool     use128_ks3 = use128 && sram128_ks3_ready && mme_attn_deep_ks_on() && mme_attn_ks3_on();
        const uint64_t o128_ks3_pair[2] = {sram128_ks3_o_va, sram128_ks3_o_va};
        const uint64_t* k_vas   = use128_ks3 ? sram128_ks3_k_va  : (use128 ? sram128_k_va  : sram_k_va);
        const uint64_t* s_vas   = use128_ks3 ? sram128_ks3_s_va  : (use128 ? sram128_s_va  : sram_s_va);
        const uint64_t* p_vas   = use128_ks3 ? sram128_ks3_p_va  : (use128 ? sram128_p_va  : sram_p_va);
        const uint64_t* o_vas   = use128_ks3 ? o128_ks3_pair     : (use128 ? sram128_o_va  : sram_o_va);
        const uint64_t* ml_vas  = use128_ks3 ? sram128_ks3_ml_va : (use128 ? sram128_ml_va : sram_ml_va);
        const uint64_t  oacc_va = use128_ks3 ? sram128_ks3_oacc_va  : (use128 ? sram128_oacc_va  : sram_oacc_va);
        const uint64_t  mlacc_va = use128_ks3 ? sram128_ks3_mlacc_va : (use128 ? sram128_mlacc_va : sram_mlacc_va);
        const uint64_t  slot_bytes = slot_bytes_for_bq(bq);
        const auto     dum     = ::ge::make_tpc_tensor_2d(dummy_va, ::ge::kTpcDtFp32, 1u, 1u);
        const auto     oacc_t  = ::ge::make_tpc_tensor_2d(oacc_va, ::ge::kTpcDtFp32, kMmeAttnDim, m_tile);
        const auto     mla_t   = ::ge::make_tpc_tensor_2d(mlacc_va, ::ge::kTpcDtFp32, 2u, m_tile);
        const uint32_t scr_bank = (lp.layer_idx >= 0 && lp.layer_idx < 128)
                                      ? (uint32_t(pi.owner_rank[size_t(lp.layer_idx)]) & 1u)
                                      : 0u;

        const size_t total_ops = size_t(n_tiles) * 5u;
        resize_ops_pooled(ops, total_ops);
        size_t op_cur = 0u;

        auto next_tpc = [&]() noexcept -> ::ge::ChainOpSpec& {
            ::ge::ChainOpSpec& op = ops[op_cur++];
            init_tpc_op_explicit(op);
            return op;
        };
        auto next_mme = [&]() noexcept -> ::ge::ChainOpSpec& {
            ::ge::ChainOpSpec& op = ops[op_cur++];
            init_mme_op_explicit(op);
            return op;
        };
        auto tile_sbase = [&](uint32_t t) noexcept -> uint64_t {
            const uint32_t slot_idx = scr_slot(tiles[t].qc, tiles[t].kind, lp.rows, bq);
            return hbm_scr[scr_bank].dev_va + uint64_t(slot_idx) * slot_bytes;
        };
        const uint32_t n_ks_banks = use128
                                        ? (use128_ks3 ? 3u : 2u)
                                        : ((sram_ks4_ready && mme_attn_ks4_on())
                                               ? 4u
                                               : ((sram_ks3_ready && mme_attn_ks3_on()) ? 3u : 2u));
        ::ge::BlockTpcTensor k_t[4][kMmeAttnNumBkTiers]{};
        ::ge::BlockTpcTensor s_t[4][kMmeAttnNumBkTiers]{};
        ::ge::BlockTpcTensor p_t[2][kMmeAttnNumBkTiers]{};
        ::ge::BlockTpcTensor upb_tmpl[kMmeAttnNumBkTiers]{};
        uint32_t             gather_box_x[kMmeAttnNumBkTiers]{};
        for (uint32_t ti = 0u; ti < kMmeAttnNumBkTiers; ++ti) {
            const uint32_t tbk = kMmeAttnBkTiers[ti];
            gather_box_x[ti]   = (tbk + tpcs - 1u) / tpcs;
            upb_tmpl[ti]       = ::ge::make_tpc_tensor_2d(0ULL, ::ge::kTpcDtInt32, tbk, 1u);
            for (uint32_t ks = 0u; ks < n_ks_banks; ++ks) {
                k_t[ks][ti] = ::ge::make_tpc_tensor_2d(k_vas[ks], ::ge::kTpcDtBf16, kMmeAttnDim, tbk);
                s_t[ks][ti] = ::ge::make_tpc_tensor_2d(s_vas[ks], ::ge::kTpcDtFp32, tbk, m_tile);
            }
            for (uint32_t po = 0u; po < 2u; ++po) {
                p_t[po][ti] = ::ge::make_tpc_tensor_2d(p_vas[po], ::ge::kTpcDtBf16, tbk, m_tile);
            }
        }
        const ::ge::BlockTpcTensor mask_tmpl =
            ::ge::make_tpc_tensor_2d(0ULL, ::ge::kTpcDtUint32, kMmeAttnMaskW, bq);
        const ::ge::BlockTpcTensor o_t[2] = {
            ::ge::make_tpc_tensor_2d(o_vas[0], ::ge::kTpcDtFp32, kMmeAttnDim, m_tile),
            ::ge::make_tpc_tensor_2d(o_vas[1], ::ge::kTpcDtFp32, kMmeAttnDim, m_tile),
        };
        const ::ge::BlockTpcTensor ml_t[2] = {
            ::ge::make_tpc_tensor_2d(ml_vas[0], ::ge::kTpcDtFp32, 4u, m_tile),
            ::ge::make_tpc_tensor_2d(ml_vas[1], ::ge::kTpcDtFp32, 4u, m_tile),
        };
        const bool use_deep_tmpls = pi.deep_usable && (bq == pi.deep_bq);
        const auto& qk_tmpls      = use_deep_tmpls ? pi.tmpl_qk_deep : pi.tmpl_qk;
        const auto& pv_tmpls      = use_deep_tmpls ? pi.tmpl_pv_deep : pi.tmpl_pv;
        const auto& qk_fps        = use_deep_tmpls ? pi.fp_qk_deep : pi.fp_qk;
        const auto& pv_fps        = use_deep_tmpls ? pi.fp_pv_deep : pi.fp_pv;

        // 4-bank KS4 (`K[0..3], S[0..3]`) + 2-bank PO (`P[0..1], O[0..1], ml[0..1]`) paired-wave BF16 pipeline:
        // runs G, SM, and M in back-to-back pairs (`G(t+2),G(t+3)`, `SM(t),SM(t+1)`, `M(t),M(t+1)`), halving
        // cold TPC I-cache flushes while preserving 100% MME B2B EB elision, TPC/MME overlap, and bit-exact order.
        if (n_ks_banks == 4u) {
            static constexpr uint8_t kSobTpcG[4]  = {0u, 1u, 2u, 3u};
            static constexpr uint8_t kSobTpcSM[2] = {4u, 5u};
            static constexpr uint8_t kSobTpcM[2]  = {6u, 7u};
            static constexpr uint8_t kSobMmeQK[4] = {0u, 1u, 2u, 3u};
            static constexpr uint8_t kSobMmePV[2] = {4u, 5u};

            auto emit_gather4 = [&](uint32_t t) {
                const uint32_t ks    = t & 3u;
                const uint32_t bk    = tiles[t].bk;
                const uint32_t ti    = mme_attn_bk_tier_idx(bk);
                const uint64_t sbase = tile_sbase(t);
                ::ge::ChainOpSpec& op = next_tpc();
                op.wait_before            = ::ge::ChainBarrierMode::kNone;
                op.signal_sob_slot        = kSobTpcG[ks];
                op.wait_sob_mask          = 0u;
                op.tpc.kernel_text_hbm_va = gather_va;
                op.tpc.code_hash          = gather_hash;
                op.tpc.small_vlm          = gather_sv;
                op.tpc.grid_size[0]       = bk;
                op.tpc.box_size[0]        = gather_box_x[ti];
                op.tpc.tensors.resize(5u);
                op.tpc.tensors[0] = lp.k_cache_t;
                op.tpc.tensors[1] = lp.win_cache_t;
                op.tpc.tensors[2] = patch_tpc_va(upb_tmpl[ti], sbase);
                op.tpc.tensors[3] = patch_tpc_va(upb_tmpl[ti], sbase + 4096ULL);
                op.tpc.tensors[4] = k_t[ks][ti];
                op.tpc.srfs.resize(2u);
                op.tpc.srfs[0] = bk;
                op.tpc.srfs[1] = 0u;
            };

            auto emit_qk4 = [&](uint32_t t) {
                const uint32_t ks         = t & 3u;
                const uint32_t ti         = mme_attn_bk_tier_idx(tiles[t].bk);
                const uint32_t q_start    = tiles[t].qc * bq;
                const uint64_t q_chunk_va = lp.q_va + uint64_t(q_start) * kMmeAttnHq * kMmeAttnDim * 2ULL;
                ::ge::ChainOpSpec& op = next_mme();
                op.signal_sob_slot = kSobMmeQK[ks];
                op.wait_sob_mask   = 1u << kSobTpcG[ks];
                op.mme_tmpl        = &qk_tmpls[ti];
                op.mme_addr_a      = q_chunk_va;
                op.mme_addr_b      = sram_k_va[ks];
                op.mme_addr_c      = sram_s_va[ks];
                CompactMoeCache::stamp_compact_mme_footprint_fast(op, qk_fps[ti]);
            };

            auto emit_softmax4 = [&](uint32_t t) {
                const uint32_t ks    = t & 3u;
                const uint32_t po    = t & 1u;
                const uint32_t bk    = tiles[t].bk;
                const uint32_t ti    = mme_attn_bk_tier_idx(bk);
                const uint64_t sbase = tile_sbase(t);
                ::ge::ChainOpSpec& op = next_tpc();
                op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
                op.signal_sob_slot        = kSobTpcSM[po];
                op.wait_sob_mask          = 1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmeQK[ks]);
                op.tpc.kernel_text_hbm_va = softmax_va;
                op.tpc.code_hash          = softmax_hash;
                op.tpc.small_vlm          = softmax_sv;
                op.tpc.grid_size[0]       = m_tile;
                op.tpc.box_size[0]        = row_box;
                op.tpc.tensors.resize(4u);
                op.tpc.tensors[0] = s_t[ks][ti];
                op.tpc.tensors[1] = patch_tpc_va(mask_tmpl, sbase + 8192ULL);
                op.tpc.tensors[2] = p_t[po][ti];
                op.tpc.tensors[3] = ml_t[po];
                op.tpc.srfs.resize(9u);
                op.tpc.srfs[0] = bk; op.tpc.srfs[1] = 0u; op.tpc.srfs[2] = 0u;
                op.tpc.srfs[3] = bq; op.tpc.srfs[4] = bk; op.tpc.srfs[5] = 0u;
                op.tpc.srfs[6] = kMmeAttnHq; op.tpc.srfs[7] = 0u; op.tpc.srfs[8] = lp.scale_log2e_bits;
            };

            auto emit_pv4 = [&](uint32_t t) {
                const uint32_t ks = t & 3u;
                const uint32_t po = t & 1u;
                const uint32_t ti = mme_attn_bk_tier_idx(tiles[t].bk);
                ::ge::ChainOpSpec& op = next_mme();
                op.signal_sob_slot = kSobMmePV[po];
                op.wait_sob_mask   = (1u << kSobTpcSM[po]) | ((t >= 2u) ? (1u << kSobTpcM[po]) : 0u);
                op.mme_tmpl        = &pv_tmpls[ti];
                op.mme_addr_a      = sram_p_va[po];
                op.mme_addr_b      = sram_k_va[ks];
                op.mme_addr_c      = sram_o_va[po];
                CompactMoeCache::stamp_compact_mme_footprint_fast(op, pv_fps[ti]);
            };

            auto emit_merge4 = [&](uint32_t t) {
                const uint32_t po      = t & 1u;
                const uint32_t kind    = tiles[t].kind;
                const uint32_t q_start = tiles[t].qc * bq;
                const bool rst         = (kind == 0u || kind == 1u);
                const bool fin         = (kind == 0u || kind == 3u);
                const uint32_t mf      = (rst ? kPfFlagResetAcc : 0u) | (fin ? (kPfFlagFinalize | kPfFlagSink) : 0u);
                ::ge::ChainOpSpec& op = next_tpc();
                op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
                op.signal_sob_slot        = kSobTpcM[po];
                op.wait_sob_mask          = 1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmePV[po]);
                op.tpc.kernel_text_hbm_va = merge_va;
                op.tpc.code_hash          = merge_hash;
                op.tpc.small_vlm          = merge_sv;
                op.tpc.grid_size[0]       = m_tile;
                op.tpc.box_size[0]        = row_box;
                op.tpc.tensors.resize(8u);
                op.tpc.tensors[0] = o_t[po];
                op.tpc.tensors[1] = ml_t[po];
                op.tpc.tensors[2] = oacc_t;
                op.tpc.tensors[3] = mla_t;
                op.tpc.tensors[4] = fin ? lp.out_t : dum;
                op.tpc.tensors[5] = dum;
                op.tpc.tensors[6] = fin ? lp.attn_sink_t : dum;
                op.tpc.tensors[7] = dum;
                op.tpc.srfs.resize(13u);
                op.tpc.srfs[0] = 3u; op.tpc.srfs[1] = mf; op.tpc.srfs[2] = 0u; op.tpc.srfs[3] = 0u;
                op.tpc.srfs[4] = kMmeAttnHq; op.tpc.srfs[5] = q_start; op.tpc.srfs[6] = 0u;
                op.tpc.srfs[7] = lp.rows; op.tpc.srfs[8] = 0u; op.tpc.srfs[9] = 0u;
                op.tpc.srfs[10] = 0u; op.tpc.srfs[11] = 0u; op.tpc.srfs[12] = 0u;
            };

            // Prologue: G(0), G(1) back-to-back (warm I-cache!) -> QK(0), QK(1) B2B.
            emit_gather4(0u);
            emit_qk4(0u);
            emit_gather4(1u);
            emit_qk4(1u);

            // Paired steady-state waves: SM(t,t+1) -> PV(t,t+1) || G(t+2,t+3) -> QK(t+2,t+3) || M(t,t+1).
            uint32_t t = 0u;
            for (; t + 1u < n_tiles; t += 2u) {
                emit_softmax4(t);
                emit_pv4(t);
                emit_softmax4(t + 1u);
                emit_pv4(t + 1u);
                if (t + 2u < n_tiles) {
                    emit_gather4(t + 2u);
                    emit_qk4(t + 2u);
                }
                if (t + 3u < n_tiles) {
                    emit_gather4(t + 3u);
                    emit_qk4(t + 3u);
                }
                emit_merge4(t);
                emit_merge4(t + 1u);
            }
            if (t < n_tiles) {
                emit_softmax4(t);
                emit_pv4(t);
                emit_merge4(t);
            }
            return;
        }

        // 3-bank KS (`K[0..2], S[0..2]`) QK-ahead pipeline:
        //   - bq <= 64  (`!use128_ks3`): 2-bank PO (`P[0..1], O[0..1], ml[0..1]`), 25.0 MiB SRAM
        //   - bq == 128 (`use128_ks3`):  2-bank P/ml + 1-bank O (`O[0]`), 43.08 MiB SRAM <= 44 MiB;
        //     strictly serializes `PV(t-1) -> M(t-1) -> PV(t)` on `O[0]` while overlapping `QK(t+1)`
        //     on MME with `SM(t) + M(t-1)` on TPC for zero MME softmax bubbles across all bq=128 tiles.
        if (n_ks_banks == 3u) {
            static constexpr uint8_t kSobTpcG[3]  = {0u, 1u, 2u};
            static constexpr uint8_t kSobTpcSM[2] = {3u, 4u};
            static constexpr uint8_t kSobTpcM[2]  = {5u, 6u};
            static constexpr uint8_t kSobMmeQK[3] = {0u, 1u, 2u};
            static constexpr uint8_t kSobMmePV[2] = {3u, 4u};

            auto emit_gather3 = [&](uint32_t t, bool wait_m0 = false) {
                const uint32_t ks    = t % 3u;
                const uint32_t bk    = tiles[t].bk;
                const uint32_t ti    = mme_attn_bk_tier_idx(bk);
                const uint64_t sbase = tile_sbase(t);
                ::ge::ChainOpSpec& op = next_tpc();
                op.wait_before            = wait_m0 ? ::ge::ChainBarrierMode::kWaitTpc : ::ge::ChainBarrierMode::kNone;
                op.signal_sob_slot        = kSobTpcG[ks];
                op.wait_sob_mask          = wait_m0 ? (1u << kSobTpcM[0]) : 0u;
                op.tpc.kernel_text_hbm_va = gather_va;
                op.tpc.code_hash          = gather_hash;
                op.tpc.small_vlm          = gather_sv;
                op.tpc.grid_size[0]       = bk;
                op.tpc.box_size[0]        = gather_box_x[ti];
                op.tpc.tensors.resize(5u);
                op.tpc.tensors[0] = lp.k_cache_t;
                op.tpc.tensors[1] = lp.win_cache_t;
                op.tpc.tensors[2] = patch_tpc_va(upb_tmpl[ti], sbase);
                op.tpc.tensors[3] = patch_tpc_va(upb_tmpl[ti], sbase + 4096ULL);
                op.tpc.tensors[4] = k_t[ks][ti];
                op.tpc.srfs.resize(2u);
                op.tpc.srfs[0] = bk;
                op.tpc.srfs[1] = 0u;
            };

            auto emit_qk3 = [&](uint32_t t) {
                const uint32_t ks         = t % 3u;
                const uint32_t ti         = mme_attn_bk_tier_idx(tiles[t].bk);
                const uint32_t q_start    = tiles[t].qc * bq;
                const uint64_t q_chunk_va = lp.q_va + uint64_t(q_start) * kMmeAttnHq * kMmeAttnDim * 2ULL;
                ::ge::ChainOpSpec& op = next_mme();
                op.signal_sob_slot = kSobMmeQK[ks];
                op.wait_sob_mask   = 1u << kSobTpcG[ks];
                op.mme_tmpl        = &qk_tmpls[ti];
                op.mme_addr_a      = q_chunk_va;
                op.mme_addr_b      = k_vas[ks];
                op.mme_addr_c      = s_vas[ks];
                CompactMoeCache::stamp_compact_mme_footprint_fast(op, qk_fps[ti]);
            };

            auto emit_softmax3 = [&](uint32_t t, bool wait_m0 = false) {
                const uint32_t ks    = t % 3u;
                const uint32_t po    = t & 1u;
                const uint32_t bk    = tiles[t].bk;
                const uint32_t ti    = mme_attn_bk_tier_idx(bk);
                const uint64_t sbase = tile_sbase(t);
                ::ge::ChainOpSpec& op = next_tpc();
                op.wait_before            = wait_m0 ? ::ge::ChainBarrierMode::kWaitAll : ::ge::ChainBarrierMode::kWaitMme;
                op.signal_sob_slot        = kSobTpcSM[po];
                op.wait_sob_mask          = (1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmeQK[ks])) |
                                            (wait_m0 ? (1u << kSobTpcM[0]) : 0u);
                op.tpc.kernel_text_hbm_va = softmax_va;
                op.tpc.code_hash          = softmax_hash;
                op.tpc.small_vlm          = softmax_sv;
                op.tpc.grid_size[0]       = m_tile;
                op.tpc.box_size[0]        = row_box;
                op.tpc.tensors.resize(4u);
                op.tpc.tensors[0] = s_t[ks][ti];
                op.tpc.tensors[1] = patch_tpc_va(mask_tmpl, sbase + 8192ULL);
                op.tpc.tensors[2] = p_t[po][ti];
                op.tpc.tensors[3] = ml_t[po];
                op.tpc.srfs.resize(9u);
                op.tpc.srfs[0] = bk; op.tpc.srfs[1] = 0u; op.tpc.srfs[2] = 0u;
                op.tpc.srfs[3] = bq; op.tpc.srfs[4] = bk; op.tpc.srfs[5] = 0u;
                op.tpc.srfs[6] = kMmeAttnHq; op.tpc.srfs[7] = 0u; op.tpc.srfs[8] = lp.scale_log2e_bits;
            };

            auto emit_pv3 = [&](uint32_t t, bool single_o = false) {
                const uint32_t ks     = t % 3u;
                const uint32_t po     = t & 1u;
                const uint32_t ob     = single_o ? 0u : po;
                const uint32_t ti     = mme_attn_bk_tier_idx(tiles[t].bk);
                ::ge::ChainOpSpec& op = next_mme();
                op.signal_sob_slot = kSobMmePV[ob];
                op.wait_sob_mask   = (1u << kSobTpcSM[po]) |
                                     (single_o ? ((t >= 1u) ? (1u << kSobTpcM[0]) : 0u)
                                               : ((t >= 2u) ? (1u << kSobTpcM[po]) : 0u));
                op.mme_tmpl        = &pv_tmpls[ti];
                op.mme_addr_a      = p_vas[po];
                op.mme_addr_b      = k_vas[ks];
                op.mme_addr_c      = o_vas[ob];
                CompactMoeCache::stamp_compact_mme_footprint_fast(op, pv_fps[ti]);
            };

            auto emit_merge3 = [&](uint32_t t, bool single_o = false) {
                const uint32_t po      = t & 1u;
                const uint32_t ob      = single_o ? 0u : po;
                const uint32_t kind    = tiles[t].kind;
                const uint32_t q_start = tiles[t].qc * bq;
                const bool rst         = (kind == 0u || kind == 1u);
                const bool fin         = (kind == 0u || kind == 3u);
                const uint32_t mf      = (rst ? kPfFlagResetAcc : 0u) | (fin ? (kPfFlagFinalize | kPfFlagSink) : 0u);
                ::ge::ChainOpSpec& op = next_tpc();
                op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
                op.signal_sob_slot        = kSobTpcM[ob];
                op.wait_sob_mask          = 1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmePV[ob]);
                op.tpc.kernel_text_hbm_va = merge_va;
                op.tpc.code_hash          = merge_hash;
                op.tpc.small_vlm          = merge_sv;
                op.tpc.grid_size[0]       = m_tile;
                op.tpc.box_size[0]        = row_box;
                op.tpc.tensors.resize(8u);
                op.tpc.tensors[0] = o_t[ob];
                op.tpc.tensors[1] = ml_t[po];
                op.tpc.tensors[2] = oacc_t;
                op.tpc.tensors[3] = mla_t;
                op.tpc.tensors[4] = fin ? lp.out_t : dum;
                op.tpc.tensors[5] = dum;
                op.tpc.tensors[6] = fin ? lp.attn_sink_t : dum;
                op.tpc.tensors[7] = dum;
                op.tpc.srfs.resize(13u);
                op.tpc.srfs[0] = 3u; op.tpc.srfs[1] = mf; op.tpc.srfs[2] = 0u; op.tpc.srfs[3] = 0u;
                op.tpc.srfs[4] = kMmeAttnHq; op.tpc.srfs[5] = q_start; op.tpc.srfs[6] = 0u;
                op.tpc.srfs[7] = lp.rows; op.tpc.srfs[8] = 0u; op.tpc.srfs[9] = 0u;
                op.tpc.srfs[10] = 0u; op.tpc.srfs[11] = 0u; op.tpc.srfs[12] = 0u;
            };

            // Prologue: G(0)->QK(0) || G(1)->QK(1) (overlaps G(1) with QK(0), QK(1) with SM(0)).
            emit_gather3(0u);
            emit_qk3(0u);
            emit_gather3(1u);
            emit_qk3(1u);

            if (use128_ks3) {
                for (uint32_t t = 0u; t < n_tiles; ++t) {
                    emit_softmax3(t, /*wait_m0=*/t >= 2u);
                    if (t >= 1u) {
                        emit_merge3(t - 1u, /*single_o=*/true);
                    }
                    emit_pv3(t, /*single_o=*/true);
                    if (t + 2u < n_tiles) {
                        emit_gather3(t + 2u, /*wait_m0=*/t >= 1u);
                        emit_qk3(t + 2u);
                    }
                }
                emit_merge3(n_tiles - 1u, /*single_o=*/true);
            } else {
                for (uint32_t t = 0u; t < n_tiles; ++t) {
                    emit_softmax3(t);
                    emit_pv3(t);
                    if (t >= 1u) {
                        emit_merge3(t - 1u);
                    }
                    if (t + 2u < n_tiles) {
                        emit_gather3(t + 2u);
                        emit_qk3(t + 2u);
                    }
                }
                emit_merge3(n_tiles - 1u);
            }
            return;
        }

        static constexpr uint8_t  kSobTpcGather  = 0u;
        static constexpr uint8_t  kSobTpcSoftmax = 1u;
        static constexpr uint8_t  kSobTpcMerge   = 2u;
        static constexpr uint8_t  kSobMmeQk      = 0u;
        static constexpr uint8_t  kSobMmePv      = 1u;
        static constexpr uint32_t kWaitGather    = 1u << kSobTpcGather;
        static constexpr uint32_t kWaitSoftmax   = 1u << kSobTpcSoftmax;
        static constexpr uint32_t kWaitQk        = 1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmeQk);
        static constexpr uint32_t kWaitPv        = 1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmePv);

        auto emit_gather = [&](uint32_t t) {
            const uint32_t b     = t & 1u;
            const uint32_t bk    = tiles[t].bk;
            const uint32_t ti    = mme_attn_bk_tier_idx(bk);
            const uint64_t sbase = tile_sbase(t);
            ::ge::ChainOpSpec& op = next_tpc();
            op.wait_before            = ::ge::ChainBarrierMode::kNone;
            op.signal_sob_slot        = kSobTpcGather;
            op.wait_sob_mask          = 0u;
            op.tpc.kernel_text_hbm_va = gather_va;
            op.tpc.code_hash          = gather_hash;
            op.tpc.small_vlm          = gather_sv;
            op.tpc.grid_size[0]       = bk;
            op.tpc.box_size[0]        = gather_box_x[ti];
            op.tpc.tensors.resize(5u);
            op.tpc.tensors[0] = lp.k_cache_t;
            op.tpc.tensors[1] = lp.win_cache_t;
            op.tpc.tensors[2] = patch_tpc_va(upb_tmpl[ti], sbase);
            op.tpc.tensors[3] = patch_tpc_va(upb_tmpl[ti], sbase + 4096ULL);
            op.tpc.tensors[4] = k_t[b][ti];
            op.tpc.srfs.resize(2u);
            op.tpc.srfs[0] = bk;
            op.tpc.srfs[1] = 0u;
        };

        auto emit_qk = [&](uint32_t t) {
            const uint32_t b          = t & 1u;
            const uint32_t ti         = mme_attn_bk_tier_idx(tiles[t].bk);
            const uint32_t q_start    = tiles[t].qc * bq;
            const uint64_t q_chunk_va = lp.q_va + uint64_t(q_start) * kMmeAttnHq * kMmeAttnDim * 2ULL;
            ::ge::ChainOpSpec& op = next_mme();
            op.signal_sob_slot = kSobMmeQk;
            op.wait_sob_mask   = kWaitGather;
            op.mme_tmpl        = &qk_tmpls[ti];
            op.mme_addr_a      = q_chunk_va;
            op.mme_addr_b      = k_vas[b];
            op.mme_addr_c      = s_vas[b];
            CompactMoeCache::stamp_compact_mme_footprint_fast(op, qk_fps[ti]);
        };

        auto emit_softmax = [&](uint32_t t) {
            const uint32_t b     = t & 1u;
            const uint32_t bk    = tiles[t].bk;
            const uint32_t ti    = mme_attn_bk_tier_idx(bk);
            const uint64_t sbase = tile_sbase(t);
            ::ge::ChainOpSpec& op = next_tpc();
            op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
            op.signal_sob_slot        = kSobTpcSoftmax;
            op.wait_sob_mask          = kWaitQk;
            op.tpc.kernel_text_hbm_va = softmax_va;
            op.tpc.code_hash          = softmax_hash;
            op.tpc.small_vlm          = softmax_sv;
            op.tpc.grid_size[0]       = m_tile;
            op.tpc.box_size[0]        = row_box;
            op.tpc.tensors.resize(4u);
            op.tpc.tensors[0] = s_t[b][ti];
            op.tpc.tensors[1] = patch_tpc_va(mask_tmpl, sbase + 8192ULL);
            op.tpc.tensors[2] = p_t[b][ti];
            op.tpc.tensors[3] = ml_t[b];
            op.tpc.srfs.resize(9u);
            op.tpc.srfs[0] = bk; op.tpc.srfs[1] = 0u; op.tpc.srfs[2] = 0u;
            op.tpc.srfs[3] = bq; op.tpc.srfs[4] = bk; op.tpc.srfs[5] = 0u;
            op.tpc.srfs[6] = kMmeAttnHq; op.tpc.srfs[7] = 0u; op.tpc.srfs[8] = lp.scale_log2e_bits;
        };

        auto emit_pv = [&](uint32_t t) {
            const uint32_t b  = t & 1u;
            const uint32_t ti = mme_attn_bk_tier_idx(tiles[t].bk);
            ::ge::ChainOpSpec& op = next_mme();
            op.signal_sob_slot = kSobMmePv;
            op.wait_sob_mask   = kWaitSoftmax;
            op.mme_tmpl        = &pv_tmpls[ti];
            op.mme_addr_a      = p_vas[b];
            op.mme_addr_b      = k_vas[b];
            op.mme_addr_c      = o_vas[b];
            CompactMoeCache::stamp_compact_mme_footprint_fast(op, pv_fps[ti]);
        };

        auto emit_merge = [&](uint32_t t) {
            const uint32_t b       = t & 1u;
            const uint32_t kind    = tiles[t].kind;
            const uint32_t q_start = tiles[t].qc * bq;
            const bool rst         = (kind == 0u || kind == 1u);
            const bool fin         = (kind == 0u || kind == 3u);
            const uint32_t mf      = (rst ? kPfFlagResetAcc : 0u) | (fin ? (kPfFlagFinalize | kPfFlagSink) : 0u);
            ::ge::ChainOpSpec& op = next_tpc();
            op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
            op.signal_sob_slot        = kSobTpcMerge;
            op.wait_sob_mask          = kWaitPv;
            op.tpc.kernel_text_hbm_va = merge_va;
            op.tpc.code_hash          = merge_hash;
            op.tpc.small_vlm          = merge_sv;
            op.tpc.grid_size[0]       = m_tile;
            op.tpc.box_size[0]        = row_box;
            op.tpc.tensors.resize(8u);
            op.tpc.tensors[0] = o_t[b];
            op.tpc.tensors[1] = ml_t[b];
            op.tpc.tensors[2] = oacc_t;
            op.tpc.tensors[3] = mla_t;
            op.tpc.tensors[4] = fin ? lp.out_t : dum;
            op.tpc.tensors[5] = dum;
            op.tpc.tensors[6] = fin ? lp.attn_sink_t : dum;
            op.tpc.tensors[7] = dum;
            op.tpc.srfs.resize(13u);
            op.tpc.srfs[0] = 3u; op.tpc.srfs[1] = mf; op.tpc.srfs[2] = 0u; op.tpc.srfs[3] = 0u;
            op.tpc.srfs[4] = kMmeAttnHq; op.tpc.srfs[5] = q_start; op.tpc.srfs[6] = 0u;
            op.tpc.srfs[7] = lp.rows; op.tpc.srfs[8] = 0u; op.tpc.srfs[9] = 0u;
            op.tpc.srfs[10] = 0u; op.tpc.srfs[11] = 0u; op.tpc.srfs[12] = 0u;
        };

        // Prologue: gather tile 0 -> QK^T(0).
        emit_gather(0u);
        emit_qk(0u);

        // Steady-state ping-pong (tiles 0 .. n_tiles - 1).
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            emit_softmax(t);
            emit_pv(t);
            if (t + 1u < n_tiles) {
                emit_gather(t + 1u);
                emit_qk(t + 1u);
            }
            emit_merge(t);
        }
    }

    // Single-tile fused FP8 E4M3 MME attention chain (6 ops for Stage 1 / legacy FP8_PV,
    // 7 ops for Stage 2 col-scaled FP8_PV: quant_q + gather_f8 + [quant_v_colscale] +
    // FP8 QK^T->FP32 + softmax_f8 + PV->FP32 + flash_sink_merge).
    void build_tile_ops_fp8(const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp, uint32_t q_chunk,
                            uint32_t tile_kind, uint32_t bk, bool fp8_pv,
                            std::vector<::ge::ChainOpSpec>& ops, uint32_t eff_bq = 0u) const {
        const uint32_t bq         = (eff_bq != 0u) ? eff_bq : pi.bq;
        const uint32_t m_tile     = bq * kMmeAttnHq;
        const uint32_t q_start    = q_chunk * bq;
        const uint64_t q_chunk_va = lp.q_va + uint64_t(q_start) * kMmeAttnHq * kMmeAttnDim * 2ULL;
        const bool     rst        = (tile_kind == 0u || tile_kind == 1u);
        const bool     fin        = (tile_kind == 0u || tile_kind == 3u);
        const MmeAttnFp8SramPlan& sp = (bq > 64u) ? (fp8_pv ? sram128_fp8_pv : sram128_fp8_qk)
                                                  : (fp8_pv ? sram64_fp8_pv : sram64_fp8_qk);
        const bool     col_scaled = fp8_pv && sp.col_scaled;
        const uint32_t mf         = (rst ? kPfFlagResetAcc : 0u) |
                                    (fin ? (kPfFlagFinalize | kPfFlagSink) : 0u) |
                                    (col_scaled ? kPfFlagColScale : 0u);
        const uint32_t sm_flags   = fp8_pv
                                        ? (kDsaSmFlagFp8Qk | kDsaSmFlagFp8Pv | (col_scaled ? kDsaSmFlagFp8PvCols : 0u))
                                        : kDsaSmFlagFp8Qk;
        const uint32_t tpcs       = banz::kG2DefaultTpcCores;
        const uint32_t row_box    = (m_tile + tpcs - 1u) / tpcs;
        const uint32_t ti         = mme_attn_bk_tier_idx(bk);
        const auto     dum        = ::ge::make_tpc_tensor_2d(dummy_va, ::ge::kTpcDtFp32, 1u, 1u);
        const auto     oacc_t     = ::ge::make_tpc_tensor_2d(sp.oacc_va, ::ge::kTpcDtFp32, kMmeAttnDim, m_tile);
        const auto     mla_t      = ::ge::make_tpc_tensor_2d(sp.mlacc_va, ::ge::kTpcDtFp32, 2u, m_tile);
        const uint32_t scr_bank   = (lp.layer_idx >= 0 && lp.layer_idx < 128)
                                        ? (uint32_t(pi.owner_rank[size_t(lp.layer_idx)]) & 1u)
                                        : 0u;
        const uint32_t slot_idx   = scr_slot(q_chunk, tile_kind, lp.rows, bq);
        const uint64_t slot_bytes = slot_bytes_for_bq(bq);
        const uint64_t sbase      = hbm_scr[scr_bank].dev_va + uint64_t(slot_idx) * slot_bytes;
        const size_t   n_ops      = col_scaled ? 7u : 6u;

        resize_ops_pooled(ops, n_ops);
        for (size_t k = 0u; k < n_ops; ++k) reset_chain_op_inplace(ops[k]);
        size_t oi = 0u;

        // 0. Quantize Q_chunk [512, m_tile] BF16 -> FP8_143 + q_scale[m_tile].
        {
            auto& op = ops[oi++];
            op.engine_group = ::ge::kScalGroupTpc;
            op.wait_before  = ::ge::ChainBarrierMode::kNone;
            op.tpc = make_bf16_to_f8_quant_params(bf16_to_f8_va, bf16_to_f8_hash, bf16_to_f8_sv,
                                                  q_chunk_va, sp.qf8_va[0], sp.qsc_va[0], dummy_va,
                                                  kMmeAttnDim, m_tile);
        }

        // 1. Fused gather K_tile -> FP8_143 K_f8 + k_scale (+ BF16 K_tile in k_va[0] if !fp8_pv,
        //    or in dead s_va[0] if col_scaled so Mode-4 quantizes V_f8 with 0 extra SRAM).
        {
            auto& op = ops[oi++];
            const uint64_t k_bf_va = col_scaled ? sp.s_va[0] : sp.k_va[0];
            const bool     wr_bf   = !fp8_pv || col_scaled;
            op.engine_group           = ::ge::kScalGroupTpc;
            op.wait_before            = ::ge::ChainBarrierMode::kNone;
            op.tpc.kernel_text_hbm_va = gather_va;
            op.tpc.code_hash          = gather_hash;
            op.tpc.small_vlm          = gather_sv;
            op.tpc.grid_size[0]       = bk;
            op.tpc.grid_size[1]       = 1u;
            op.tpc.box_size[0]        = (bk + tpcs - 1u) / tpcs;
            op.tpc.box_size[1]        = 1u;
            op.tpc.tensors.assign({
                lp.k_cache_t,
                lp.win_cache_t,
                ::ge::make_tpc_tensor_2d(sbase, ::ge::kTpcDtInt32, bk, 1u),
                ::ge::make_tpc_tensor_2d(sbase + 4096ULL, ::ge::kTpcDtInt32, bk, 1u),
                wr_bf ? ::ge::make_tpc_tensor_2d(k_bf_va, ::ge::kTpcDtBf16, kMmeAttnDim, bk) : dum,
                ::ge::make_tpc_tensor_2d(sp.kf8_va[0], ::ge::kTpcDtFp8_143, kMmeAttnDim, bk),
                ::ge::make_tpc_tensor_2d(sp.ksc_va[0], ::ge::kTpcDtFp32, bk, 1u),
            });
            op.tpc.srfs.assign({bk, wr_bf ? 1u : 2u});
        }

        // 1b. Col-scaled FP8_PV: quantize SRAM K_bf16 (at dead s_va[0]) -> V_f8 + v_gscale[64, 2].
        if (col_scaled) {
            auto& op = ops[oi++];
            op.engine_group           = ::ge::kScalGroupTpc;
            op.wait_before            = ::ge::ChainBarrierMode::kWaitTpc;
            op.tpc.kernel_text_hbm_va = merge_va;
            op.tpc.code_hash          = merge_hash;
            op.tpc.small_vlm          = merge_sv;
            op.tpc.grid_size[0]       = 2u;
            op.tpc.grid_size[1]       = 1u;
            op.tpc.box_size[0]        = 1u;
            op.tpc.box_size[1]        = 1u;
            op.tpc.tensors.assign({
                ::ge::make_tpc_tensor_2d(sp.s_va[0], ::ge::kTpcDtBf16, kMmeAttnDim, bk),
                ::ge::make_tpc_tensor_2d(sp.vf8_va[0], ::ge::kTpcDtFp8_143, kMmeAttnDim, bk),
                ::ge::make_tpc_tensor_2d(sp.vgsc_va[0], ::ge::kTpcDtFp32, 64u, 2u),
                dum, dum, dum, dum, dum,
            });
            op.tpc.srfs.assign({4u, 0u, 0u, bk, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
        }

        // 2. FP8 E4M3 MME QK^T -> FP32 S_tile [bk, m_tile].
        {
            auto& op = ops[oi++];
            op.engine_group = ::ge::kScalGroupMme;
            op.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
            op.mme_tmpl     = &pi.qk_f8_tmpl_for(bq, bk);
            op.mme_addr_a   = sp.qf8_va[0];
            op.mme_addr_b   = sp.kf8_va[0];
            op.mme_addr_c   = sp.s_va[0];
            CompactMoeCache::stamp_compact_mme_footprint_fast(op, pi.qk_f8_fp_for(bq, ti));
        }

        // 3. Fused bitmask sparse softmax: rescales S_tile by q_scale*k_scale in FP32, outputs
        //    P_f8 (FP8_143) + ml_tile (with p_scale in slot 2) if fp8_pv, or BF16 P_tile otherwise.
        {
            auto& op = ops[oi++];
            op.engine_group           = ::ge::kScalGroupTpc;
            op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
            op.tpc.kernel_text_hbm_va = softmax_va;
            op.tpc.code_hash          = softmax_hash;
            op.tpc.small_vlm          = softmax_sv;
            op.tpc.grid_size[0]       = m_tile;
            op.tpc.grid_size[1]       = 1u;
            op.tpc.box_size[0]        = row_box;
            op.tpc.box_size[1]        = 1u;
            op.tpc.tensors.assign({
                ::ge::make_tpc_tensor_2d(sp.s_va[0], ::ge::kTpcDtFp32, bk, m_tile),
                ::ge::make_tpc_tensor_2d(sbase + 8192ULL, ::ge::kTpcDtUint32, kMmeAttnMaskW, bq),
                ::ge::make_tpc_tensor_2d(sp.p_va[0], fp8_pv ? ::ge::kTpcDtFp8_143 : ::ge::kTpcDtBf16, bk, m_tile),
                ::ge::make_tpc_tensor_2d(sp.ml_va[0], ::ge::kTpcDtFp32, 4u, m_tile),
                ::ge::make_tpc_tensor_2d(sp.qsc_va[0], ::ge::kTpcDtFp32, m_tile, 1u),
                ::ge::make_tpc_tensor_2d(sp.ksc_va[0], ::ge::kTpcDtFp32, bk, 1u),
            });
            op.tpc.srfs.assign({bk, 0u, 0u, bq, bk, 0u, kMmeAttnHq, sm_flags, lp.scale_log2e_bits});
        }

        // 4. MME PV -> FP32 O_tile [512, m_tile] (FP8_143 if fp8_pv, else BF16).
        {
            auto& op = ops[oi++];
            op.engine_group = ::ge::kScalGroupMme;
            op.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
            if (fp8_pv) {
                op.mme_tmpl   = &pi.pv_f8_tmpl_for(bq, bk);
                op.mme_addr_a = sp.p_va[0];
                op.mme_addr_b = col_scaled ? sp.vf8_va[0] : sp.kf8_va[0];
                op.mme_addr_c = sp.o_va[0];
                CompactMoeCache::stamp_compact_mme_footprint_fast(op, pi.pv_f8_fp_for(bq, ti));
            } else {
                op.mme_tmpl   = &pi.pv_tmpl_for(bq, bk);
                op.mme_addr_a = sp.p_va[0];
                op.mme_addr_b = sp.k_va[0];
                op.mme_addr_c = sp.o_va[0];
                CompactMoeCache::stamp_compact_mme_footprint_fast(op, pi.pv_fp_for(bq, ti));
            }
        }

        // 5. Mode 3 online merge / finalize with PF_FLAG_SINK (+ PF_FLAG_COL_SCALE when col_scaled).
        {
            auto& op = ops[oi++];
            op.engine_group           = ::ge::kScalGroupTpc;
            op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
            op.tpc.kernel_text_hbm_va = merge_va;
            op.tpc.code_hash          = merge_hash;
            op.tpc.small_vlm          = merge_sv;
            op.tpc.grid_size[0]       = m_tile;
            op.tpc.grid_size[1]       = 1u;
            op.tpc.box_size[0]        = row_box;
            op.tpc.box_size[1]        = 1u;
            op.tpc.tensors.assign({
                ::ge::make_tpc_tensor_2d(sp.o_va[0], ::ge::kTpcDtFp32, kMmeAttnDim, m_tile),
                ::ge::make_tpc_tensor_2d(sp.ml_va[0], ::ge::kTpcDtFp32, 4u, m_tile),
                oacc_t,
                mla_t,
                fin ? lp.out_t : dum,
                dum,
                fin ? lp.attn_sink_t : dum,
                col_scaled ? ::ge::make_tpc_tensor_2d(sp.vgsc_va[0], ::ge::kTpcDtFp32, 64u, 2u) : dum,
            });
            op.tpc.srfs.assign({3u, mf, 0u, 0u, kMmeAttnHq, q_start, 0u, lp.rows, 0u, 0u, 0u, 0u, 0u});
        }
    }

    // Build a multi-tile (single or multi-q_chunk) fused FP8 E4M3 chain with 3-bank KS QK-ahead
    // explicit-SOB pipeline (or 2-bank explicit-SOB fallback) and dual-bank O[0..1] for BOTH bq<=64 and bq=128.
    void build_pingpong_ops_fp8(const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp,
                                const TileMeta* tiles, uint32_t n_tiles, bool fp8_pv,
                                std::vector<::ge::ChainOpSpec>& ops, uint32_t eff_bq = 0u) const {
        if (n_tiles == 0u) {
            ops.clear();
            return;
        }
        const uint32_t bq = (eff_bq != 0u) ? eff_bq : pi.bq;
        if (n_tiles == 1u) {
            build_tile_ops_fp8(pi, lp, tiles[0].qc, tiles[0].kind, tiles[0].bk, fp8_pv, ops, bq);
            return;
        }
        const MmeAttnFp8SramPlan& sp = (bq > 64u) ? (fp8_pv ? sram128_fp8_pv : sram128_fp8_qk)
                                                  : (fp8_pv ? sram64_fp8_pv : sram64_fp8_qk);
        const bool     col_scaled = fp8_pv && sp.col_scaled;
        const uint32_t m_tile     = bq * kMmeAttnHq;
        const uint32_t tpcs       = banz::kG2DefaultTpcCores;
        const uint32_t row_box    = (m_tile + tpcs - 1u) / tpcs;
        const uint32_t sm_flags   = fp8_pv
                                        ? (kDsaSmFlagFp8Qk | kDsaSmFlagFp8Pv | (col_scaled ? kDsaSmFlagFp8PvCols : 0u))
                                        : kDsaSmFlagFp8Qk;
        const uint64_t slot_bytes = slot_bytes_for_bq(bq);
        const auto     dum        = ::ge::make_tpc_tensor_2d(dummy_va, ::ge::kTpcDtFp32, 1u, 1u);
        const auto     oacc_t     = ::ge::make_tpc_tensor_2d(sp.oacc_va, ::ge::kTpcDtFp32, kMmeAttnDim, m_tile);
        const auto     mla_t      = ::ge::make_tpc_tensor_2d(sp.mlacc_va, ::ge::kTpcDtFp32, 2u, m_tile);
        const uint32_t scr_bank   = (lp.layer_idx >= 0 && lp.layer_idx < 128)
                                        ? (uint32_t(pi.owner_rank[size_t(lp.layer_idx)]) & 1u)
                                        : 0u;
        const bool     use_ks3    = (sp.ks_banks == 3u) && mme_attn_ks3_on() &&
                                    ((bq <= 64u) || mme_attn_deep_ks_on());
        const uint32_t q_mod      = use_ks3 ? sp.q_banks : 2u;

        std::vector<uint8_t> q_bank(n_tiles, 0u);
        std::vector<uint8_t> need_q_quant(n_tiles, 0u);
        std::vector<int32_t> q_wait_prev_t(n_tiles, -1);
        int32_t              cur_last_t_qb[3] = {-1, -1, -1};
        q_bank[0]       = 0u;
        need_q_quant[0] = 1u;
        cur_last_t_qb[0] = 0;
        uint32_t n_q_quants = 1u;
        for (uint32_t t = 1u; t < n_tiles; ++t) {
            if (tiles[t].qc == tiles[t - 1u].qc) {
                q_bank[t]       = q_bank[t - 1u];
                need_q_quant[t] = 0u;
            } else {
                q_bank[t]        = static_cast<uint8_t>((uint32_t(q_bank[t - 1u]) + 1u) % q_mod);
                need_q_quant[t]  = 1u;
                q_wait_prev_t[t] = cur_last_t_qb[q_bank[t]];
                ++n_q_quants;
            }
            cur_last_t_qb[q_bank[t]] = static_cast<int32_t>(t);
        }

        const size_t ops_per_tile = col_scaled ? 6u : 5u;
        const size_t total_ops    = size_t(n_tiles) * ops_per_tile + size_t(n_q_quants);
        resize_ops_pooled(ops, total_ops);
        size_t op_cur = 0u;

        auto next_op = [&]() noexcept -> ::ge::ChainOpSpec& {
            ::ge::ChainOpSpec& op = ops[op_cur++];
            reset_chain_op_inplace(op);
            return op;
        };
        auto tile_sbase = [&](uint32_t t) noexcept -> uint64_t {
            const uint32_t slot_idx = scr_slot(tiles[t].qc, tiles[t].kind, lp.rows, bq);
            return hbm_scr[scr_bank].dev_va + uint64_t(slot_idx) * slot_bytes;
        };

        if (use_ks3) {
            static constexpr uint8_t kSobTpcG[3]  = {0u, 1u, 2u};
            static constexpr uint8_t kSobTpcSM[2] = {3u, 4u};
            static constexpr uint8_t kSobTpcM[2]  = {5u, 6u};
            static constexpr uint8_t kSobTpcQ[3]  = {7u, 8u, 9u};
            static constexpr uint8_t kSobTpcV[3]  = {10u, 11u, 12u};
            static constexpr uint8_t kSobMmeQK[3] = {0u, 1u, 2u};
            static constexpr uint8_t kSobMmePV[2] = {3u, 4u};

            auto emit_quant_q3 = [&](uint32_t t) {
                const uint32_t qb         = q_bank[t];
                const int32_t  prev_t     = q_wait_prev_t[t];
                const uint32_t q_start    = tiles[t].qc * bq;
                const uint64_t q_chunk_va = lp.q_va + uint64_t(q_start) * kMmeAttnHq * kMmeAttnDim * 2ULL;
                ::ge::ChainOpSpec& op = next_op();
                op.engine_group    = ::ge::kScalGroupTpc;
                op.wait_before     = (prev_t >= 0) ? ::ge::ChainBarrierMode::kWaitTpc : ::ge::ChainBarrierMode::kNone;
                op.flags           = ::ge::kChainOpExplicitSobSlots;
                op.signal_sob_slot = kSobTpcQ[qb];
                op.wait_sob_mask   = (prev_t >= 0) ? (1u << kSobTpcSM[static_cast<uint32_t>(prev_t) & 1u]) : 0u;
                op.tpc = make_bf16_to_f8_quant_params(bf16_to_f8_va, bf16_to_f8_hash, bf16_to_f8_sv,
                                                      q_chunk_va, sp.qf8_va[qb], sp.qsc_va[qb], dummy_va,
                                                      kMmeAttnDim, m_tile);
            };

            auto emit_gather3 = [&](uint32_t t) {
                const uint32_t ks      = t % 3u;
                const uint32_t bk      = tiles[t].bk;
                const uint64_t sbase   = tile_sbase(t);
                const uint64_t k_bf_va = col_scaled ? sp.s_va[ks] : sp.k_va[ks];
                const bool     wr_bf   = !fp8_pv || col_scaled;
                ::ge::ChainOpSpec& op = next_op();
                op.engine_group           = ::ge::kScalGroupTpc;
                op.wait_before            = (t >= 3u) ? ::ge::ChainBarrierMode::kWaitTpc : ::ge::ChainBarrierMode::kNone;
                op.flags                  = ::ge::kChainOpExplicitSobSlots;
                op.signal_sob_slot        = kSobTpcG[ks];
                op.wait_sob_mask          = (t >= 3u) ? (1u << kSobTpcM[(t - 3u) & 1u]) : 0u;
                op.tpc.kernel_text_hbm_va = gather_va;
                op.tpc.code_hash          = gather_hash;
                op.tpc.small_vlm          = gather_sv;
                op.tpc.grid_size[0]       = bk;
                op.tpc.grid_size[1]       = 1u;
                op.tpc.box_size[0]        = (bk + tpcs - 1u) / tpcs;
                op.tpc.box_size[1]        = 1u;
                op.tpc.tensors.resize(7u);
                op.tpc.tensors[0] = lp.k_cache_t;
                op.tpc.tensors[1] = lp.win_cache_t;
                op.tpc.tensors[2] = ::ge::make_tpc_tensor_2d(sbase, ::ge::kTpcDtInt32, bk, 1u);
                op.tpc.tensors[3] = ::ge::make_tpc_tensor_2d(sbase + 4096ULL, ::ge::kTpcDtInt32, bk, 1u);
                op.tpc.tensors[4] = wr_bf ? ::ge::make_tpc_tensor_2d(k_bf_va, ::ge::kTpcDtBf16, kMmeAttnDim, bk) : dum;
                op.tpc.tensors[5] = ::ge::make_tpc_tensor_2d(sp.kf8_va[ks], ::ge::kTpcDtFp8_143, kMmeAttnDim, bk);
                op.tpc.tensors[6] = ::ge::make_tpc_tensor_2d(sp.ksc_va[ks], ::ge::kTpcDtFp32, bk, 1u);
                op.tpc.srfs.resize(2u);
                op.tpc.srfs[0] = bk;
                op.tpc.srfs[1] = wr_bf ? 1u : 2u;
            };

            auto emit_quant_v3 = [&](uint32_t t) {
                const uint32_t ks = t % 3u;
                const uint32_t bk = tiles[t].bk;
                ::ge::ChainOpSpec& op = next_op();
                op.engine_group           = ::ge::kScalGroupTpc;
                op.wait_before            = ::ge::ChainBarrierMode::kWaitTpc;
                op.flags                  = ::ge::kChainOpExplicitSobSlots;
                op.signal_sob_slot        = kSobTpcV[ks];
                op.wait_sob_mask          = 1u << kSobTpcG[ks];
                op.tpc.kernel_text_hbm_va = merge_va;
                op.tpc.code_hash          = merge_hash;
                op.tpc.small_vlm          = merge_sv;
                op.tpc.grid_size[0]       = 2u;
                op.tpc.grid_size[1]       = 1u;
                op.tpc.box_size[0]        = 1u;
                op.tpc.box_size[1]        = 1u;
                op.tpc.tensors.resize(8u);
                op.tpc.tensors[0] = ::ge::make_tpc_tensor_2d(sp.s_va[ks], ::ge::kTpcDtBf16, kMmeAttnDim, bk);
                op.tpc.tensors[1] = ::ge::make_tpc_tensor_2d(sp.vf8_va[ks], ::ge::kTpcDtFp8_143, kMmeAttnDim, bk);
                op.tpc.tensors[2] = ::ge::make_tpc_tensor_2d(sp.vgsc_va[ks], ::ge::kTpcDtFp32, 64u, 2u);
                op.tpc.tensors[3] = dum;
                op.tpc.tensors[4] = dum;
                op.tpc.tensors[5] = dum;
                op.tpc.tensors[6] = dum;
                op.tpc.tensors[7] = dum;
                op.tpc.srfs.resize(13u);
                op.tpc.srfs[0] = 4u; op.tpc.srfs[1] = 0u; op.tpc.srfs[2] = 0u; op.tpc.srfs[3] = bk;
                op.tpc.srfs[4] = 0u; op.tpc.srfs[5] = 0u; op.tpc.srfs[6] = 0u; op.tpc.srfs[7] = 0u;
                op.tpc.srfs[8] = 0u; op.tpc.srfs[9] = 0u; op.tpc.srfs[10] = 0u; op.tpc.srfs[11] = 0u;
                op.tpc.srfs[12] = 0u;
            };

            auto emit_qk3 = [&](uint32_t t) {
                const uint32_t ks = t % 3u;
                const uint32_t qb = q_bank[t];
                const uint32_t bk = tiles[t].bk;
                const uint32_t ti = mme_attn_bk_tier_idx(bk);
                ::ge::ChainOpSpec& op = next_op();
                op.engine_group    = ::ge::kScalGroupMme;
                op.wait_before     = ::ge::ChainBarrierMode::kWaitTpc;
                op.flags           = ::ge::kChainOpExplicitSobSlots;
                op.signal_sob_slot = kSobMmeQK[ks];
                op.wait_sob_mask   = (1u << (col_scaled ? kSobTpcV[ks] : kSobTpcG[ks])) |
                                     (need_q_quant[t] ? (1u << kSobTpcQ[qb]) : 0u);
                op.mme_tmpl        = &pi.qk_f8_tmpl_for(bq, bk);
                op.mme_addr_a      = sp.qf8_va[qb];
                op.mme_addr_b      = sp.kf8_va[ks];
                op.mme_addr_c      = sp.s_va[ks];
                CompactMoeCache::stamp_compact_mme_footprint_fast(op, pi.qk_f8_fp_for(bq, ti));
            };

            auto emit_softmax3 = [&](uint32_t t) {
                const uint32_t ks    = t % 3u;
                const uint32_t po    = t & 1u;
                const uint32_t qb    = q_bank[t];
                const uint32_t bk    = tiles[t].bk;
                const uint64_t sbase = tile_sbase(t);
                ::ge::ChainOpSpec& op = next_op();
                op.engine_group           = ::ge::kScalGroupTpc;
                op.wait_before            = (t >= 2u) ? ::ge::ChainBarrierMode::kWaitAll : ::ge::ChainBarrierMode::kWaitMme;
                op.flags                  = ::ge::kChainOpExplicitSobSlots;
                op.signal_sob_slot        = kSobTpcSM[po];
                op.wait_sob_mask          = (1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmeQK[ks])) |
                                            ((t >= 2u) ? (1u << kSobTpcM[po]) : 0u);
                op.tpc.kernel_text_hbm_va = softmax_va;
                op.tpc.code_hash          = softmax_hash;
                op.tpc.small_vlm          = softmax_sv;
                op.tpc.grid_size[0]       = m_tile;
                op.tpc.grid_size[1]       = 1u;
                op.tpc.box_size[0]        = row_box;
                op.tpc.box_size[1]        = 1u;
                op.tpc.tensors.resize(6u);
                op.tpc.tensors[0] = ::ge::make_tpc_tensor_2d(sp.s_va[ks], ::ge::kTpcDtFp32, bk, m_tile);
                op.tpc.tensors[1] = ::ge::make_tpc_tensor_2d(sbase + 8192ULL, ::ge::kTpcDtUint32, kMmeAttnMaskW, bq);
                op.tpc.tensors[2] = ::ge::make_tpc_tensor_2d(sp.p_va[po], fp8_pv ? ::ge::kTpcDtFp8_143 : ::ge::kTpcDtBf16, bk, m_tile);
                op.tpc.tensors[3] = ::ge::make_tpc_tensor_2d(sp.ml_va[po], ::ge::kTpcDtFp32, 4u, m_tile);
                op.tpc.tensors[4] = ::ge::make_tpc_tensor_2d(sp.qsc_va[qb], ::ge::kTpcDtFp32, m_tile, 1u);
                op.tpc.tensors[5] = ::ge::make_tpc_tensor_2d(sp.ksc_va[ks], ::ge::kTpcDtFp32, bk, 1u);
                op.tpc.srfs.resize(9u);
                op.tpc.srfs[0] = bk; op.tpc.srfs[1] = 0u; op.tpc.srfs[2] = 0u;
                op.tpc.srfs[3] = bq; op.tpc.srfs[4] = bk; op.tpc.srfs[5] = 0u;
                op.tpc.srfs[6] = kMmeAttnHq; op.tpc.srfs[7] = sm_flags; op.tpc.srfs[8] = lp.scale_log2e_bits;
            };

            auto emit_pv3 = [&](uint32_t t) {
                const uint32_t ks = t % 3u;
                const uint32_t po = t & 1u;
                const uint32_t bk = tiles[t].bk;
                const uint32_t ti = mme_attn_bk_tier_idx(bk);
                ::ge::ChainOpSpec& op = next_op();
                op.engine_group    = ::ge::kScalGroupMme;
                op.wait_before     = ::ge::ChainBarrierMode::kWaitTpc;
                op.flags           = ::ge::kChainOpExplicitSobSlots;
                op.signal_sob_slot = kSobMmePV[po];
                op.wait_sob_mask   = (1u << kSobTpcSM[po]) | ((t >= 2u) ? (1u << kSobTpcM[po]) : 0u);
                if (fp8_pv) {
                    op.mme_tmpl   = &pi.pv_f8_tmpl_for(bq, bk);
                    op.mme_addr_a = sp.p_va[po];
                    op.mme_addr_b = col_scaled ? sp.vf8_va[ks] : sp.kf8_va[ks];
                    op.mme_addr_c = sp.o_va[po];
                    CompactMoeCache::stamp_compact_mme_footprint_fast(op, pi.pv_f8_fp_for(bq, ti));
                } else {
                    op.mme_tmpl   = &pi.pv_tmpl_for(bq, bk);
                    op.mme_addr_a = sp.p_va[po];
                    op.mme_addr_b = sp.k_va[ks];
                    op.mme_addr_c = sp.o_va[po];
                    CompactMoeCache::stamp_compact_mme_footprint_fast(op, pi.pv_fp_for(bq, ti));
                }
            };

            auto emit_merge3 = [&](uint32_t t) {
                const uint32_t ks      = t % 3u;
                const uint32_t po      = t & 1u;
                const uint32_t kind    = tiles[t].kind;
                const uint32_t q_start = tiles[t].qc * bq;
                const bool rst         = (kind == 0u || kind == 1u);
                const bool fin         = (kind == 0u || kind == 3u);
                const uint32_t mf      = (rst ? kPfFlagResetAcc : 0u) |
                                         (fin ? (kPfFlagFinalize | kPfFlagSink) : 0u) |
                                         (col_scaled ? kPfFlagColScale : 0u);
                ::ge::ChainOpSpec& op = next_op();
                op.engine_group           = ::ge::kScalGroupTpc;
                op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
                op.flags                  = ::ge::kChainOpExplicitSobSlots;
                op.signal_sob_slot        = kSobTpcM[po];
                op.wait_sob_mask          = 1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmePV[po]);
                op.tpc.kernel_text_hbm_va = merge_va;
                op.tpc.code_hash          = merge_hash;
                op.tpc.small_vlm          = merge_sv;
                op.tpc.grid_size[0]       = m_tile;
                op.tpc.grid_size[1]       = 1u;
                op.tpc.box_size[0]        = row_box;
                op.tpc.box_size[1]        = 1u;
                op.tpc.tensors.resize(8u);
                op.tpc.tensors[0] = ::ge::make_tpc_tensor_2d(sp.o_va[po], ::ge::kTpcDtFp32, kMmeAttnDim, m_tile);
                op.tpc.tensors[1] = ::ge::make_tpc_tensor_2d(sp.ml_va[po], ::ge::kTpcDtFp32, 4u, m_tile);
                op.tpc.tensors[2] = oacc_t;
                op.tpc.tensors[3] = mla_t;
                op.tpc.tensors[4] = fin ? lp.out_t : dum;
                op.tpc.tensors[5] = dum;
                op.tpc.tensors[6] = fin ? lp.attn_sink_t : dum;
                op.tpc.tensors[7] = col_scaled
                                        ? ::ge::make_tpc_tensor_2d(sp.vgsc_va[ks], ::ge::kTpcDtFp32, 64u, 2u)
                                        : dum;
                op.tpc.srfs.resize(13u);
                op.tpc.srfs[0] = 3u; op.tpc.srfs[1] = mf; op.tpc.srfs[2] = 0u; op.tpc.srfs[3] = 0u;
                op.tpc.srfs[4] = kMmeAttnHq; op.tpc.srfs[5] = q_start; op.tpc.srfs[6] = 0u;
                op.tpc.srfs[7] = lp.rows; op.tpc.srfs[8] = 0u; op.tpc.srfs[9] = 0u;
                op.tpc.srfs[10] = 0u; op.tpc.srfs[11] = 0u; op.tpc.srfs[12] = 0u;
            };

            // Prologue: [Q(0)]->G(0)->[V(0)]->QK(0) || [Q(1)]->G(1)->[V(1)]->QK(1).
            if (need_q_quant[0] != 0u) emit_quant_q3(0u);
            emit_gather3(0u);
            if (col_scaled) emit_quant_v3(0u);
            emit_qk3(0u);
            if (need_q_quant[1] != 0u) emit_quant_q3(1u);
            emit_gather3(1u);
            if (col_scaled) emit_quant_v3(1u);
            emit_qk3(1u);

            for (uint32_t t = 0u; t < n_tiles; ++t) {
                emit_softmax3(t);
                emit_pv3(t);
                if (t >= 1u) {
                    emit_merge3(t - 1u);
                }
                if (t + 2u < n_tiles) {
                    if (need_q_quant[t + 2u] != 0u) emit_quant_q3(t + 2u);
                    emit_gather3(t + 2u);
                    if (col_scaled) emit_quant_v3(t + 2u);
                    emit_qk3(t + 2u);
                }
            }
            emit_merge3(n_tiles - 1u);
            return;
        }

        // 2-bank explicit-SOB ping-pong with per-bank SOB slots and dual-bank O[0..1]
        // (used by bq=128 Stage 1 FP8_QK+BF16_PV at 41.10 MiB and constrained-SRAM Stage 2 fallback at 36.10 MiB).
        static constexpr uint8_t kSobTpcG[2]  = {0u, 1u};
        static constexpr uint8_t kSobTpcV[2]  = {2u, 3u};
        static constexpr uint8_t kSobTpcSM[2] = {4u, 5u};
        static constexpr uint8_t kSobTpcM[2]  = {6u, 7u};
        static constexpr uint8_t kSobTpcQ[2]  = {8u, 9u};
        static constexpr uint8_t kSobMmeQK[2] = {0u, 1u};
        static constexpr uint8_t kSobMmePV[2] = {2u, 3u};

        auto emit_quant_q = [&](uint32_t t) {
            const uint32_t qb         = q_bank[t];
            const int32_t  prev_t     = q_wait_prev_t[t];
            const uint32_t q_start    = tiles[t].qc * bq;
            const uint64_t q_chunk_va = lp.q_va + uint64_t(q_start) * kMmeAttnHq * kMmeAttnDim * 2ULL;
            ::ge::ChainOpSpec& op = next_op();
            op.engine_group    = ::ge::kScalGroupTpc;
            op.wait_before     = (prev_t >= 0) ? ::ge::ChainBarrierMode::kWaitTpc : ::ge::ChainBarrierMode::kNone;
            op.flags           = ::ge::kChainOpExplicitSobSlots;
            op.signal_sob_slot = kSobTpcQ[qb];
            op.wait_sob_mask   = (prev_t >= 0) ? (1u << kSobTpcSM[static_cast<uint32_t>(prev_t) & 1u]) : 0u;
            op.tpc = make_bf16_to_f8_quant_params(bf16_to_f8_va, bf16_to_f8_hash, bf16_to_f8_sv,
                                                  q_chunk_va, sp.qf8_va[qb], sp.qsc_va[qb], dummy_va,
                                                  kMmeAttnDim, m_tile);
        };

        auto emit_gather = [&](uint32_t t) {
            const uint32_t b       = t & 1u;
            const uint32_t bk      = tiles[t].bk;
            const uint64_t sbase   = tile_sbase(t);
            const uint64_t k_bf_va = col_scaled ? sp.s_va[b] : sp.k_va[b];
            const bool     wr_bf   = !fp8_pv || col_scaled;
            ::ge::ChainOpSpec& op = next_op();
            op.engine_group           = ::ge::kScalGroupTpc;
            op.wait_before            = (t >= 2u) ? ::ge::ChainBarrierMode::kWaitTpc : ::ge::ChainBarrierMode::kNone;
            op.flags                  = ::ge::kChainOpExplicitSobSlots;
            op.signal_sob_slot        = kSobTpcG[b];
            op.wait_sob_mask          = (t >= 2u) ? (1u << kSobTpcM[b]) : 0u;
            op.tpc.kernel_text_hbm_va = gather_va;
            op.tpc.code_hash          = gather_hash;
            op.tpc.small_vlm          = gather_sv;
            op.tpc.grid_size[0]       = bk;
            op.tpc.grid_size[1]       = 1u;
            op.tpc.box_size[0]        = (bk + tpcs - 1u) / tpcs;
            op.tpc.box_size[1]        = 1u;
            op.tpc.tensors.resize(7u);
            op.tpc.tensors[0] = lp.k_cache_t;
            op.tpc.tensors[1] = lp.win_cache_t;
            op.tpc.tensors[2] = ::ge::make_tpc_tensor_2d(sbase, ::ge::kTpcDtInt32, bk, 1u);
            op.tpc.tensors[3] = ::ge::make_tpc_tensor_2d(sbase + 4096ULL, ::ge::kTpcDtInt32, bk, 1u);
            op.tpc.tensors[4] = wr_bf ? ::ge::make_tpc_tensor_2d(k_bf_va, ::ge::kTpcDtBf16, kMmeAttnDim, bk) : dum;
            op.tpc.tensors[5] = ::ge::make_tpc_tensor_2d(sp.kf8_va[b], ::ge::kTpcDtFp8_143, kMmeAttnDim, bk);
            op.tpc.tensors[6] = ::ge::make_tpc_tensor_2d(sp.ksc_va[b], ::ge::kTpcDtFp32, bk, 1u);
            op.tpc.srfs.resize(2u);
            op.tpc.srfs[0] = bk;
            op.tpc.srfs[1] = wr_bf ? 1u : 2u;
        };

        auto emit_quant_v = [&](uint32_t t) {
            const uint32_t b  = t & 1u;
            const uint32_t bk = tiles[t].bk;
            ::ge::ChainOpSpec& op = next_op();
            op.engine_group           = ::ge::kScalGroupTpc;
            op.wait_before            = ::ge::ChainBarrierMode::kWaitTpc;
            op.flags                  = ::ge::kChainOpExplicitSobSlots;
            op.signal_sob_slot        = kSobTpcV[b];
            op.wait_sob_mask          = 1u << kSobTpcG[b];
            op.tpc.kernel_text_hbm_va = merge_va;
            op.tpc.code_hash          = merge_hash;
            op.tpc.small_vlm          = merge_sv;
            op.tpc.grid_size[0]       = 2u;
            op.tpc.grid_size[1]       = 1u;
            op.tpc.box_size[0]        = 1u;
            op.tpc.box_size[1]        = 1u;
            op.tpc.tensors.resize(8u);
            op.tpc.tensors[0] = ::ge::make_tpc_tensor_2d(sp.s_va[b], ::ge::kTpcDtBf16, kMmeAttnDim, bk);
            op.tpc.tensors[1] = ::ge::make_tpc_tensor_2d(sp.vf8_va[b], ::ge::kTpcDtFp8_143, kMmeAttnDim, bk);
            op.tpc.tensors[2] = ::ge::make_tpc_tensor_2d(sp.vgsc_va[b], ::ge::kTpcDtFp32, 64u, 2u);
            op.tpc.tensors[3] = dum;
            op.tpc.tensors[4] = dum;
            op.tpc.tensors[5] = dum;
            op.tpc.tensors[6] = dum;
            op.tpc.tensors[7] = dum;
            op.tpc.srfs.resize(13u);
            op.tpc.srfs[0] = 4u; op.tpc.srfs[1] = 0u; op.tpc.srfs[2] = 0u; op.tpc.srfs[3] = bk;
            op.tpc.srfs[4] = 0u; op.tpc.srfs[5] = 0u; op.tpc.srfs[6] = 0u; op.tpc.srfs[7] = 0u;
            op.tpc.srfs[8] = 0u; op.tpc.srfs[9] = 0u; op.tpc.srfs[10] = 0u; op.tpc.srfs[11] = 0u;
            op.tpc.srfs[12] = 0u;
        };

        auto emit_qk = [&](uint32_t t) {
            const uint32_t b  = t & 1u;
            const uint32_t qb = q_bank[t];
            const uint32_t bk = tiles[t].bk;
            const uint32_t ti = mme_attn_bk_tier_idx(bk);
            ::ge::ChainOpSpec& op = next_op();
            op.engine_group    = ::ge::kScalGroupMme;
            op.wait_before     = ::ge::ChainBarrierMode::kWaitTpc;
            op.flags           = ::ge::kChainOpExplicitSobSlots;
            op.signal_sob_slot = kSobMmeQK[b];
            op.wait_sob_mask   = (1u << (col_scaled ? kSobTpcV[b] : kSobTpcG[b])) |
                                 (need_q_quant[t] ? (1u << kSobTpcQ[qb]) : 0u);
            op.mme_tmpl        = &pi.qk_f8_tmpl_for(bq, bk);
            op.mme_addr_a      = sp.qf8_va[qb];
            op.mme_addr_b      = sp.kf8_va[b];
            op.mme_addr_c      = sp.s_va[b];
            CompactMoeCache::stamp_compact_mme_footprint_fast(op, pi.qk_f8_fp_for(bq, ti));
        };

        auto emit_softmax = [&](uint32_t t) {
            const uint32_t b     = t & 1u;
            const uint32_t qb    = q_bank[t];
            const uint32_t bk    = tiles[t].bk;
            const uint64_t sbase = tile_sbase(t);
            ::ge::ChainOpSpec& op = next_op();
            op.engine_group           = ::ge::kScalGroupTpc;
            op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
            op.flags                  = ::ge::kChainOpExplicitSobSlots;
            op.signal_sob_slot        = kSobTpcSM[b];
            op.wait_sob_mask          = 1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmeQK[b]);
            op.tpc.kernel_text_hbm_va = softmax_va;
            op.tpc.code_hash          = softmax_hash;
            op.tpc.small_vlm          = softmax_sv;
            op.tpc.grid_size[0]       = m_tile;
            op.tpc.grid_size[1]       = 1u;
            op.tpc.box_size[0]        = row_box;
            op.tpc.box_size[1]        = 1u;
            op.tpc.tensors.resize(6u);
            op.tpc.tensors[0] = ::ge::make_tpc_tensor_2d(sp.s_va[b], ::ge::kTpcDtFp32, bk, m_tile);
            op.tpc.tensors[1] = ::ge::make_tpc_tensor_2d(sbase + 8192ULL, ::ge::kTpcDtUint32, kMmeAttnMaskW, bq);
            op.tpc.tensors[2] = ::ge::make_tpc_tensor_2d(sp.p_va[b], fp8_pv ? ::ge::kTpcDtFp8_143 : ::ge::kTpcDtBf16, bk, m_tile);
            op.tpc.tensors[3] = ::ge::make_tpc_tensor_2d(sp.ml_va[b], ::ge::kTpcDtFp32, 4u, m_tile);
            op.tpc.tensors[4] = ::ge::make_tpc_tensor_2d(sp.qsc_va[qb], ::ge::kTpcDtFp32, m_tile, 1u);
            op.tpc.tensors[5] = ::ge::make_tpc_tensor_2d(sp.ksc_va[b], ::ge::kTpcDtFp32, bk, 1u);
            op.tpc.srfs.resize(9u);
            op.tpc.srfs[0] = bk; op.tpc.srfs[1] = 0u; op.tpc.srfs[2] = 0u;
            op.tpc.srfs[3] = bq; op.tpc.srfs[4] = bk; op.tpc.srfs[5] = 0u;
            op.tpc.srfs[6] = kMmeAttnHq; op.tpc.srfs[7] = sm_flags; op.tpc.srfs[8] = lp.scale_log2e_bits;
        };

        auto emit_pv = [&](uint32_t t) {
            const uint32_t b  = t & 1u;
            const uint32_t bk = tiles[t].bk;
            const uint32_t ti = mme_attn_bk_tier_idx(bk);
            ::ge::ChainOpSpec& op = next_op();
            op.engine_group    = ::ge::kScalGroupMme;
            op.wait_before     = ::ge::ChainBarrierMode::kWaitTpc;
            op.flags           = ::ge::kChainOpExplicitSobSlots;
            op.signal_sob_slot = kSobMmePV[b];
            op.wait_sob_mask   = (1u << kSobTpcSM[b]) | ((t >= 2u) ? (1u << kSobTpcM[b]) : 0u);
            if (fp8_pv) {
                op.mme_tmpl   = &pi.pv_f8_tmpl_for(bq, bk);
                op.mme_addr_a = sp.p_va[b];
                op.mme_addr_b = col_scaled ? sp.vf8_va[b] : sp.kf8_va[b];
                op.mme_addr_c = sp.o_va[b];
                CompactMoeCache::stamp_compact_mme_footprint_fast(op, pi.pv_f8_fp_for(bq, ti));
            } else {
                op.mme_tmpl   = &pi.pv_tmpl_for(bq, bk);
                op.mme_addr_a = sp.p_va[b];
                op.mme_addr_b = sp.k_va[b];
                op.mme_addr_c = sp.o_va[b];
                CompactMoeCache::stamp_compact_mme_footprint_fast(op, pi.pv_fp_for(bq, ti));
            }
        };

        auto emit_merge = [&](uint32_t t) {
            const uint32_t b       = t & 1u;
            const uint32_t kind    = tiles[t].kind;
            const uint32_t q_start = tiles[t].qc * bq;
            const bool rst         = (kind == 0u || kind == 1u);
            const bool fin         = (kind == 0u || kind == 3u);
            const uint32_t mf      = (rst ? kPfFlagResetAcc : 0u) |
                                     (fin ? (kPfFlagFinalize | kPfFlagSink) : 0u) |
                                     (col_scaled ? kPfFlagColScale : 0u);
            ::ge::ChainOpSpec& op = next_op();
            op.engine_group           = ::ge::kScalGroupTpc;
            op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
            op.flags                  = ::ge::kChainOpExplicitSobSlots;
            op.signal_sob_slot        = kSobTpcM[b];
            op.wait_sob_mask          = 1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmePV[b]);
            op.tpc.kernel_text_hbm_va = merge_va;
            op.tpc.code_hash          = merge_hash;
            op.tpc.small_vlm          = merge_sv;
            op.tpc.grid_size[0]       = m_tile;
            op.tpc.grid_size[1]       = 1u;
            op.tpc.box_size[0]        = row_box;
            op.tpc.box_size[1]        = 1u;
            op.tpc.tensors.resize(8u);
            op.tpc.tensors[0] = ::ge::make_tpc_tensor_2d(sp.o_va[b], ::ge::kTpcDtFp32, kMmeAttnDim, m_tile);
            op.tpc.tensors[1] = ::ge::make_tpc_tensor_2d(sp.ml_va[b], ::ge::kTpcDtFp32, 4u, m_tile);
            op.tpc.tensors[2] = oacc_t;
            op.tpc.tensors[3] = mla_t;
            op.tpc.tensors[4] = fin ? lp.out_t : dum;
            op.tpc.tensors[5] = dum;
            op.tpc.tensors[6] = fin ? lp.attn_sink_t : dum;
            op.tpc.tensors[7] = col_scaled
                                    ? ::ge::make_tpc_tensor_2d(sp.vgsc_va[b], ::ge::kTpcDtFp32, 64u, 2u)
                                    : dum;
            op.tpc.srfs.resize(13u);
            op.tpc.srfs[0] = 3u; op.tpc.srfs[1] = mf; op.tpc.srfs[2] = 0u; op.tpc.srfs[3] = 0u;
            op.tpc.srfs[4] = kMmeAttnHq; op.tpc.srfs[5] = q_start; op.tpc.srfs[6] = 0u;
            op.tpc.srfs[7] = lp.rows; op.tpc.srfs[8] = 0u; op.tpc.srfs[9] = 0u;
            op.tpc.srfs[10] = 0u; op.tpc.srfs[11] = 0u; op.tpc.srfs[12] = 0u;
        };

        if (need_q_quant[0] != 0u) emit_quant_q(0u);
        emit_gather(0u);
        if (col_scaled) emit_quant_v(0u);
        emit_qk(0u);
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            emit_softmax(t);
            emit_pv(t);
            if (t + 1u < n_tiles) {
                if (need_q_quant[t + 1u] != 0u) emit_quant_q(t + 1u);
                emit_gather(t + 1u);
                if (col_scaled) emit_quant_v(t + 1u);
                emit_qk(t + 1u);
            }
            emit_merge(t);
        }
    }

    static uint32_t scr_slot(uint32_t q_chunk, uint32_t tile_kind, uint32_t rows = 2048u,
                             uint32_t bq = kMmeAttnBq) noexcept {
        if (q_chunk >= kMaxQChunks) return 0u;
        const uint32_t max_qc = (bq > 0u) ? ((rows + bq - 1u) / bq) : kMaxQChunks;
        if (bq > 64u) {
            // bq=128 uses 24 KiB slots -> 512 slots fit inside the exact same 12.0 MiB hbm_scr bank.
            if (max_qc <= 16u && q_chunk < 16u) {
                uint32_t bank = 0u;
                if (tile_kind == 3u) {
                    bank = 1u;
                } else if (tile_kind == 2u) {
                    bank = 2u;
                } else if (tile_kind >= 4u && tile_kind <= 32u) {
                    bank = tile_kind - 1u;
                } else if (tile_kind > 32u) {
                    bank = 2u + ((tile_kind - 2u) % 30u);
                }
                return bank * 16u + q_chunk;
            }
            if (q_chunk >= 32u) return 0u;
            uint32_t bank = 0u;
            if (tile_kind == 3u) {
                bank = 1u;
            } else if (tile_kind == 2u) {
                bank = 2u;
            } else if (tile_kind >= 4u && tile_kind <= 16u) {
                bank = tile_kind - 1u;
            } else if (tile_kind > 16u) {
                bank = 2u + ((tile_kind - 2u) % 14u);
            }
            return bank * 32u + q_chunk;
        }
        if (max_qc <= (kMaxQChunks / 2u) && q_chunk < (kMaxQChunks / 2u)) {
            uint32_t bank = 0u;
            if (tile_kind == 3u) {
                bank = 1u;
            } else if (tile_kind == 2u) {
                bank = 2u;
            } else if (tile_kind >= 4u && tile_kind <= 24u) {
                bank = tile_kind - 1u;
            } else if (tile_kind > 24u) {
                bank = 2u + ((tile_kind - 2u) % 22u);
            }
            return bank * (kMaxQChunks / 2u) + q_chunk;
        }
        uint32_t bank = 0u;
        if (tile_kind == 3u) {
            bank = 1u;
        } else if (tile_kind == 2u) {
            bank = 2u;
        } else if (tile_kind >= 4u && tile_kind <= 12u) {
            bank = tile_kind - 1u;
        } else if (tile_kind > 12u) {
            bank = 2u + ((tile_kind - 2u) % 10u);
        }
        return bank * kMaxQChunks + q_chunk;
    }

    struct ChainKeyPair {
        uint64_t k1 = 0ULL;
        uint64_t k2 = 0ULL;
    };

    uint64_t chain_key(const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp, uint32_t q_chunk,
                       uint32_t tile_kind, uint32_t bk, uint8_t mode_tag = kMmeAttnModeBf16,
                       uint32_t eff_bq = 0u) const noexcept {
        const uint32_t bq = (eff_bq != 0u) ? eff_bq : pi.bq;
        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&pi)));
        key = mix(key, static_cast<uint64_t>(lp.layer_idx));
        key = mix(key, static_cast<uint64_t>(bq));
        key = mix(key, static_cast<uint64_t>(q_chunk));
        key = mix(key, static_cast<uint64_t>(tile_kind));
        key = mix(key, static_cast<uint64_t>(bk));
        key = mix(key, static_cast<uint64_t>(mode_tag));
        key = mix(key, pi.epoch);
        return key;
    }

    static constexpr uint64_t single_tile_key2(uint8_t mode_tag) noexcept {
        return kSingleTileKey2 ^ static_cast<uint64_t>(mode_tag);
    }

    ChainKeyPair group_chain_key(const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp,
                                 const TileMeta* tiles, uint32_t n_tiles,
                                 uint8_t mode_tag = kMmeAttnModeBf16,
                                 uint32_t eff_bq = 0u) const noexcept {
        const uint32_t bq = (eff_bq != 0u) ? eff_bq : pi.bq;
        uint64_t k1 = 14695981039346656037ULL;
        uint64_t k2 = 0x5050473153494732ULL;
        const uint64_t plan_u = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&pi));
        const uint64_t lid_u  = static_cast<uint64_t>(lp.layer_idx);
        const uint64_t bq_u   = static_cast<uint64_t>(bq);
        const uint64_t nt_u   = static_cast<uint64_t>(n_tiles);
        const uint64_t md_u   = static_cast<uint64_t>(mode_tag);
        k1 = mix(k1, 0x50504732ULL ^ md_u);
        k1 = mix(k1, plan_u);
        k1 = mix(k1, lid_u);
        k1 = mix(k1, bq_u);
        k1 = mix(k1, nt_u);
        k1 = mix(k1, pi.epoch);
        k2 = mix2(k2, plan_u);
        k2 = mix2(k2, (lid_u << 32u) | (bq_u << 24u) | (md_u << 16u) | nt_u);
        k2 = mix2(k2, pi.epoch);
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            const uint64_t sig = (static_cast<uint64_t>(tiles[t].qc) << 32u) |
                                 (static_cast<uint64_t>(tiles[t].kind) << 16u) |
                                 static_cast<uint64_t>(tiles[t].bk);
            k1 = mix(k1, sig);
            k2 = mix2(k2, sig ^ (static_cast<uint64_t>(t) * 0x9e3779b97f4a7c15ULL));
        }
        if ((k2 & ~3ULL) == (kSingleTileKey2 & ~3ULL)) k2 ^= 0x100ULL;
        return ChainKeyPair{k1, k2};
    }

    void evict_lru_chain(::ge::DirectScalCard& dev) noexcept {
        if (chains.empty()) return;
        auto victim = chains.begin();
        for (auto it = chains.begin(); it != chains.end(); ++it) {
            if (it->second.last_use < victim->second.last_use) victim = it;
        }
        if (victim->second.ch.valid()) dev.free_prepared_chain(victim->second.ch);
        chains.erase(victim);
    }

    // Lookup without evicting; returns nullptr on cache miss.
    const ::ge::PreparedChain* find_cached_tile(const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp,
                                                uint32_t q_chunk, uint32_t tile_kind, uint32_t bk,
                                                uint8_t mode_tag = kMmeAttnModeBf16, uint32_t eff_bq = 0u) {
        const uint64_t key  = chain_key(pi, lp, q_chunk, tile_kind, bk, mode_tag, eff_bq);
        const uint64_t key2 = single_tile_key2(mode_tag);
        if (auto it = chains.find(key); it != chains.end() && it->second.ch.valid() &&
                                        it->second.key2 == key2) {
            it->second.last_use = ++use_tick;
            return &it->second.ch;
        }
        return nullptr;
    }

    const ::ge::PreparedChain* find_cached_group(const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp,
                                                 const TileMeta* tiles, uint32_t n_tiles,
                                                 uint8_t mode_tag = kMmeAttnModeBf16, uint32_t eff_bq = 0u) {
        const ChainKeyPair kp = group_chain_key(pi, lp, tiles, n_tiles, mode_tag, eff_bq);
        if (auto it = chains.find(kp.k1); it != chains.end() && it->second.ch.valid() &&
                                          it->second.key2 == kp.k2) {
            it->second.last_use = ++use_tick;
            return &it->second.ch;
        }
        return nullptr;
    }

    template <typename DrainFn>
    const ::ge::PreparedChain* prepare_and_cache_ops(::ge::DirectScalCard& dev, uint64_t key1, uint64_t key2,
                                                     const std::vector<::ge::ChainOpSpec>& ops,
                                                     DrainFn&& drain_before_evict) {
        if (auto it = chains.find(key1); it != chains.end() && it->second.ch.valid() && it->second.key2 == key2) {
            it->second.last_use = ++use_tick;
            return &it->second.ch;
        }
        if (chains.size() >= mme_attn_max_ch()) {
            if (!drain_before_evict()) return nullptr;
            evict_lru_chain(dev);
        }
        const auto opts = mme_attn_chain_opts();
        ChainEntry ent{};
        ent.key2     = key2;
        ent.last_use = ++use_tick;
        std::string prep_err;
        while (!dev.prepare_chain(ops, ent.ch, opts, &prep_err)) {
            if (chains.empty()) return nullptr;
            if (!drain_before_evict()) return nullptr;
            evict_lru_chain(dev);
        }
        if (auto it = chains.find(key1); it != chains.end() && it->second.ch.valid()) {
            if (!drain_before_evict()) {
                dev.free_prepared_chain(ent.ch);
                return nullptr;
            }
            dev.free_prepared_chain(it->second.ch);
        }
        auto ins = chains.insert_or_assign(key1, std::move(ent)).first;
        return &ins->second.ch;
    }

    // Prepare and cache single tile (draining async chains only if eviction is needed). Returns nullptr if slab full.
    template <typename DrainFn>
    const ::ge::PreparedChain* prepare_cached_tile(::ge::DirectScalCard& dev, const MmeAttnPlanIndex& pi,
                                                   const MmeAttnLayerPlan& lp, uint32_t q_chunk, uint32_t tile_kind,
                                                   uint32_t bk, DrainFn&& drain_before_evict,
                                                   uint8_t mode_tag = kMmeAttnModeBf16, uint32_t eff_bq = 0u) {
        const uint64_t key  = chain_key(pi, lp, q_chunk, tile_kind, bk, mode_tag, eff_bq);
        const uint64_t key2 = single_tile_key2(mode_tag);
        if (auto it = chains.find(key); it != chains.end() && it->second.ch.valid() &&
                                        it->second.key2 == key2) {
            it->second.last_use = ++use_tick;
            return &it->second.ch;
        }
        std::vector<::ge::ChainOpSpec>& ops = h_ops_scratch;
        if (mode_tag == kMmeAttnModeBf16) {
            build_tile_ops(pi, lp, q_chunk, tile_kind, bk, ops, eff_bq);
        } else {
            build_tile_ops_fp8(pi, lp, q_chunk, tile_kind, bk, mode_tag == kMmeAttnModeFp8Pv, ops, eff_bq);
        }
        return prepare_and_cache_ops(dev, key, key2, ops, std::forward<DrainFn>(drain_before_evict));
    }

    template <typename DrainFn>
    const ::ge::PreparedChain* prepare_cached_group(::ge::DirectScalCard& dev, const MmeAttnPlanIndex& pi,
                                                    const MmeAttnLayerPlan& lp,
                                                    const TileMeta* tiles, uint32_t n_tiles,
                                                    DrainFn&& drain_before_evict,
                                                    uint8_t mode_tag = kMmeAttnModeBf16, uint32_t eff_bq = 0u) {
        const ChainKeyPair kp = group_chain_key(pi, lp, tiles, n_tiles, mode_tag, eff_bq);
        if (auto it = chains.find(kp.k1); it != chains.end() && it->second.ch.valid() &&
                                          it->second.key2 == kp.k2) {
            it->second.last_use = ++use_tick;
            return &it->second.ch;
        }
        std::vector<::ge::ChainOpSpec>& ops = h_ops_scratch;
        if (mode_tag == kMmeAttnModeBf16) {
            build_pingpong_ops(pi, lp, tiles, n_tiles, ops, eff_bq);
        } else {
            build_pingpong_ops_fp8(pi, lp, tiles, n_tiles, mode_tag == kMmeAttnModeFp8Pv, ops, eff_bq);
        }
        return prepare_and_cache_ops(dev, kp.k1, kp.k2, ops, std::forward<DrainFn>(drain_before_evict));
    }

    bool launch_tile(::ge::DirectScalCard& dev, const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp,
                     uint32_t q_chunk, uint32_t tile_kind, uint32_t bk, std::string* err,
                     uint8_t mode_tag = kMmeAttnModeBf16, uint32_t eff_bq = 0u) {
        const uint64_t key  = chain_key(pi, lp, q_chunk, tile_kind, bk, mode_tag, eff_bq);
        const uint64_t key2 = single_tile_key2(mode_tag);
        if (auto it = chains.find(key); it != chains.end() && it->second.ch.valid() &&
                                        it->second.key2 == key2) {
            it->second.last_use = ++use_tick;
            return dev.launch_chain_sync(it->second.ch, nullptr, err, 5000.0);
        }
        if (chains.size() >= mme_attn_max_ch()) evict_lru_chain(dev);

        std::vector<::ge::ChainOpSpec>& ops = h_ops_scratch;
        if (mode_tag == kMmeAttnModeBf16) {
            build_tile_ops(pi, lp, q_chunk, tile_kind, bk, ops, eff_bq);
        } else {
            build_tile_ops_fp8(pi, lp, q_chunk, tile_kind, bk, mode_tag == kMmeAttnModeFp8Pv, ops, eff_bq);
        }

        const auto opts = mme_attn_chain_opts();
        ChainEntry ent{};
        ent.key2     = key2;
        ent.last_use = ++use_tick;
        std::string prep_err;
        while (!dev.prepare_chain(ops, ent.ch, opts, &prep_err)) {
            if (chains.empty()) {
                // Slab full (e.g. after long soak): fall back to allocation-free synchronous launches.
                for (const auto& op : ops) {
                    if (op.engine_group == ::ge::kScalGroupTpc) {
                        if (!dev.launch_tpc_sync(op.tpc, nullptr, err)) return false;
                    } else {
                        if (!dev.launch_mme_sync(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c, nullptr,
                                                 err)) {
                            return false;
                        }
                    }
                }
                return true;
            }
            evict_lru_chain(dev);
        }
        if (auto it = chains.find(key); it != chains.end() && it->second.ch.valid()) {
            dev.free_prepared_chain(it->second.ch);
        }
        auto ins = chains.insert_or_assign(key, std::move(ent)).first;
        return dev.launch_chain_sync(ins->second.ch, nullptr, err, 5000.0);
    }

    uint32_t* alloc_tile(uint32_t qc, size_t& out_off) {
        out_off = slab_used;
        const size_t need = slab_used + kTileWords;
        if (tile_slab.size() < need) {
            tile_slab.resize(std::max(need, tile_slab.size() * 2u + size_t(kTileWords) * 64u));
        }
        slab_used = need;
        uint32_t* b = tile_slab.data() + out_off;
        std::memset(b + 1024u, 0xFF, 4096u); // usl = -1 (4 KiB)
        std::memset(b + 2048u, 0x00, 8192u); // mask = 0 (8 KiB)
        tile_metas.push_back({qc, 0u, 0u, out_off});
        return b;
    }

    [[maybe_unused]] static uint64_t hash_bytes(const void* data, size_t nbytes) noexcept {
        // Fast FNV-1a over 64-bit words
        uint64_t h = 14695981039346656037ULL;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        size_t i = 0u;
        for (; i + 8u <= nbytes; i += 8u) {
            uint64_t v = 0ULL;
            std::memcpy(&v, p + i, 8u);
            h = (h ^ v) * 1099511628211ULL;
        }
        for (; i < nbytes; ++i) h = (h ^ p[i]) * 1099511628211ULL;
        return h;
    }

    bool ensure_cascade_acc_hbm(::ge::DirectScalCard& dev, uint64_t need_bytes, std::string* err) {
        if (cascade_acc_hbm.valid() && cascade_acc_cap >= need_bytes) return true;
        if (pending_async_attn) {
            if (!dev.wait_chain(err, 5000.0)) return false;
            pending_async_attn = false;
            hbm_scr_tgt[0] = hbm_scr_tgt[1] = 0ULL;
        }
        if (cascade_acc_hbm.valid()) {
            dev.free_hbm(cascade_acc_hbm);
            cascade_acc_hbm = {};
            cascade_acc_cap = 0ULL;
        }
        const uint64_t alloc_sz = detail::align_up_256(std::max<uint64_t>(need_bytes, 4ULL << 20u));
        cascade_acc_hbm         = dev.alloc_hbm(alloc_sz, err);
        if (!cascade_acc_hbm.valid()) return false;
        cascade_acc_cap = alloc_sz;
        return true;
    }

    static inline bool same_tpc_tensor_non_va(const ::ge::BlockTpcTensor& a,
                                              const ::ge::BlockTpcTensor& b) noexcept {
        static_assert(offsetof(::ge::BlockTpcTensor, base_addr_low) == 0u &&
                          offsetof(::ge::BlockTpcTensor, base_addr_high) == 4u,
                      "BlockTpcTensor base_addr must occupy bytes [0..7]");
        const auto* pa = reinterpret_cast<const uint8_t*>(&a);
        const auto* pb = reinterpret_cast<const uint8_t*>(&b);
        return std::memcmp(pa + 8u, pb + 8u, sizeof(::ge::BlockTpcTensor) - 8u) == 0;
    }

    static inline void compute_donor_keys(const MmeAttnPlanIndex& pi,
                                          const MmeAttnLayerPlan& lp,
                                          const TileMeta* run_metas,
                                          uint64_t run_slab_tag,
                                          size_t wi,
                                          uint32_t w_n,
                                          uint32_t bq,
                                          uint32_t scr_bank,
                                          uint64_t& dk1,
                                          uint64_t& dk2) noexcept {
        dk1 = 14695981039346656037ULL;
        dk1 = mix(dk1, reinterpret_cast<uintptr_t>(run_metas));
        dk1 = mix(dk1, run_slab_tag);
        dk1 = mix(dk1, static_cast<uint64_t>(wi));
        dk1 = mix(dk1, (static_cast<uint64_t>(w_n) << 32u) | (static_cast<uint64_t>(bq) << 8u) | scr_bank);
        dk1 = mix(dk1, reinterpret_cast<uintptr_t>(&pi));
        dk2 = 0x517cc1b727220a95ULL;
        dk2 = mix(dk2, run_slab_tag ^ 0x9e3779b97f4a7c15ULL);
        dk2 = mix(dk2, (static_cast<uint64_t>(wi) << 24u) ^ static_cast<uint64_t>(w_n));
        dk2 = mix(dk2, (static_cast<uint64_t>(lp.rows) << 32u) ^ static_cast<uint64_t>(lp.scale_log2e_bits));
        dk2 = mix(dk2, reinterpret_cast<uintptr_t>(&pi));
    }

    static inline bool has_future_donor_reader(const MmeAttnPlanIndex& pi,
                                               int32_t lid,
                                               uint32_t scr_bank,
                                               uint32_t scale_log2e_bits) noexcept {
        if (lid < 0 || lid >= 128) return false;
        const uint8_t tg = pi.tile_group_id[size_t(lid)];
        if (tg == 0u) return false;
        for (int32_t ol = lid + 1; ol < 128; ++ol) {
            if (pi.layer_mask[size_t(ol)] == 0u || pi.tile_group_id[size_t(ol)] != tg) continue;
            if ((uint32_t(pi.owner_rank[size_t(ol)]) & 1u) != scr_bank) continue;
            auto it = pi.layers.find(ol);
            if (it != pi.layers.end() && it->second.scale_log2e_bits == scale_log2e_bits) return true;
        }
        return false;
    }

    // Pure-CPU donor Static ECB compilation + structural VA byte-offset extraction.
    static bool compile_donor_ecb_cpu(const MmeAttnLayerPlan& lp,
                                      const ::ge::ChainSyncConfig& sync_cfg,
                                      uint32_t max_alloc_bytes,
                                      uint64_t owner_inst_id,
                                      uint64_t kernel_epoch,
                                      DonorOpsEntry& ent) {
        DonorCompiledEcb& ce = ent.compiled_ecb;
        ce.attempted         = true;
        ce.valid             = false;
        if (ent.ops.empty() || ent.gather_ops.size() >= 65536u || ent.merge_fin_ops.size() >= 65536u ||
            ent.qk_ops.size() >= 65536u) {
            return false;
        }

        std::vector<::ge::ChainOpSpec> canon_ops = ent.ops;
        auto stamp_tpc_va = [](::ge::BlockTpcTensor& bt, uint32_t lo, uint32_t hi) noexcept {
            bt.base_addr_low  = lo;
            bt.base_addr_high = hi;
        };

        constexpr uint32_t kTagKHi = 0x7F100000u;
        constexpr uint32_t kTagKLo = 0x10100000u;
        constexpr uint32_t kTagWHi = 0x7F200000u;
        constexpr uint32_t kTagWLo = 0x20200000u;
        constexpr uint32_t kTagOHi = 0x7F300000u;
        constexpr uint32_t kTagOLo = 0x30300000u;
        constexpr uint32_t kTagSHi = 0x7F400000u;
        constexpr uint32_t kTagSLo = 0x40400000u;
        constexpr uint32_t kTagQHi = 0x40000000u;
        constexpr uint32_t kTagQLo = 0x50500000u;

        for (uint32_t gi = 0u; gi < static_cast<uint32_t>(ent.gather_ops.size()); ++gi) {
            auto& op = canon_ops[ent.gather_ops[gi]];
            stamp_tpc_va(op.tpc.tensors[0], kTagKLo + (gi << 8u), kTagKHi + gi);
            stamp_tpc_va(op.tpc.tensors[1], kTagWLo + (gi << 8u), kTagWHi + gi);
        }
        for (uint32_t mi = 0u; mi < static_cast<uint32_t>(ent.merge_fin_ops.size()); ++mi) {
            auto& op = canon_ops[ent.merge_fin_ops[mi]];
            stamp_tpc_va(op.tpc.tensors[4], kTagOLo + (mi << 8u), kTagOHi + mi);
            stamp_tpc_va(op.tpc.tensors[6], kTagSLo + (mi << 8u), kTagSHi + mi);
        }
        std::vector<int32_t> op_to_qk_idx(canon_ops.size(), -1);
        std::vector<const ::ge::MmeDescriptorTemplate*> orig_qk_tmpls(ent.qk_ops.size(), nullptr);
        std::vector<::ge::MmeDescriptorTemplate> canon_qk_tmpls;
        std::unordered_map<const ::ge::MmeDescriptorTemplate*, size_t> tmpl_clone_idx;
        canon_qk_tmpls.reserve(kMmeAttnNumBkTiers);
        for (uint32_t qi = 0u; qi < static_cast<uint32_t>(ent.qk_ops.size()); ++qi) {
            const uint32_t oi = ent.qk_ops[qi].first;
            op_to_qk_idx[oi]  = static_cast<int32_t>(qi);
            canon_ops[oi].mme_addr_a =
                (static_cast<uint64_t>(kTagQHi + qi) << 32u) | static_cast<uint64_t>(kTagQLo + (qi << 8u));
            const ::ge::MmeDescriptorTemplate* ot = canon_ops[oi].mme_tmpl;
            orig_qk_tmpls[qi]                     = ot;
            if (ot != nullptr && !ot->descs.empty()) {
                auto it = tmpl_clone_idx.find(ot);
                if (it == tmpl_clone_idx.end()) {
                    const size_t cidx = canon_qk_tmpls.size();
                    canon_qk_tmpls.push_back(*ot);
                    auto& ct = canon_qk_tmpls.back();
                    uint32_t eng_act[2] = {0u, 0u};
                    for (auto& ed : ct.descs) {
                        const uint32_t eid = (ed.engine_id < 2u) ? ed.engine_id : 0u;
                        const uint32_t ai  = eng_act[eid]++;
                        // Perturb every multi-activation QK desc in BOTH hi (bit 48+) and lo so delta compaction
                        // never elides dw[4] or dw[5] even across intra-qchunk multi-activations.
                        ed.delta_a += (static_cast<int64_t>(ai) << 48) + static_cast<int64_t>(ai) * 16;
                    }
                    it = tmpl_clone_idx.emplace(ot, cidx).first;
                }
            }
        }
        for (uint32_t qi = 0u; qi < static_cast<uint32_t>(ent.qk_ops.size()); ++qi) {
            const uint32_t oi = ent.qk_ops[qi].first;
            const auto     it = tmpl_clone_idx.find(orig_qk_tmpls[qi]);
            if (it != tmpl_clone_idx.end()) {
                canon_ops[oi].mme_tmpl = &canon_qk_tmpls[it->second];
            }
        }

        ::ge::ChainBuildOptions comp_opts      = mme_attn_chain_opts();
        comp_opts.in_chain_sob_reset           = true;
        comp_opts.enable_qman_compaction       = true;
        comp_opts.enable_qman_delta_compaction = true;

        ::ge::CompiledChainImages compiled{};
        std::string cerr;
        if (!::ge::compile_chain_images(canon_ops, sync_cfg, comp_opts, compiled, &cerr)) {
            return false;
        }
        if (compiled.wave_op9_count != 0u) return false;
        const size_t tpc_sz      = compiled.tpc_img.size();
        const size_t mme_sz      = compiled.mme_img.size();
        const size_t tpc_aligned = static_cast<size_t>(arc_wave_detail::align_up_256(tpc_sz));
        const size_t alloc_bytes = static_cast<size_t>(arc_wave_detail::align_up_256(tpc_aligned + mme_sz));
        if (alloc_bytes == 0u || (max_alloc_bytes != 0u && alloc_bytes > max_alloc_bytes)) {
            return false;
        }

        // 1. Structurally scan unique TPC Static ECB spans to extract exact VA byte offsets.
        const uint32_t n_tpc = sync_cfg.num_tpc;
        std::vector<uint8_t> seen_k(ent.gather_ops.size(), 0u);
        std::vector<uint8_t> seen_w(ent.gather_ops.size(), 0u);
        std::vector<uint8_t> seen_o(ent.merge_fin_ops.size(), 0u);
        std::vector<uint8_t> seen_s(ent.merge_fin_ops.size(), 0u);
        ce.k_cache_offs.clear();
        ce.win_cache_offs.clear();
        ce.out_offs.clear();
        ce.sink_offs.clear();
        ce.k_cache_offs.reserve(ent.gather_ops.size());
        ce.win_cache_offs.reserve(ent.gather_ops.size());
        ce.out_offs.reserve(ent.merge_fin_ops.size());
        ce.sink_offs.reserve(ent.merge_fin_ops.size());

        if (compiled.tpc_op_count > 0u) {
            constexpr uint16_t kRegT0Lo = static_cast<uint16_t>(arc_wave_detail::kRegTpcTensor0Base + 0u * 80u);
            constexpr uint16_t kRegT0Hi = static_cast<uint16_t>(kRegT0Lo + 4u);
            constexpr uint16_t kRegT1Lo = static_cast<uint16_t>(arc_wave_detail::kRegTpcTensor0Base + 1u * 80u);
            constexpr uint16_t kRegT1Hi = static_cast<uint16_t>(kRegT1Lo + 4u);
            constexpr uint16_t kRegT4Lo = static_cast<uint16_t>(arc_wave_detail::kRegTpcTensor0Base + 4u * 80u);
            constexpr uint16_t kRegT4Hi = static_cast<uint16_t>(kRegT4Lo + 4u);
            constexpr uint16_t kRegT6Lo = static_cast<uint16_t>(arc_wave_detail::kRegTpcTensor0Base + 6u * 80u);
            constexpr uint16_t kRegT6Hi = static_cast<uint16_t>(kRegT6Lo + 4u);

            std::vector<arc_wave_detail::ScannedStaticSpan> spans;
            std::unordered_map<uint64_t, uint8_t> visited_spans;
            visited_spans.reserve(ent.ops.size() * 2u);
            for (uint32_t e = 0u; e < n_tpc; ++e) {
                if (!arc_wave_detail::extract_engine_static_spans(
                        compiled.tpc_img, compiled.tpc_stat_chunks, compiled.tpc_eng_off_chunks, e, spans, nullptr)) {
                    return false;
                }
                for (const auto& sp : spans) {
                    const uint64_t skey = (static_cast<uint64_t>(sp.payload_off) << 32u) | sp.payload_len;
                    if (!visited_spans.emplace(skey, uint8_t(1u)).second) continue;

                    uint32_t cur_lo_off[4] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
                    uint32_t cur_lo_val[4] = {0u, 0u, 0u, 0u};

                    auto inspect_tpc_reg = [&](uint16_t reg, uint32_t val, uint32_t byte_off) noexcept {
                        if (reg == kRegT0Lo) {
                            cur_lo_off[0] = byte_off;
                            cur_lo_val[0] = val;
                        } else if (reg == kRegT0Hi) {
                            if ((val & 0xFFFF0000u) == kTagKHi && cur_lo_off[0] != UINT32_MAX) {
                                const uint32_t idx = val & 0xFFFFu;
                                if (idx < seen_k.size() && cur_lo_val[0] == (kTagKLo + (idx << 8u))) {
                                    ce.k_cache_offs.push_back(DonorVaPatchOff{cur_lo_off[0], byte_off});
                                    seen_k[idx] = 1u;
                                }
                            }
                            cur_lo_off[0] = UINT32_MAX;
                        } else if (reg == kRegT1Lo) {
                            cur_lo_off[1] = byte_off;
                            cur_lo_val[1] = val;
                        } else if (reg == kRegT1Hi) {
                            if ((val & 0xFFFF0000u) == kTagWHi && cur_lo_off[1] != UINT32_MAX) {
                                const uint32_t idx = val & 0xFFFFu;
                                if (idx < seen_w.size() && cur_lo_val[1] == (kTagWLo + (idx << 8u))) {
                                    ce.win_cache_offs.push_back(DonorVaPatchOff{cur_lo_off[1], byte_off});
                                    seen_w[idx] = 1u;
                                }
                            }
                            cur_lo_off[1] = UINT32_MAX;
                        } else if (reg == kRegT4Lo) {
                            cur_lo_off[2] = byte_off;
                            cur_lo_val[2] = val;
                        } else if (reg == kRegT4Hi) {
                            if ((val & 0xFFFF0000u) == kTagOHi && cur_lo_off[2] != UINT32_MAX) {
                                const uint32_t idx = val & 0xFFFFu;
                                if (idx < seen_o.size() && cur_lo_val[2] == (kTagOLo + (idx << 8u))) {
                                    ce.out_offs.push_back(DonorVaPatchOff{cur_lo_off[2], byte_off});
                                    seen_o[idx] = 1u;
                                }
                            }
                            cur_lo_off[2] = UINT32_MAX;
                        } else if (reg == kRegT6Lo) {
                            cur_lo_off[3] = byte_off;
                            cur_lo_val[3] = val;
                        } else if (reg == kRegT6Hi) {
                            if ((val & 0xFFFF0000u) == kTagSHi && cur_lo_off[3] != UINT32_MAX) {
                                const uint32_t idx = val & 0xFFFFu;
                                if (idx < seen_s.size() && cur_lo_val[3] == (kTagSLo + (idx << 8u))) {
                                    ce.sink_offs.push_back(DonorVaPatchOff{cur_lo_off[3], byte_off});
                                    seen_s[idx] = 1u;
                                }
                            }
                            cur_lo_off[3] = UINT32_MAX;
                        }
                    };

                    size_t p = 0u;
                    while (p < sp.payload_len) {
                        uint32_t qop = 0u, qlen = 0u;
                        if (!arc_wave_detail::decode_qman_pkt_len(
                                compiled.tpc_img.data() + sp.payload_off + p, sp.payload_len - p, qop, qlen)) {
                            return false;
                        }
                        const uint32_t pkt_off = sp.payload_off + static_cast<uint32_t>(p);
                        const uint32_t w0      = arc_wave_detail::read_u32_le(compiled.tpc_img.data() + pkt_off);
                        const uint32_t w1      = arc_wave_detail::read_u32_le(compiled.tpc_img.data() + pkt_off + 4u);
                        const uint16_t reg     = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
                        if (qop == ::ge::kQmanWreg32) {
                            inspect_tpc_reg(reg, w0, pkt_off);
                        } else if (qop == ::ge::kQmanWregBulk) {
                            const uint32_t ndw = (w0 & 0xFFFFu) * 2u;
                            for (uint32_t d = 0u; d < ndw; ++d) {
                                const uint32_t off = pkt_off + 8u + d * 4u;
                                inspect_tpc_reg(static_cast<uint16_t>(reg + d * 4u),
                                                arc_wave_detail::read_u32_le(compiled.tpc_img.data() + off), off);
                            }
                        }
                        p += qlen;
                    }
                }
            }
        }
        for (uint8_t s : seen_k) { if (s == 0u) return false; }
        for (uint8_t s : seen_w) { if (s == 0u) return false; }
        for (uint8_t s : seen_o) { if (s == 0u) return false; }
        for (uint8_t s : seen_s) { if (s == 0u) return false; }

        // 2. Structurally scan MME Static ECB streams per engine to extract exact QK `baseAddrA` offsets.
        struct ExpectedMmeAct {
            bool     is_qk          = false;
            uint64_t expected_eff_a = 0ULL;
            int64_t  delta_from_q   = 0;
        };
        const uint32_t n_mme = sync_cfg.num_mme;
        std::array<std::vector<ExpectedMmeAct>, 2u> exp_acts;
        size_t total_expected_qk_acts = 0u;
        for (size_t oi = 0u; oi < canon_ops.size(); ++oi) {
            const auto& op = canon_ops[oi];
            if (op.engine_group != ::ge::kScalGroupMme || op.mme_tmpl == nullptr) continue;
            const int32_t qi     = op_to_qk_idx[oi];
            const bool    is_qk  = (qi >= 0);
            const uint64_t q_off = is_qk ? ent.qk_ops[static_cast<size_t>(qi)].second : 0ULL;
            const auto&   tmpl      = *op.mme_tmpl;
            const auto&   orig_tmpl = (is_qk && orig_qk_tmpls[static_cast<size_t>(qi)] != nullptr)
                                          ? *orig_qk_tmpls[static_cast<size_t>(qi)]
                                          : tmpl;
            for (uint32_t e = 0u; e < n_mme; ++e) {
                if (!tmpl.descs.empty()) {
                    for (size_t di = 0u; di < tmpl.descs.size(); ++di) {
                        const auto& ed = tmpl.descs[di];
                        if (ed.engine_id != e) continue;
                        ExpectedMmeAct ea{};
                        ea.is_qk = is_qk;
                        if (is_qk) {
                            const int64_t real_da = (di < orig_tmpl.descs.size()) ? orig_tmpl.descs[di].delta_a : ed.delta_a;
                            ea.expected_eff_a = static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_a) + ed.delta_a);
                            ea.delta_from_q   = static_cast<int64_t>(q_off) + real_da;
                            ++total_expected_qk_acts;
                        }
                        exp_acts[e].push_back(ea);
                    }
                } else {
                    ExpectedMmeAct ea{};
                    ea.is_qk = is_qk;
                    if (is_qk) {
                        ea.expected_eff_a = static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_a) + tmpl.delta_a);
                        ea.delta_from_q   = static_cast<int64_t>(q_off) + orig_tmpl.delta_a;
                        ++total_expected_qk_acts;
                    }
                    exp_acts[e].push_back(ea);
                }
            }
        }
        ce.qk_a_offs.clear();
        ce.qk_a_offs.reserve(total_expected_qk_acts);
        if (compiled.mme_op_count > 0u) {
            constexpr uint16_t kRegMmeALo = static_cast<uint16_t>(arc_wave_detail::kRegMmeDescBase + 4u * 4u);
            constexpr uint16_t kRegMmeAHi = static_cast<uint16_t>(arc_wave_detail::kRegMmeDescBase + 5u * 4u);
            std::vector<arc_wave_detail::ScannedStaticSpan> spans;
            for (uint32_t e = 0u; e < n_mme; ++e) {
                if (exp_acts[e].empty()) continue;
                if (!arc_wave_detail::extract_engine_static_spans(
                        compiled.mme_img, compiled.mme_stat_chunks, compiled.mme_eng_off_chunks, e, spans, nullptr)) {
                    return false;
                }
                size_t   cur_ord = 0u;
                uint32_t dw4_off = UINT32_MAX, dw4_val = 0u;
                uint32_t dw5_off = UINT32_MAX, dw5_val = 0u;
                for (const auto& sp : spans) {
                    size_t p = 0u;
                    while (p < sp.payload_len) {
                        uint32_t qop = 0u, qlen = 0u;
                        if (!arc_wave_detail::decode_qman_pkt_len(
                                compiled.mme_img.data() + sp.payload_off + p, sp.payload_len - p, qop, qlen)) {
                            return false;
                        }
                        const uint32_t pkt_off = sp.payload_off + static_cast<uint32_t>(p);
                        const uint32_t w0      = arc_wave_detail::read_u32_le(compiled.mme_img.data() + pkt_off);
                        const uint32_t w1      = arc_wave_detail::read_u32_le(compiled.mme_img.data() + pkt_off + 4u);
                        const uint16_t reg     = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
                        if (qop == ::ge::kQmanWreg32) {
                            if (reg == arc_wave_detail::kRegMmeCtrlLoCmd) {
                                if (cur_ord >= exp_acts[e].size()) return false;
                                const auto& ea = exp_acts[e][cur_ord++];
                                if (ea.is_qk) {
                                    if (dw4_off == UINT32_MAX || dw5_off == UINT32_MAX) return false;
                                    const uint64_t got = (static_cast<uint64_t>(dw5_val) << 32u) | dw4_val;
                                    if (got != ea.expected_eff_a) return false;
                                    ce.qk_a_offs.push_back(DonorMmeQkPatchOff{dw4_off, dw5_off, ea.delta_from_q});
                                }
                                dw4_off = UINT32_MAX;
                                dw5_off = UINT32_MAX;
                            } else if (reg == kRegMmeALo) {
                                dw4_off = pkt_off;
                                dw4_val = w0;
                            } else if (reg == kRegMmeAHi) {
                                dw5_off = pkt_off;
                                dw5_val = w0;
                            }
                        } else if (qop == ::ge::kQmanWregBulk) {
                            const uint32_t ndw = (w0 & 0xFFFFu) * 2u;
                            for (uint32_t d = 0u; d < ndw; ++d) {
                                const uint16_t r   = static_cast<uint16_t>(reg + d * 4u);
                                const uint32_t off = pkt_off + 8u + d * 4u;
                                if (r == kRegMmeALo) {
                                    dw4_off = off;
                                    dw4_val = arc_wave_detail::read_u32_le(compiled.mme_img.data() + off);
                                } else if (r == kRegMmeAHi) {
                                    dw5_off = off;
                                    dw5_val = arc_wave_detail::read_u32_le(compiled.mme_img.data() + off);
                                }
                            }
                        }
                        p += qlen;
                    }
                }
                if (cur_ord != exp_acts[e].size()) return false;
            }
        }
        if (ce.qk_a_offs.size() != total_expected_qk_acts) return false;

        ce.owner_inst_id      = owner_inst_id;
        ce.kernel_epoch       = kernel_epoch;
        ce.op_count           = compiled.op_count;
        ce.tpc_op_count       = compiled.tpc_op_count;
        ce.mme_op_count       = compiled.mme_op_count;
        ce.barrier_count      = compiled.barrier_count;
        ce.mme_eb_emitted     = compiled.mme_eb_emitted;
        ce.mme_eb_elided      = compiled.mme_eb_elided;
        ce.mme_eb_deferred    = compiled.mme_eb_deferred;
        ce.tpc_stat_chunks    = compiled.tpc_stat_chunks;
        ce.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
        ce.tpc_single_static  = compiled.tpc_single_static;
        ce.mme_stat_chunks    = compiled.mme_stat_chunks;
        ce.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
        ce.mme_single_static  = compiled.mme_single_static;
        ce.tpc_img            = std::move(compiled.tpc_img);
        ce.mme_img            = std::move(compiled.mme_img);
        ce.donor_k_cache_t    = lp.k_cache_t;
        ce.donor_win_cache_t  = lp.win_cache_t;
        ce.donor_out_t        = lp.out_t;
        ce.donor_attn_sink_t  = lp.attn_sink_t;
        ce.has_gather         = !ent.gather_ops.empty();
        ce.has_merge_fin      = !ent.merge_fin_ops.empty();
        ce.valid              = true;
        return true;
    }

    // Compiles a donor's BF16 ping-pong ChainOpSpec list ONCE via `ge::compile_chain_images` using
    // non-colliding VA sentinels, structurally scans every Static ECB + QMAN packet to record exact
    // byte offsets for the 5 layer-varying VAs (`k_cache_t`, `win_cache_t`, `out_t`, `attn_sink_t`,
    // `qk.mme_addr_a`), and verifies 100% completeness (fail-closed if any single site is missing).
    bool compile_donor_ecb(::ge::DirectScalCard& dev, const MmeAttnLayerPlan& lp, DonorOpsEntry& ent) {
        if (!donor_ecb_ring.ensure_ready(dev)) {
            ent.compiled_ecb.attempted = true;
            ent.compiled_ecb.valid     = false;
            return false;
        }
        return compile_donor_ecb_cpu(lp, donor_ecb_ring.sync_cfg, donor_ecb_ring.ring_bytes / 2u,
                                     dev.scal_instance_id(), dev.kernel_epoch(), ent);
    }

    // Pure-CPU in-place VA patcher into L2-cached `ce.tpc_img` / `ce.mme_img` (fail-closed on tensor shape mismatch).
    static bool patch_donor_compiled_ecb_inplace(const MmeAttnLayerPlan& lp, DonorCompiledEcb& ce) noexcept {
        if (!ce.valid) return false;
        if (ce.has_gather && (!same_tpc_tensor_non_va(ce.donor_k_cache_t, lp.k_cache_t) ||
                              !same_tpc_tensor_non_va(ce.donor_win_cache_t, lp.win_cache_t))) {
            return false;
        }
        if (ce.has_merge_fin && (!same_tpc_tensor_non_va(ce.donor_out_t, lp.out_t) ||
                                 !same_tpc_tensor_non_va(ce.donor_attn_sink_t, lp.attn_sink_t))) {
            return false;
        }
        if (!ce.tpc_img.empty()) {
            uint8_t* const tpc_p = ce.tpc_img.data();
            const uint32_t k_lo  = lp.k_cache_t.base_addr_low;
            const uint32_t k_hi  = lp.k_cache_t.base_addr_high;
            const uint32_t w_lo  = lp.win_cache_t.base_addr_low;
            const uint32_t w_hi  = lp.win_cache_t.base_addr_high;
            const uint32_t o_lo  = lp.out_t.base_addr_low;
            const uint32_t o_hi  = lp.out_t.base_addr_high;
            const uint32_t s_lo  = lp.attn_sink_t.base_addr_low;
            const uint32_t s_hi  = lp.attn_sink_t.base_addr_high;
            for (const auto& p : ce.k_cache_offs) {
                arc_wave_detail::write_u32_le(tpc_p + p.off_lo, k_lo);
                arc_wave_detail::write_u32_le(tpc_p + p.off_hi, k_hi);
            }
            for (const auto& p : ce.win_cache_offs) {
                arc_wave_detail::write_u32_le(tpc_p + p.off_lo, w_lo);
                arc_wave_detail::write_u32_le(tpc_p + p.off_hi, w_hi);
            }
            for (const auto& p : ce.out_offs) {
                arc_wave_detail::write_u32_le(tpc_p + p.off_lo, o_lo);
                arc_wave_detail::write_u32_le(tpc_p + p.off_hi, o_hi);
            }
            for (const auto& p : ce.sink_offs) {
                arc_wave_detail::write_u32_le(tpc_p + p.off_lo, s_lo);
                arc_wave_detail::write_u32_le(tpc_p + p.off_hi, s_hi);
            }
        }
        if (!ce.mme_img.empty()) {
            uint8_t* const mme_p = ce.mme_img.data();
            const int64_t  q_i64 = static_cast<int64_t>(lp.q_va);
            for (const auto& p : ce.qk_a_offs) {
                const uint64_t new_a = static_cast<uint64_t>(q_i64 + p.delta_from_q);
                arc_wave_detail::write_u32_le(mme_p + p.off_lo, static_cast<uint32_t>(new_a & 0xFFFFFFFFULL));
                arc_wave_detail::write_u32_le(mme_p + p.off_hi, static_cast<uint32_t>(new_a >> 32u));
            }
        }
        return true;
    }

    // Patches layer-specific VAs in-place into L2-cached `ce.tpc_img`/`ce.mme_img`, streams via
    // AVX-512/AVX2 non-temporal stores into `donor_ecb_ring`, flushes any pending H2D PDMA, and
    // submits asynchronously via `dev.launch_chain_async(ch)`.
    bool dispatch_donor_compiled_ecb(::ge::DirectScalCard& dev,
                                     const MmeAttnLayerPlan& lp,
                                     DonorCompiledEcb& ce,
                                     bool pending_h2d,
                                     uint64_t& h2d_tgt,
                                     std::string* err) {
        if (!ce.valid || !donor_ecb_ring.ensure_ready(dev) ||
            ce.owner_inst_id != dev.scal_instance_id() || ce.kernel_epoch != dev.kernel_epoch()) {
            return false;
        }
        const size_t   tpc_sz      = ce.tpc_img.size();
        const size_t   mme_sz      = ce.mme_img.size();
        const size_t   tpc_aligned = static_cast<size_t>(arc_wave_detail::align_up_256(tpc_sz));
        const uint32_t alloc_bytes = static_cast<uint32_t>(arc_wave_detail::align_up_256(tpc_aligned + mme_sz));
        if (alloc_bytes == 0u || alloc_bytes > donor_ecb_ring.ring_bytes / 2u) {
            return false;
        }
        if (!patch_donor_compiled_ecb_inplace(lp, ce)) return false;

        // Reserve contiguous 256B-aligned span in `host_shared` ring (16 MiB holds ~60-100 full layers).
        const auto res = donor_ecb_ring.ring.reserve(donor_ecb_ring.ring_bytes, alloc_bytes);
        if (res.wait_tgt != 0ULL) {
            if (!dev.wait_compute_cg(res.wait_tgt, 5000.0, err)) return false;
            donor_ecb_ring.ring.retire_up_to(res.wait_tgt);
        }

        const size_t slot_off = static_cast<size_t>(res.beg);
        if (tpc_sz > 0u) {
            arc_wave_detail::copy_ecb_template_fast(donor_ecb_ring.ring_host + slot_off,
                                                    ce.tpc_img.data(), tpc_sz, /*non_temporal=*/true);
        }
        if (mme_sz > 0u) {
            arc_wave_detail::copy_ecb_template_fast(donor_ecb_ring.ring_host + slot_off + tpc_aligned,
                                                    ce.mme_img.data(), mme_sz, /*non_temporal=*/true);
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);

        if (pending_h2d && h2d_tgt != 0ULL) {
            if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, h2d_tgt, 5000.0, err)) return false;
            h2d_tgt = 0ULL;
        }

        ::ge::PreparedChain ch{};
        ch.owner_scal         = dev.scal_handle();
        ch.owner_instance_id  = dev.scal_instance_id();
        ch.kernel_epoch       = dev.kernel_epoch();
        ch.op_count           = ce.op_count;
        ch.tpc_op_count       = ce.tpc_op_count;
        ch.mme_op_count       = ce.mme_op_count;
        ch.barrier_count      = ce.barrier_count;
        ch.mme_eb_emitted     = ce.mme_eb_emitted;
        ch.mme_eb_elided      = ce.mme_eb_elided;
        ch.mme_eb_deferred    = ce.mme_eb_deferred;
        ch.in_chain_sob_reset = true;
        if (tpc_sz > 0u) {
            ch.tpc_exec_dev_va    = donor_ecb_ring.ring_dev_va + slot_off;
            ch.tpc_dyn_core_addr  = donor_ecb_ring.ring_core_addr + static_cast<uint32_t>(slot_off);
            ch.tpc_stat_chunks    = ce.tpc_stat_chunks;
            ch.tpc_eng_off_chunks = ce.tpc_eng_off_chunks;
            ch.tpc_single_static  = ce.tpc_single_static;
            ch.tpc_image_bytes    = static_cast<uint32_t>(tpc_sz);
        }
        if (mme_sz > 0u) {
            ch.mme_exec_dev_va    = donor_ecb_ring.ring_dev_va + slot_off + tpc_aligned;
            ch.mme_dyn_core_addr  = donor_ecb_ring.ring_core_addr + static_cast<uint32_t>(slot_off + tpc_aligned);
            ch.mme_stat_chunks    = ce.mme_stat_chunks;
            ch.mme_eng_off_chunks = ce.mme_eng_off_chunks;
            ch.mme_single_static  = ce.mme_single_static;
            ch.mme_image_bytes    = static_cast<uint32_t>(mme_sz);
        }

        dev.reset_recipe_base_trackers();
        const bool ok = dev.launch_chain_async(ch, err);
        dev.reset_recipe_base_trackers();
        if (ok) {
            donor_ecb_ring.ring.commit(donor_ecb_ring.ring_bytes, res.beg, res.end, dev.last_async_chain_target());
        }
        return ok;
    }

    // Build or patch BF16 ping-pong ChainOpSpecs using donor template reuse
    // (`BANZ_DSV41_MME_ATTN_REUSE_DONOR_ECB=1`) and optional async reader pre-patching
    // (`BANZ_DSV41_MME_ATTN_ASYNC_LAUNCH=1`). Returns pointer to the ready ops vector.
    const std::vector<::ge::ChainOpSpec>* build_or_reuse_donor_ops(const MmeAttnPlanIndex& pi,
                                                                   const MmeAttnLayerPlan& lp,
                                                                   const TileMeta* run_metas,
                                                                   uint64_t run_slab_tag,
                                                                   size_t wi,
                                                                   uint32_t w_n,
                                                                   uint8_t mode_tag,
                                                                   uint32_t bq,
                                                                   uint32_t scr_bank,
                                                                   const DonorOpsEntry** out_donor_entry,
                                                                   uint64_t* out_donor_sig) {
        if (out_donor_entry != nullptr) *out_donor_entry = nullptr;
        if (out_donor_sig != nullptr) *out_donor_sig = 0ULL;
        if (!mme_attn_reuse_donor_ecb_on() || mode_tag != kMmeAttnModeBf16 || run_metas == nullptr ||
            run_slab_tag == 0ULL) {
            if (mode_tag == kMmeAttnModeBf16) {
                build_pingpong_ops(pi, lp, run_metas + wi, w_n, h_ops_scratch, bq);
            } else {
                build_pingpong_ops_fp8(pi, lp, run_metas + wi, w_n, mode_tag == kMmeAttnModeFp8Pv, h_ops_scratch, bq);
            }
            return &h_ops_scratch;
        }

        uint64_t dk1 = 0ULL, dk2 = 0ULL;
        compute_donor_keys(pi, lp, run_metas, run_slab_tag, wi, w_n, bq, scr_bank, dk1, dk2);
        if (out_donor_sig != nullptr) *out_donor_sig = dk1 ^ dk2;

        // Fast check: did background AsyncReaderPrep already pre-patch this layer's ops behind GPU compute?
        if (mme_attn_async_launch_on() && async_reader_prep &&
            async_reader_prep->try_take(lp.layer_idx, dk1 ^ dk2, h_ops_scratch)) {
            ++donor_ecb_hits;
            return &h_ops_scratch;
        }

        auto it = step_donor_ops.find(dk1);
        if (it != step_donor_ops.end() && it->second.key2 == dk2 &&
            it->second.scale_log2e_bits == lp.scale_log2e_bits && it->second.scr_bank == scr_bank) {
            DonorOpsEntry& ent = it->second;
            for (uint32_t oi : ent.gather_ops) {
                ent.ops[oi].tpc.tensors[0] = lp.k_cache_t;
                ent.ops[oi].tpc.tensors[1] = lp.win_cache_t;
            }
            for (const auto& qk : ent.qk_ops) {
                ent.ops[qk.first].mme_addr_a = lp.q_va + qk.second;
            }
            for (uint32_t oi : ent.merge_fin_ops) {
                ent.ops[oi].tpc.tensors[4] = lp.out_t;
                ent.ops[oi].tpc.tensors[6] = lp.attn_sink_t;
            }
            ++donor_ecb_hits;
            if (out_donor_entry != nullptr) *out_donor_entry = &ent;
            return &ent.ops;
        }

        DonorOpsEntry ent{};
        ent.key2             = dk2;
        ent.scale_log2e_bits = lp.scale_log2e_bits;
        ent.scr_bank         = scr_bank;
        build_pingpong_ops(pi, lp, run_metas + wi, w_n, ent.ops, bq);
        ent.gather_ops.reserve(w_n);
        ent.qk_ops.reserve(w_n);
        ent.merge_fin_ops.reserve(w_n);
        for (uint32_t oi = 0u; oi < static_cast<uint32_t>(ent.ops.size()); ++oi) {
            const auto& op = ent.ops[oi];
            if (op.engine_group == ::ge::kScalGroupTpc) {
                if (op.tpc.kernel_text_hbm_va == gather_va && op.tpc.tensors.size() >= 2u) {
                    ent.gather_ops.push_back(oi);
                } else if (op.tpc.kernel_text_hbm_va == merge_va && op.tpc.tensors.size() >= 7u &&
                           op.tpc.srfs.size() >= 2u && (op.tpc.srfs[1] & kPfFlagFinalize) != 0u) {
                    ent.merge_fin_ops.push_back(oi);
                }
            } else if (op.engine_group == ::ge::kScalGroupMme && op.mme_addr_a >= lp.q_va) {
                const uint64_t q_off = op.mme_addr_a - lp.q_va;
                const uint64_t q_lim = uint64_t(lp.rows) * kMmeAttnHq * kMmeAttnDim * 2ULL;
                if (q_off < q_lim) {
                    ent.qk_ops.emplace_back(oi, q_off);
                }
            }
        }
        auto ins = step_donor_ops.insert_or_assign(dk1, std::move(ent)).first;
        if (out_donor_entry != nullptr) *out_donor_entry = &ins->second;
        return &ins->second.ops;
    }

    // Schedules background pre-patching of upcoming reader layers in the same tile_group_id
    // while Gaudi executes the donor layer's attention + FFN (`BANZ_DSV41_MME_ATTN_ASYNC_LAUNCH=1`).
    void schedule_async_reader_prep(const MmeAttnPlanIndex& pi,
                                    int32_t donor_lid,
                                    uint64_t donor_sig,
                                    const DonorOpsEntry* donor_entry) {
        if (!mme_attn_async_launch_on() || donor_entry == nullptr || donor_sig == 0ULL ||
            donor_lid < 0 || donor_lid >= 128) {
            return;
        }
        const uint8_t tg = pi.tile_group_id[size_t(donor_lid)];
        if (tg == 0u) return;
        if (!async_reader_prep) async_reader_prep = std::make_unique<AsyncReaderPrep>();
        uint32_t queued = 0u;
        for (int32_t ol = donor_lid + 1; ol < 128 && queued < 4u; ++ol) {
            if (pi.layer_mask[size_t(ol)] == 0u || pi.tile_group_id[size_t(ol)] != tg) continue;
            auto it = pi.layers.find(ol);
            if (it == pi.layers.end()) continue;
            const MmeAttnLayerPlan& olp = it->second;
            const uint32_t o_bank = uint32_t(pi.owner_rank[size_t(ol)]) & 1u;
            if (o_bank != donor_entry->scr_bank || olp.scale_log2e_bits != donor_entry->scale_log2e_bits) continue;
            async_reader_prep->enqueue(ol, donor_sig, olp, *donor_entry);
            ++queued;
        }
    }

    // Shared-Prefix Swarm Cascade MME Attention (`BANZ_DSV41_CASCADE_PREFIX_ATTN=1`):
    // Returns:
    //    0 -> no qualifying multi-chunk shared prefix detected (caller takes exact existing fast path with 0 overhead)
    //    1 -> executed Cascade Prefix Pass (1x HBM prefix KV gather) + Unique-Suffix Pass + Exact LSE Merge
    //   -1 -> device error (`*err` populated)
    int try_run_cascade_layer(::ge::DirectScalCard& dev,
                              const MmeAttnPlanIndex& pi,
                              const MmeAttnLayerPlan& lp,
                              int32_t lid,
                              uint32_t eff_rows,
                              uint32_t bq,
                              const int32_t* seq_meta,
                              int32_t w,
                              bool all_comp_dense,
                              const int32_t* mask_ptr,
                              uint32_t mask_base_q,
                              uint32_t mask_end_q,
                              uint32_t rank,
                              std::string* err) {
        if (!cascade_prefix_attn_on() || !have_row_slots || seq_meta == nullptr || lp.block_tokens == 0u) {
            return 0;
        }
        const uint32_t n_qchunks = (eff_rows + bq - 1u) / bq;
        if (n_qchunks < 2u || n_qchunks > kMaxQChunks) {
            return 0;
        }

        // Collect unique active slots & their valid compressed block counts.
        const uint32_t min_sl  = cascade_min_slots();
        const uint32_t min_tok = cascade_min_tokens();
        std::unordered_map<int32_t, uint32_t> slot_min_comp;
        slot_min_comp.reserve(64u);
        for (uint32_t q = 0u; q < eff_rows; ++q) {
            const int32_t kvl = seq_meta[size_t(q) * 4u + 0u];
            const int32_t qp  = seq_meta[size_t(q) * 4u + 1u];
            const int32_t sl  = h_row_slots[q];
            if (qp < 0 || sl < 0 || kvl <= w) continue;
            const uint32_t comp_tok = static_cast<uint32_t>(kvl - w);
            auto it = slot_min_comp.find(sl);
            if (it == slot_min_comp.end()) {
                slot_min_comp.emplace(sl, comp_tok);
            } else if (comp_tok < it->second) {
                it->second = comp_tok;
            }
        }
        if (slot_min_comp.size() < min_sl) {
            return 0;
        }

        std::vector<SlotPrefixView> views;
        views.reserve(slot_min_comp.size());
        for (const auto& kv : slot_min_comp) {
            const uint64_t bkey = mix(lp.bt_va, static_cast<uint64_t>(uint32_t(kv.first)));
            auto bit = step_bt_rows.find(bkey);
            if (bit == step_bt_rows.end()) continue;
            const uint32_t full_blks = std::min<uint32_t>(lp.read_blocks, kv.second / lp.block_tokens);
            if (full_blks == 0u) continue;
            views.push_back(SlotPrefixView{kv.first, bit->second.data(), full_blks});
        }
        if (views.size() < min_sl) {
            return 0;
        }

        const CascadeBatchPlan plan = detect_shared_prefix_groups(
            views, lp.block_tokens, min_sl, min_tok, h_row_slots.data(), eff_rows);
        if (!plan.has_cascade()) {
            return 0;
        }

        // Determine which groups span >= 2 query chunks (where Pass 1 eliminates multi-chunk HBM re-reads).
        std::vector<std::vector<uint32_t>> grp_qcs(plan.groups.size());
        std::vector<uint8_t> grp_active(plan.groups.size(), 0u);
        uint32_t active_groups = 0u;
        for (size_t gi = 0u; gi < plan.groups.size(); ++gi) {
            std::array<uint8_t, kMaxQChunks> qc_seen{};
            for (uint32_t q : plan.groups[gi].row_indices) {
                const uint32_t qc = q / bq;
                if (qc < n_qchunks && qc_seen[qc] == 0u) {
                    qc_seen[qc] = 1u;
                    grp_qcs[gi].push_back(qc);
                }
            }
            if (grp_qcs[gi].size() >= 2u) {
                std::sort(grp_qcs[gi].begin(), grp_qcs[gi].end());
                grp_active[gi] = 1u;
                ++active_groups;
            }
        }
        if (active_groups == 0u) {
            return 0;
        }

        // Allocate lazy HBM cascade accumulators: per q_chunk `(O_acc[512, m_tile], ml_acc[2, m_tile])`.
        const uint32_t m_tile       = bq * kMmeAttnHq;
        const uint64_t oacc_stride  = detail::align_up_256(uint64_t(m_tile) * kMmeAttnDim * sizeof(float));
        const uint64_t mlacc_stride = detail::align_up_256(uint64_t(m_tile) * 2ULL * sizeof(float));
        const uint64_t chunk_stride = oacc_stride + mlacc_stride;
        if (!ensure_cascade_acc_hbm(dev, uint64_t(n_qchunks) * chunk_stride, err)) {
            return -1;
        }
        auto qc_oacc_va = [&](uint32_t qc) noexcept -> uint64_t {
            return cascade_acc_hbm.dev_va + uint64_t(qc) * chunk_stride;
        };
        auto qc_mlacc_va = [&](uint32_t qc) noexcept -> uint64_t {
            return cascade_acc_hbm.dev_va + uint64_t(qc) * chunk_stride + oacc_stride;
        };

        const uint32_t scr_bank   = (lid >= 0 && lid < 128) ? (uint32_t(pi.owner_rank[size_t(lid)]) & 1u) : 0u;
        const uint64_t scr_va     = hbm_scr[scr_bank].dev_va;
        const uint32_t tile_words = tile_words_for_bq(bq);
        const uint64_t slot_bytes = slot_bytes_for_bq(bq);
        const uint32_t max_slots  = max_slots_for_bq(bq);
        const bool     use128     = (bq > 64u);
        const uint64_t k0_va      = use128 ? sram128_k_va[0] : sram_k_va[0];
        const uint64_t s0_va      = use128 ? sram128_s_va[0] : sram_s_va[0];
        const uint64_t p0_va      = use128 ? sram128_p_va[0] : sram_p_va[0];
        const uint64_t o0_va      = use128 ? sram128_o_va[0] : sram_o_va[0];
        const uint64_t ml0_va     = use128 ? sram128_ml_va[0] : sram_ml_va[0];
        const uint64_t s_oacc_va  = use128 ? sram128_oacc_va : sram_oacc_va;
        const uint64_t s_mlacc_va = use128 ? sram128_mlacc_va : sram_mlacc_va;
        const uint32_t tpcs       = banz::kG2DefaultTpcCores;
        const uint32_t row_box    = (m_tile + tpcs - 1u) / tpcs;
        const auto     dum        = ::ge::make_tpc_tensor_2d(dummy_va, ::ge::kTpcDtFp32, 1u, 1u);
        const auto     o_t        = ::ge::make_tpc_tensor_2d(o0_va, ::ge::kTpcDtFp32, kMmeAttnDim, m_tile);
        const auto     mlt_t      = ::ge::make_tpc_tensor_2d(ml0_va, ::ge::kTpcDtFp32, 4u, m_tile);
        const bool     coarse_small_bk = (lp.rows > bq && lp.rows < 256u) && mme_attn_small_coarse_bk_on();

        // Invalidate non-cascade HBM scratch tracking because cascade writes custom slot layouts.
        last_hbm_scr_metas[scr_bank] = nullptr;
        last_hbm_scr_tag[scr_bank]   = 0ULL;
        last_hbm_scr_cnt[scr_bank]   = 0u;

        std::vector<uint32_t> stage_buf;
        uint32_t stage_slots = 0u;
        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(1024u);

        auto alloc_stage_slot = [&]() -> uint32_t {
            const uint32_t sl = stage_slots++;
            const size_t need = size_t(stage_slots) * tile_words;
            if (stage_buf.size() < need) stage_buf.resize(need);
            uint32_t* p = stage_buf.data() + size_t(sl) * tile_words;
            std::memset(p + 1024u, 0xFF, kMmeAttnBk * sizeof(uint32_t));
            std::memset(p + 2048u, 0x00, bq * kMmeAttnMaskW * sizeof(uint32_t));
            return sl;
        };

        auto flush_cascade_chain = [&](bool is_final_layer_submit) -> bool {
            if (ops.empty()) return true;
            {
                const auto sw = dev.query_sram_window();
                const uint64_t se = sw.has_value() ? (sw->base + sw->bytes) : 0ULL;
                for (size_t oi = 0u; oi < ops.size(); ++oi) {
                    const auto& o = ops[oi];
                    if (o.engine_group == ::ge::kScalGroupMme) {
                        auto chk = [&](uint64_t va) noexcept {
                            return va == 0ULL || (va >= 0x1001000000000000ULL && va < 0x1001040000000000ULL) ||
                                   (sw.has_value() && va >= se && va < 0x1001600000000000ULL);
                        };
                        if (chk(o.mme_addr_a) || chk(o.mme_addr_b) || chk(o.mme_addr_c)) {
                            std::fprintf(stderr,
                                         "[VA_GUARD] mme_attn li=%d MME op[%zu/%zu] bad VA: A=0x%llx B=0x%llx C=0x%llx se=0x%llx\n",
                                         lp.layer_idx, oi, ops.size(), (unsigned long long)o.mme_addr_a,
                                         (unsigned long long)o.mme_addr_b, (unsigned long long)o.mme_addr_c,
                                         (unsigned long long)se);
                            std::fflush(stderr);
                            if (err != nullptr) *err = "mme_attn VA_GUARD rejected bad MME VA";
                            return false;
                        }
                    }
                }
            }
            if (hbm_scr_tgt[scr_bank] != 0ULL) {
                if (!dev.wait_compute_cg(hbm_scr_tgt[scr_bank], 5000.0, err)) return false;
                hbm_scr_tgt[scr_bank] = 0ULL;
            }
            if (stage_slots > 0u) {
                if (!CompactMoeCache::copy_h2d(dev, scr_va, stage_buf.data(),
                                               size_t(stage_slots) * slot_bytes, err)) {
                    return false;
                }
            }
            ::ge::ChainBuildOptions tmp_opts = mme_attn_chain_opts();
            if (mme_attn_temp_fast_on() && compact_moe_temp_ecb_fast_compile_on()) {
                tmp_opts.enable_qman_delta_compaction = false;
            }
            bool ok = false;
            if (dev.has_async_chain()) {
                ok = dev.launch_temp_chain_async(ops, tmp_opts, err, 5000.0);
                if (ok) {
                    hbm_scr_tgt[scr_bank] = dev.last_async_chain_target();
                    pending_async_attn    = true;
                    if (!is_final_layer_submit && stage_slots > (max_slots / 2u)) {
                        // Next flush will wait on hbm_scr_tgt[scr_bank] before overwriting scratch.
                    }
                }
            } else {
                ok = dev.launch_temp_chain_sync(ops, tmp_opts, err, 5000.0);
                pending_async_attn    = false;
                hbm_scr_tgt[scr_bank] = 0ULL;
            }
            ops.clear();
            stage_slots = 0u;
            return ok;
        };

        auto append_gather_op = [&](uint32_t kv_slot, uint32_t bk, ::ge::ChainBarrierMode wait_m) {
            const uint64_t sbase = scr_va + uint64_t(kv_slot) * slot_bytes;
            ::ge::ChainOpSpec op{};
            reset_chain_op_inplace(op);
            op.engine_group           = ::ge::kScalGroupTpc;
            op.wait_before            = wait_m;
            op.tpc.kernel_text_hbm_va = gather_va;
            op.tpc.code_hash          = gather_hash;
            op.tpc.small_vlm          = gather_sv;
            op.tpc.grid_size[0]       = bk;
            op.tpc.grid_size[1]       = 1u;
            op.tpc.box_size[0]        = (bk + tpcs - 1u) / tpcs;
            op.tpc.box_size[1]        = 1u;
            op.tpc.tensors.assign({lp.k_cache_t, lp.win_cache_t,
                                   ::ge::make_tpc_tensor_2d(sbase, ::ge::kTpcDtInt32, bk, 1u),
                                   ::ge::make_tpc_tensor_2d(sbase + 4096ULL, ::ge::kTpcDtInt32, bk, 1u),
                                   ::ge::make_tpc_tensor_2d(k0_va, ::ge::kTpcDtBf16, kMmeAttnDim, bk)});
            op.tpc.srfs.assign({bk, 0u});
            ops.push_back(std::move(op));
        };

        auto append_q_tile_ops = [&](uint32_t qc, uint32_t mask_slot, uint32_t bk, uint64_t oacc_va_cur,
                                     uint64_t mlacc_va_cur, bool rst, bool fin) {
            const uint32_t q_start = qc * bq;
            const uint64_t mbase   = scr_va + uint64_t(mask_slot) * slot_bytes + 8192ULL;
            const uint32_t mf      = (rst ? kPfFlagResetAcc : 0u) | (fin ? (kPfFlagFinalize | kPfFlagSink) : 0u);

            // MME QK^T
            {
                ::ge::ChainOpSpec op{};
                reset_chain_op_inplace(op);
                op.engine_group = ::ge::kScalGroupMme;
                op.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
                op.mme_tmpl     = &pi.qk_tmpl_for(bq, bk);
                op.mme_addr_a   = lp.q_va + uint64_t(q_start) * kMmeAttnHq * kMmeAttnDim * 2ULL;
                op.mme_addr_b   = k0_va;
                op.mme_addr_c   = s0_va;
                CompactMoeCache::stamp_compact_mme_footprint(op);
                ops.push_back(std::move(op));
            }
            // TPC Sparse Softmax
            {
                ::ge::ChainOpSpec op{};
                reset_chain_op_inplace(op);
                op.engine_group           = ::ge::kScalGroupTpc;
                op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
                op.tpc.kernel_text_hbm_va = softmax_va;
                op.tpc.code_hash          = softmax_hash;
                op.tpc.small_vlm          = softmax_sv;
                op.tpc.grid_size[0]       = m_tile;
                op.tpc.grid_size[1]       = 1u;
                op.tpc.box_size[0]        = row_box;
                op.tpc.box_size[1]        = 1u;
                op.tpc.tensors.assign({::ge::make_tpc_tensor_2d(s0_va, ::ge::kTpcDtFp32, bk, m_tile),
                                       ::ge::make_tpc_tensor_2d(mbase, ::ge::kTpcDtUint32, kMmeAttnMaskW, bq),
                                       ::ge::make_tpc_tensor_2d(p0_va, ::ge::kTpcDtBf16, bk, m_tile),
                                       mlt_t});
                op.tpc.srfs.assign({bk, 0u, 0u, bq, bk, 0u, kMmeAttnHq, 0u, lp.scale_log2e_bits});
                ops.push_back(std::move(op));
            }
            // MME PV
            {
                ::ge::ChainOpSpec op{};
                reset_chain_op_inplace(op);
                op.engine_group = ::ge::kScalGroupMme;
                op.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
                op.mme_tmpl     = &pi.pv_tmpl_for(bq, bk);
                op.mme_addr_a   = p0_va;
                op.mme_addr_b   = k0_va;
                op.mme_addr_c   = o0_va;
                CompactMoeCache::stamp_compact_mme_footprint(op);
                ops.push_back(std::move(op));
            }
            // TPC Mode 3 Online LSE Merge / Finalize
            {
                ::ge::ChainOpSpec op{};
                reset_chain_op_inplace(op);
                op.engine_group           = ::ge::kScalGroupTpc;
                op.wait_before            = ::ge::ChainBarrierMode::kWaitMme;
                op.tpc.kernel_text_hbm_va = merge_va;
                op.tpc.code_hash          = merge_hash;
                op.tpc.small_vlm          = merge_sv;
                op.tpc.grid_size[0]       = m_tile;
                op.tpc.grid_size[1]       = 1u;
                op.tpc.box_size[0]        = row_box;
                op.tpc.box_size[1]        = 1u;
                op.tpc.tensors.assign({o_t, mlt_t,
                                       ::ge::make_tpc_tensor_2d(oacc_va_cur, ::ge::kTpcDtFp32, kMmeAttnDim, m_tile),
                                       ::ge::make_tpc_tensor_2d(mlacc_va_cur, ::ge::kTpcDtFp32, 2u, m_tile),
                                       fin ? lp.out_t : dum, dum, fin ? lp.attn_sink_t : dum, dum});
                op.tpc.srfs.assign({3u, mf, 0u, 0u, kMmeAttnHq, q_start, 0u, lp.rows, 0u, 0u, 0u, 0u, 0u});
                ops.push_back(std::move(op));
            }
        };

        // -------------------------------------------------------------------
        // PASS 1: Shared-Prefix Batched MME Pass (reads prefix KV 1x from HBM!)
        // -------------------------------------------------------------------
        std::array<uint8_t, kMaxQChunks> qc_has_prefix{};
        const uint32_t bt_tok = lp.block_tokens;
        for (size_t gi = 0u; gi < plan.groups.size(); ++gi) {
            if (grp_active[gi] == 0u) continue;
            const auto& grp           = plan.groups[gi];
            const auto& qcs           = grp_qcs[gi];
            const uint32_t n_pre_tiles = (grp.shared_tokens + kMmeAttnBk - 1u) / kMmeAttnBk;
            cascade_prefix_gathers_saved += uint64_t(n_pre_tiles) * uint64_t(qcs.size() - 1u);

            for (uint32_t pt = 0u; pt < n_pre_tiles; ++pt) {
                const uint32_t need_slots = static_cast<uint32_t>(qcs.size());
                const uint32_t need_ops   = 1u + 4u * static_cast<uint32_t>(qcs.size());
                if ((stage_slots + need_slots) > max_slots || (!ops.empty() && (ops.size() + need_ops) > 1024u)) {
                    if (!flush_cascade_chain(false)) return -1;
                }
                const uint32_t ci_base = pt * kMmeAttnBk;
                const uint32_t u_tile  = std::min<uint32_t>(kMmeAttnBk, grp.shared_tokens - ci_base);
                const uint32_t bk      = mme_attn_pick_tail_bk(u_tile, coarse_small_bk);

                // Stage shared prefix (u_pb, u_sl) ONCE in the first q_chunk's slot.
                const uint32_t kv_slot = alloc_stage_slot();
                uint32_t* const kv_p   = stage_buf.data() + size_t(kv_slot) * tile_words;
                for (uint32_t loc = 0u; loc < u_tile; ++loc) {
                    const uint32_t ci = ci_base + loc;
                    const uint32_t lb = ci / bt_tok;
                    const uint32_t sl = ci % bt_tok;
                    kv_p[loc]         = static_cast<uint32_t>(grp.phys_blocks[lb]);
                    kv_p[1024u + loc] = sl;
                }

                append_gather_op(kv_slot, bk,
                                 ops.empty() ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitAll);

                for (size_t qi = 0u; qi < qcs.size(); ++qi) {
                    const uint32_t qc    = qcs[qi];
                    const uint32_t mslot = (qi == 0u) ? kv_slot : alloc_stage_slot();
                    uint32_t* const mp   = stage_buf.data() + size_t(mslot) * tile_words + 2048u;
                    const uint32_t q0    = qc * bq;
                    const uint32_t q1    = std::min(q0 + bq, eff_rows);
                    for (uint32_t q = q0; q < q1; ++q) {
                        if (plan.row_to_group[q] != static_cast<int32_t>(gi)) continue;
                        const int32_t kvl = seq_meta[size_t(q) * 4u + 0u];
                        const int32_t qp  = seq_meta[size_t(q) * 4u + 1u];
                        const int32_t sc  = std::min<int32_t>(seq_meta[size_t(q) * 4u + 3u],
                                                              static_cast<int32_t>(lp.list_width));
                        if (qp < 0 || sc <= w || kvl <= w) continue;
                        uint32_t* const row_m = mp + size_t(q - q0) * kMmeAttnMaskW;
                        if (all_comp_dense) {
                            const uint32_t avail_ci = static_cast<uint32_t>(kvl - w);
                            if (avail_ci > ci_base) {
                                const uint32_t cnt_b = std::min<uint32_t>(u_tile, avail_ci - ci_base);
                                for (uint32_t loc = 0u; loc < cnt_b; ++loc) {
                                    row_m[loc >> 5u] |= (1u << (loc & 31u));
                                }
                            }
                        } else if (mask_ptr != nullptr && q >= mask_base_q && q < mask_end_q) {
                            const int32_t* lst = mask_ptr + size_t(q - mask_base_q) * lp.list_width;
                            for (int32_t s = w; s < sc; ++s) {
                                const int32_t e = lst[s];
                                if (w > 0 && e < 0) break;
                                if (e < w || e >= kvl) continue;
                                const uint32_t ci = static_cast<uint32_t>(e - w);
                                if (ci >= ci_base && ci < (ci_base + u_tile)) {
                                    const uint32_t loc = ci - ci_base;
                                    row_m[loc >> 5u] |= (1u << (loc & 31u));
                                }
                            }
                        }
                    }
                    const bool rst = (qc_has_prefix[qc] == 0u);
                    append_q_tile_ops(qc, mslot, bk, qc_oacc_va(qc), qc_mlacc_va(qc), rst, false);
                    qc_has_prefix[qc] = 1u;
                }
            }
        }

        // -------------------------------------------------------------------
        // PASS 2 + PASS 3: Unique-Suffix Pass + Exact LSE Merge & Finalize
        // -------------------------------------------------------------------
        const int32_t rr   = static_cast<int32_t>(lp.ring_rows);
        const int32_t rs   = static_cast<int32_t>(lp.ring_slots);
        const int32_t n_cb = static_cast<int32_t>(lp.num_cache_blocks);
        const int32_t rb   = static_cast<int32_t>(lp.read_blocks);
        const int32_t bt_i = static_cast<int32_t>(lp.block_tokens);

        struct SufTile {
            uint32_t slot = 0u;
            uint32_t bk   = kMmeAttnBk;
        };
        std::vector<SufTile> suf_tiles;
        suf_tiles.reserve(32u);

        for (uint32_t qc = 0u; qc < n_qchunks; ++qc) {
            suf_tiles.clear();
            reset_ht();
            uint32_t u_tot = 0u;
            const uint32_t q0 = qc * bq;
            const uint32_t q1 = std::min(q0 + bq, eff_rows);

            // Reserve space if scratch is nearly full before building this q_chunk's suffix tiles.
            if (stage_slots + 32u > max_slots || (!ops.empty() && ops.size() > 900u)) {
                if (!flush_cascade_chain(false)) return -1;
            }

            for (uint32_t q = q0; q < q1; ++q) {
                const uint32_t ql     = q - q0;
                const int32_t  kvl    = seq_meta[size_t(q) * 4u + 0u];
                const int32_t  q_pos  = seq_meta[size_t(q) * 4u + 1u];
                const int32_t  sc     = std::min<int32_t>(seq_meta[size_t(q) * 4u + 3u],
                                                          static_cast<int32_t>(lp.list_width));
                const int32_t  slot   = h_row_slots[q];
                if (q_pos < 0 || sc <= 0 || kvl <= 0) continue;

                const int32_t gi = plan.row_to_group[q];
                const int32_t skip_ci_end =
                    (gi >= 0 && grp_active[static_cast<size_t>(gi)] != 0u)
                        ? static_cast<int32_t>(plan.groups[static_cast<size_t>(gi)].shared_tokens)
                        : 0;

                const int32_t qw     = (w > 0) ? (q_pos % w) : 0;
                const int32_t qr     = (w > 0) ? (q_pos % rr) : 0;
                const int32_t oldest = (w > 0) ? (qw + 1) : 0;
                const int32_t rslot  = (w > 0 && slot >= 0 && slot < rs) ? slot : -1;
                const int32_t* bt_row = nullptr;
                if (slot >= 0) {
                    const uint64_t bkey = mix(lp.bt_va, static_cast<uint64_t>(uint32_t(slot)));
                    auto bit = step_bt_rows.find(bkey);
                    if (bit != step_bt_rows.end()) bt_row = bit->second.data();
                }
                const int32_t* lst = (mask_ptr != nullptr && q >= mask_base_q && q < mask_end_q)
                                         ? (mask_ptr + size_t(q - mask_base_q) * lp.list_width)
                                         : nullptr;

                for (int32_t s = 0; s < sc; ++s) {
                    int32_t e = -1;
                    if (s < w) {
                        int32_t cand = oldest + s;
                        if (cand >= w) cand -= w;
                        e = (cand > q_pos) ? -1 : cand;
                    } else if (all_comp_dense) {
                        e = (s < kvl) ? s : -1;
                    } else if (lst != nullptr) {
                        e = lst[s];
                        if (w > 0 && e < 0) break;
                    }
                    if (e < 0 || e >= kvl) continue;

                    int32_t pb = 0, sl = -1;
                    if (e < w) {
                        if (e <= q_pos && rslot >= 0) {
                            int32_t back = qw - e;
                            if (back < 0) back += w;
                            int32_t row = qr - back;
                            if (row < 0) row += rr;
                            pb = ~rslot;
                            sl = row;
                        }
                    } else {
                        const int32_t ci = e - w;
                        if (ci < skip_ci_end) continue; // Already computed in Pass 1 Shared-Prefix Batched MME!
                        const int32_t lb = ci / bt_i;
                        if (lb < rb && bt_row != nullptr) {
                            const int32_t phys = bt_row[lb];
                            if (phys >= 0 && phys < n_cb) {
                                pb = phys;
                                sl = ci % bt_i;
                            }
                        }
                    }
                    if (sl < 0) continue;

                    const uint64_t pkey = (static_cast<uint64_t>(static_cast<uint32_t>(pb)) << 32u) |
                                          static_cast<uint64_t>(static_cast<uint32_t>(sl));
                    uint32_t uid = 0u;
                    const bool added = ht_find_or_insert(pkey, u_tot, uid);
                    const uint32_t ti  = uid >> 10u;
                    const uint32_t loc = uid & 1023u;
                    while (suf_tiles.size() <= ti) {
                        if (stage_slots >= max_slots) {
                            // Fail-closed flush only safe before emitting ops for this qc; cap handles >512K suffix.
                            return 0;
                        }
                        suf_tiles.push_back(SufTile{alloc_stage_slot(), kMmeAttnBk});
                    }
                    uint32_t* const tp = stage_buf.data() + size_t(suf_tiles[ti].slot) * tile_words;
                    if (added) {
                        ++u_tot;
                        tp[loc]         = static_cast<uint32_t>(pb);
                        tp[1024u + loc] = static_cast<uint32_t>(sl);
                    }
                    tp[2048u + ql * kMmeAttnMaskW + (loc >> 5u)] |= (1u << (loc & 31u));
                }
            }

            if (suf_tiles.empty()) {
                // Empty suffix (all attended keys came from shared prefix): emit 1 empty tile so
                // Mode 3 merge finalizes cascade_acc[qc] with PF_FLAG_SINK into BF16 lp.out_t.
                if (stage_slots >= max_slots) {
                    if (!flush_cascade_chain(false)) return -1;
                }
                suf_tiles.push_back(SufTile{alloc_stage_slot(), 128u});
            } else {
                const uint32_t last_ti = static_cast<uint32_t>(suf_tiles.size() - 1u);
                const uint32_t u_tail  = (u_tot > last_ti * kMmeAttnBk) ? (u_tot - last_ti * kMmeAttnBk) : 0u;
                suf_tiles[last_ti].bk  = mme_attn_pick_tail_bk(u_tail, coarse_small_bk);
            }

            const bool has_pre       = (qc_has_prefix[qc] != 0u);
            const uint64_t oacc_cur  = has_pre ? qc_oacc_va(qc) : s_oacc_va;
            const uint64_t mlacc_cur = has_pre ? qc_mlacc_va(qc) : s_mlacc_va;
            for (size_t ti = 0u; ti < suf_tiles.size(); ++ti) {
                const bool rst = (!has_pre) && (ti == 0u);
                const bool fin = (ti + 1u == suf_tiles.size());
                append_gather_op(suf_tiles[ti].slot, suf_tiles[ti].bk,
                                 ops.empty() ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitAll);
                append_q_tile_ops(qc, suf_tiles[ti].slot, suf_tiles[ti].bk, oacc_cur, mlacc_cur, rst, fin);
            }
        }

        if (!flush_cascade_chain(true)) return -1;
        ++cascade_hits;
        if (!logged_cascade_active && rank == 0u) {
            logged_cascade_active = true;
            std::fprintf(stderr,
                         "[INFO] dsv41 cascade_prefix_attn: active (rows=%u, bq=%u, groups=%zu, "
                         "top_shared_tok=%u, saved_kv_tok=%llu, cascade_tpc=%d)\n",
                         eff_rows, bq, plan.groups.size(),
                         plan.groups.empty() ? 0u : plan.groups[0].shared_tokens,
                         static_cast<unsigned long long>(plan.total_saved_kv_tokens),
                         cascade_merge_va != 0ULL ? 1 : 0);
        }
        return 1;
    }

    bool run_layer(::ge::DirectScalCard& dev, const MmeAttnPlanIndex& pi, int32_t lid, uint32_t active_rows,
                   std::string* err, const void* crew_key = nullptr, uint32_t rank = 0u, uint32_t world = 1u,
                   bool prior_async = false) {
        if (prior_async) pending_async_attn = true;
        static const bool prof_on = []() { const char* v = std::getenv("BANZ_DSV41_PROF_STEP"); return v && v[0] == '1'; }();
        static thread_local double ma_wait = 0, ma_d2h = 0, ma_sh_wait = 0, ma_build = 0, ma_h2d = 0, ma_launch = 0;
        static thread_local uint64_t ma_ntiles = 0, ma_max_u = 0, ma_qchunks = 0, ma_hits = 0, ma_miss = 0, ma_fast = 0, ma_sub = 0;
        if (prof_on && lid == 0) {
            ma_wait = ma_d2h = ma_sh_wait = ma_build = ma_h2d = ma_launch = 0;
            ma_ntiles = ma_max_u = ma_qchunks = ma_hits = ma_miss = ma_fast = ma_sub = 0;
        }
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms  = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

        const MmeAttnLayerPlan& lp = pi.layers.at(lid);
        uint32_t bq             = pi.bq;
        const uint32_t eff_rows = std::min(active_rows, lp.rows);
        if (eff_rows == 0u) return true;
        bool cascade_eligible_step = false;
        if (cascade_prefix_attn_on() && have_row_slots && eff_rows > bq && eff_rows >= cascade_min_slots()) {
            const uint32_t min_sl = cascade_min_slots();
            std::array<int32_t, 64> seen_sl{};
            uint32_t n_seen = 0u;
            for (uint32_t q = 0u; q < eff_rows && n_seen < min_sl; ++q) {
                const int32_t sl = h_row_slots[q];
                if (sl < 0) continue;
                bool dup = false;
                for (uint32_t k = 0u; k < n_seen; ++k) {
                    if (seen_sl[k] == sl) { dup = true; break; }
                }
                if (!dup && n_seen < seen_sl.size()) seen_sl[n_seen++] = sl;
            }
            cascade_eligible_step = (n_seen >= min_sl);
        }
        const bool use_shared =
            !cascade_eligible_step && shared_mme_attn_on() && crew_key != nullptr && world > 1u && lid >= 0 && lid < 128;
        const uint32_t owner_rank = use_shared ? (uint32_t(pi.owner_rank[size_t(lid)]) % world) : rank;

        auto t_d0 = prof_on ? now() : std::chrono::steady_clock::time_point{};
        bool layer_drained_gpu = false;
        const TileMeta*                                run_metas    = nullptr;
        size_t                                         run_cnt      = 0u;
        std::array<const uint32_t*, kMaxSharedSlabs>   run_slabs{};
        uint64_t                                       run_slab_tag = 0ULL;
        std::shared_ptr<const SharedLayerTiles> shared_sp;

        bool shard_mode = false;
        uint32_t shard_qcb = 0u;
        uint32_t shard_qce = 0u;
        bool           scanned_seq_meta = false;
        const int32_t* scanned_sm_ptr   = nullptr;
        bool           sc_needs_bt      = false;
        int32_t        sc_max_kvl       = 0;
        int32_t        sc_max_cc        = 0;
        uint32_t       sc_first_bt      = eff_rows;
        uint32_t       sc_last_bt       = 0u;
        bool           sc_dense         = false;

        if (use_shared) {
            if (step_local_shared[size_t(lid)]) {
                shared_sp = step_local_shared[size_t(lid)];
            } else {
                auto st = SharedMmeAttnState::for_crew(crew_key);
                st->clear_stale_if_new_step(step_gen);
                // First check if already published by an earlier layer's broadcast (zero wait).
                {
                    const std::lock_guard<std::mutex> lk(st->mu);
                    if (st->layer_gen[size_t(lid)] == step_gen && st->layer_failed[size_t(lid)] == 0u &&
                        st->layers[size_t(lid)] != nullptr) {
                        shared_sp = st->layers[size_t(lid)];
                        for (int32_t ol = 0; ol < 128; ++ol) {
                            if (pi.layer_mask[size_t(ol)] != 0u &&
                                st->layer_gen[size_t(ol)] == step_gen &&
                                st->layer_failed[size_t(ol)] == 0u &&
                                st->layers[size_t(ol)] != nullptr) {
                                step_local_shared[size_t(ol)] = st->layers[size_t(ol)];
                            }
                        }
                    }
                }
                // Check if all `world` ranks can cooperatively shard D2H + build on this sparse source layer
                // (4x PCIe D2H bandwidth, 0 slab memcpy, zero idle ranks waiting on a single static owner).
                // Single-pass scan also feeds the build path below (no duplicate O(eff_rows) pass).
                if (!shared_sp && mme_attn_shard_build_on() && world <= kMaxShardRanks &&
                    eff_rows >= 64u && have_row_slots && lp.mask_va != 0ULL && lp.sliding_window > 0u) {
                    auto hm_chk = host_seq_meta.find(lp.seq_meta_va);
                    if (hm_chk != host_seq_meta.end() && hm_chk->second.ints >= size_t(eff_rows) * 4u) {
                        const int32_t* sm = hm_chk->second.ptr;
                        const int32_t  w_chk = static_cast<int32_t>(lp.sliding_window);
                        bool chk_needs_bt = false;
                        int32_t chk_max_kvl = 0;
                        int32_t chk_max_cc  = 0;
                        uint32_t chk_first_bt = eff_rows;
                        uint32_t chk_last_bt  = 0u;
                        bool chk_dense = mme_attn_dense_comp_fast_on() && lp.has_oncard_dense_emit && w_chk > 0;
                        const bool r_p2 = (lp.idx_ratio > 0u) && ((lp.idx_ratio & (lp.idx_ratio - 1u)) == 0u);
                        uint32_t r_sh = 0u;
                        if (r_p2) { while ((1u << r_sh) < lp.idx_ratio) ++r_sh; }
                        for (uint32_t q = 0u; q < eff_rows; ++q) {
                            const int32_t kvl = sm[size_t(q) * 4u + 0u];
                            const int32_t qp  = sm[size_t(q) * 4u + 1u];
                            if (kvl > chk_max_kvl) chk_max_kvl = kvl;
                            if (kvl > w_chk) {
                                chk_needs_bt = true;
                                if (qp >= 0) {
                                    if (q < chk_first_bt) chk_first_bt = q;
                                    chk_last_bt = q;
                                    const int32_t c_cnt = kvl - w_chk;
                                    if (c_cnt > chk_max_cc) chk_max_cc = c_cnt;
                                    if (chk_dense) {
                                        const int32_t sc = std::min<int32_t>(sm[size_t(q) * 4u + 3u],
                                                                             static_cast<int32_t>(lp.list_width));
                                        const int32_t c_pos = r_p2 ? ((qp + 1) >> r_sh)
                                                                   : ((qp + 1) / static_cast<int32_t>(lp.idx_ratio));
                                        if (c_cnt != c_pos ||
                                            c_cnt > static_cast<int32_t>(lp.idx_topk) ||
                                            c_cnt > (sc - w_chk) ||
                                            c_cnt > static_cast<int32_t>(lp.idx_full_slots)) {
                                            chk_dense = false;
                                        } else if (lp.idx_use_cand) {
                                            const uint32_t nb = (static_cast<uint32_t>(c_cnt) + 7u) / 8u;
                                            if (nb > lp.idx_cand_mc || (nb * 8u) > lp.idx_full_slots ||
                                                static_cast<uint32_t>(c_cnt) > lp.idx_cand_src_slots) {
                                                chk_dense = false;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (!chk_needs_bt || chk_first_bt >= eff_rows) chk_dense = false;
                        scanned_seq_meta = true;
                        scanned_sm_ptr   = sm;
                        sc_needs_bt      = chk_needs_bt;
                        sc_max_kvl       = chk_max_kvl;
                        sc_max_cc        = chk_max_cc;
                        sc_first_bt      = chk_first_bt;
                        sc_last_bt       = chk_last_bt;
                        sc_dense         = chk_dense;
                        uint32_t chk_bq = bq;
                        if (pi.deep_usable && lp.rows >= 256u && mme_attn_bq_override() == 0u &&
                            chk_max_kvl >= static_cast<int32_t>(mme_attn_deep_kv_min())) {
                            chk_bq = pi.deep_bq;
                        }
                        const uint32_t chk_nqc = (eff_rows + chk_bq - 1u) / chk_bq;
                        if (chk_needs_bt && !chk_dense && chk_first_bt < eff_rows &&
                            chk_nqc >= std::max<uint32_t>(world, 4u) && chk_nqc <= kMaxQChunks) {
                            // Deterministic work-weighted contiguous q_chunk partition across `world` ranks
                            // so causal/mixed-length batches balance both PCIe D2H and CPU tile build evenly.
                            std::array<uint64_t, kMaxQChunks + 1u> pref{};
                            for (uint32_t qc = 0u; qc < chk_nqc; ++qc) {
                                const uint32_t q0 = qc * chk_bq;
                                const uint32_t q1 = std::min(q0 + chk_bq, eff_rows);
                                uint64_t w_qc = 1ULL;
                                for (uint32_t q = q0; q < q1; ++q) {
                                    const int32_t kvl = sm[size_t(q) * 4u + 0u];
                                    const int32_t qp  = sm[size_t(q) * 4u + 1u];
                                    if (qp >= 0 && kvl > w_chk) {
                                        const int32_t sc = std::min<int32_t>(sm[size_t(q) * 4u + 3u],
                                                                             static_cast<int32_t>(lp.list_width));
                                        const int32_t ce = std::min(sc, kvl) - w_chk;
                                        if (ce > 0) w_qc += static_cast<uint64_t>(ce);
                                    }
                                }
                                pref[qc + 1u] = pref[qc] + w_qc;
                            }
                            const uint64_t tot_w = pref[chk_nqc];
                            std::array<uint32_t, kMaxShardRanks + 1u> cuts{};
                            cuts[0] = 0u;
                            cuts[world] = chk_nqc;
                            for (uint32_t r = 1u; r < world; ++r) {
                                const uint64_t tgt = (tot_w * uint64_t(r)) / uint64_t(world);
                                const uint32_t lo  = cuts[r - 1u] + 1u;
                                const uint32_t hi  = chk_nqc - (world - r);
                                uint32_t best_qc   = lo;
                                uint64_t best_diff = (pref[lo] >= tgt) ? (pref[lo] - tgt) : (tgt - pref[lo]);
                                for (uint32_t qc = lo + 1u; qc <= hi; ++qc) {
                                    const uint64_t diff = (pref[qc] >= tgt) ? (pref[qc] - tgt) : (tgt - pref[qc]);
                                    if (diff < best_diff) {
                                        best_diff = diff;
                                        best_qc   = qc;
                                    }
                                }
                                cuts[r] = best_qc;
                            }
                            shard_mode = true;
                            shard_qcb  = cuts[rank];
                            shard_qce  = cuts[rank + 1u];
                        }
                    }
                }
                if (!shared_sp && !shard_mode && rank != owner_rank) {
                    std::unique_lock<std::mutex> lk(st->mu);
                    if (st->layer_gen[size_t(lid)] != step_gen) layer_drained_gpu = true;
                    if (st->cv.wait_for(lk, std::chrono::seconds(10), [&] { return st->layer_gen[size_t(lid)] == step_gen; })) {
                        if (st->layer_failed[size_t(lid)] == 0u) {
                            shared_sp = st->layers[size_t(lid)];
                            if (shared_sp) {
                                for (int32_t ol = 0; ol < 128; ++ol) {
                                    if (pi.layer_mask[size_t(ol)] != 0u &&
                                        st->layer_gen[size_t(ol)] == step_gen &&
                                        st->layer_failed[size_t(ol)] == 0u &&
                                        st->layers[size_t(ol)] != nullptr) {
                                        step_local_shared[size_t(ol)] = st->layers[size_t(ol)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (shared_sp) {
            if (shared_sp->bq != 0u) bq = shared_sp->bq;
            auto t_b1 = prof_on ? now() : t_d0;
            if (prof_on) {
                ma_sh_wait += ms(t_d0, t_b1);
                ma_qchunks += (eff_rows + bq - 1u) / bq;
                ma_ntiles += shared_sp->metas.size();
                if (shared_sp->max_u > ma_max_u) ma_max_u = shared_sp->max_u;
                ++ma_hits;
            }
            run_metas    = shared_sp->metas.data();
            run_cnt      = shared_sp->metas.size();
            for (size_t s = 0u; s < kMaxSharedSlabs; ++s) run_slabs[s] = shared_sp->slab_ptr(s);
            run_slab_tag = shared_sp->built_tag;
        } else {
        struct SharedFailGuard {
            std::shared_ptr<SharedMmeAttnState> st;
            int32_t                             lid = -1;
            uint64_t                            gen = 0ULL;
            bool                                armed = false;
            ~SharedFailGuard() {
                if (armed && st) st->fail_layer(lid, gen);
            }
        } fail_guard{(use_shared && (shard_mode || rank == owner_rank)) ? SharedMmeAttnState::for_crew(crew_key) : nullptr,
                     lid, step_gen, use_shared && (shard_mode || rank == owner_rank)};
        if (!have_row_slots) {
            h_row_slots.resize(lp.rows);
            if (!CompactMoeCache::copy_d2h(dev, lp.row_slots_va, h_row_slots.data(),
                                           lp.rows * sizeof(int32_t), err)) {
                return false;
            }
            have_row_slots = true;
        }
        const int32_t* seq_meta = nullptr;
        const int32_t w = static_cast<int32_t>(lp.sliding_window);
        bool needs_bt = false;
        int32_t max_kv_len = 0;
        int32_t max_c_cnt  = 0;
        uint32_t first_bt_q = eff_rows;
        uint32_t last_bt_q  = 0u;
        bool all_comp_dense = false;
        if (scanned_seq_meta) {
            seq_meta       = scanned_sm_ptr;
            needs_bt       = sc_needs_bt;
            max_kv_len     = sc_max_kvl;
            max_c_cnt      = sc_max_cc;
            first_bt_q     = sc_first_bt;
            last_bt_q      = sc_last_bt;
            all_comp_dense = sc_dense;
        } else {
            auto hm_it = host_seq_meta.find(lp.seq_meta_va);
            if (hm_it != host_seq_meta.end() && hm_it->second.ints >= size_t(eff_rows) * 4u) {
                seq_meta = hm_it->second.ptr;
            } else {
                auto sm_it = step_seq_meta.find(lp.seq_meta_va);
                if (sm_it == step_seq_meta.end()) {
                    std::vector<int32_t> buf(size_t(eff_rows) * 4u);
                    if (!CompactMoeCache::copy_d2h(dev, lp.seq_meta_va, buf.data(), buf.size() * sizeof(int32_t), err)) {
                        return false;
                    }
                    sm_it = step_seq_meta.emplace(lp.seq_meta_va, std::move(buf)).first;
                }
                seq_meta = sm_it->second.data();
            }
            all_comp_dense = mme_attn_dense_comp_fast_on() && lp.has_oncard_dense_emit && w > 0;
            const bool idx_ratio_pow2 =
                (lp.idx_ratio > 0u) && ((lp.idx_ratio & (lp.idx_ratio - 1u)) == 0u);
            uint32_t idx_ratio_sh = 0u;
            if (idx_ratio_pow2) {
                while ((1u << idx_ratio_sh) < lp.idx_ratio) ++idx_ratio_sh;
            }
            for (uint32_t q = 0u; q < eff_rows; ++q) {
                const int32_t kvl = seq_meta[size_t(q) * 4u + 0u];
                const int32_t qp  = seq_meta[size_t(q) * 4u + 1u];
                if (kvl > max_kv_len) max_kv_len = kvl;
                if (kvl > w) {
                    needs_bt = true;
                    if (qp >= 0) {
                        if (q < first_bt_q) first_bt_q = q;
                        last_bt_q = q;
                        const int32_t c_cnt = kvl - w;
                        if (c_cnt > max_c_cnt) max_c_cnt = c_cnt;
                        if (all_comp_dense) {
                            const int32_t sc = std::min<int32_t>(seq_meta[size_t(q) * 4u + 3u],
                                                                 static_cast<int32_t>(lp.list_width));
                            const int32_t c_pos = idx_ratio_pow2
                                                      ? ((qp + 1) >> idx_ratio_sh)
                                                      : ((qp + 1) / static_cast<int32_t>(lp.idx_ratio));
                            if (c_cnt != c_pos ||
                                c_cnt > static_cast<int32_t>(lp.idx_topk) ||
                                c_cnt > (sc - w) ||
                                c_cnt > static_cast<int32_t>(lp.idx_full_slots)) {
                                all_comp_dense = false;
                            } else if (lp.idx_use_cand) {
                                const uint32_t nb = (static_cast<uint32_t>(c_cnt) + 7u) / 8u;
                                if (nb > lp.idx_cand_mc || (nb * 8u) > lp.idx_full_slots ||
                                    static_cast<uint32_t>(c_cnt) > lp.idx_cand_src_slots) {
                                    all_comp_dense = false;
                                }
                            }
                        }
                    }
                }
            }
            if (!needs_bt || first_bt_q >= eff_rows) all_comp_dense = false;
        }
        // Dynamic deep-context query chunking: when rows >= 256 and max_kv_len >= deep_kv_min (default 3072),
        // switch from bq=128 (M=2048, 2-bank) to deep_bq=64 (M=1024, 4-bank KS4) — or explicit deep_bq —
        // to shrink sparse KV query-union bloat by ~36% while engaging 4-bank KS4 paired waves.
        if (pi.deep_usable && lp.rows >= 256u && mme_attn_bq_override() == 0u &&
            max_kv_len >= static_cast<int32_t>(mme_attn_deep_kv_min())) {
            bq = pi.deep_bq;
        }
        const uint32_t max_qc = (lp.rows + bq - 1u) / bq;
        const uint32_t tile_words = tile_words_for_bq(bq);
        const uint64_t slot_bytes = slot_bytes_for_bq(bq);
        // Key by (mask_va, bt_va, k_cache_va, w, rr, rs, eff_rows, bq, all_comp_dense) so reader layers
        // reuse their index-source layer's packed tiles (and window-only / dense-comp layers share across groups).
        const uint64_t k_src_va = tensor_va(lp.k_cache_t);
        uint64_t ckey = 14695981039346656037ULL;
        for (uint64_t v : {(needs_bt && !all_comp_dense) ? lp.mask_va : uint64_t(0),
                           needs_bt ? lp.bt_va : uint64_t(0),
                           (needs_bt && !all_comp_dense) ? k_src_va : uint64_t(0),
                           uint64_t(lp.sliding_window), uint64_t(lp.ring_rows),
                           uint64_t(lp.ring_slots), uint64_t(eff_rows),
                           uint64_t(bq), uint64_t(all_comp_dense ? 1u : 0u)}) {
            ckey = mix(ckey, v);
        }
        const uint32_t n_qchunks = (eff_rows + bq - 1u) / bq;
        auto cit = shard_mode ? step_packed_tiles.end() : step_packed_tiles.find(ckey);
        const int32_t* mask_ptr = nullptr;
        uint32_t       mask_base_q = 0u;
        uint32_t       mask_end_q  = eff_rows;
        auto ensure_mask_dma = [&](size_t nbytes) -> bool {
            return ensure_mask_dma_buf(dev, nbytes);
        };
        double layer_wait_ms = 0.0;
        auto wait_prior_async_for_d2h = [&]() -> bool {
            if (pending_async_attn) {
                const auto tw0 = prof_on ? now() : t_d0;
                const uint64_t mtgt = (lid >= 0 && static_cast<size_t>(lid) < mask_ready_tgt.size())
                                          ? mask_ready_tgt[static_cast<size_t>(lid)]
                                          : 0ULL;
                if (mtgt != 0ULL && mtgt < dev.last_async_chain_target()) {
                    if (!dev.wait_compute_cg(mtgt, 5000.0, err)) return false;
                    mask_ready_tgt[static_cast<size_t>(lid)] = 0ULL;
                    if (hbm_scr_tgt[0] != 0ULL && hbm_scr_tgt[0] <= mtgt) hbm_scr_tgt[0] = 0ULL;
                    if (hbm_scr_tgt[1] != 0ULL && hbm_scr_tgt[1] <= mtgt) hbm_scr_tgt[1] = 0ULL;
                } else {
                    if (!dev.wait_chain(err, 5000.0)) return false;
                    pending_async_attn = false;
                    layer_drained_gpu  = true;
                    hbm_scr_tgt[0] = hbm_scr_tgt[1] = 0ULL;
                    if (lid >= 0 && static_cast<size_t>(lid) < mask_ready_tgt.size()) {
                        mask_ready_tgt[static_cast<size_t>(lid)] = 0ULL;
                    }
                }
                if (prof_on) layer_wait_ms += ms(tw0, now());
            }
            return true;
        };
        auto read_mask_direct = [&](uint64_t src_va, size_t ints, const int32_t*& out_ptr) -> bool {
            const size_t nbytes = ints * sizeof(int32_t);
            const bool   dma_ok = ensure_mask_dma(nbytes);
            if (!wait_prior_async_for_d2h()) return false;
            if (dma_ok) {
                if (!dev.memcpy_d2h(mask_dma_dev_va, src_va, nbytes, nullptr, err)) return false;
                out_ptr = static_cast<const int32_t*>(mask_dma_host);
                return true;
            }
            if (scratch_mask_buf.size() < ints) scratch_mask_buf.resize(ints);
            if (!CompactMoeCache::copy_d2h(dev, src_va, scratch_mask_buf.data(), nbytes, err)) return false;
            out_ptr = scratch_mask_buf.data();
            return true;
        };
        auto get_bt_row_for = [&](uint64_t bt_va, uint32_t read_blocks, int32_t slot, uint32_t q_any,
                                  const int32_t*& out_ptr, std::string* bt_err) -> bool {
            const uint64_t bkey = mix(bt_va, static_cast<uint64_t>(uint32_t(slot)));
            auto bit = step_bt_rows.find(bkey);
            if (bit == step_bt_rows.end()) {
                std::vector<int32_t> rowbuf(read_blocks);
                if (!CompactMoeCache::copy_d2h(dev, bt_va + uint64_t(q_any) * read_blocks * 4ULL,
                                               rowbuf.data(), rowbuf.size() * 4u, bt_err)) {
                    return false;
                }
                bit = step_bt_rows.emplace(bkey, std::move(rowbuf)).first;
            }
            out_ptr = bit->second.data();
            return true;
        };
        auto get_bt_row = [&](int32_t slot, uint32_t q_any, const int32_t*& out_ptr) -> bool {
            return get_bt_row_for(lp.bt_va, lp.read_blocks, slot, q_any, out_ptr, err);
        };
        // Pre-fetch block_tables rows BEFORE wait_chain so tiny bt_va D2H overlaps with on-card
        // idx_select/idx_emit/q_rope (bt_va is populated prior to execute_on).
        if (cit == step_packed_tiles.end() && needs_bt) {
            const uint32_t bt_q0 = shard_mode ? (shard_qcb * bq) : 0u;
            const uint32_t bt_q1 = shard_mode ? std::min(shard_qce * bq, eff_rows) : eff_rows;
            int32_t last_bt_slot = -1;
            for (uint32_t q = bt_q0; q < bt_q1; ++q) {
                if (seq_meta[size_t(q) * 4u + 1u] < 0) continue;
                const int32_t sl = h_row_slots[q];
                if (sl < 0 || sl == last_bt_slot) continue;
                last_bt_slot = sl;
                const int32_t* dummy_bt = nullptr;
                if (!get_bt_row(sl, q, dummy_bt)) return false;
            }
        }
        static constexpr uint32_t kPipeD2hSlices = 4u;
        bool     use_pipe_d2h = false;
        uint32_t pipe_n_slices = 1u;
        std::array<uint32_t, kPipeD2hSlices> pipe_qc_beg{};
        std::array<uint32_t, kPipeD2hSlices> pipe_qc_end{};
        std::array<uint64_t, kPipeD2hSlices> pipe_tgt{};
        if (cit == step_packed_tiles.end()) {
            if (needs_bt) {
                if (!all_comp_dense && first_bt_q < eff_rows) {
                    // Pre-warm thread pool & worker scratch BEFORE wait_chain so any one-time thread spawn
                    // or table growth overlaps with on-card idx_select/idx_emit/q_rope instead of idle GPU.
                    const uint32_t pre_stride =
                        shard_mode ? std::min<uint32_t>(kMaxBuildWorkers, std::max<uint32_t>(1u, kMaxSharedSlabs / world))
                                   : kMaxBuildWorkers;
                    const uint32_t pre_qcs    = shard_mode ? (shard_qce - shard_qcb) : n_qchunks;
                    const uint32_t pre_thr    = shard_mode
                                                    ? std::min<uint32_t>(pre_stride, std::max<uint32_t>(1u, pre_qcs))
                                                    : ((n_qchunks >= 4u && eff_rows >= 64u)
                                                           ? std::min<uint32_t>(kMaxBuildWorkers, n_qchunks)
                                                           : 1u);
                    if (pre_thr > 1u && !build_pool) build_pool = std::make_unique<BuildThreadPool>(kMaxBuildWorkers - 1u);
                    if (build_workers.size() < pre_thr) build_workers.resize(pre_thr);

                    mask_base_q = first_bt_q;
                    mask_end_q  = last_bt_q + 1u;
                    if (shard_mode) {
                        const uint32_t sr0 = std::max(shard_qcb * bq, mask_base_q);
                        const uint32_t sr1 = std::min(std::min(shard_qce * bq, eff_rows), mask_end_q);
                        if (sr0 < sr1) {
                            mask_base_q = sr0;
                            mask_end_q  = sr1;
                            const size_t   slice_ints  = size_t(sr1 - sr0) * lp.list_width;
                            const size_t   slice_bytes = slice_ints * sizeof(int32_t);
                            const uint64_t slice_va    = lp.mask_va + uint64_t(sr0) * lp.list_width * sizeof(int32_t);
                            const uint32_t sh_qcs = shard_qce - shard_qcb;
                            const uint32_t sh_pipe_min_qcs   = mme_attn_async_launch_on() ? 4u : 8u;
                            const uint64_t sh_pipe_min_bytes = mme_attn_async_launch_on() ? (1ULL << 20u) : (6ULL << 20u);
                            // Split sharded D2H when slice is large enough to overlap PDMA with BuildThreadPool.
                            if (mme_attn_pipe_d2h_on() && sh_qcs >= sh_pipe_min_qcs && slice_bytes >= sh_pipe_min_bytes &&
                                ensure_mask_dma(slice_bytes)) {
                                if (!wait_prior_async_for_d2h()) return false;
                                pipe_n_slices = 2u;
                                bool submit_ok = true;
                                uint32_t submitted = 0u;
                                for (uint32_t s = 0u; s < pipe_n_slices; ++s) {
                                    const uint32_t qcb = shard_qcb + (sh_qcs * s) / pipe_n_slices;
                                    const uint32_t qce = shard_qcb + (sh_qcs * (s + 1u)) / pipe_n_slices;
                                    pipe_qc_beg[s] = qcb;
                                    pipe_qc_end[s] = qce;
                                    pipe_tgt[s]    = 0ULL;
                                    const uint32_t r0 = std::max(qcb * bq, mask_base_q);
                                    const uint32_t r1 = std::min(std::min(qce * bq, eff_rows), mask_end_q);
                                    if (r0 < r1) {
                                        const uint64_t boff = uint64_t(r0 - mask_base_q) * lp.list_width * sizeof(int32_t);
                                        const uint64_t sva  = lp.mask_va + uint64_t(r0) * lp.list_width * sizeof(int32_t);
                                        const uint64_t nb   = uint64_t(r1 - r0) * lp.list_width * sizeof(int32_t);
                                        if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, mask_dma_dev_va + boff, sva, nb,
                                                                   &pipe_tgt[s], err)) {
                                            submit_ok = false;
                                            break;
                                        }
                                        submitted = s + 1u;
                                    }
                                }
                                if (!submit_ok) {
                                    for (uint32_t s = 0u; s < submitted; ++s) {
                                        if (pipe_tgt[s] != 0ULL) {
                                            std::string drain_e;
                                            (void)dev.wait_pdma_cg(::ge::kPdmaDev2Host, pipe_tgt[s], 5000.0, &drain_e);
                                        }
                                    }
                                    return false;
                                }
                                mask_ptr     = static_cast<const int32_t*>(mask_dma_host);
                                use_pipe_d2h = true;
                            } else {
                                if (!read_mask_direct(slice_va, slice_ints, mask_ptr)) return false;
                            }
                        } else {
                            mask_base_q = 0u;
                            mask_end_q  = 0u;
                            mask_ptr    = nullptr;
                        }
                    } else {
                        const size_t   slice_ints  = size_t(mask_end_q - mask_base_q) * lp.list_width;
                        const size_t   slice_bytes = slice_ints * sizeof(int32_t);
                        const uint64_t slice_va    = lp.mask_va + uint64_t(mask_base_q) * lp.list_width * sizeof(int32_t);
                        if (mme_attn_pipe_d2h_on() && n_qchunks >= 8u && ensure_mask_dma(slice_bytes)) {
                            if (!wait_prior_async_for_d2h()) return false;
                            // Use 2 slices when n_qchunks <= 32 so all 16 build threads stay busy with 2x fewer barriers.
                            pipe_n_slices = (n_qchunks <= 32u) ? 2u : kPipeD2hSlices;
                            bool submit_ok = true;
                            uint32_t submitted = 0u;
                            for (uint32_t s = 0u; s < pipe_n_slices; ++s) {
                                const uint32_t qcb = (n_qchunks * s) / pipe_n_slices;
                                const uint32_t qce = (n_qchunks * (s + 1u)) / pipe_n_slices;
                                pipe_qc_beg[s] = qcb;
                                pipe_qc_end[s] = qce;
                                pipe_tgt[s]    = 0ULL;
                                const uint32_t r0 = std::max(qcb * bq, mask_base_q);
                                const uint32_t r1 = std::min(std::min(qce * bq, eff_rows), mask_end_q);
                                if (r0 < r1) {
                                    const uint64_t boff = uint64_t(r0 - mask_base_q) * lp.list_width * sizeof(int32_t);
                                    const uint64_t sva  = lp.mask_va + uint64_t(r0) * lp.list_width * sizeof(int32_t);
                                    const uint64_t nb   = uint64_t(r1 - r0) * lp.list_width * sizeof(int32_t);
                                    if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, mask_dma_dev_va + boff, sva, nb,
                                                               &pipe_tgt[s], err)) {
                                        submit_ok = false;
                                        break;
                                    }
                                    submitted = s + 1u;
                                }
                            }
                            if (!submit_ok) {
                                for (uint32_t s = 0u; s < submitted; ++s) {
                                    if (pipe_tgt[s] != 0ULL) {
                                        std::string drain_e;
                                        (void)dev.wait_pdma_cg(::ge::kPdmaDev2Host, pipe_tgt[s], 5000.0, &drain_e);
                                    }
                                }
                                return false;
                            }
                            mask_ptr     = static_cast<const int32_t*>(mask_dma_host);
                            use_pipe_d2h = true;
                        } else {
                            if (!read_mask_direct(slice_va, slice_ints, mask_ptr)) return false;
                        }
                    }
                }
            } else if (w == 0) {
                const size_t need_ints = size_t(eff_rows) * lp.list_width;
                auto hml_it = host_mask_lists.find(lp.mask_va);
                if (hml_it != host_mask_lists.end() && hml_it->second.ints >= need_ints) {
                    mask_ptr = hml_it->second.ptr;
                } else {
                    if (!read_mask_direct(lp.mask_va, need_ints, mask_ptr)) return false;
                }
            }
        }
        auto t_d1 = prof_on ? now() : t_d0;
        if (prof_on) {
            ma_wait += layer_wait_ms;
            ma_d2h  += std::max(0.0, ms(t_d0, t_d1) - layer_wait_ms);
        }

        // Shared-Prefix Swarm Cascade MME Attention (`BANZ_DSV41_CASCADE_PREFIX_ATTN=1`):
        // When >= BANZ_DSV41_CASCADE_MIN_SLOTS active slots share >= BANZ_DSV41_CASCADE_MIN_TOKENS
        // across >= 2 q_chunks, split into Shared-Prefix Batched MME (1x HBM prefix KV read) +
        // Unique-Suffix Pass + Exact LSE Merge. Zero overhead when off or no shared prefix exists.
        if (cascade_eligible_step && needs_bt && !shard_mode && !use_pipe_d2h) {
            const int cres = try_run_cascade_layer(dev, pi, lp, lid, eff_rows, bq, seq_meta, w, all_comp_dense,
                                                   mask_ptr, mask_base_q, mask_end_q, rank, err);
            if (cres < 0) return false;
            if (cres > 0) return true;
        }

        if (cit == step_packed_tiles.end()) {
            if (prof_on) ++ma_miss;
            const size_t first_meta = tile_metas.size();
            uint32_t layer_max_u = 0u;
            const int32_t rr = static_cast<int32_t>(lp.ring_rows);
            const int32_t rs = static_cast<int32_t>(lp.ring_slots);
            const int32_t bt_tok = static_cast<int32_t>(lp.block_tokens);
            const int32_t n_cb = static_cast<int32_t>(lp.num_cache_blocks);
            const int32_t rb = static_cast<int32_t>(lp.read_blocks);
            const bool w_pow2 = (w > 0) && ((w & (w - 1)) == 0);
            const int32_t w_mask = w - 1;
            const bool bt_pow2 = (bt_tok > 0) && ((bt_tok & (bt_tok - 1)) == 0);
            int32_t bt_shift = 0;
            if (bt_pow2) { while ((1 << bt_shift) < bt_tok) ++bt_shift; }
            const int32_t bt_mask = bt_tok - 1;

            const int32_t max_ci = std::max(0, max_kv_len - w);
            const uint32_t shard_slab_stride =
                shard_mode ? std::min<uint32_t>(kMaxBuildWorkers, std::max<uint32_t>(1u, kMaxSharedSlabs / world))
                           : kMaxBuildWorkers;
            const uint32_t work_qcs = shard_mode ? (shard_qce - shard_qcb) : n_qchunks;
            const uint32_t n_thr = shard_mode
                                       ? std::min<uint32_t>(shard_slab_stride, std::max<uint32_t>(1u, work_qcs))
                                       : ((n_qchunks >= 4u && eff_rows >= 64u)
                                              ? std::min<uint32_t>(kMaxBuildWorkers, n_qchunks)
                                              : 1u);
            if (build_workers.size() < n_thr) build_workers.resize(n_thr);

            // When this rank owns the shared layer (or builds a sharded slice), workers write directly into
            // persistent per-layer slabs (eliminating ~80 MiB/step heap alloc, zero-fill, and single-thread memcpy).
            std::shared_ptr<SharedLayerTiles> target_sp;
            std::shared_ptr<ShardSlice>       shard_sp;
            if (shard_mode) {
                auto& pool_slot = reuse_shard[size_t(lid)];
                if (!pool_slot || pool_slot.use_count() != 1) {
                    pool_slot = std::make_shared<ShardSlice>();
                }
                shard_sp = pool_slot;
                shard_sp->metas.clear();
                shard_sp->slab_used.fill(0u);
                shard_sp->max_u = 0u;
            } else if (use_shared && rank == owner_rank) {
                auto& pool_slot = reuse_shared[size_t(lid)];
                if (!pool_slot || pool_slot.use_count() != 1) {
                    pool_slot = std::make_shared<SharedLayerTiles>();
                }
                target_sp = pool_slot;
                target_sp->metas.clear();
                target_sp->slab_used.fill(0u);
                target_sp->slab_ptrs.fill(nullptr);
                for (auto& sr : target_sp->shard_refs) sr.reset();
                target_sp->max_u     = 0u;
                target_sp->built_tag = ++next_built_tag;
            }
            for (uint32_t t = 0u; t < n_thr; ++t) {
                build_workers[t].metas.clear();
                build_workers[t].slab_used = 0u;
                build_workers[t].max_u     = 0u;
                build_workers[t].fast_cnt  = 0u;
            }

            struct QcSpan {
                uint32_t tid   = 0u;
                size_t   first = 0u;
                size_t   count = 0u;
            };
            std::array<QcSpan, kMaxQChunks> qc_spans_buf{};
            std::vector<QcSpan>             qc_spans_ovf;
            QcSpan* const qc_spans =
                (n_qchunks <= kMaxQChunks)
                    ? qc_spans_buf.data()
                    : (qc_spans_ovf.resize(n_qchunks), qc_spans_ovf.data());
            std::atomic<uint32_t> next_qc_idx{0u};
            uint32_t cur_slice_beg = shard_mode ? shard_qcb : 0u;
            uint32_t cur_slice_cnt = shard_mode ? work_qcs : n_qchunks;

            auto run_worker = [&](uint32_t tid, uint32_t /*qc_beg*/, uint32_t /*qc_end*/) {
                BuildWorkerScratch& ws = build_workers[tid];
                std::vector<uint32_t>& dst_slab = shard_sp ? shard_sp->slabs[tid]
                                                           : (target_sp ? target_sp->slabs[tid] : ws.slab);
                size_t&                dst_used = shard_sp ? shard_sp->slab_used[tid]
                                                           : (target_sp ? target_sp->slab_used[tid] : ws.slab_used);
                if (w > 0 && static_cast<int32_t>(ws.ring_tab.size()) < rr) {
                    ws.ring_tab.assign(std::max<size_t>(size_t(rr), ws.ring_tab.size() * 2u), 0u);
                }
                if (needs_bt && max_ci <= 65000 && static_cast<int32_t>(ws.comp_tab.size()) < max_ci) {
                    const size_t new_cap =
                        std::min<size_t>(65536u, std::max<size_t>({size_t(max_ci), size_t(16384u), ws.comp_tab.size() * 2u}));
                    ws.comp_tab.assign(new_cap, 0u);
                }
                uint32_t* slab_base = dst_slab.data();
                size_t    qc_offs[128];
                uint32_t* qc_ptrs[128];
                uint32_t* qc_m_ptrs[128];
                uint32_t  n_qc_tiles = 0u;
                uint32_t  cur_m_row_off = 2048u;
                bool      w_fast_mask_alloc = false;
                uint32_t  w_alloc_zero_rows = bq;

                auto w_alloc_tile = [&](uint32_t qc) {
                    const size_t out_off = dst_used;
                    const size_t need = out_off + tile_words;
                    if (dst_slab.size() < need) {
                        dst_slab.resize(std::max(need, dst_slab.size() * 2u + size_t(tile_words) * 32u));
                    }
                    dst_used = need;
                    uint32_t* const new_base = dst_slab.data();
                    if (new_base != slab_base) {
                        slab_base = new_base;
                        for (uint32_t k = 0u; k < n_qc_tiles; ++k) {
                            qc_ptrs[k]   = slab_base + qc_offs[k];
                            qc_m_ptrs[k] = qc_ptrs[k] + cur_m_row_off;
                        }
                    }
                    uint32_t* const base = slab_base + out_off;
                    // Only `u_sl` (-1 sentinel) and unwritten `mask` rows need initialization; gather checks `sl >= 0`.
                    // When `w_fast_mask_alloc` is active (full qchunk, all rows valid, tile < kRowMaskMaxTiles),
                    // rows `[w_alloc_zero_rows .. bq)` are unconditionally overwritten by `memcpy(qc_m_ptrs[k], row_mask, 128)`.
                    std::memset(base + 1024u, 0xFF, kMmeAttnBk * sizeof(uint32_t));
                    const uint32_t zrows = (w_fast_mask_alloc && n_qc_tiles < 16u) ? w_alloc_zero_rows : bq;
                    if (zrows > 0u) {
                        std::memset(base + 2048u, 0, size_t(zrows) * kMmeAttnMaskW * sizeof(uint32_t));
                    }
                    ws.metas.push_back(TileMeta{qc, 0u, (target_sp || shard_sp) ? tid : 0u, out_off});
                    qc_offs[n_qc_tiles]   = out_off;
                    qc_ptrs[n_qc_tiles]   = base;
                    qc_m_ptrs[n_qc_tiles] = base + cur_m_row_off;
                    ++n_qc_tiles;
                };
                auto set_mask_range = [](uint32_t* m0, uint32_t beg, uint32_t cnt) noexcept {
                    if (cnt == 0u) return;
                    const uint32_t end     = beg + cnt;
                    const uint32_t w0      = beg >> 5u;
                    const uint32_t w1      = (end - 1u) >> 5u;
                    const uint32_t b0      = beg & 31u;
                    const uint32_t b1      = end & 31u;
                    const uint32_t lo_mask = ~0u << b0;
                    const uint32_t hi_mask = (b1 == 0u) ? ~0u : ((1u << b1) - 1u);
                    if (w0 == w1) {
                        m0[w0] |= (lo_mask & hi_mask);
                        return;
                    }
                    m0[w0] |= lo_mask;
                    for (uint32_t wi = w0 + 1u; wi < w1; ++wi) {
                        m0[wi] = ~0u;
                    }
                    m0[w1] |= hi_mask;
                };
                auto set_mask_uid_range = [&](uint32_t uid_beg, uint32_t cnt) noexcept {
                    while (cnt > 0u) {
                        const uint32_t ti  = uid_beg >> 10u;
                        const uint32_t loc = uid_beg & 1023u;
                        const uint32_t take = std::min<uint32_t>(cnt, kMmeAttnBk - loc);
                        set_mask_range(qc_m_ptrs[ti], loc, take);
                        uid_beg += take;
                        cnt     -= take;
                    }
                };
                auto w_reset_ht = [&]() {
                    if (ws.ht_keys.size() != (kHtMask + 1u)) {
                        ws.ht_keys.assign(kHtMask + 1u, 0ULL);
                        ws.ht_vals.assign(kHtMask + 1u, 0u);
                        ws.ht_epoch.assign(kHtMask + 1u, 0u);
                        ws.cur_ht_epoch = 1u;
                    }
                    if (++ws.cur_ht_epoch == 0u) {
                        std::fill(ws.ht_epoch.begin(), ws.ht_epoch.end(), 0u);
                        ws.cur_ht_epoch = 1u;
                    }
                };
                auto w_ht_find_or_insert = [&](uint64_t key, uint32_t next_id, uint32_t& out_id) -> bool {
                    uint32_t idx = static_cast<uint32_t>(mix(key, 0x9e3779b97f4a7c15ULL)) & kHtMask;
                    while (true) {
                        if (ws.ht_epoch[idx] != ws.cur_ht_epoch) {
                            ws.ht_epoch[idx] = ws.cur_ht_epoch;
                            ws.ht_keys[idx]  = key;
                            ws.ht_vals[idx]  = next_id;
                            out_id           = next_id;
                            return true;
                        }
                        if (ws.ht_keys[idx] == key) {
                            out_id = ws.ht_vals[idx];
                            return false;
                        }
                        idx = (idx + 1u) & kHtMask;
                    }
                };
                auto w_lookup_bt = [&](int32_t slot) -> const int32_t* {
                    const uint64_t bkey = mix(lp.bt_va, static_cast<uint64_t>(uint32_t(slot)));
                    auto bit = step_bt_rows.find(bkey);
                    return (bit != step_bt_rows.end()) ? bit->second.data() : nullptr;
                };

                static constexpr uint32_t kRowMaskMaxTiles = 16u;
                static constexpr uint32_t kRowMaskMaxUids  = kRowMaskMaxTiles * kMmeAttnBk;
                static constexpr uint32_t kBit32[32]       = {
                    1u << 0,  1u << 1,  1u << 2,  1u << 3,  1u << 4,  1u << 5,  1u << 6,  1u << 7,
                    1u << 8,  1u << 9,  1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15,
                    1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23,
                    1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31};
                alignas(64) uint32_t      row_mask[kRowMaskMaxTiles * kMmeAttnMaskW];
                uint32_t                  rm_zeroed_tiles  = 0u;
                auto sync_row_mask_alloc = [&]() noexcept {
                    const uint32_t new_lim = std::min<uint32_t>(n_qc_tiles, kRowMaskMaxTiles);
                    if (new_lim > rm_zeroed_tiles) {
                        std::memset(row_mask + size_t(rm_zeroed_tiles) * kMmeAttnMaskW, 0,
                                    size_t(new_lim - rm_zeroed_tiles) * kMmeAttnMaskW * sizeof(uint32_t));
                        rm_zeroed_tiles = new_lim;
                    }
                };
                auto set_row_bit = [&](uint32_t uid) noexcept {
                    if (__builtin_expect(uid < kRowMaskMaxUids, 1)) {
                        row_mask[uid >> 5u] |= (1u << (uid & 31u));
                    } else {
                        const uint32_t ti = uid >> 10u;
                        const uint32_t loc = uid & 1023u;
                        qc_m_ptrs[ti][loc >> 5u] |= (1u << (loc & 31u));
                    }
                };
                auto set_row_uid_range = [&](uint32_t uid_beg, uint32_t cnt) noexcept {
                    if (cnt == 0u) return;
                    if (uid_beg < kRowMaskMaxUids) {
                        const uint32_t in_rm = std::min<uint32_t>(cnt, kRowMaskMaxUids - uid_beg);
                        set_mask_range(row_mask, uid_beg, in_rm);
                        uid_beg += in_rm;
                        cnt     -= in_rm;
                    }
                    if (cnt > 0u) set_mask_uid_range(uid_beg, cnt);
                };

                while (true) {
                    const uint32_t steal = next_qc_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (steal >= cur_slice_cnt) break;
                    const uint32_t qc = cur_slice_beg + cur_slice_cnt - 1u - steal;
                    const uint32_t q0 = qc * bq;
                    const uint32_t q1 = std::min(q0 + bq, eff_rows);
                    const size_t base_meta = ws.metas.size();
                    uint32_t u_tot = 0u;
                    n_qc_tiles = 0u;

                    int32_t common_slot = -2;
                    // Guard packed 16-bit uid flat table: total distinct keys <= rr + max_ci <= 65534.
                    bool same_slot = (max_ci <= 65000 && (rr + max_ci) <= 65534);
                    bool all_rows_valid = ((q1 - q0) == bq);
                    for (uint32_t q = q0; q < q1; ++q) {
                        const int32_t kv_l = seq_meta[size_t(q) * 4u + 0u];
                        const int32_t qp   = seq_meta[size_t(q) * 4u + 1u];
                        const int32_t sc_q = seq_meta[size_t(q) * 4u + 3u];
                        if (qp < 0 || sc_q <= 0 || kv_l <= 0) {
                            all_rows_valid = false;
                            if (qp < 0) continue;
                        }
                        const int32_t sl = h_row_slots[q];
                        if (common_slot == -2) { common_slot = sl; }
                        else if (sl != common_slot) { same_slot = false; break; }
                    }
                    w_fast_mask_alloc = false;
                    w_alloc_zero_rows = bq;

                    if (same_slot && common_slot >= 0) {
                        w_fast_mask_alloc = all_rows_valid;
                        ++ws.fast_cnt;
                        if (++ws.flat_epoch == 0u) {
                            std::fill(ws.ring_tab.begin(), ws.ring_tab.end(), 0u);
                            std::fill(ws.comp_tab.begin(), ws.comp_tab.end(), 0u);
                            ws.flat_epoch = 1u;
                        }
                        const uint32_t ep_hi = static_cast<uint32_t>(ws.flat_epoch) << 16u;
                        const int32_t rslot = (w > 0 && common_slot < rs) ? common_slot : -1;
                        const int32_t ring_pb = ~rslot;
                        const int32_t* bt_row = needs_bt ? w_lookup_bt(common_slot) : nullptr;
                        uint32_t* const rtab = ws.ring_tab.data();
                        uint32_t* const ctab = ws.comp_tab.data();
                        bool     w0_valid   = false;
                        int32_t  w0_r0      = 0;
                        int32_t  w0_cnt     = 0;
                        bool     c0_contig  = all_comp_dense;
                        bool     c0_inited  = false;
                        uint32_t c0_uid0    = 0u;
                        uint32_t c0_cnt     = 0u;

                        for (uint32_t q = q0; q < q1; ++q) {
                            const uint32_t ql = q - q0;
                            w_alloc_zero_rows = ql;
                            const int32_t kv_len = seq_meta[size_t(q) * 4u + 0u];
                            const int32_t q_pos  = seq_meta[size_t(q) * 4u + 1u];
                            const int32_t sc     = std::min<int32_t>(seq_meta[size_t(q) * 4u + 3u],
                                                                     static_cast<int32_t>(lp.list_width));
                            if (q_pos < 0 || sc <= 0 || kv_len <= 0) continue;
                            const int32_t qw = (w > 0) ? (w_pow2 ? (q_pos & w_mask) : (q_pos % w)) : 0;
                            const int32_t qr = (w > 0) ? (q_pos % rr) : 0;
                            const int32_t oldest = (w > 0) ? (qw + 1) : 0;
                            const int32_t* lst = (mask_ptr != nullptr && q >= mask_base_q && q < mask_end_q)
                                                     ? (mask_ptr + size_t(q - mask_base_q) * lp.list_width)
                                                     : nullptr;
                            cur_m_row_off = 2048u + ql * kMmeAttnMaskW;
                            for (uint32_t k = 0u; k < n_qc_tiles; ++k) {
                                qc_m_ptrs[k] = qc_ptrs[k] + cur_m_row_off;
                            }
                            rm_zeroed_tiles = std::min<uint32_t>(n_qc_tiles, kRowMaskMaxTiles);
                            if (rm_zeroed_tiles > 0u) {
                                std::memset(row_mask, 0, size_t(rm_zeroed_tiles) * kMmeAttnMaskW * sizeof(uint32_t));
                            }

                            // 1) Sliding window loop (s < w): fast word-level overlap + branchless wraparound (bit-exact).
                            const int32_t w_sc = (w > 0 && rslot >= 0) ? std::min<int32_t>(w, sc) : 0;
                            if (w_sc > 0) {
                                if (q_pos >= w - 1 && kv_len >= w) {
                                    int32_t row = qr - (w - 1);
                                    if (row < 0) row += rr;
                                    if (!w0_valid && u_tot == 0u &&
                                        w_sc <= static_cast<int32_t>(kMmeAttnBk) && w_sc <= rr) {
                                        w_alloc_tile(qc);
                                        sync_row_mask_alloc();
                                        uint32_t* const b0 = qc_ptrs[0];
                                        const int32_t first_len = std::min<int32_t>(w_sc, rr - row);
                                        int32_t r = row;
                                        for (int32_t s = 0; s < first_len; ++s, ++r) {
                                            rtab[r]      = ep_hi | static_cast<uint32_t>(s);
                                            b0[s]        = static_cast<uint32_t>(ring_pb);
                                            b0[1024 + s] = static_cast<uint32_t>(r);
                                        }
                                        r = 0;
                                        for (int32_t s = first_len; s < w_sc; ++s, ++r) {
                                            rtab[r]      = ep_hi | static_cast<uint32_t>(s);
                                            b0[s]        = static_cast<uint32_t>(ring_pb);
                                            b0[1024 + s] = static_cast<uint32_t>(r);
                                        }
                                        u_tot = static_cast<uint32_t>(w_sc);
                                        set_mask_range(row_mask, 0u, static_cast<uint32_t>(w_sc));
                                        w0_valid = true;
                                        w0_r0    = row;
                                        w0_cnt   = w_sc;
                                    } else {
                                        int32_t s = 0;
                                        if (w0_valid) {
                                            int32_t d = row - w0_r0;
                                            if (d < 0) d += rr;
                                            if (d < w0_cnt) {
                                                const int32_t ov = std::min<int32_t>(w_sc, w0_cnt - d);
                                                set_mask_range(row_mask, static_cast<uint32_t>(d),
                                                               static_cast<uint32_t>(ov));
                                                s = ov;
                                                row += ov;
                                                if (row >= rr) row -= rr;
                                            }
                                        }
                                        for (; s < w_sc; ++s) {
                                            uint32_t uid;
                                            const uint32_t ent = rtab[row];
                                            if ((ent & 0xFFFF0000u) == ep_hi) {
                                                uid = ent & 0xFFFFu;
                                            } else {
                                                uid = u_tot++;
                                                rtab[row] = ep_hi | uid;
                                                const uint32_t ti = uid >> 10u;
                                                if (ti >= n_qc_tiles) {
                                                    while (n_qc_tiles <= ti) w_alloc_tile(qc);
                                                    sync_row_mask_alloc();
                                                }
                                                uint32_t* const b = qc_ptrs[ti];
                                                const uint32_t loc = uid & 1023u;
                                                b[loc] = static_cast<uint32_t>(ring_pb);
                                                b[1024u + loc] = static_cast<uint32_t>(row);
                                            }
                                            set_row_bit(uid);
                                            if (++row == rr) row = 0;
                                        }
                                    }
                                } else {
                                    for (int32_t s = 0; s < w_sc; ++s) {
                                        int32_t cand = oldest + s;
                                        if (cand >= w) cand -= w;
                                        if (cand > q_pos || cand >= kv_len) continue;
                                        int32_t back = w_pow2 ? ((qw - cand) & w_mask) : (qw - cand + (qw < cand ? w : 0));
                                        int32_t row = qr - back;
                                        if (row < 0) row += rr;
                                        uint32_t uid;
                                        const uint32_t ent = rtab[row];
                                        if ((ent & 0xFFFF0000u) == ep_hi) {
                                            uid = ent & 0xFFFFu;
                                        } else {
                                            uid = u_tot++;
                                            rtab[row] = ep_hi | uid;
                                            const uint32_t ti = uid >> 10u;
                                            if (ti >= n_qc_tiles) {
                                                while (n_qc_tiles <= ti) w_alloc_tile(qc);
                                                sync_row_mask_alloc();
                                            }
                                            uint32_t* const b = qc_ptrs[ti];
                                            const uint32_t loc = uid & 1023u;
                                            b[loc] = static_cast<uint32_t>(ring_pb);
                                            b[1024u + loc] = static_cast<uint32_t>(row);
                                        }
                                        set_row_bit(uid);
                                    }
                                }
                            }
                            // 2) Compressed KV loop (s >= w): exact contiguous dense fast-path (when on-card
                            //    idx_emit guarantees [w..kv_len-1]) or L1D-resident 4x-unrolled lookup with -1 exit.
                            if (all_comp_dense && bt_row != nullptr && sc > w && kv_len > w) {
                                const uint32_t ci_lim = static_cast<uint32_t>(kv_len - w);
                                auto run_dense_comp = [&](auto div_mod_fn) {
                                    uint32_t ci_beg = 0u;
                                    if (c0_contig && c0_inited) {
                                        const uint32_t ov = std::min<uint32_t>(ci_lim, c0_cnt);
                                        set_row_uid_range(c0_uid0, ov);
                                        ci_beg = ov;
                                    }
                                    for (uint32_t ci_u = ci_beg; ci_u < ci_lim; ++ci_u) {
                                        const uint32_t ent = ctab[ci_u];
                                        uint32_t uid;
                                        if ((ent & 0xFFFF0000u) == ep_hi) {
                                            uid = ent & 0xFFFFu;
                                            if (c0_contig) {
                                                if (!c0_inited) {
                                                    c0_contig = false;
                                                } else if (uid != c0_uid0 + ci_u) {
                                                    c0_contig = false;
                                                } else if (ci_u == c0_cnt) {
                                                    ++c0_cnt;
                                                }
                                            }
                                        } else {
                                            int32_t lb = 0, sl = 0;
                                            div_mod_fn(static_cast<int32_t>(ci_u), lb, sl);
                                            if (lb >= rb) {
                                                c0_contig = false;
                                                continue;
                                            }
                                            const int32_t phys = bt_row[lb];
                                            if (phys < 0 || phys >= n_cb) {
                                                c0_contig = false;
                                                continue;
                                            }
                                            uid = u_tot++;
                                            ctab[ci_u] = ep_hi | uid;
                                            const uint32_t ti = uid >> 10u;
                                            if (ti >= n_qc_tiles) {
                                                while (n_qc_tiles <= ti) w_alloc_tile(qc);
                                                sync_row_mask_alloc();
                                            }
                                            uint32_t* const b = qc_ptrs[ti];
                                            const uint32_t loc = uid & 1023u;
                                            b[loc] = static_cast<uint32_t>(phys);
                                            b[1024u + loc] = static_cast<uint32_t>(sl);
                                            if (c0_contig) {
                                                if (!c0_inited && ci_u == 0u) {
                                                    c0_inited = true;
                                                    c0_uid0   = uid;
                                                    c0_cnt    = 1u;
                                                } else if (c0_inited && ci_u == c0_cnt && uid == c0_uid0 + ci_u) {
                                                    ++c0_cnt;
                                                } else {
                                                    c0_contig = false;
                                                }
                                            }
                                        }
                                        set_row_bit(uid);
                                    }
                                };
                                if (bt_pow2) {
                                    run_dense_comp([&](int32_t ci, int32_t& lb, int32_t& sl) noexcept {
                                        lb = ci >> bt_shift;
                                        sl = ci & bt_mask;
                                    });
                                } else {
                                    run_dense_comp([&](int32_t ci, int32_t& lb, int32_t& sl) noexcept {
                                        lb = ci / bt_tok;
                                        sl = ci % bt_tok;
                                    });
                                }
                            } else if (lst != nullptr && bt_row != nullptr && sc > w && kv_len > w) {
                                const uint32_t ci_lim = static_cast<uint32_t>(kv_len - w);
                                const uint32_t w_u    = static_cast<uint32_t>(w);
#if defined(__GNUC__) || defined(__clang__)
                                const int32_t* __restrict__ lst_r = lst;
                                uint32_t* __restrict__ ctab_r = ctab;
                                const int32_t* __restrict__ bt_r = bt_row;
#else
                                const int32_t* lst_r = lst;
                                uint32_t* ctab_r = ctab;
                                const int32_t* bt_r = bt_row;
#endif
                                auto run_comp = [&](auto div_mod_fn, auto do_prefetch) {
                                    auto handle_one = [&](int32_t raw_e) noexcept -> bool {
                                        if (__builtin_expect(raw_e < 0, 0)) return false;
                                        const uint32_t ci_u = static_cast<uint32_t>(raw_e) - w_u;
                                        if (__builtin_expect(ci_u >= ci_lim, 0)) return true;
                                        const uint32_t ent = ctab_r[ci_u];
                                        uint32_t uid;
                                        if (__builtin_expect((ent & 0xFFFF0000u) == ep_hi, 1)) {
                                            uid = ent & 0xFFFFu;
                                        } else {
                                            int32_t lb = 0, sl = 0;
                                            div_mod_fn(static_cast<int32_t>(ci_u), lb, sl);
                                            if (__builtin_expect(lb >= rb, 0)) return true;
                                            const int32_t phys = bt_r[lb];
                                            if (__builtin_expect(phys < 0 || phys >= n_cb, 0)) return true;
                                            uid = u_tot++;
                                            ctab_r[ci_u] = ep_hi | uid;
                                            const uint32_t ti = uid >> 10u;
                                            if (__builtin_expect(ti >= n_qc_tiles, 0)) {
                                                while (n_qc_tiles <= ti) w_alloc_tile(qc);
                                                sync_row_mask_alloc();
                                            }
                                            uint32_t* const b = qc_ptrs[ti];
                                            const uint32_t loc = uid & 1023u;
                                            b[loc] = static_cast<uint32_t>(phys);
                                            b[1024u + loc] = static_cast<uint32_t>(sl);
                                        }
                                        set_row_bit(uid);
                                        return true;
                                    };
                                    int32_t s = w;
                                    for (; s + 4 <= sc; s += 4) {
                                        if constexpr (decltype(do_prefetch)::value) {
#if defined(__GNUC__) || defined(__clang__)
                                            if (s + 16 < sc) {
                                                const uint32_t pf0 = static_cast<uint32_t>(lst_r[s + 12]) - w_u;
                                                const uint32_t pf1 = static_cast<uint32_t>(lst_r[s + 13]) - w_u;
                                                const uint32_t pf2 = static_cast<uint32_t>(lst_r[s + 14]) - w_u;
                                                const uint32_t pf3 = static_cast<uint32_t>(lst_r[s + 15]) - w_u;
                                                if (pf0 < ci_lim) __builtin_prefetch(ctab_r + pf0, 0, 1);
                                                if (pf1 < ci_lim) __builtin_prefetch(ctab_r + pf1, 0, 1);
                                                if (pf2 < ci_lim) __builtin_prefetch(ctab_r + pf2, 0, 1);
                                                if (pf3 < ci_lim) __builtin_prefetch(ctab_r + pf3, 0, 1);
                                            }
#endif
                                        }
                                        const int32_t  e0 = lst_r[s + 0];
                                        const int32_t  e1 = lst_r[s + 1];
                                        const int32_t  e2 = lst_r[s + 2];
                                        const int32_t  e3 = lst_r[s + 3];
                                        const uint32_t c0 = static_cast<uint32_t>(e0) - w_u;
                                        const uint32_t c1 = static_cast<uint32_t>(e1) - w_u;
                                        const uint32_t c2 = static_cast<uint32_t>(e2) - w_u;
                                        const uint32_t c3 = static_cast<uint32_t>(e3) - w_u;
                                        if (__builtin_expect(n_qc_tiles <= kRowMaskMaxTiles &&
                                                                 ((c0 < ci_lim) & (c1 < ci_lim) & (c2 < ci_lim) &
                                                                  (c3 < ci_lim)),
                                                             1)) {
                                            const uint32_t v0 = ctab_r[c0];
                                            const uint32_t v1 = ctab_r[c1];
                                            const uint32_t v2 = ctab_r[c2];
                                            const uint32_t v3 = ctab_r[c3];
                                            if (__builtin_expect(((v0 ^ ep_hi) | (v1 ^ ep_hi) | (v2 ^ ep_hi) |
                                                                  (v3 ^ ep_hi)) < 0x10000u,
                                                                 1)) {
                                                const uint32_t u0 = v0 & 0xFFFFu;
                                                const uint32_t u1 = v1 & 0xFFFFu;
                                                const uint32_t u2 = v2 & 0xFFFFu;
                                                const uint32_t u3 = v3 & 0xFFFFu;
                                                row_mask[u0 >> 5u] |= kBit32[u0 & 31u];
                                                row_mask[u1 >> 5u] |= kBit32[u1 & 31u];
                                                row_mask[u2 >> 5u] |= kBit32[u2 & 31u];
                                                row_mask[u3 >> 5u] |= kBit32[u3 & 31u];
                                                continue;
                                            }
                                        }
                                        if (!handle_one(e0)) return;
                                        if (!handle_one(e1)) return;
                                        if (!handle_one(e2)) return;
                                        if (!handle_one(e3)) return;
                                    }
                                    for (; s < sc; ++s) {
                                        if (!handle_one(lst_r[s])) return;
                                    }
                                };
                                auto dispatch_comp = [&](auto div_mod_fn) {
                                    // 4B ctab fits in L1D/L2 for ci_lim <= 32768 (<= 128 KiB); omit prefetch instructions.
                                    if (ci_lim <= 32768u) {
                                        run_comp(div_mod_fn, std::false_type{});
                                    } else {
                                        run_comp(div_mod_fn, std::true_type{});
                                    }
                                };
                                if (bt_pow2) {
                                    dispatch_comp([&](int32_t ci, int32_t& lb, int32_t& sl) noexcept {
                                        lb = ci >> bt_shift;
                                        sl = ci & bt_mask;
                                    });
                                } else {
                                    dispatch_comp([&](int32_t ci, int32_t& lb, int32_t& sl) noexcept {
                                        lb = ci / bt_tok;
                                        sl = ci % bt_tok;
                                    });
                                }
                            }
                            const uint32_t flush_tiles = std::min<uint32_t>(n_qc_tiles, kRowMaskMaxTiles);
                            for (uint32_t k = 0u; k < flush_tiles; ++k) {
                                std::memcpy(qc_m_ptrs[k], row_mask + size_t(k) * kMmeAttnMaskW,
                                            kMmeAttnMaskW * sizeof(uint32_t));
                            }
                        }
                    } else {
                        const bool bt_pow2_f = bt_tok > 0 && (bt_tok & (bt_tok - 1)) == 0;
                        const int32_t bt_shift_f = bt_pow2_f ? __builtin_ctz(static_cast<unsigned>(bt_tok)) : 0;
                        const int32_t bt_mask_f  = bt_tok - 1;
                        w_reset_ht();
                        for (uint32_t q = q0; q < q1; ++q) {
                            const uint32_t ql = q - q0;
                            const int32_t kv_len = seq_meta[size_t(q) * 4u + 0u];
                            const int32_t q_pos  = seq_meta[size_t(q) * 4u + 1u];
                            const int32_t sc     = std::min<int32_t>(seq_meta[size_t(q) * 4u + 3u],
                                                                     static_cast<int32_t>(lp.list_width));
                            const int32_t slot   = h_row_slots[q];
                            if (q_pos < 0 || sc <= 0 || kv_len <= 0) continue;
                            const int32_t qw = (w > 0) ? (q_pos % w) : 0;
                            const int32_t qr = (w > 0) ? (q_pos % rr) : 0;
                            const int32_t oldest = (w > 0) ? (qw + 1) : 0;
                            const int32_t rslot = (w > 0 && slot >= 0 && slot < rs) ? slot : -1;
                            const int32_t* bt_row = (needs_bt && slot >= 0) ? w_lookup_bt(slot) : nullptr;
                            const int32_t* lst = (mask_ptr != nullptr && q >= mask_base_q && q < mask_end_q)
                                                     ? (mask_ptr + size_t(q - mask_base_q) * lp.list_width)
                                                     : nullptr;
                            cur_m_row_off = 2048u + ql * kMmeAttnMaskW;
                            for (uint32_t k = 0u; k < n_qc_tiles; ++k) {
                                qc_m_ptrs[k] = qc_ptrs[k] + cur_m_row_off;
                            }

                            for (int32_t s = 0; s < sc; ++s) {
                                int32_t e = -1;
                                if (s < w) {
                                    int32_t cand = oldest + s;
                                    if (cand >= w) cand -= w;
                                    e = (cand > q_pos) ? -1 : cand;
                                } else if (all_comp_dense) {
                                    e = (s < kv_len) ? s : -1;
                                } else if (lst != nullptr) {
                                    e = lst[s];
                                    if (w > 0 && e < 0) break;
                                }
                                if (e < 0 || e >= kv_len) continue;
                                int32_t pb = 0, sl = -1;
                                if (e < w) {
                                    if (e <= q_pos && rslot >= 0) {
                                        int32_t back = qw - e;
                                        if (back < 0) back += w;
                                        int32_t row = qr - back;
                                        if (row < 0) row += rr;
                                        pb = ~rslot;
                                        sl = row;
                                    }
                                } else {
                                    const int32_t ci = e - w;
                                    const int32_t lb = bt_pow2_f ? (ci >> bt_shift_f) : (ci / bt_tok);
                                    if (lb < rb && bt_row != nullptr) {
                                        const int32_t phys = bt_row[lb];
                                        if (phys >= 0 && phys < n_cb) { pb = phys; sl = bt_pow2_f ? (ci & bt_mask_f) : (ci % bt_tok); }
                                    }
                                }
                                if (sl < 0) continue;
                                const uint64_t pkey = (static_cast<uint64_t>(static_cast<uint32_t>(pb)) << 32u) |
                                                      static_cast<uint64_t>(static_cast<uint32_t>(sl));
                                uint32_t uid = 0u;
                                const bool added = w_ht_find_or_insert(pkey, u_tot, uid);
                                const uint32_t ti = uid >> 10u;
                                const uint32_t loc = uid & 1023u;
                                while (n_qc_tiles <= ti) {
                                    w_alloc_tile(qc);
                                }
                                if (added) {
                                    ++u_tot;
                                    uint32_t* const b = qc_ptrs[ti];
                                    b[loc] = static_cast<uint32_t>(pb);
                                    b[1024u + loc] = static_cast<uint32_t>(sl);
                                }
                                qc_m_ptrs[ti][loc >> 5u] |= (1u << (loc & 31u));
                            }
                        }
                    }
                    w_fast_mask_alloc = false;
                    w_alloc_zero_rows = bq;
                    if (n_qc_tiles == 0u) {
                        w_alloc_tile(qc);
                    }
                    static constexpr uint32_t kMidKinds22[22] = {
                        2u,  4u,  5u,  6u,  7u,  8u,  9u,  10u, 11u, 12u, 13u,
                        14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u};
                    const uint32_t max_ch     = mme_attn_max_ch();
                    const bool     use_pp     = mme_attn_pingpong_on() && ((bq > 64u) ? sram128_dual_bank : sram_dual_bank);
                    const bool     rotate_mid = use_pp || (max_ch >= 8192u);
                    const uint32_t mid_mod    = (bq > 64u)
                                                    ? ((max_qc <= 16u) ? 22u : 14u)
                                                    : (((use_pp || max_ch >= 16384u) && max_qc <= (kMaxQChunks / 2u))
                                                           ? 22u
                                                           : ((use_pp || max_ch >= 12288u) ? 10u : 4u));
                    const bool coarse_small_bk = (lp.rows > bq && lp.rows < 256u) && mme_attn_small_coarse_bk_on();
                    for (uint32_t ti = 0u; ti < n_qc_tiles; ++ti) {
                        const uint32_t kind =
                            (n_qc_tiles == 1u)
                                ? 0u
                                : (ti == 0u ? 1u
                                            : (ti + 1u == n_qc_tiles ? 3u
                                                                     : (rotate_mid ? kMidKinds22[(ti - 1u) % mid_mod] : 2u)));
                        uint32_t bk = kMmeAttnBk;
                        if (kind == 0u || kind == 3u) {
                            const uint32_t u_tile = (u_tot > ti * kMmeAttnBk) ? (u_tot - ti * kMmeAttnBk) : 0u;
                            bk = mme_attn_pick_tail_bk(u_tile, coarse_small_bk);
                        }
                        ws.metas[base_meta + ti].kind = kind;
                        ws.metas[base_meta + ti].bk   = bk;
                    }
                    if (u_tot > ws.max_u) ws.max_u = u_tot;
                    qc_spans[qc] = QcSpan{tid, base_meta, n_qc_tiles};
                }
            };

            double pipe_wait_ms = 0.0;
            if (use_pipe_d2h) {
                if (n_thr > 1u && !build_pool) build_pool = std::make_unique<BuildThreadPool>(kMaxBuildWorkers - 1u);
                for (uint32_t s = 0u; s < pipe_n_slices; ++s) {
                    if (pipe_tgt[s] != 0ULL) {
                        const auto tw0 = prof_on ? now() : t_d1;
                        if (!dev.wait_pdma_cg(::ge::kPdmaDev2Host, pipe_tgt[s], 5000.0, err)) return false;
                        __atomic_thread_fence(__ATOMIC_ACQUIRE);
                        if (prof_on) pipe_wait_ms += ms(tw0, now());
                    }
                    cur_slice_beg = pipe_qc_beg[s];
                    cur_slice_cnt = pipe_qc_end[s] - pipe_qc_beg[s];
                    if (cur_slice_cnt == 0u) continue;
                    next_qc_idx.store(0u, std::memory_order_relaxed);
                    const uint32_t s_thr = std::min(n_thr, cur_slice_cnt);
                    if (s_thr <= 1u) {
                        run_worker(0u, 0u, cur_slice_cnt);
                    } else {
                        build_pool->run(s_thr, cur_slice_cnt, run_worker);
                    }
                }
            } else if (n_thr == 1u) {
                run_worker(0u, 0u, n_qchunks);
            } else {
                if (!build_pool) build_pool = std::make_unique<BuildThreadPool>(kMaxBuildWorkers - 1u);
                build_pool->run(n_thr, n_qchunks, run_worker);
            }
            if (prof_on && pipe_wait_ms > 0.0) {
                ma_d2h   += pipe_wait_ms;
                ma_build -= pipe_wait_ms;
            }

            if (shard_mode && shard_sp) {
                size_t total_metas = 0u;
                for (uint32_t t = 0u; t < n_thr; ++t) {
                    total_metas += build_workers[t].metas.size();
                    if (build_workers[t].max_u > layer_max_u) layer_max_u = build_workers[t].max_u;
                    if (prof_on) ma_fast += build_workers[t].fast_cnt;
                }
                shard_sp->max_u = layer_max_u;
                shard_sp->metas.reserve(total_metas);
                for (uint32_t qc = shard_qcb; qc < shard_qce; ++qc) {
                    const QcSpan& sp = qc_spans[qc];
                    const auto& wm = build_workers[sp.tid].metas;
                    shard_sp->metas.insert(shard_sp->metas.end(),
                                           wm.begin() + static_cast<std::ptrdiff_t>(sp.first),
                                           wm.begin() + static_cast<std::ptrdiff_t>(sp.first + sp.count));
                }
                auto t_sh0 = prof_on ? now() : t_d1;
                if (prof_on) ma_build += ms(t_d1, t_sh0);

                auto st = fail_guard.st;
                const uint8_t tg = pi.tile_group_id[size_t(lid)];
                const size_t sm_bytes = size_t(eff_rows) * 4u * sizeof(int32_t);
                auto olp_matches_seq_meta = [&](const MmeAttnLayerPlan& olp) noexcept -> bool {
                    auto ohm = host_seq_meta.find(olp.seq_meta_va);
                    return ohm != host_seq_meta.end() && ohm->second.ints >= size_t(eff_rows) * 4u &&
                           (ohm->second.ptr == seq_meta || std::memcmp(ohm->second.ptr, seq_meta, sm_bytes) == 0);
                };
                {
                    std::unique_lock<std::mutex> lk(st->mu);
                    if (st->layer_gen[size_t(lid)] == step_gen && st->layer_failed[size_t(lid)] != 0u) {
                        if (err != nullptr) *err = "mme_attn: sharded build peer failed";
                        return false;
                    }
                    auto& rv = st->shards[size_t(lid)];
                    if (rv.gen != step_gen) {
                        rv.gen     = step_gen;
                        rv.arrived = 0u;
                        for (auto& sl : rv.slices) sl.reset();
                    }
                    rv.slices[rank] = shard_sp;
                    ++rv.arrived;
                    if (rv.arrived == world) {
                        auto assembled = std::make_shared<SharedLayerTiles>();
                        assembled->bq        = bq;
                        assembled->built_tag = (1ULL << 63u) | (++st->shard_tag_seq);
                        size_t all_cnt = 0u;
                        uint32_t all_max_u = 0u;
                        for (uint32_t r_idx = 0u; r_idx < world; ++r_idx) {
                            const auto& rs_sp = rv.slices[r_idx];
                            if (rs_sp) {
                                all_cnt += rs_sp->metas.size();
                                if (rs_sp->max_u > all_max_u) all_max_u = rs_sp->max_u;
                            }
                        }
                        assembled->max_u = all_max_u;
                        assembled->metas.reserve(all_cnt);
                        for (uint32_t r_idx = 0u; r_idx < world; ++r_idx) {
                            const auto& rs_sp = rv.slices[r_idx];
                            assembled->shard_refs[r_idx] = rs_sp;
                            if (!rs_sp) continue;
                            const uint32_t base_slot = r_idx * shard_slab_stride;
                            for (uint32_t t = 0u; t < shard_slab_stride && (base_slot + t) < kMaxSharedSlabs; ++t) {
                                if (rs_sp->slab_used[t] > 0u) {
                                    assembled->slab_ptrs[base_slot + t] = rs_sp->slabs[t].data();
                                    assembled->slab_used[base_slot + t] = rs_sp->slab_used[t];
                                }
                            }
                            for (TileMeta tm : rs_sp->metas) {
                                tm.slab_idx = base_slot + tm.slab_idx;
                                assembled->metas.push_back(tm);
                            }
                        }
                        for (auto& sl : rv.slices) sl.reset();
                        rv.arrived = 0u;
                        shared_sp = assembled;
                        st->layers[size_t(lid)]        = shared_sp;
                        st->layer_failed[size_t(lid)]  = 0u;
                        st->layer_gen[size_t(lid)]     = step_gen;
                        step_local_shared[size_t(lid)] = shared_sp;
                        if (seq_meta != nullptr && tg != 0u) {
                            for (int32_t ol = lid + 1; ol < 128; ++ol) {
                                if (pi.layer_mask[size_t(ol)] == 0u) continue;
                                if (st->layer_gen[size_t(ol)] == step_gen) continue;
                                if (pi.tile_group_id[size_t(ol)] != tg) continue;
                                const MmeAttnLayerPlan& olp = pi.layers.at(ol);
                                if (olp_matches_seq_meta(olp)) {
                                    st->layers[size_t(ol)]        = shared_sp;
                                    st->layer_failed[size_t(ol)]  = 0u;
                                    st->layer_gen[size_t(ol)]     = step_gen;
                                    step_local_shared[size_t(ol)] = shared_sp;
                                }
                            }
                        }
                        lk.unlock();
                        fail_guard.armed = false;
                        st->cv.notify_all();
                    } else {
                        const bool ok_w = st->cv.wait_for(
                            lk, std::chrono::seconds(10),
                            [&] { return st->layer_gen[size_t(lid)] == step_gen; });
                        if (!ok_w || st->layer_failed[size_t(lid)] != 0u || st->layers[size_t(lid)] == nullptr) {
                            if (err != nullptr) *err = "mme_attn: sharded build peer failed or timed out";
                            return false;
                        }
                        shared_sp = st->layers[size_t(lid)];
                        for (int32_t ol = 0; ol < 128; ++ol) {
                            if (pi.layer_mask[size_t(ol)] != 0u &&
                                st->layer_gen[size_t(ol)] == step_gen &&
                                st->layer_failed[size_t(ol)] == 0u &&
                                st->layers[size_t(ol)] != nullptr) {
                                step_local_shared[size_t(ol)] = st->layers[size_t(ol)];
                            }
                        }
                        fail_guard.armed = false;
                    }
                }
                if (prof_on) {
                    ma_sh_wait += ms(t_sh0, now());
                    ma_qchunks += n_qchunks;
                    ma_ntiles  += shared_sp->metas.size();
                    if (shared_sp->max_u > ma_max_u) ma_max_u = shared_sp->max_u;
                }
                run_metas    = shared_sp->metas.data();
                run_cnt      = shared_sp->metas.size();
                for (size_t s = 0u; s < kMaxSharedSlabs; ++s) run_slabs[s] = shared_sp->slab_ptr(s);
                run_slab_tag = shared_sp->built_tag;
            } else if (target_sp) {
                size_t total_metas = 0u;
                for (uint32_t t = 0u; t < n_thr; ++t) {
                    total_metas += build_workers[t].metas.size();
                    if (build_workers[t].max_u > layer_max_u) layer_max_u = build_workers[t].max_u;
                    if (prof_on) ma_fast += build_workers[t].fast_cnt;
                }
                target_sp->bq    = bq;
                target_sp->max_u = layer_max_u;
                target_sp->metas.reserve(total_metas);
                for (uint32_t qc = 0u; qc < n_qchunks; ++qc) {
                    const QcSpan& sp = qc_spans[qc];
                    const auto& wm = build_workers[sp.tid].metas;
                    target_sp->metas.insert(target_sp->metas.end(),
                                            wm.begin() + static_cast<std::ptrdiff_t>(sp.first),
                                            wm.begin() + static_cast<std::ptrdiff_t>(sp.first + sp.count));
                }
                const size_t   cnt_built = target_sp->metas.size();
                const uint32_t mu_built  = target_sp->max_u;
                const uint64_t tag_built = target_sp->built_tag;
                cit = step_packed_tiles
                          .emplace(ckey, CachedTiles{0u, cnt_built, bq, mu_built, tag_built, std::move(target_sp)})
                          .first;
            } else {
                std::array<size_t, kMaxBuildWorkers> slab_bases{};
                size_t add_words = 0u;
                for (uint32_t t = 0u; t < n_thr; ++t) {
                    add_words += build_workers[t].slab_used;
                }
                const size_t need_words = slab_used + add_words;
                if (tile_slab.size() < need_words) {
                    tile_slab.resize(std::max(need_words, tile_slab.size() * 2u + size_t(tile_words) * 64u));
                }
                for (uint32_t t = 0u; t < n_thr; ++t) {
                    const BuildWorkerScratch& ws = build_workers[t];
                    slab_bases[t] = slab_used;
                    if (ws.slab_used > 0u) {
                        std::memcpy(tile_slab.data() + slab_used, ws.slab.data(), ws.slab_used * sizeof(uint32_t));
                        slab_used += ws.slab_used;
                    }
                    if (ws.max_u > layer_max_u) layer_max_u = ws.max_u;
                    if (prof_on) ma_fast += ws.fast_cnt;
                }
                for (uint32_t qc = 0u; qc < n_qchunks; ++qc) {
                    const QcSpan& sp = qc_spans[qc];
                    const auto& wm = build_workers[sp.tid].metas;
                    for (size_t j = 0u; j < sp.count; ++j) {
                        const TileMeta& m = wm[sp.first + j];
                        tile_metas.push_back(TileMeta{m.qc, m.kind, 0u, slab_bases[sp.tid] + m.slab_off, m.bk});
                    }
                }
                const uint64_t tag_built = ++next_built_tag;
                cit = step_packed_tiles
                          .emplace(ckey, CachedTiles{first_meta, tile_metas.size() - first_meta, bq, layer_max_u, tag_built, {}})
                          .first;
            }
        } else if (prof_on) {
            ++ma_hits;
        }
        if (!shard_mode) {
        auto t_b1 = prof_on ? now() : t_d1;
        if (prof_on) {
            ma_build += ms(t_d1, t_b1);
            ma_qchunks += n_qchunks;
            ma_ntiles += cit->second.count;
            if (cit->second.max_u > ma_max_u) ma_max_u = cit->second.max_u;
        }

        if (use_shared && rank == owner_rank) {
            if (!cit->second.shared) {
                auto sp = std::make_shared<SharedLayerTiles>();
                const size_t f0 = cit->second.first;
                const size_t c0 = cit->second.count;
                sp->bq        = cit->second.bq;
                sp->max_u     = cit->second.max_u;
                sp->built_tag = ++next_built_tag;
                sp->metas.resize(c0);
                sp->slabs[0].resize(c0 * tile_words);
                sp->slab_used[0] = c0 * tile_words;
                for (size_t i = 0u; i < c0; ++i) {
                    const TileMeta& src = tile_metas[f0 + i];
                    sp->metas[i] = {src.qc, src.kind, 0u, i * tile_words, src.bk};
                    std::memcpy(sp->slabs[0].data() + i * tile_words, tile_slab.data() + src.slab_off, slot_bytes);
                }
                cit->second.shared = std::move(sp);
            }
            shared_sp = cit->second.shared;
            auto st = fail_guard.st;
            const uint8_t tg = pi.tile_group_id[size_t(lid)];
            const size_t sm_bytes = size_t(eff_rows) * 4u * sizeof(int32_t);
            auto olp_fits_dense = [&](const MmeAttnLayerPlan& olp) noexcept -> bool {
                if (!olp.has_oncard_dense_emit || max_c_cnt <= 0) return false;
                const uint32_t mc = static_cast<uint32_t>(max_c_cnt);
                if (mc > olp.idx_topk || mc > olp.idx_full_slots) return false;
                if (olp.idx_use_cand) {
                    const uint32_t max_nb = (mc + 7u) / 8u;
                    if (max_nb > olp.idx_cand_mc || (max_nb * 8u) > olp.idx_full_slots ||
                        mc > olp.idx_cand_src_slots) {
                        return false;
                    }
                }
                return true;
            };
            auto olp_same_dense_geom = [&](const MmeAttnLayerPlan& olp) noexcept -> bool {
                return olp.sliding_window == lp.sliding_window &&
                       olp.ring_rows == lp.ring_rows &&
                       olp.ring_slots == lp.ring_slots &&
                       olp.block_tokens == lp.block_tokens &&
                       olp.num_cache_blocks == lp.num_cache_blocks &&
                       olp.read_blocks == lp.read_blocks &&
                       olp.idx_ratio == lp.idx_ratio &&
                       olp.list_width == lp.list_width;
            };
            auto olp_matches_seq_meta = [&](const MmeAttnLayerPlan& olp) noexcept -> bool {
                auto ohm = host_seq_meta.find(olp.seq_meta_va);
                return ohm != host_seq_meta.end() && ohm->second.ints >= size_t(eff_rows) * 4u &&
                       (ohm->second.ptr == seq_meta || std::memcmp(ohm->second.ptr, seq_meta, sm_bytes) == 0);
            };
            // On all_comp_dense steps, also clone+remap u_pb by verified constant physical-block delta
            // for later KV-source pools (e.g. L2 -> L8, L14) with identical geometry & seq_meta,
            // cutting redundant builds & cross-rank sh_wait stalls while staying 100% bit-exact.
            struct RemappedBtPool {
                uint64_t                                bt_va = 0ULL;
                std::shared_ptr<const SharedLayerTiles> sp;
            };
            std::vector<RemappedBtPool> remapped_bt_pools;
            if (all_comp_dense && seq_meta != nullptr && shared_sp != nullptr && lp.block_tokens > 0u) {
                struct ActiveSlotSpan {
                    int32_t  slot  = -1;
                    uint32_t q_any = 0u;
                    int32_t  max_c = 0;
                };
                std::vector<ActiveSlotSpan> active_slots;
                for (uint32_t q = 0u; q < eff_rows; ++q) {
                    const int32_t kvl = seq_meta[size_t(q) * 4u + 0u];
                    const int32_t qp  = seq_meta[size_t(q) * 4u + 1u];
                    if (qp < 0 || kvl <= w) continue;
                    const int32_t sl = h_row_slots[q];
                    if (sl < 0) continue;
                    const int32_t cc = kvl - w;
                    bool found = false;
                    for (auto& as : active_slots) {
                        if (as.slot == sl) {
                            if (cc > as.max_c) as.max_c = cc;
                            found = true;
                            break;
                        }
                    }
                    if (!found) active_slots.push_back(ActiveSlotSpan{sl, q, cc});
                }
                if (!active_slots.empty()) {
                    std::vector<std::pair<uint64_t, int32_t>> cand_bt_vas;
                    for (int32_t ol = lid + 1; ol < 128; ++ol) {
                        if (pi.layer_mask[size_t(ol)] == 0u) continue;
                        if (step_local_shared[size_t(ol)] != nullptr) continue;
                        const MmeAttnLayerPlan& olp = pi.layers.at(ol);
                        if (olp.bt_va == lp.bt_va || !olp_same_dense_geom(olp) ||
                            !olp_fits_dense(olp) || !olp_matches_seq_meta(olp)) {
                            continue;
                        }
                        bool dup = false;
                        for (const auto& p : cand_bt_vas) {
                            if (p.first == olp.bt_va) { dup = true; break; }
                        }
                        if (!dup) cand_bt_vas.emplace_back(olp.bt_va, ol);
                    }
                    std::string remap_err;
                    for (const auto& [target_bt_va, rep_ol] : cand_bt_vas) {
                        const MmeAttnLayerPlan& olp = pi.layers.at(rep_ol);
                        bool    have_delta = false;
                        int32_t delta      = 0;
                        bool    all_ok     = true;
                        for (const ActiveSlotSpan& as : active_slots) {
                            const int32_t* bt_src = nullptr;
                            const int32_t* bt_dst = nullptr;
                            if (!get_bt_row_for(lp.bt_va, lp.read_blocks, as.slot, as.q_any, bt_src, &remap_err) ||
                                !get_bt_row_for(target_bt_va, olp.read_blocks, as.slot, as.q_any, bt_dst, &remap_err)) {
                                all_ok = false;
                                break;
                            }
                            const uint32_t max_lb = static_cast<uint32_t>(as.max_c - 1) / lp.block_tokens;
                            if (max_lb >= lp.read_blocks || max_lb >= olp.read_blocks) {
                                all_ok = false;
                                break;
                            }
                            for (uint32_t lb = 0u; lb <= max_lb; ++lb) {
                                const int32_t p_src = bt_src[lb];
                                const int32_t p_dst = bt_dst[lb];
                                if (p_src < 0 || p_dst < 0 || p_dst >= static_cast<int32_t>(olp.num_cache_blocks)) {
                                    all_ok = false;
                                    break;
                                }
                                const int32_t d = p_dst - p_src;
                                if (!have_delta) {
                                    delta      = d;
                                    have_delta = true;
                                } else if (d != delta) {
                                    all_ok = false;
                                    break;
                                }
                            }
                            if (!all_ok) break;
                        }
                        if (all_ok && have_delta) {
                            auto& pool_slot = reuse_shared[size_t(rep_ol)];
                            if (!pool_slot || pool_slot.use_count() != 1) {
                                pool_slot = std::make_shared<SharedLayerTiles>();
                            }
                            pool_slot->metas     = shared_sp->metas;
                            pool_slot->bq        = shared_sp->bq;
                            pool_slot->max_u     = shared_sp->max_u;
                            pool_slot->built_tag = ++next_built_tag;
                            pool_slot->slab_used = shared_sp->slab_used;
                            for (size_t s = 0u; s < kMaxSharedSlabs; ++s) {
                                const size_t u = shared_sp->slab_used[s];
                                if (u > 0u) {
                                    if (pool_slot->slabs[s].size() < u) pool_slot->slabs[s].resize(u);
                                    std::memcpy(pool_slot->slabs[s].data(), shared_sp->slabs[s].data(),
                                                u * sizeof(uint32_t));
                                }
                            }
                            if (delta != 0) {
                                for (const TileMeta& tm : pool_slot->metas) {
                                    uint32_t* const b = pool_slot->slabs[tm.slab_idx].data() + tm.slab_off;
                                    for (uint32_t loc = 0u; loc < kMmeAttnBk; ++loc) {
                                        if (static_cast<int32_t>(b[1024u + loc]) >= 0 &&
                                            static_cast<int32_t>(b[loc]) >= 0) {
                                            b[loc] = static_cast<uint32_t>(static_cast<int32_t>(b[loc]) + delta);
                                        }
                                    }
                                }
                            }
                            remapped_bt_pools.push_back(RemappedBtPool{target_bt_va, pool_slot});
                        }
                    }
                }
            }
            {
                const std::lock_guard<std::mutex> lk(st->mu);
                st->layers[size_t(lid)]       = shared_sp;
                st->layer_failed[size_t(lid)] = 0u;
                st->layer_gen[size_t(lid)]    = step_gen;
                step_local_shared[size_t(lid)] = shared_sp;
                // One-shot broadcast to all layers guaranteed to produce bit-identical packed tiles:
                //   1) Same tile_group_id (same mask_va + k_cache_va + bt_va + KV params), OR
                //   2) Pure sliding-window step (!needs_bt && w > 0): tiles depend ONLY on window ring
                //      params + seq_meta (eliminates 9/10 redundant builds & sh_wait stalls on b=64/96/512!), OR
                //   3) On-card dense compressed step (all_comp_dense): tiles depend ONLY on bt_va + KV/window
                //      params + dense emit guarantee + seq_meta (including candidate layers & delta-remapped pools).
                const bool window_only_bcast = (!needs_bt && w > 0);
                if (seq_meta != nullptr && (tg != 0u || window_only_bcast || all_comp_dense)) {
                    for (int32_t ol = lid + 1; ol < 128; ++ol) {
                        if (pi.layer_mask[size_t(ol)] == 0u) continue;
                        if (st->layer_gen[size_t(ol)] == step_gen) continue;
                        const MmeAttnLayerPlan& olp = pi.layers.at(ol);
                        std::shared_ptr<const SharedLayerTiles> pub_sp;
                        if (tg != 0u && pi.tile_group_id[size_t(ol)] == tg) {
                            pub_sp = shared_sp;
                        } else if (window_only_bcast) {
                            if (olp.sliding_window == lp.sliding_window &&
                                olp.ring_rows == lp.ring_rows &&
                                olp.ring_slots == lp.ring_slots &&
                                olp.list_width == lp.list_width) {
                                pub_sp = shared_sp;
                            }
                        } else if (all_comp_dense && olp_same_dense_geom(olp) && olp_fits_dense(olp)) {
                            if (olp.bt_va == lp.bt_va) {
                                pub_sp = shared_sp;
                            } else {
                                for (const auto& rp : remapped_bt_pools) {
                                    if (rp.bt_va == olp.bt_va) {
                                        pub_sp = rp.sp;
                                        break;
                                    }
                                }
                            }
                        }
                        if (!pub_sp) continue;
                        if (olp_matches_seq_meta(olp)) {
                            st->layers[size_t(ol)]       = pub_sp;
                            st->layer_failed[size_t(ol)] = 0u;
                            st->layer_gen[size_t(ol)]    = step_gen;
                            step_local_shared[size_t(ol)] = pub_sp;
                        }
                    }
                }
            }
            fail_guard.armed = false;
            st->cv.notify_all();
            run_metas    = shared_sp->metas.data();
            run_cnt      = shared_sp->metas.size();
            for (size_t s = 0u; s < kMaxSharedSlabs; ++s) run_slabs[s] = shared_sp->slab_ptr(s);
            run_slab_tag = shared_sp->built_tag;
        } else {
            run_metas    = tile_metas.data() + cit->second.first;
            run_cnt      = cit->second.count;
            run_slabs[0] = tile_slab.data();
            run_slab_tag = cit->second.built_tag;
        }
        } // end if (!shard_mode)
        } // end else (!shared_sp)

        const uint32_t n_qchunks   = (eff_rows + bq - 1u) / bq;
        const uint32_t tile_words  = tile_words_for_bq(bq);
        const uint64_t slot_bytes  = slot_bytes_for_bq(bq);
        const uint32_t max_slots   = max_slots_for_bq(bq);
        const uint32_t scr_bank    = (lid >= 0 && lid < 128) ? (uint32_t(pi.owner_rank[size_t(lid)]) & 1u) : 0u;
        const uint64_t scr_va      = hbm_scr[scr_bank].dev_va;
        const auto t_b1 = prof_on ? now() : t_d0;
        const size_t cnt = run_cnt;
        if (dev.has_async_chain() && n_qchunks <= kMaxQChunks && cnt >= 1u) {
            std::array<uint8_t, kTotalSlots>         used{};
            std::array<const uint32_t*, kTotalSlots> slot_ptr{};
            std::vector<const ::ge::PreparedChain*>& batch_ch = h_batch_ch;
            batch_ch.clear();
            if (batch_ch.capacity() < cnt) batch_ch.reserve(cnt);
            uint32_t flushes_this_layer = 0u;
            bool used_single_fallback = false;
            auto flush_batch = [&](bool is_final) -> bool {
                if (batch_ch.empty()) return true;
                auto t_h0 = prof_on ? now() : t_b1;
                const bool can_reuse_hbm = is_final && flushes_this_layer == 0u && !used_single_fallback &&
                                           run_metas != nullptr && run_slab_tag != 0ULL;
                const bool skip_h2d = can_reuse_hbm &&
                                      last_hbm_scr_metas[scr_bank] == static_cast<const void*>(run_metas) &&
                                      last_hbm_scr_tag[scr_bank] == run_slab_tag &&
                                      last_hbm_scr_cnt[scr_bank] == cnt;
                if (!skip_h2d) {
                    // Only wait for prior compute on THIS scr_bank (group g-2, already finished!), never group g-1!
                    if (hbm_scr_tgt[scr_bank] != 0ULL) {
                        if (!dev.wait_compute_cg(hbm_scr_tgt[scr_bank], 5000.0, err)) return false;
                        hbm_scr_tgt[scr_bank] = 0ULL;
                    }
                    // Coalesce contiguous used slots directly into pinned scratch_host_ptr() with async PDMA + 1 CG wait.
                    auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
                    const uint64_t s_dev = dev.scratch_dev_va();
                    const uint64_t s_cap = dev.scratch_bytes();
                    const bool can_async = (sb != nullptr && s_dev != 0ULL && uint64_t(max_slots) * slot_bytes <= s_cap);
                    uint64_t s_off = 0u;
                    uint64_t last_tgt = 0u;
                    bool pending_h2d = false;
                    uint32_t s = 0u;
                    while (s < max_slots) {
                        if (!used[s]) { ++s; continue; }
                        uint32_t e = s + 1u;
                        while (e < max_slots && used[e]) ++e;
                        const uint32_t run = e - s;
                        const uint64_t run_bytes = uint64_t(run) * slot_bytes;
                        if (can_async) {
                            if (run >= 48u) {
                                if (!build_pool) build_pool = std::make_unique<BuildThreadPool>(kMaxBuildWorkers - 1u);
                                const uint32_t cp_thr = std::min<uint32_t>(4u, std::max(1u, run / 24u));
                                build_pool->run(cp_thr, run, [&](uint32_t /*t*/, uint32_t k0, uint32_t k1) {
                                    for (uint32_t k = k0; k < k1; ++k) {
                                        std::memcpy(sb + s_off + uint64_t(k) * slot_bytes, slot_ptr[s + k], slot_bytes);
                                    }
                                });
                            } else {
                                for (uint32_t k = 0u; k < run; ++k) {
                                    std::memcpy(sb + s_off + uint64_t(k) * slot_bytes, slot_ptr[s + k], slot_bytes);
                                }
                            }
                            if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, scr_va + uint64_t(s) * slot_bytes,
                                                       s_dev + s_off, run_bytes, &last_tgt, err)) {
                                last_hbm_scr_metas[scr_bank] = nullptr;
                                last_hbm_scr_tag[scr_bank]   = 0ULL;
                                last_hbm_scr_cnt[scr_bank]   = 0u;
                                return false;
                            }
                            s_off += run_bytes;
                            pending_h2d = true;
                        } else if (run == 1u) {
                            if (!CompactMoeCache::copy_h2d(dev, scr_va + uint64_t(s) * slot_bytes,
                                                           slot_ptr[s], slot_bytes, err)) {
                                last_hbm_scr_metas[scr_bank] = nullptr;
                                last_hbm_scr_tag[scr_bank]   = 0ULL;
                                last_hbm_scr_cnt[scr_bank]   = 0u;
                                return false;
                            }
                        } else {
                            h_batch_stage.resize(size_t(run) * tile_words);
                            for (uint32_t k = 0u; k < run; ++k) {
                                std::memcpy(h_batch_stage.data() + size_t(k) * tile_words,
                                            slot_ptr[s + k], slot_bytes);
                            }
                            if (!CompactMoeCache::copy_h2d(dev, scr_va + uint64_t(s) * slot_bytes,
                                                           h_batch_stage.data(), size_t(run) * slot_bytes, err)) {
                                last_hbm_scr_metas[scr_bank] = nullptr;
                                last_hbm_scr_tag[scr_bank]   = 0ULL;
                                last_hbm_scr_cnt[scr_bank]   = 0u;
                                return false;
                            }
                        }
                        s = e;
                    }
                    if (pending_h2d && !dev.wait_pdma_cg(::ge::kPdmaHost2Dev, last_tgt, 5000.0, err)) {
                        last_hbm_scr_metas[scr_bank] = nullptr;
                        last_hbm_scr_tag[scr_bank]   = 0ULL;
                        last_hbm_scr_cnt[scr_bank]   = 0u;
                        return false;
                    }
                }
                if (can_reuse_hbm) {
                    last_hbm_scr_metas[scr_bank] = static_cast<const void*>(run_metas);
                    last_hbm_scr_tag[scr_bank]   = run_slab_tag;
                    last_hbm_scr_cnt[scr_bank]   = cnt;
                } else {
                    last_hbm_scr_metas[scr_bank] = nullptr;
                    last_hbm_scr_tag[scr_bank]   = 0ULL;
                    last_hbm_scr_cnt[scr_bank]   = 0u;
                }
                ++flushes_this_layer;
                auto t_h1 = prof_on ? now() : t_b1;
                if (prof_on) {
                    ma_h2d += ms(t_h0, t_h1);
                    ma_sub += batch_ch.size();
                }
                if (!dev.launch_chains_batch_async(batch_ch.data(), batch_ch.size(), err)) return false;
                hbm_scr_tgt[scr_bank] = dev.last_async_chain_target();
                if (is_final) {
                    pending_async_attn = true;
                } else {
                    if (!dev.wait_chain(err, 5000.0)) return false;
                    pending_async_attn = false;
                    hbm_scr_tgt[0] = hbm_scr_tgt[1] = 0ULL;
                }
                if (prof_on) ma_launch += ms(t_h1, now());
                batch_ch.clear();
                used.fill(0u);
                return true;
            };
            bool drain_failed = false;
            auto drain_before_evict = [&]() -> bool {
                if (!batch_ch.empty()) {
                    if (!flush_batch(false)) {
                        drain_failed = true;
                        return false;
                    }
                }
                if (pending_async_attn) {
                    if (!dev.wait_chain(err, 5000.0)) {
                        drain_failed = true;
                        return false;
                    }
                    pending_async_attn = false;
                    hbm_scr_tgt[0] = hbm_scr_tgt[1] = 0ULL;
                }
                return true;
            };
            const bool    use_pingpong   = mme_attn_pingpong_on() && ((bq > 64u) ? sram128_dual_bank : sram_dual_bank);
            const bool    is_deep_bq     = pi.deep_usable && (bq == pi.deep_bq);
            const bool    fp8_sram_ok    = (bq > 64u) ? sram128_fp8_ready : sram_fp8_ready;
            const bool    fp8_pv_sram_ok = (bq > 64u) ? sram128_fp8_pv_ready : fp8_pv_sram_ready;
            const bool    use_fp8        = use_pingpong && bq <= 128u && mme_attn_fp8_on() && fp8_sram_ok &&
                                           (is_deep_bq ? pi.deep_fp8_usable : pi.fp8_usable) && lp.rows >= 256u;
            const bool    use_fp8_pv     = use_fp8 && mme_attn_fp8_pv_on() && fp8_pv_sram_ok &&
                                           (is_deep_bq ? pi.deep_fp8_pv_usable : pi.fp8_pv_usable);
            const uint8_t mode_tag     = !use_fp8 ? kMmeAttnModeBf16
                                                  : (use_fp8_pv ? kMmeAttnModeFp8Pv : kMmeAttnModeFp8Qk);
            if (use_pingpong) {
                const bool     fuse_chunks = mme_attn_fuse_chunks_on();
                const uint32_t max_grp     = fuse_chunks ? mme_attn_max_fused_tiles(use_fp8, use_fp8_pv)
                                                         : kMmeAttnMaxPingPongTiles;
                std::vector<uint32_t>& grp_slots = h_grp_slots;
                grp_slots.clear();
                if (grp_slots.capacity() < max_grp) grp_slots.reserve(max_grp);
                std::array<uint8_t, kTotalSlots> grp_used{};
                auto emit_single_fallback = [&](size_t beg, size_t len) -> bool {
                    if (!drain_before_evict()) return false;
                    used_single_fallback = true;
                    last_hbm_scr_metas[scr_bank] = nullptr;
                    last_hbm_scr_tag[scr_bank]   = 0ULL;
                    last_hbm_scr_cnt[scr_bank]   = 0u;
                    for (size_t k = 0u; k < len; ++k) {
                        const TileMeta& tm_k = run_metas[beg + k];
                        const uint32_t  sl_k = scr_slot(tm_k.qc, tm_k.kind, lp.rows, bq);
                        auto t_h0 = prof_on ? now() : t_b1;
                        if (!CompactMoeCache::copy_h2d(dev, scr_va + uint64_t(sl_k) * slot_bytes,
                                                       run_slabs[tm_k.slab_idx] + tm_k.slab_off, slot_bytes, err)) {
                            return false;
                        }
                        auto t_h1 = prof_on ? now() : t_b1;
                        if (prof_on) ma_h2d += ms(t_h0, t_h1);
                        if (!launch_tile(dev, pi, lp, tm_k.qc, tm_k.kind, tm_k.bk, err, mode_tag, bq)) return false;
                        if (prof_on) {
                            ma_launch += ms(t_h1, now());
                            ++ma_sub;
                        }
                    }
                    return true;
                };
                // Pre-check whether all `cnt` tiles in this layer map to mutually disjoint HBM scratch slots
                // (always true for <= 24 tiles/q_chunk = 24,576 unique keys). When disjoint, progressive temp
                // waves write disjoint slots without waiting on earlier waves and preserve 100% reader skip_h2d.
                bool all_slots_disjoint = (cnt <= max_slots && run_metas != nullptr && run_slab_tag != 0ULL);
                if (all_slots_disjoint) {
                    if (mme_attn_reuse_donor_ecb_on()) {
                        const uint64_t sp_k1 = mix(mix(reinterpret_cast<uintptr_t>(run_metas), run_slab_tag),
                                                   (static_cast<uint64_t>(cnt) << 16u) | bq);
                        const uint64_t sp_k2 = mix(run_slab_tag ^ 0x9e3779b97f4a7c15ULL, lp.rows);
                        auto spit = step_donor_slot_plans.find(sp_k1);
                        if (spit != step_donor_slot_plans.end() && spit->second.key2 == sp_k2) {
                            all_slots_disjoint = spit->second.all_slots_disjoint;
                        } else {
                            std::array<uint8_t, kTotalSlots> seen_sl{};
                            for (size_t k = 0u; k < cnt; ++k) {
                                const uint32_t sl = scr_slot(run_metas[k].qc, run_metas[k].kind, lp.rows, bq);
                                if (seen_sl[sl] != 0u) {
                                    all_slots_disjoint = false;
                                    break;
                                }
                                seen_sl[sl] = 1u;
                            }
                            step_donor_slot_plans[sp_k1] = DonorSlotPlan{sp_k2, all_slots_disjoint, {}};
                        }
                    } else {
                        std::array<uint8_t, kTotalSlots> seen_sl{};
                        for (size_t k = 0u; k < cnt; ++k) {
                            const uint32_t sl = scr_slot(run_metas[k].qc, run_metas[k].kind, lp.rows, bq);
                            if (seen_sl[sl] != 0u) {
                                all_slots_disjoint = false;
                                break;
                            }
                            seen_sl[sl] = 1u;
                        }
                    }
                }
                const bool layer_skip_h2d = all_slots_disjoint &&
                                            last_hbm_scr_metas[scr_bank] == static_cast<const void*>(run_metas) &&
                                            last_hbm_scr_tag[scr_bank] == run_slab_tag &&
                                            last_hbm_scr_cnt[scr_bank] == cnt;
                std::array<uint8_t, kTotalSlots> layer_written{};
                size_t skip_temp_at = SIZE_MAX;

                size_t i = 0u;
                while (i < cnt) {
                    const uint32_t qc0 = run_metas[i].qc;
                    grp_slots.clear();
                    while ((i + grp_slots.size()) < cnt && grp_slots.size() < max_grp) {
                        const size_t    idx  = i + grp_slots.size();
                        const TileMeta& tm_g = run_metas[idx];
                        if (!fuse_chunks && tm_g.qc != qc0) break;
                        // Avoid splitting a q_chunk mid-way across two fused chains when the next
                        // q_chunk would fit cleanly in the following chain.
                        if (fuse_chunks && !grp_slots.empty() && tm_g.qc != run_metas[idx - 1u].qc) {
                            uint32_t next_qc_len = 0u;
                            while ((idx + next_qc_len) < cnt && run_metas[idx + next_qc_len].qc == tm_g.qc &&
                                   next_qc_len <= max_grp) {
                                ++next_qc_len;
                            }
                            if (next_qc_len <= max_grp && (grp_slots.size() + next_qc_len) > max_grp) break;
                        }
                        const uint32_t sl = scr_slot(tm_g.qc, tm_g.kind, lp.rows, bq);
                        if (grp_used[sl] != 0u) break;
                        grp_used[sl] = 1u;
                        grp_slots.push_back(sl);
                    }
                    for (uint32_t sl : grp_slots) grp_used[sl] = 0u;
                    const uint32_t g_n = static_cast<uint32_t>(grp_slots.size());
                    bool slot_busy = (batch_ch.size() >= max_slots);
                    for (uint32_t k = 0u; !slot_busy && k < g_n; ++k) {
                        if (used[grp_slots[k]]) slot_busy = true;
                    }
                    if (slot_busy) {
                        if (!flush_batch(false)) return false;
                    }
                    const ::ge::PreparedChain* ch =
                        (g_n == 1u)
                            ? find_cached_tile(pi, lp, qc0, run_metas[i].kind, run_metas[i].bk, mode_tag, bq)
                            : find_cached_group(pi, lp, run_metas + i, g_n, mode_tag, bq);

                    // Adaptive N-hit promotion for dynamic BF16/FP8 fused chains (BANZ_DSV41_MME_ATTN_PROMOTE_HITS,
                    // default 2; 0 = always temp-fast): kick hbm_scr async PDMA FIRST, then build ops &
                    // fast-compile directly into the host_shared ECB ring (`launch_temp_chain_async` +
                    // `ScopedTempChainPdmaWait`) so CPU ECB compile overlaps with PDMA H2D with zero SCAL
                    // slab alloc, zero sync ECB H2D, and zero `drain_before_evict()` stall.
                    // When `BANZ_DSV41_MME_ATTN_PROG_WAVE=1` (default ON), split large 1-shot chains into
                    // geometric progressive waves (`16 -> 40 -> 96 -> 224 -> max_grp`) on q_chunk boundaries
                    // so Wave 0 gets GPU running in ~0.2 ms and Waves 1..N compile+H2D overlap behind GPU compute!
                    const uint32_t prom_thr = mme_attn_promote_hits();
                    if (ch == nullptr && i != skip_temp_at && mme_attn_temp_first_on() &&
                        batch_ch.empty() && !used_single_fallback && g_n >= 2u && prom_thr != 1u) {
                        const ChainKeyPair kp = group_chain_key(pi, lp, run_metas + i, g_n, mode_tag, bq);
                        auto sit = seen_group_keys.find(kp.k1);
                        uint32_t prior_hits = (sit != seen_group_keys.end() && sit->second.key2 == kp.k2)
                                                  ? sit->second.hits
                                                  : 0u;
                        const bool use_temp_now = (prom_thr == 0u) || (prior_hits + 1u < prom_thr);
                        if (use_temp_now) {
                            if (prom_thr > 0u) {
                                if (seen_group_keys.size() >= 16384u) seen_group_keys.clear();
                                seen_group_keys[kp.k1] = SeenGroupEntry{kp.k2, prior_hits + 1u};
                            }
                            // Split into progressive waves ONLY when this layer drained the GPU (empty queue, so
                            // Wave 0 kicks silicon in ~60-120 us while Wave 1 overlaps behind GPU compute). Reader
                            // layers (`!layer_drained_gpu`) submit in ONE temp chain, cutting doorbell/SOB overhead
                            // and temp ECB ring slot consumption by 2-3x.
                            const uint32_t prog_min_n = (bq > 64u) ? 14u : 24u;
                            const bool use_prog = mme_attn_prog_wave_on() && layer_drained_gpu &&
                                                  fuse_chunks && g_n >= prog_min_n;
                            static constexpr uint32_t kProgCaps64[4]  = {16u, 80u, 224u, kMmeAttnMaxFusedTilesCap};
                            static constexpr uint32_t kProgCaps128[4] = {8u, 64u, 224u, kMmeAttnMaxFusedTilesCap};
                            const uint32_t* prog_caps = (bq > 64u) ? kProgCaps128 : kProgCaps64;
                            size_t       wi    = i;
                            const size_t w_end = i + g_n;
                            uint32_t     w_idx = 0u;
                            bool         prog_fell_back = false;

                            while (wi < w_end) {
                                uint32_t w_n = static_cast<uint32_t>(w_end - wi);
                                if (use_prog) {
                                    const uint32_t cap =
                                        std::min<uint32_t>(prog_caps[std::min<uint32_t>(w_idx, 3u)], max_grp);
                                    w_n = 0u;
                                    while ((wi + w_n) < w_end) {
                                        const uint32_t cur_qc = run_metas[wi + w_n].qc;
                                        uint32_t qc_len = 0u;
                                        while ((wi + w_n + qc_len) < w_end &&
                                               run_metas[wi + w_n + qc_len].qc == cur_qc) {
                                            ++qc_len;
                                        }
                                        if (w_n > 0u && (w_n + qc_len) > cap) break;
                                        w_n += qc_len;
                                        if (w_n >= cap) break;
                                    }
                                    const size_t rem_after = w_end - (wi + w_n);
                                    const size_t absorb_lim = (w_idx == 0u) ? 4u : 12u;
                                    if (rem_after > 0u && rem_after <= absorb_lim && (w_n + rem_after) <= max_grp) {
                                        w_n += static_cast<uint32_t>(rem_after);
                                    }
                                }

                                uint32_t min_sl = max_slots;
                                uint32_t max_sl = 0u;
                                bool wave_collides = false;
                                const size_t rel_base = wi - i;
                                for (uint32_t k = 0u; k < w_n; ++k) {
                                    const TileMeta& tm_k = run_metas[wi + k];
                                    const uint32_t  sl_k = grp_slots[rel_base + k];
                                    used[sl_k]           = 1u;
                                    slot_ptr[sl_k]       = run_slabs[tm_k.slab_idx] + tm_k.slab_off;
                                    if (sl_k < min_sl) min_sl = sl_k;
                                    if (sl_k > max_sl) max_sl = sl_k;
                                    if (layer_written[sl_k] != 0u) wave_collides = true;
                                }

                                auto t_h0 = prof_on ? now() : t_b1;
                                const bool skip_h2d = layer_skip_h2d;
                                uint64_t h2d_tgt     = 0ULL;
                                bool     pending_h2d = false;
                                bool     h2d_ok      = true;
                                if (!skip_h2d) {
                                    if ((flushes_this_layer == 0u || wave_collides) && hbm_scr_tgt[scr_bank] != 0ULL) {
                                        if (!dev.wait_compute_cg(hbm_scr_tgt[scr_bank], 5000.0, err)) return false;
                                        hbm_scr_tgt[scr_bank] = 0ULL;
                                        layer_written.fill(0u);
                                    }
                                    auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
                                    const uint64_t s_dev = dev.scratch_dev_va();
                                    const uint64_t s_cap = dev.scratch_bytes();
                                    const bool can_async = (sb != nullptr && s_dev != 0ULL &&
                                                            uint64_t(w_n) * slot_bytes <= s_cap);
                                    uint64_t s_off = 0ULL;
                                    uint32_t s = min_sl;
                                    const uint32_t s_lim = max_sl + 1u;
                                    while (s < s_lim && h2d_ok) {
                                        if (!used[s]) { ++s; continue; }
                                        uint32_t e = s + 1u;
                                        while (e < s_lim && used[e]) ++e;
                                        const uint32_t run = e - s;
                                        const uint64_t run_bytes = uint64_t(run) * slot_bytes;
                                        if (can_async) {
                                            if (run >= 48u) {
                                                if (!build_pool) build_pool = std::make_unique<BuildThreadPool>(kMaxBuildWorkers - 1u);
                                                const uint32_t cp_thr = std::min<uint32_t>(4u, std::max(1u, run / 24u));
                                                build_pool->run(cp_thr, run, [&](uint32_t /*t*/, uint32_t k0, uint32_t k1) {
                                                    for (uint32_t k = k0; k < k1; ++k) {
                                                        std::memcpy(sb + s_off + uint64_t(k) * slot_bytes, slot_ptr[s + k], slot_bytes);
                                                    }
                                                });
                                            } else {
                                                for (uint32_t k = 0u; k < run; ++k) {
                                                    std::memcpy(sb + s_off + uint64_t(k) * slot_bytes, slot_ptr[s + k], slot_bytes);
                                                }
                                            }
                                            if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, scr_va + uint64_t(s) * slot_bytes,
                                                                       s_dev + s_off, run_bytes, &h2d_tgt, err)) {
                                                h2d_ok = false;
                                                break;
                                            }
                                            s_off += run_bytes;
                                            pending_h2d = true;
                                        } else {
                                            h_batch_stage.resize(size_t(run) * tile_words);
                                            for (uint32_t k = 0u; k < run; ++k) {
                                                std::memcpy(h_batch_stage.data() + size_t(k) * tile_words,
                                                            slot_ptr[s + k], slot_bytes);
                                            }
                                            if (!CompactMoeCache::copy_h2d(dev, scr_va + uint64_t(s) * slot_bytes,
                                                                           h_batch_stage.data(), size_t(run) * slot_bytes, err)) {
                                                h2d_ok = false;
                                                break;
                                            }
                                        }
                                        s = e;
                                    }
                                    if (!h2d_ok) {
                                        last_hbm_scr_metas[scr_bank] = nullptr;
                                        last_hbm_scr_tag[scr_bank]   = 0ULL;
                                        last_hbm_scr_cnt[scr_bank]   = 0u;
                                        return false;
                                    }
                                    for (uint32_t k = 0u; k < w_n; ++k) {
                                        layer_written[grp_slots[rel_base + k]] = 1u;
                                    }
                                }
                                auto t_h1 = prof_on ? now() : t_b1;
                                if (prof_on) ma_h2d += ms(t_h0, t_h1);

                                std::string tmp_err;
                                bool tmp_ok = false;
                                const bool try_donor_bin =
                                    mme_attn_donor_ecb_patch_on() && mme_attn_reuse_donor_ecb_on() &&
                                    mode_tag == kMmeAttnModeBf16 && run_metas != nullptr &&
                                    run_slab_tag != 0ULL && dev.has_async_chain() && !use_prog && w_n >= 2u;
                                if (try_donor_bin) {
                                    uint64_t dk1 = 0ULL, dk2 = 0ULL;
                                    compute_donor_keys(pi, lp, run_metas, run_slab_tag, wi, w_n, bq, scr_bank, dk1, dk2);
                                    auto dit = step_donor_ops.find(dk1);
                                    if (dit != step_donor_ops.end() && dit->second.key2 == dk2 &&
                                        dit->second.scale_log2e_bits == lp.scale_log2e_bits &&
                                        dit->second.scr_bank == scr_bank) {
                                        DonorOpsEntry& dent = dit->second;
                                        if (!dent.compiled_ecb.attempted) {
                                            (void)compile_donor_ecb(dev, lp, dent);
                                        }
                                        if (dent.compiled_ecb.valid &&
                                            dispatch_donor_compiled_ecb(dev, lp, dent.compiled_ecb, pending_h2d,
                                                                        h2d_tgt, &tmp_err)) {
                                            tmp_ok = true;
                                            ++donor_ecb_hits;
                                            ++donor_ecb_patch_hits;
                                        }
                                    } else if (has_future_donor_reader(pi, lid, scr_bank, lp.scale_log2e_bits)) {
                                        const DonorOpsEntry* dummy_ent = nullptr;
                                        uint64_t             dummy_sig = 0ULL;
                                        (void)build_or_reuse_donor_ops(pi, lp, run_metas, run_slab_tag, wi, w_n,
                                                                       mode_tag, bq, scr_bank, &dummy_ent, &dummy_sig);
                                        auto ins_it = step_donor_ops.find(dk1);
                                        if (ins_it != step_donor_ops.end() && ins_it->second.key2 == dk2 &&
                                            ins_it->second.scale_log2e_bits == lp.scale_log2e_bits &&
                                            ins_it->second.scr_bank == scr_bank) {
                                            DonorOpsEntry& dent = ins_it->second;
                                            if (!dent.compiled_ecb.attempted) {
                                                (void)compile_donor_ecb(dev, lp, dent);
                                            }
                                            if (dent.compiled_ecb.valid &&
                                                dispatch_donor_compiled_ecb(dev, lp, dent.compiled_ecb, pending_h2d,
                                                                            h2d_tgt, &tmp_err)) {
                                                tmp_ok = true;
                                            }
                                        }
                                    }
                                }
                                if (!tmp_ok && !dev.poisoned()) {
                                    tmp_err.clear();
                                    const DonorOpsEntry* donor_ent = nullptr;
                                    uint64_t             donor_sig = 0ULL;
                                    const std::vector<::ge::ChainOpSpec>* ops_ptr =
                                        build_or_reuse_donor_ops(pi, lp, run_metas, run_slab_tag, wi, w_n, mode_tag, bq,
                                                                 scr_bank, &donor_ent, &donor_sig);
                                    // Unlock zero-shadow, zero-hash `fast_1box_shadow` broadcast in
                                    // `launch_temp_chain_async` by disabling QMAN delta compaction on 1-shot
                                    // temp chains while keeping single-WREG_BULK MME compaction ON.
                                    // `launch_temp_chain_async` automatically retries with delta compaction if
                                    // `total_bytes > half_size` (100% fail-closed).
                                    ::ge::ChainBuildOptions tmp_opts = mme_attn_chain_opts();
                                    if (mme_attn_temp_fast_on() && compact_moe_temp_ecb_fast_compile_on()) {
                                        tmp_opts.enable_qman_delta_compaction = false;
                                    }
                                    {
                                        ScopedTempChainPdmaWait pdma_wait(
                                            (pending_h2d && h2d_tgt != 0ULL) ? &dev : nullptr,
                                            (pending_h2d && h2d_tgt != 0ULL) ? &h2d_tgt : nullptr,
                                            5000.0);
                                        tmp_ok = dev.launch_temp_chain_async(*ops_ptr, tmp_opts, &tmp_err, 5000.0);
                                    }
                                    if (tmp_ok && wi == i && w_n == g_n) {
                                        schedule_async_reader_prep(pi, lid, donor_sig, donor_ent);
                                    }
                                }
                                if (tmp_ok) {
                                    if (pending_h2d && h2d_tgt != 0ULL) {
                                        if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, h2d_tgt, 5000.0, err)) {
                                            last_hbm_scr_metas[scr_bank] = nullptr;
                                            last_hbm_scr_tag[scr_bank]   = 0ULL;
                                            last_hbm_scr_cnt[scr_bank]   = 0u;
                                            return false;
                                        }
                                        h2d_tgt = 0ULL;
                                    }
                                    hbm_scr_tgt[scr_bank] = dev.last_async_chain_target();
                                    pending_async_attn    = true;
                                    ++flushes_this_layer;
                                    if (prof_on) {
                                        ++ma_sub;
                                        ma_launch += ms(t_h1, now());
                                    }
                                    if (min_sl <= max_sl) {
                                        std::memset(used.data() + min_sl, 0, size_t(max_sl - min_sl + 1u));
                                    }
                                    wi += w_n;
                                    ++w_idx;
                                    if (wi == cnt && all_slots_disjoint && !used_single_fallback) {
                                        last_hbm_scr_metas[scr_bank] = static_cast<const void*>(run_metas);
                                        last_hbm_scr_tag[scr_bank]   = run_slab_tag;
                                        last_hbm_scr_cnt[scr_bank]   = cnt;
                                    } else if (!skip_h2d) {
                                        last_hbm_scr_metas[scr_bank] = nullptr;
                                        last_hbm_scr_tag[scr_bank]   = 0ULL;
                                        last_hbm_scr_cnt[scr_bank]   = 0u;
                                    }
                                    continue;
                                }
                                // Fail-closed: wait pending PDMA and fall through cleanly to prepare_cached_group
                                // for the remaining unlaunched tiles starting at `wi`.
                                if (dev.poisoned()) {
                                    if (err != nullptr) *err = std::move(tmp_err);
                                    return false;
                                }
                                if (pending_h2d && h2d_tgt != 0ULL) {
                                    if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, h2d_tgt, 5000.0, err)) return false;
                                }
                                last_hbm_scr_metas[scr_bank] = nullptr;
                                last_hbm_scr_tag[scr_bank]   = 0ULL;
                                last_hbm_scr_cnt[scr_bank]   = 0u;
                                if (min_sl <= max_sl) {
                                    std::memset(used.data() + min_sl, 0, size_t(max_sl - min_sl + 1u));
                                }
                                i              = wi;
                                skip_temp_at   = wi;
                                prog_fell_back = true;
                                break;
                            }
                            if (!prog_fell_back) {
                                i = w_end;
                                continue;
                            }
                            continue;
                        }
                    }

                    if (ch == nullptr) {
                        ch = (g_n == 1u)
                                 ? prepare_cached_tile(dev, pi, lp, qc0, run_metas[i].kind, run_metas[i].bk,
                                                       drain_before_evict, mode_tag, bq)
                                 : prepare_cached_group(dev, pi, lp, run_metas + i, g_n, drain_before_evict, mode_tag, bq);
                        if (drain_failed) return false;
                        if (ch == nullptr) {
                            // If a large multi-chunk fused chain couldn't fit in the slab, degrade cleanly
                            // to per-q_chunk ping-pong chains before falling back to single-tile launches.
                            if (fuse_chunks && g_n > kMmeAttnMaxPingPongTiles) {
                                size_t sub = i;
                                const size_t sub_end = i + g_n;
                                while (sub < sub_end) {
                                    const uint32_t sqc = run_metas[sub].qc;
                                    uint32_t sn = 0u;
                                    while ((sub + sn) < sub_end && run_metas[sub + sn].qc == sqc &&
                                           sn < kMmeAttnMaxPingPongTiles) {
                                        ++sn;
                                    }
                                    bool sub_busy = (batch_ch.size() >= max_slots);
                                    for (uint32_t k = 0u; !sub_busy && k < sn; ++k) {
                                        if (used[scr_slot(run_metas[sub + k].qc, run_metas[sub + k].kind, lp.rows, bq)]) {
                                            sub_busy = true;
                                        }
                                    }
                                    if (sub_busy) {
                                        if (!flush_batch(false)) return false;
                                    }
                                    const ::ge::PreparedChain* sch =
                                        (sn == 1u)
                                            ? find_cached_tile(pi, lp, sqc, run_metas[sub].kind, run_metas[sub].bk,
                                                               mode_tag, bq)
                                            : find_cached_group(pi, lp, run_metas + sub, sn, mode_tag, bq);
                                    if (sch == nullptr) {
                                        sch = (sn == 1u)
                                                  ? prepare_cached_tile(dev, pi, lp, sqc, run_metas[sub].kind,
                                                                        run_metas[sub].bk, drain_before_evict, mode_tag, bq)
                                                  : prepare_cached_group(dev, pi, lp, run_metas + sub, sn,
                                                                         drain_before_evict, mode_tag, bq);
                                        if (drain_failed) return false;
                                    }
                                    if (sch == nullptr) {
                                        if (!emit_single_fallback(sub, sn)) return false;
                                    } else {
                                        for (uint32_t k = 0u; k < sn; ++k) {
                                            const TileMeta& tm_k = run_metas[sub + k];
                                            const uint32_t  sl_k = scr_slot(tm_k.qc, tm_k.kind, lp.rows, bq);
                                            used[sl_k]           = 1u;
                                            slot_ptr[sl_k]       = run_slabs[tm_k.slab_idx] + tm_k.slab_off;
                                        }
                                        batch_ch.push_back(sch);
                                    }
                                    sub += sn;
                                }
                                i += g_n;
                                continue;
                            }
                            if (!emit_single_fallback(i, g_n)) return false;
                            i += g_n;
                            continue;
                        }
                    }
                    for (uint32_t k = 0u; k < g_n; ++k) {
                        const TileMeta& tm_k = run_metas[i + k];
                        const uint32_t  sl_k = grp_slots[k];
                        used[sl_k]           = 1u;
                        slot_ptr[sl_k]       = run_slabs[tm_k.slab_idx] + tm_k.slab_off;
                    }
                    batch_ch.push_back(ch);
                    i += g_n;
                }
            } else {
                for (size_t i = 0u; i < cnt; ++i) {
                    const TileMeta& tm = run_metas[i];
                    const uint32_t slot = scr_slot(tm.qc, tm.kind, lp.rows, bq);
                    if (used[slot] || batch_ch.size() >= max_slots) {
                        if (!flush_batch(false)) return false;
                    }
                    const ::ge::PreparedChain* ch = find_cached_tile(pi, lp, tm.qc, tm.kind, tm.bk, kMmeAttnModeBf16, bq);
                    if (ch == nullptr) {
                        ch = prepare_cached_tile(dev, pi, lp, tm.qc, tm.kind, tm.bk, drain_before_evict, kMmeAttnModeBf16, bq);
                        if (drain_failed) return false;
                        if (ch == nullptr) {
                            if (!drain_before_evict()) return false;
                            used_single_fallback = true;
                            last_hbm_scr_metas[scr_bank] = nullptr;
                            last_hbm_scr_tag[scr_bank]   = 0ULL;
                            last_hbm_scr_cnt[scr_bank]   = 0u;
                            auto t_h0 = prof_on ? now() : t_b1;
                            if (!CompactMoeCache::copy_h2d(dev, scr_va + uint64_t(slot) * slot_bytes,
                                                           run_slabs[tm.slab_idx] + tm.slab_off, slot_bytes, err)) {
                                return false;
                            }
                            auto t_h1 = prof_on ? now() : t_b1;
                            if (prof_on) ma_h2d += ms(t_h0, t_h1);
                            if (!launch_tile(dev, pi, lp, tm.qc, tm.kind, tm.bk, err, kMmeAttnModeBf16, bq)) return false;
                            if (prof_on) ma_launch += ms(t_h1, now());
                            continue;
                        }
                    }
                    used[slot] = 1u;
                    slot_ptr[slot] = run_slabs[tm.slab_idx] + tm.slab_off;
                    batch_ch.push_back(ch);
                }
            }
            if (!flush_batch(true)) return false;
        } else {
            if (hbm_scr_tgt[scr_bank] != 0ULL) {
                if (!dev.wait_compute_cg(hbm_scr_tgt[scr_bank], 5000.0, err)) return false;
                hbm_scr_tgt[scr_bank] = 0ULL;
            }
            last_hbm_scr_metas[scr_bank] = nullptr;
            last_hbm_scr_tag[scr_bank]   = 0ULL;
            last_hbm_scr_cnt[scr_bank]   = 0u;
            for (size_t i = 0u; i < cnt; ++i) {
                const TileMeta& tm = run_metas[i];
                const uint32_t slot = scr_slot(tm.qc, tm.kind, lp.rows, bq);
                auto t_h0 = prof_on ? now() : t_b1;
                if (!CompactMoeCache::copy_h2d(dev, scr_va + uint64_t(slot) * slot_bytes,
                                               run_slabs[tm.slab_idx] + tm.slab_off, slot_bytes, err)) return false;
                auto t_h1 = prof_on ? now() : t_b1;
                if (prof_on) ma_h2d += ms(t_h0, t_h1);
                if (!launch_tile(dev, pi, lp, tm.qc, tm.kind, tm.bk, err, kMmeAttnModeBf16, bq)) return false;
                if (prof_on) ma_launch += ms(t_h1, now());
            }
        }
        if (prof_on && lid == 39) {
            std::fprintf(stderr,
                         "[PROF_MA] rows=%u eff=%u bq=%u qchunks=%llu tiles=%llu sub=%llu max_u=%llu hit=%llu miss=%llu fast=%llu "
                         "donor_ecb=%llu donor_bin=%llu cascade=%llu ch=%zu wait=%.1f d2h=%.1f sh_wait=%.1f build=%.1f h2d=%.1f launch=%.1f tot=%.1f ms\n",
                         lp.rows, eff_rows, bq, static_cast<unsigned long long>(ma_qchunks),
                         static_cast<unsigned long long>(ma_ntiles), static_cast<unsigned long long>(ma_sub),
                         static_cast<unsigned long long>(ma_max_u), static_cast<unsigned long long>(ma_hits),
                         static_cast<unsigned long long>(ma_miss), static_cast<unsigned long long>(ma_fast),
                         static_cast<unsigned long long>(donor_ecb_hits),
                         static_cast<unsigned long long>(donor_ecb_patch_hits),
                         static_cast<unsigned long long>(cascade_hits),
                         chains.size(), ma_wait, ma_d2h, ma_sh_wait, ma_build, ma_h2d, ma_launch,
                         ma_wait + ma_d2h + ma_sh_wait + ma_build + ma_h2d + ma_launch);
        }
        return true;
    }
};

} // namespace banz::dsv41

