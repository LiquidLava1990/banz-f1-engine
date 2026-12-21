// SPDX-License-Identifier: Apache-2.0
#pragma once
// TP4 Intermediate-Sharded MoE Engine for DeepSeek-V4.1 1214 Low-Latency Decode (`b = 1..8`)
// (`tools/banz_dsv41_tp4_moe.hpp`, `namespace banz::dsv41::tp4moe`).
//
// Motivation:
//   At low decode batch sizes (`b = 1..8`, e.g. `b = 6` with `6 * top_k(6) = 36` routed pairs across
//   384 experts), EP4 (`96` full-width experts/card) suffers binomial straggler skew: a single rank
//   can receive 14-19 active experts while the other 3 wait at the AllReduce barrier.
//   TP4 MoE instead shards all 384 experts along the intermediate dimension (`2304 / 4 = 576/card`):
//     - Identical MXFP4 HBM weight payload per card (`384 * 576 == 96 * 2304`, exact 0 B delta).
//     - Zero straggler skew: all 4 ranks run the exact same sorted unique active expert list `active_e[0..U-1]`.
//     - 4x aggregate HBM bandwidth per active expert across all 4 Gaudi 2 cards.
//     - 4x smaller SRAM weight tiles (`w13 = 5.625 MiB`, `w2 = 2.8125 MiB`), fitting double-buffered
//       `w13_slot[2]` (`11.25 MiB`) + `w2_slot[2]` (`5.625 MiB`) + activation/SwiGLU/FP32-partial tiles
//       in `< 18 MiB` total SRAM (leaving `29+ MiB` of Gaudi 2's 47 MiB budget free).
//     - Exact column-parallel linearity:
//         sum_{r=0..3} W2_r * SwiGLU(W1_r * x, W3_r * x) == W2 * SwiGLU(W1 * x, W3 * x),
//       combined via one canonical rank-order Fast-AR PCIe reduction `(((r0 + r1) + r2) + r3)`
//       with Rank-0-only `shared_down` addition.
//
// Opt-in Controls (fail-closed; default OFF so baseline EP4 paths are untouched):
//   - BANZ_DSV41_TP4_MOE          : "0" default, "1" enables TP4 MoE for `rows <= max_rows`.
//   - BANZ_DSV41_TP4_MOE_MAX_ROWS : Default `8`, clamped to `[1 .. 16]`; rows >= 24 and prefill
//                                   automatically hand back to EP4.

#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace banz::dsv41::tp4moe {

// ============================================================================
// 1. Constants, Model Dimensions & Fail-Closed Env Controls
// ============================================================================

inline constexpr uint32_t kTp4MoeWorldSize          = 4u;
inline constexpr uint32_t kTp4MoeNumLayers          = 40u;
inline constexpr uint32_t kTp4MoeNumExperts         = 384u;
inline constexpr uint32_t kTp4MoeEp4LocalExperts    = 96u;
inline constexpr uint32_t kTp4MoeTopK               = 6u;
inline constexpr uint32_t kTp4MoeHiddenSize         = 5120u;
inline constexpr uint32_t kTp4MoeFullInter          = 2304u;
inline constexpr uint32_t kTp4MoeLocalInter         = 576u; // 2304 / 4 (multiple of 64 & 32)
inline constexpr uint32_t kTp4MoeDefaultMaxRows     = 8u;
inline constexpr uint32_t kTp4MoeMinRows            = 1u;
inline constexpr uint32_t kTp4MoeMaxRowsCap         = 16u;
inline constexpr uint32_t kTp4MoeEp4HandoffMinRows  = 24u;  // b >= 24 & prefill always use EP4
inline constexpr uint32_t kTp4MoeMaxExactU          = 48u;  // Exact-U Host-ECB templates U = 1..48
inline constexpr uint32_t kTp4MoeMaxPlanExperts     = 128u; // Upper bound for b=16 * top_k=6 = 96
inline constexpr uint32_t kTp4MoeMaxSupportedTopK   = 8u;
inline constexpr uint32_t kTp4MoeDefaultTpcCores    = 24u;
inline constexpr uint64_t kTp4MoeSramAlignBytes     = 256ULL;
inline constexpr uint64_t kTp4MoeSramReservedBottom = 256ULL * 1024ULL;       // 256 KiB SCAL guard
inline constexpr uint64_t kTp4MoeMaxSramBytes       = 47ULL * 1024ULL * 1024ULL; // 47 MiB strict cap
inline constexpr uint64_t kTp4MoeG2TotalSramBytes   = 50329600ULL;            // Live Gaudi 2 usable SRAM
inline constexpr uint32_t kTp4MoeInvalidOffset      = 0xFFFFFFFFu;

inline constexpr const char* kEnvTp4Moe        = "BANZ_DSV41_TP4_MOE";
inline constexpr const char* kEnvTp4MoeMaxRows = "BANZ_DSV41_TP4_MOE_MAX_ROWS";

// Kernel symbol used by TP4 MoE unbroken chains (`banz_dsv4_dec_rmw_2op_f8` or TP4-width variant).
// Note: Mode 0 (w13, K=5120, N=1152) uses the existing K=5120 (n_tiles=20) SWZ 0x100 path directly;
// Mode 1 (SwiGLU + w2 unpack for local_inter=576 = 2*256 + 64) requires tail-64 support in the
// compiled TPC ELF (either in `banz_dsv4_dec_rmw_2op_f8` or a dedicated `banz_dsv4_tp4_rmw_2op_f8`).
inline constexpr const char* kTp4MoeDefaultRmwKernelName = "banz_dsv4_dec_rmw_2op_f8";

inline constexpr uint64_t tp4_align_up(uint64_t v, uint64_t align) noexcept {
    return (align == 0ULL) ? v : ((v + align - 1ULL) & ~(align - 1ULL));
}

inline uint32_t tp4_f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

namespace detail {

inline bool parse_strict_u32(const char* raw, uint32_t& out) noexcept {
    if (raw == nullptr || raw[0] == '\0') return false;
    const size_t len = std::strlen(raw);
    if (std::strspn(raw, "0123456789") != len) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    if (errno == ERANGE || end != raw + len || val > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(val);
    return true;
}

} // namespace detail

// Fail-closed opt-in toggle: returns true strictly when `BANZ_DSV41_TP4_MOE=1`.
inline bool tp4_moe_enabled() noexcept {
    const char* v = std::getenv(kEnvTp4Moe);
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Maximum decode row count eligible for TP4 MoE (`BANZ_DSV41_TP4_MOE_MAX_ROWS`).
//   - Unset / empty : returns default 8.
//   - "0" or malformed (non-digits / negative / overflow): fails closed -> returns 0.
//   - Positive integer: clamped to [1 .. 16] (so b >= 24 always routes to EP4).
inline uint32_t tp4_moe_max_rows() noexcept {
    const char* v = std::getenv(kEnvTp4MoeMaxRows);
    if (v == nullptr || v[0] == '\0') {
        return kTp4MoeDefaultMaxRows;
    }
    uint32_t parsed = 0u;
    if (!detail::parse_strict_u32(v, parsed) || parsed == 0u) {
        return 0u;
    }
    if (parsed < kTp4MoeMinRows) return kTp4MoeMinRows;
    if (parsed > kTp4MoeMaxRowsCap) return kTp4MoeMaxRowsCap;
    return parsed;
}

struct Tp4MoeConfig {
    bool     enabled              = false;
    uint32_t max_rows             = kTp4MoeDefaultMaxRows;
    bool     per_expert_va_patch  = true;  // Patch per-expert VAs for non-contiguous .bnzw layouts
    bool     use_sram_partial_acc = true;  // Keep [cap, H] FP32 partial_acc in SRAM (zero HBM RMW)
    uint32_t precompile_max_u     = kTp4MoeMaxExactU; // Exact-U templates U = 1..precompile_max_u
    double   chain_timeout_ms     = 5000.0;

    static Tp4MoeConfig from_env() noexcept {
        Tp4MoeConfig cfg{};
        cfg.enabled  = tp4_moe_enabled();
        cfg.max_rows = tp4_moe_max_rows();
        return cfg;
    }

    // Fail-closed routing predicate deciding TP4 MoE vs EP4 fallback.
    bool should_use_tp4(uint32_t rows,
                        uint32_t world_size,
                        bool is_prefill,
                        bool has_tp4_weights) const noexcept {
        if (!enabled || !has_tp4_weights || is_prefill) return false;
        if (world_size != kTp4MoeWorldSize) return false;
        if (max_rows < kTp4MoeMinRows) return false;
        const uint32_t eff_max = std::min<uint32_t>(max_rows, kTp4MoeMaxRowsCap);
        if (rows < kTp4MoeMinRows || rows > eff_max || rows >= kTp4MoeEp4HandoffMinRows) {
            return false;
        }
        return true;
    }
};

struct Tp4MoeDims {
    uint32_t num_layers     = kTp4MoeNumLayers;
    uint32_t world_size     = kTp4MoeWorldSize;
    uint32_t hidden_size    = kTp4MoeHiddenSize;
    uint32_t full_moe_inter = kTp4MoeFullInter;
    uint32_t local_inter    = kTp4MoeLocalInter;
    uint32_t num_experts    = kTp4MoeNumExperts;
    uint32_t topk           = kTp4MoeTopK;
    float    swiglu_limit   = 10.0f;

    bool valid() const noexcept {
        if (num_layers == 0u || world_size != kTp4MoeWorldSize) return false;
        if (hidden_size == 0u || (hidden_size % 128u) != 0u) return false;
        if (full_moe_inter == 0u || (full_moe_inter % world_size) != 0u) return false;
        if (local_inter != full_moe_inter / world_size) return false;
        if ((local_inter % 64u) != 0u) return false; // MME & MXFP4 block-32 alignment
        if (num_experts == 0u || (num_experts % world_size) != 0u || num_experts > 1024u) return false;
        if (topk == 0u || topk > kTp4MoeMaxSupportedTopK || topk > num_experts) return false;
        return true;
    }

    constexpr uint32_t ep4_local_experts() const noexcept {
        return (world_size > 0u) ? (num_experts / world_size) : 0u;
    }

    // SRAM FP8 linear matrix bytes per sharded expert on one rank.
    constexpr uint64_t w1_shard_fp8_bytes() const noexcept {
        return static_cast<uint64_t>(local_inter) * static_cast<uint64_t>(hidden_size);
    }
    constexpr uint64_t w13_shard_fp8_bytes() const noexcept {
        return 2ULL * w1_shard_fp8_bytes();
    }
    constexpr uint64_t w2_shard_fp8_bytes() const noexcept {
        return static_cast<uint64_t>(local_inter) * static_cast<uint64_t>(hidden_size);
    }

    // HBM MXFP4 packed weights + UE8M0 block-32 scale bytes per sharded expert on one rank.
    constexpr uint64_t w1_shard_mxfp4_packed_bytes() const noexcept {
        return static_cast<uint64_t>(hidden_size / 2u) * static_cast<uint64_t>(local_inter);
    }
    constexpr uint64_t w1_shard_mxfp4_scale_bytes() const noexcept {
        return static_cast<uint64_t>(hidden_size / 32u) * static_cast<uint64_t>(local_inter);
    }
    constexpr uint64_t w13_shard_mxfp4_packed_bytes() const noexcept {
        return 2ULL * w1_shard_mxfp4_packed_bytes();
    }
    constexpr uint64_t w13_shard_mxfp4_scale_bytes() const noexcept {
        return 2ULL * w1_shard_mxfp4_scale_bytes();
    }
    constexpr uint64_t w2_shard_mxfp4_packed_bytes() const noexcept {
        return static_cast<uint64_t>(local_inter / 2u) * static_cast<uint64_t>(hidden_size);
    }
    constexpr uint64_t w2_shard_mxfp4_scale_bytes() const noexcept {
        return static_cast<uint64_t>(local_inter / 32u) * static_cast<uint64_t>(hidden_size);
    }
    constexpr uint64_t expert_shard_mxfp4_total_bytes() const noexcept {
        return w13_shard_mxfp4_packed_bytes() + w13_shard_mxfp4_scale_bytes() +
               w2_shard_mxfp4_packed_bytes() + w2_shard_mxfp4_scale_bytes();
    }

    // Full-width EP4 single-expert MXFP4 packed + UE8M0 scale bytes.
    constexpr uint64_t ep4_full_expert_mxfp4_total_bytes() const noexcept {
        return expert_shard_mxfp4_total_bytes() * static_cast<uint64_t>(world_size);
    }
};

// ============================================================================
// 2. Exact Gaudi 2 SRAM Layout (`Tp4MoeSramLayout`, < 20 MiB << 47 MiB)
// ============================================================================

struct Tp4MoeSramRegion {
    const char* name  = "";
    uint64_t    addr  = 0ULL;
    uint64_t    bytes = 0ULL;
    uint64_t end() const noexcept { return addr + bytes; }
};

class Tp4MoeSramArena {
public:
    Tp4MoeSramArena(uint64_t base_va, uint64_t budget_bytes) noexcept
        : base_(tp4_align_up(base_va, kTp4MoeSramAlignBytes)),
          cursor_(base_),
          budget_(budget_bytes) {}

    uint64_t alloc(const char* name, uint64_t bytes) {
        cursor_ = tp4_align_up(cursor_, kTp4MoeSramAlignBytes);
        const uint64_t a = cursor_;
        const uint64_t padded = tp4_align_up(bytes, kTp4MoeSramAlignBytes);
        cursor_ += padded;
        regions_.push_back(Tp4MoeSramRegion{name, a, padded});
        return a;
    }

    uint64_t base() const noexcept { return base_; }
    uint64_t used_bytes() const noexcept { return cursor_ - base_; }
    uint64_t budget_bytes() const noexcept { return budget_; }
    const std::vector<Tp4MoeSramRegion>& regions() const noexcept { return regions_; }

    bool validate(std::string* err = nullptr) const {
        if (used_bytes() > budget_) {
            if (err != nullptr) {
                *err = "TP4 MoE SRAM layout exceeded budget (" + std::to_string(used_bytes()) +
                       " > " + std::to_string(budget_) + " B)";
            }
            return false;
        }
        for (size_t i = 0u; i < regions_.size(); ++i) {
            if ((regions_[i].addr % kTp4MoeSramAlignBytes) != 0ULL) {
                if (err != nullptr) {
                    *err = std::string("TP4 MoE SRAM region unaligned: ") + regions_[i].name;
                }
                return false;
            }
            for (size_t j = i + 1u; j < regions_.size(); ++j) {
                const bool disjoint =
                    (regions_[i].end() <= regions_[j].addr) || (regions_[j].end() <= regions_[i].addr);
                if (!disjoint) {
                    if (err != nullptr) {
                        *err = std::string("TP4 MoE SRAM region overlap: ") + regions_[i].name +
                               " vs " + regions_[j].name;
                    }
                    return false;
                }
            }
        }
        return true;
    }

private:
    uint64_t                      base_   = 0ULL;
    uint64_t                      cursor_ = 0ULL;
    uint64_t                      budget_ = 0ULL;
    std::vector<Tp4MoeSramRegion> regions_;
};

// 4-Slot Double-Buffered TP4 MoE SRAM Layout:
//   - w13_slot[0..1] : 2 * (2 * 576 * 5120) = 11,796,480 B (11.25 MiB) FP8_143 (each bank w1||w3 contiguous)
//   - w2_slot[0..1]  : 2 * (576 * 5120)     =  5,898,240 B ( 5.625 MiB) FP8_143
//   - x_tile[2], xs_tile[2], gu_raw[2], hq_tile[2], hs_tile[2], out_raw[2], partial_acc[cap_max, H]:
//                      ~0.87 MiB for cap_max=16 (~0.44 MiB for cap_max=8)
//   - Grand total    : ~17.75 MiB (cap_max=16) / ~17.31 MiB (cap_max=8) << 20 MiB << 47 MiB cap!
struct Tp4MoeSramLayout {
    uint64_t base         = 0ULL;
    uint64_t total_bytes  = 0ULL;
    uint64_t free_bytes   = 0ULL; // Free bytes remaining inside 47 MiB cap
    uint32_t cap_max      = kTp4MoeDefaultMaxRows;
    uint64_t w1_half_off  = 0ULL; // Offset from w13_slot[b] to w3 half (= local_inter * hidden_size)

    uint64_t w13_slot[2]  = {0ULL, 0ULL}; // [2 * local_inter, H] FP8_143 (5.625 MiB each)
    uint64_t w2_slot[2]   = {0ULL, 0ULL}; // [local_inter, H] FP8_143     (2.8125 MiB each)
    uint64_t x_tile[2]    = {0ULL, 0ULL}; // [cap_max, H] FP8_143
    uint64_t xs_tile[2]   = {0ULL, 0ULL}; // [cap_max] FP32
    uint64_t gu_raw[2]    = {0ULL, 0ULL}; // [cap_max, 2 * local_inter] BF16
    uint64_t hq_tile[2]   = {0ULL, 0ULL}; // [cap_max, local_inter] FP8_143
    uint64_t hs_tile[2]   = {0ULL, 0ULL}; // [cap_max] FP32
    uint64_t out_raw[2]   = {0ULL, 0ULL}; // [cap_max, H] BF16
    uint64_t partial_acc  = 0ULL;         // [cap_max, H] FP32 in-SRAM partial accumulator

    std::vector<Tp4MoeSramRegion> regions;

    uint64_t w1_slot_va(uint32_t bank) const noexcept { return w13_slot[bank & 1u]; }
    uint64_t w3_slot_va(uint32_t bank) const noexcept { return w13_slot[bank & 1u] + w1_half_off; }

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t cap_max,
                      const Tp4MoeDims& d,
                      Tp4MoeSramLayout& out,
                      std::string* err = nullptr) {
        if (!d.valid()) {
            if (err != nullptr) *err = "Invalid Tp4MoeDims for SRAM layout";
            return false;
        }
        if (cap_max < kTp4MoeMinRows || cap_max > kTp4MoeMaxRowsCap) {
            if (err != nullptr) *err = "TP4 MoE cap_max out of [1 .. 16] bounds";
            return false;
        }
        if (sram_total_bytes <= kTp4MoeSramReservedBottom) {
            if (err != nullptr) *err = "SRAM window too small for 256 KiB SCAL bottom guard";
            return false;
        }

        const uint64_t usable_base = sram_base + kTp4MoeSramReservedBottom;
        const uint64_t budget =
            std::min<uint64_t>(sram_total_bytes - kTp4MoeSramReservedBottom, kTp4MoeMaxSramBytes);
        Tp4MoeSramArena arena(usable_base, budget);

        const uint64_t w13_bytes = d.w13_shard_fp8_bytes(); // 5,898,240 B (5.625 MiB)
        const uint64_t w2_bytes  = d.w2_shard_fp8_bytes();  // 2,949,120 B (2.8125 MiB)
        const uint64_t C         = static_cast<uint64_t>(cap_max);
        const uint64_t H         = static_cast<uint64_t>(d.hidden_size);
        const uint64_t Iloc      = static_cast<uint64_t>(d.local_inter);

        Tp4MoeSramLayout s{};
        s.base        = arena.base();
        s.cap_max     = cap_max;
        s.w1_half_off = d.w1_shard_fp8_bytes();

        s.w13_slot[0] = arena.alloc("tp4_w13_slot0", w13_bytes);
        s.w13_slot[1] = arena.alloc("tp4_w13_slot1", w13_bytes);
        s.w2_slot[0]  = arena.alloc("tp4_w2_slot0", w2_bytes);
        s.w2_slot[1]  = arena.alloc("tp4_w2_slot1", w2_bytes);

        s.x_tile[0]   = arena.alloc("tp4_x_tile0", C * H * 1ULL);
        s.x_tile[1]   = arena.alloc("tp4_x_tile1", C * H * 1ULL);
        s.xs_tile[0]  = arena.alloc("tp4_xs_tile0", C * 4ULL);
        s.xs_tile[1]  = arena.alloc("tp4_xs_tile1", C * 4ULL);
        s.gu_raw[0]   = arena.alloc("tp4_gu_raw0", C * (2ULL * Iloc) * 2ULL);
        s.gu_raw[1]   = arena.alloc("tp4_gu_raw1", C * (2ULL * Iloc) * 2ULL);
        s.hq_tile[0]  = arena.alloc("tp4_hq_tile0", C * Iloc * 1ULL);
        s.hq_tile[1]  = arena.alloc("tp4_hq_tile1", C * Iloc * 1ULL);
        s.hs_tile[0]  = arena.alloc("tp4_hs_tile0", C * 4ULL);
        s.hs_tile[1]  = arena.alloc("tp4_hs_tile1", C * 4ULL);
        s.out_raw[0]  = arena.alloc("tp4_out_raw0", C * H * 2ULL);
        s.out_raw[1]  = arena.alloc("tp4_out_raw1", C * H * 2ULL);
        s.partial_acc = arena.alloc("tp4_partial_acc_f32", C * H * 4ULL);

        if (!arena.validate(err)) return false;
        s.total_bytes = arena.used_bytes();
        s.free_bytes  = (budget >= s.total_bytes) ? (budget - s.total_bytes) : 0ULL;
        s.regions     = arena.regions();
        out           = std::move(s);
        return true;
    }
};

// ============================================================================
// 3. Symmetric 4-Rank Active-Expert Planner (Zero Straggler Skew)
// ============================================================================

struct Tp4ActiveExpertPlan {
    uint32_t rows        = 0u;
    uint32_t cap         = 0u;
    uint32_t top_k       = 0u;
    uint32_t num_experts = 0u;
    uint32_t num_active  = 0u; // U: unique active experts, identical on all 4 ranks
    uint32_t total_pairs = 0u; // Valid (token, expert) pairs across all active experts

    // Strictly ascending sorted global expert IDs [0 .. num_active - 1].
    std::array<int32_t, kTp4MoeMaxPlanExperts>  active_e{};
    // Token count per active expert slot [0 .. num_active - 1].
    std::array<uint16_t, kTp4MoeMaxPlanExperts> tok_counts{};
    // RMW metadata `[cap + 1, num_active]` (slot s at offset `s * (cap + 1)`):
    //   [0, s]     = global expert ID `active_e[s]`
    //   [1 + m, s] = token index `0..rows-1` (strictly ascending), or `-1` terminator.
    std::vector<int32_t> meta_i32;
    // Routing weights `[cap, num_active]` (slot s at offset `s * cap`), `0.0f` for unused entries.
    std::vector<float> tok_w_f32;

    void clear() noexcept {
        rows        = 0u;
        cap         = 0u;
        top_k       = 0u;
        num_experts = 0u;
        num_active  = 0u;
        total_pairs = 0u;
        meta_i32.clear();
        tok_w_f32.clear();
    }

    // Builds the exact symmetric plan from `[top_k, R]` (dim0 = top_k fastest -> element `r * top_k + k`,
    // matching `banz_dsv4_router_f32` and `banz_dsv4_dec_route_rmw_i32`).
    bool build_from_topk_kr(const int32_t* topk_ids_kr,
                            const float* topk_w_kr,
                            uint32_t in_rows,
                            uint32_t in_top_k,
                            uint32_t in_cap,
                            uint32_t in_num_experts = kTp4MoeNumExperts,
                            bool strict_bounds = true,
                            std::string* err = nullptr) {
        return build_impl(topk_ids_kr, topk_w_kr, in_rows, in_top_k, in_cap, in_num_experts,
                          /*k_fastest=*/true, strict_bounds, err);
    }

    // Convenience overload for `[R, top_k]` with dim0 = R fastest (element `k * rows + r`).
    bool build_from_topk_rk(const int32_t* topk_ids_rk,
                            const float* topk_w_rk,
                            uint32_t in_rows,
                            uint32_t in_top_k,
                            uint32_t in_cap,
                            uint32_t in_num_experts = kTp4MoeNumExperts,
                            bool strict_bounds = true,
                            std::string* err = nullptr) {
        return build_impl(topk_ids_rk, topk_w_rk, in_rows, in_top_k, in_cap, in_num_experts,
                          /*k_fastest=*/false, strict_bounds, err);
    }

    // Equality check proving identical plans across all 4 ranks.
    bool equals(const Tp4ActiveExpertPlan& o) const noexcept {
        if (rows != o.rows || cap != o.cap || top_k != o.top_k ||
            num_experts != o.num_experts || num_active != o.num_active ||
            total_pairs != o.total_pairs) {
            return false;
        }
        for (uint32_t s = 0u; s < num_active; ++s) {
            if (active_e[s] != o.active_e[s] || tok_counts[s] != o.tok_counts[s]) return false;
        }
        return meta_i32 == o.meta_i32 && tok_w_f32 == o.tok_w_f32;
    }

private:
    bool build_impl(const int32_t* topk_ids,
                    const float* topk_w,
                    uint32_t in_rows,
                    uint32_t in_top_k,
                    uint32_t in_cap,
                    uint32_t in_num_experts,
                    bool k_fastest,
                    bool strict_bounds,
                    std::string* err) {
        clear();
        if (topk_ids == nullptr || topk_w == nullptr) {
            if (err != nullptr) *err = "Null topk_ids or topk_w pointer";
            return false;
        }
        if (in_rows == 0u || in_rows > kTp4MoeMaxRowsCap) {
            if (err != nullptr) *err = "TP4 MoE planner rows out of [1 .. 16]";
            return false;
        }
        if (in_top_k == 0u || in_top_k > kTp4MoeMaxSupportedTopK) {
            if (err != nullptr) *err = "TP4 MoE planner top_k out of [1 .. 8]";
            return false;
        }
        if (in_cap < in_rows || in_cap > kTp4MoeMaxRowsCap) {
            if (err != nullptr) *err = "TP4 MoE planner cap must satisfy rows <= cap <= 16";
            return false;
        }
        if (in_num_experts == 0u || in_num_experts > 1024u) {
            if (err != nullptr) *err = "TP4 MoE planner num_experts out of [1 .. 1024]";
            return false;
        }

        // Stack-only unique expert collection (zero heap alloc during discovery).
        std::array<uint8_t, 1024> seen{};
        uint32_t u = 0u;
        for (uint32_t r = 0u; r < in_rows; ++r) {
            for (uint32_t k = 0u; k < in_top_k; ++k) {
                const size_t idx = k_fastest ? (static_cast<size_t>(r) * in_top_k + k)
                                             : (static_cast<size_t>(k) * in_rows + r);
                const int32_t eid = topk_ids[idx];
                if (eid < 0) continue; // Inactive / padded token route
                if (static_cast<uint32_t>(eid) >= in_num_experts) {
                    if (strict_bounds) {
                        if (err != nullptr) {
                            *err = "TP4 MoE planner expert ID out of range: " + std::to_string(eid);
                        }
                        return false;
                    }
                    continue;
                }
                if (seen[static_cast<size_t>(eid)] == 0u) {
                    if (u >= kTp4MoeMaxPlanExperts) {
                        if (err != nullptr) *err = "Unique active experts exceeded kTp4MoeMaxPlanExperts";
                        return false;
                    }
                    seen[static_cast<size_t>(eid)] = 1u;
                    active_e[u++] = eid;
                }
            }
        }

        // Canonical ascending global expert order (identical on all 4 ranks).
        std::sort(active_e.begin(), active_e.begin() + static_cast<ptrdiff_t>(u));

        std::array<int16_t, 1024> eid_to_slot{};
        eid_to_slot.fill(-1);
        for (uint32_t s = 0u; s < u; ++s) {
            eid_to_slot[static_cast<size_t>(active_e[s])] = static_cast<int16_t>(s);
            tok_counts[s] = 0u;
        }

        rows        = in_rows;
        cap         = in_cap;
        top_k       = in_top_k;
        num_experts = in_num_experts;
        num_active  = u;

        const uint32_t meta_stride = in_cap + 1u;
        meta_i32.assign(static_cast<size_t>(u) * meta_stride, -1);
        tok_w_f32.assign(static_cast<size_t>(u) * in_cap, 0.0f);
        for (uint32_t s = 0u; s < u; ++s) {
            meta_i32[static_cast<size_t>(s) * meta_stride] = active_e[s];
        }

        // Populate tokens in ascending row order; combine duplicate (row, expert) weights cleanly
        // so `tok_counts[s] <= rows <= cap` always holds and ScatterAdd has zero intra-slot hazard.
        uint32_t pairs = 0u;
        for (uint32_t r = 0u; r < in_rows; ++r) {
            for (uint32_t k = 0u; k < in_top_k; ++k) {
                const size_t idx = k_fastest ? (static_cast<size_t>(r) * in_top_k + k)
                                             : (static_cast<size_t>(k) * in_rows + r);
                const int32_t eid = topk_ids[idx];
                if (eid < 0 || static_cast<uint32_t>(eid) >= in_num_experts) continue;
                const int16_t slot_i = eid_to_slot[static_cast<size_t>(eid)];
                if (slot_i < 0) continue;
                const uint32_t s     = static_cast<uint32_t>(slot_i);
                const float    w     = topk_w[idx];
                const uint32_t cnt   = tok_counts[s];
                const size_t   mbase = static_cast<size_t>(s) * meta_stride;
                const size_t   wbase = static_cast<size_t>(s) * in_cap;

                if (cnt > 0u && meta_i32[mbase + cnt] == static_cast<int32_t>(r)) {
                    tok_w_f32[wbase + (cnt - 1u)] += w;
                } else {
                    if (cnt >= in_cap) {
                        if (err != nullptr) *err = "Expert slot overflowed cap";
                        return false;
                    }
                    meta_i32[mbase + 1u + cnt] = static_cast<int32_t>(r);
                    tok_w_f32[wbase + cnt]     = w;
                    tok_counts[s]              = static_cast<uint16_t>(cnt + 1u);
                }
                ++pairs;
            }
        }
        total_pairs = pairs;
        return true;
    }
};

// Diagnostic comparator computing per-rank EP4 unique-expert counts vs TP4's symmetric U.
struct Ep4RankLoadSummary {
    std::array<uint32_t, kTp4MoeWorldSize> ep4_unique_per_rank{};
    uint32_t ep4_min_experts  = 0u;
    uint32_t ep4_max_experts  = 0u;
    uint32_t tp4_unique_total = 0u; // Same on every rank!
    double   ep4_mean_experts = 0.0;
    double   ep4_skew_ratio   = 1.0; // max / mean (>= 1.0; TP4 is strictly 1.0)
};

inline Ep4RankLoadSummary compute_ep4_rank_loads(const int32_t* topk_ids_kr,
                                                 uint32_t rows,
                                                 uint32_t top_k,
                                                 uint32_t num_experts = kTp4MoeNumExperts) noexcept {
    Ep4RankLoadSummary s{};
    if (topk_ids_kr == nullptr || rows == 0u || top_k == 0u || num_experts == 0u ||
        num_experts > 1024u || (num_experts % kTp4MoeWorldSize) != 0u) {
        return s;
    }
    const uint32_t per_rank = num_experts / kTp4MoeWorldSize;
    std::array<uint8_t, 1024> seen{};
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = topk_ids_kr[static_cast<size_t>(r) * top_k + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) continue;
            if (seen[static_cast<size_t>(eid)] == 0u) {
                seen[static_cast<size_t>(eid)] = 1u;
                const uint32_t owner = static_cast<uint32_t>(eid) / per_rank;
                ++s.ep4_unique_per_rank[owner];
                ++s.tp4_unique_total;
            }
        }
    }
    s.ep4_min_experts = s.ep4_unique_per_rank[0];
    s.ep4_max_experts = s.ep4_unique_per_rank[0];
    for (uint32_t r = 1u; r < kTp4MoeWorldSize; ++r) {
        s.ep4_min_experts = std::min(s.ep4_min_experts, s.ep4_unique_per_rank[r]);
        s.ep4_max_experts = std::max(s.ep4_max_experts, s.ep4_unique_per_rank[r]);
    }
    s.ep4_mean_experts = static_cast<double>(s.tp4_unique_total) / static_cast<double>(kTp4MoeWorldSize);
    s.ep4_skew_ratio   = (s.ep4_mean_experts > 0.0)
                             ? (static_cast<double>(s.ep4_max_experts) / s.ep4_mean_experts)
                             : 1.0;
    return s;
}

// ============================================================================
// 4. Canonical BF16 Fast-AR Reduction & Exact EP4 vs TP4 Mathematical Evaluators
// ============================================================================

inline float tp4_bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t tp4_f32_to_bf16_rtne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

// Exact canonical rank-order BF16 RTNE sum `(((r0 + r1) + r2) + r3)` matching `DirectPcieFastAr`.
inline void tp4_fast_ar_sum4_bf16_canonical(const uint16_t* r0,
                                            const uint16_t* r1,
                                            const uint16_t* r2,
                                            const uint16_t* r3,
                                            uint16_t* dst,
                                            size_t n) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        uint16_t a = tp4_f32_to_bf16_rtne(tp4_bf16_to_f32(r0[i]) + tp4_bf16_to_f32(r1[i]));
        a          = tp4_f32_to_bf16_rtne(tp4_bf16_to_f32(a) + tp4_bf16_to_f32(r2[i]));
        dst[i]     = tp4_f32_to_bf16_rtne(tp4_bf16_to_f32(a) + tp4_bf16_to_f32(r3[i]));
    }
}

// DeepSeek V4.1 clipped SwiGLU elementwise nonlinearity matching `banz_dsv4_dec_rmw_2op_f8.c`.
inline float tp4_swiglu_elem(float gate, float up, float limit) noexcept {
    if (limit > 0.0f) {
        if (gate > limit) gate = limit;
        if (up > limit) up = limit;
        if (up < -limit) up = -limit;
    }
    const float sig = 1.0f / (1.0f + std::exp(-gate));
    return (gate * sig) * up;
}

// ============================================================================
// 5. EP4 -> TP4 Weight Budget Calculator, RoCE Exchange Planner & Repacker
// ============================================================================

struct Tp4HbmBudgetSummary {
    uint64_t ep4_payload_per_rank_layer   = 0ULL; // MXFP4 packed + UE8M0 scales (96 x 2304)
    uint64_t tp4_payload_per_rank_layer   = 0ULL; // MXFP4 packed + UE8M0 scales (384 x 576)
    uint64_t ep4_payload_per_rank_total   = 0ULL; // Across all layers
    uint64_t tp4_payload_per_rank_total   = 0ULL; // Across all layers (EXACT EQUALITY!)
    int64_t  payload_delta_per_rank_total = 0LL;  // Strictly 0 B!
    // Optional per-channel FP8 PoT scale metadata (`c_code` 1 B + `c_scale` 4 B = 5 B/channel):
    uint64_t ep4_cmeta_per_rank_layer     = 0ULL;
    uint64_t tp4_cmeta_per_rank_layer     = 0ULL;
    uint64_t tp4_cmeta_extra_total        = 0ULL; // Only w2 [H] c_code/c_scale replicated across 4 shards
    // Per-rank RoCE boot exchange volume (3/4 of payload sent & received across 3 peers).
    uint64_t roce_send_bytes_per_rank_layer = 0ULL;
    uint64_t local_copy_bytes_per_rank_layer = 0ULL;
    uint64_t roce_send_bytes_per_rank_total = 0ULL;
};

struct Ep4ToTp4ExchangeOp {
    uint32_t src_rank         = 0u;
    uint32_t dst_rank         = 0u;
    uint32_t layer            = 0u;
    uint32_t expert_begin     = 0u; // Global expert start owned by src_rank (`src_rank * 96`)
    uint32_t expert_count     = 0u; // 96 experts
    uint32_t inter_col_begin  = 0u; // Intermediate shard start for dst_rank (`dst_rank * 576`)
    uint32_t inter_col_count  = 0u; // 576 cols
    bool     is_local_copy    = false;
    uint64_t w1_packed_bytes  = 0ULL;
    uint64_t w1_scale_bytes   = 0ULL;
    uint64_t w3_packed_bytes  = 0ULL;
    uint64_t w3_scale_bytes   = 0ULL;
    uint64_t w2_packed_bytes  = 0ULL;
    uint64_t w2_scale_bytes   = 0ULL;
    uint64_t total_bytes      = 0ULL;
};

struct Ep4ToTp4ExchangePlan {
    Tp4MoeDims                      dims{};
    Tp4HbmBudgetSummary             budget{};
    std::vector<Ep4ToTp4ExchangeOp> ops;

    bool valid() const noexcept {
        return dims.valid() &&
               budget.ep4_payload_per_rank_layer == budget.tp4_payload_per_rank_layer &&
               budget.ep4_payload_per_rank_total == budget.tp4_payload_per_rank_total &&
               budget.payload_delta_per_rank_total == 0LL &&
               !ops.empty();
    }
};

inline Tp4HbmBudgetSummary compute_tp4_hbm_budget(const Tp4MoeDims& d) noexcept {
    Tp4HbmBudgetSummary b{};
    if (!d.valid()) return b;
    const uint64_t ep4_e  = d.ep4_local_experts();
    const uint64_t tp4_e  = d.num_experts;
    const uint64_t L      = d.num_layers;
    const uint64_t H      = d.hidden_size;
    const uint64_t Ifull  = d.full_moe_inter;
    const uint64_t Iloc   = d.local_inter;

    b.ep4_payload_per_rank_layer = ep4_e * d.ep4_full_expert_mxfp4_total_bytes();
    b.tp4_payload_per_rank_layer = tp4_e * d.expert_shard_mxfp4_total_bytes();
    b.ep4_payload_per_rank_total = b.ep4_payload_per_rank_layer * L;
    b.tp4_payload_per_rank_total = b.tp4_payload_per_rank_layer * L;
    b.payload_delta_per_rank_total =
        static_cast<int64_t>(b.tp4_payload_per_rank_total) -
        static_cast<int64_t>(b.ep4_payload_per_rank_total);

    // Per-channel FP8 PoT metadata (1 B c_code + 4 B c_scale = 5 B/channel):
    //   w13: EP4 = ep4_e * 2 * Ifull, TP4 = tp4_e * 2 * Iloc -> EXACTLY EQUAL (0 extra bytes!)
    //   w2 : EP4 = ep4_e * H,         TP4 = tp4_e * H        -> +3 * ep4_e * H * 5 B per layer.
    const uint64_t ep4_w13_ch = ep4_e * 2ULL * Ifull;
    const uint64_t tp4_w13_ch = tp4_e * 2ULL * Iloc;
    b.ep4_cmeta_per_rank_layer = (ep4_w13_ch + ep4_e * H) * 5ULL;
    b.tp4_cmeta_per_rank_layer = (tp4_w13_ch + tp4_e * H) * 5ULL;
    b.tp4_cmeta_extra_total    = (b.tp4_cmeta_per_rank_layer - b.ep4_cmeta_per_rank_layer) * L;

    const uint64_t one_peer_bytes      = ep4_e * d.expert_shard_mxfp4_total_bytes();
    b.local_copy_bytes_per_rank_layer  = one_peer_bytes;
    b.roce_send_bytes_per_rank_layer   = one_peer_bytes * static_cast<uint64_t>(d.world_size - 1u);
    b.roce_send_bytes_per_rank_total   = b.roce_send_bytes_per_rank_layer * L;
    return b;
}

// Generates the complete boot-time EP4 (`96 x 2304`/card) -> TP4 (`384 x 576`/card) All-to-All
// exchange plan across all 4 cards (local HBM slice copy for `src == dst`, RoCE peer transfer for `src != dst`).
inline bool plan_ep4_to_tp4_exchange(const Tp4MoeDims& d,
                                     Ep4ToTp4ExchangePlan& out,
                                     bool single_layer_only = false,
                                     std::string* err = nullptr) {
    out = Ep4ToTp4ExchangePlan{};
    if (!d.valid()) {
        if (err != nullptr) *err = "Invalid Tp4MoeDims for EP4->TP4 exchange plan";
        return false;
    }
    out.dims   = d;
    out.budget = compute_tp4_hbm_budget(d);

    const uint32_t n_layers = single_layer_only ? 1u : d.num_layers;
    const uint32_t ep4_e    = d.ep4_local_experts();
    out.ops.reserve(static_cast<size_t>(n_layers) * d.world_size * d.world_size);

    const uint64_t w1_pk = static_cast<uint64_t>(ep4_e) * d.w1_shard_mxfp4_packed_bytes();
    const uint64_t w1_st = static_cast<uint64_t>(ep4_e) * d.w1_shard_mxfp4_scale_bytes();
    const uint64_t w3_pk = w1_pk;
    const uint64_t w3_st = w1_st;
    const uint64_t w2_pk = static_cast<uint64_t>(ep4_e) * d.w2_shard_mxfp4_packed_bytes();
    const uint64_t w2_st = static_cast<uint64_t>(ep4_e) * d.w2_shard_mxfp4_scale_bytes();
    const uint64_t tot   = w1_pk + w1_st + w3_pk + w3_st + w2_pk + w2_st;

    for (uint32_t layer = 0u; layer < n_layers; ++layer) {
        for (uint32_t src = 0u; src < d.world_size; ++src) {
            for (uint32_t dst = 0u; dst < d.world_size; ++dst) {
                Ep4ToTp4ExchangeOp op{};
                op.src_rank        = src;
                op.dst_rank        = dst;
                op.layer           = layer;
                op.expert_begin    = src * ep4_e;
                op.expert_count    = ep4_e;
                op.inter_col_begin = dst * d.local_inter;
                op.inter_col_count = d.local_inter;
                op.is_local_copy   = (src == dst);
                op.w1_packed_bytes = w1_pk;
                op.w1_scale_bytes  = w1_st;
                op.w3_packed_bytes = w3_pk;
                op.w3_scale_bytes  = w3_st;
                op.w2_packed_bytes = w2_pk;
                op.w2_scale_bytes  = w2_st;
                op.total_bytes     = tot;
                out.ops.push_back(op);
            }
        }
    }
    return out.valid();
}

// Physically repacks 4-rank EP4 FP32 weights into 4-rank TP4 intermediate-sharded weights:
//   EP4 layout on rank s:
//     w1_ep4[s] : [ep4_e, I_full, H]  (row-major: expert le, out-col i, in-dim h)
//     w3_ep4[s] : [ep4_e, I_full, H]
//     w2_ep4[s] : [ep4_e, H, I_full]  (row-major: expert le, out-col h, in-dim i)
//   TP4 layout on rank r:
//     w1_tp4[r] : [E_total, I_loc, H]
//     w3_tp4[r] : [E_total, I_loc, H]
//     w2_tp4[r] : [E_total, H, I_loc]
inline bool repack_ep4_to_tp4_f32(uint32_t num_experts,
                                  uint32_t hidden_size,
                                  uint32_t full_inter,
                                  const std::array<std::vector<float>, kTp4MoeWorldSize>& w1_ep4,
                                  const std::array<std::vector<float>, kTp4MoeWorldSize>& w3_ep4,
                                  const std::array<std::vector<float>, kTp4MoeWorldSize>& w2_ep4,
                                  std::array<std::vector<float>, kTp4MoeWorldSize>& w1_tp4,
                                  std::array<std::vector<float>, kTp4MoeWorldSize>& w3_tp4,
                                  std::array<std::vector<float>, kTp4MoeWorldSize>& w2_tp4) {
    if (num_experts == 0u || (num_experts % kTp4MoeWorldSize) != 0u ||
        full_inter == 0u || (full_inter % kTp4MoeWorldSize) != 0u || hidden_size == 0u) {
        return false;
    }
    const uint32_t ep4_e = num_experts / kTp4MoeWorldSize;
    const uint32_t iloc  = full_inter / kTp4MoeWorldSize;
    const size_t   exp_ep4_sz = static_cast<size_t>(ep4_e) * full_inter * hidden_size;
    const size_t   exp_tp4_sz = static_cast<size_t>(num_experts) * iloc * hidden_size;

    for (uint32_t r = 0u; r < kTp4MoeWorldSize; ++r) {
        if (w1_ep4[r].size() != exp_ep4_sz || w3_ep4[r].size() != exp_ep4_sz ||
            w2_ep4[r].size() != exp_ep4_sz) {
            return false;
        }
        w1_tp4[r].assign(exp_tp4_sz, 0.0f);
        w3_tp4[r].assign(exp_tp4_sz, 0.0f);
        w2_tp4[r].assign(exp_tp4_sz, 0.0f);
    }

    for (uint32_t src = 0u; src < kTp4MoeWorldSize; ++src) {
        for (uint32_t le = 0u; le < ep4_e; ++le) {
            const uint32_t ge = src * ep4_e + le;
            for (uint32_t dst = 0u; dst < kTp4MoeWorldSize; ++dst) {
                const uint32_t i_off = dst * iloc;
                // Slice w1 and w3 columns [i_off .. i_off + iloc)
                for (uint32_t li = 0u; li < iloc; ++li) {
                    const size_t src_row = (static_cast<size_t>(le) * full_inter + (i_off + li)) * hidden_size;
                    const size_t dst_row = (static_cast<size_t>(ge) * iloc + li) * hidden_size;
                    std::memcpy(&w1_tp4[dst][dst_row], &w1_ep4[src][src_row],
                                static_cast<size_t>(hidden_size) * sizeof(float));
                    std::memcpy(&w3_tp4[dst][dst_row], &w3_ep4[src][src_row],
                                static_cast<size_t>(hidden_size) * sizeof(float));
                }
                // Slice w2 inner K-rows [i_off .. i_off + iloc) for every output channel h
                for (uint32_t h = 0u; h < hidden_size; ++h) {
                    const size_t src_off =
                        (static_cast<size_t>(le) * hidden_size + h) * full_inter + i_off;
                    const size_t dst_off =
                        (static_cast<size_t>(ge) * hidden_size + h) * iloc;
                    std::memcpy(&w2_tp4[dst][dst_off], &w2_ep4[src][src_off],
                                static_cast<size_t>(iloc) * sizeof(float));
                }
            }
        }
    }
    return true;
}

// Physically repacks 4-rank EP4 MXFP4 packed bytes + UE8M0 scales into 4-rank TP4 shards.
//   EP4 layout on rank s:
//     w1_pk[s] : [ep4_e, I_full, H/2],  w1_st[s] : [ep4_e, I_full, H/32]
//     w3_pk[s] : [ep4_e, I_full, H/2],  w3_st[s] : [ep4_e, I_full, H/32]
//     w2_pk[s] : [ep4_e, H, I_full/2],  w2_st[s] : [ep4_e, H, I_full/32]
//   TP4 layout on rank r:
//     w1_pk[r] : [E_total, I_loc, H/2], w1_st[r] : [E_total, I_loc, H/32]
//     w3_pk[r] : [E_total, I_loc, H/2], w3_st[r] : [E_total, I_loc, H/32]
//     w2_pk[r] : [E_total, H, I_loc/2], w2_st[r] : [E_total, H, I_loc/32]
struct Mxfp4LayerShards {
    std::vector<uint8_t> w1_pk;
    std::vector<uint8_t> w1_st;
    std::vector<uint8_t> w3_pk;
    std::vector<uint8_t> w3_st;
    std::vector<uint8_t> w2_pk;
    std::vector<uint8_t> w2_st;

    uint64_t total_bytes() const noexcept {
        return static_cast<uint64_t>(w1_pk.size() + w1_st.size() + w3_pk.size() +
                                     w3_st.size() + w2_pk.size() + w2_st.size());
    }
};

inline bool repack_ep4_to_tp4_mxfp4(uint32_t num_experts,
                                    uint32_t hidden_size,
                                    uint32_t full_inter,
                                    const std::array<Mxfp4LayerShards, kTp4MoeWorldSize>& ep4,
                                    std::array<Mxfp4LayerShards, kTp4MoeWorldSize>& tp4) {
    if (num_experts == 0u || (num_experts % kTp4MoeWorldSize) != 0u ||
        hidden_size == 0u || (hidden_size % 32u) != 0u ||
        full_inter == 0u || (full_inter % (kTp4MoeWorldSize * 32u)) != 0u) {
        return false;
    }
    const uint32_t ep4_e = num_experts / kTp4MoeWorldSize;
    const uint32_t iloc  = full_inter / kTp4MoeWorldSize;
    const size_t   h_pk  = hidden_size / 2u;
    const size_t   h_st  = hidden_size / 32u;
    const size_t   if_pk = full_inter / 2u;
    const size_t   if_st = full_inter / 32u;
    const size_t   il_pk = iloc / 2u;
    const size_t   il_st = iloc / 32u;

    for (uint32_t r = 0u; r < kTp4MoeWorldSize; ++r) {
        if (ep4[r].w1_pk.size() != static_cast<size_t>(ep4_e) * full_inter * h_pk ||
            ep4[r].w1_st.size() != static_cast<size_t>(ep4_e) * full_inter * h_st ||
            ep4[r].w3_pk.size() != static_cast<size_t>(ep4_e) * full_inter * h_pk ||
            ep4[r].w3_st.size() != static_cast<size_t>(ep4_e) * full_inter * h_st ||
            ep4[r].w2_pk.size() != static_cast<size_t>(ep4_e) * hidden_size * if_pk ||
            ep4[r].w2_st.size() != static_cast<size_t>(ep4_e) * hidden_size * if_st) {
            return false;
        }
        tp4[r].w1_pk.assign(static_cast<size_t>(num_experts) * iloc * h_pk, 0u);
        tp4[r].w1_st.assign(static_cast<size_t>(num_experts) * iloc * h_st, 0u);
        tp4[r].w3_pk.assign(static_cast<size_t>(num_experts) * iloc * h_pk, 0u);
        tp4[r].w3_st.assign(static_cast<size_t>(num_experts) * iloc * h_st, 0u);
        tp4[r].w2_pk.assign(static_cast<size_t>(num_experts) * hidden_size * il_pk, 0u);
        tp4[r].w2_st.assign(static_cast<size_t>(num_experts) * hidden_size * il_st, 0u);
    }

    for (uint32_t src = 0u; src < kTp4MoeWorldSize; ++src) {
        for (uint32_t le = 0u; le < ep4_e; ++le) {
            const uint32_t ge = src * ep4_e + le;
            for (uint32_t dst = 0u; dst < kTp4MoeWorldSize; ++dst) {
                const size_t i_off    = static_cast<size_t>(dst) * iloc;
                const size_t src_w1pk = (static_cast<size_t>(le) * full_inter + i_off) * h_pk;
                const size_t dst_w1pk = static_cast<size_t>(ge) * iloc * h_pk;
                const size_t src_w1st = (static_cast<size_t>(le) * full_inter + i_off) * h_st;
                const size_t dst_w1st = static_cast<size_t>(ge) * iloc * h_st;
                std::memcpy(&tp4[dst].w1_pk[dst_w1pk], &ep4[src].w1_pk[src_w1pk], iloc * h_pk);
                std::memcpy(&tp4[dst].w1_st[dst_w1st], &ep4[src].w1_st[src_w1st], iloc * h_st);
                std::memcpy(&tp4[dst].w3_pk[dst_w1pk], &ep4[src].w3_pk[src_w1pk], iloc * h_pk);
                std::memcpy(&tp4[dst].w3_st[dst_w1st], &ep4[src].w3_st[src_w1st], iloc * h_st);

                for (uint32_t h = 0u; h < hidden_size; ++h) {
                    const size_t src_pk =
                        (static_cast<size_t>(le) * hidden_size + h) * if_pk + static_cast<size_t>(dst) * il_pk;
                    const size_t dst_pk = (static_cast<size_t>(ge) * hidden_size + h) * il_pk;
                    std::memcpy(&tp4[dst].w2_pk[dst_pk], &ep4[src].w2_pk[src_pk], il_pk);

                    const size_t src_st =
                        (static_cast<size_t>(le) * hidden_size + h) * if_st + static_cast<size_t>(dst) * il_st;
                    const size_t dst_st = (static_cast<size_t>(ge) * hidden_size + h) * il_st;
                    std::memcpy(&tp4[dst].w2_st[dst_st], &ep4[src].w2_st[src_st], il_st);
                }
            }
        }
    }
    return true;
}

// Reference 4-rank EP4 MoE evaluator (FP32 exact partial per rank, then summed across ranks + shared_down on Rank 0).
inline void eval_ep4_moe_4rank_f32(uint32_t rows,
                                   uint32_t hidden_size,
                                   uint32_t full_inter,
                                   uint32_t num_experts,
                                   uint32_t top_k,
                                   float swiglu_limit,
                                   const float* x_rh,
                                   const float* shared_out_rh,
                                   const int32_t* topk_ids_kr,
                                   const float* topk_w_kr,
                                   const std::array<std::vector<float>, kTp4MoeWorldSize>& w1_ep4,
                                   const std::array<std::vector<float>, kTp4MoeWorldSize>& w3_ep4,
                                   const std::array<std::vector<float>, kTp4MoeWorldSize>& w2_ep4,
                                   std::array<std::vector<float>, kTp4MoeWorldSize>& rank_partials_out,
                                   std::vector<float>& combined_f32_out,
                                   std::vector<uint16_t>& combined_bf16_out) {
    const uint32_t ep4_e = num_experts / kTp4MoeWorldSize;
    const size_t   elems = static_cast<size_t>(rows) * hidden_size;
    for (uint32_t r = 0u; r < kTp4MoeWorldSize; ++r) {
        rank_partials_out[r].assign(elems, 0.0f);
    }
    std::vector<float> h_buf(full_inter, 0.0f);

    for (uint32_t tok = 0u; tok < rows; ++tok) {
        const float* x = x_rh + static_cast<size_t>(tok) * hidden_size;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = topk_ids_kr[static_cast<size_t>(tok) * top_k + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) continue;
            const float    rw    = topk_w_kr[static_cast<size_t>(tok) * top_k + k];
            const uint32_t owner = static_cast<uint32_t>(eid) / ep4_e;
            const uint32_t le    = static_cast<uint32_t>(eid) % ep4_e;

            for (uint32_t i = 0u; i < full_inter; ++i) {
                const float* w1_row = &w1_ep4[owner][(static_cast<size_t>(le) * full_inter + i) * hidden_size];
                const float* w3_row = &w3_ep4[owner][(static_cast<size_t>(le) * full_inter + i) * hidden_size];
                double g_acc = 0.0;
                double u_acc = 0.0;
                for (uint32_t h = 0u; h < hidden_size; ++h) {
                    g_acc += static_cast<double>(x[h]) * static_cast<double>(w1_row[h]);
                    u_acc += static_cast<double>(x[h]) * static_cast<double>(w3_row[h]);
                }
                h_buf[i] = rw * tp4_swiglu_elem(static_cast<float>(g_acc), static_cast<float>(u_acc), swiglu_limit);
            }

            float* dst = &rank_partials_out[owner][static_cast<size_t>(tok) * hidden_size];
            for (uint32_t h = 0u; h < hidden_size; ++h) {
                const float* w2_row = &w2_ep4[owner][(static_cast<size_t>(le) * hidden_size + h) * full_inter];
                double acc = 0.0;
                for (uint32_t i = 0u; i < full_inter; ++i) {
                    acc += static_cast<double>(h_buf[i]) * static_cast<double>(w2_row[i]);
                }
                dst[h] += static_cast<float>(acc);
            }
        }
        if (shared_out_rh != nullptr) {
            const float* sh = shared_out_rh + static_cast<size_t>(tok) * hidden_size;
            float*       r0 = &rank_partials_out[0][static_cast<size_t>(tok) * hidden_size];
            for (uint32_t h = 0u; h < hidden_size; ++h) r0[h] += sh[h];
        }
    }

    combined_f32_out.assign(elems, 0.0f);
    std::array<std::vector<uint16_t>, kTp4MoeWorldSize> bf_parts;
    for (uint32_t r = 0u; r < kTp4MoeWorldSize; ++r) {
        bf_parts[r].resize(elems);
        for (size_t i = 0u; i < elems; ++i) {
            bf_parts[r][i] = tp4_f32_to_bf16_rtne(rank_partials_out[r][i]);
        }
    }
    for (size_t i = 0u; i < elems; ++i) {
        combined_f32_out[i] = static_cast<float>(
            static_cast<double>(rank_partials_out[0][i]) +
            static_cast<double>(rank_partials_out[1][i]) +
            static_cast<double>(rank_partials_out[2][i]) +
            static_cast<double>(rank_partials_out[3][i]));
    }
    combined_bf16_out.resize(elems);
    tp4_fast_ar_sum4_bf16_canonical(bf_parts[0].data(), bf_parts[1].data(),
                                    bf_parts[2].data(), bf_parts[3].data(),
                                    combined_bf16_out.data(), elems);
}

// Reference 4-rank TP4 MoE evaluator driven directly by `Tp4ActiveExpertPlan` (identical active_e on all 4 ranks).
inline void eval_tp4_moe_4rank_f32(const Tp4ActiveExpertPlan& plan,
                                   uint32_t hidden_size,
                                   uint32_t local_inter,
                                   float swiglu_limit,
                                   const float* x_rh,
                                   const float* shared_out_rh,
                                   const std::array<std::vector<float>, kTp4MoeWorldSize>& w1_tp4,
                                   const std::array<std::vector<float>, kTp4MoeWorldSize>& w3_tp4,
                                   const std::array<std::vector<float>, kTp4MoeWorldSize>& w2_tp4,
                                   std::array<std::vector<float>, kTp4MoeWorldSize>& rank_partials_out,
                                   std::vector<float>& combined_f32_out,
                                   std::vector<uint16_t>& combined_bf16_out) {
    const size_t   elems       = static_cast<size_t>(plan.rows) * hidden_size;
    const uint32_t meta_stride = plan.cap + 1u;
    std::vector<float> h_buf(local_inter, 0.0f);

    for (uint32_t rank = 0u; rank < kTp4MoeWorldSize; ++rank) {
        rank_partials_out[rank].assign(elems, 0.0f);
        for (uint32_t s = 0u; s < plan.num_active; ++s) {
            const uint32_t ge    = static_cast<uint32_t>(plan.active_e[s]);
            const uint32_t cnt   = plan.tok_counts[s];
            const size_t   mbase = static_cast<size_t>(s) * meta_stride;
            const size_t   wbase = static_cast<size_t>(s) * plan.cap;
            for (uint32_t m = 0u; m < cnt; ++m) {
                const uint32_t tok = static_cast<uint32_t>(plan.meta_i32[mbase + 1u + m]);
                const float    rw  = plan.tok_w_f32[wbase + m];
                const float*   x   = x_rh + static_cast<size_t>(tok) * hidden_size;

                for (uint32_t li = 0u; li < local_inter; ++li) {
                    const float* w1_row = &w1_tp4[rank][(static_cast<size_t>(ge) * local_inter + li) * hidden_size];
                    const float* w3_row = &w3_tp4[rank][(static_cast<size_t>(ge) * local_inter + li) * hidden_size];
                    double g_acc = 0.0;
                    double u_acc = 0.0;
                    for (uint32_t h = 0u; h < hidden_size; ++h) {
                        g_acc += static_cast<double>(x[h]) * static_cast<double>(w1_row[h]);
                        u_acc += static_cast<double>(x[h]) * static_cast<double>(w3_row[h]);
                    }
                    h_buf[li] = rw * tp4_swiglu_elem(static_cast<float>(g_acc), static_cast<float>(u_acc), swiglu_limit);
                }

                float* dst = &rank_partials_out[rank][static_cast<size_t>(tok) * hidden_size];
                for (uint32_t h = 0u; h < hidden_size; ++h) {
                    const float* w2_row = &w2_tp4[rank][(static_cast<size_t>(ge) * hidden_size + h) * local_inter];
                    double acc = 0.0;
                    for (uint32_t li = 0u; li < local_inter; ++li) {
                        acc += static_cast<double>(h_buf[li]) * static_cast<double>(w2_row[li]);
                    }
                    dst[h] += static_cast<float>(acc);
                }
            }
        }
        // Rank 0 ONLY adds shared_down (Ranks 1..3 skip_shared so Fast-AR yields exact 1.0x shared_down).
        if (rank == 0u && shared_out_rh != nullptr) {
            for (size_t i = 0u; i < elems; ++i) {
                rank_partials_out[0][i] += shared_out_rh[i];
            }
        }
    }

    combined_f32_out.assign(elems, 0.0f);
    std::array<std::vector<uint16_t>, kTp4MoeWorldSize> bf_parts;
    for (uint32_t r = 0u; r < kTp4MoeWorldSize; ++r) {
        bf_parts[r].resize(elems);
        for (size_t i = 0u; i < elems; ++i) {
            bf_parts[r][i] = tp4_f32_to_bf16_rtne(rank_partials_out[r][i]);
        }
    }
    for (size_t i = 0u; i < elems; ++i) {
        combined_f32_out[i] = static_cast<float>(
            static_cast<double>(rank_partials_out[0][i]) +
            static_cast<double>(rank_partials_out[1][i]) +
            static_cast<double>(rank_partials_out[2][i]) +
            static_cast<double>(rank_partials_out[3][i]));
    }
    combined_bf16_out.resize(elems);
    tp4_fast_ar_sum4_bf16_canonical(bf_parts[0].data(), bf_parts[1].data(),
                                    bf_parts[2].data(), bf_parts[3].data(),
                                    combined_bf16_out.data(), elems);
}

// ============================================================================
// 6. Unbroken Exact-U Direct-SCAL Chain Builder & < 1.0 us Host-ECB Patcher
// ============================================================================

enum class Tp4PatchTag : uint8_t {
    kNone            = 0u,
    kFp4Pk13         = 1u,
    kFp4St13         = 2u,
    kFp4Cc13         = 3u,
    kFp4Cs13         = 4u,
    kFp4Pk2          = 5u,
    kFp4St2          = 6u,
    kFp4Cc2          = 7u,
    kFp4Cs2          = 8u,
    kSharedDownScale = 9u,
    kMeta            = 10u,
    kTokW            = 11u,
    kFastArSend      = 12u,
    kPerExpertFp4    = 13u, // Slot-indexed [0 .. 47] x Tp4PerExpertKind [0 .. 5]
    kCount           = 14u,
};

enum class Tp4PerExpertKind : uint8_t {
    kW1Pk  = 0u,
    kW1St  = 1u,
    kW3Pk  = 2u,
    kW3St  = 3u,
    kW2Pk  = 4u,
    kW2St  = 5u,
    kCount = 6u,
};

// Distinct sentinel VA range (disjoint from DirectDecode's 0xD574 / 0xD578 ranges).
inline constexpr uint64_t kTp4SentinelVaBase          = 0x0000D57C00000000ULL;
inline constexpr uint64_t kTp4SentinelVaStride        = 0x0000000010000000ULL; // 256 MiB spacing
inline constexpr uint64_t kTp4SentinelMaxDelta        = 0x0000000004000000ULL; // 64 MiB addend window
inline constexpr uint64_t kTp4PerExpertSentinelBase   = 0x0000D58000000000ULL;
inline constexpr uint64_t kTp4PerExpertSentinelStride = 0x0000000001000000ULL; // 16 MiB spacing
inline constexpr uint64_t kTp4PerExpertMaxDelta       = 0x0000000000400000ULL; // 4 MiB addend window

inline constexpr uint64_t make_tp4_sentinel_va(Tp4PatchTag tag) noexcept {
    return kTp4SentinelVaBase + static_cast<uint64_t>(tag) * kTp4SentinelVaStride;
}

inline constexpr uint64_t make_tp4_per_expert_sentinel_va(uint32_t slot,
                                                          Tp4PerExpertKind kind) noexcept {
    const uint64_t idx =
        static_cast<uint64_t>(slot) * static_cast<uint64_t>(Tp4PerExpertKind::kCount) +
        static_cast<uint64_t>(kind);
    return kTp4PerExpertSentinelBase + idx * kTp4PerExpertSentinelStride;
}

// Cache-compact patch site (24 bytes) for < 1.0 us patching across U = 1..48 active experts.
struct Tp4EcbPatchSite {
    uint32_t    offset_lo = kTp4MoeInvalidOffset;
    uint32_t    offset_hi = kTp4MoeInvalidOffset;
    int64_t     addend    = 0LL; // Preserves per-engine MME delta_a/b/c or w3 c_code offset
    Tp4PatchTag tag       = Tp4PatchTag::kNone;
    uint8_t     exp_slot  = 0u;  // Chunk-local slot [0 .. 47]
    uint8_t     exp_kind  = 0u;  // Tp4PerExpertKind [0 .. 5]
    uint8_t     reserved  = 0u;
};

struct Tp4LayerWeights {
    // Contiguous layer-level base VAs (`[K/2, N, 384]` or metadata `[N, 384]`):
    uint64_t fp4_pk13_va     = 0ULL;
    uint64_t fp4_st13_va     = 0ULL;
    uint64_t fp4_cc13_va     = 0ULL;
    uint64_t fp4_cs13_va     = 0ULL;
    uint64_t fp4_pk2_va      = 0ULL;
    uint64_t fp4_st2_va      = 0ULL;
    uint64_t fp4_cc2_va      = 0ULL;
    uint64_t fp4_cs2_va      = 0ULL;
    uint64_t shared_down_cs  = 0ULL; // [H] FP32 shared_down post-MME col scale
    uint32_t fp4_w13_stride  = 0u;
    uint32_t fp4_s13_stride  = 0u;
    uint32_t fp4_w2_stride   = 0u;
    uint32_t fp4_s2_stride   = 0u;

    // Optional per-expert VAs for all 384 sharded experts (non-contiguous `.bnzw` / boot-repacked HBM).
    std::vector<uint64_t> w1_pk_vas; // [num_experts]
    std::vector<uint64_t> w1_st_vas; // [num_experts]
    std::vector<uint64_t> w3_pk_vas; // [num_experts]
    std::vector<uint64_t> w3_st_vas; // [num_experts]
    std::vector<uint64_t> w2_pk_vas; // [num_experts]
    std::vector<uint64_t> w2_st_vas; // [num_experts]

    bool has_per_expert_vas(uint32_t n_exp) const noexcept {
        return w1_pk_vas.size() >= n_exp && w1_st_vas.size() >= n_exp &&
               w3_pk_vas.size() >= n_exp && w3_st_vas.size() >= n_exp &&
               w2_pk_vas.size() >= n_exp && w2_st_vas.size() >= n_exp;
    }

    bool valid(uint32_t n_exp, bool per_expert) const noexcept {
        if (fp4_cc13_va == 0ULL || fp4_cs13_va == 0ULL ||
            fp4_cc2_va == 0ULL || fp4_cs2_va == 0ULL || shared_down_cs == 0ULL) {
            return false;
        }
        if (per_expert) {
            return has_per_expert_vas(n_exp);
        }
        return fp4_pk13_va != 0ULL && fp4_st13_va != 0ULL &&
               fp4_pk2_va != 0ULL && fp4_st2_va != 0ULL;
    }
};

struct Tp4PatchValues {
    static constexpr size_t kN     = static_cast<size_t>(Tp4PatchTag::kCount);
    static constexpr size_t kKinds = static_cast<size_t>(Tp4PerExpertKind::kCount);

    std::array<uint64_t, kN> va{};
    std::array<bool, kN>     has{};

    // Pre-resolved active-slot VAs [slot * 6 + kind] for branch-free O(1) lookup inside patch loop.
    std::array<uint64_t, kTp4MoeMaxExactU * kKinds> slot_vas{};
    uint32_t                                        num_slots = 0u;

    void set_va(Tp4PatchTag tag, uint64_t v) noexcept {
        const size_t i = static_cast<size_t>(tag);
        if (i < kN) {
            va[i]  = v;
            has[i] = true;
        }
    }

    bool bind_layer_and_experts(const Tp4LayerWeights& lw,
                                uint64_t meta_va,
                                uint64_t tok_w_va,
                                uint64_t fast_ar_send_va,
                                const int32_t* active_eids,
                                uint32_t num_active_in_chunk,
                                bool per_expert) noexcept {
        has.fill(false);
        set_va(Tp4PatchTag::kFp4Cc13, lw.fp4_cc13_va);
        set_va(Tp4PatchTag::kFp4Cs13, lw.fp4_cs13_va);
        set_va(Tp4PatchTag::kFp4Cc2, lw.fp4_cc2_va);
        set_va(Tp4PatchTag::kFp4Cs2, lw.fp4_cs2_va);
        set_va(Tp4PatchTag::kSharedDownScale, lw.shared_down_cs);
        set_va(Tp4PatchTag::kMeta, meta_va);
        set_va(Tp4PatchTag::kTokW, tok_w_va);
        set_va(Tp4PatchTag::kFastArSend, fast_ar_send_va);

        if (!per_expert) {
            set_va(Tp4PatchTag::kFp4Pk13, lw.fp4_pk13_va);
            set_va(Tp4PatchTag::kFp4St13, lw.fp4_st13_va);
            set_va(Tp4PatchTag::kFp4Pk2, lw.fp4_pk2_va);
            set_va(Tp4PatchTag::kFp4St2, lw.fp4_st2_va);
            num_slots = 0u;
            return true;
        }

        if (num_active_in_chunk > kTp4MoeMaxExactU) return false;
        if (num_active_in_chunk > 0u && active_eids == nullptr) return false;
        const size_t n_exp = lw.w1_pk_vas.size();
        for (uint32_t s = 0u; s < num_active_in_chunk; ++s) {
            const int32_t eid = active_eids[s];
            if (eid < 0 || static_cast<size_t>(eid) >= n_exp) return false;
            const size_t e    = static_cast<size_t>(eid);
            const size_t base = static_cast<size_t>(s) * kKinds;
            slot_vas[base + static_cast<size_t>(Tp4PerExpertKind::kW1Pk)] = lw.w1_pk_vas[e];
            slot_vas[base + static_cast<size_t>(Tp4PerExpertKind::kW1St)] = lw.w1_st_vas[e];
            slot_vas[base + static_cast<size_t>(Tp4PerExpertKind::kW3Pk)] = lw.w3_pk_vas[e];
            slot_vas[base + static_cast<size_t>(Tp4PerExpertKind::kW3St)] = lw.w3_st_vas[e];
            slot_vas[base + static_cast<size_t>(Tp4PerExpertKind::kW2Pk)] = lw.w2_pk_vas[e];
            slot_vas[base + static_cast<size_t>(Tp4PerExpertKind::kW2St)] = lw.w2_st_vas[e];
        }
        num_slots = num_active_in_chunk;
        has[static_cast<size_t>(Tp4PatchTag::kPerExpertFp4)] = (num_active_in_chunk > 0u);
        return true;
    }
};

struct Tp4EcbPatchTable {
    std::vector<Tp4EcbPatchSite> tpc_sites;
    std::vector<Tp4EcbPatchSite> mme_sites;

    size_t total_sites() const noexcept { return tpc_sites.size() + mme_sites.size(); }

    static bool apply_to_image(uint8_t* __restrict__ img,
                               size_t img_bytes,
                               const std::vector<Tp4EcbPatchSite>& sites,
                               const Tp4PatchValues& vals,
                               size_t* patched_count = nullptr) noexcept {
        size_t cnt = 0u;
        for (const Tp4EcbPatchSite& site : sites) {
            const size_t tidx = static_cast<size_t>(site.tag);
            if (tidx >= Tp4PatchValues::kN || !vals.has[tidx]) continue;
            if (site.offset_lo == kTp4MoeInvalidOffset || site.offset_hi == kTp4MoeInvalidOffset ||
                static_cast<size_t>(site.offset_lo) + 4u > img_bytes ||
                static_cast<size_t>(site.offset_hi) + 4u > img_bytes) {
                return false;
            }
            uint64_t base_va = vals.va[tidx];
            if (site.tag == Tp4PatchTag::kPerExpertFp4) {
                if (site.exp_slot >= vals.num_slots || site.exp_kind >= Tp4PatchValues::kKinds) {
                    return false;
                }
                base_va = vals.slot_vas[static_cast<size_t>(site.exp_slot) * Tp4PatchValues::kKinds +
                                        site.exp_kind];
                if (base_va == 0ULL) return false;
            }
            const uint64_t eff = static_cast<uint64_t>(static_cast<int64_t>(base_va) + site.addend);
            const uint32_t lo  = static_cast<uint32_t>(eff & 0xFFFFFFFFULL);
            const uint32_t hi  = static_cast<uint32_t>(eff >> 32u);
            std::memcpy(img + site.offset_lo, &lo, sizeof(lo));
            std::memcpy(img + site.offset_hi, &hi, sizeof(hi));
            ++cnt;
        }
        if (patched_count != nullptr) *patched_count += cnt;
        return true;
    }

    bool apply(uint8_t* tpc_img,
               size_t tpc_bytes,
               uint8_t* mme_img,
               size_t mme_bytes,
               const Tp4PatchValues& vals,
               size_t* patched_count = nullptr) const noexcept {
        if (tpc_img != nullptr && !tpc_sites.empty()) {
            if (!apply_to_image(tpc_img, tpc_bytes, tpc_sites, vals, patched_count)) return false;
        }
        if (mme_img != nullptr && !mme_sites.empty()) {
            if (!apply_to_image(mme_img, mme_bytes, mme_sites, vals, patched_count)) return false;
        }
        std::atomic_thread_fence(std::memory_order_release);
        return true;
    }
};

struct Tp4KernelEntry {
    uint64_t hbm_va    = 0ULL;
    uint64_t code_hash = 0ULL;
    bool     small_vlm = true;
    bool valid() const noexcept { return hbm_va != 0ULL; }
};

struct Tp4MmeTemplates {
    const ::ge::MmeDescriptorTemplate* w13_tmpl = nullptr; // [cap, 5120] x [5120, 1152] FP8 -> BF16
    const ::ge::MmeDescriptorTemplate* w2_tmpl  = nullptr; // [cap, 576]  x [576, 5120]  FP8 -> BF16
    bool valid() const noexcept { return w13_tmpl != nullptr && w2_tmpl != nullptr; }
};

struct Tp4WorkspaceVas {
    uint64_t ffn_x_fp8_va    = 0ULL; // [rows, H] FP8_143
    uint64_t ffn_x_scale_va  = 0ULL; // [rows] FP32
    uint64_t se_out_hbm_va   = 0ULL; // [rows, H] BF16 shared_down output
    uint64_t se_hs_hbm_va    = 0ULL; // [rows] FP32 shared_down row scale
    uint64_t meta_va         = 0ULL; // [cap + 1, max_slots] I32
    uint64_t tok_w_va        = 0ULL; // [cap, max_slots] FP32
    uint64_t comm_acc_hbm_va = 0ULL; // Fallback HBM [rows, H] FP32 if SRAM partial_acc disabled

    bool valid(bool use_sram_partial_acc) const noexcept {
        return ffn_x_fp8_va != 0ULL && ffn_x_scale_va != 0ULL &&
               se_out_hbm_va != 0ULL && se_hs_hbm_va != 0ULL &&
               meta_va != 0ULL && tok_w_va != 0ULL &&
               (use_sram_partial_acc || comm_acc_hbm_va != 0ULL);
    }
};

namespace detail_ecb {

inline constexpr uint32_t tpc_sob_bit(uint32_t slot) noexcept { return 1u << (slot & 15u); }
inline constexpr uint32_t mme_sob_bit(uint32_t slot) noexcept { return 1u << (16u + (slot & 7u)); }

inline ::ge::BlockTpcTensor make_tpc_tensor_1d(uint64_t addr,
                                               ::ge::TpcTensorDataType dt,
                                               uint32_t d0,
                                               bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(addr & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(addr >> 32u);
    t.padding_value  = 0u;
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                       (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_0_size     = std::max<uint32_t>(1u, d0);
    t.dim_0_stride   = 1u;
    t.dim_1_size     = 1u;
    t.dim_1_stride   = t.dim_0_size;
    t.dim_2_size     = 1u;
    t.dim_3_size     = 1u;
    t.dim_4_size     = 1u;
    return t;
}

inline ::ge::BlockTpcTensor make_tpc_tensor_2d(uint64_t addr,
                                               ::ge::TpcTensorDataType dt,
                                               uint32_t d0,
                                               uint32_t d1,
                                               bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = make_tpc_tensor_1d(addr, dt, d0, bypass_l0);
    const uint32_t sz1     = std::max<uint32_t>(1u, d1);
    const uint32_t last_d  = (sz1 > 1u) ? 1u : 0u;
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_1_size           = sz1;
    t.dim_1_stride         = t.dim_0_size;
    return t;
}

inline ::ge::BlockTpcTensor make_tpc_tensor_2d_strided(uint64_t addr,
                                                       ::ge::TpcTensorDataType dt,
                                                       uint32_t d0,
                                                       uint32_t d1,
                                                       uint32_t s1,
                                                       bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = detail_ecb::make_tpc_tensor_2d(addr, dt, d0, d1, bypass_l0);
    t.dim_1_stride         = std::max<uint32_t>(t.dim_0_size, s1);
    return t;
}

inline ::ge::BlockTpcTensor make_tpc_tensor_3d_strided(uint64_t addr,
                                                       ::ge::TpcTensorDataType dt,
                                                       uint32_t d0,
                                                       uint32_t d1,
                                                       uint32_t s1,
                                                       uint32_t d2,
                                                       uint32_t s2,
                                                       bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = make_tpc_tensor_2d_strided(addr, dt, d0, d1, s1, bypass_l0);
    const uint32_t sz2     = std::max<uint32_t>(1u, d2);
    const uint32_t last_d  = (sz2 > 1u) ? 2u : ((t.dim_1_size > 1u) ? 1u : 0u);
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_2_size           = sz2;
    t.dim_1_stride         = std::max<uint32_t>(1u, s1);
    t.dim_2_stride         = std::max<uint32_t>(1u, s2);
    return t;
}

inline ::ge::ChainOpSpec make_tpc_op(const Tp4KernelEntry& k,
                                     std::vector<::ge::BlockTpcTensor> tensors,
                                     std::vector<uint32_t> srfs,
                                     uint32_t wait_sob_mask,
                                     int32_t signal_sob_slot) {
    ::ge::ChainOpSpec op{};
    op.engine_group           = ::ge::kScalGroupTpc;
    op.flags                  = ::ge::kChainOpExplicitSobSlots;
    op.wait_before            = (wait_sob_mask != 0u) ? ::ge::ChainBarrierMode::kWaitAll
                                                      : ::ge::ChainBarrierMode::kNone;
    op.wait_sob_mask          = wait_sob_mask;
    op.signal_after           = (signal_sob_slot >= 0);
    op.signal_sob_slot        = (signal_sob_slot >= 0) ? static_cast<uint8_t>(signal_sob_slot & 15) : 0u;
    op.tpc.kernel_text_hbm_va = k.hbm_va;
    op.tpc.code_hash          = k.code_hash;
    op.tpc.small_vlm          = k.small_vlm;
    op.tpc.tensors            = std::move(tensors);
    op.tpc.srfs               = std::move(srfs);
    op.tpc.grid_size[0]       = kTp4MoeDefaultTpcCores;
    op.tpc.box_size[0]        = 1u;
    return op;
}

inline ::ge::ChainOpSpec make_mme_op(const ::ge::MmeDescriptorTemplate* tmpl,
                                     uint64_t addr_a,
                                     uint64_t addr_b,
                                     uint64_t addr_c,
                                     uint32_t wait_sob_mask,
                                     int32_t signal_sob_slot) {
    ::ge::ChainOpSpec op{};
    op.engine_group    = ::ge::kScalGroupMme;
    op.flags           = ::ge::kChainOpExplicitSobSlots;
    op.wait_before     = (wait_sob_mask != 0u) ? ::ge::ChainBarrierMode::kWaitAll
                                               : ::ge::ChainBarrierMode::kNone;
    op.wait_sob_mask   = wait_sob_mask;
    op.signal_after    = (signal_sob_slot >= 0);
    op.signal_sob_slot = (signal_sob_slot >= 0) ? static_cast<uint8_t>(signal_sob_slot & 7) : 0u;
    op.mme_tmpl        = tmpl;
    op.mme_addr_a      = addr_a;
    op.mme_addr_b      = addr_b;
    op.mme_addr_c      = addr_c;
    op.mme_addr_cout1  = 0ULL;
    return op;
}

inline bool is_tpc_tensor_lo_reg(uint16_t reg) noexcept {
    if (reg < ::ge::kRegTpcTensor0Base) return false;
    const uint32_t rel = static_cast<uint32_t>(reg - ::ge::kRegTpcTensor0Base);
    if (rel >= 16u * sizeof(::ge::BlockTpcTensor)) return false;
    return (rel % sizeof(::ge::BlockTpcTensor)) == 0u;
}

inline bool is_mme_base_lo_reg(uint16_t reg) noexcept {
    return reg == ::ge::kRegMmeBaseAddrCout1Lo ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x08u) ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x10u) ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x18u);
}

inline bool match_tp4_sentinel(uint64_t observed,
                               Tp4PatchTag& out_tag,
                               int64_t& out_addend,
                               uint8_t& out_slot,
                               uint8_t& out_kind) noexcept {
    out_slot = 0u;
    out_kind = 0u;
    for (uint8_t t = 1u; t < static_cast<uint8_t>(Tp4PatchTag::kPerExpertFp4); ++t) {
        const auto     tag  = static_cast<Tp4PatchTag>(t);
        const uint64_t sent = make_tp4_sentinel_va(tag);
        const int64_t  diff = static_cast<int64_t>(observed) - static_cast<int64_t>(sent);
        if (diff >= -static_cast<int64_t>(kTp4SentinelMaxDelta) &&
            diff <= static_cast<int64_t>(kTp4SentinelMaxDelta)) {
            out_tag    = tag;
            out_addend = diff;
            return true;
        }
    }
    constexpr uint32_t kTotalPerExp =
        kTp4MoeMaxExactU * static_cast<uint32_t>(Tp4PerExpertKind::kCount);
    const int64_t rel = static_cast<int64_t>(observed) - static_cast<int64_t>(kTp4PerExpertSentinelBase);
    if (rel >= -static_cast<int64_t>(kTp4PerExpertMaxDelta)) {
        const uint64_t shifted = static_cast<uint64_t>(rel + static_cast<int64_t>(kTp4PerExpertMaxDelta));
        const uint64_t idx     = shifted / kTp4PerExpertSentinelStride;
        if (idx < kTotalPerExp) {
            const uint64_t sent = kTp4PerExpertSentinelBase + idx * kTp4PerExpertSentinelStride;
            const int64_t  diff = static_cast<int64_t>(observed) - static_cast<int64_t>(sent);
            if (diff >= -static_cast<int64_t>(kTp4PerExpertMaxDelta) &&
                diff <= static_cast<int64_t>(kTp4PerExpertMaxDelta)) {
                out_tag    = Tp4PatchTag::kPerExpertFp4;
                out_addend = diff;
                out_slot   = static_cast<uint8_t>(idx / static_cast<uint64_t>(Tp4PerExpertKind::kCount));
                out_kind   = static_cast<uint8_t>(idx % static_cast<uint64_t>(Tp4PerExpertKind::kCount));
                return true;
            }
        }
    }
    return false;
}

inline bool scan_qman_payload(const uint8_t* img,
                              size_t img_size,
                              uint32_t base_off,
                              uint32_t payload_bytes,
                              bool is_mme,
                              std::vector<Tp4EcbPatchSite>& out_sites,
                              std::string* err = nullptr) {
    if (static_cast<size_t>(base_off) + static_cast<size_t>(payload_bytes) > img_size) {
        if (err != nullptr) *err = "TP4 QMAN payload overflows ECB image";
        return false;
    }
    uint16_t pending_lo_reg = 0u;
    uint32_t pending_lo_off = kTp4MoeInvalidOffset;
    uint32_t pending_lo_val = 0u;

    uint32_t pos = 0u;
    while (pos + 8u <= payload_bytes) {
        const uint32_t abs_pos = base_off + pos;
        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        std::memcpy(&w0, img + abs_pos, 4u);
        std::memcpy(&w1, img + abs_pos + 4u, 4u);
        const uint32_t opcode = (w1 >> 24u) & 0x1Fu;

        if (opcode == ::ge::kQmanWreg32) {
            const uint16_t reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            if ((!is_mme && is_tpc_tensor_lo_reg(reg)) || (is_mme && is_mme_base_lo_reg(reg))) {
                pending_lo_reg = reg;
                pending_lo_off = abs_pos;
                pending_lo_val = w0;
            } else if (pending_lo_off != kTp4MoeInvalidOffset &&
                       reg == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                const uint64_t va =
                    static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(w0) << 32u);
                Tp4PatchTag tag = Tp4PatchTag::kNone;
                int64_t addend  = 0LL;
                uint8_t sl = 0u, kd = 0u;
                if (match_tp4_sentinel(va, tag, addend, sl, kd)) {
                    out_sites.push_back(Tp4EcbPatchSite{pending_lo_off, abs_pos, addend, tag, sl, kd, 0u});
                }
                pending_lo_off = kTp4MoeInvalidOffset;
            } else {
                pending_lo_off = kTp4MoeInvalidOffset;
            }
            pos += 8u;
        } else if (opcode == ::ge::kQmanWregBulk) {
            const uint32_t size64    = w0 & 0xFFFFu;
            const uint16_t start_reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            const uint32_t pkt_bytes = 8u + size64 * 8u;
            if (pos + pkt_bytes > payload_bytes) {
                if (err != nullptr) *err = "TP4 WREG_BULK overflows QMAN payload";
                return false;
            }
            const uint32_t data_abs = abs_pos + 8u;
            const uint32_t num_dw   = size64 * 2u;

            if (pending_lo_off != kTp4MoeInvalidOffset && num_dw >= 1u &&
                start_reg == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                uint32_t hi = 0u;
                std::memcpy(&hi, img + data_abs, 4u);
                const uint64_t va =
                    static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(hi) << 32u);
                Tp4PatchTag tag = Tp4PatchTag::kNone;
                int64_t addend  = 0LL;
                uint8_t sl = 0u, kd = 0u;
                if (match_tp4_sentinel(va, tag, addend, sl, kd)) {
                    out_sites.push_back(Tp4EcbPatchSite{pending_lo_off, data_abs, addend, tag, sl, kd, 0u});
                }
            }
            pending_lo_off = kTp4MoeInvalidOffset;

            for (uint32_t d = 0u; d + 1u < num_dw; ++d) {
                const uint16_t reg = static_cast<uint16_t>(start_reg + d * 4u);
                if ((!is_mme && is_tpc_tensor_lo_reg(reg)) || (is_mme && is_mme_base_lo_reg(reg))) {
                    const uint32_t off = data_abs + d * 4u;
                    uint32_t lo = 0u;
                    uint32_t hi = 0u;
                    std::memcpy(&lo, img + off, 4u);
                    std::memcpy(&hi, img + off + 4u, 4u);
                    const uint64_t va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
                    Tp4PatchTag tag = Tp4PatchTag::kNone;
                    int64_t addend  = 0LL;
                    uint8_t sl = 0u, kd = 0u;
                    if (match_tp4_sentinel(va, tag, addend, sl, kd)) {
                        out_sites.push_back(Tp4EcbPatchSite{off, off + 4u, addend, tag, sl, kd, 0u});
                    }
                }
            }
            pos += pkt_bytes;
        } else if (opcode == ::ge::kQmanMsgLong) {
            pending_lo_off = kTp4MoeInvalidOffset;
            if (pos + 16u > payload_bytes) break;
            pos += 16u;
        } else if (opcode == ::ge::kQmanMsgShort || opcode == ::ge::kQmanFence || opcode == ::ge::kQmanNop) {
            pending_lo_off = kTp4MoeInvalidOffset;
            pos += 8u;
        } else {
            break;
        }
    }
    return true;
}

inline bool scan_tp4_ecb_image(const std::vector<uint8_t>& img,
                               uint16_t stat_chunks,
                               uint16_t eng_off_chunks,
                               uint32_t num_engines,
                               bool single_static,
                               bool is_mme,
                               std::vector<Tp4EcbPatchSite>& out_sites,
                               std::string* err = nullptr) {
    out_sites.clear();
    if (img.empty()) return true;
    const uint32_t stat_base = static_cast<uint32_t>(stat_chunks) * ::ge::kEcbChunkBytes;
    if (stat_base >= img.size()) {
        if (err != nullptr) *err = "TP4 Static ECB base exceeds image size";
        return false;
    }

    std::vector<std::pair<uint32_t, uint32_t>> seen_spans;
    const uint32_t n_lists = std::max<uint32_t>(1u, num_engines);
    (void)single_static;
    for (uint32_t e = 0u; e < n_lists; ++e) {
        const uint32_t list_off =
            stat_base + e * static_cast<uint32_t>(eng_off_chunks) * ::ge::kEcbChunkBytes;
        if (list_off + sizeof(::ge::EngCmdListSize) > img.size()) continue;
        ::ge::EngCmdListSize hdr{};
        std::memcpy(&hdr, img.data() + list_off, sizeof(hdr));
        if (hdr.cmd_type != ::ge::kEcbListSize || hdr.list_size < 4u ||
            static_cast<size_t>(list_off) + hdr.list_size > img.size()) {
            if (err != nullptr) *err = "Malformed EngCmdListSize in TP4 Static ECB";
            return false;
        }

        uint32_t p         = list_off + 4u;
        const uint32_t end = list_off + hdr.list_size;
        while (p + 4u <= end) {
            uint32_t dw = 0u;
            std::memcpy(&dw, img.data() + p, 4u);
            const uint32_t cmd_type = dw & 0xFu;
            if (cmd_type == ::ge::kEcbStaticDescV2) {
                if (p + sizeof(::ge::EngCmdStaticDescV2) > end) break;
                ::ge::EngCmdStaticDescV2 sd{};
                std::memcpy(&sd, img.data() + p, sizeof(sd));
                p += sizeof(::ge::EngCmdStaticDescV2);
                const std::pair<uint32_t, uint32_t> span{sd.addr_offset, static_cast<uint32_t>(sd.size)};
                if (sd.size >= 8u &&
                    std::find(seen_spans.begin(), seen_spans.end(), span) == seen_spans.end()) {
                    seen_spans.push_back(span);
                    if (!scan_qman_payload(img.data(), img.size(), sd.addr_offset, sd.size,
                                           is_mme, out_sites, err)) {
                        return false;
                    }
                }
            } else if (cmd_type == ::ge::kEcbNop) {
                ::ge::EngCmdNop np{};
                std::memcpy(&np, img.data() + p, sizeof(np));
                p += 4u + np.padding * 4u;
            } else if (cmd_type == ::ge::kEcbSchedDma || cmd_type == ::ge::kEcbSchedDmaV2 ||
                       cmd_type == ::ge::kEcbCmdBanzMoeExec) {
                p += 8u;
            } else {
                p += 4u;
            }
        }
    }
    return true;
}

// Standalone header-only Gaudi 2 Static+Dynamic ECB builder for unit/parity verification.
inline bool build_tp4_synthetic_chain_ecb(const std::vector<::ge::ChainOpSpec>& ops,
                                          ::ge::CompiledChainImages& out,
                                          std::string* err = nullptr) {
    out = ::ge::CompiledChainImages{};
    std::vector<uint8_t> tpc_payload;
    std::vector<uint8_t> mme_payload;
    std::vector<std::pair<uint32_t, uint32_t>> tpc_descs;
    std::vector<std::pair<uint32_t, uint32_t>> mme_descs;

    auto append_wreg_bulk = [](std::vector<uint8_t>& buf, uint16_t reg, const uint32_t* dws, uint32_t num_dws) {
        const uint32_t qwords = (num_dws + 1u) / 2u;
        ::ge::QmanPacketWregBulkHdr hdr{};
        hdr.size64     = static_cast<uint16_t>(qwords);
        hdr.reg_offset = reg;
        hdr.opcode     = ::ge::kQmanWregBulk;
        const size_t base = buf.size();
        buf.resize(base + 8u + static_cast<size_t>(qwords) * 8u, 0u);
        std::memcpy(buf.data() + base, &hdr, sizeof(hdr));
        std::memcpy(buf.data() + base + 8u, dws, static_cast<size_t>(num_dws) * 4u);
    };

    for (const ::ge::ChainOpSpec& op : ops) {
        ++out.op_count;
        if (op.wait_sob_mask != 0u) ++out.barrier_count;
        if (op.engine_group == ::ge::kScalGroupTpc) {
            ++out.tpc_op_count;
            const uint32_t start = static_cast<uint32_t>(tpc_payload.size());
            for (size_t ti = 0u; ti < op.tpc.tensors.size(); ++ti) {
                const uint16_t reg = static_cast<uint16_t>(
                    ::ge::kRegTpcTensor0Base + ti * sizeof(::ge::BlockTpcTensor));
                uint32_t raw[20];
                std::memcpy(raw, &op.tpc.tensors[ti], sizeof(raw));
                append_wreg_bulk(tpc_payload, reg, raw, 20u);
            }
            ::ge::BlockTpcNonTensorDesc ntd{};
            ntd.kernel_base_address_low  = static_cast<uint32_t>(op.tpc.kernel_text_hbm_va & 0xFFFFFFFFULL);
            ntd.kernel_base_address_high = static_cast<uint32_t>(op.tpc.kernel_text_hbm_va >> 32u);
            const size_t nsrf            = std::min<size_t>(op.tpc.srfs.size(), 32u);
            for (size_t s = 0u; s < nsrf; ++s) ntd.srf[s] = op.tpc.srfs[s];
            uint32_t ntd_raw[53];
            std::memcpy(ntd_raw, &ntd, sizeof(ntd_raw));
            append_wreg_bulk(tpc_payload, ::ge::kRegTpcNonTensorBase, ntd_raw, 52u);
            const uint32_t sz = static_cast<uint32_t>(tpc_payload.size()) - start;
            if (sz > ::ge::kMaxEngStaticDescBytes) {
                if (err != nullptr) *err = "TP4 synthetic TPC descriptor exceeds 8191 B";
                return false;
            }
            tpc_descs.emplace_back(start, sz);
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            ++out.mme_op_count;
            const uint32_t start = static_cast<uint32_t>(mme_payload.size());
            std::array<uint32_t, 182> dws{};
            if (op.mme_tmpl != nullptr && !op.mme_tmpl->dwords.empty()) {
                const size_t n = std::min(dws.size(), op.mme_tmpl->dwords.size());
                std::memcpy(dws.data(), op.mme_tmpl->dwords.data(), n * sizeof(uint32_t));
            }
            const int64_t da = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_a : 0LL;
            const int64_t db = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_b : 0LL;
            const int64_t dc = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_c : 0LL;
            auto stamp64 = [&](size_t dw_idx, uint64_t va) {
                dws[dw_idx]      = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                dws[dw_idx + 1u] = static_cast<uint32_t>(va >> 32u);
            };
            stamp64(0u, op.mme_addr_cout1);
            stamp64(2u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_c) + dc));
            stamp64(4u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_a) + da));
            stamp64(6u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_b) + db));
            append_wreg_bulk(mme_payload, ::ge::kRegMmeBaseAddrCout1Lo, dws.data(), 182u);
            const uint32_t sz = static_cast<uint32_t>(mme_payload.size()) - start;
            mme_descs.emplace_back(start, sz);
        }
    }

    auto assemble = [](const std::vector<uint8_t>& payload,
                       const std::vector<std::pair<uint32_t, uint32_t>>& descs,
                       std::vector<uint8_t>& img,
                       uint16_t& stat_chunks) {
        if (descs.empty()) return;
        stat_chunks = 1u;
        const uint32_t raw_stat_bytes =
            4u + static_cast<uint32_t>(descs.size()) * static_cast<uint32_t>(sizeof(::ge::EngCmdStaticDescV2));
        const uint32_t stat_bytes =
            static_cast<uint32_t>(tp4_align_up(raw_stat_bytes, ::ge::kEcbChunkBytes));
        const uint32_t payload_base = ::ge::kEcbChunkBytes + stat_bytes;
        const uint32_t total_bytes  = static_cast<uint32_t>(
            tp4_align_up(payload_base + static_cast<uint32_t>(payload.size()), ::ge::kEcbChunkBytes));

        img.assign(total_bytes, 0u);
        ::ge::EngCmdListSize dyn_ls{};
        dyn_ls.cmd_type  = ::ge::kEcbListSize;
        dyn_ls.list_size = ::ge::kEcbChunkBytes;
        std::memcpy(img.data(), &dyn_ls, sizeof(dyn_ls));
        ::ge::EngCmdNop dyn_nop{};
        dyn_nop.cmd_type  = ::ge::kEcbNop;
        dyn_nop.switch_cq = 1u;
        dyn_nop.padding   = (::ge::kEcbChunkBytes - 8u) / 4u;
        std::memcpy(img.data() + 4u, &dyn_nop, sizeof(dyn_nop));

        ::ge::EngCmdListSize stat_ls{};
        stat_ls.cmd_type  = ::ge::kEcbListSize;
        stat_ls.list_size = stat_bytes;
        std::memcpy(img.data() + ::ge::kEcbChunkBytes, &stat_ls, sizeof(stat_ls));

        uint32_t cur = ::ge::kEcbChunkBytes + 4u;
        for (const auto& [off, sz] : descs) {
            ::ge::EngCmdStaticDescV2 sd{};
            sd.cmd_type    = ::ge::kEcbStaticDescV2;
            sd.cpu_index   = ::ge::kCpuIndexAll;
            sd.size        = static_cast<uint16_t>(sz);
            sd.addr_index  = 0u;
            sd.addr_offset = payload_base + off;
            std::memcpy(img.data() + cur, &sd, sizeof(sd));
            cur += static_cast<uint32_t>(sizeof(sd));
        }
        if (cur < ::ge::kEcbChunkBytes + stat_bytes) {
            ::ge::EngCmdNop pad{};
            pad.cmd_type = ::ge::kEcbNop;
            pad.padding  = (::ge::kEcbChunkBytes + stat_bytes - cur - 4u) / 4u;
            std::memcpy(img.data() + cur, &pad, sizeof(pad));
        }
        std::memcpy(img.data() + payload_base, payload.data(), payload.size());
    };

    assemble(tpc_payload, tpc_descs, out.tpc_img, out.tpc_stat_chunks);
    assemble(mme_payload, mme_descs, out.mme_img, out.mme_stat_chunks);
    out.tpc_single_static = true;
    out.mme_single_static = true;
    return true;
}

} // namespace detail_ecb

// Builds ONE unbroken exact-U (`1 <= num_u <= 48`) double-buffered 4-slot SRAM TP4 MoE Direct-SCAL DAG:
//   - Zero StepExecutor barriers, zero host breaks, explicit 24-SOB dependencies.
//   - Double-buffered `w13_slot[0..1]` (11.25 MiB) + `w2_slot[0..1]` (5.625 MiB) allow MME w2(u)
//     to overlap 100% with TPC gather + unpack w13(u + 1) with zero WAW bank conflict!
//   - In-SRAM FP32 `partial_acc` (`[cap, 5120]`) eliminates HBM RMW traffic; Mode 2 epilogue writes
//     final BF16 directly to PCIe `fast_ar_send_va` with Rank-0-only `shared_down` addition and
//     in-pass `zero_acc`!
//   - If `concrete_vals == nullptr`, stamps sentinel VAs for `< 1.0 us` Host-ECB patching;
//     if `concrete_vals != nullptr`, stamps those exact VAs directly (enables 0-byte-diff proofs).
inline std::vector<::ge::ChainOpSpec> build_tp4_moe_chain_ops(
    uint32_t num_u,
    uint32_t cap,
    uint32_t total_slots,
    uint32_t start_slot,
    uint32_t rows,
    bool emit_final_bf16,
    bool add_shared_in_epilogue,
    bool per_expert_va_patch,
    bool use_sram_partial_acc,
    const Tp4MoeDims& d,
    const Tp4MoeSramLayout& S,
    const Tp4KernelEntry& rmw_kernel,
    const Tp4MmeTemplates& mme,
    const Tp4WorkspaceVas& ws,
    uint32_t fp4_w13_stride = 0u,
    uint32_t fp4_s13_stride = 0u,
    uint32_t fp4_w2_stride = 0u,
    uint32_t fp4_s2_stride = 0u,
    const Tp4PatchValues* concrete_vals = nullptr) {
    std::vector<::ge::ChainOpSpec> ops;
    if (num_u == 0u || num_u > kTp4MoeMaxExactU) return ops;
    ops.reserve(static_cast<size_t>(num_u) * (per_expert_va_patch ? 5u : 4u) + 3u);

    const uint32_t H    = d.hidden_size;
    const uint32_t Iloc = d.local_inter;
    const uint32_t E    = d.num_experts;
    const uint32_t w13_stride =
        (fp4_w13_stride > 0u) ? fp4_w13_stride : ((H / 2u) * (2u * Iloc));
    const uint32_t s13_stride =
        (fp4_s13_stride > 0u) ? fp4_s13_stride : ((H / 32u) * (2u * Iloc));
    const uint32_t w2_stride =
        (fp4_w2_stride > 0u) ? fp4_w2_stride : ((Iloc / 2u) * H);
    const uint32_t s2_stride =
        (fp4_s2_stride > 0u) ? fp4_s2_stride : ((Iloc / 32u) * H);

    auto resolve_tag = [&](Tp4PatchTag tag) noexcept -> uint64_t {
        if (concrete_vals != nullptr && concrete_vals->has[static_cast<size_t>(tag)]) {
            return concrete_vals->va[static_cast<size_t>(tag)];
        }
        return make_tp4_sentinel_va(tag);
    };
    auto resolve_exp = [&](uint32_t rel_slot, Tp4PerExpertKind kind) noexcept -> uint64_t {
        if (concrete_vals != nullptr &&
            concrete_vals->has[static_cast<size_t>(Tp4PatchTag::kPerExpertFp4)] &&
            rel_slot < concrete_vals->num_slots) {
            return concrete_vals->slot_vas[static_cast<size_t>(rel_slot) * Tp4PatchValues::kKinds +
                                           static_cast<size_t>(kind)];
        }
        return make_tp4_per_expert_sentinel_va(rel_slot, kind);
    };

    const uint64_t pk13_va  = resolve_tag(Tp4PatchTag::kFp4Pk13);
    const uint64_t st13_va  = resolve_tag(Tp4PatchTag::kFp4St13);
    const uint64_t cc13_va  = resolve_tag(Tp4PatchTag::kFp4Cc13);
    const uint64_t cs13_va  = resolve_tag(Tp4PatchTag::kFp4Cs13);
    const uint64_t pk2_va   = resolve_tag(Tp4PatchTag::kFp4Pk2);
    const uint64_t st2_va   = resolve_tag(Tp4PatchTag::kFp4St2);
    const uint64_t cc2_va   = resolve_tag(Tp4PatchTag::kFp4Cc2);
    const uint64_t cs2_va   = resolve_tag(Tp4PatchTag::kFp4Cs2);
    const uint64_t sh_cs_va = resolve_tag(Tp4PatchTag::kSharedDownScale);
    const uint64_t meta_va  = resolve_tag(Tp4PatchTag::kMeta);
    const uint64_t wt_va    = resolve_tag(Tp4PatchTag::kTokW);
    const uint64_t fin_va   = resolve_tag(Tp4PatchTag::kFastArSend);
    const uint64_t acc_va   = use_sram_partial_acc ? S.partial_acc : ws.comm_acc_hbm_va;

    uint32_t next_tpc_sob = 0u;
    uint32_t next_mme_sob = 0u;
    auto alloc_tpc_sob = [&]() noexcept -> int32_t {
        return static_cast<int32_t>((next_tpc_sob++) & 15u);
    };
    auto alloc_mme_sob = [&]() noexcept -> int32_t {
        return static_cast<int32_t>((next_mme_sob++) & 7u);
    };

    // Mode 0 (contiguous w13 bank): Gather x -> x_tile[g_b] + Unpack w13 -> w13_slot[g_b]
    // (or final ScatterAdd-only when exp_slot < 0).
    auto push_mode0 = [&](int32_t sc_slot, uint32_t sc_b, int32_t exp_slot, uint32_t g_b,
                          uint32_t wait_mask, int32_t sig_slot) {
        const uint32_t flg = ((exp_slot >= 0) ? 1u /*do_gather*/ : 0u) | 4u /*w_in_swiglu*/;
        std::vector<::ge::BlockTpcTensor> t = {
            detail_ecb::make_tpc_tensor_3d_strided(pk13_va, ::ge::kTpcDtUint8, H / 2u, 2u * Iloc, H / 2u, E, w13_stride),
            detail_ecb::make_tpc_tensor_3d_strided(st13_va, ::ge::kTpcDtUint8, H / 32u, 2u * Iloc, H / 32u, E, s13_stride),
            detail_ecb::make_tpc_tensor_2d(cc13_va, ::ge::kTpcDtUint8, 2u * Iloc, E),
            detail_ecb::make_tpc_tensor_2d(S.w13_slot[g_b], ::ge::kTpcDtFp8_143, H, 2u * Iloc),
            detail_ecb::make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, total_slots),
            detail_ecb::make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, total_slots),
            detail_ecb::make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * Iloc, E),
            detail_ecb::make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
            detail_ecb::make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, rows),
            detail_ecb::make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
            detail_ecb::make_tpc_tensor_2d(S.x_tile[g_b], ::ge::kTpcDtFp8_143, H, cap),
            detail_ecb::make_tpc_tensor_1d(S.xs_tile[g_b], ::ge::kTpcDtFp32, cap),
            detail_ecb::make_tpc_tensor_2d(S.out_raw[sc_b], ::ge::kTpcDtBf16, H, cap),
            detail_ecb::make_tpc_tensor_1d(S.hs_tile[sc_b], ::ge::kTpcDtFp32, cap),
            detail_ecb::make_tpc_tensor_2d(acc_va, ::ge::kTpcDtFp32, H, rows),
        };
        std::vector<uint32_t> srfs = {
            0u,
            static_cast<uint32_t>(-1),
            static_cast<uint32_t>(sc_slot),
            static_cast<uint32_t>(exp_slot),
            cap,
            tp4_f32_bits(d.swiglu_limit),
            flg,
        };
        ops.push_back(detail_ecb::make_tpc_op(rmw_kernel, std::move(t), std::move(srfs), wait_mask, sig_slot));
    };

    // Mode 0 (per-expert `.bnzw` VA patch): unpack w1 -> w1_slot_va(g_b) + w3 -> w3_slot_va(g_b)
    // directly into contiguous `w13_slot[g_b]` for ONE fused `w13` MME!
    auto push_mode0_per_expert = [&](uint32_t rel_slot, int32_t exp_slot, uint32_t g_b,
                                     uint32_t wait_mask, int32_t sig_w1, int32_t sig_w3) {
        const uint64_t w1_pk = resolve_exp(rel_slot, Tp4PerExpertKind::kW1Pk);
        const uint64_t w1_st = resolve_exp(rel_slot, Tp4PerExpertKind::kW1St);
        const uint64_t w3_pk = resolve_exp(rel_slot, Tp4PerExpertKind::kW3Pk);
        const uint64_t w3_st = resolve_exp(rel_slot, Tp4PerExpertKind::kW3St);
        {
            std::vector<::ge::BlockTpcTensor> t = {
                detail_ecb::make_tpc_tensor_2d(w1_pk, ::ge::kTpcDtUint8, H / 2u, Iloc),
                detail_ecb::make_tpc_tensor_2d(w1_st, ::ge::kTpcDtUint8, H / 32u, Iloc),
                detail_ecb::make_tpc_tensor_2d_strided(cc13_va, ::ge::kTpcDtUint8, Iloc, E, 2u * Iloc),
                detail_ecb::make_tpc_tensor_2d(S.w1_slot_va(g_b), ::ge::kTpcDtFp8_143, H, Iloc),
                detail_ecb::make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, total_slots),
                detail_ecb::make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, total_slots),
                detail_ecb::make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * Iloc, E),
                detail_ecb::make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
                detail_ecb::make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, rows),
                detail_ecb::make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
                detail_ecb::make_tpc_tensor_2d(S.x_tile[g_b], ::ge::kTpcDtFp8_143, H, cap),
                detail_ecb::make_tpc_tensor_1d(S.xs_tile[g_b], ::ge::kTpcDtFp32, cap),
                detail_ecb::make_tpc_tensor_2d(S.out_raw[0], ::ge::kTpcDtBf16, H, cap),
                detail_ecb::make_tpc_tensor_1d(S.hs_tile[0], ::ge::kTpcDtFp32, cap),
                detail_ecb::make_tpc_tensor_2d(acc_va, ::ge::kTpcDtFp32, H, rows),
            };
            ops.push_back(detail_ecb::make_tpc_op(
                rmw_kernel, std::move(t),
                {0u, static_cast<uint32_t>(-1), static_cast<uint32_t>(-1), static_cast<uint32_t>(exp_slot),
                 cap, tp4_f32_bits(d.swiglu_limit), 1u /*do_gather*/ | 4u /*w_in_swiglu*/},
                wait_mask, sig_w1));
        }
        {
            std::vector<::ge::BlockTpcTensor> t = {
                detail_ecb::make_tpc_tensor_2d(w3_pk, ::ge::kTpcDtUint8, H / 2u, Iloc),
                detail_ecb::make_tpc_tensor_2d(w3_st, ::ge::kTpcDtUint8, H / 32u, Iloc),
                detail_ecb::make_tpc_tensor_2d_strided(cc13_va + Iloc, ::ge::kTpcDtUint8, Iloc, E, 2u * Iloc),
                detail_ecb::make_tpc_tensor_2d(S.w3_slot_va(g_b), ::ge::kTpcDtFp8_143, H, Iloc),
                detail_ecb::make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, total_slots),
                detail_ecb::make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, total_slots),
                detail_ecb::make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * Iloc, E),
                detail_ecb::make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
                detail_ecb::make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, rows),
                detail_ecb::make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
                detail_ecb::make_tpc_tensor_2d(S.x_tile[g_b], ::ge::kTpcDtFp8_143, H, cap),
                detail_ecb::make_tpc_tensor_1d(S.xs_tile[g_b], ::ge::kTpcDtFp32, cap),
                detail_ecb::make_tpc_tensor_2d(S.out_raw[0], ::ge::kTpcDtBf16, H, cap),
                detail_ecb::make_tpc_tensor_1d(S.hs_tile[0], ::ge::kTpcDtFp32, cap),
                detail_ecb::make_tpc_tensor_2d(acc_va, ::ge::kTpcDtFp32, H, rows),
            };
            ops.push_back(detail_ecb::make_tpc_op(
                rmw_kernel, std::move(t),
                {0u, static_cast<uint32_t>(-1), static_cast<uint32_t>(-1), static_cast<uint32_t>(exp_slot),
                 cap, tp4_f32_bits(d.swiglu_limit), 4u /*w_in_swiglu, no duplicate gather*/},
                0u, sig_w3));
        }
    };

    // Mode 1: SwiGLU(sw_slot) + ScatterAdd(sc_slot -> acc_va) + Unpack w2(exp_slot) -> w2_slot[sw_b].
    auto push_mode1 = [&](uint32_t rel_slot, int32_t sw_slot, uint32_t sw_b, int32_t sc_slot, uint32_t sc_b,
                          int32_t exp_slot, uint32_t wait_mask, int32_t sig_slot) {
        const uint32_t flg = 4u /*w_in_swiglu*/ | 8u /*apply_q32*/;
        const ::ge::BlockTpcTensor w2_pk_t =
            per_expert_va_patch
                ? detail_ecb::make_tpc_tensor_2d(resolve_exp(rel_slot, Tp4PerExpertKind::kW2Pk),
                                                 ::ge::kTpcDtUint8, Iloc / 2u, H)
                : detail_ecb::make_tpc_tensor_3d_strided(pk2_va, ::ge::kTpcDtUint8, Iloc / 2u, H,
                                                         Iloc / 2u, E, w2_stride);
        const ::ge::BlockTpcTensor w2_st_t =
            per_expert_va_patch
                ? detail_ecb::make_tpc_tensor_2d(resolve_exp(rel_slot, Tp4PerExpertKind::kW2St),
                                                 ::ge::kTpcDtUint8, Iloc / 32u, H)
                : detail_ecb::make_tpc_tensor_3d_strided(st2_va, ::ge::kTpcDtUint8, Iloc / 32u, H,
                                                         Iloc / 32u, E, s2_stride);
        std::vector<::ge::BlockTpcTensor> t = {
            w2_pk_t,
            w2_st_t,
            detail_ecb::make_tpc_tensor_2d(cc2_va, ::ge::kTpcDtUint8, H, E),
            detail_ecb::make_tpc_tensor_2d(S.w2_slot[sw_b], ::ge::kTpcDtFp8_143, Iloc, H),
            detail_ecb::make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, total_slots),
            detail_ecb::make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, total_slots),
            detail_ecb::make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * Iloc, E),
            detail_ecb::make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
            detail_ecb::make_tpc_tensor_2d(S.gu_raw[sw_b], ::ge::kTpcDtBf16, 2u * Iloc, cap),
            detail_ecb::make_tpc_tensor_1d(S.xs_tile[sw_b], ::ge::kTpcDtFp32, cap),
            detail_ecb::make_tpc_tensor_2d(S.hq_tile[sw_b], ::ge::kTpcDtFp8_143, Iloc, cap),
            detail_ecb::make_tpc_tensor_1d(S.hs_tile[sw_b], ::ge::kTpcDtFp32, cap),
            detail_ecb::make_tpc_tensor_2d(S.out_raw[sc_b], ::ge::kTpcDtBf16, H, cap),
            detail_ecb::make_tpc_tensor_1d(S.hs_tile[sc_b], ::ge::kTpcDtFp32, cap),
            detail_ecb::make_tpc_tensor_2d(acc_va, ::ge::kTpcDtFp32, H, rows),
        };
        std::vector<uint32_t> srfs = {
            1u,
            static_cast<uint32_t>(sw_slot),
            static_cast<uint32_t>(sc_slot),
            static_cast<uint32_t>(exp_slot),
            cap,
            tp4_f32_bits(d.swiglu_limit),
            flg,
        };
        ops.push_back(detail_ecb::make_tpc_op(rmw_kernel, std::move(t), std::move(srfs), wait_mask, sig_slot));
    };

    // Mode 2: Final ScatterAdd + Rank-0-only rescaled `shared_down` add + direct PCIe BF16 store
    // to `fast_ar_send_va` + in-pass `zero_acc`!
    auto push_mode2 = [&](int32_t sc_slot, uint32_t sc_b, uint32_t wait_mask, int32_t sig_slot) {
        const uint32_t flg = 4u /*w_in_swiglu*/ | 64u /*zero_acc*/ |
                             (add_shared_in_epilogue ? 32u /*sh_rescale*/ : 16u /*skip_shared*/);
        const uint32_t cap_rows = (rows << 16u) | cap;
        std::vector<::ge::BlockTpcTensor> t = {
            detail_ecb::make_tpc_tensor_2d(S.w2_slot[0], ::ge::kTpcDtUint8, Iloc / 2u, H),
            detail_ecb::make_tpc_tensor_2d(S.w2_slot[0], ::ge::kTpcDtUint8, Iloc / 32u, H),
            detail_ecb::make_tpc_tensor_2d(cc2_va, ::ge::kTpcDtUint8, H, E),
            detail_ecb::make_tpc_tensor_2d(S.w2_slot[0], ::ge::kTpcDtFp8_143, Iloc, H),
            detail_ecb::make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, total_slots),
            detail_ecb::make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, total_slots),
            detail_ecb::make_tpc_tensor_1d(sh_cs_va, ::ge::kTpcDtFp32, H),
            detail_ecb::make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
            detail_ecb::make_tpc_tensor_2d(ws.se_out_hbm_va, ::ge::kTpcDtBf16, H, rows),
            detail_ecb::make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
            detail_ecb::make_tpc_tensor_2d(fin_va, ::ge::kTpcDtBf16, H, rows),
            detail_ecb::make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
            detail_ecb::make_tpc_tensor_2d(S.out_raw[sc_b], ::ge::kTpcDtBf16, H, cap),
            detail_ecb::make_tpc_tensor_1d(S.hs_tile[sc_b], ::ge::kTpcDtFp32, cap),
            detail_ecb::make_tpc_tensor_2d(acc_va, ::ge::kTpcDtFp32, H, rows),
        };
        std::vector<uint32_t> srfs = {
            2u,
            static_cast<uint32_t>(-1),
            static_cast<uint32_t>(sc_slot),
            static_cast<uint32_t>(-1),
            cap_rows,
            tp4_f32_bits(d.swiglu_limit),
            flg,
        };
        ops.push_back(detail_ecb::make_tpc_op(rmw_kernel, std::move(t), std::move(srfs), wait_mask, sig_slot));
    };

    // Prologue: Gather(0) + Unpack w13(0) -> w13_slot[0] -> MME w13(0).
    int32_t m_w13     = alloc_mme_sob();
    int32_t m_w2_prev = -1;
    if (per_expert_va_patch) {
        const int32_t t_w1 = alloc_tpc_sob();
        const int32_t t_w3 = alloc_tpc_sob();
        push_mode0_per_expert(0u, static_cast<int32_t>(start_slot), 0u, 0u, t_w1, t_w3);
        ops.push_back(detail_ecb::make_mme_op(
            mme.w13_tmpl, S.x_tile[0], S.w13_slot[0], S.gu_raw[0],
            detail_ecb::tpc_sob_bit(static_cast<uint32_t>(t_w1)) |
                detail_ecb::tpc_sob_bit(static_cast<uint32_t>(t_w3)),
            m_w13));
    } else {
        const int32_t t_w13_0 = alloc_tpc_sob();
        push_mode0(-1, 0u, static_cast<int32_t>(start_slot), 0u, 0u, t_w13_0);
        ops.push_back(detail_ecb::make_mme_op(
            mme.w13_tmpl, S.x_tile[0], S.w13_slot[0], S.gu_raw[0],
            detail_ecb::tpc_sob_bit(static_cast<uint32_t>(t_w13_0)), m_w13));
    }

    int32_t m_last_w2 = -1;
    for (uint32_t u = 0u; u < num_u; ++u) {
        const uint32_t b  = u & 1u;
        const uint32_t bn = b ^ 1u;
        const bool     hn = (u + 1u < num_u);

        const int32_t  t_m1    = alloc_tpc_sob();
        const int32_t  m_w2    = alloc_mme_sob();
        const uint32_t wait_m1 = detail_ecb::mme_sob_bit(static_cast<uint32_t>(m_w13)) |
                                 ((m_w2_prev >= 0) ? detail_ecb::mme_sob_bit(static_cast<uint32_t>(m_w2_prev)) : 0u);

        // Mode 1: SwiGLU(u) + ScatterAdd(u-1) + Unpack w2(u) -> w2_slot[b]
        push_mode1(u, static_cast<int32_t>(start_slot + u), b,
                   (u >= 1u) ? static_cast<int32_t>(start_slot + u - 1u) : -1, bn,
                   static_cast<int32_t>(start_slot + u), wait_m1, t_m1);

        // MME w2(u) overlaps 100% with Mode 0(u+1) into separate bank `w13_slot[bn]`!
        ops.push_back(detail_ecb::make_mme_op(
            mme.w2_tmpl, S.hq_tile[b], S.w2_slot[b], S.out_raw[b],
            detail_ecb::tpc_sob_bit(static_cast<uint32_t>(t_m1)), m_w2));

        if (hn) {
            const int32_t m_w13_next = alloc_mme_sob();
            if (per_expert_va_patch) {
                const int32_t t_w1 = alloc_tpc_sob();
                const int32_t t_w3 = alloc_tpc_sob();
                push_mode0_per_expert(u + 1u, static_cast<int32_t>(start_slot + u + 1u), bn,
                                      detail_ecb::tpc_sob_bit(static_cast<uint32_t>(t_m1)), t_w1, t_w3);
                ops.push_back(detail_ecb::make_mme_op(
                    mme.w13_tmpl, S.x_tile[bn], S.w13_slot[bn], S.gu_raw[bn],
                    detail_ecb::tpc_sob_bit(static_cast<uint32_t>(t_w1)) |
                        detail_ecb::tpc_sob_bit(static_cast<uint32_t>(t_w3)),
                    m_w13_next));
            } else {
                const int32_t t_w13_next = alloc_tpc_sob();
                push_mode0(-1, 0u, static_cast<int32_t>(start_slot + u + 1u), bn,
                           detail_ecb::tpc_sob_bit(static_cast<uint32_t>(t_m1)), t_w13_next);
                ops.push_back(detail_ecb::make_mme_op(
                    mme.w13_tmpl, S.x_tile[bn], S.w13_slot[bn], S.gu_raw[bn],
                    detail_ecb::tpc_sob_bit(static_cast<uint32_t>(t_w13_next)), m_w13_next));
            }
            m_w2_prev = m_w2;
            m_w13     = m_w13_next;
        } else {
            m_last_w2 = m_w2;
        }
    }

    const uint32_t wait_final =
        (m_last_w2 >= 0) ? detail_ecb::mme_sob_bit(static_cast<uint32_t>(m_last_w2)) : 0u;
    const uint32_t bl = (num_u - 1u) & 1u;
    if (emit_final_bf16) {
        push_mode2(static_cast<int32_t>(start_slot + num_u - 1u), bl, wait_final, -1);
    } else {
        push_mode0(static_cast<int32_t>(start_slot + num_u - 1u), bl, -1, 0u, wait_final, -1);
    }

    return ops;
}

// 1-op fallback chain when `num_active == 0` (adds Rank-0 `shared_down` -> PCIe `fast_ar_send_va`).
inline std::vector<::ge::ChainOpSpec> build_tp4_zero_expert_send_ops(
    uint32_t rows,
    uint32_t cap,
    bool add_shared_in_epilogue,
    bool use_sram_partial_acc,
    const Tp4MoeDims& d,
    const Tp4MoeSramLayout& S,
    const Tp4KernelEntry& rmw_kernel,
    const Tp4WorkspaceVas& ws,
    const Tp4PatchValues* concrete_vals = nullptr) {
    const uint32_t H    = d.hidden_size;
    const uint32_t Iloc = d.local_inter;
    auto resolve_tag = [&](Tp4PatchTag tag) noexcept -> uint64_t {
        if (concrete_vals != nullptr && concrete_vals->has[static_cast<size_t>(tag)]) {
            return concrete_vals->va[static_cast<size_t>(tag)];
        }
        return make_tp4_sentinel_va(tag);
    };
    const uint64_t sh_cs_va = resolve_tag(Tp4PatchTag::kSharedDownScale);
    const uint64_t fin_va   = resolve_tag(Tp4PatchTag::kFastArSend);
    const uint64_t acc_va   = use_sram_partial_acc ? S.partial_acc : ws.comm_acc_hbm_va;
    const uint32_t flg      = 64u /*zero_acc*/ |
                              (add_shared_in_epilogue ? 32u /*sh_rescale*/ : 16u /*skip_shared*/);
    const uint32_t cap_rows = (rows << 16u) | cap;

    std::vector<::ge::BlockTpcTensor> t = {
        detail_ecb::make_tpc_tensor_2d(S.w2_slot[0], ::ge::kTpcDtUint8, Iloc / 2u, H),
        detail_ecb::make_tpc_tensor_2d(S.w2_slot[0], ::ge::kTpcDtUint8, Iloc / 32u, H),
        detail_ecb::make_tpc_tensor_1d(S.w2_slot[0], ::ge::kTpcDtUint8, H),
        detail_ecb::make_tpc_tensor_2d(S.w2_slot[0], ::ge::kTpcDtFp8_143, Iloc, H),
        detail_ecb::make_tpc_tensor_2d(ws.meta_va, ::ge::kTpcDtInt32, cap + 1u, kTp4MoeMaxExactU),
        detail_ecb::make_tpc_tensor_2d(ws.tok_w_va, ::ge::kTpcDtFp32, cap, kTp4MoeMaxExactU),
        detail_ecb::make_tpc_tensor_1d(sh_cs_va, ::ge::kTpcDtFp32, H),
        detail_ecb::make_tpc_tensor_1d(sh_cs_va, ::ge::kTpcDtFp32, H),
        detail_ecb::make_tpc_tensor_2d(ws.se_out_hbm_va, ::ge::kTpcDtBf16, H, rows),
        detail_ecb::make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
        detail_ecb::make_tpc_tensor_2d(fin_va, ::ge::kTpcDtBf16, H, rows),
        detail_ecb::make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
        detail_ecb::make_tpc_tensor_2d(S.out_raw[0], ::ge::kTpcDtBf16, H, cap),
        detail_ecb::make_tpc_tensor_1d(S.hs_tile[0], ::ge::kTpcDtFp32, cap),
        detail_ecb::make_tpc_tensor_2d(acc_va, ::ge::kTpcDtFp32, H, rows),
    };
    std::vector<uint32_t> srfs = {
        2u,
        static_cast<uint32_t>(-1),
        static_cast<uint32_t>(-1),
        static_cast<uint32_t>(-1),
        cap_rows,
        tp4_f32_bits(d.swiglu_limit),
        flg,
    };
    return {detail_ecb::make_tpc_op(rmw_kernel, std::move(t), std::move(srfs), 0u, -1)};
}

// Persistent Host-ECB chain image supporting < 1.0 us in-place VA patching.
struct Tp4PatchedHostEcbChain {
    std::vector<uint8_t> tpc_cpu_copy;
    std::vector<uint8_t> mme_cpu_copy;
    uint8_t*             tpc_host_ptr  = nullptr;
    uint8_t*             mme_host_ptr  = nullptr;
    ::ge::PreparedChain  prepared{};
    Tp4EcbPatchTable     patches{};
    uint32_t             op_count      = 0u;
    uint32_t             tpc_op_count  = 0u;
    uint32_t             mme_op_count  = 0u;
    uint32_t             barrier_count = 0u;
    bool                 valid         = false;

    uint8_t* tpc_mutable_ptr() noexcept {
        return (tpc_host_ptr != nullptr) ? tpc_host_ptr
                                         : (tpc_cpu_copy.empty() ? nullptr : tpc_cpu_copy.data());
    }
    uint8_t* mme_mutable_ptr() noexcept {
        return (mme_host_ptr != nullptr) ? mme_host_ptr
                                         : (mme_cpu_copy.empty() ? nullptr : mme_cpu_copy.data());
    }
    size_t tpc_bytes() const noexcept { return prepared.tpc_image_bytes; }
    size_t mme_bytes() const noexcept { return prepared.mme_image_bytes; }

    bool patch(const Tp4PatchValues& vals, size_t* patched_count = nullptr) noexcept {
        if (!valid) return false;
        return patches.apply(tpc_mutable_ptr(), tpc_bytes(), mme_mutable_ptr(), mme_bytes(),
                             vals, patched_count);
    }
};

// ============================================================================
// 7. `Tp4MoeEngine` Facade (Zero-Hardware Mock + Direct-SCAL Live Integration)
// ============================================================================

struct Tp4MoeBackend {
    uint64_t sram_base        = 0x00001000FFFFFD00ULL;
    uint64_t sram_total_bytes = kTp4MoeG2TotalSramBytes;
    uint32_t num_tpc_engines  = kTp4MoeDefaultTpcCores;
    uint32_t num_mme_engines  = 4u;

    std::function<bool(const std::vector<::ge::ChainOpSpec>&, ::ge::CompiledChainImages&, std::string*)>
        compile_chain;
    std::function<bool(const ::ge::CompiledChainImages&, Tp4PatchedHostEcbChain&, std::string*)>
        stage_host_ecb;
    std::function<bool(const Tp4ActiveExpertPlan&, uint32_t start_slot, uint32_t chunk_u, std::string*)>
        upload_plan_meta;
    std::function<bool(const Tp4PatchedHostEcbChain&, double timeout_ms, std::string*)>
        submit_chain;

    static Tp4MoeBackend make_cpu_mock() {
        Tp4MoeBackend b{};
        b.sram_base        = 0x00001000FD000000ULL;
        b.sram_total_bytes = kTp4MoeG2TotalSramBytes;
        b.compile_chain    = [](const std::vector<::ge::ChainOpSpec>& ops,
                                ::ge::CompiledChainImages& out,
                                std::string* err) {
            return detail_ecb::build_tp4_synthetic_chain_ecb(ops, out, err);
        };
        b.stage_host_ecb = [](const ::ge::CompiledChainImages& imgs,
                              Tp4PatchedHostEcbChain& out,
                              std::string*) {
            out.tpc_cpu_copy             = imgs.tpc_img;
            out.mme_cpu_copy             = imgs.mme_img;
            out.tpc_host_ptr             = out.tpc_cpu_copy.empty() ? nullptr : out.tpc_cpu_copy.data();
            out.mme_host_ptr             = out.mme_cpu_copy.empty() ? nullptr : out.mme_cpu_copy.data();
            out.prepared.tpc_image_bytes = static_cast<uint32_t>(imgs.tpc_img.size());
            out.prepared.mme_image_bytes = static_cast<uint32_t>(imgs.mme_img.size());
            out.prepared.tpc_stat_chunks = imgs.tpc_stat_chunks;
            out.prepared.mme_stat_chunks = imgs.mme_stat_chunks;
            out.prepared.tpc_eng_off_chunks = imgs.tpc_eng_off_chunks;
            out.prepared.mme_eng_off_chunks = imgs.mme_eng_off_chunks;
            out.prepared.tpc_single_static  = imgs.tpc_single_static;
            out.prepared.mme_single_static  = imgs.mme_single_static;
            out.prepared.op_count           = imgs.op_count;
            out.prepared.tpc_op_count       = imgs.tpc_op_count;
            out.prepared.mme_op_count       = imgs.mme_op_count;
            out.prepared.barrier_count      = imgs.barrier_count;
            out.op_count                    = imgs.op_count;
            out.tpc_op_count                = imgs.tpc_op_count;
            out.mme_op_count                = imgs.mme_op_count;
            out.barrier_count               = imgs.barrier_count;
            return true;
        };
        b.upload_plan_meta = [](const Tp4ActiveExpertPlan&, uint32_t, uint32_t, std::string*) {
            return true;
        };
        b.submit_chain = [](const Tp4PatchedHostEcbChain&, double, std::string*) {
            return true;
        };
        return b;
    }
};

struct Tp4MoeDispatchStats {
    uint32_t layer              = 0u;
    uint32_t rows               = 0u;
    uint32_t num_unique_experts = 0u;
    uint32_t chunks_dispatched  = 0u;
    uint32_t total_ops          = 0u;
    uint32_t total_tpc_ops      = 0u;
    uint32_t total_mme_ops      = 0u;
    uint32_t total_barriers     = 0u;
    size_t   total_sites_patched = 0u;
    double   plan_us            = 0.0;
    double   patch_us           = 0.0;
};

struct Tp4MoeBucketTemplates {
    uint32_t                              rows        = 0u;
    uint32_t                              cap         = 0u;
    uint32_t                              max_exact_u = 0u;
    Tp4MoeSramLayout                      sram{};
    Tp4PatchedHostEcbChain                zero_expert_send{};
    // Index [u] for u in [1 .. max_exact_u]: final-BF16 chain (emits Fast-AR send).
    std::vector<Tp4PatchedHostEcbChain>   exact_u_final;
    // Optional non-final chunk chain (for U > max_exact_u on b=9..16): scatter-only into partial_acc.
    Tp4PatchedHostEcbChain                full_chunk_partial{};
};

class Tp4MoeEngine {
public:
    bool init(const Tp4MoeConfig& cfg,
              const Tp4MoeDims& dims,
              uint32_t rank,
              const Tp4MoeBackend& backend,
              const Tp4KernelEntry& rmw_kernel,
              const Tp4MmeTemplates& mme,
              const std::vector<Tp4LayerWeights>& layers,
              const Tp4WorkspaceVas& ws,
              const std::vector<uint32_t>& row_buckets,
              std::string* err = nullptr) {
        ready_ = false;
        buckets_.clear();
        cfg_     = cfg;
        dims_    = dims;
        rank_    = rank;
        backend_ = backend;
        layers_  = layers;
        ws_      = ws;

        if (!cfg_.enabled) {
            return true; // Opt-in disabled -> clean inactive state.
        }
        if (!dims_.valid()) {
            if (err != nullptr) *err = "Tp4MoeEngine: invalid Tp4MoeDims";
            return false;
        }
        if (rank_ >= kTp4MoeWorldSize) {
            if (err != nullptr) *err = "Tp4MoeEngine: rank must be in [0 .. 3]";
            return false;
        }
        if (cfg_.max_rows < kTp4MoeMinRows || cfg_.max_rows > kTp4MoeMaxRowsCap) {
            if (err != nullptr) *err = "Tp4MoeEngine: max_rows out of [1 .. 16]";
            return false;
        }
        if (!rmw_kernel.valid() || !mme.valid() || !ws_.valid(cfg_.use_sram_partial_acc)) {
            if (err != nullptr) *err = "Tp4MoeEngine: missing required kernel, MME template, or workspace VA";
            return false;
        }
        if (!backend_.compile_chain || !backend_.stage_host_ecb || !backend_.submit_chain) {
            if (err != nullptr) *err = "Tp4MoeEngine: incomplete backend callbacks";
            return false;
        }
        if (layers_.size() < dims_.num_layers) {
            if (err != nullptr) *err = "Tp4MoeEngine: insufficient layer weight descriptors";
            return false;
        }
        for (uint32_t l = 0u; l < dims_.num_layers; ++l) {
            if (!layers_[l].valid(dims_.num_experts, cfg_.per_expert_va_patch)) {
                if (err != nullptr) {
                    *err = "Tp4MoeEngine: invalid TP4 layer weights at layer " + std::to_string(l);
                }
                return false;
            }
        }
        if (row_buckets.empty()) {
            if (err != nullptr) *err = "Tp4MoeEngine: no row buckets specified";
            return false;
        }

        const uint32_t max_u = std::clamp<uint32_t>(cfg_.precompile_max_u, 1u, kTp4MoeMaxExactU);
        const bool add_shared = (rank_ == 0u); // Rank 0 ONLY adds shared_down!

        auto compile_and_scan = [&](const std::vector<::ge::ChainOpSpec>& ops,
                                    Tp4PatchedHostEcbChain& dst) -> bool {
            ::ge::CompiledChainImages imgs{};
            if (!backend_.compile_chain(ops, imgs, err)) return false;
            if (!backend_.stage_host_ecb(imgs, dst, err)) return false;
            if (!detail_ecb::scan_tp4_ecb_image(imgs.tpc_img, imgs.tpc_stat_chunks,
                                                imgs.tpc_eng_off_chunks, backend_.num_tpc_engines,
                                                imgs.tpc_single_static, false, dst.patches.tpc_sites, err)) {
                return false;
            }
            if (!detail_ecb::scan_tp4_ecb_image(imgs.mme_img, imgs.mme_stat_chunks,
                                                imgs.mme_eng_off_chunks, backend_.num_mme_engines,
                                                imgs.mme_single_static, true, dst.patches.mme_sites, err)) {
                return false;
            }
            dst.valid = true;
            return true;
        };

        for (uint32_t rows : row_buckets) {
            if (rows < kTp4MoeMinRows || rows > cfg_.max_rows || rows >= kTp4MoeEp4HandoffMinRows) {
                continue;
            }
            Tp4MoeBucketTemplates bt{};
            bt.rows        = rows;
            bt.cap         = rows;
            bt.max_exact_u = std::min<uint32_t>(max_u, rows * dims_.topk);
            if (bt.max_exact_u == 0u) bt.max_exact_u = 1u;

            if (!Tp4MoeSramLayout::build(backend_.sram_base, backend_.sram_total_bytes,
                                         bt.cap, dims_, bt.sram, err)) {
                return false;
            }

            {
                const auto ops0 = build_tp4_zero_expert_send_ops(
                    rows, bt.cap, add_shared, cfg_.use_sram_partial_acc, dims_, bt.sram, rmw_kernel, ws_);
                if (!compile_and_scan(ops0, bt.zero_expert_send)) return false;
            }

            bt.exact_u_final.resize(static_cast<size_t>(bt.max_exact_u) + 1u);
            for (uint32_t u = 1u; u <= bt.max_exact_u; ++u) {
                const auto ops = build_tp4_moe_chain_ops(
                    u, bt.cap, bt.max_exact_u, 0u, rows,
                    /*emit_final_bf16=*/true, add_shared, cfg_.per_expert_va_patch,
                    cfg_.use_sram_partial_acc, dims_, bt.sram, rmw_kernel, mme, ws_,
                    layers_[0].fp4_w13_stride, layers_[0].fp4_s13_stride,
                    layers_[0].fp4_w2_stride, layers_[0].fp4_s2_stride);
                if (!compile_and_scan(ops, bt.exact_u_final[u])) return false;
            }

            // If rows * topk can exceed bt.max_exact_u (e.g. b=16 * 6 = 96 > 48), build 1 chunk-partial template.
            if (rows * dims_.topk > bt.max_exact_u) {
                const auto ops_part = build_tp4_moe_chain_ops(
                    bt.max_exact_u, bt.cap, bt.max_exact_u, 0u, rows,
                    /*emit_final_bf16=*/false, add_shared, cfg_.per_expert_va_patch,
                    cfg_.use_sram_partial_acc, dims_, bt.sram, rmw_kernel, mme, ws_,
                    layers_[0].fp4_w13_stride, layers_[0].fp4_s13_stride,
                    layers_[0].fp4_w2_stride, layers_[0].fp4_s2_stride);
                if (!compile_and_scan(ops_part, bt.full_chunk_partial)) return false;
            }

            buckets_.push_back(std::move(bt));
        }

        if (buckets_.empty()) {
            if (err != nullptr) *err = "Tp4MoeEngine: no eligible small-row buckets compiled";
            return false;
        }

        ready_ = true;
        return true;
    }

    bool ready() const noexcept { return ready_; }
    uint32_t rank() const noexcept { return rank_; }
    const Tp4MoeConfig& config() const noexcept { return cfg_; }
    const Tp4MoeDims& dims() const noexcept { return dims_; }

    const Tp4MoeBucketTemplates* find_bucket(uint32_t rows) const noexcept {
        for (const auto& b : buckets_) {
            if (b.rows == rows) return &b;
        }
        return nullptr;
    }

    bool can_dispatch(uint32_t rows, uint32_t world_size, bool is_prefill) const noexcept {
        return ready_ && cfg_.should_use_tp4(rows, world_size, is_prefill, /*has_tp4_weights=*/true) &&
               find_bucket(rows) != nullptr;
    }

    bool dispatch_layer(uint32_t layer,
                        uint32_t rows,
                        uint32_t world_size,
                        bool is_prefill,
                        const int32_t* topk_ids_kr,
                        const float* topk_w_kr,
                        uint64_t fast_ar_send_va,
                        Tp4MoeDispatchStats* stats_out = nullptr,
                        std::string* err = nullptr) {
        if (!can_dispatch(rows, world_size, is_prefill)) {
            return false; // Clean decline -> caller hands back to EP4.
        }
        if (layer >= dims_.num_layers || fast_ar_send_va == 0ULL) {
            if (err != nullptr) *err = "Tp4MoeEngine: invalid layer index or null fast_ar_send_va";
            return false;
        }

        Tp4MoeBucketTemplates* bt = nullptr;
        for (auto& b : buckets_) {
            if (b.rows == rows) {
                bt = &b;
                break;
            }
        }
        if (bt == nullptr) return false;

        const auto t_plan0 = std::chrono::steady_clock::now();
        if (!plan_scratch_.build_from_topk_kr(topk_ids_kr, topk_w_kr, rows, dims_.topk,
                                              bt->cap, dims_.num_experts, true, err)) {
            return false;
        }
        const auto t_plan1 = std::chrono::steady_clock::now();

        Tp4MoeDispatchStats st{};
        st.layer              = layer;
        st.rows               = rows;
        st.num_unique_experts = plan_scratch_.num_active;
        st.plan_us = std::chrono::duration<double, std::micro>(t_plan1 - t_plan0).count();

        const Tp4LayerWeights& lw = layers_[layer];

        if (plan_scratch_.num_active == 0u) {
            Tp4PatchValues vals{};
            vals.bind_layer_and_experts(lw, ws_.meta_va, ws_.tok_w_va, fast_ar_send_va,
                                        nullptr, 0u, cfg_.per_expert_va_patch);
            const auto t_p0 = std::chrono::steady_clock::now();
            size_t patched  = 0u;
            if (!bt->zero_expert_send.patch(vals, &patched)) {
                if (err != nullptr) *err = "Tp4MoeEngine: zero-expert ECB patch failed";
                return false;
            }
            const auto t_p1 = std::chrono::steady_clock::now();
            if (!backend_.submit_chain(bt->zero_expert_send, cfg_.chain_timeout_ms, err)) {
                return false;
            }
            st.chunks_dispatched   = 1u;
            st.total_ops           = bt->zero_expert_send.op_count;
            st.total_tpc_ops       = bt->zero_expert_send.tpc_op_count;
            st.total_mme_ops       = bt->zero_expert_send.mme_op_count;
            st.total_barriers      = bt->zero_expert_send.barrier_count;
            st.total_sites_patched = patched;
            st.patch_us            = std::chrono::duration<double, std::micro>(t_p1 - t_p0).count();
            if (stats_out != nullptr) *stats_out = st;
            return true;
        }

        uint32_t offset = 0u;
        while (offset < plan_scratch_.num_active) {
            const uint32_t rem    = plan_scratch_.num_active - offset;
            const uint32_t take   = std::min<uint32_t>(rem, bt->max_exact_u);
            const bool     is_fin = (offset + take == plan_scratch_.num_active);

            if (backend_.upload_plan_meta) {
                if (!backend_.upload_plan_meta(plan_scratch_, offset, take, err)) return false;
            }

            Tp4PatchedHostEcbChain& tmpl =
                is_fin ? bt->exact_u_final[take] : bt->full_chunk_partial;
            if (!tmpl.valid) {
                if (err != nullptr) *err = "Tp4MoeEngine: missing chunk template for TP4 MoE";
                return false;
            }

            Tp4PatchValues vals{};
            if (!vals.bind_layer_and_experts(lw, ws_.meta_va, ws_.tok_w_va, fast_ar_send_va,
                                             plan_scratch_.active_e.data() + offset, take,
                                             cfg_.per_expert_va_patch)) {
                if (err != nullptr) *err = "Tp4MoeEngine: failed to bind active expert VAs";
                return false;
            }

            const auto t_p0 = std::chrono::steady_clock::now();
            size_t patched  = 0u;
            if (!tmpl.patch(vals, &patched)) {
                if (err != nullptr) *err = "Tp4MoeEngine: Host-ECB patch failed";
                return false;
            }
            const auto t_p1 = std::chrono::steady_clock::now();

            if (!backend_.submit_chain(tmpl, cfg_.chain_timeout_ms, err)) {
                return false;
            }

            st.chunks_dispatched += 1u;
            st.total_ops         += tmpl.op_count;
            st.total_tpc_ops     += tmpl.tpc_op_count;
            st.total_mme_ops     += tmpl.mme_op_count;
            st.total_barriers    += tmpl.barrier_count;
            st.total_sites_patched += patched;
            st.patch_us += std::chrono::duration<double, std::micro>(t_p1 - t_p0).count();

            offset += take;
        }

        if (stats_out != nullptr) *stats_out = st;
        return true;
    }

private:
    bool                               ready_ = false;
    uint32_t                           rank_  = 0u;
    Tp4MoeConfig                       cfg_{};
    Tp4MoeDims                         dims_{};
    Tp4MoeBackend                      backend_{};
    std::vector<Tp4LayerWeights>       layers_;
    Tp4WorkspaceVas                    ws_{};
    std::vector<Tp4MoeBucketTemplates> buckets_;
    Tp4ActiveExpertPlan                plan_scratch_{};
};

} // namespace banz::dsv41::tp4moe
